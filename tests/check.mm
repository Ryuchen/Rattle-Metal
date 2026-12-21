#include "mask_cases.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Half = _Float16;

void check_argmax(GPU& gpu, bool partitioned) {
    constexpr unsigned width = 248320;
    vector<Half> logits(width * 4, -7);
    logits[width + 31] = logits[width + 1024] = 2;
    logits[2 * width + 1023] = logits[2 * width + 2047] = -1;
    logits.back() = 12;
    vector<unsigned> expected;
    for (auto row = logits.begin(); row != logits.end(); row += width)
        expected.push_back(max_element(row, row + width) - row);
    auto out = gpu.output(4 * sizeof(unsigned));
    gpu.run(@"top_token", {4, 1, 1}, 1024, {gpu.input(logits), out});
    compare("argmax", out, expected);
    if (partitioned) {
        auto pairs = gpu.output(4 * 32 * 2 * sizeof(unsigned));
        gpu.run(@"top_token", {4, 32, 1}, 1024, {gpu.input(logits), pairs});
        auto values = static_cast<const unsigned*>(pairs.contents);
        for (unsigned row = 0; row < 4; ++row) {
            for (unsigned part = 0; part < 32; ++part) {
                unsigned id = 1024 * part;
                for (unsigned i = id; i < width; i += 1024 * 32)
                    for (unsigned j = i; j < min(i + 1024, width); ++j)
                        if (logits[row * width + j] > logits[row * width + id]) id = j;
                unsigned slot = (row * 32 + part) * 2;
                float score;
                memcpy(&score, values + slot + 1, sizeof(float));
                if (values[slot] != id || score != logits[row * width + id])
                    throw runtime_error("Partition argmax mismatch");
            }
        }
    }
    puts("PASS argmax: full vocabulary, ties within and across SIMD groups");
}

void check_routing(GPU& gpu) {
    vector<Half> logits(3 * 256);
    for (unsigned i = 0; i < 256; ++i) {
        logits[256 + i] = i % 17 == 0 ? 3 : -2;
        logits[512 + i] = Half(int((i * 73) % 256) - 255) / 8;
    }
    vector<unsigned> ids;
    vector<Half> weights;
    for (auto row = logits.begin(); row != logits.end(); row += 256) {
        double peak = *max_element(row, row + 256);
        double total = 0;
        for (int i = 0; i < 256; ++i) total += exp(double(row[i]) - peak);
        vector<pair<Half, unsigned>> ranked;
        for (unsigned i = 0; i < 256; ++i)
            ranked.emplace_back(Half(exp(double(row[i]) - peak) / total), i);
        sort(ranked.begin(), ranked.end());
        Half sum = 0;
        for (auto it = ranked.end() - 8; it != ranked.end(); ++it) sum += it->first;
        for (auto it = ranked.end() - 8; it != ranked.end(); ++it) {
            ids.push_back(it->second);
            weights.push_back(it->first / sum);
        }
    }
    auto indices = gpu.output(ids.size() * sizeof(unsigned));
    auto scores = gpu.output(weights.size() * sizeof(Half));
    gpu.run(@"select_eight", {1, 3, 1}, 32, {gpu.input(logits), indices, scores});
    compare("MoE expert", indices, ids);
    compare("MoE weight", scores, weights);
    puts("PASS MoE top-8: tied, cutoff ties and distinct probabilities");
}

void check_cache(GPU& gpu) {
    constexpr unsigned start = 127, count = 4, capacity = 256;
    for (unsigned width : {136, 256}) {
        for (bool reuse : {false, true}) {
            unsigned oldRows = reuse ? capacity : 128;
            vector<uint16_t> old(2 * oldRows * width), rows(2 * count * width);
            iota(old.begin(), old.end(), 1);
            for (size_t i = old.size() / 2; i < old.size(); ++i) old[i] ^= 0x4000;
            iota(rows.begin(), rows.end(), 5000);
            vector<uint16_t> expected(2 * capacity * width);
            for (unsigned head = 0; head < 2; ++head) {
                auto dst = expected.begin() + head * capacity * width;
                copy_n(old.begin() + head * oldRows * width, (reuse ? capacity : start) * width, dst);
                copy_n(rows.begin() + head * count * width, count * width, dst + start * width);
            }
            auto input = gpu.input(old);
            auto out = reuse ? input : gpu.output(expected.size() * sizeof(uint16_t));
            gpu.run(@"cache_rows", {1, reuse ? count : capacity, 2}, width,
                    {input, gpu.input(rows), out}, {start, count, capacity, oldRows * width, width,
                                                   reuse ? start : 0, count * width, width});
            compare("KV width=" + to_string(width) + (reuse ? " reuse" : " growth"), out, expected);
            if (!reuse) compare("original snapshot", input, old);
        }
    }
    puts("PASS KV cache: two heads, FP16/packed rows, growth and in-place overwrite");
}

void check_quant(GPU& gpu) {
    vector<Half> x(4 * 256);
    for (int i = 0; i < 256; ++i) {
        x[256 + i] = Half((i % 32 - 16) * (i / 32 + 1) * 0.375f);
        x[512 + i] = Half(i % 32 == 31 ? 127.f : (i % 32 - 16) + 0.5f);
        x[768 + i] = Half((i % 32 - 16) * 0x1p-14f);
    }
    vector<uint8_t> packed(4 * 272);
    for (int row = 0; row < 4; ++row) {
        for (int group = 0; group < 8; ++group) {
            auto values = x.begin() + row * 256 + group * 32;
            float peak = 0;
            for (int i = 0; i < 32; ++i) peak = max(peak, abs(float(values[i])));
            Half scale = Half(max(peak / 127.f, 0x1p-14f));
            memcpy(&packed[row * 272 + 256 + 2 * group], &scale, sizeof(scale));
            for (int i = 0; i < 32; ++i) {
                float rounded = nearbyintf(float(values[i]) / float(scale));
                packed[row * 272 + group * 32 + i] = int8_t(clamp(rounded, -127.f, 127.f));
            }
        }
    }
    auto out = gpu.output(packed.size());
    gpu.run(@"kv_pack", {4, 1, 1}, 256, {gpu.input(x), out});
    compare("INT8 KV bytes", out, packed);
    puts("PASS INT8 KV: scale floor, signed values, ties to even and FP16 scale bytes");
}

void check_rollback(GPU& gpu) {
    constexpr unsigned width = 8192;
    vector<uint16_t> previous(3 * width), window(4 * width);
    iota(previous.begin(), previous.end(), 1);
    iota(window.begin(), window.end(), 25000);
    for (unsigned keep : {1, 2}) {
        auto expected = previous;
        for (unsigned i = 0; i < keep; ++i) {
            expected.erase(expected.begin(), expected.begin() + width);
            expected.insert(expected.end(), window.begin() + i * width, window.begin() + (i + 1) * width);
        }
        for (uint16_t poison : {0x3555, 0xaaaa}) {
            auto proposed = window;
            fill(proposed.begin() + keep * width, proposed.end(), poison);
            auto out = gpu.output(expected.size() * sizeof(uint16_t));
            gpu.run(@"accepted_history", {24, 1, 1}, 256,
                    {gpu.input(previous), gpu.input(proposed), gpu.scalar(keep), out});
            compare("GDN keep=" + to_string(keep), out, expected);
        }
    }
    puts("PASS MTP rollback: accepted GDN history independent of rejected rows");
}

void check_gates(GPU& gpu) {
    constexpr unsigned tokens = 3;
    vector<Half> a(tokens * 32), b(a.size()), bias(32), log_a(32);
    for (unsigned h = 0; h < 32; ++h) {
        bias[h] = (int(h % 7) - 3) * 0.25f;
        log_a[h] = (int(h % 9) - 4) * 0.125f;
    }
    for (unsigned i = 0; i < a.size(); ++i) {
        a[i] = (int(i % 49) - 24) * 0.75f;
        b[i] = (int(i % 19) - 9) * 0.5f;
    }
    auto decay = gpu.output(a.size() * sizeof(float));
    auto beta = gpu.output(b.size() * sizeof(Half));
    gpu.run(@"gdn_activation", {1, tokens, 1}, 32,
            {gpu.input(log_a), gpu.input(a), gpu.input(bias), gpu.input(b), decay, beta});
    for (unsigned i = 0; i < a.size(); ++i) {
        double x = double(a[i]) + bias[i % 32];
        double expected = exp(-exp(double(log_a[i % 32])) * log1p(exp(x)));
        double gate = 1 / (1 + exp(-double(b[i])));
        if (!(abs(static_cast<float*>(decay.contents)[i] - expected) < 0.001 &&
              static_cast<Half*>(beta.contents)[i] == Half(gate)))
            throw runtime_error("GDN activation mismatch at " + to_string(i));
    }
    vector<Half> query(tokens * 16 * 512, -12), values(tokens * 16 * 256);
    for (unsigned i = 0; i < values.size(); ++i) {
        unsigned row = i / 256;
        query[row * 512 + 256 + i % 256] = b[i % b.size()];
        values[((row % 16) * tokens + row / 16) * 256 + i % 256] = (int(i % 31) - 15) / 16.f;
    }
    auto y = gpu.output(values.size() * sizeof(Half));
    gpu.run(@"gate_heads", {16, tokens, 1}, 256, {gpu.input(query), gpu.input(values), y});
    for (unsigned i = 0; i < values.size(); ++i) {
        Half gate = Half(1 / (1 + exp(-double(b[i % b.size()]))));
        Half expected = Half((int(i % 31) - 15) / 16.0 * gate);
        if (static_cast<Half*>(y.contents)[i] != expected)
            throw runtime_error("Attention gate mismatch at " + to_string(i));
    }
    puts("PASS GDN decay and beta, Attention gate and head layout");
}

void check_layer_kernels(GPU& gpu) {
    for (unsigned width : {128, 256}) {
        vector<Half> x(3 * 2 * width);
        vector<float> freq(32);
        freq[4] = 0x1.111aeep-3f;
        unsigned i = 4 * width;
        x[i + 4] = -0x1.3p+1f;
        x[i + 36] = -0x1.06cp+1f;
        x[i + 79] = 7;
        auto y = gpu.output(x.size() * sizeof(Half));
        gpu.run(@"rotate_heads", {3, 2, 1}, width,
                {gpu.input(x), gpu.input(freq), gpu.scalar(62), gpu.scalar(4), y});
        auto out = static_cast<Half*>(y.contents);
        if (out[i + 36] != 0x1.1e4p-2f || out[i + 79] != 7 || out[36] != 0)
            throw runtime_error("RoPE fused rounding or head offset mismatch");
    }
    constexpr unsigned count = 3, heads = 32, width = 128, row = heads * width;
    vector<Half> q(count * row / 2), k(q.size()), v(count * row);
    vector<float> decay(count * heads, 0.5f), initial(row * width);
    vector<Half> beta(count * heads, 0.5f), expected(v.size());
    vector<float> history(count * initial.size());
    for (unsigned i = 0; i < q.size(); i += width) q[i + 5] = k[i + 5] = 1;
    for (unsigned i = 0; i < row; ++i) {
        float state = int(i % 7) - 3;
        initial[i * width + 5] = state;
        for (unsigned t = 0; t < count; ++t) {
            unsigned j = t * row + i;
            v[j] = int(j % 17) - 8;
            state = 0.25f * state + 0.5f * v[j];
            expected[j] = state;
            history[j * width + 5] = state;
        }
    }
    for (unsigned save : {0, 1}) {
        auto output = gpu.output(v.size() * sizeof(Half));
        auto states = gpu.output((save ? history.size() : initial.size()) * sizeof(float));
        gpu.run(@"gdn_update", {1, 32, 32}, 32,
                {gpu.input(q), gpu.input(k), gpu.input(v), gpu.input(decay), gpu.input(beta),
                 gpu.input(initial), gpu.scalar(count), gpu.scalar(save), output, states}, {}, 4);
        compare("GDN update", output, expected);
        if (save) compare("GDN checkpoints", states, history);
        else compare("GDN last state", states, vector<float>(history.end() - initial.size(), history.end()));
    }
    vector<Half> delta(count * row), z(delta.size()), weights(width), gated(delta.size());
    for (unsigned i = 0; i < width; ++i) weights[i] = (i % 9) / 8.0f;
    for (unsigned i = 0; i < delta.size(); ++i) {
        delta[i] = (i / width) % 2 ? -2 : 2;
        gated[i] = delta[i] * weights[i % width] / 4;
    }
    auto output = gpu.output(delta.size() * sizeof(Half));
    gpu.run(@"gdn_gate", {1, 2, count}, 32,
            {gpu.input(delta), gpu.input(z), gpu.input(weights), output}, {}, 16);
    compare("GDN normalization and gate", output, gated);
    puts("PASS RoPE rounding and strides, GDN recurrence, checkpoints and normalization");
}

void check_quant_tiles(GPU& gpu) {
    constexpr unsigned m = 73, n = 104, k = 512;
    vector<Half> x(m*k), scale(n*k/64), bias(scale.size()), expected(m*n);
    vector<unsigned char> packed(n*k*3/8);
    for (unsigned i = 0; i < x.size(); ++i) x[i] = int(i % 5) - 2;
    for (unsigned i = 0; i < scale.size(); ++i) {
        scale[i] = (i%3+1)*0.25f;
        bias[i] = int(i%7)-3;
    }
    for (unsigned i = 0; i < n*k; ++i) {
        unsigned code = (i*3+i/13)%8;
        for (unsigned bit = 0; bit < 3; ++bit)
            packed[(3*i+bit)/8] |= ((code>>bit)&1) << ((3*i+bit)%8);
        float weight = code*float(scale[i/64])+bias[i/64];
        for (unsigned row = 0; row < m; ++row)
            expected[row*n+i/k] += weight*x[row*k+i%k];
    }
    auto y = gpu.output(expected.size()*sizeof(Half));
    auto a = gpu.input(x), b = gpu.input(packed), s = gpu.input(scale), z = gpu.input(bias);
    gpu.run(@"prompt_gemm", {2, 2, 1}, 256, {a, b, s, z, gpu.input(vector<unsigned>{m,n,k,k,1}), y});
    compare("3-bit tile with partial rows and columns", y, expected);
    auto short_out = gpu.output(y.length);
    gpu.run(@"prompt_matrix", {n/8, (m+7)/8, 1}, 128, {a, b, s, z, gpu.scalar(k), gpu.scalar(m), short_out});
    compare("3-bit striped projection", short_out, expected);
}

void check_prompt_delta(GPU& gpu, unsigned count) {
    constexpr unsigned width = 32*128;
    vector<Half> keys(count*width/2), values(count*width), beta(count*32, 1);
    vector<float> decay(count*32, 1), initial(width*128), expected(initial.size());
    for (unsigned i = 5; i < keys.size(); i += 128) keys[i] = 1;
    for (unsigned i = 0; i < values.size(); ++i) values[i] = int(i%13)-6;
    for (unsigned i = 0; i < width; ++i) expected[i*128+5] = values[(count-1)*width+i];
    auto out = gpu.output(values.size()*sizeof(Half)), state = gpu.output(initial.size()*sizeof(float));
    auto k = gpu.input(keys);
    gpu.run(@"prompt_delta", {1,4,32}, 32, {k,k,gpu.input(values),gpu.input(decay),
            gpu.input(beta),gpu.input(initial),gpu.scalar(count),out,state}, {}, 4);
    compare("GDN output", out, values);
    compare("GDN final state", state, expected);
}

void check_sparse_tiles(GPU& gpu) {
    constexpr unsigned rows = 2, length = 2052, width = 256, stride = length*width;
    vector<Half> q(16*rows*width), keys(2*stride), values(keys.size()), expected(q.size());
    vector<unsigned> selected(rows*512);
    for (unsigned i = 0; i < selected.size(); ++i) selected[i] = i%512;
    for (unsigned head = 0; head < 2; ++head) {
        for (unsigned j = 0; j < width; ++j) {
            Half tail = (head+1)*(j%7+1);
            for (unsigned i = 2048; i < length; ++i) values[head*stride+i*width+j] = tail;
            for (unsigned h = 0; h < 8; ++h)
                expected[(head*8+h)*rows*width+j] = 3.f*tail/2051;
        }
    }
    auto y = gpu.output(expected.size()*sizeof(Half));
    auto dims = gpu.input(vector<unsigned>{rows, length-rows, stride, width, stride, width});
    gpu.run(@"indexed_attention", {rows,2,1}, 128,
            {gpu.input(q),gpu.input(keys),gpu.input(values),gpu.input(selected),dims,y});
    compare("512 selected blocks with and without a causal tail", y, expected);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            GPU gpu(@"metal/operators.metal");
            printf("Metal device: %s\n", gpu.device.name.UTF8String);
            mask_cases([&](unsigned start, unsigned n, unsigned stride, const auto& blocks, const auto& expected) {
                auto out = gpu.output(expected.size());
                gpu.run(@"causal_mask", {1, n, 1}, 512, {gpu.input(blocks), gpu.scalar(start), gpu.scalar(stride), out});
                compare("QSA start=" + to_string(start) + " rows=" + to_string(n), out, expected);
            });
            auto check = [](GPU& device, bool partitioned) {
                check_argmax(device, partitioned);
                check_routing(device);
                check_cache(device);
                check_quant(device);
                check_rollback(device);
            };
            check(gpu, false);
            bool layers = argc > 1 && string(argv[1]) == "--layers";
            for (int i = layers ? 2 : 1; i < argc; ++i) {
                printf("Generated kernels: %s\n", argv[i]);
                GPU generated([NSString stringWithUTF8String:argv[i]]);
                check(generated, true);
                check_gates(generated);
                if (layers) {
                    check_layer_kernels(generated);
                    check_quant_tiles(generated);
                    for (unsigned count : {7u, 8u, 9u, 23u}) check_prompt_delta(generated, count);
                    check_sparse_tiles(generated);
                    puts("PASS 3-bit products, GDN prompt tail and indexed attention");
                }
            }
        } catch (const exception& error) {
            fprintf(stderr, "FAIL %s\n", error.what());
            return 1;
        }
    }
}
