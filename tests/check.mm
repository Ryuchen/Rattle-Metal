#import <Metal/Metal.h>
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
using Buffer = id<MTLBuffer>;

struct GPU {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;

    GPU() {
        if (!queue) throw runtime_error("No Metal command queue");
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@"metal/operators.metal"
                                                    encoding:NSUTF8StringEncoding error:&error];
        if (!source) throw runtime_error(error.localizedDescription.UTF8String);
        library = [device newLibraryWithSource:source options:nil error:&error];
        if (!library) throw runtime_error(error.localizedDescription.UTF8String);
    }

    Buffer output(size_t bytes) {
        auto buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) throw runtime_error("Metal allocation failed");
        memset(buf.contents, 0x55, bytes);
        return buf;
    }

    template<class T> Buffer input(const vector<T>& values) {
        auto buf = [device newBufferWithBytes:values.data() length:values.size() * sizeof(T)
                                     options:MTLResourceStorageModeShared];
        if (!buf) throw runtime_error("Metal upload failed");
        return buf;
    }

    Buffer scalar(unsigned value) {
        auto buf = output(sizeof(value));
        memcpy(buf.contents, &value, sizeof(value));
        return buf;
    }

    void run(NSString *name, MTLSize groups, unsigned threads, initializer_list<Buffer> buffers,
             initializer_list<unsigned> constants = {}) {
        NSError *error = nil;
        auto fn = [library newFunctionWithName:name];
        if (!fn) throw runtime_error(string("Missing shader: ") + name.UTF8String);
        auto pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) throw runtime_error(error.localizedDescription.UTF8String);
        if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < threads)
            throw runtime_error(string("Unsupported thread layout: ") + name.UTF8String);
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!encoder) throw runtime_error("Metal encoder unavailable");
        [encoder setComputePipelineState:pipeline];
        unsigned slot = 0;
        for (auto buf : buffers) [encoder setBuffer:buf offset:0 atIndex:slot++];
        for (auto value : constants) [encoder setBytes:&value length:sizeof(value) atIndex:slot++];
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            throw runtime_error(command.error.localizedDescription.UTF8String);
    }
};

template<class T>
void compare(const string& name, Buffer output, const vector<T>& expected) {
    if (output.length != expected.size() * sizeof(T)) throw runtime_error(name + " size mismatch");
    auto got = static_cast<const T*>(output.contents);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (memcmp(got + i, &expected[i], sizeof(T)))
            throw runtime_error(name + " element " + to_string(i) + " expected " +
                                to_string(double(expected[i])) + ", got " + to_string(double(got[i])));
    }
}

void check_mask(GPU& gpu) {
    unsigned calls = 0, checked = 0;
    for (unsigned start : {2045, 2047, 2048, 2051, 4095, 8191, 16384, 65536, 262140}) {
        for (unsigned n = 1; n <= 4; ++n) {
            unsigned stride = start + n;
            vector<unsigned> blocks(n * 512);
            vector<uint8_t> expected(n * stride);
            for (unsigned i = 0; i < n; ++i) {
                unsigned limit = start + i + 1, full = limit / 4;
                vector<uint8_t> selected(full + 1);
                for (unsigned j = 0; j < 512; ++j) {
                    unsigned block = (j + 13 * i + 7) % full;
                    blocks[i * 512 + j] = block;
                    selected[block] = 1;
                }
                for (unsigned c = 0; c < limit; ++c)
                    expected[i * stride + c] = limit < 2048 || c / 4 == full || selected[c / 4];
            }
            auto out = gpu.output(expected.size());
            gpu.run(@"causal_mask", {1, n, 1}, 512, {gpu.input(blocks), gpu.scalar(start), gpu.scalar(stride), out});
            compare("QSA start=" + to_string(start) + " rows=" + to_string(n), out, expected);
            ++calls;
            checked += expected.size();
        }
    }
    printf("PASS QSA mask: %u dispatches, %u bytes\n", calls, checked);
}

void check_argmax(GPU& gpu) {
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

int main() {
    @autoreleasepool {
        try {
            GPU gpu;
            printf("Metal device: %s\n", gpu.device.name.UTF8String);
            check_mask(gpu);
            check_argmax(gpu);
            check_routing(gpu);
            check_cache(gpu);
            check_quant(gpu);
            check_rollback(gpu);
        } catch (const exception& error) {
            fprintf(stderr, "FAIL %s\n", error.what());
            return 1;
        }
    }
}
