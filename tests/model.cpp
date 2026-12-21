#include "base.h"
#include <numeric>
#include <random>

static MTL::ComputePipelineState *expected_mask, *original_pick, *original_mask;
static bool original;
static unsigned mask_calls, picks, old_masks;

static void record_pipeline(MTL::ComputePipelineState* pipeline) {
    if (pipeline == expected_mask) ++mask_calls;
    if (pipeline == original_pick) ++picks;
    if (pipeline == original_mask) ++old_masks;
}

#include "gabbro_mask.h"
using rattle_metal::MaskReplay;

#include "decode.h"
#include "host.h"

static vector<unsigned char> snapshot(const A& value) {
    auto x = gbr::contiguous(value);
    gbr::eval(x);
    auto data = x.data<unsigned char>();
    return {data, data + x.nbytes()};
}

static void check_views(const NS::SharedPtr<MTL::ComputePipelineState>& candidate) {
    MaskReplay replay(candidate);
    expected_mask = candidate.get();
    mask_calls = 0;
    auto check = [&](int n, int start, int stride, int pad, bool transpose) {
        int width = MaskLayout::width;
        int pitch = (transpose ? n : width) + pad;
        int height = transpose ? width : n;
        vector<unsigned> backing((height + 2) * pitch, UINT32_MAX);
        vector<unsigned> blocks(n * width);
        for (int i = 0; i < n; ++i) {
            unsigned full = (start + i + 1) / 4;
            for (int j = 0; j < width; ++j) {
                unsigned block = (j + 11 * i + start) % full;
                blocks[i * width + j] = block;
                backing[(1 + (transpose ? j : i)) * pitch + (transpose ? i : j)] = block;
            }
        }
        A storage(backing.begin(), {height + 2, pitch}, gbr::uint32);
        auto view = gbr::slice(storage, {1, 0}, {height + 1, pitch - pad});
        if (transpose) view = gbr::transpose(view, {1, 0});
        auto output = replay.run(view, start, stride);
        if (output.inputs().front().id() != view.id()) throw runtime_error("QSA view copied");
        vector<uint8_t> expected(n * stride);
        causal_mask(blocks, start, stride, expected);
        if (output.shape() != gbr::Shape{1, 1, n, stride} || output.dtype() != gbr::bool_ ||
            snapshot(output) != expected)
            throw runtime_error("replayed mask differs");
        if (view.buffer().metal() != storage.buffer().metal() || view.offset() != pitch * sizeof(unsigned) ||
            memcmp(storage.data<unsigned>(), backing.data(), storage.nbytes()))
            throw runtime_error("incorrect view offset or modified input");
        auto crop = gbr::slice(output, {0, 0, 1, 3}, {1, 1, n, start + n});
        vector<uint8_t> cropped;
        for (int i = 1; i < n; ++i)
            cropped.insert(cropped.end(), expected.begin() + i * stride + 3,
                           expected.begin() + i * stride + start + n);
        if (snapshot(crop) != cropped || crop.offset() != size_t(stride + 3))
            throw runtime_error("incorrect mask output view");
    };
    vector<unsigned> small(7 * MaskLayout::width);
    A source(small.begin(), {7, int(MaskLayout::width)}, gbr::uint32);
    // Drop the first lazy result before encoding, then rebind the graph to a different tensor.
    replay.run(source, 2040, 4112);
    if (mask_calls) throw runtime_error("discarded graph executed");
    check(7, 2045, 4112, 0, false);
    auto outside = gbr::view(source, source.shape(), source.strides(), 1);
    try {
        replay.run(outside, 4095, 4112);
        throw runtime_error("accepted an out-of-range QSA view");
    } catch (const invalid_argument& error) {
        if (string(error.what()) != "QSA view outside storage") throw;
    }
    check(7, 4095, 4112, 13, false);
    check(7, 4096, 4112, 3, true);
    check(7, 2051, 4112, 0, false);
    check(7, 2051, 2058, 0, false);
    check(5, 2051, 2058, 0, false);
    if (replay.captures != 3 || replay.replays != 4 || mask_calls != 6)
        throw runtime_error("unexpected view graph reuse");
    puts("PASS QSA graph: 3 captures, 4 replays, 1 discarded, 6 dispatches, offset, padded, transposed and cropped views");
}

static void check_fusion(const NS::SharedPtr<MTL::ComputePipelineState>& candidate) {
    MaskReplay replay(candidate);
    constexpr int n = 7, width = 1026, stride = 4112;
    expected_mask = native::top_mask_plan(n)->steps.front().kernel.get();
    mask_calls = 0;
    auto check = [&](int start, int row_step, int col_step) {
        vector<float> data(4 + (n - 1) * row_step + (width - 1) * col_step, 1000.f);
        vector<unsigned> blocks(n * MaskLayout::width);
        for (int row = 0; row < n; ++row) {
            vector<pair<float, unsigned>> ranked;
            for (int j = 0; j < (start + row + 1) / 4; ++j) {
                float score = row ? (17 * j + row * 3) % 31 : 1;
                data[3 + row * row_step + j * col_step] = score;
                ranked.emplace_back(score, j);
            }
            sort(ranked.rbegin(), ranked.rend());
            for (size_t j = 0; j < min<size_t>(ranked.size(), MaskLayout::width); ++j)
                blocks[row * MaskLayout::width + j] = ranked[j].second;
        }
        A storage(data.begin(), {int(data.size())}, gbr::float32);
        auto scores = gbr::view(storage, {n, width}, {row_step, col_step}, 3);
        auto output = replay.run(scores, start, stride);
        auto plan = dynamic_cast<native::Plan*>(output.primitive_ptr().get());
        if (!plan || plan->steps.size() != 1 || !plan->offsets.empty() ||
            plan->steps.front().kernel.get() != expected_mask || output.inputs().front().id() != scores.id())
            throw runtime_error("expected a single dispatch reading the original score view");
        vector<uint8_t> expected(n * stride);
        causal_mask(blocks, start, stride, expected);
        if (snapshot(output) != expected || memcmp(storage.data<float>(), data.data(), storage.nbytes()))
            throw runtime_error("fused mask differs or modified scores");
        return scores;
    };
    check(2045, width, 1);
    check(4095, 2 * width + 5, 2);
    auto scores = check(4097, 1, n + 3);
    try {
        replay.run(scores, 4 * (width + 1) - n, stride);
        throw runtime_error("replayed with a missing score in the last row");
    } catch (const invalid_argument& error) {
        if (string(error.what()) != "unexpected QSA input") throw;
    }
    if (replay.captures != 1 || replay.replays != 2 || mask_calls != 3)
        throw runtime_error("unexpected fused graph reuse");
    puts("PASS Top-512 + mask: 1 capture, 2 replays, one dispatch, no index buffer, strided scores and ties");
}

static void benchmark() {
    auto pick = native::program::choose_blocks(1).kernel;
    auto mask = native::program::causal_mask(1).kernel;
    auto device = pick->device();
    auto queue = NS::TransferPtr(device->newCommandQueue());
    for (auto [rows, start] : vector<pair<unsigned, unsigned>>{
            {7, 2048}, {128, 1997}, {7, 4096}, {15, 16384}, {7, 65536}, {5, 262139}}) {
        auto fused = native::top_mask_plan(rows)->steps.front().kernel;
        unsigned stride = start + rows, width = stride / 4, steps[] = {width, 1};
        auto allocate = [&](size_t bytes) {
            auto buffer = NS::TransferPtr(device->newBuffer(bytes, MTL::ResourceStorageModeShared));
            if (!buffer) throw runtime_error("benchmark allocation failed");
            return buffer;
        };
        auto input = allocate(rows * width * sizeof(float)), ids = allocate(rows * 512 * sizeof(unsigned));
        auto before = allocate(rows * stride), after = allocate(rows * stride);
        mt19937 random(42);
        for (size_t i = 0; i < rows * width; ++i)
            static_cast<float*>(input->contents())[i] = float(random()) / 65536;
        auto time = [&](bool candidate) {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            auto command = queue->commandBuffer();
            auto encoder = command->computeCommandEncoder();
            constexpr int repeats = 64;
            for (int i = 0; i < repeats; ++i) {
                encoder->setComputePipelineState(candidate ? fused.get() : pick.get());
                encoder->setBuffer(input.get(), 0, 0);
                encoder->setBytes(&start, sizeof(start), 1);
                encoder->setBytes(&stride, sizeof(stride), 2);
                if (candidate) {
                    encoder->setBytes(steps, sizeof(steps), 3);
                    encoder->setBuffer(after.get(), 0, 4);
                } else {
                    encoder->setBuffer(ids.get(), 0, 3);
                }
                encoder->dispatchThreadgroups({1, rows, 1}, {256, 1, 1});
                encoder->memoryBarrier(MTL::BarrierScopeBuffers);
                if (!candidate) {
                    encoder->setComputePipelineState(mask.get());
                    encoder->setBuffer(ids.get(), 0, 0);
                    encoder->setBuffer(before.get(), 0, 3);
                    encoder->dispatchThreadgroups({1, rows, 1}, {512, 1, 1});
                    encoder->memoryBarrier(MTL::BarrierScopeBuffers);
                }
            }
            encoder->endEncoding();
            command->commit();
            command->waitUntilCompleted();
            if (command->status() != MTL::CommandBufferStatusCompleted)
                throw runtime_error(command->error()->localizedDescription()->utf8String());
            return (command->GPUEndTime() - command->GPUStartTime()) * 1e6 / repeats;
        };
        vector<double> samples[2];
        for (int round = -2; round < 21; ++round) {
            for (int pass = 0; pass < 2; ++pass) {
                bool candidate = (round + pass) % 2 != 0;
                double us = time(candidate);
                if (round >= 0) samples[candidate].push_back(us);
            }
            if (memcmp(before->contents(), after->contents(), rows * stride))
                throw runtime_error("benchmark mask mismatch");
        }
        printf("rows=%u start=%u", rows, start);
        for (auto& group : samples) {
            sort(group.begin(), group.end());
            printf(" median=%.3fus p95=%.3fus", group[10], group[19]);
        }
        puts("");
    }
}

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    studio_host();
    ifstream file(argv[1]);
    string source(istreambuf_iterator<char>{file}, {});
    auto candidate = native::Library(source).pipeline("causal_mask");
    check_views(candidate);
    check_fusion(candidate);
    if (argc == 2) return 0;
    if (string(argv[2]) == "--benchmark") {
        benchmark();
        return 0;
    }
    Weights weights(argv[2]);
    vector<int> prompt(2048);
    iota(prompt.begin(), prompt.end(), 1000);
    auto run = [&] {
        Session session(weights);
        session.prompt_length = 2056;
        gbr::eval(session.forward(prompt));
        mask_calls = picks = old_masks = 0;
        auto hidden = snapshot(session.forward({310, 311, 312, 313, 314, 315, 316}));
        vector<vector<unsigned char>> logits;
        for (int token = 317; token <= 321; ++token)
            logits.push_back(snapshot(session.predict(session.forward({token}), weights.root)));
        if (session.model_replays != 2)
            throw runtime_error("expected two full decode graph replays");
        return make_pair(std::move(hidden), std::move(logits));
    };
    original_pick = native::program::choose_blocks(1).kernel.get();
    original_mask = native::program::causal_mask(1).kernel.get();
    original = true;
    auto baseline = run();
    unsigned calls = old_masks;
    if (!calls || calls != picks || mask_calls) throw runtime_error("original QSA dispatch mismatch");
    original = false;
    auto generated = run();
    if (mask_calls != calls || picks || old_masks) throw runtime_error("fused QSA dispatch mismatch");
    if (baseline.first != generated.first) throw runtime_error("QSA hidden states differ");
    if (baseline.second != generated.second) throw runtime_error("Decode logits differ");
    printf("PASS QSA model: %u original dispatches, %u fused dispatches, "
           "2 full decode replays, %zu hidden bytes and %zu logits bytes identical\n",
           2 * calls, calls, baseline.first.size(), baseline.second.size() * baseline.second.front().size());
}
