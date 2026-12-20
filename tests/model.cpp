#include "base.h"
#include <numeric>

static MTL::ComputePipelineState* expected_mask;
static unsigned mask_calls;

static void record_pipeline(MTL::ComputePipelineState* pipeline) {
    if (pipeline == expected_mask) ++mask_calls;
}

#include "gabbro_mask.h"
using rattle_metal::MaskReplay;

static optional<MaskReplay> replacement;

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

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    studio_host();
    ifstream file(argv[1]);
    string source(istreambuf_iterator<char>{file}, {});
    auto candidate = native::Library(source).pipeline("causal_mask");
    check_views(candidate);
    if (argc == 2) return 0;
    Weights weights(argv[2]);
    vector<int> prompt(2048);
    iota(prompt.begin(), prompt.end(), 1000);
    auto run = [&] {
        Session session(weights);
        session.prompt_length = 2056;
        gbr::eval(session.forward(prompt));
        mask_calls = 0;
        auto hidden = snapshot(session.forward({310, 311, 312, 313, 314, 315, 316}));
        if (!mask_calls) throw runtime_error("QSA mask was not dispatched");
        vector<vector<unsigned char>> logits;
        for (int token = 317; token <= 321; ++token)
            logits.push_back(snapshot(session.predict(session.forward({token}), weights.root)));
        if (session.model_replays != 2)
            throw runtime_error("expected two full decode graph replays");
        return make_pair(std::move(hidden), std::move(logits));
    };
    auto baseline = run();
    unsigned calls = mask_calls;
    replacement.emplace(candidate);
    expected_mask = candidate.get();
    auto generated = run();
    if (mask_calls != calls || replacement->captures != 1 || replacement->replays + 1 != calls)
        throw runtime_error("QSA graph dispatch count changed");
    if (baseline.first != generated.first) throw runtime_error("QSA hidden states differ");
    if (baseline.second != generated.second) throw runtime_error("Decode logits differ");
    printf("PASS QSA model: %u dispatches per kernel, 1 mask capture, %u mask replays, "
           "2 full decode replays, %zu hidden bytes and %zu logits bytes identical\n",
           calls, replacement->replays, baseline.first.size(), baseline.second.size() * baseline.second.front().size());
}
