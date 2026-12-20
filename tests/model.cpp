#include "base.h"
#include "mask.metal"
#include <numeric>

static MTL::ComputePipelineState* expected_mask;
static NS::SharedPtr<MTL::ComputePipelineState> replacement;
static unsigned mask_calls;

static void record_pipeline(MTL::ComputePipelineState* pipeline) {
    if (pipeline == expected_mask) ++mask_calls;
}

#include "metal_plan.h"

static native::Dispatch mask_dispatch(native::Dispatch original, const A& top, int start) {
    if (!replacement) {
        expected_mask = original.kernel.get();
        return original;
    }
    if (top.ndim() != 2 || top.shape(1) != MaskLayout::width || top.dtype() != gbr::uint32 || start < 0)
        throw invalid_argument("unexpected QSA input");
    size_t n = top.shape(0), stride = size_t(start) + n;
    if (stride > 262144 || MaskLayout::rows(top.size(), start, stride, n * stride) != n)
        throw invalid_argument("unexpected QSA dimensions");
    if (replacement->maxTotalThreadsPerThreadgroup() < MaskLayout::threads)
        throw runtime_error("QSA threadgroup exceeds the pipeline limit");
    return {replacement, MaskLayout::grid<MTL::Size>(n), {MaskLayout::threads, 1, 1},
            MaskLayout::bind(native::in(0), native::in(1), native::in(2), native::out(0))};
}

#include "decode.h"
#include "host.h"

static vector<unsigned char> snapshot(const A& value) {
    auto x = gbr::contiguous(value);
    gbr::eval(x);
    auto data = x.data<unsigned char>();
    return {data, data + x.nbytes()};
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    studio_host();
    Weights weights(argv[1]);
    ifstream file(argv[2]);
    string source(istreambuf_iterator<char>{file}, {});
    auto candidate = native::Library(source).pipeline("causal_mask");
    vector<int> prompt(2048);
    iota(prompt.begin(), prompt.end(), 1000);
    auto run = [&] {
        Session session(weights);
        session.prompt_length = 2056;
        gbr::eval(session.forward(prompt));
        mask_calls = 0;
        auto hidden = snapshot(session.forward({310, 311, 312, 313, 314, 315, 316}));
        if (!mask_calls) throw runtime_error("QSA mask was not dispatched");
        auto logits = snapshot(session.predict(session.forward({317}), weights.root));
        return make_pair(std::move(hidden), std::move(logits));
    };
    auto baseline = run();
    unsigned calls = mask_calls;
    replacement = candidate;
    expected_mask = candidate.get();
    auto generated = run();
    if (mask_calls != calls) throw runtime_error("QSA dispatch count changed");
    if (baseline.first != generated.first) throw runtime_error("QSA hidden states differ");
    if (baseline.second != generated.second) throw runtime_error("Next token logits differ");
    printf("PASS QSA model: %u generated threads, %u dispatches per kernel, %zu hidden bytes and %zu logits bytes identical\n",
           MaskLayout::threads, calls, baseline.first.size(), baseline.second.size());
}
