#include "base.h"
#include <numeric>

static MTL::ComputePipelineState* original_mask;
static MTL::ComputePipelineState* replacement;
static unsigned mask_calls;

static auto select_pipeline(MTL::ComputePipelineState* pipeline) {
    if (pipeline != original_mask) return pipeline;
    ++mask_calls;
    return replacement ? replacement : pipeline;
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
    replacement = candidate.get();
    auto generated = run();
    if (mask_calls != calls) throw runtime_error("QSA dispatch count changed");
    if (baseline.first != generated.first) throw runtime_error("QSA hidden states differ");
    if (baseline.second != generated.second) throw runtime_error("Next token logits differ");
    printf("PASS QSA model: %u dispatches per kernel, %zu hidden bytes and %zu logits bytes identical\n",
           calls, baseline.first.size(), baseline.second.size());
}
