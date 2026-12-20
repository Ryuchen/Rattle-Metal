#include "mask_cases.h"
#include "mask.metal"
#include <algorithm>
#include <numeric>

static void invalid_masks() {
    vector<unsigned> blocks(512);
    iota(blocks.begin(), blocks.end(), 0);
    vector<uint8_t> output(2048, 0x55);
    auto reject = [&](unsigned stride, const string& reason) {
        try {
            causal_mask(blocks, 2047, stride, output);
            throw runtime_error("accepted " + reason);
        } catch (const invalid_argument& error) {
            if (reason != error.what() || output != vector<uint8_t>(2048, 0x55))
                throw runtime_error("invalid mask changed the output or error");
        }
    };
    reject(2049, "invalid mask dimensions");
    blocks.back() = 0;
    reject(2048, "invalid mask block");
    blocks.back() = 512;
    reject(2048, "invalid mask block");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        try {
            invalid_masks();
            GPU original(@"metal/operators.metal");
            GPU generated([NSString stringWithUTF8String:argv[1]]);
            for (unsigned padding : {0, 13}) {
                mask_cases([&](unsigned start, unsigned n, unsigned stride, const auto& blocks, const auto& expected) {
                    constexpr unsigned guard = 256;
                    vector<uint8_t> cpu(expected.size() + guard * 2, 0x55);
                    auto reference = cpu;
                    copy(expected.begin(), expected.end(), reference.begin() + guard);
                    causal_mask(blocks, start, stride, span(cpu).subspan(guard, expected.size()));
                    if (cpu != reference) throw runtime_error("ARM64 mask mismatch");
                    auto dispatch = [&](GPU& gpu, const string& label) {
                        auto output = gpu.output(reference.size());
                        gpu.run(@"causal_mask", {1, n, 1}, 512,
                                {gpu.input(blocks), gpu.scalar(start), gpu.scalar(stride), {output, guard}});
                        compare(label + " start=" + to_string(start) + " stride=" + to_string(stride), output, reference);
                    };
                    dispatch(original, "Gabbro");
                    dispatch(generated, "generated");
                }, padding);
            }
            puts("PASS four-way QSA masks, offsets, padding, guards and invalid inputs");
        } catch (const exception& error) {
            fprintf(stderr, "FAIL %s\n", error.what());
            return 1;
        }
    }
}
