#include "mask_cases.h"
#include "mask.metal"
#include <algorithm>
#include <numeric>

static void dispatch_mask(GPU& gpu, Binding blocks, unsigned start, unsigned stride, Binding mask) {
    if (blocks.offset > blocks.buffer.length || mask.offset > mask.buffer.length ||
        blocks.offset % alignof(unsigned) || mask.offset % alignof(unsigned) ||
        (blocks.buffer.length - blocks.offset) % sizeof(unsigned))
        throw invalid_argument("invalid mask binding");
    size_t count = (blocks.buffer.length - blocks.offset) / sizeof(unsigned);
    size_t rows = MaskLayout::rows(count, start, stride, mask.buffer.length - mask.offset);
    if (blocks.buffer == mask.buffer && blocks.offset < mask.offset + rows * stride)
        throw invalid_argument("overlapping mask buffers");
    auto steps = gpu.input(vector<unsigned>{MaskLayout::width, 1});
    gpu.run(@"causal_mask", MaskLayout::grid<MTLSize>(rows), MaskLayout::threads,
            MaskLayout::bind<Binding>(blocks, gpu.scalar(start), gpu.scalar(stride), mask, steps));
}

static void invalid_masks(GPU& gpu) {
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
    auto input = gpu.input(blocks);
    auto mask = gpu.output(output.size());
    auto reject_binding = [&](Binding source, Binding dest, const string& reason) {
        try {
            dispatch_mask(gpu, source, 2047, 2048, dest);
            throw runtime_error("accepted " + reason);
        } catch (const invalid_argument& error) {
            if (reason != error.what()) throw;
        }
        compare("untouched blocks", input, blocks);
        compare("untouched mask", mask, output);
    };
    reject_binding(input, input, "overlapping mask buffers");
    reject_binding({input, 1}, mask, "invalid mask binding");
    reject_binding(input, {mask, 4}, "invalid mask dimensions");
    blocks.back() = 0;
    reject(2048, "invalid mask block");
    blocks.back() = 512;
    reject(2048, "invalid mask block");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        try {
            GPU original(@"metal/operators.metal");
            GPU generated([NSString stringWithUTF8String:argv[1]]);
            invalid_masks(generated);
            for (unsigned padding : {0, 13}) {
                mask_cases([&](unsigned start, unsigned n, unsigned stride, const auto& blocks, const auto& expected) {
                    constexpr unsigned guard = 256;
                    vector<uint8_t> cpu(expected.size() + guard * 2, 0x55);
                    auto reference = cpu;
                    copy(expected.begin(), expected.end(), reference.begin() + guard);
                    causal_mask(blocks, start, stride, span(cpu).subspan(guard, expected.size()));
                    if (cpu != reference) throw runtime_error("ARM64 mask mismatch");
                    auto label = " start=" + to_string(start) + " stride=" + to_string(stride);
                    auto baseline = original.output(reference.size());
                    original.run(@"causal_mask", {1, n, 1}, 512,
                                 {original.input(blocks), original.scalar(start), original.scalar(stride), {baseline, guard}});
                    compare("Gabbro" + label, baseline, reference);
                    auto input = generated.output(guard + blocks.size() * sizeof(unsigned));
                    memcpy(static_cast<uint8_t*>(input.contents) + guard, blocks.data(), blocks.size() * sizeof(unsigned));
                    auto output = generated.output(reference.size());
                    dispatch_mask(generated, {input, guard}, start, stride, {output, guard});
                    compare("generated" + label, output, reference);
                }, padding);
            }
            printf("PASS four-way QSA masks with %u threads, offsets, padding and guards\n", MaskLayout::threads);
        } catch (const exception& error) {
            fprintf(stderr, "FAIL %s\n", error.what());
            return 1;
        }
    }
}
