#include "gpu.h"
#include "qsa.h"
#include <array>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        try {
            GPU gpu([NSString stringWithUTF8String:argv[1]]);
            vector<array<unsigned, 2>> inputs;
            for (unsigned block = 0; block < 65536; ++block)
                for (unsigned lane = 0; lane < 4; ++lane) inputs.push_back({block, lane});
            inputs.insert(inputs.end(), {{0x3fffffffu, 3}, {0x3fffffffu, 4}, {0x40000000u, 0}, {~0u, 3}});
            auto output = gpu.output(inputs.size() * sizeof(ScalarResult));
            gpu.run(@"columns", {inputs.size() / 4, 1, 1}, 4, {gpu.input(inputs), output});
            auto results = static_cast<const ScalarResult*>(output.contents);
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto [block, lane] = inputs[i];
                auto cpu = evaluate(block, lane);
                uint64_t col = uint64_t(block) * 4 + lane;
                unsigned valid = col <= UINT32_MAX;
                unsigned expected = valid ? unsigned(col) : 0;
                if (cpu.valid != valid || results[i].valid != valid ||
                    cpu.value != expected || results[i].value != expected)
                    throw runtime_error("QSA column mismatch at input " + to_string(i));
            }
            printf("PASS %zu QSA columns including overflow on ARM64 and %s\n",
                   inputs.size(), gpu.device.name.UTF8String);
        } catch (const exception& error) {
            fprintf(stderr, "FAIL %s\n", error.what());
            return 1;
        }
    }
}
