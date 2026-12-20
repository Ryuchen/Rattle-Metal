#pragma once
#include "gpu.h"
#include <cstdio>

template<class Test>
void mask_cases(Test test, unsigned padding = 0) {
    unsigned calls = 0, checked = 0;
    for (unsigned start : {2045, 2047, 2048, 2051, 4095, 8191, 16384, 65536, 262140}) {
        for (unsigned n : {1, 2, 3, 4, 7, 15}) {
            if (start + n > 262144) continue;
            unsigned stride = start + n + padding;
            vector<unsigned> blocks(n * 512);
            vector<uint8_t> expected(n * stride);
            for (unsigned i = 0; i < n; ++i) {
                unsigned limit = start + i + 1, full = limit / 4;
                vector<uint8_t> selected(full + 1);
                for (unsigned j = 0; j < 512; ++j) {
                    unsigned block = ((padding ? j * full / 512 : j) + 13 * i + 7) % full;
                    blocks[i * 512 + j] = block;
                    selected[block] = 1;
                }
                for (unsigned c = 0; c < limit; ++c)
                    expected[i * stride + c] = limit < 2048 || c / 4 == full || selected[c / 4];
            }
            test(start, n, stride, blocks, expected);
            ++calls;
            checked += expected.size();
        }
    }
    printf("PASS QSA mask: %u dispatches, %u bytes\n", calls, checked);
}
