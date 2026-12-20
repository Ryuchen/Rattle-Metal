#include "gpu.h"
#include <algorithm>
#include <random>

static void check_top(GPU& gpu) {
    mt19937 random(42);
    constexpr unsigned rows = 9, guard = 256;
    for (unsigned end : {2049, 2055, 3077, 4112, 16385, 64512, 262144}) {
        unsigned start = end - rows, stride = end + 13, pitch = end / 4 + 3;
        vector<float> data(rows * pitch, 1e20f);
        vector<uint8_t> expected(guard + rows * stride + guard, 0x55);
        for (unsigned i = 0; i < rows; ++i) {
            unsigned limit = start + i + 1, valid = limit / 4;
            vector<pair<float, unsigned>> sorted;
            for (unsigned j = 0; j < valid; ++j) {
                float value = i == 0 ? 0.f : i % 2 ? float(random() % 17) : float(random()) / 65536.f;
                data[i * pitch + j] = value;
                sorted.emplace_back(value, j);
            }
            sort(sorted.rbegin(), sorted.rend());
            auto row = expected.begin() + guard + i * stride;
            fill_n(row, stride, 0);
            for (unsigned k = 0; k < min(512u, valid); ++k)
                fill_n(row + 4 * sorted[k].second, 4, 1);
            fill(row + 4 * valid, row + limit, 1);
        }
        auto out = gpu.output(expected.size());
        gpu.run(@"top_mask", {1, rows, 1}, 256, {gpu.input(data), gpu.scalar(start), gpu.scalar(stride),
                gpu.input(vector<unsigned>{pitch, 1}), {out, guard}});
        compare("Top-512 mask end=" + to_string(end), out, expected);
    }
}

static void check_reduce(GPU& gpu) {
    for (unsigned n : {1, 31, 32, 33, 255, 256, 257, 1027}) {
        vector<_Float16> x(n);
        vector<float> y(n);
        float expected = 0;
        for (unsigned j = 0; j < n; ++j) {
            x[j] = _Float16((int(j % 13) - 6) * .125f);
            y[j] = float(j % 17) * .25f;
            expected += float(x[j]) * y[j];
        }
        auto out = gpu.output(sizeof(float));
        gpu.run(@"reduce", {1, 1, 1}, 256, {gpu.input(x), gpu.input(y), gpu.scalar(n), out});
        compare("FP16 x FP32 dot", out, vector<float>{expected});
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    @autoreleasepool {
        GPU top([NSString stringWithUTF8String:argv[1]]);
        GPU reduce([NSString stringWithUTF8String:argv[2]]);
        check_top(top);
        check_reduce(reduce);
        puts("PASS fused Top-512, tails, ties, padding, guards, FP16 x FP32 SIMD reductions");
    }
}
