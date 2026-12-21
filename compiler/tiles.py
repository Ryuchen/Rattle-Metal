# SPDX-License-Identifier: Apache-2.0
# Adapted from Gabbro's prompt and indexed attention Metal kernels.
MATRIX = """
#ifndef RATTLE_TILE_MATRIX
#define RATTLE_TILE_MATRIX
#include <metal_simdgroup_matrix>
using Tile = simdgroup_float8x8;
template<typename A, typename B>
inline Tile tile_mma(A a, B b, Tile acc) {
    simdgroup_multiply_accumulate(acc, a, b, acc);
    return acc;
}
inline Tile tile_pair(float x, float y) {
    Tile a;
    a.thread_elements()[0] = x;
    a.thread_elements()[1] = y;
    return a;
}
#endif
"""

MATH = {
    "zero_tile": ("u32", "make_filled_simdgroup_matrix<float,8,8>(0.f)"),
    "accumulate": ("u32 u32 u32 u32", "tile_mma({0}, {1}, {2})"),
    "sync_group": ("unit", "threadgroup_barrier(mem_flags::mem_threadgroup)"),
}
