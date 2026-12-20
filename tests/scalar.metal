#include <metal_stdlib>
using namespace metal;

kernel void columns(device const uint2* inputs, device ScalarResult* results,
                    uint i [[thread_position_in_grid]]) {
    results[i] = evaluate(inputs[i].x, inputs[i].y);
}
