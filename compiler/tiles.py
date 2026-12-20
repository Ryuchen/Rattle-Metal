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

DELTA = (
    MATRIX
    + """
inline Tile tile_mm(Tile a, Tile b) {
    Tile out;
    simdgroup_multiply(out, a, b);
    return out;
}
inline Tile scale_tile(Tile a, float x, float y) {
    return tile_pair(a.thread_elements()[0]*x, a.thread_elements()[1]*y);
}
inline Tile subtract(Tile a, Tile b) {
    return tile_pair(a.thread_elements()[0]-b.thread_elements()[0],
                     a.thread_elements()[1]-b.thread_elements()[1]);
}
inline void update_state(thread Tile& a, float weight, Tile change) {
    for(uint i=0; i<2; ++i)
        a.thread_elements()[i]=fma(weight,a.thread_elements()[i],change.thread_elements()[i]);
}
template<bool Transpose, uint Stride>
inline Tile read_rows(device const half* x, uint rows, uint r, uint c) {
    Tile tile;
    for (uint i=0; i<2; ++i) {
        uint row=Transpose ? c+i : r, col=Transpose ? r : c+i;
        tile.thread_elements()[i]=row<rows ? float(x[row*Stride+col]) : 0.f;
    }
    return tile;
}
kernel void prompt_delta(device const half* queries, device const half* keys,
    device const half* values, device const float* decay, device const half* beta,
    device const float* initial, constant uint& count, device half* output,
    device float* final_state, uint3 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    Tile state[16];
    threadgroup float cache[32];"""
)

DELTA_OPS = {
    **MATH,
    "multiply": ("u32 u32 u32", "tile_mm({0}, {1})"),
    "scale_tile": ("u32 u32 f32 f32", "scale_tile({0}, {1}, {2})"),
    "subtract": ("u32 u32 u32", "subtract({0}, {1})"),
    "identity_tile": ("u32 u32 u32", "tile_pair(float({0}=={1}), float({0}=={1}+1))"),
    "read_q": (
        "u32 u32 u32 u32 u32",
        "read_rows<false,2048>(queries+{0}, {1}, {2}, {3})",
    ),
    "read_k": ("u32 u32 u32 u32 u32", "read_rows<false,2048>(keys+{0}, {1}, {2}, {3})"),
    "read_kt": ("u32 u32 u32 u32 u32", "read_rows<true,2048>(keys+{0}, {1}, {2}, {3})"),
    "read_v": (
        "u32 u32 u32 u32 u32",
        "read_rows<false,4096>(values+{0}, {1}, {2}, {3})",
    ),
    "load_state": (
        "unit u32 u32",
        "simdgroup_load(state[{0}], initial+{1}, 128, ulong2(0), true)",
    ),
    "store_state": (
        "unit u32 u32",
        "simdgroup_store(state[{0}], final_state+{1}, 128, ulong2(0), true)",
    ),
    "state_tile": ("u32 u32", "state[{0}]"),
    "update_state": ("unit u32 f32 u32", "update_state(state[{0}], {1}, {2})"),
    "log_decay": ("f32 u32", "fast::log(max(decay[{0}],1e-6f))"),
    "read_beta": ("f32 u32", "float(beta[{0}])"),
    "prefix_sum": ("f32 f32", "simd_prefix_inclusive_sum({0})"),
    "store_prefix": ("unit u32 f32", "cache[{0}] = {1}"),
    "read_prefix": ("f32 u32", "cache[{0}]"),
    "sync_simd": ("unit", "simdgroup_barrier(mem_flags::mem_threadgroup)"),
    "exp_fast": ("f32 f32", "fast::exp({0})"),
    "write_pair": (
        "unit u32 u32",
        "*(device half2*)(output+{0}) = half2({1}.thread_elements()[0],{1}.thread_elements()[1])",
    ),
}


GEMM = (
    MATRIX
    + """
struct Dims {uint m,n,k,span,parts;};
#if SPLIT
using Result=float;
#else
using Result=half;
#endif
struct Eight {half4 lo, hi;};
inline Eight read_input(device const half* x, bool valid) {
    if (!valid) return {half4(0),half4(0)};
    return {*(device const half4*)x, *(device const half4*)(x+4)};
}
inline Eight read_eight(device const uchar* packed, uint index, bool valid
#if BITS!=16
    , device const half* scales, device const half* biases
#endif
) {
    auto src=packed+(index/8)*BITS;
#if BITS==16
    return read_input((device const half*)src,valid);
#else
    float scale=scales[index/GROUP],bias=biases[index/GROUP];
    #if BITS==3
    auto bytes=*(device const packed_uchar3*)src;
    uint word=uint(bytes.x)|(uint(bytes.y)<<8)|(uint(bytes.z)<<16);
    ushort4 lo=(ushort4(word)>>ushort4(0,3,6,9))&7;
    ushort4 hi=(ushort4(word>>12)>>ushort4(0,3,6,9))&7;
    half4 w0=fma(half4(lo),half4(scale),half4(bias));
    half4 w1=fma(half4(hi),half4(scale),half4(bias));
    #else
    uint4 lo,hi;
    #if BITS==2
    lo=(uint4(src[0])>>uint4(0,2,4,6))&3;
    hi=(uint4(src[1])>>uint4(0,2,4,6))&3;
    #elif BITS==4
    uint word=*(device const uint*)src;
    lo=(uint4(word)>>uint4(0,4,8,12))&15;
    hi=(uint4(word)>>uint4(16,20,24,28))&15;
    #elif BITS==8
    lo=uint4(*(device const uchar4*)src);
    hi=uint4(*(device const uchar4*)(src+4));
    #else
    uint bits=0;
    #pragma unroll
    for(uint i=0;i<4;i++) bits|=uint(src[i])<<(8*i);
    lo=(uint4(bits)>>uint4(0,BITS,2*BITS,3*BITS))&((1u<<BITS)-1);
    bits>>=4*BITS;
    #pragma unroll
    for(uint i=4;i<BITS;i++) bits|=uint(src[i])<<(8*i-4*BITS);
    hi=(uint4(bits)>>uint4(0,BITS,2*BITS,3*BITS))&((1u<<BITS)-1);
    #endif
    half4 w0=half4(fma(float4(lo),float4(scale),float4(bias)));
    half4 w1=half4(fma(float4(hi),float4(scale),float4(bias)));
    #endif
    return {w0,w1};
#endif
}
inline void stage_pair(threadgroup half* p, Eight pair) {
    *(threadgroup half4*)p=pair.lo;
    *(threadgroup half4*)(p+4)=pair.hi;
}
inline simdgroup_half8x8 half_tile(threadgroup const half* p, uint stride) {
    simdgroup_half8x8 tile;
    tile.thread_elements()[0]=p[0];
    tile.thread_elements()[1]=p[stride];
    return tile;
}
static_assert(GEMM_TILE==32 || GEMM_TILE==64);
#ifdef EXPERT_GATE
constant constexpr uint panels=2;
#else
constant constexpr uint panels=GEMM_TILE/32;
#endif
struct WeightTiles {simdgroup_half8x8 v[panels];};
struct Products {Tile v[panels];};
inline Products zero_products() {
    Products out;
    for (uint i=0; i<panels; ++i)
        out.v[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    return out;
}
inline WeightTiles load_weights(threadgroup const half* p) {
    WeightTiles out;
    for (uint i=0; i<panels; ++i) out.v[i]=half_tile(p+i*32*40,40);
    return out;
}
inline Products tile_mma(simdgroup_half8x8 a, WeightTiles b, Products acc) {
    for (uint i=0; i<panels; ++i) acc.v[i]=tile_mma(a,b.v[i],acc.v[i]);
    return acc;
}
inline Result projection_result(float x){
#if defined(HC_ACTIVATE) && !SPLIT
    return hc_epilogue(half(x));
#else
    return Result(x);
#endif
}
inline void store_product(device Result* output, uint index, uint column, uint cols, Products acc, uint lane) {
    #ifdef EXPERT_GATE
    half gate=half(acc.v[0].thread_elements()[lane]);
    half up=half(acc.v[1].thread_elements()[lane]);
    output[index]=(gate*gabbro_mlx_sigmoid(gate))*up;
    #else
    output[index]=projection_result(acc.v[0].thread_elements()[lane]);
    #endif
    #if GEMM_TILE==64
    if (column+32<cols) output[index+32]=projection_result(acc.v[1].thread_elements()[lane]);
    #endif
}
kernel void prompt_gemm(device const half* x,device const uchar* packed,
#if BITS!=16
    device const half* scales,device const half* biases,
#endif
    constant Dims& d,
#ifdef EXPERTS
    device const int* blocks,device const int* count,device const uint* tokens,
#endif
    device Result* output,uint3 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]){
    threadgroup half lhs[GEMM_TILE*40],rhs[panels*32*40];
    uint first=tile.y*GEMM_TILE,limit=d.m;
#ifdef EXPERTS
    if(tile.y>=uint(count[0])) return;
    first=blocks[3*tile.y];
    uint expert=blocks[3*tile.y+1];
    limit=first+blocks[3*tile.y+2];
    uint start=expert*d.n*d.k;
    #ifdef EXPERT_GATE
    start*=2;
    #endif
    packed+=start/8*BITS;
    scales+=start/GROUP;
    biases+=start/GROUP;
#endif
    uint length=d.span;
#if BITS==16
    if(tile.z+1==d.parts) length=d.k-tile.z*d.span;
    #define READ8(i,valid) read_eight(packed,i,valid)
#else
    #ifdef EXPERT_GATE
    struct Pair { Eight gate,up; };
    #define READ8(i,valid) Pair{read_eight(packed,i,valid,scales,biases),read_eight(packed,i+d.n*d.k,valid,scales,biases)}
    #else
    #define READ8(i,valid) read_eight(packed,i,valid,scales,biases)
    #endif
#endif
#ifdef EXPERT_GATE
    #define STAGE(p,v) stage_pair(p,(v).gate); stage_pair(p+32*40,(v).up)
#else
    #define STAGE(p,v) stage_pair(p,v)
#endif
#ifdef EXPERTS
    #define INPUT_ROW(i) (d.k==2048 ? tokens[i] : (i))
#else
    #define INPUT_ROW(i) (i)
#endif"""
)

GEMM_OPS = {
    **MATH,
    "zero_tile": ("u32", "zero_products()"),
    "min_index": ("u32 u32 u32", "min({0}, {1})"),
    "input_row": ("u32 u32", "INPUT_ROW({0})"),
    "read_eight": ("u32 u32 bool", "READ8({0}, {1})"),
    "stage_weights": ("unit u32 u32", "STAGE(rhs+{0}, {1})"),
    # Quantized splits span whole 32/64/128-element groups. Only FP16 can end mid-tile.
    "read_input": ("u32 u32 bool", "read_input(x+{0}, BITS!=16 || {1})"),
    "stage_input": ("unit u32 u32", "stage_pair(lhs+{0}, {1})"),
    "left": ("u32 u32", "half_tile(lhs+{0}, 1)"),
    "right": ("u32 u32", "load_weights(rhs+{0})"),
    "store_element": (
        "unit u32 u32 u32 u32",
        "store_product(output, {0}, {1}, d.n, {2}, {3})",
    ),
}

SHORT = (
    MATRIX
    + """
kernel void prompt_matrix(device const half* x,device const uchar* weights,
    device const half* scales,device const half* biases,device const uint& K,
    device const uint& rows,device half* y,uint3 tile [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],uint lane [[thread_index_in_simdgroup]],
    uint stripe [[simdgroup_index_in_threadgroup]]){
    Tile a,b;
    threadgroup float2 sums[128];"""
)

SHORT_OPS = {
    **MATH,
    "read_byte": ("u32 u32", "uint(weights[{0}])"),
    "affine": ("f32 u32 u32", "fma(float({1}),float(scales[{0}]),float(biases[{0}]))"),
    "put_weight": ("unit u32 f32", "a.thread_elements()[{0}] = {1}"),
    "put_input": ("unit u32 f32", "b.thread_elements()[{0}] = {1}"),
    "weights_tile": ("u32", "a"),
    "input_tile": ("u32", "b"),
    "read_input": ("f32 u32", "float(x[{0}])"),
    "store_sum": (
        "unit u32 u32",
        "sums[{0}] = float2({1}.thread_elements()[0],{1}.thread_elements()[1])",
    ),
    "read_sum": ("f32 u32 u32", "sums[{0}][{1}]"),
    "write_output": ("unit u32 f32", "y[{0}] = half({1})"),
}

SPARSE = (
    MATRIX
    + """
inline simdgroup_half8x8 load_pair(half2 x) {
    simdgroup_half8x8 tile;
    tile.thread_elements()[0]=x.x;
    tile.thread_elements()[1]=x.y;
    return tile;
}
inline float2 elements(Tile x) {
    return float2(x.thread_elements()[0],x.thread_elements()[1]);
}
struct Layout {uint rows,start,kh,ks,vh,vs;};
[[max_total_threads_per_threadgroup(128)]]
kernel void indexed_attention(device const half* q, device const half* k, device const half* v,
    device const uint* selected, constant Layout& d, device half* out,
    uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {
    k+=tile.y*d.kh;
    v+=tile.y*d.vh;
    threadgroup uint rows[64];
    threadgroup float2 exchange[256];
    Tile score[8], result[8];
    simdgroup_half8x8 key;"""
)

SPARSE_OPS = {
    **MATH,
    "selected_id": ("u32 u32", "selected[{0}]"),
    "set_row": ("unit u32 u32", "rows[{0}] = {1}"),
    "row_at": ("u32 u32", "rows[{0}]"),
    "read_query": ("u32 u32", "load_pair(*(device const half2*)(q+{0}))"),
    "key_element": (
        "unit u32 u32 u32 u32",
        "key.thread_elements()[{0}] = {1}<{3} ? kv_read(k+{1}*d.ks,{2}) : 0.h",
    ),
    "key_tile": ("u32", "key"),
    "read_value": (
        "u32 u32 u32 u32",
        "load_pair({0}<{2} ? kv_pair(v+{0}*d.vs,{1}) : half2(0))",
    ),
    "get_score": ("u32 u32", "score[{0}]"),
    "set_score": ("unit u32 u32", "score[{0}] = {1}"),
    "publish": ("unit u32 u32", "exchange[{0}] = elements({1})"),
    "shared_score": ("u32 u32", "tile_pair(exchange[{0}].x,exchange[{0}].y)"),
    "get_result": ("u32 u32", "result[{0}]"),
    "set_result": ("unit u32 u32", "result[{0}] = {1}"),
    "lowest": ("f32", "-FLT_MAX"),
    "masked": ("f32", "-INFINITY"),
    "log_scale": ("f32", "(M_LOG2E_F/16.f)"),
    "max_float": ("f32 f32 f32", "max({0}, {1})"),
    "shuffle": ("f32 f32 u32", "simd_shuffle_xor({0}, {1})"),
    "exp_two": ("f32 f32", "fast::exp2({0})"),
    "get_element": ("f32 u32 u32", "{0}.thread_elements()[{1}]"),
    "pair": ("u32 f32 f32", "tile_pair({0}, {1})"),
    "rescale": (
        "u32 u32 f32",
        "tile_pair({0}.thread_elements()[0]*{1},{0}.thread_elements()[1]*{1})",
    ),
    "normalized": (
        "unit u32 u32 f32",
        "*(device half2*)(out+{0}) = half2(elements({1})/{2})",
    ),
}

TILES = {
    "quant_tile": (
        GEMM,
        {
            "first": "first",
            "limit": "limit",
            "block": "(tile.x * (GEMM_TILE/32))",
            "part": "tile.z",
            "rows": "d.m",
            "cols": "d.n",
            "width": "d.k",
            "span": "d.span",
            "length": "length",
            "tid": "tid",
            "warp": "warp",
            "lane": "lane",
            "tile_size": "uint(GEMM_TILE)",
        },
        GEMM_OPS,
    ),
    "prompt_matrix": (
        SHORT,
        {
            "lane": "lane",
            "stripe": "stripe",
            "col": "tile.x",
            "row": "tile.y",
            "columns": "grid.x",
            "width": "K",
            "rows": "rows",
            "bits": "uint(BITS)",
            "group": "uint(GROUP)",
        },
        SHORT_OPS,
    ),
    "prompt_delta": (
        DELTA,
        {"head": "pos.z", "group": "pos.y", "lane": "lane", "count": "count"},
        DELTA_OPS,
    ),
    "sparse_tiles": (
        SPARSE,
        {
            "row": "tile.x",
            "group": "tile.y",
            "count": "d.rows",
            "start": "d.start",
            "lane": "lane",
            "warp": "warp",
        },
        SPARSE_OPS,
    ),
}
