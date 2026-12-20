# SPDX-License-Identifier: Apache-2.0
# Adapted from Gabbro's HC, affine, attention and expert Metal kernels.
import argparse
import hashlib
from pathlib import Path

from group import CALLS, bindings, body, mir_entry

OPERATIONS = CALLS | {
    "larger": ("f32 f32 f32", "max({0},{1})"),
    "fast_exp": ("f32 f32", "fast::exp({0})"),
    "sync_group": ("unit", "threadgroup_barrier(mem_flags::mem_threadgroup)"),
    "sigmoid": ("f32 f32", "float(gabbro_mlx_sigmoid(half({0})))"),
    "route": ("u32 u32", "rhs[{0}]"),
}

FRAGMENTS = {
    "append_index": (
        {
            "group": "group",
            "col": "col",
            "start": "start",
            "count": "count",
            "stride": "stride",
            "reuse": "reuse",
            "capacity": "capacity",
            "transform": "transform",
        },
        "threadgroup half pooled[128]; half values[4];",
        {
            "past": ("f32 u32", "float(old[{0}])"),
            "input_at": ("f32 u32", "float(rows[{0}])"),
            "put_key": ("unit u32 f32", "dst[{0}]=half({1})"),
            "hold": ("unit u32 f32", "pooled[{0}]=half({1})"),
            "pooled_at": ("f32 u32", "float(pooled[{0}])"),
            "keep": ("unit u32 f32", "values[{0}]=half({1})"),
            "held": ("f32 u32", "float(values[{0}])"),
            "scale_at": ("f32 u32", "float(scale[{0}])"),
        },
    ),
    "attention_rms": (
        {
            "lane": "lane",
            "group": "group.x",
            "head": "group.y",
            "groups": "groups.x",
            "threads": "size.x",
            "row_stride": "uint(ROW)",
            "pitch": "uint(PITCH)",
            "rotate": "uint(ROTATE)",
            "offset": "offset",
        },
        "threadgroup float partial[2];",
        {
            "shuffle": ("f32 f32 u32", "simd_shuffle_xor({0},ushort({1}))"),
            "input_at": ("f32 u32", "float(x[{0}])"),
            "scale_at": ("f32 u32", "float(scale[{0}])"),
            "put_norm": ("unit u32 f32", "y[{0}]=half({1})"),
            "put_sum": ("unit u32 f32", "partial[{0}]=float({1})"),
            "get_sum": ("f32 u32", "float(partial[{0}])"),
        },
    ),
    "block_scores": (
        {
            "lane": "lane",
            "tx": "group.x",
            "ty": "group.y",
            "rows": "uint(rows)",
            "blocks": "uint(blocks)",
            "prompt": "prompt",
        },
        "simdgroup_float8x8 a,b,acc;\n    threadgroup float dot[128];\n    float sum[2]={};",
        {
            "reset": ("unit", "acc=make_filled_simdgroup_matrix<float,8,8>(0.f)"),
            "load_q": (
                "unit u32 u32 u32",
                "a.thread_elements()[{0}]={1}<uint(rows)*4?float(q[{1}*128+{2}]):0.f",
            ),
            "load_k": (
                "unit u32 u32 u32",
                "b.thread_elements()[{0}]={1}<uint(blocks)?float(keys[{1}*128+{2}]):0.f",
            ),
            "mma": ("unit", "simdgroup_multiply_accumulate(acc,a,b,acc)"),
            "add_score": ("unit u32", "sum[{0}]+=max(0.f,acc.thread_elements()[{0}])"),
            "get_score": ("f32 u32", "float(sum[{0}])"),
            "store_matrix": ("unit u32", "simdgroup_store(acc,dot+{0},8)"),
            "sync_simd": ("unit", "simdgroup_barrier(mem_flags::mem_threadgroup)"),
            "dot_at": ("f32 u32", "float(dot[{0}])"),
            "write_score": ("unit u32 f32", "scores[{0}]={1}/sqrt(128.f)"),
        },
    ),
    "causal_mask": (
        {
            "row": "threadgroup_position_in_grid.y",
            "lane": "thread_index_in_threadgroup",
            "start": "uint(start)",
            "stride": "stride",
        },
        "",
        {
            "set_bit": ("unit u32 u32", "mask[{0}]=bool({1})"),
            "block_id": ("u32 u32", "indices[{0}]"),
            "device_sync": ("unit", "threadgroup_barrier(mem_flags::mem_device)"),
        },
    ),
    "column_dot": (
        {"k": "k", "m": "m", "lane": "lane", "warp": "warp", "count": "count"},
        "float4 acc;",
        {
            "x_at": ("f32 u32", "float(x[{0}])"),
            "w_at": ("f32 u32", "float(w[{0}])"),
            "accum": ("f32 u32", "float(acc[{0}])"),
            "put_accum": ("unit u32 f32", "acc[{0}]=float({1})"),
            "clear": ("unit", "acc=0.f"),
            "set_part": ("unit u32 f32", "partial[{0}]=float({1})"),
            "get_part": ("f32 u32", "float(partial[{0}])"),
            "down": ("f32 f32 u32", "simd_shuffle_down({0},ushort({1}))"),
            "finish": ("unit f32", "result={0}"),
        },
    ),
    "dense_streams": (
        {"row": "pos.y", "column": "pos.x", "streams": "uint(STREAMS)"},
        "",
        {
            "token_id": ("u32 u32", "uint(ids[{0}])"),
            "replicate": ("unit u32 u32", "streams[{0}]=dense[{1}]"),
        },
    ),
    "dense_tile": (
        {
            "lane": "lane",
            "tx": "tile.x",
            "ty": "tile.y",
            "rows": "d.x",
            "cols": "d.y",
            "depth": "d.z",
            "parts": "d.w",
        },
        "float2 total=0;\n    simdgroup_float8x8 left,right,acc;",
        {
            "reset": ("unit", "acc=make_filled_simdgroup_matrix<float,8,8>(0.f)"),
            "load_left": (
                "unit u32 u32 u32",
                "left.thread_elements()[{0}]=({1}<d.x && {2}<d.z)?float(x[{1}*d.z+{2}]):0.f",
            ),
            "load_right": (
                "unit u32 u32 u32",
                "right.thread_elements()[{0}]=({1}<d.y && {2}<d.z)?float(w[{1}*d.z+{2}]):0.f",
            ),
            "mma": ("unit", "simdgroup_multiply_accumulate(acc,left,right,acc)"),
            "add_acc": (
                "unit",
                "total+=reinterpret_cast<thread float2&>(acc.thread_elements())",
            ),
            "output": ("unit u32 u32", "out[{0}]=Result(total[{1}])"),
        },
    ),
    "dense_vector": (
        {
            "row": "pos.y",
            "col": "pos.x",
            "cols": "d.y",
            "depth": "d.z",
            "lane": "lane",
            "warp": "warp",
        },
        "threadgroup float partial[16];",
        {
            "dot": ("f32 u32 u32", "column_dot(x+{0},w+{1},d.z,d.w,lane,warp,partial)"),
            "output": ("unit u32 f32", "out[{0}]=Result({1})"),
        },
    ),
    "draft_add": (
        {"i": "i"},
        "",
        {
            "projected_at": ("f32 u32", "float(projected[{0}])"),
            "embedding_at": ("f32 u32", "float(embedding[{0}])"),
            "write_hidden": ("unit u32 f32", "h[{0}]=half({1})"),
        },
    ),
    "expand_ple": (
        {"i": "i"},
        "",
        {
            "packed_byte": ("u32 u32", "uint(data[{0}])"),
            "decode_bfloat": (
                "f32 u32 u32",
                "float(bfloat(scales[{0}]*uchar({1})+biases[{0}]))",
            ),
            "multiply": ("f32 f32", "float(half({0})*multiplier[0])"),
            "write_value": ("unit u32 f32", "y[{0}]=half({1})"),
        },
    ),
    "fused_prompt": (
        {"lane": "lane", "warp": "warp", "tx": "tile.x", "head": "tile.y"},
        "half2 query[16];\n    float2 result[16];\n    threadgroup half cache[24*256];\n    threadgroup float4 sums[256];\n    simdgroup_float8x8 lo,hi,acc;\n    simdgroup_half8x8 left,right0,right1,v0,v1;\n    float4 a;",
        {
            "lowest": ("f32", "-FLT_MAX"),
            "sync_matrix": ("unit", "simdgroup_barrier(mem_flags::mem_none)"),
            "shuffle": ("f32 f32 u32", "simd_shuffle_xor({0},ushort({1}))"),
            "exp_two": ("f32 f32", "fast::exp2({0})"),
            "clear_result": ("unit u32", "result[{0}]=0.f"),
            "resume": (
                "unit u32 f32",
                "reinterpret_cast<thread float2&>(acc.thread_elements())=result[{0}]*{1}",
            ),
            "hold_result": (
                "unit u32",
                "result[{0}]=reinterpret_cast<thread float2&>(acc.thread_elements())",
            ),
            "get_query": ("unit u32 u32", "query[{0}]=*(device const half2*)(q+{1})"),
            "cache_key": ("unit u32 u32", "cache[{0}]=k[{1}]"),
            "reset_dot": (
                "unit",
                "lo=make_filled_simdgroup_matrix<float,8,8>(0.f),hi=lo",
            ),
            "set_query": (
                "unit u32",
                "reinterpret_cast<thread half2&>(left.thread_elements())=query[{0}]",
            ),
            "set_keys": (
                "unit u32",
                "reinterpret_cast<thread half2&>(right0.thread_elements())=*(threadgroup half2*)(cache+{0}),reinterpret_cast<thread half2&>(right1.thread_elements())=*(threadgroup half2*)(cache+{0}+8)",
            ),
            "qk": (
                "unit",
                "simdgroup_multiply_accumulate(lo,left,right0,lo),simdgroup_multiply_accumulate(hi,left,right1,hi)",
            ),
            "share": (
                "unit u32",
                "sums[{0}]=float4(reinterpret_cast<thread float2&>(lo.thread_elements()),reinterpret_cast<thread float2&>(hi.thread_elements()))",
            ),
            "combine": ("unit u32 u32", "a=(sums[{0}]+sums[{1}])*(M_LOG2E_F/16.f)"),
            "get": ("f32 u32", "float(a[{0}])"),
            "mask": ("unit u32", "a[{0}]=-INFINITY"),
            "cache_value": (
                "unit u32 u32",
                "*(threadgroup half4*)(cache+{0})=*(device const half4*)(v+{1})",
            ),
            "set_probs": (
                "unit f32",
                "a=fast::exp2(a-{0}),reinterpret_cast<thread float2&>(lo.thread_elements())=a.xy,reinterpret_cast<thread float2&>(hi.thread_elements())=a.zw",
            ),
            "set_values": (
                "unit u32",
                "reinterpret_cast<thread half2&>(v0.thread_elements())=*(threadgroup half2*)(cache+{0}),reinterpret_cast<thread half2&>(v1.thread_elements())=*(threadgroup half2*)(cache+{0}+8*264)",
            ),
            "pv": (
                "unit",
                "simdgroup_multiply_accumulate(acc,lo,v0,acc),simdgroup_multiply_accumulate(acc,hi,v1,acc)",
            ),
            "output": (
                "unit u32 u32 f32",
                "*(device half2*)(out+{0})=half2(result[{1}]/{2})",
            ),
        },
    ),
    "gdn_prepare": (
        {
            "row": "thread_position_in_grid.y",
            "head": "thread_position_in_grid.z",
            "lane": "thread_position_in_threadgroup.x",
            "rows": "uint(length)",
        },
        "half channels[4];",
        {
            "past": ("f32 u32", "float(previous[{0}])"),
            "input_at": ("f32 u32", "float(qkv[{0}])"),
            "coefficient": ("f32 u32", "float(conv[{0}])"),
            "write_history": ("unit u32 f32", "history[{0}]=half({1})"),
            "activate_channel": ("f32 f32", "float(gdn_silu(half({0})))"),
            "hold_channel": ("unit u32 f32", "channels[{0}]=half({1})"),
            "get_channel": ("f32 u32", "float(channels[{0}])"),
            "sum_half": ("f32 f32", "float(simd_sum(half({0})))"),
            "write_q": ("unit u32 f32", "q[{0}]=half({1})"),
            "write_k": ("unit u32 f32", "k[{0}]=half({1})"),
            "write_v": ("unit u32 f32", "v[{0}]=half({1})"),
        },
    ),
    "hc_activate": (
        {"i": "thread_position_in_grid.x"},
        "",
        {
            "get_down": ("f32 u32", "float(down[{0}])"),
            "gate_value": ("f32 f32", "float(hc_gate(half({0})))"),
            "put_active": ("unit u32 f32", "activated[{0}]=half({1})"),
        },
    ),
    "hc_combine": (
        {"col": "thread_position_in_grid.x", "row": "thread_position_in_grid.y"},
        "",
        {
            "get_up": ("f32 u32", "float(up[{0}])"),
            "get_state": ("f32 u32", "float(x[{0}])"),
            "gate_value": ("f32 f32", "float(hc_gate(half({0})))"),
            "write_mix": ("unit u32 f32", "mixed[{0}]=half({1})"),
        },
    ),
    "hc_injection": (
        {"col": "thread_position_in_grid.x", "row": "thread_position_in_grid.y"},
        "",
        {
            "get_injection": ("f32 u32", "float(injection[{0}])"),
            "gate_value": ("f32 f32", "float(hc_gate(half({0})))"),
            "write_injection": ("unit u32 f32", "scale[{0}]=half({1})"),
        },
    ),
    "hc_residual": (
        {"i": "thread_position_in_grid.x"},
        "",
        {
            "get_branch": ("f32 u32", "float(branch[{0}])"),
            "get_scale": ("f32 u32", "float(scale[{0}])"),
            "get_state": ("f32 u32", "float(h[{0}])"),
            "put_output": ("unit u32 f32", "out[{0}]=half({1})"),
        },
    ),
    "label_probabilities": (
        {"t": "t", "count": "uint(count)"},
        "float4 values=-INFINITY; float4 masses;",
        {
            "logit_at": ("f32 u32", "float(logits[ids[{0}]])"),
            "set_logit": ("unit u32 f32", "values[{0}]=float({1})"),
            "value_at": ("f32 u32", "float(values[{0}])"),
            "set_mass": ("unit u32 f32", "masses[{0}]=float({1})"),
            "mass": ("f32 u32", "float(masses[{0}])"),
            "probability": ("unit u32 f32", "out[{0}]=float({1})"),
        },
    ),
    "long_prob": (
        {
            "lane": "lane",
            "warp": "warp",
            "tid": "tid",
            "row": "row",
            "length": "d.length",
        },
        "threadgroup float2 sums[32]; float values[4];",
        {
            "score_at": ("f32 u32", "float(scores[{0}])"),
            "set_value": ("unit u32 f32", "values[{0}]=float({1})"),
            "value_at": ("f32 u32", "float(values[{0}])"),
            "lowest": ("f32", "-FLT_MAX"),
            "put_prob": ("unit u32 f32", "prob[{0}]=half({1})"),
            "save": ("unit u32 f32 f32", "sums[{0}]=float2({1},{2})"),
            "peak_at": ("f32 u32", "sums[{0}].x"),
            "mass_at": ("f32 u32", "sums[{0}].y"),
        },
    ),
    "merge_qkv": (
        {"row": "row", "lane": "lane", "parts": "d.parts"},
        "float4 a=0,b=0;",
        {
            "lowest": ("f32", "-FLT_MAX"),
            "peak_at": ("f32 u32", "stats[{0}].x"),
            "mass_at": ("f32 u32", "stats[{0}].y"),
            "add_pair": (
                "unit u32 f32",
                "a+={1}*(*(device const float4*)(partials+{0})),b+={1}*(*(device const float4*)(partials+{0}+4))",
            ),
            "write_pair": (
                "unit u32 f32",
                "*(device half4*)(out+{0})=half4(a*{1}),*(device half4*)(out+{0}+4)=half4(b*{1})",
            ),
        },
    ),
    "normalized_embedding": (
        {"t": "t"},
        "threadgroup float partial[16]; float4 values=float4(*(device const half4*)(x+4*t));",
        {
            "component": ("f32 u32", "float(values[{0}])"),
            "put_sum": ("unit u32 f32", "partial[{0}]=float({1})"),
            "get_sum": ("f32 u32", "float(partial[{0}])"),
            "scale_vector": ("unit u32 f32", "*(device float4*)(y+{0})=values*{1}"),
        },
    ),
    "order_blocks": (
        {"row": "row", "lane": "lane", "stride": "stride"},
        "threadgroup uint2 items[512];",
        {
            "block_id": ("u32 u32", "selected[{0}]"),
            "score_bits": ("u32 u32", "as_type<uint>(abs(score[{0}]))"),
            "save": ("unit u32 u32 u32", "items[{0}]=uint2({1},{2})"),
            "score_at": ("u32 u32", "items[{0}].x"),
            "id_at": ("u32 u32", "items[{0}].y"),
            "write_id": ("unit u32 u32", "ordered[{0}]={1}"),
        },
    ),
    "packed_swiglu": (
        {"i": "i"},
        "",
        {
            "apply_pair": (
                "unit u32 u32 u32",
                "result[{0}]=activate(pair[{1}],pair[{2}])",
            ),
        },
    ),
    "partition_index": (
        {
            "lane": "lane",
            "row": "row",
            "start": "start",
            "buckets": "buckets",
            "words": "words",
        },
        "threadgroup atomic_uint bits[2048],counts[4];",
        {
            "zero_count": (
                "unit u32",
                "atomic_store_explicit(counts+{0},0u,memory_order_relaxed)",
            ),
            "zero_word": (
                "unit u32",
                "atomic_store_explicit(bits+{0},0u,memory_order_relaxed)",
            ),
            "block_id": ("u32 u32", "selected[{0}]"),
            "merge_word": (
                "unit u32 u32",
                "atomic_fetch_or_explicit(bits+{0},{1},memory_order_relaxed)",
            ),
            "word_at": (
                "u32 u32",
                "atomic_load_explicit(bits+{0},memory_order_relaxed)",
            ),
            "count_at": (
                "u32 u32",
                "atomic_load_explicit(counts+{0},memory_order_relaxed)",
            ),
            "reserve": (
                "u32 u32 u32",
                "atomic_fetch_add_explicit(counts+{0},{1},memory_order_relaxed)",
            ),
            "ones": ("u32 u32", "popcount({0})"),
            "low_bit": ("u32 u32", "ctz({0})"),
            "set_header": ("unit u32 u32", "index[{0}]={1}"),
            "set_id": (
                "unit u32 u32",
                "reinterpret_cast<device ushort*>(index)[{0}]=ushort({1})",
            ),
        },
    ),
    "ple_gate": (
        {"tid": "tid", "stream": "group.x", "row": "group.y"},
        "threadgroup float2 squares[16]; threadgroup half sums[16];",
        {
            "query_at": ("f32 u32", "float(hidden[{0}])"),
            "key_at": ("f32 u32", "float(keys[{0}])"),
            "value_at": ("f32 u32", "float(values[{0}])"),
            "query_scale_at": ("f32 u32", "float(query_scale[{0}])"),
            "key_scale_at": ("f32 u32", "float(key_scale[{0}])"),
            "save_pair": ("unit u32 f32 f32", "squares[{0}]=float2({1},{2})"),
            "get_q": ("f32 u32", "squares[{0}].x"),
            "get_k": ("f32 u32", "squares[{0}].y"),
            "sum_half": ("f32 f32", "float(simd_sum(half({0})))"),
            "get_dot": ("f32 u32", "float(sums[{0}])"),
            "save_dot": ("unit u32 f32", "sums[{0}]=half({1})"),
            "ple_activation": ("f32 f32", "float(ple_activation(half({0}),divisor))"),
            "put_gate": ("unit u32 f32", "gated[{0}]=half({1})"),
        },
    ),
    "ple_temporal": (
        {"row": "gid.y", "col": "gid.x", "rows": "grid.y"},
        "",
        {
            "past": ("f32 u32", "float(previous[{0}])"),
            "input_at": ("f32 u32", "float(x[{0}])"),
            "write_window": ("unit u32 f32", "window[{0}]=half({1})"),
            "coefficient": ("f32 u32", "float(weights[{0}])"),
            "gate_at": ("f32 u32", "float(gated[{0}])"),
            "hidden_at": ("f32 u32", "float(h[{0}])"),
            "write_hidden": ("unit u32 f32", "y[{0}]=half({1})"),
            "silu_half": ("f32 f32", "float(ple_silu(half({0})))"),
        },
    ),
    "pool_keys": (
        {"block": "block", "column": "column"},
        "",
        {
            "input_at": ("f32 u32", "float(x[{0}])"),
            "put_key": ("unit u32 f32", "keys[{0}]=half({1})"),
        },
    ),
    "prompt_prob": (
        {
            "lane": "lane",
            "warp": "warp",
            "tid": "tid",
            "row": "row",
            "length": "d.length",
            "count": "count",
        },
        "threadgroup float scratch[32]; float values[4];",
        {
            "score_at": ("f32 u32", "float(scores[{0}])"),
            "set_value": ("unit u32 f32", "values[{0}]=float({1})"),
            "value_at": ("f32 u32", "float(values[{0}])"),
            "lowest": ("f32", "-FLT_MAX"),
            "put_prob": ("unit u32 f32", "prob[{0}]=half({1})"),
            "save": ("unit u32 f32", "scratch[{0}]=float({1})"),
            "load_part": ("f32 u32", "float(scratch[{0}])"),
        },
    ),
    "prompt_product": (
        {
            "lane": "lane",
            "tx": "tile.x",
            "ty": "tile.y",
            "head": "tile.z",
            "rows": "d.rows",
            "length": "d.length",
            "value_head": "d.value_head",
            "value_row": "d.value_row",
            "packed": "uint(KV8)",
            "query": "uint(scores)",
        },
        "auto a=make_filled_simdgroup_matrix<float,8,8>(0.f);\n    auto b=a,c=a,e=a;\n    simdgroup_half8x8 l0,l1,r0,r1;",
        {
            "left": (
                "unit u32 u32 u32",
                "if ({0}) l1.thread_elements()[{1}]=scores?x[{2}]*0.0625h:x[{2}]; else l0.thread_elements()[{1}]=scores?x[{2}]*0.0625h:x[{2}]",
            ),
            "clear_left": (
                "unit u32 u32",
                "if ({0}) l1.thread_elements()[{1}]=0.h; else l0.thread_elements()[{1}]=0.h",
            ),
            "right": (
                "unit u32 u32 u32 u32",
                "if ({0}) r1.thread_elements()[{1}]=kv_read(weights+{2},{3}); else r0.thread_elements()[{1}]=kv_read(weights+{2},{3})",
            ),
            "clear_right": (
                "unit u32 u32",
                "if ({0}) r1.thread_elements()[{1}]=0.h; else r0.thread_elements()[{1}]=0.h",
            ),
            "mma": (
                "unit",
                "simdgroup_multiply_accumulate(a,l0,r0,a),simdgroup_multiply_accumulate(b,l0,r1,b),simdgroup_multiply_accumulate(c,l1,r0,c),simdgroup_multiply_accumulate(e,l1,r1,e)",
            ),
            "visible": ("u32 u32 u32", "uint(mask?mask[{0}]:bool({1}))"),
            "get_result": (
                "f32 u32 u32 u32",
                "({0}?({1}?e.thread_elements()[{2}]:c.thread_elements()[{2}]):({1}?b.thread_elements()[{2}]:a.thread_elements()[{2}]))",
            ),
            "put": ("unit u32 f32", "y[{0}]=half({1})"),
        },
    ),
    "prompt_sum": (
        {"i": "i", "rows": "d.m", "cols": "d.n", "parts": "d.parts"},
        "",
        {
            "partial_at": ("f32 u32", "float(partials[{0}])"),
            "put_sum": ("unit u32 f32", "y[{0}]=half({1})"),
        },
    ),
    "radix_select": (
        {
            "lane": "lane",
            "row": "row",
            "start": "uint(start)",
            "capacity": "capacity",
            "tile": "tile",
            "tx": "tx",
            "tiles": "tiles",
            "local_pass": "local_pass",
            "merge_pass": "merge_pass",
        },
        "threadgroup atomic_uint histogram[256];\n    threadgroup uint cutoff,needed;\n    threadgroup uint2 counts[8];\n    uint dst,first;",
        {
            "threshold": ("u32", "uint(cutoff)"),
            "remaining": ("u32", "uint(needed)"),
            "update_rank": ("unit u32 u32", "cutoff={0},needed={1}"),
            "clear_bin": (
                "unit u32",
                "atomic_store_explicit(histogram+{0},0u,memory_order_relaxed)",
            ),
            "increment": (
                "unit u32",
                "atomic_fetch_add_explicit(histogram+{0},1u,memory_order_relaxed)",
            ),
            "bin_size": (
                "u32 u32",
                "atomic_load_explicit(histogram+{0},memory_order_relaxed)",
            ),
            "score_bits": ("u32 u32", "as_type<uint>(abs(base[{0}]))"),
            "prefix": ("u32 u32", "simd_prefix_exclusive_sum({0})"),
            "save_count": ("unit u32 u32 u32", "counts[{0}]=uint2({1},{2})"),
            "above": ("u32 u32", "counts[{0}].x"),
            "equal": ("u32 u32", "counts[{0}].y"),
            "emit_pair": ("unit u32 u32", "EMIT({0},{1})"),
            "bind_range": ("unit u32 u32 u32", "base+={0},dst={1},first={2}"),
        },
    ),
    "rms_rows": (
        {
            "lane": "lane",
            "row": "row",
            "width": "width",
            "threads": "threads",
            "scale_base": "scale_base",
            "output_row": "output_row",
        },
        "threadgroup float partial[32];",
        {
            "get_input": ("f32 u32", "float(x[{0}])"),
            "get_scale": ("f32 u32", "float(scale[{0}])"),
            "put_rms": ("unit u32 f32", "out[{0}]=half({1})"),
            "set_partial": ("unit u32 f32", "partial[{0}]=float({1})"),
            "get_partial": ("f32 u32", "float(partial[{0}])"),
        },
    ),
    "split_qkv": (
        {
            "lane": "lane",
            "warp": "warp",
            "tx": "tile.x",
            "ty": "tile.y",
            "rows": "d.n",
            "length": "d.len",
            "span": "d.span",
            "parts": "d.parts",
            "kh": "d.kh",
            "ks": "d.ks",
            "vh": "d.vh",
            "vs": "d.vs",
            "block": "uint(BLOCK)",
        },
        "threadgroup half cache[BLOCK*264];\n    threadgroup float2 exchange[256*BLOCK/8];\n    float2 result[16],score[BLOCK/8];\n    simdgroup_float8x8 dot,acc,a;\n    simdgroup_half8x8 left,right,b;",
        {
            "lowest": ("f32", "-FLT_MAX"),
            "sync_matrix": ("unit", "simdgroup_barrier(mem_flags::mem_none)"),
            "shuffle": ("f32 f32 u32", "simd_shuffle_xor({0},ushort({1}))"),
            "exp_two": ("f32 f32", "fast::exp2({0})"),
            "clear_result": ("unit u32", "result[{0}]=0.f"),
            "resume": (
                "unit u32 f32",
                "reinterpret_cast<thread float2&>(acc.thread_elements())=result[{0}]*{1}",
            ),
            "hold_result": (
                "unit u32",
                "result[{0}]=reinterpret_cast<thread float2&>(acc.thread_elements())",
            ),
            "cache_key": (
                "unit u32 u32 u32",
                "*(threadgroup half4*)(cache+{0})={1}<d.len?*(device const half4*)(k+{2}):half4(0)",
            ),
            "cache_value": (
                "unit u32 u32 u32",
                "*(threadgroup half4*)(cache+{0})={1}<d.len?*(device const half4*)(v+{2}):half4(0)",
            ),
            "reset_dot": ("unit", "dot=make_filled_simdgroup_matrix<float,8,8>(0.f)"),
            "set_query": (
                "unit u32",
                "reinterpret_cast<thread half2&>(left.thread_elements())=*(device const half2*)(q+{0})",
            ),
            "set_key": ("unit u32 u32", "right.thread_elements()[{0}]=cache[{1}]"),
            "qk": ("unit", "simdgroup_multiply_accumulate(dot,left,right,dot)"),
            "share": (
                "unit u32",
                "exchange[{0}]=reinterpret_cast<thread float2&>(dot.thread_elements())",
            ),
            "get_pair": (
                "f32 u32 u32",
                "((exchange[{0}][{1}]+exchange[{0}+32][{1}])*(M_LOG2E_F/16.f))",
            ),
            "set_score": ("unit u32 u32 f32", "score[{0}][{1}]={2}"),
            "get_score": ("f32 u32 u32", "score[{0}][{1}]"),
            "set_prob": (
                "unit u32",
                "reinterpret_cast<thread float2&>(a.thread_elements())=score[{0}]",
            ),
            "set_value": (
                "unit u32",
                "reinterpret_cast<thread half2&>(b.thread_elements())=*(threadgroup half2*)(cache+{0})",
            ),
            "pv": ("unit", "simdgroup_multiply_accumulate(acc,a,b,acc)"),
            "put_stats": ("unit u32 f32 f32", "stats[{0}]=float2({1}*M_LN2_F,{2})"),
            "put_partial": (
                "unit u32 u32 u32",
                "*(device float2*)(partials+{0})={1}?result[{2}]:float2(0)",
            ),
        },
    ),
    "token_streams": (
        {
            "row": "pos.y",
            "column": "pos.x",
            "streams": "uint(STREAMS)",
            "bits": "uint(BITS)",
            "group_size": "uint(GROUP)",
        },
        "",
        {
            "token_id": ("u32 u32", "uint(ids[{0}])"),
            "get_byte": ("u32 u32", "uint(packed[{0}])"),
            "dequant": (
                "f32 u32 u32",
                "float(fma(scales[{0}],Value({1}),biases[{0}]))",
            ),
            "write_token": ("unit u32 f32", "streams[{0}]=Value({1})"),
        },
    ),
    "affine_load": (
        {"width": "uint(N)", "bits": "uint(bits)"},
        "",
        {
            "input_value": ("f32 u32", "float(x[{0}])"),
            "save_scaled": ("unit u32 f32", "xt[{0}]={1}"),
            "finish_sum": ("unit f32", "return {0}"),
        },
    ),
    "affine_dot": (
        {"width": "uint(N)", "bits": "uint(bits)"},
        "",
        {
            "weight_byte": ("u32 u32", "uint(w[{0}])"),
            "weight_word": ("u32 u32", "uint(((device const ushort*)w)[{0}])"),
            "scaled_input": ("f32 u32", "xt[{0}]"),
            "finish_dot": ("unit f32", "return scale*{0}+sum*bias"),
        },
    ),
    "hc_norm": (
        {
            "t": "t",
            "lane": "lane",
            "simd": "sg",
            "strip": "g",
            "stream": "s",
            "row": "row",
        },
        "threadgroup T xs[H]; threadgroup float npart[8]; float hidden[8], weights[8]; T mine=T(0);",
        {
            "weight_at": ("f32 u32", "float(w[{0}])"),
            "hidden_at": ("f32 u32", "float(x[{0}])"),
            "hold_weight": ("unit u32 f32", "weights[{0}]={1}"),
            "hold_hidden": ("unit u32 f32", "hidden[{0}]={1}"),
            "weight_value": ("f32 u32", "weights[{0}]"),
            "hidden_value": ("f32 u32", "hidden[{0}]"),
            "publish_sum": ("unit u32 f32", "npart[{0}]={1}"),
            "partial_sum": ("f32 u32", "npart[{0}]"),
            "norm_scale": ("f32 f32", "metal::rsqrt({0}+eps)"),
            "save_channel": ("unit u32 f32", "xs[{0}]=T({1})"),
            "remember_channel": ("unit u32", "mine=xs[{0}]"),
        },
    ),
    "hc_down": (
        {
            "lane": "lane",
            "stream": "s",
            "first": "first",
            "outputs": "uint(OUT)",
            "width": "uint(VPT)",
            "bits": "uint(BITS)",
            "group_size": "uint(GS)",
            "destination": "destination",
        },
        "float result[OUT]={0.0f}; float xv[VPT];",
        {
            "load_chunk": ("f32 u32", "hc_load_vector_tg<T,VPT,BITS>(xs+{0},xv)"),
            "project_chunk": (
                "f32 u32 u32 f32",
                "hc_qdot<VPT,BITS>(wq+{0},xv,float(sp[{1}]),float(bp[{1}]),{2})",
            ),
            "accumulate": ("unit u32 f32", "result[{0}]+={1}"),
            "accumulated": ("f32 u32", "result[{0}]"),
            "write_down": ("unit u32 f32", "pp[{0}]={1}"),
        },
    ),
    "hc_mix": (
        {
            "t": "thread_index_in_threadgroup",
            "block": "threadgroup_position_in_grid.y",
            "row": "threadgroup_position_in_grid.z",
            "outputs": "uint(NO)",
            "channels": "uint(CH)",
            "chunks": "uint(NC)",
            "inject": "uint(INJ)",
            "threads": "uint(TGS)",
        },
        "threadgroup T acts[R]; threadgroup float q[NO * (NC + 1)]; float xv[CH];",
        {
            "normalized": ("f32 u32", "float(xn[{0}])"),
            "partial": ("f32 u32", "parts[{0}]"),
            "exp_neg": ("f32 f32", "metal::exp(-{0})"),
            "activate": ("unit u32 f32", "acts[{0}]=T({1})"),
            "load_channels": (
                "unit u32",
                "float sum=hc_load_vector_tg<T,CH,BITS_U>(acts+{0},xv)",
            ),
            "project_channels": (
                "f32 u32 u32 u32",
                (
                    "hc_qdot<CH,BITS_U>((device const uchar*)up_w+{0}*ROW_BYTES+{2}*BP/PF,xv,"
                    "float(up_s[{0}*GROUPS_R+{1}]),float(up_b[{0}*GROUPS_R+{1}]),sum)"
                ),
            ),
            "put_dot": ("unit u32 f32", "q[{0}]={1}"),
            "read_dot": ("f32 u32", "q[{0}]"),
            "shuffle_down": ("f32 f32 u32", "simd_shuffle_down({0},ushort({1}))"),
            "write_mixed": ("unit u32 f32", "mixed[{0}]=T({1})"),
            "write_injection": ("unit u32 f32", "inj[{0}]=T({1})"),
        },
    ),
    "gqa_visit": (
        {"t": "t", "lane": "lane", "ks": "d.ks", "vs": "d.vs"},
        "",
        {
            "query_lane": ("f32 u32", "q[{0}]"),
            "key_at": ("f32 u32 u32", "float(kv_read(k+{0},{1}))"),
            "value_at": ("f32 u32 u32", "float(kv_read(v+{0},{1}))"),
            "old_peak": ("f32", "peak"),
            "old_mass": ("f32", "mass"),
            "update_stats": ("unit f32 f32", "peak={0}; mass={1}"),
            "read_lane": ("f32 u32", "values[{0}]"),
            "store_lane": ("unit u32 f32", "values[{0}]={1}"),
        },
    ),
    "gqa_scan": (
        {
            "row": "row",
            "lane": "lane",
            "part": "part",
            "stride": "stride",
            "start": "start",
            "task": "task",
            "rows": "d.rows",
            "length": "d.length",
            "masked": "d.masked",
        },
        "float q[8];",
        {
            "set_q": ("unit u32 f32", "q[{0}]={1}"),
            "query_at": ("f32 u32", "float(query[{0}])"),
            "select_head": ("unit u32", "k+={0}*d.kh; v+={0}*d.vh"),
            "block_id": (
                "u32 u32 u32",
                "uint(reinterpret_cast<device const ushort*>(reinterpret_cast<device const uint*>(mask)+{0})[{1}])",
            ),
            "accumulate_row": ("unit u32", "visit(q,k,v,d,{0},lane)"),
            "enabled": ("bool u32", "mask[{0}]"),
        },
    ),
    "gqa_blocks": (
        {
            "x": "group.x",
            "y": "group.y",
            "z": "group.z",
            "lane": "tid.x",
            "simd": "tid.y",
            "depth": "tid.z",
            "rows": "d.rows",
            "parts": "d.parts",
            "masked": "d.masked",
        },
        "Accumulator acc;",
        {
            "schedule": ("u32 u32", "reinterpret_cast<device const uint*>(mask)[{0}]"),
            "empty_stats": ("unit u32", "stats[{0}]=float2(-FLT_MAX,0.f)"),
            "scan_part": (
                "unit u32 u32 u32 u32 u32",
                "acc.scan(q,k,v,mask,d,{0},{1},{2},{3},start,{4})",
            ),
            "put_stats": ("unit u32", "stats[{0}]=float2(acc.peak,acc.mass)"),
            "put_partial": ("unit u32 u32", "partial[{0}]=half(acc.values[{1}])"),
        },
    ),
    "gqa_finish": (
        {
            "x": "group.x",
            "y": "group.y",
            "lane": "lane",
            "simd": "simd",
            "rows": "d.rows",
            "parts": "d.parts",
            "masked": "d.masked",
        },
        "threadgroup float2 local[32]; threadgroup float cross[1024]; Accumulator acc;",
        {
            "scan_local": (
                "unit u32",
                "acc.scan(q,k,v,mask,d,{0},lane,simd,32,start,0)",
            ),
            "publish": ("unit u32", "local[{0}]=float2(acc.peak,acc.mass)"),
            "local_peak": ("f32 u32", "local[{0}].x"),
            "local_mass": ("f32 u32", "local[{0}].y"),
            "lowest": ("f32", "-FLT_MAX"),
            "part_peak": ("f32 u32", "stats[{0}].x"),
            "part_mass": ("f32 u32", "stats[{0}].y"),
            "partial_at": ("f32 u32", "float(partial[{0}])"),
            "set_value": ("unit u32 f32", "acc.values[{0}]={1}"),
            "read_value": ("f32 u32", "acc.values[{0}]"),
            "write_cross": ("unit u32 f32", "cross[{0}]={1}"),
            "read_cross": ("f32 u32", "cross[{0}]"),
            "write_out": ("unit u32 f32", "out[{0}]=half({1})"),
        },
    ),
    "affine_projection": (
        {
            "xgroup": "group.x",
            "ygroup": "group.y",
            "lane": "lane",
            "simd": "simd",
            "width": "width",
            "inputs": "uint(INPUTS)",
            "outputs": "uint(OUTPUTS)",
            "bits": "uint(BITS)",
            "group_size": "uint(GS)",
            "tile": "uint(TILE)",
            "cols": "uint(columns)",
        },
        "float acc[TILE][columns]={}, v[TILE][width], sum[TILE];\n#ifdef DRAFT_ROWS\n#define select_row(row) ((row)>=uint(selection[0])?uint(selection[2+(row)-selection[0]]):(row))\n#else\n#define select_row(row) (row)\n#endif",
        {
            "load_row": (
                "unit u32 u32",
                "sum[{0}]=hc_load_vector<half,width,BITS>(x+{1},v[{0}])",
            ),
            "select_row": ("u32 u32", "select_row({0})"),
            "add_product": (
                "unit u32 u32 u32 u32",
                "acc[{0}][{1}]+=hc_qdot<width,BITS>(weights+{2},v[{0}],scales[{3}],biases[{3}],sum[{0}])",
            ),
            "accumulated": ("f32 u32 u32", "acc[{0}][{1}]"),
            "put_logit": ("unit u32 f32", "store_projection({0}, {1})"),
        },
    ),
    "kv_read": (
        {"i": "i", "packed": "uint(KV8)"},
        "",
        {
            "read_quantized": (
                "unit u32 u32",
                "value=Value(reinterpret_cast<device const Code*>(row)[{0}/width])*row[{1}]",
            ),
            "read_half": ("unit u32", "value=reinterpret_cast<device const Value*>(row)[{0}/width]"),
        },
    ),
    "recover_state": (
        {"index": "index", "keep": "keep"},
        "",
        {"factor": ("f32 u32", "factors[{0}]")},
    ),
    "gdn_projection": (
        {"index": "index"},
        "",
        {
            "projected": ("f32", "value"),
            "write_qkv": ("unit u32 f32", "qkv[{0}]=half({1})"),
            "write_z": ("unit u32 f32", "z[{0}]=half({1})"),
            "write_a": ("unit u32 f32", "a[{0}]=half({1})"),
            "write_b": ("unit u32 f32", "b[{0}]=half({1})"),
        },
    ),
    "route_permutation": (
        {"e": "e", "count": "uint(count)", "grouped": "uint(GROUPED)"},
        "threadgroup atomic_uint cursor[256];\nthreadgroup uint totals[8];\nthreadgroup atomic_int local_count;",
        {
            "reset_count": (
                "unit",
                "atomic_store_explicit(&local_count,0,memory_order_relaxed)",
            ),
            "reserve_block": (
                "u32",
                "uint(atomic_fetch_add_explicit(&local_count,1,memory_order_relaxed))",
            ),
            "meta": ("unit u32 u32", "block_meta[{0}]=int({1})"),
            "publish_count": (
                "unit",
                "block_count[0]=atomic_load_explicit(&local_count,memory_order_relaxed)",
            ),
            "set_cursor": (
                "unit u32 u32",
                "atomic_store_explicit(&cursor[{0}],{1},memory_order_relaxed)",
            ),
            "increment": (
                "u32 u32",
                "atomic_fetch_add_explicit(&cursor[{0}],1u,memory_order_relaxed)",
            ),
            "id": ("u32 u32", "ids[{0}]"),
            "cursor_count": (
                "u32 u32",
                "atomic_load_explicit(&cursor[{0}],memory_order_relaxed)",
            ),
            "prefix": ("u32 u32", "simd_prefix_exclusive_sum({0})"),
            "put_total": ("unit u32 u32", "totals[{0}]={1}"),
            "total": ("u32 u32", "totals[{0}]"),
            "put_expert": ("unit u32 u32", "experts[{0}]={1}"),
            "put_token": ("unit u32 u32", "tokens[{0}]={1}"),
            "put_inverse": ("unit u32 u32", "inverse[{0}]={1}"),
        },
    ),
    "combine_routes": (
        {"row": "thread_position_in_grid.y", "col": "thread_position_in_grid.x"},
        "float sums[4]={};\n#if SORTED\n#define route_position(index) inverse[index]\n#else\n#define route_position(index) (index)\n#endif",
        {
            "position": ("u32 u32", "route_position({0})"),
            "score": ("f32 u32", "float(scores[{0}])"),
            "expert_value": ("f32 u32", "float(values[{0}])"),
            "set_acc": ("unit u32 f32", "sums[{0}]={1}"),
            "acc": ("f32 u32", "sums[{0}]"),
            "output": ("unit u32 f32", "result[{0}]=half({1})"),
        },
    ),
    "expert_swiglu": (
        {},
        "",
        {
            "gate": ("f32 u32", "float(g[{0}])"),
            "up": ("f32 u32", "float(u[{0}])"),
            "output": ("unit u32 f32", "result[{0}]=half({1})"),
        },
    ),
    "mix_experts": (
        {"i": "i"},
        "",
        {
            "gate": ("f32 u32", "float(gate[{0}])"),
            "shared_value": ("f32 u32 u32", "float(shared[{0}][{1}])"),
            "routed_value": ("f32 u32 u32", "float(routed[{0}][{1}])"),
            "output": ("unit u32 u32 f32", "result[{0}][{1}]=half({2})"),
        },
    ),
    "expert_inputs": (
        {"bits": "uint(bits)"},
        "",
        {
            "subtotal": ("unit u32 u32", "sum+=subtotal(x,{0},{1})"),
            "scale": ("unit u32 u32", "a[{0}]=x[{0}]/float({1})"),
            "coefficient": ("unit u32 u32 u32 u32", "coeff[{0}]=a[{1}]*float({2})/float({3})"),
        },
    ),
    "expert_dot": (
        {"bits": "uint(bits)"},
        "",
        {
            "add_field": (
                "unit u32 u32 u32",
                "dot+=half(ushort(words[{0}] & {1}))*coeff[{2}]",
            ),
            "add_four": (
                "unit u32 u32 u32 u32 u32",
                "dot+=a[4*{0}]*float(words[{0}]&{1})+a[4*{0}+1]*float(words[{0}]&{2})"
                "+a[4*{0}+2]*float(words[{0}]&{3})+a[4*{0}+3]*float(words[{0}]&{4})",
            ),
            "add_byte": ("unit u32", "dot+=a[{0}]*p[{0}]"),
        },
    ),
    "expert_rows": (
        {
            "xgroup": "tile.x",
            "ygroup": "tile.y",
            "warp": "warp",
            "lane": "lane",
            "inputs": "uint(K)",
            "outputs": "uint(N)",
            "rank": "uint(RANK)",
        },
        "float acc[4];",
        {
            "token": ("u32 u32", "tokens[{0}]"),
            "expert": ("u32 u32", "ids[{0}]"),
            "project_rows": (
                "unit u32 u32 u32",
                "project<BITS,64,half,K,4,0,float>(w,scales,biases,{0},w,scales,biases,0,x+{1},{2},acc)",
            ),
            "result": ("f32 u32", "acc[{0}]"),
        },
    ),
    "router_gemv": (
        {"xgroup": "group.x", "ygroup": "group.y", "lane": "lane", "simd": "simd"},
        "float acc[4]={};",
        {
            "weight": ("f32 u32", "float(weights[{0}])"),
            "set_sum": ("unit u32 f32", "acc[{0}]={1}"),
            "acc": ("f32 u32", "acc[{0}]"),
            "shuffle": ("f32 f32 u32", "simd_shuffle_down({0},{1})"),
        },
    ),
    "prompt_router": (
        {"xgroup": "tile.x", "ygroup": "tile.y", "lane": "lane", "p": "p", "n": "n"},
        "threadgroup float2 partials[512];\nsimdgroup_float8x8 a,b;\nauto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);",
        {
            "set_input": ("unit u32 f32", "a.thread_elements()[{0}]={1}"),
            "set_weight": ("unit u32 u32", "b.thread_elements()[{0}]=float(w[{1}])"),
            "multiply": ("unit", "simdgroup_multiply_accumulate(acc,a,b,acc)"),
            "publish": (
                "unit u32",
                "partials[{0}]=float2(acc.thread_elements()[0],acc.thread_elements()[1])",
            ),
            "partial": ("f32 u32 u32", "partials[{0}][{1}]"),
        },
    ),
    "expert_down": (
        {
            "block": "threadgroup_position_in_grid.y",
            "warp": "simdgroup_index_in_threadgroup",
            "lane": "thread_index_in_simdgroup",
            "rows": "uint(M)",
            "width": "uint(RPS)",
            "inject": "uint(INJECT)",
        },
        "threadgroup T part[NPART * RPS];\nfloat result[RPS];",
        {
            "project_shared": (
                "unit u32 u32 u32",
                "project<8,128,T,KS,RPS,0>((device const uchar*)sd_w,sd_s,sd_b,{0},(device const uchar*)sd_w,sd_s,sd_b,{0},x+{1},{2},result)",
            ),
            "project_routed": (
                "unit u32 u32 u32",
                "project<BITS,64,T,K,RPS,0>((device const uchar*)w,scales,biases,{0},(device const uchar*)w,scales,biases,{0},x+{1},{2},result)",
            ),
            "hidden": ("f32 u32", "float(hidden[{0}])"),
            "injection": ("f32 u32", "float(injection[{0}])"),
            "put_part": ("unit u32 f32", "part[{0}]=half({1})"),
            "result": ("f32 u32", "result[{0}]"),
            "part": ("f32 u32", "float(part[{0}])"),
            "score": ("f32 u32", "float(scores[{0}])"),
        },
    ),
    "expert_gate": (
        {
            "block": "threadgroup_position_in_grid.y",
            "warp": "simdgroup_index_in_threadgroup",
            "lane": "thread_index_in_simdgroup",
            "rows": "uint(M)",
        },
        "float gate[M]={},up[M]={},g[8],u[8];\nfloat result[2 * RPS];\nfloat2 pair[2];",
        {
            "load_weights": (
                "unit u32 u32",
                "g[{0}]=((device const uchar*)sg_w)[{1}],u[{0}]=((device const uchar*)su_w)[{1}]",
            ),
            "gate_weight": ("f32 u32", "g[{0}]"),
            "up_weight": ("f32 u32", "u[{0}]"),
            "add_gate": (
                "unit u32 u32 f32 f32",
                "gate[{0}]+=float(sg_s[{1}])*{2}+{3}*float(sg_b[{1}])",
            ),
            "add_up": (
                "unit u32 u32 f32 f32",
                "up[{0}]+=float(su_s[{1}])*{2}+{3}*float(su_b[{1}])",
            ),
            "gate": ("f32 u32", "gate[{0}]"),
            "up": ("f32 u32", "up[{0}]"),
            "set_result": ("unit u32 f32", "result[{0}]={1}"),
            "store_one": ("unit u32 u32", "swiglu_store<T,1>(result,y+{0},{1})"),
            "store_two": ("unit u32 u32", "swiglu_store<T,RPS>(result,y+{0},{1})"),
            "project_gate": (
                "unit u32 u32",
                "project<8,64,T,K,1,0>((device const uchar*)g_w,g_s,g_b,0,(device const uchar*)g_w,g_s,g_b,0,x+{0},{1},result)",
            ),
            "result": ("f32 u32", "result[{0}]"),
            "project_shared": (
                "unit u32 u32 u32",
                "project<8,128,T,K,RPS,RPS>((device const uchar*)sg_w,sg_s,sg_b,{0},(device const uchar*)su_w,su_s,su_b,{0},x+{1},{2},result)",
            ),
            "sum_bits": ("u32 u32", "simd_sum({0})"),
            "count_bits": ("u32 u32", "popcount({0})"),
            "leading_zeroes": ("u32 u32", "clz({0})"),
            "trailing_zeroes": ("u32 u32", "ctz({0})"),
            "project_pair": (
                "unit u32 u32 u32 u32",
                "project<BITS,64,T,K,1,1>((device const uchar*)w,scales,biases,{0},(device const uchar*)w,scales,biases,{0}+NI,x+{1},{2},pair,x+{3})",
            ),
            "select_pair": (
                "unit u32",
                "result[0]=pair[0][{0}],result[1]=pair[1][{0}]",
            ),
            "project_routed": (
                "unit u32 u32 u32",
                "project<BITS,64,T,K,RPS,RPS>((device const uchar*)w,scales,biases,{0},(device const uchar*)w,scales,biases,{0}+NI,x+{1},{2},result)",
            ),
        },
    ),
}


def generate(folder: Path, source_dir: Path):
    lines = ["#pragma once", "namespace rattle {"]
    sources = sorted(source_dir.glob("*.rt"))
    if {path.stem for path in sources} != FRAGMENTS.keys():
        raise ValueError("decode sources and fragment bindings differ")
    for source in sources:
        name = source.stem
        data = source.read_bytes()
        if data != (folder / source.name).read_bytes():
            raise ValueError(f"stale MIR source for {name}")
        params, local, ops = FRAGMENTS[name]
        calls = OPERATIONS | ops
        declared = bindings(data.decode(), name, list(params), calls)
        fn = mir_entry(folder / (name + ".mir"), name, declared)
        code = body(fn, list(params.values()), declared, calls)
        lines.append(
            f"// Generated from {source.name}, SHA-256 {hashlib.sha256(data).hexdigest()}"
        )
        lines.append(
            f'inline constexpr char {name}[] = R"msl(\n{local}\n{code}\n)msl";'
        )
    lines.append("}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mir", type=Path)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    print(generate(args.mir, args.sources))
