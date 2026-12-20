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
            "put_logit": ("unit u32 f32", "logits[{0}]=half({1})"),
        },
    ),
    "gdn_projection": (
        {"group": "group", "lane": "lane", "simd": "simd"},
        "float acc[4]={}, v[8];",
        {
            "load_input": ("f32 u32", "hc_load_vector<half,8,8>(x+{0},v)"),
            "add_row": (
                "unit u32 u32 u32 f32",
                "acc[{0}]+=hc_qdot<8,8>(weights+{1},v,scales[{2}],biases[{2}],{3})",
            ),
            "accumulated": ("f32 u32", "acc[{0}]"),
            "write_qkv": ("unit u32 f32", "qkv[{0}]=half({1})"),
            "write_z": ("unit u32 f32", "z[{0}]=half({1})"),
            "write_a": ("unit u32 f32", "a[{0}]=half({1})"),
            "write_b": ("unit u32 f32", "b[{0}]=half({1})"),
        },
    ),
    "route_blocks": (
        {"expert": "expert", "count": "uint(M)"},
        "threadgroup atomic_int local_count;",
        {
            "reset_count": (
                "unit",
                "atomic_store_explicit(&local_count,0,memory_order_relaxed)",
            ),
            "expert_at": ("u32 u32", "indices[{0}]"),
            "reserve_block": (
                "u32",
                "uint(atomic_fetch_add_explicit(&local_count,1,memory_order_relaxed))",
            ),
            "meta": ("unit u32 u32", "block_meta[{0}]=int({1})"),
            "publish_count": (
                "unit",
                "block_count[0]=atomic_load_explicit(&local_count,memory_order_relaxed)",
            ),
        },
    ),
    "route_permutation": (
        {"e": "e", "count": "uint(count)"},
        "threadgroup atomic_uint cursor[256];\nthreadgroup uint totals[8];",
        {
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
                "project<BITS,64,false,half,K,4,0,float>(w,scales,biases,{0},w,scales,biases,0,x+{1},{2},acc)",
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
        },
        "threadgroup T part[NPART * RPS];\nfloat result[RPS];",
        {
            "project_shared": (
                "unit u32 u32 u32",
                "sd::qmv_rows<T,KS,RPS,0>((device const uchar*)sd_w,sd_s,sd_b,{0},(device const uchar*)sd_w,sd_s,sd_b,{0},x+{1},{2},result)",
            ),
            "project_routed": (
                "unit u32 u32 u32",
                "rd::qmv_rows<T,K,RPS,0>((device const uchar*)w,scales,biases,{0},(device const uchar*)w,scales,biases,{0},x+{1},{2},result)",
            ),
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
                "gt::qmv_rows<T,K,1,0>((device const uchar*)g_w,g_s,g_b,0,(device const uchar*)g_w,g_s,g_b,0,x+{0},{1},result)",
            ),
            "result": ("f32 u32", "result[{0}]"),
            "project_shared": (
                "unit u32 u32 u32",
                "st::qmv_rows<T,K,RPS,RPS>((device const uchar*)sg_w,sg_s,sg_b,{0},(device const uchar*)su_w,su_s,su_b,{0},x+{1},{2},result)",
            ),
            "sum_bits": ("u32 u32", "simd_sum({0})"),
            "count_bits": ("u32 u32", "popcount({0})"),
            "leading_zeroes": ("u32 u32", "clz({0})"),
            "trailing_zeroes": ("u32 u32", "ctz({0})"),
            "project_pair": (
                "unit u32 u32 u32 u32",
                "rt::qmv_rows<T,K,1,1>((device const uchar*)w,scales,biases,{0},(device const uchar*)w,scales,biases,{0}+NI,x+{1},{2},pair,x+{3})",
            ),
            "select_pair": (
                "unit u32",
                "result[0]=pair[0][{0}],result[1]=pair[1][{0}]",
            ),
            "project_routed": (
                "unit u32 u32 u32",
                "rt::qmv_rows<T,K,RPS,RPS>((device const uchar*)w,scales,biases,{0},(device const uchar*)w,scales,biases,{0}+NI,x+{1},{2},result)",
            ),
        },
    ),
}


def generate(folder: Path):
    lines = ["#pragma once", "namespace rattle {"]
    sources = sorted(Path("kernels/decode").glob("*.rt"))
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
    print(generate(parser.parse_args().mir))
