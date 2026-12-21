import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from packed import decode
from scalar import lower
from specialize import Function
from tiles import MATRIX, MATH

BINARY = {
    "add32": "+",
    "sub32": "-",
    "mul32": "*",
    "div32": "/",
    "rem32": "%",
    "shl": "<<",
    "shr": ">>",
    "or": "|",
    "and": "&",
    "le": "<=",
    "ge": ">=",
    "lt": "<",
    "gt": ">",
    "eq": "==",
    "ne": "!=",
    "fadd": "+",
    "fmul": "*",
    "fsub": "-",
    "fdiv": "/",
}

CALLS = {
    "fused_multiply_add": ("f32 f32 f32 f32", "metal::fma({0}, {1}, {2})"),
    "as_float": ("f32 u32", "float({0})"),
    "sine": ("f32 f32", "metal::fast::sin({0})"),
    "cosine": ("f32 f32", "metal::fast::cos({0})"),
    "inverse_root": ("f32 f32", "precise::rsqrt({0})"),
    "query_gate": ("f32 u32", "float(query[{0}])"),
    "precise_half_exp": ("f32 f32", "float(precise::exp(half({0})))"),
    "attended_value": ("f32 u32", "float(attended[{0}])"),
    "put_head": ("unit u32 f32", "y[{0}] = half({1})"),
    "time_input": ("f32 u32", "float(a[{0}])"),
    "time_offset": ("f32 u32", "float(bias[{0}])"),
    "half_exp": ("f32 f32", "float(exp(half({0})))"),
    "logarithm": ("f32 f32", "log({0})"),
    "positive": ("f32 f32", "max({0}, 0.f)"),
    "log_decay": ("f32 u32", "float(log_a[{0}])"),
    "precise_exp": ("f32 f32", "precise::exp({0})"),
    "put_decay": ("unit u32 f32", "decay[{0}] = {1}"),
    "beta_input": ("f32 u32", "float(b[{0}])"),
    "put_beta": ("unit u32 f32", "beta[{0}] = half({1})"),
    "neg_inf": ("f32", "-INFINITY"),
    "logit": ("f32 u32", "float(logits[entry_width * ({0})])"),
    "winner_offset": ("u32 u32", "uint(logits[2u * ({0}) + 1u])"),
    "max_float": ("f32 f32", "simd_max({0})"),
    "min_uint": ("u32 u32", "simd_min({0})"),
    "max_uint": ("u32 u32", "simd_max({0})"),
    "publish_id": ("unit u32 u32", "indices[{0}] = {1}"),
    "shared_id": ("u32 u32", "indices[{0}]"),
    "selection_at": ("u32 u32", "selection_at({0})"),
    "save_score": ("unit u32 f32", "ids[{0}] = as_type<uint>({1})"),
    "save_id": ("unit u32 u32", "ids[{0}] = {1}"),
    "copy_new": ("unit u32 u32", "dst[{0}] = rows[{1}]"),
    "copy_old": ("unit u32 u32", "dst[{0}] = old[{1}]"),
    "zero": ("unit u32", "dst[{0}] = 0"),
    "absolute": ("f32 f32", "abs({0})"),
    "round_half": ("f32 f32", "float(half({0}))"),
    "nearest": ("f32 f32", "rint({0})"),
    "write_scale": ("unit u32 f32", "out[{0}] = half({1})"),
    "write_int8": (
        "unit u32 f32",
        "reinterpret_cast<device char*>(out)[{0}] = char({1})",
    ),
    "fast_exp": ("f32 f32", "metal::fast::exp({0})"),
    "put_value": ("unit u32 f32", "values[{0}] = {1}"),
    "value": ("f32 u32", "values[{0}]"),
    "half_bits": ("u32 f32", "uint(as_type<ushort>(half({0})))"),
    "from_half": ("f32 u32", "float(as_type<half>(ushort({0})))"),
    "put_key": ("unit u32 u32", "keys[{0}] = {1}"),
    "key": ("u32 u32", "keys[{0}]"),
    "choose": ("unit u32 u32", "selected[{0}] = {1}"),
    "chosen": ("u32 u32", "selected[{0}]"),
    "add_half": ("f32 f32 f32", "float(half({0}) + half({1}))"),
    "div_half": ("f32 f32 f32", "float(half({0}) / half({1}))"),
    "expert": ("unit u32 u32", "indices[{0}] = {1}"),
    "weight": ("unit u32 f32", "scores[{0}] = half({1})"),
    "barrier": ("unit", "threadgroup_barrier(mem_flags::mem_threadgroup)"),
    "score": ("f32 u32", "input[{0}]"),
    "bits": ("u32 f32", "(as_type<uint>({0}) & 0x7fffffffu)"),
    "write": ("unit u32 u32", "output[{0}] = uchar({1})"),
    "clear": (
        "unit u32",
        "atomic_store_explicit(hist + {0}, 0u, memory_order_relaxed)",
    ),
    "increment": (
        "unit u32",
        "atomic_fetch_add_explicit(hist + {0}, 1u, memory_order_relaxed)",
    ),
    "count": ("u32 u32", "atomic_load_explicit(hist + {0}, memory_order_relaxed)"),
    "shared": ("u32 u32", "scratch[{0}]"),
    "publish": ("unit u32 u32", "scratch[{0}] = {1}"),
    "prefix": ("u32 u32", "simd_prefix_exclusive_sum({0})"),
    "sum": ("u32 u32", "simd_sum({0})"),
    "load_half": ("f32 u32", "float(halves[{0}])"),
    "load_float": ("f32 u32", "floats[{0}]"),
    "sum_float": ("f32 f32", "simd_sum({0})"),
    "publish_float": ("unit u32 f32", "scratch[{0}] = {1}"),
    "shared_float": ("f32 u32", "scratch[{0}]"),
    "save": ("unit f32", "output[0] = {0}"),
}


TOP = """kernel void top_mask(device const float* input [[buffer(0)]],
    device const uint& start [[buffer(1)]], device const uint& stride [[buffer(2)]],
    device const uint* steps [[buffer(3)]], device uchar* output [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint scratch[11];"""

REDUCE = """kernel void reduce(device const half* halves [[buffer(0)]],
    device const float* floats [[buffer(1)]], device const uint& n [[buffer(2)]],
    device float* output [[buffer(3)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];"""


TOKEN = """kernel void top_token(device const half* logits, device uint* ids,
    uint3 grid [[threadgroups_per_grid]],
#ifdef DRAFT_ROWS
    device const int* selection,
#endif
    uint3 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
#ifdef DRAFT_ROWS
    constexpr uint draft = 1;
    #define selection_at(i) uint(selection[i])
#else
    constexpr uint draft = 0;
    #define selection_at(i) 0u
#endif
#ifdef TOP_SPAN
    constexpr uint span = TOP_SPAN, entry_width = 2;
#else
    constexpr uint span = 1, entry_width = 1;
#endif
    threadgroup float scratch[32];
    threadgroup uint indices[32];"""

CACHE = """kernel void cache_rows(device const half* old, device const half* rows, device half* dst,
    constant uint& start, constant uint& count, constant uint& capacity,
    constant uint& head_stride, constant uint& row_stride, constant uint& first,
    constant uint& new_head_stride, constant uint& new_row_stride,
    uint3 gid [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    uint x = gid.x, y = gid.y, head = gid.z, width = grid.x;"""

ACTIVATION = """kernel void gdn_activation(device const half* log_a, device const half* a,
    device const half* bias, device const half* b, device float* decay, device half* beta,
    uint3 pos [[thread_position_in_grid]]) {"""

GATE = """kernel void gate_heads(device const half* query, device const half* attended, device half* y,
    uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {"""

HISTORY = """kernel void accepted_history(device const half4* old, device const half4* rows,
    device const uint& keep, device half4* dst, uint i [[thread_position_in_grid]]) {"""

PACK = """kernel void kv_pack(device const half* halves, device half* out,
    uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {"""

ROUTER = """kernel void select_eight(device const half* halves, device uint* indices, device half* scores,
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y;
    float values[8];
    uint keys[8], selected[8];"""


def bindings(
    source: str, kernel: str, params: list[str], calls=CALLS, result="unit", param_types=None
) -> dict[str, tuple[tuple[str, ...], str]]:
    suffix = r"\s*->\s*" + result if result != "unit" else ""
    (header,) = re.findall(
        r"pub\s+fn\s+" + kernel + r"\s*\(([^()]*)\)" + suffix + r"\s*\{", source
    )
    types = param_types if param_types is not None else ("u32",) * len(params)
    expected = ",".join(f"{name}:{ty}" for name, ty in zip(params, types))
    if len(params) != len(types) or "".join(header.split()) != expected:
        raise ValueError("unexpected entry parameters")
    declared = {}
    for name, types, returns in externs(source):
        if name not in calls or [returns, *types] != calls[name][0].split():
            raise ValueError(f"unsupported external signature for {name}")
        declared[name] = (types, returns)
    return declared


def externs(source: str):
    for name, args, returns in re.findall(
        r"safe\s+fn\s+(\w+)\s*\(([^()]*)\)\s*(?:->\s*(\w+))?\s*;", source
    ):
        types = [arg.split(":")[1].strip() for arg in args.split(",") if arg.strip()]
        yield name, tuple(types), returns or "unit"


def mir_entry(path, name, declared, hints=None):
    entries = decode(path.read_bytes(), declared)
    kernels = []
    for fn in entries:
        if fn.name == name:
            kernels.append(fn)
            continue
        if hints is None or fn.name in hints:
            raise ValueError(f"unexpected MIR entry {fn.name} for {name}")
        if fn.params or fn.result != "u32" or len(fn.steps) != 1:
            raise ValueError(f"expected u32 constant for {fn.name}")
        op, literal = fn.steps[0]
        if op != "return" or not literal.startswith("u32_") or literal == "u32_0":
            raise ValueError(f"expected positive literal for {fn.name}")
        hints[fn.name] = int(literal[4:])
    if len(kernels) != 1:
        raise ValueError(f"expected one MIR entry for {name}")
    return kernels[0]


def body(
    ir: str | Function,
    params: list[str],
    declared: dict,
    calls=CALLS,
    result="unit",
    *,
    metal=True,
    split_step=0,
    unroll=None,
    unroll_params=(),
) -> str:
    reference = isinstance(ir, str)
    if reference:
        signature, *steps = ir.split(";")
        if signature.split() != ["scalar-v4", result, *(["u32"] * len(params))]:
            raise ValueError(f"unexpected entry signature: {signature}")
        ops = [s.split() for s in steps]
    else:
        if ir.params != ("u32",) * len(params) or ir.result != result:
            raise ValueError(f"unexpected MIR signature for {ir.name}")
        ops = [list(step) for step in ir.steps]
    stores = Counter(s[1] for s in ops if s[0] == "store")
    values = {f"v{i}": name for i, name in enumerate(params)}
    slots = {}
    stack = []
    ends = {}
    for pc, (op, *args) in enumerate(ops):
        if op in ("block", "loop"):
            stack.append(pc)
        elif op in ("end", "repeat"):
            ends[stack.pop()] = pc

    lines = []
    indent = 1
    closing = set()

    def emit(line):
        lines.append("    " * indent + line)

    def read(x):
        if x in ("bool_0", "bool_1"):
            return "true" if x == "bool_1" else "false"
        if x.startswith("u32_"):
            return x[4:] + "u"
        if x.startswith("f32_"):
            return f"as_type<float>({x[4:]}u)"
        return values[x]

    def assign(dst, expr):
        name = "v" + dst
        decl = "" if name in values else "auto "
        emit(f"{decl}{name} = {expr};")
        values[name] = name

    def finish(src):
        emit("return;" if result == "unit" else f"return {read(src)};")

    uses = Counter(x for step in ops for x in step[1:] if x.startswith("v"))
    folded = set()
    tails = {}

    def split_tile(pc, index, bound, step):
        end = ends[pc]
        clamp = ops[pc + 3 : pc + 10]
        if end - pc < 14 or any(len(op) < 2 for op in clamp[:3]):
            return False
        rows, diff, small = (op[1] for op in clamp[:3])
        if clamp != [
            ["set", rows, step],
            ["sub32", diff, bound, index, "u32"],
            ["lt", small, "v" + diff, step, "u32"],
            ["if", "v" + small],
            ["sub32", rows, bound, index, "u32"],
            ["else"],
            ["endif"],
        ]:
            return False
        if "v" + rows in values or uses["v" + diff] != 1 or uses["v" + small] != 1:
            return False
        if any(index in op or "v" + rows in op for op in ops[end + 1 :]):
            return False
        for op in ops[pc + 10 : end - 4]:
            if len(op) > 1 and op[1] in (rows, index[1:], bound[1:]):
                return False
        step = read(step)
        i, count = read(index), read(bound)
        emit(f"for (; {i} + {step} <= {count}; {i} += {step}) {{")
        emit(f"    constexpr uint v{rows} = {step};")
        tails[end] = (len(lines), i, count, rows)
        folded.update(range(pc + 3, pc + 10))
        values["v" + rows] = "v" + rows
        return True

    def loop_header(pc):
        end = ends[pc]
        comparison = ops[pc + 1]
        if (
            reference
            or not metal
            or end - pc < 6
            or len(stack) < 2
            or stack[-2] != pc - 1
            or ops[pc - 1] != ["block"]
            or ends[stack[-2]] != end + 1
            or ops[end - 3 : end] != [["else"], ["exit", "1"], ["endif"]]
            or len(comparison) != 5
            or comparison[0] not in ("lt", "gt")
            or comparison[-1] != "u32"
        ):
            return "while (true)"
        op, condition, index, bound, _ = comparison
        guard = "v" + condition
        if ops[pc + 2] != ["if", guard] or guard in values or uses[guard] != 1:
            return "while (true)"
        folded.update((pc + 1, pc + 2, end - 3, end - 2, end - 1))
        test = f"{read(index)} {BINARY[op]} {read(bound)}"
        if bound in unroll_params:
            emit("#pragma clang loop unroll(full)")
        advance = ops[end - 4]
        if len(advance) != 5 or advance[0] not in ("add32", "div32"):
            return f"while ({test})"
        update, dst, src, step, kind = advance
        if (
            kind != "u32"
            or src != index
            or index != "v" + dst
            or not step.startswith("u32_")
        ):
            return f"while ({test})"
        folded.add(end - 4)
        # Metal keeps lane-local arrays in registers when the trip count is visible.
        if (
            op == "lt"
            and pc >= 2
            and ops[pc - 2] == ["set", dst, "u32_0"]
            and update == "add32"
            and bound not in unroll_params
        ):
            if (
                split_step and step == f"u32_{split_step}"
                and bound.startswith("v")
                and split_tile(pc, index, bound, step)
            ):
                return None
            small = bound.startswith("u32_") and int(bound[4:]) <= 16 * int(step[4:])
            if small or read(bound) in (
                "uint(TILE)",
                "uint(columns)",
                "uint(M)",
                "uint(RPS)",
            ):
                emit("#pragma clang loop unroll(full)")
            elif unroll and bound == f"u32_{unroll[0]}" and step == f"u32_{unroll[1]}":
                emit(f"#pragma clang loop unroll_count({unroll[2]})")
        return f"for (; {test}; {read(index)} {BINARY[update]}= {read(step)})"

    for pc, (op, *args) in enumerate(ops):
        if pc in folded:
            continue
        if op in ("block", "loop"):
            stack.append(pc)
            if op == "loop":
                if (header := loop_header(pc)) is not None:
                    emit(header + " {")
                indent += 1
                closing.add(ends[pc])
        elif op in ("end", "repeat"):
            stack.pop()
            if pc in closing:
                indent -= 1
                if pc in tails:
                    start, i, count, rows = tails[pc]
                    chunk = lines[start:]
                    emit("}")
                    emit(f"if ({i} < {count}) {{")
                    emit(f"    auto v{rows} = {count} - {i};")
                    lines.extend(chunk)
                emit("}")
        elif op == "if":
            emit(f"if ({read(args[0])}) {{")
            indent += 1
        elif op == "else":
            if ops[pc + 1] != ["endif"]:
                indent -= 1
                emit("} else {")
                indent += 1
        elif op == "endif":
            indent -= 1
            emit("}")
        elif op == "unless":
            end = ends[stack[-1]]
            cond = read(args[0])
            # A while guard exits the inner block to a unit-valued break.
            if len(stack) >= 3 and ops[stack[-3]] == ["loop"]:
                if ops[end + 3] != ["exit", "2"] or ops[end + 5] != ["repeat"]:
                    raise ValueError("unexpected loop exit")
                emit(f"if (!{cond}) break;")
            else:
                if not cond.startswith("("):
                    cond = f"({cond})"
                emit(f"if {cond} {{")
                indent += 1
                closing.add(end)
        elif op == "exit":
            depth = int(args[0])
            if not reference:
                if (
                    depth != 1
                    or len(stack) < 2
                    or ops[stack[-1]] != ["loop"]
                    or ops[stack[-2]] != ["block"]
                    or ends[stack[-1]] + 1 != ends[stack[-2]]
                ):
                    raise ValueError("unsupported packed MIR exit")
                emit("break;")
            elif depth + 1 == len(stack):
                finish(ops[-1][1])
            elif depth == 1 and ops[pc + 1] == ["end"]:
                if ops[pc + 2] != ["unreachable"] and ops[pc + 2][-1] != "unit_0":
                    raise ValueError("non-unit alternate branch")
            elif depth != 2 or ops[pc + 2] != ["repeat"]:
                raise ValueError("unsupported jump")
        elif op == "set":
            dst, src = args
            if reference or src == "unit_0":
                values["v" + dst] = "" if src == "unit_0" else read(src)
            else:
                assign(dst, read(src))
        elif op == "store":
            slot, kind, src = args
            if kind == "unit":
                continue
            if kind not in ("u32", "f32", "bool"):
                raise ValueError(f"unsupported storage {kind}")
            expr = read(src)
            if stores[slot] > 1 or ops[pc + 1] == ["exit", "1"]:
                decl = "" if slot in slots else "auto "
                emit(f"{decl}s{slot} = {expr};")
                expr = f"s{slot}"
            slots[slot] = expr
        elif op == "load":
            dst, slot, _ = args
            values["v" + dst] = slots[slot]
        elif op in BINARY:
            dst, x, y, *types = args
            if types and types not in (["u32"], ["f32"]) and not (
                types == ["bool"] and op in ("eq", "ne")
            ):
                raise ValueError(f"unsupported operand types {types}")
            expr = f"({read(x)} {BINARY[op]} {read(y)})"
            if reference:
                values["v" + dst] = expr
            else:
                assign(dst, expr)
        elif op == "flag" or (op == "cast" and args[1:3] == ["bool", "u32"]):
            dst, x = args[0], args[-1]
            values["v" + dst] = f"uint({read(x)})"
        elif op == "invoke":
            dst, symbol, *operands = args
            name = (
                symbol
                if not reference
                else "".join(chr(int(i)) for i in symbol[1:].split("_"))
            )
            if name not in declared:
                raise ValueError(f"unknown external function {name}")
            signature, template = calls[name]
            if len(operands) != len(signature.split()) - 1:
                raise ValueError(f"wrong argument count for {name}")
            expr = template.format(*map(read, operands))
            if signature.startswith("unit"):
                emit(expr + ";")
                values["v" + dst] = ""
            elif not reference and not uses["v" + dst]:
                emit(f"(void)({expr});")
            else:
                assign(dst, expr)
        elif op == "return" and (result != "unit" or pc + 1 < len(ops)):
            finish(args[0])
        elif op not in ("alloc", "free", "unreachable", "return"):
            raise ValueError(f"unsupported instruction {op}")
    return "\n".join(lines)


def kernel_bindings(kernel, src):
    entry, params = {
        "gdn_activation": (ACTIVATION, ["head", "row", "plane"]),
        "gate_heads": (GATE, ["head", "token", "count", "lane"]),
        "top_mask": (TOP, ["lane", "row", "start", "stride", "row_stride", "col_stride"]),
        "reduce": (REDUCE, ["lane", "n"]),
        "top_token": (TOKEN, ["t", "row", "lane", "simd", "draft", "span", "part", "parts"]),
        "cache_rows": (
            CACHE,
            [
                "x",
                "y",
                "head",
                "width",
                "start",
                "count",
                "capacity",
                "head_stride",
                "row_stride",
                "first",
                "new_head_stride",
                "new_row_stride",
            ],
        ),
        "kv_pack": (PACK, ["row", "i"]),
        "accepted_history": (HISTORY, ["i", "keep"]),
        "select_eight": (ROUTER, ["row", "lane"]),
    }[kernel]
    declared = bindings(src.decode(), kernel, params)
    if kernel == "top_token":
        params[1] = "group.x"
        params[-2:] = ["group.y", "grid.y"]
    elif kernel == "top_mask":
        params = ["lane", "group.y", "start", "stride", "steps[0]", "steps[1]"]
    elif kernel == "gdn_activation":
        params = ["pos.x", "pos.y", "pos.z"]
    elif kernel == "gate_heads":
        params = ["group.x", "group.y", "groups.y", "lane"]
    return entry, params, declared, CALLS


def generate(source: Path, mir: Path | None, header: bool) -> str:
    src = source.read_bytes()
    kernel = source.stem
    template = source.with_suffix(".metal.in")
    if template.is_file():
        interfaces = json.loads((source.parent / "bindings.json").read_text())
        spec = interfaces["kernels"][kernel]
        matrix = interfaces.get("matrix", False)
        entry = (MATRIX if matrix else "") + template.read_text()
        calls = CALLS | (MATH if matrix else {}) | spec["operations"]
        params = list(spec["params"].values())
        declared = bindings(src.decode(), kernel, list(spec["params"]), calls)
    else:
        entry, params, declared, calls = kernel_bindings(kernel, src)

    def helper(match):
        name = match[1]
        spec = interfaces["helpers"][name]
        mapping, operations = spec["params"], spec["operations"]
        path = source.parent / "helpers" / f"{name}.rt"
        data = path.read_bytes()
        if mir and data != mir.with_name(path.name).read_bytes():
            raise ValueError(f"stale MIR source for {name}")
        signature = bindings(data.decode(), name, list(mapping), operations)
        fn = mir_entry(mir.with_name(f"{name}.mir"), name, signature) if mir else lower(data)
        return body(fn, list(mapping.values()), signature, operations)

    hints = {}
    if mir:
        kernel_ir = mir_entry(mir, kernel, declared, hints)
    else:
        pattern = rb"^pub const (\w+): u32 = (\d+);$"
        hints = {k.decode(): int(v) for k, v in re.findall(pattern, src, re.M)}
        kernel_ir = lower(re.sub(pattern, b"", src, flags=re.M))
    fields = set(re.findall(r"@const\((\w+)\)", entry))
    constants = {name: hints.pop(name) for name in fields}
    entry = re.sub(r"@const\((\w+)\)", lambda m: str(constants[m[1]]), entry)
    split_step = hints.pop("split_tile_step", 0)
    unroll = None
    if hints:
        if hints.keys() != {"unroll_bound", "unroll_step", "unroll_count"}:
            raise ValueError(f"incomplete loop unrolling hints for {kernel}")
        unroll = (hints["unroll_bound"], hints["unroll_step"], hints["unroll_count"])
    entry = re.sub(r"@body\((\w+)\)", helper, entry)
    code = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + entry
        + "\n"
        + body(
            kernel_ir,
            params,
            declared,
            calls,
            split_step=split_step,
            unroll=unroll,
        )
        + "\n}"
    )
    if kernel == "top_token":
        code += "\n#undef selection_at"
    if not header:
        return code
    return (
        f"// Generated by Rattle-Metal from {source.name}, SHA-256 {hashlib.sha256(src).hexdigest()}\n"
        f'#pragma once\ninline constexpr char {kernel}_source[] = R"msl(\n{code}\n)msl";'
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--mir", type=Path)
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()
    print(generate(args.source, args.mir, args.header))


if __name__ == "__main__":
    main()
