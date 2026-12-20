import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

from scalar import lower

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
    "fadd": "+",
    "fmul": "*",
}

CALLS = {
    "barrier": ("unit", "threadgroup_barrier(mem_flags::mem_threadgroup)"),
    "score": ("f32 u32", "scores[{0} * steps[1]]"),
    "bits": ("u32 f32", "(as_type<uint>({0}) & 0x7fffffffu)"),
    "write": ("unit u32 u32", "mask[{0}] = uchar({1})"),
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
    uint end = start + group.y + 1;
    auto scores = input + group.y * steps[0];
    auto mask = output + group.y * stride;
    threadgroup atomic_uint hist[256];
    threadgroup uint scratch[11];"""

REDUCE = """kernel void reduce(device const half* halves [[buffer(0)]],
    device const float* floats [[buffer(1)]], device const uint& n [[buffer(2)]],
    device float* output [[buffer(3)]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];"""


def bindings(source: str, kernel: str, params: list[str]) -> set[str]:
    (header,) = re.findall(r"pub\s+fn\s+" + kernel + r"\s*\(([^()]*)\)\s*\{", source)
    if "".join(header.split()) != ",".join(f"{name}:u32" for name in params):
        raise ValueError("unexpected threadgroup parameters")
    declared = set()
    for name, args, result in re.findall(
        r"safe\s+fn\s+(\w+)\s*\(([^()]*)\)\s*(?:->\s*(\w+))?\s*;", source
    ):
        types = [arg.split(":")[1].strip() for arg in args.split(",") if arg.strip()]
        if name not in CALLS or [result or "unit", *types] != CALLS[name][0].split():
            raise ValueError(f"unsupported GPU signature for {name}")
        declared.add(name)
    return declared


def body(ir: str, params: list[str], declared: set[str]) -> str:
    signature, *steps = ir.split(";")
    if signature.split() != ["scalar-v4", "unit", *(["u32"] * len(params))]:
        raise ValueError(f"unexpected GPU signature: {signature}")
    ops = [s.split() for s in steps]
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
        if x.startswith("u32_"):
            return x[4:] + "u"
        if x.startswith("f32_"):
            return f"as_type<float>({x[4:]}u)"
        return values[x]

    for pc, (op, *args) in enumerate(ops):
        if op in ("block", "loop"):
            stack.append(pc)
            if op == "loop":
                emit("while (true) {")
                indent += 1
                closing.add(ends[pc])
        elif op in ("end", "repeat"):
            stack.pop()
            if pc in closing:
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
            if depth + 1 == len(stack):
                emit("return;")
            elif depth == 1 and ops[pc + 1] == ["end"]:
                if ops[pc + 2] != ["unreachable"] and ops[pc + 2][-1] != "unit_0":
                    raise ValueError("non-unit alternate branch")
            elif depth != 2 or ops[pc + 2] != ["repeat"]:
                raise ValueError("unsupported GPU jump")
        elif op == "set":
            dst, src = args
            values["v" + dst] = "" if src == "unit_0" else read(src)
        elif op == "store":
            slot, kind, src = args
            if kind == "unit":
                continue
            if kind not in ("u32", "f32", "bool"):
                raise ValueError(f"unsupported GPU storage {kind}")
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
            dst, x, y = args
            values["v" + dst] = f"({read(x)} {BINARY[op]} {read(y)})"
        elif op == "flag":
            dst, x = args
            values["v" + dst] = f"uint({read(x)})"
        elif op == "invoke":
            dst, symbol, *operands = args
            name = "".join(chr(int(i)) for i in symbol[1:].split("_"))
            if name not in declared:
                raise ValueError(f"unknown GPU operation {name}")
            signature, template = CALLS[name]
            expr = template.format(*map(read, operands))
            if signature.startswith("unit"):
                emit(expr + ";")
                values["v" + dst] = ""
            else:
                emit(f"auto v{dst} = {expr};")
                values["v" + dst] = "v" + dst
        elif op not in ("alloc", "free", "unreachable", "return"):
            raise ValueError(f"unsupported GPU instruction {op}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()
    src = args.source.read_bytes()
    kernel = args.source.stem
    entry, params = {
        "top_mask": (TOP, ["lane", "end", "stride"]),
        "reduce": (REDUCE, ["lane", "n"]),
    }[kernel]
    declared = bindings(src.decode(), kernel, params)
    code = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + entry
        + "\n"
        + body(lower(src), params, declared)
        + "\n}"
    )
    if args.header:
        print(
            f"// Generated by Rattle-Metal from {args.source.name}, SHA-256 {hashlib.sha256(src).hexdigest()}"
        )
        print("#pragma once")
        print(f'inline constexpr char {kernel}_source[] = R"msl(\n{code}\n)msl";')
    else:
        print(code)


if __name__ == "__main__":
    main()
