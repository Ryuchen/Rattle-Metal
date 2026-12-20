import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from group import externs
from packed import decode
from scalar import ROOT, lower
from specialize import SCALARS, WIDTH, Function, Struct, specialize

COMPARE = {"lt": "lo", "le": "ls", "gt": "hi", "ge": "hs", "eq": "eq", "ne": "ne"}
LOGIC = {"and": "and", "or": "orr", "xor": "eor"}
RUNTIME = {
    "page_size": ((), "u32"),
    "emit": (("u32",), "u32"),
    "map_scratch": (("usize",), "usize"),
    "release_scratch": (("usize",), "u32"),
}


def reference(ir: str) -> list[Function]:
    def symbol(value):
        return "".join(chr(int(n)) for n in value[1:].split("_"))

    error, *entries = ir.split("|")
    if error:
        raise ValueError(error)
    functions = {}
    structs = {}
    for entry in entries:
        signature, *body = entry.split(";")
        header, *sections = signature.split("/")
        kind, ident, *args = header.split()
        if kind == "type":
            arity, *terms = args
            structs[ident] = Struct(
                int(arity), tuple(terms), tuple(sections[0].split())
            )
            continue
        if kind != "fn":
            raise ValueError(header)
        name, result, arity, *terms = args
        params, variables = (tuple(section.split()) for section in sections)
        steps = []
        for line in body:
            op, *args = line.split()
            if op == "invoke":
                args[1] = symbol(args[1])
            elif op == "call":
                op = "apply"
            steps.append((op, *args))
        functions[ident] = Function(
            symbol(name),
            params,
            result,
            steps,
            params + variables,
            int(arity),
            tuple(terms),
        )
    return specialize(functions, structs)


def assembly(fn: Function, signatures: dict) -> str:
    if (
        len(fn.params) > 8
        or not set(fn.params) <= SCALARS
        or fn.result not in SCALARS | {"unit"}
    ):
        raise ValueError(f"unsupported Darwin ABI for {fn.name}")
    slots = {}
    types = {}
    storage = {}
    blocks = []
    branches = []
    initialized = set()
    incoming = {}
    lines = []
    trap = f"L_{fn.name}_trap"

    def emit(code):
        lines.append("    " + code)

    def slot(key):
        index = slots.setdefault(key, len(slots))
        if index >= 510:
            raise ValueError("ARM64 frame too large")
        return f"[sp, #{8 * index}]"

    def register(kind, reg):
        return ("x" if kind == "usize" else "w") + str(reg)

    def check_local(dst, kind):
        if int(dst) >= len(fn.locals) or fn.locals[int(dst)] != kind:
            raise ValueError(f"invalid MIR local {dst} for {kind}")

    def define(key):
        if initialized is not None:
            initialized.add(key)

    def require(key):
        if initialized is not None and key not in initialized:
            raise ValueError(f"read before assignment: {key}")

    def put(dst, kind, reg=9):
        check_local(dst, kind)
        key = "v" + dst
        define(key)
        if types.setdefault(key, kind) != kind:
            raise ValueError(f"conflicting types for {key}")
        if kind != "unit":
            emit(f"str {register(kind, reg)}, {slot(key)}")

    def get(src, reg, expected=None):
        if src in types:
            require(src)
            kind = types[src]
            if kind != "unit":
                emit(f"ldr {register(kind, reg)}, {slot(src)}")
        else:
            kind, _, bits = src.partition("_")
            if kind not in SCALARS | {"unit"} or not bits.isdecimal():
                raise ValueError(f"invalid scalar operand {src}")
            value = int(bits)
            if value >= 1 << WIDTH[kind]:
                raise ValueError(f"out of range: {src}")
            if kind != "unit":
                dest = register(kind, reg)
                emit(f"movz {dest}, #{value & 65535}")
                for shift in range(16, value.bit_length(), 16):
                    emit(f"movk {dest}, #{(value >> shift) & 65535}, lsl #{shift}")
        if expected and expected != kind:
            raise ValueError(f"expected {expected}, got {kind}")
        return kind

    def branch(target, conditional=False):
        nonlocal initialized
        if initialized is not None:
            if target:
                incoming.setdefault(target, initialized.copy()).intersection_update(
                    initialized
                )
            if not conditional:
                initialized = None

    def merge(target):
        nonlocal initialized
        branch(target)
        initialized = incoming.pop(target, None)
        lines.append(target + ":")

    def jump(depth, conditional=False):
        if len(blocks) <= depth:
            raise ValueError("exit outside enclosing block")
        kind, target = blocks[-1 - depth]
        branch(target if kind == "block" else None, conditional)
        return target

    for i, kind in enumerate(fn.params):
        put(str(i), kind, i)
    for pc, (op, *args) in enumerate(fn.steps):
        label = f"L_{fn.name}_{pc}"
        if op in ("block", "loop"):
            blocks.append((op, label))
            if op == "loop":
                lines.append(label + ":")
        elif op in ("end", "repeat"):
            if not blocks or blocks[-1][0] != ("loop" if op == "repeat" else "block"):
                raise ValueError("unbalanced control flow")
            _, target = blocks.pop()
            if op == "repeat":
                emit("b " + target)
                branch(None)
            else:
                merge(target)
        elif op == "exit":
            emit("b " + jump(int(args[0])))
        elif op == "unless":
            get(args[0], 9, "bool")
            emit("cbz w9, " + jump(0, True))
        elif op == "if":
            get(args[0], 9, "bool")
            branches.append(label)
            branch(label + "_else", True)
            emit("cbz w9, " + label + "_else")
        elif op == "else":
            emit("b " + branches[-1])
            branch(branches[-1])
            merge(branches[-1] + "_else")
        elif op == "endif":
            merge(branches.pop())
        elif op == "unreachable":
            branch(None)
            emit("b " + trap)
        elif op == "alloc":
            ptr, kind = args
            check_local(ptr, "ptr")
            if ptr in storage:
                raise ValueError("overlapping storage")
            storage[ptr] = (kind, f"slot{pc}")
        elif op == "free":
            del storage[args[0]]
        elif op in ("store", "load"):
            if op == "store":
                ptr, kind, value = args
            else:
                dst, ptr, kind = args
            if (
                ptr not in storage
                or storage[ptr][0] != kind
                or kind not in SCALARS | {"unit"}
            ):
                raise ValueError("unsupported stack access")
            key = storage[ptr][1]
            address = slot(key)
            if op == "store":
                get(value, 9, kind)
                define(key)
                if kind != "unit":
                    emit(f"str {register(kind, 9)}, {address}")
            else:
                require(key)
                if kind != "unit":
                    emit(f"ldr {register(kind, 9)}, {address}")
                put(dst, kind)
        elif op == "set":
            put(args[0], get(args[1], 9))
        elif op == "widen":
            get(args[1], 9, "u32")
            put(args[0], "usize")
        elif op == "flag":
            get(args[1], 9, "bool")
            put(args[0], "u32")
        elif op == "invoke":
            dst, name, *operands = args
            if name not in signatures:
                raise ValueError(f"unresolved ARM64 call: {name}")
            params, result = signatures[name]
            if len(params) != len(operands) or len(params) > 8:
                raise ValueError("invalid call arity")
            for i, (value, kind) in enumerate(zip(operands, params)):
                get(value, i, kind)
            emit("bl _rattle_" + name)
            put(dst, result, 0)
        elif op == "return":
            get(args[0], 0, fn.result)
            branch(None)
            emit("b L_" + fn.name + "_return")
        else:
            if len(args) not in (3, 4):
                raise ValueError(f"unsupported ARM64 instruction {op}")
            dst, x, y, *declared = args
            kind = get(x, 9, *declared)
            get(y, 10, kind)
            if op in ("advance", "sub"):
                if kind != "usize":
                    raise ValueError("expected usize operands")
                emit(("adds" if op == "advance" else "subs") + " x9, x9, x10")
                emit(("b.hs " if op == "advance" else "b.lo ") + trap)
                put(dst, kind)
                continue
            if kind != "u32" and not (kind == "usize" and op in COMPARE):
                raise ValueError(f"unsupported {kind} operands for {op}")
            if op in COMPARE:
                emit(f"cmp {register(kind, 9)}, {register(kind, 10)}")
                emit("cset w9, " + COMPARE[op])
            elif op in LOGIC:
                emit(LOGIC[op] + " w9, w9, w10")
            elif op in ("add32", "sub32"):
                emit(op[:3] + "s w9, w9, w10")
                emit(("b.hs " if op == "add32" else "b.lo ") + trap)
            elif op == "mul32":
                emit("umull x9, w9, w10")
                emit("lsr x11, x9, #32")
                emit("cbnz x11, " + trap)
            elif op in ("div32", "rem32"):
                emit("cbz w10, " + trap)
                if op == "div32":
                    emit("udiv w9, w9, w10")
                else:
                    emit("udiv w11, w9, w10")
                    emit("msub w9, w11, w10, w9")
            elif op in ("shl", "shr"):
                emit("cmp w10, #32")
                emit("b.hs " + trap)
                emit(("lsl" if op == "shl" else "lsr") + " w9, w9, w10")
            else:
                raise ValueError(f"unsupported ARM64 instruction {op}")
            put(dst, "bool" if op in COMPARE else "u32")
    if (
        initialized is not None
        or blocks
        or branches
        or storage
        or not any(s[0] == "return" for s in fn.steps)
    ):
        raise ValueError("incomplete function")
    frame = (len(slots) * 8 + 15) & ~15
    symbol = "_rattle_" + fn.name
    return "\n".join(
        [
            ".text",
            ".p2align 2",
            ".globl " + symbol,
            symbol + ":",
            "    stp x29, x30, [sp, #-16]!",
            "    mov x29, sp",
            f"    sub sp, sp, #{frame}",
            *lines,
            trap + ":",
            "    brk #1",
            f"L_{fn.name}_return:",
            f"    add sp, sp, #{frame}",
            "    ldp x29, x30, [sp], #16",
            "    ret",
            "",
        ]
    )


def build(inputs: list[Path], output: Path, entry: str, obj: bool):
    functions = []
    imports = {}
    for path in inputs:
        if path.suffix == ".mir":
            functions.extend(decode(path.read_bytes()))
        elif path.suffix == ".rt":
            source = path.read_bytes()
            for name, params, result in externs(source.decode()):
                signature = params, result
                if (
                    not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII)
                    or not set(params) <= SCALARS
                    or result not in SCALARS | {"unit"}
                    or imports.setdefault(name, signature) != signature
                ):
                    raise ValueError(f"invalid external signature for {name}")
            functions.extend(reference(lower(source, native=True)))
        else:
            raise ValueError(f"expected .mir or .rt input: {path}")
    link(functions, imports, output, entry, obj)


def link(functions: list[Function], imports: dict, output: Path, entry: str, obj: bool):
    signatures = RUNTIME.copy()
    for fn in functions:
        if (
            not re.fullmatch(r"[A-Za-z_]\w*", fn.name, re.ASCII)
            or fn.name in signatures
        ):
            raise ValueError(f"invalid or duplicate symbol {fn.name}")
        signatures[fn.name] = (fn.params, fn.result)
    for name, signature in imports.items():
        if obj:
            signatures.setdefault(name, signature)
        if signatures.get(name) != signature:
            raise ValueError(f"missing or incompatible import: {name}")
    if not functions:
        raise ValueError("empty compilation unit")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)
        objects = []
        target = ["xcrun", "clang", "-arch", "arm64", "-mmacosx-version-min=13.0"]
        for i, fn in enumerate(functions):
            path = directory / f"unit{i}.o"
            subprocess.run(
                [*target, "-x", "assembler", "-c", "-", "-o", path],
                input=assembly(fn, signatures),
                text=True,
                check=True,
            )
            objects.append(path)
        result = directory / "product"
        if obj:
            subprocess.run(
                ["xcrun", "ld", "-arch", "arm64", "-r", *objects, "-o", result],
                check=True,
            )
        else:
            if entry in RUNTIME or entry not in signatures:
                raise ValueError("missing executable entry")
            params, kind = signatures[entry]
            if kind != "u32" or set(params) - {"u32"}:
                raise ValueError("command entry must use u32 arguments and result")
            args = ", ".join(f"args[{i}]" for i in range(len(params)))
            declaration = ", ".join(params) or "void"
            driver = directory / "entry.c"
            driver.write_text(
                '#include "darwin.h"\n'
                + f"extern u32 rattle_{entry}({declaration});\n"
                + f"const unsigned arity = {len(params)};\n"
                + f"u32 run(const u32 *args) {{ (void)args; return rattle_{entry}({args}); }}\n"
            )
            subprocess.run(
                [
                    *target,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O2",
                    "-I",
                    ROOT / "runtime",
                    driver,
                    ROOT / "runtime/darwin.c",
                    ROOT / "runtime/main.c",
                    *objects,
                    "-o",
                    result,
                ],
                check=True,
            )
        result.replace(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--entry", default="main")
    parser.add_argument(
        "-c", action="store_true", help="emit a relocatable Mach-O object"
    )
    args = parser.parse_args()
    if any(p.resolve() == args.output.resolve() for p in args.inputs):
        parser.error("output would replace an input")
    (ROOT / ".build").mkdir(exist_ok=True)
    try:
        build(args.inputs, args.output, args.entry, args.c)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
