import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from group import externs
from packed import decode
from scalar import ROOT, lower
from specialize import (
    MAX_SLOTS,
    POINTERS,
    SCALARS,
    WIDTH,
    Aggregate,
    Function,
    Impl,
    at,
    specialize,
)

COMPARE = {"lt": "lo", "le": "ls", "gt": "hi", "ge": "hs", "eq": "eq", "ne": "ne"}
LOGIC = {"and": "and", "or": "orr", "xor": "eor"}
CALLBACK_TYPES = {"u32", "u64", "f64"}
HALF_BITS = ("fcvt h0, s0", "fmov w0, s0", "uxth w0, w0")
PLAN_INTRINSICS = {
    "half_from_f32_bits": ((("u32",), "u32"), ("fmov s0, w0", *HALF_BITS)),
    "half_via_f32": ((("f64",), "u32"), ("fcvt s0, d0", *HALF_BITS)),
    "root_f32": ((("f64",), "f64"), ("fcvt s0, d0", "fsqrt s0, s0", "fcvt d0, s0")),
}
RUNTIME = {
    "page_size": ((), "u32"),
    "emit": (("u32",), "u32"),
    "map_scratch": (("usize",), "usize"),
    "release_scratch": (("usize",), "u32"),
}


def declarations(ir: str):
    def symbol(value):
        return "".join(chr(int(n)) for n in value[1:].split("_"))

    error, *entries = ir.split("|")
    if error:
        raise ValueError(error)
    functions = {}
    structs = {}
    impls = {}
    for entry in entries:
        signature, *body = entry.split(";")
        header, *sections = signature.split("/")
        kind, ident, *args = header.split()
        if kind == "impl":
            trait, arity, *terms = args
            parts, methods = sections
            impls["w" + ident] = Impl(
                trait,
                tuple(methods.split()),
                tuple(parts.split("_")[1:]),
                int(arity),
                tuple(terms),
            )
            continue
        if kind == "type":
            arity, *terms = args
            metadata, *variants = sections
            alignment, tag, *orders = metadata.split()
            if orders and orders[-1] == "restricted":
                tag = orders.pop()
            if any(not order.startswith("o") for order in orders):
                raise ValueError("unsupported aggregate constraints")
            base, *numbers = tag.split("_")
            structs[ident] = Aggregate(
                int(arity),
                tuple(terms),
                tuple(tuple(row.split()) for row in variants),
                int(alignment),
                base,
                tuple(map(int, numbers)),
                tuple(tuple(map(int, order.split("_")[1:])) for order in orders),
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
    return functions, structs, impls


def reference(ir: str) -> list[Function]:
    return specialize(*declarations(ir))


def assembly(fn: Function, signatures: dict, statics=(), *, callbacks=None) -> str:
    if any(
        ty not in WIDTH and i not in fn.aggregates for i, ty in enumerate(fn.params)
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
        if index >= MAX_SLOTS:
            raise ValueError("ARM64 frame too large")
        return f"[sp, #{8 * index}]"

    def register(kind, reg):
        return ("x" if WIDTH[kind] == 64 else "w") + str(reg)

    def extend_argument(kind, reg):
        if kind in ("i8", "i16"):
            emit(("sxtb" if kind == "i8" else "sxth") + f" w{reg}, w{reg}")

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
        if kind in ("i8", "i16"):
            emit(f"ubfx w{reg}, w{reg}, #0, #{WIDTH[kind]}")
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

    def trait_words(trait):
        high, low = divmod(int(trait), 1 << 64)
        if not 0 <= high < 1 << 64:
            raise ValueError("trait ID exceeds 128 bits")
        return low, high

    def memory(kind, position, offset, outgoing):
        instruction = "str" if outgoing else "ldr"
        if WIDTH[kind] <= 8:
            instruction += "b"
        elif WIDTH[kind] == 16:
            instruction += "h"
        emit(f"{instruction} {register(kind, 9)}, [x{position}, #{offset}]")

    def map_tag(source, target, default, pairs):
        get(f"{target}_{default}", 11)
        for before, after in pairs:
            get(f"{source}_{before}", 10)
            emit("cmp x9, x10")
            get(f"{target}_{after}", 10)
            emit("csel x11, x10, x11, eq")
        emit("mov x9, x11")

    def load_address(base, offset):
        source = get(base, 0)
        if source not in POINTERS:
            raise ValueError("expected pointer address")
        if offset:
            get("usize_" + offset[0], 9)
            emit("add x0, x0, x9")
        return source

    def put_pointer(dst, source, reg):
        target = at(fn.locals, dst)
        if target not in POINTERS:
            raise ValueError("expected pointer destination")
        if source == "raw" and target == "ptr":
            emit(f"cbz x{reg}, " + trap)
        put(dst, target, reg)

    def transfer(index, kind, position, *, outgoing, result=False, borrowed=False):
        check_local(index, kind)
        if int(index) not in fn.aggregates:
            raise ValueError(f"unsupported aggregate type {kind}")
        shape, fields = fn.aggregates[int(index)]
        indirect = borrowed or shape.size > 16
        words = 1 if indirect else (shape.size + 7) // 8
        if position + words > 8:
            raise ValueError("aggregate parameter spills to stack")
        if result and indirect:
            if outgoing:
                emit(f"ldr x8, {slot('return_address')}")
            else:
                buffer_address(8, shape.size)
            position = 8
        elif outgoing and indirect and not borrowed:
            buffer_address(position, shape.size)
        elif outgoing and not indirect:
            for reg in range(position, position + words):
                emit(f"mov x{reg}, #0")
        for leaf, (local, (offset, ty)) in enumerate(zip(fields, shape.leaves)):
            if ty == "unit":
                if not outgoing:
                    put(local, "unit")
                continue
            guards = shape.guards.get(leaf, ()) if outgoing else ()
            skip = f"L_{fn.name}_skip_{len(lines)}"
            for tag, value in guards:
                kind = get("v" + fields[tag], 9)
                get(f"{kind}_{value}", 10)
                emit("cmp x9, x10")
                emit("b.ne " + skip)
            logical = ty
            niche = shape.niches.get(leaf)
            if niche:
                ty = niche.kind
            if outgoing:
                get("v" + local, 9, logical)
                if niche:
                    get(f"{logical}_{niche.host}", 10)
                    emit("cmp x9, x10")
                    emit("b.eq " + skip)
                    map_tag(logical, ty, 0, niche.guests.items())
            if indirect:
                memory(ty, position, offset, outgoing)
            else:
                word = position + offset // 8
                operation = f"bfi x{word}, x9" if outgoing else f"ubfx x9, x{word}"
                emit(f"{operation}, #{8 * (offset % 8)}, #{WIDTH[ty]}")
            if outgoing and (guards or leaf in shape.niches):
                lines.append(skip + ":")
            if not outgoing:
                if niche:
                    map_tag(
                        ty,
                        logical,
                        niche.host,
                        ((bits, guest) for guest, bits in niche.guests.items()),
                    )
                put(local, logical)
        return position + words

    buffers = {}
    buffer_size = 0

    def buffer_address(reg, size, owner=None):
        nonlocal buffer_size
        key = ("buffer", reg, size, owner)
        if key not in buffers:
            buffer_size += (size + 15) & -16
            buffers[key] = buffer_size
        pages, offset = divmod(buffers[key], 4096)
        if pages > 3:
            raise ValueError("ARM64 frame too large")
        emit(f"sub x{reg}, x29, #{offset}")
        if pages:
            emit(f"sub x{reg}, x{reg}, #{pages}, lsl #12")

    def arguments(params, operands=None, position=0, *, callback=False):
        fp = 0
        for i, kind in enumerate(params):
            value = operands[i] if operands is not None else f"v{i}"
            if kind == "unit":
                if operands is None:
                    put(str(i), kind)
                else:
                    get(value, 9, kind)
            elif kind == "f64" and not callback:
                if fp >= 8:
                    raise ValueError("stack parameters are not supported")
                if operands is None:
                    emit(f"fmov x9, d{fp}")
                    put(str(i), kind)
                else:
                    get(value, 9, kind)
                    emit(f"fmov d{fp}, x9")
                fp += 1
            elif kind in SCALARS:
                if position >= 8:
                    raise ValueError("stack parameters are not supported")
                if operands is None:
                    put(str(i), kind, position)
                else:
                    get(value, position, kind)
                    extend_argument(kind, position)
                position += 1
            else:
                if not value.startswith("v"):
                    raise ValueError("expected an aggregate argument")
                position = transfer(
                    value[1:], kind, position, outgoing=operands is not None
                )

    if fn.result not in SCALARS | {"unit"}:
        emit(f"str x8, {slot('return_address')}")
    if callbacks:
        if set(fn.params) - {"u32"} or fn.result not in {"u32", "unit"}:
            raise ValueError("plan arguments must use the u32 handle ABI")
        emit(f"str x0, {slot('context')}")
        emit(f"str x2, {slot('callback')}")
        for i, kind in enumerate(fn.params):
            emit(f"ldr w9, [x1, #{4 * i}]")
            put(str(i), kind)
    else:
        arguments(fn.params)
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
        elif op == "case":
            kind = get(args[0], 9)
            if kind not in SCALARS - POINTERS - {"f64"}:
                raise ValueError("invalid switch operand")
            branches.append(label)
            branch(label + "_else", True)
            for key in args[1].split("_")[1:]:
                get(kind + "_" + key, 10)
                emit("cmp x9, x10")
                emit("b.eq " + label + "_arm")
            emit("b " + label + "_else")
            lines.append(label + "_arm:")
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
        elif op == "static":
            dst, ident = args
            if ident not in statics:
                raise ValueError(f"missing static {ident}")
            symbol = "L_rattle_static_" + ident
            emit(f"adrp x9, {symbol}@PAGE")
            emit(f"add x9, x9, {symbol}@PAGEOFF")
            put_pointer(dst, "ptr", 9)
        elif op == "further":
            dst, base, index, stride = args
            source = load_address(base, ())
            if get(index, 9) not in ("usize", "isize"):
                raise ValueError("expected a pointer-sized index")
            get("usize_" + stride, 10)
            emit("madd x0, x9, x10, x0")
            put_pointer(dst, source, 0)
        elif op in ("fill_bytes", "load_bytes", "store_bytes"):
            local, value, size = args
            if op == "store_bytes":
                load_address(value, ())
                get("v" + local, 1, "ptr")
            else:
                buffer_address(0, int(size), ("local", local))
                if op == "fill_bytes":
                    get(value, 1, "u8")
                elif get(value, 1) not in POINTERS:
                    raise ValueError("expected a byte array address")
            get("usize_" + size, 2)
            emit("bl _memset" if op == "fill_bytes" else "bl _memmove")
            if op != "store_bytes":
                put(local, "ptr", 0)
        elif op == "frame":
            dst, size = args
            buffer_address(0, max(1, int(size)), pc)
            put(dst, "ptr", 0)
        elif op in ("addr", "from_addr", "with_addr", "ptr_offset", "distance"):
            dst, *values = args
            if op != "from_addr" and get(values[0], 9) not in POINTERS:
                raise ValueError("expected pointer operand")
            if op == "addr":
                put(dst, "usize")
            elif op == "distance":
                if get(values[1], 10) not in POINTERS:
                    raise ValueError("expected pointer difference")
                emit("sub x9, x9, x10")
                put(dst, "isize")
            else:
                if op == "ptr_offset":
                    get(values[1], 10, "isize")
                    emit("add x9, x9, x10")
                else:
                    get(values[-1], 9, "usize")
                put_pointer(dst, "raw", 9)
        elif op == "address":
            dst, base, *offset = args
            put_pointer(dst, load_address(base, offset), 0)
        elif op in ("store", "load"):
            store = op == "store"
            if store:
                ptr, kind, value, *offset = args
            else:
                dst, ptr, kind, *offset = args
            if ptr not in storage:
                load_address("v" + ptr, offset)
                if kind in SCALARS:
                    if store:
                        get(value, 9, kind)
                    memory(kind, 0, 0, store)
                    if not store:
                        put(dst, kind)
                elif kind != "unit":
                    if store and not value.startswith("v"):
                        raise ValueError("expected aggregate local")
                    transfer(
                        value[1:] if store else dst,
                        kind,
                        0,
                        outgoing=store,
                        borrowed=True,
                    )
                elif not store:
                    put(dst, kind)
                continue
            if offset or storage[ptr][0] != kind or kind not in SCALARS | {"unit"}:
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
        elif op == "not":
            dst, value, kind = args
            if kind not in SCALARS - POINTERS - {"f64"}:
                raise ValueError("expected integer or bool")
            get(value, 9, kind)
            reg = register(kind, 9)
            emit(f"mvn {reg}, {reg}")
            if WIDTH[kind] < 32:
                emit(f"ubfx w9, w9, #0, #{WIDTH[kind]}")
            put(dst, kind)
        elif op == "set":
            dst, operand = args
            source = get(operand, 9)
            if source in POINTERS:
                put_pointer(dst, source, 9)
            else:
                put(dst, source)
        elif op in ("cast", "truncate", "widen", "byte", "flag"):
            if op in ("cast", "truncate"):
                dst, source, target, operand = args
            else:
                dst, operand = args
                source, target = {
                    "widen": ("u32", "usize"),
                    "byte": ("u32", "u8"),
                    "flag": ("bool", "u32"),
                }[op]
            if op == "cast" and source == "u32" and target == "f64":
                get(operand, 9, source)
                emit("ucvtf d0, w9")
                emit("fmov x9, d0")
                put(dst, target)
                continue
            numeric = SCALARS - POINTERS - {"f64"}
            if source not in numeric or target not in numeric - {"bool"}:
                raise ValueError(f"unsupported conversion {source} to {target}")
            get(operand, 9, source)
            signed = source.startswith("i")
            if signed and WIDTH[source] < 64:
                emit(f"sbfx x9, x9, #0, #{WIDTH[source]}")
            if op != "truncate":
                if signed != target.startswith("i"):
                    emit("tbnz x9, #63, " + trap)
                if WIDTH[target] < WIDTH[source] or (
                    not signed and target.startswith("i")
                ):
                    operation = "sbfx" if target.startswith("i") else "ubfx"
                    emit(f"{operation} x10, x9, #0, #{WIDTH[target]}")
                    emit("cmp x10, x9")
                    emit("b.ne " + trap)
            if WIDTH[target] < 32:
                emit(f"ubfx w9, w9, #0, #{WIDTH[target]}")
            put(dst, target)
        elif op == "decode_niche":
            dst, value, host, *guests = args
            kind = get(value, 9)
            map_tag(kind, "u32", host, (pair.split("_")[::-1] for pair in guests))
            put(dst, "u32")
        elif op == "decode_tag":
            dst, value, *tags = args
            kind = get(value, 10)
            for i, tag in enumerate(tags):
                get(kind + "_" + tag, 11)
                emit("cmp x10, x11")
                get(f"u32_{i}", 9)
                emit("b.eq " + label)
            emit("b " + trap)
            lines.append(label + ":")
            put(dst, "u32")
        elif op == "code":
            dst, name = args
            if name not in signatures:
                raise ValueError("missing function pointer target")
            emit(f"adrp x9, _rattle_{name}@PAGE")
            emit(f"add x9, x9, _rattle_{name}@PAGEOFF")
            put(dst, "ptr")
        elif op == "if_table":
            pointer, index = args
            get(pointer, 9, "ptr")
            table = f"L_{fn.name}_table_{index}"
            emit(f"adrp x10, {table}@PAGE")
            emit(f"add x10, x10, {table}@PAGEOFF")
            emit("cmp x9, x10")
            branches.append(label)
            branch(label + "_else", True)
            emit("b.ne " + label + "_else")
        elif op == "vtable":
            dst, index, trait, *entries = args
            label = f"L_{fn.name}_table_{index}"
            emit(".section __DATA_CONST,__const")
            emit(".p2align 3")
            lines.append(label + ":")
            low, high = trait_words(trait)
            emit(f".quad {low}, {high}, {len(entries)}")
            for entry in entries:
                if entry not in signatures:
                    raise ValueError("missing table entry")
                emit(".quad _rattle_" + entry)
            emit(".text")
            emit(f"adrp x9, {label}@PAGE")
            emit(f"add x9, x9, {label}@PAGEOFF")
            put(dst, "ptr")
        elif op in ("indirect", "dispatch"):
            dst, pointer, *operands = args
            get(pointer, 16, "ptr")
            if op == "dispatch":
                trait, index, *operands = operands
                if not index.isdecimal() or int(index) > 4092:
                    raise ValueError("unsupported dynamic method index or parameters")
                emit("ldp x9, x10, [x16]")
                for reg, word in enumerate(trait_words(trait), 9):
                    get(f"usize_{word}", 11)
                    emit(f"cmp x{reg}, x11")
                    emit("b.ne " + trap)
                emit("ldr x10, [x16, #16]")
                emit(f"cmp x10, #{index}")
                emit("b.ls " + trap)
                emit(f"ldr x16, [x16, #{24 + 8 * int(index)}]")
            for i, value in enumerate(operands):
                if i >= 8:
                    raise ValueError("invalid indirect arity")
                kind = get(value, i)
                if kind not in SCALARS:
                    raise ValueError("invalid indirect argument")
                extend_argument(kind, i)
            result = at(fn.locals, dst)
            if result not in SCALARS | {"unit"}:
                raise ValueError("unsupported indirect result")
            emit("blr x16")
            put(dst, result, 0)
        elif op == "invoke":
            dst, name, *operands = args
            if name not in signatures:
                raise ValueError(f"unresolved ARM64 call: {name}")
            params, result = signatures[name]
            if len(params) != len(operands):
                raise ValueError("invalid call arity")
            if callbacks and pc in callbacks:
                if set(params) - CALLBACK_TYPES or result not in CALLBACK_TYPES | {"unit"}:
                    raise ValueError("invalid plan callback signature")
                arguments(params, operands, 2, callback=True)
                for i in range(len(params) + 2, 8):
                    emit(f"mov w{i}, wzr")
                emit(f"ldr x0, {slot('context')}")
                emit(f"mov w1, #{callbacks[pc]}")
                emit(f"ldr x16, {slot('callback')}")
                emit("blr x16")
                # The second return register carries exceptions independently of FP64 bits.
                emit(f"cbnz x1, L_{fn.name}_return")
                put(dst, result, 0)
                continue
            arguments(params, operands)
            aggregate = result not in SCALARS | {"unit"}
            if aggregate:
                check_local(dst, result)
                if int(dst) not in fn.aggregates:
                    raise ValueError("missing result layout")
                shape = fn.aggregates[int(dst)][0]
                if shape.size > 16:
                    buffer_address(8, shape.size)
            if callbacks is not None and name in PLAN_INTRINSICS:
                signature, instructions = PLAN_INTRINSICS[name]
                if (params, result) != signature:
                    raise ValueError(f"wrong intrinsic signature for {name}")
                for instruction in instructions:
                    emit(instruction)
            else:
                emit("bl _rattle_" + name)
            if result == "f64":
                emit("fmov x0, d0")
            if aggregate:
                transfer(dst, result, 0, outgoing=False, result=True)
            else:
                put(dst, result, 0)
        elif op == "return":
            if fn.result in SCALARS | {"unit"}:
                get(args[0], 0, fn.result)
                if fn.result == "f64":
                    emit("fmov d0, x0")
                extend_argument(fn.result, 0)
            else:
                if not args[0].startswith("v"):
                    raise ValueError("expected aggregate return")
                transfer(args[0][1:], fn.result, 0, outgoing=True, result=True)
            branch(None)
            emit("b L_" + fn.name + "_return")
        else:
            if len(args) not in (3, 4):
                raise ValueError(f"unsupported ARM64 instruction {op}")
            dst, x, y, *declared = args
            kind = get(x, 9, *declared)
            if op in ("shl", "shr"):
                if get(y, 10) not in ("i32", "u32", "usize", "u8"):
                    raise ValueError("expected integer shift amount")
            else:
                get(y, 10, kind)
            if kind == "f64":
                emit("fmov d0, x9")
                emit("fmov d1, x10")
                if op in COMPARE:
                    condition = {"lt": "mi", "le": "ls"}.get(op, op)
                    emit("fcmp d0, d1")
                    emit(f"cset w9, {condition}")
                    put(dst, "bool")
                elif op in ("fadd", "fsub", "fmul", "fdiv"):
                    emit(f"{op} d0, d0, d1")
                    emit("fmov x9, d0")
                    put(dst, kind)
                else:
                    raise ValueError(f"unsupported f64 instruction {op}")
                continue
            signed = kind.startswith("i")
            arithmetic = op in ("advance", "sub", "mul")
            if signed and WIDTH[kind] < 64 and (arithmetic or op in COMPARE):
                for reg in (9, 10):
                    emit(f"sbfx x{reg}, x{reg}, #0, #{WIDTH[kind]}")
            if op in COMPARE:
                if kind not in SCALARS:
                    raise ValueError("expected scalar comparison")
                emit("cmp x9, x10")
                emit("cset w9, " + (op if signed else COMPARE[op]))
                put(dst, "bool")
                continue
            if arithmetic and (signed or kind in ("u8", "u16")):
                instruction = "add" if op == "advance" else op
                if WIDTH[kind] < 64:
                    emit(f"{instruction} x9, x9, x10")
                    extract = "sbfx" if signed else "ubfx"
                    emit(f"{extract} x11, x9, #0, #{WIDTH[kind]}")
                    emit("cmp x9, x11")
                    emit("b.ne " + trap)
                elif op == "mul":
                    emit("smulh x11, x9, x10")
                    emit("mul x9, x9, x10")
                    emit("cmp x11, x9, asr #63")
                    emit("b.ne " + trap)
                else:
                    emit(f"{instruction}s x9, x9, x10")
                    emit("b.vs " + trap)
                put(dst, kind)
                continue
            if op in LOGIC and kind in SCALARS - POINTERS - {"f64"}:
                emit(f"{LOGIC[op]} x9, x9, x10")
                put(dst, kind)
                continue
            if op in ("advance", "sub"):
                if kind not in ("usize", "u64"):
                    raise ValueError("expected unsigned 64-bit operands")
                emit(("adds" if op == "advance" else "subs") + " x9, x9, x10")
                emit(("b.hs " if op == "advance" else "b.lo ") + trap)
                put(dst, kind)
                continue
            if kind not in ("u32", "usize", "u64"):
                raise ValueError(f"unsupported {kind} operands for {op}")
            xreg, yreg, tmp = (register(kind, i) for i in (9, 10, 11))
            if op in ("add32", "sub32") and kind == "u32":
                emit(op[:3] + "s w9, w9, w10")
                emit(("b.hs " if op == "add32" else "b.lo ") + trap)
            elif op == "mul32" and kind == "u32":
                emit("umull x9, w9, w10")
                emit("lsr x11, x9, #32")
                emit("cbnz x11, " + trap)
            elif op in ("wrapping_mul", "wrapping_add") and kind == "u64":
                emit(f"{op.removeprefix('wrapping_')} x9, x9, x10")
            elif op == "mul" and kind in ("usize", "u64"):
                emit("umulh x11, x9, x10")
                emit("cbnz x11, " + trap)
                emit("mul x9, x9, x10")
            elif op in ("div32", "rem32", "div", "rem") and op.endswith("32") == (
                kind == "u32"
            ):
                emit(f"cbz {yreg}, {trap}")
                if op.startswith("div"):
                    emit(f"udiv {xreg}, {xreg}, {yreg}")
                else:
                    emit(f"udiv {tmp}, {xreg}, {yreg}")
                    emit(f"msub {xreg}, {tmp}, {yreg}, {xreg}")
            elif op in ("shl", "shr"):
                emit(f"cmp x10, #{WIDTH[kind]}")
                emit("b.hs " + trap)
                emit(("lsl" if op == "shl" else "lsr") + f" {xreg}, {xreg}, {yreg}")
            else:
                raise ValueError(f"unsupported ARM64 instruction {op}")
            put(dst, kind)
    if (
        initialized is not None
        or blocks
        or branches
        or storage
        or not any(s[0] == "return" for s in fn.steps)
    ):
        raise ValueError("incomplete function")
    frame = buffer_size + ((len(slots) * 8 + 15) & ~15)
    if frame > 16384:
        raise ValueError("ARM64 frame too large")
    pages, remainder = divmod(frame, 4096)
    symbol = "_rattle_" + fn.name
    return "\n".join(
        [
            ".text",
            ".p2align 2",
            ".globl " + symbol,
            symbol + ":",
            "    stp x29, x30, [sp, #-16]!",
            "    mov x29, sp",
            *([f"    sub sp, sp, #{pages}, lsl #12"] if pages else []),
            f"    sub sp, sp, #{remainder}",
            *lines,
            trap + ":",
            "    brk #1",
            f"L_{fn.name}_return:",
            "    mov sp, x29",
            "    ldp x29, x30, [sp], #16",
            "    ret",
            "",
        ]
    )


def build(
    inputs: list[Path],
    output: Path,
    entry: str,
    obj: bool,
    bindings: Path | None = None,
):
    functions = []
    imports = {}
    for path in inputs:
        if path.suffix == ".rt" or bindings:
            source = (bindings or path).read_bytes()
            for name, params, result in externs(source.decode()):
                signature = params, result
                if (
                    not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII)
                    or not set(params) <= SCALARS
                    or result not in SCALARS | {"unit"}
                    or imports.setdefault(name, signature) != signature
                ):
                    raise ValueError(f"invalid external signature for {name}")
        if path.suffix == ".mir":
            functions.extend(decode(path.read_bytes(), imports if bindings else None))
        elif path.suffix == ".rt":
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
    parser.add_argument(
        "--bindings", type=Path, help="extern declarations for a packed MIR input"
    )
    parser.add_argument("--entry", default="main")
    parser.add_argument(
        "-c", action="store_true", help="emit a relocatable Mach-O object"
    )
    args = parser.parse_args()
    if args.bindings and (
        len(args.inputs) != 1
        or args.inputs[0].suffix != ".mir"
        or args.bindings.resolve() == args.output.resolve()
    ):
        parser.error("--bindings needs one MIR input and a distinct output")
    if any(p.resolve() == args.output.resolve() for p in args.inputs):
        parser.error("output would replace an input")
    (ROOT / ".build").mkdir(exist_ok=True)
    try:
        build(args.inputs, args.output, args.entry, args.c, args.bindings)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
