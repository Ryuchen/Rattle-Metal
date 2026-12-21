# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Wire format and checksum adapted from Rattle compiler/{cli,encoding,mir}.
from __future__ import annotations

import struct

from specialize import Aggregate, Function, Impl, at, specialize

SOURCE = b"178810e5606b0129"
MASK = (1 << 64) - 1
SEED = 0x8F3AD52C69E41B7D


def checksum(data: bytes) -> bytes:
    def mix(state, word):
        value = state ^ (word * 0xD6B14C937E25A8F7 & MASK)
        return ((value << 29) | (value >> 35)) * SEED & MASK

    lanes = [SEED] * 4
    for block in struct.iter_unpack("<4Q", data + bytes(32 - len(data) % 32)):
        lanes = [mix(state, word) for state, word in zip(lanes, block)]
    state = len(data)
    for lane in lanes:
        state = mix(state, lane)
    return state.to_bytes(8, "little")


INTEGERS = {
    0: "u8",
    1: "u16",
    2: "u32",
    3: "u64",
    5: "i8",
    6: "i16",
    7: "i32",
    8: "i64",
}


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n):
        start = self.pos
        self.pos += n
        if n < 0 or self.pos > len(self.data):
            raise ValueError("truncated Rattle MIR")
        return self.data[start : self.pos]

    def done(self):
        if self.pos != len(self.data):
            raise ValueError("trailing Rattle MIR data")

    def number(self, size=1):
        return int.from_bytes(self.take(size), "little")

    def count(self):
        first = self.number()
        if first < 255:
            return first
        value = self.number(4)
        if value < 255:
            raise ValueError("noncanonical MIR length")
        return value

    def checked(self, size):
        data = self.take(size)
        if self.take(8) != checksum(data):
            raise ValueError("Rattle MIR checksum mismatch")
        return data

    def empty(self, what):
        if self.count():
            raise ValueError(f"unsupported {what}")

    def sequence(self, read):
        size = self.count()
        if not size:
            return []
        part = Reader(self.take(self.number(4)))
        values = [read(part) for _ in range(size - 1)]
        part.done()
        return values

    def ty(self):
        tag = self.number()
        if tag == 9:
            return f"g{self.count()}"
        if tag == 4:
            return "raw"
        if tag in (0, 1, 2, 3, 5):
            return {0: "unit", 1: "bool", 2: "usize", 3: "isize", 5: "ptr"}[tag]
        if tag == 7:
            precision = self.number()
            if precision in (0, 1):
                return ("f32", "f64")[precision]
        if tag == 6:
            kind = self.number()
            if kind in INTEGERS:
                return INTEGERS[kind]
        raise ValueError(f"unsupported packed MIR type {tag}")

    def term(self):
        tag = self.number()
        if tag == 0:
            return self.ty()
        if tag in (1, 2, 3):
            self.ty()
            if tag == 1:
                self.number(8)
            elif tag == 2:
                self.count()
        elif tag in (4, 8):
            return (
                ("n" if tag == 4 else "w")
                + str(self.number(8))
                + "".join(f"_{i}" for i in self.sequence(Reader.count))
            )
        elif tag == 9:
            return f"p{self.count()}_{self.count()}"
        elif tag == 10:
            self.count()
            self.sequence(Reader.count)
        elif tag == 5:
            return f"c{self.number(8)}"
        elif tag == 6:
            return f"a{self.count()}_{self.count()}"
        elif tag == 7:
            self.count()
            self.count()
        else:
            raise ValueError(f"unknown MIR term {tag}")

        return "opaque"

    def generic_argument(self):
        kind = self.number()
        if kind == 0:
            return str(self.count())
        pointer = self.operand()
        if kind not in (1, 2) or not pointer.startswith("v"):
            raise ValueError("unsupported runtime argument")
        return "d" + pointer[1:] + (f":{self.count()}" if kind == 2 else "")

    def field(self):
        if self.number():
            raise ValueError("unsupported projection")
        variant, index = self.count(), self.count()
        return f"{variant}:{index}" if variant else str(index)

    def operand(self):
        tag = self.number()
        if tag == 0:
            return f"v{self.count()}"
        if tag == 1:
            return f"{self.ty()}_{self.number(8)}"
        raise ValueError("unsupported MIR operand")

    def place(self):
        ptr = self.operand()
        if not ptr.startswith("v"):
            raise ValueError("expected a local address")
        ty = self.ty()
        fields = self.sequence(Reader.field)
        return ptr[1:], ty, ".".join(fields)

    def assign(self, dst):
        tag = self.number()
        if tag == 0:
            return ("set", dst, self.operand())
        if tag == 1:
            if self.number() != 1:
                raise ValueError("unsupported unary operator")
            kind = self.ty()
            return ("not", dst, self.operand(), kind)
        if tag == 27:
            intrinsic = self.number()
            if intrinsic == 4:
                kind = self.ty()
                (value,) = self.sequence(Reader.operand)
                return ("fill", dst, kind, value)
            signatures = {
                9: ("ptr_offset", 2),
                10: ("distance", 2),
                11: ("addr", 1),
                12: ("with_addr", 2),
                13: ("addr", 1),
                14: ("from_addr", 1),
            }
            if intrinsic not in signatures:
                raise ValueError(f"unsupported intrinsic {intrinsic}")
            name, arity = signatures[intrinsic]
            args = self.sequence(Reader.operand)
            if len(args) != arity:
                raise ValueError(f"invalid arity for {name}")
            return (name, dst, *args)
        if tag == 10:
            kind = self.ty()
            return (
                "construct",
                dst,
                kind,
                str(self.count()),
                *self.sequence(Reader.operand),
            )
        if tag == 11:
            value = self.operand()
            return ("extract", dst, value, f"{self.count()}:{self.count()}")
        if tag == 12:
            return ("variant", dst, self.operand())
        if tag == 15:
            ptr, kind, fields = self.place()
            if fields:
                raise ValueError("projected enum tag")
            return ("variant_at", dst, ptr, kind)
        if tag in (16, 17):
            return ("size" if tag == 16 else "align", dst, self.ty())
        if tag == 20:
            return ("const", dst, str(self.count()))
        if tag == 22:
            self.empty("non-function pointer")
            return ("fnptr", dst, self.target(str(self.number(8))))
        if tag == 24:
            return ("table", dst, str(self.count()))
        if tag in (13, 14):
            ptr, kind, fields = self.place()
            if fields:
                return (
                    "field" if tag == 13 else "field_address",
                    dst,
                    ptr,
                    fields,
                    kind,
                )
            if tag == 14:
                return ("address", dst, "v" + ptr)
            return ("load", dst, ptr, kind)
        if tag in (4, 5):
            return (
                "cast" if tag == 4 else "truncate",
                dst,
                self.ty(),
                self.ty(),
                self.operand(),
            )
        if tag == 2:
            op = self.number()
            names = {
                0: "add32",
                1: "sub32",
                2: "mul32",
                3: "div32",
                4: "rem32",
                10: "and",
                11: "or",
                12: "xor",
                14: "shl",
                15: "shr",
                21: "eq",
                22: "ne",
                23: "lt",
                24: "le",
                25: "gt",
                26: "ge",
            }
            if op not in names:
                raise ValueError(f"unsupported binary operator {op}")
            mode = self.number() if op < 5 or op in (14, 15) else 0
            ty = self.ty()
            if ty in ("f32", "f64"):
                if op < 4 and mode == 0:
                    names[op] = ("fadd", "fsub", "fmul", "fdiv")[op]
                elif not 21 <= op <= 26:
                    raise ValueError(f"unsupported {ty} operation {op}, mode {mode}")
            elif mode != 0:
                raise ValueError("expected strict integer arithmetic")
            elif (
                op < 3
                and ty != "u32"
                and (ty in INTEGERS.values() or ty in ("usize", "isize"))
            ):
                names[op] = ("advance", "sub", "mul")[op]
            elif ty in ("usize", "u64") and op in (3, 4):
                names[op] = "div" if op == 3 else "rem"
            elif ty not in ("u32", "usize", "u64") and op in (0, 1, 2, 3, 4, 14, 15):
                raise ValueError(f"unsupported {ty} binary operation")
            return (names[op], dst, self.operand(), self.operand(), ty)
        raise ValueError(f"unsupported MIR rvalue {tag}")

    def target(self, name):
        return name + "".join(f"_{i}" for i in self.sequence(Reader.generic_argument))

    def key(self):
        tag = self.number()
        if tag == 0:
            return self.count()
        if tag == 1:
            return self.number(8)
        raise ValueError("unsupported switch key")

    def arm(self, depth):
        keys = self.sequence(Reader.key)
        body = []
        self.body(body, depth + 1)
        return "k" + "".join(f"_{n}" for n in keys), body

    def body(self, steps, depth=0):
        if depth > 128:
            raise ValueError("MIR nesting limit")
        size = self.count()
        if not size:
            return
        reader = Reader(self.take(self.number(4)))
        for _ in range(size - 1):
            tag = reader.number()
            if tag == 0:
                steps.append(reader.assign(str(reader.count())))
            elif tag == 1:
                ptr, kind, fields = reader.place()
                if fields:
                    steps.append(("store_field", ptr, fields, kind, reader.operand()))
                else:
                    steps.append(("store", ptr, kind, reader.operand()))
            elif tag == 4:
                dst = str(reader.count())
                call_kind = reader.number()
                if call_kind == 0:
                    prefix = ("apply", dst)
                    target = str(reader.number(8))
                elif call_kind == 1:
                    witness = reader.number()
                    if witness == 0:
                        prefix = ("method", dst, str(reader.count()))
                    elif witness == 1:
                        prefix = ("dispatch", dst, reader.operand())
                    else:
                        raise ValueError("unsupported witness projection")
                    prefix += (str(reader.number(8)),)
                    target = str(reader.count())
                elif call_kind == 2:
                    steps.append(
                        (
                            "indirect",
                            dst,
                            reader.operand(),
                            *reader.sequence(Reader.operand),
                        )
                    )
                    continue
                else:
                    raise ValueError("unsupported function reference")
                steps.append(
                    (*prefix, reader.target(target), *reader.sequence(Reader.operand))
                )
            elif tag == 6:
                slot = str(reader.count())
                steps.append(("alloc", slot, reader.ty()))
                reader.body(steps, depth + 1)
                steps.append(("free", slot))
            elif tag == 8:
                steps.append(("if", reader.operand()))
                reader.body(steps, depth + 1)
                steps.append(("else",))
                reader.body(steps, depth + 1)
                steps.append(("endif",))
            elif tag == 9:
                value = reader.operand()
                arms = reader.sequence(lambda r: r.arm(depth))
                for keys, body in arms:
                    steps.append(("case", value, keys))
                    steps.extend(body)
                    steps.append(("else",))
                reader.body(steps, depth + 1)
                steps.extend([("endif",)] * len(arms))
            elif tag in (10, 11):
                steps.append(("block" if tag == 10 else "loop",))
                reader.body(steps, depth + 1)
                steps.append(("end" if tag == 10 else "repeat",))
            elif tag == 12:
                steps.append(("exit", str(reader.count())))
            elif tag == 13:
                steps.append(("return", reader.operand()))
            elif tag == 16:
                steps.append(("unreachable",))
            else:
                raise ValueError(f"unsupported MIR statement {tag}")
        reader.done()

    def method(self):
        return str(self.number(8)) + "".join(
            f"_{i}" for i in self.sequence(Reader.count)
        )

    def discriminant(self):
        negative, distance = self.number(), self.number(8)
        if negative > 1 or distance >= 1 << 63:
            raise ValueError("invalid discriminant")
        return -1 - distance if negative else distance

    def declaration(self):
        tag = self.number()
        if tag == 1:
            trait = str(self.number(8))
            arity = self.count()
            terms = self.sequence(Reader.term)
            parts = tuple(map(str, self.sequence(Reader.count)))
            self.empty("implementation constants")
            methods = tuple(self.sequence(Reader.method))
            self.done()
            return Impl(trait, methods, parts, arity, tuple(terms))
        if tag:
            raise ValueError("unsupported MIR declaration")
        arity = self.count()
        terms = tuple(self.sequence(Reader.term))
        variants = self.sequence(lambda r: tuple(r.sequence(Reader.ty)))
        orders = tuple(self.sequence(lambda r: tuple(r.sequence(Reader.count))))
        numbers = tuple(self.sequence(Reader.discriminant))
        explicit = self.number()
        tag = INTEGERS.get(self.number()) if explicit else "auto"
        if explicit > 1 or tag is None:
            raise ValueError("unsupported tag type")
        alignment = self.number(8)
        self.empty("custom valid range")
        self.empty("hidden niche")
        self.done()
        return Aggregate(arity, terms, tuple(variants), alignment, tag, numbers, orders)

    def function(self, name):
        arity = self.count()
        terms = tuple(self.sequence(Reader.term))
        params = tuple(self.sequence(Reader.ty))
        result = self.ty()
        variables = self.sequence(Reader.ty)
        self.empty("coroutine entry")
        steps = []
        self.body(steps)
        self.done()
        return Function(
            name, params, result, steps, params + tuple(variables), arity, terms
        )


def item_id(*path: str) -> str:
    # Rattle compiler/base/src/item.rt hashes each path component with a delimiter.
    value = 0xCBF29CE484222325
    for byte in b"\xff".join(part.encode() for part in path) + b"\xff":
        value = (value ^ byte) * 0x100000001B3 & MASK
    return str(value)


def bind_foreign(fn: Function, crate: str, imports: dict):
    foreign = {item_id(crate, "extern-" + key): key for key in imports}
    wrapping = {
        item_id("core", "num", "unsigned", "arithmetic", "impl-u64", op): op
        for op in ("wrapping_mul", "wrapping_add")
    }
    for pc, step in enumerate(fn.steps):
        if step[0] != "apply":
            continue
        _, dst, target, *args = step
        if target in wrapping:
            if len(args) != 2 or at(fn.locals, dst) != "u64":
                raise ValueError("invalid u64 arithmetic signature")
            fn.steps[pc] = (wrapping[target], dst, *args, "u64")
            continue
        if target not in foreign:
            continue
        name = foreign[target]
        types = tuple(
            at(fn.locals, arg[1:]) if arg.startswith("v") else arg.split("_")[0]
            for arg in args
        )
        if (types, at(fn.locals, dst)) != imports[name]:
            raise ValueError(f"MIR signature disagrees with binding for {name}")
        fn.steps[pc] = ("invoke", dst, name, *args)


def decode(data: bytes, imports: dict | None = None) -> list[Function]:
    header, _, payload = data.partition(b"\n")
    if header != b"rattle " + SOURCE + b" mir":
        raise ValueError("expected pinned compiler's rattle mir file")
    file = Reader(payload)
    versions = file.checked(file.number(8) - 8)
    if versions != bytes(2) or file.checked(4) != struct.pack("<I", 128):
        raise ValueError("unsupported MIR versions or type depth")
    unit = Reader(file.checked(len(payload) - file.pos - 8))
    functions = {}
    structs = {}
    impls = {}
    for functions_first in (True, False):
        for _ in range(unit.count()):
            ident = str(unit.number(8))
            path = unit.take(unit.count()).decode().split("::")
            name = path[-1]
            if ident in functions or ident in structs or "w" + ident in impls:
                raise ValueError("duplicate MIR item ID")
            item = Reader(unit.take(unit.number(4)))
            if functions_first:
                fn = item.function(name)
                if imports is not None:
                    bind_foreign(fn, path[0], imports)
                functions[ident] = fn
            else:
                declaration = item.declaration()
                if isinstance(declaration, Impl):
                    impls["w" + ident] = declaration
                else:
                    structs[ident] = declaration
    unit.empty("foreign names")
    unit.done()
    return specialize(functions, structs, impls)
