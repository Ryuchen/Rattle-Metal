# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Wire format and checksum adapted from Rattle compiler/{cli,encoding,mir}.
from __future__ import annotations

import struct

from specialize import Function, Impl, Struct, specialize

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
            return "raw_pointer"
        if tag in (0, 1, 2, 5):
            return {0: "unit", 1: "bool", 2: "usize", 5: "ptr"}[tag]
        if tag == 6:
            kind = self.number()
            if kind in (0, 2, 7):
                return {0: "u8", 2: "u32", 7: "i32"}[kind]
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
            self.number(8)
        elif tag in (6, 7):
            self.count()
            self.count()
        else:
            raise ValueError(f"unknown MIR term {tag}")

        return "opaque"

    def generic_argument(self):
        if self.number() != 0:
            raise ValueError("runtime generic argument")
        return self.count()

    def field(self):
        if self.number() or self.count():
            raise ValueError("unsupported projection")
        return str(self.count())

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
        if tag == 10:
            kind = self.ty()
            self.empty("enum constructor")
            return ("construct", dst, kind, *self.sequence(Reader.operand))
        if tag == 11:
            value = self.operand()
            self.empty("enum extraction")
            return ("extract", dst, value, str(self.count()))
        if tag == 13:
            ptr, kind, fields = self.place()
            if fields:
                return ("field", dst, ptr, fields, kind)
            return ("load", dst, ptr, kind)
        if tag == 4:
            cast = self.ty(), self.ty()
            if cast == ("bool", "u32"):
                return ("flag", dst, self.operand())
            if cast == ("u32", "usize"):
                return ("widen", dst, self.operand())
            raise ValueError(f"unsupported MIR cast {cast}")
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
            if (op < 5 or op in (14, 15)) and self.number() != 0:
                raise ValueError("expected strict integer arithmetic")
            ty = self.ty()
            if ty == "usize" and op < 5:
                names[op] = ("advance", "sub", "mul", "div", "rem")[op]
            elif ty not in ("u32", "usize"):
                raise ValueError(f"unsupported {ty} binary operation")
            return (names[op], dst, self.operand(), self.operand(), ty)
        raise ValueError(f"unsupported MIR rvalue {tag}")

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
                    prefix = (
                        "method",
                        dst,
                        str(reader.generic_argument()),
                        str(reader.number(8)),
                    )
                    target = str(reader.count())
                else:
                    raise ValueError("indirect call")
                target += "".join(
                    f"_{i}" for i in reader.sequence(Reader.generic_argument)
                )
                steps.append((*prefix, target, *reader.sequence(Reader.operand)))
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
        if len(variants) != 1 or not variants[0]:
            raise ValueError("expected a nonempty struct")
        self.empty("field orders")
        self.empty("discriminants")
        self.empty("explicit tag")
        if self.number(8) != 1:
            raise ValueError("explicit alignment")
        self.empty("custom valid range")
        self.empty("hidden niche")
        self.done()
        return Struct(arity, terms, variants[0])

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


def decode(data: bytes) -> list[Function]:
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
            name = unit.take(unit.count()).decode().split("::")[-1]
            if ident in functions or ident in structs or "w" + ident in impls:
                raise ValueError("duplicate MIR item ID")
            item = Reader(unit.take(unit.number(4)))
            if functions_first:
                functions[ident] = item.function(name)
            else:
                declaration = item.declaration()
                if isinstance(declaration, Impl):
                    impls["w" + ident] = declaration
                else:
                    structs[ident] = declaration
    unit.empty("foreign names")
    unit.done()
    return specialize(functions, structs, impls)
