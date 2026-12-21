# Copyright (c) The Rust Project Contributors. Modified by Anthropic, 2026-12-14.
# SPDX-License-Identifier: Apache-2.0
# Darwin layout subset adapted from Rattle Layout/Rules.antt.
from __future__ import annotations

from dataclasses import dataclass, field, replace

MAX_SLOTS = 510
# Encoding.Numbering assigns tuple arity n the nested ID nested(nested(0, 3), n).
TUPLE_BASE = ((1 << 32) + 4) << 32
WIDTH = {
    "bool": 1,
    "u8": 8,
    "u16": 16,
    "u64": 64,
    "f64": 64,
    "ptr": 64,
    "raw": 64,
    "u32": 32,
    "i8": 8,
    "i16": 16,
    "i32": 32,
    "i64": 64,
    "isize": 64,
    "usize": 64,
    "unit": 0,
}
SCALARS = set(WIDTH) - {"unit"}
POINTERS = {"ptr", "raw"}


@dataclass
class Function:
    name: str
    params: tuple[str, ...]
    result: str
    steps: list[tuple[str, ...]]
    locals: tuple[str, ...]
    arity: int = 0
    terms: tuple[str, ...] = ()
    aggregates: dict[int, tuple[Layout, list[str]]] = field(default_factory=dict)


@dataclass
class Aggregate:
    arity: int
    terms: tuple[str, ...]
    variants: tuple[tuple[str, ...], ...]
    align: int
    tag: str
    numbers: tuple[int, ...]
    orders: tuple[tuple[int, ...], ...]


@dataclass
class Impl:
    trait: str
    methods: tuple[str, ...]
    parts: tuple[str, ...]
    arity: int
    terms: tuple[str, ...]


@dataclass(frozen=True)
class Gap:
    offset: int
    kind: str
    first: int
    count: int

    def reserve(self, count):
        modulus = 1 << WIDTH[self.kind]
        end = self.first + self.count
        low, high = end % modulus, (self.first - 1) % modulus
        if count == 1 and (low, high) != (0, 1):

            def distance(n):
                n %= modulus
                return min(n, modulus - n)

            take_end = distance(end - 1) <= distance(self.first)
        elif low > high:
            take_end = False
        elif low + high < modulus:
            take_end = count <= low
        else:
            take_end = modulus < high + count
        first = end - count if take_end else self.first
        left = self.first if take_end else self.first + count
        return first, replace(self, first=left, count=self.count - count)


@dataclass(frozen=True)
class Niche:
    kind: str
    host: int
    guests: dict[int, int]


@dataclass
class Layout:
    size: int
    align: int
    components: list[tuple[int, str]] | None
    fields: dict[str, tuple[str, slice, int]]
    tags: tuple[int, ...] = ()
    counts: tuple[int, ...] = ()
    guards: dict[int, tuple[tuple[int, int], ...]] = field(default_factory=dict)
    niches: dict[int, Niche] = field(default_factory=dict)
    gap: Gap | None = None

    @property
    def leaves(self):
        if self.components is None:
            raise ValueError("ARM64 frame too large")
        return self.components


def shape_of(kind, layouts):
    if kind == "unit":
        return Layout(0, 1, [(0, "unit")], {})
    if kind in SCALARS:
        width = max(1, WIDTH[kind] // 8)
        gap = {"ptr": Gap(0, "ptr", 0, 1), "bool": Gap(0, "u8", 2, 254)}.get(kind)
        return Layout(width, width, [(0, kind)], {}, gap=gap)
    if kind not in layouts:
        raise ValueError(f"unknown layout {kind}")
    return layouts[kind]


def place(children, order, start):
    offsets = [0] * len(order)
    for i in order:
        child = children[i]
        start = (start + child.align - 1) & -child.align
        offsets[i] = start
        start += child.size
    return offsets, start


def best_gap(children, offsets, size):
    gaps = [
        replace(c.gap, offset=offset + c.gap.offset)
        for c, offset in zip(children, offsets)
        if c.gap and c.gap.count
    ]
    if not gaps:
        return None
    first = max(gaps, key=lambda g: (g.count, -g.offset))
    last = max(gaps, key=lambda g: (g.count, g.offset))
    if first.offset and size - first.offset - WIDTH[first.kind] // 8 < last.offset:
        return last
    return first


def tag_gap(tag, tags):
    modulus = 1 << WIDTH[tag]
    used = sorted(tags)
    gaps = [
        ((b - a - 1) % modulus, (used[-1] - a - 1) % modulus, a)
        for a, b in zip(used, used[1:] + used[:1])
    ]
    count, _, before = max(gaps)
    return Gap(0, tag, (before + 1) % modulus, count)


def hosted(cases, orders, align, plain_size, plain_gap):
    sizes = []
    for children, order in zip(cases, orders):
        alignment = max((c.align for c in children), default=1)
        offsets, end = place(children, order, 0)
        sizes.append(((end + alignment - 1) & -alignment, alignment, offsets))
    host = max(range(len(sizes)), key=lambda i: (sizes[i][0], i))
    length, _, offsets = sizes[host]
    size = (length + align - 1) & -align
    gap = best_gap(cases[host], offsets, length)
    guests = [i for i in range(len(cases)) if i != host]
    count = guests[-1] - guests[0] + 1
    if not gap or count > gap.count or size > plain_size:
        return None
    if size == plain_size and gap.count - count <= plain_gap.count:
        return None
    starts = [0] * len(cases)
    for i in guests:
        length, alignment, _ = sizes[i]
        if length > gap.offset:
            end = gap.offset + WIDTH[gap.kind] // 8
            starts[i] = (end + alignment - 1) & -alignment
            if starts[i] + length > size:
                return None
    first, left = gap.reserve(count)
    encoded = {i: (first + i - guests[0]) % (1 << WIDTH[gap.kind]) for i in guests}
    return size, starts, left, Niche(gap.kind, host, encoded)


def layout(declaration, variants, layouts):
    align = declaration.align
    if not variants and declaration == Aggregate(0, (), (), 1, "auto", (), ()):
        return Layout(0, 1, [], {})
    if (
        align not in (1, 2, 4, 8, 16)
        or not variants
        or len(declaration.orders) > len(variants)
    ):
        raise ValueError("unsupported aggregate representation")
    orders = []
    for i, fields in enumerate(variants):
        order = declaration.orders[i] if i < len(declaration.orders) else ()
        if order and sorted(order) != list(range(len(fields))):
            raise ValueError("invalid field permutation")
        orders.append(order or tuple(range(len(fields))))
    tag = declaration.tag
    niches = {}
    children_by_case = [[shape_of(ty, layouts) for ty in case] for case in variants]
    automatic = tag == "auto" and len(variants) > 1
    if automatic:
        if declaration.numbers:
            raise ValueError("explicit discriminants need a tag type")
        room = min(
            (
                next(
                    (case[i].align for i in order if case[i].size or case[i].align > 1),
                    32,
                )
                for case, order in zip(children_by_case, orders)
            )
        )
        width = next(n for n in (1, 2, 4, 8) if len(variants) <= 1 << (8 * n))
        if room <= 16:
            width = max(width, min(room, 8))
        tag = "u" + str(width * 8)
    if tag not in ("auto", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64"):
        raise ValueError("unsupported enum tag")
    leaves = []
    oversized = False
    paths = {}
    guards = {}
    tags = ()
    align = max([align] + [child.align for case in children_by_case for child in case])
    starts = [0] * len(variants)
    size = 0
    gap = None
    if tag != "auto":
        width = WIDTH[tag]
        if len(declaration.numbers) > len(variants):
            raise ValueError("too many discriminants")
        tags = tuple(
            (declaration.numbers[i] if i < len(declaration.numbers) else i)
            % (1 << width)
            for i in range(len(variants))
        )
        if len(set(tags)) != len(tags):
            raise ValueError("duplicate enum discriminant")
        starts = [width // 8] * len(variants)
        plain_align = max(width // 8, align)
        end = max(
            place(case, order, starts[i])[1]
            for i, (case, order) in enumerate(zip(children_by_case, orders))
        )
        size = (end + plain_align - 1) & -plain_align
        gap = tag_gap(tag, tags)
        plan = hosted(children_by_case, orders, align, size, gap) if automatic else None
        if plan:
            size, starts, gap, niches[0] = plan
            leaves.append((gap.offset, tag))
        else:
            align = plain_align
            leaves.append((0, tag))
    for variant, (fields, order) in enumerate(zip(variants, orders)):
        children = children_by_case[variant]
        offsets, end = place(children, order, starts[variant])
        if not tags:
            size = (end + align - 1) & -align
            gap = best_gap(children, offsets, size)
        for i, child in enumerate(children):
            start = len(leaves)
            name = f"{variant}:{i}" if variant else str(i)
            if child.components is None or start + len(child.leaves) > MAX_SLOTS:
                oversized = True
                paths[name] = fields[i], slice(start, start), offsets[i]
                continue
            niches.update((start + j, info) for j, info in child.niches.items())
            for j, (off, ty) in enumerate(child.leaves):
                tests = ((0, tags[variant]),) if tags else ()
                tests += tuple((start + k, n) for k, n in child.guards.get(j, ()))
                if tests:
                    guards[len(leaves)] = tests
                leaves.append((offsets[i] + off, ty))
            paths[name] = fields[i], slice(start, len(leaves)), offsets[i]
            for sub, (ty, region, offset) in child.fields.items():
                paths[f"{name}.{sub}"] = (
                    ty,
                    slice(start + region.start, start + region.stop),
                    offsets[i] + offset,
                )
    return Layout(
        (size + align - 1) & -align,
        align,
        None if oversized else leaves,
        paths,
        tags,
        tuple(map(len, variants)),
        guards,
        niches,
        gap,
    )


def at(values, index):
    if not 0 <= int(index) < len(values):
        raise ValueError(f"invalid MIR index {index}")
    return values[int(index)]


def specialize(
    functions: dict[str, Function],
    structs: dict[str, Aggregate],
    impls: dict[str, Impl],
    *,
    roots=None,
    type_ids=None,
    failures=None,
) -> list[Function]:
    library = roots is not None
    instances = {}
    pending = []
    layouts = {}
    witnesses = {}
    if type_ids is None:
        type_ids = {}
    arrays = {}
    instances_by_type = {}
    depths = {}
    methods = (
        set()
        if library
        else {name.split("_")[0] for impl in impls.values() for name in impl.methods}
    )

    def schedule(ident, args):
        if ident not in functions:
            raise ValueError(f"unknown function {ident}")
        fn = functions[ident]
        if len(args) != fn.arity or any(
            kind not in WIDTH
            and kind not in witnesses
            and kind not in layouts
            and not (kind.startswith("c") and kind[1:].isdecimal())
            for kind in args
        ):
            raise ValueError(f"unsupported type arguments for {fn.name}: {args}")
        key = ident, args
        if failures is not None and key in failures:
            raise ValueError(failures[key])
        if key not in instances:
            name = fn.name + ("__method" + ident if ident in methods else "")
            instances[key] = name + "".join("__" + kind for kind in args)
            pending.append(key)
        return instances[key]

    if roots is None:
        roots = [i for i, fn in functions.items() if not fn.arity and i not in methods]
    for ident in roots:
        schedule(ident, ())

    def instantiate(term, types):
        if term.startswith("g"):
            return at(types, term[1:])
        if term.startswith("p") and "_" in term:
            witness, index = term[1:].split("_")
            impl, bindings = witness_of(at(types, witness))
            return at(bindings, at(impl.parts, index))
        if term.startswith("c") and term[1:].isdecimal():
            if int(term[1:]) >= 1 << WIDTH["usize"]:
                raise ValueError("constant exceeds usize")
            return term
        if term.startswith("a") and "_" in term:
            base, indices = "array", term[1:].split("_")
        elif term.startswith(("n", "w")):
            base, *indices = term.split("_")
        else:
            return term
        actual = tuple(at(types, index) for index in indices)
        key = base, actual
        if key in instances_by_type:
            return instances_by_type[key]
        depth = 1 + max((depths.get(arg, 0) for arg in actual), default=0)
        if depth > 128:
            raise ValueError("MIR type depth limit")
        concrete = (
            base if not actual else f"{base}_{type_ids.setdefault(key, len(type_ids))}"
        )
        instances_by_type[key] = concrete
        depths[concrete] = depth
        if base == "array":
            element, count = actual
            if not count.startswith("c") or not count[1:].isdecimal():
                raise ValueError("expected a constant array length")
            length = int(count[1:])
            arrays[concrete] = element, length
            child = shape_of(element, layouts)
            size = length * child.size
            if size >= 1 << (WIDTH["usize"] - 1):
                raise ValueError("array size exceeds isize")
            if length > MAX_SLOTS or (
                length
                and (child.components is None or length * len(child.leaves) > MAX_SLOTS)
            ):
                layouts[concrete] = Layout(size, child.align, None, {}, gap=child.gap)
                return concrete
            fields = (element,) * length
            declaration = Aggregate(0, (), (fields,), child.align, "auto", (), ())
            shape = layout(declaration, [fields], layouts)
            shape.gap = child.gap if length else None
            layouts[concrete] = shape
        elif base.startswith("w"):
            if base not in impls or len(actual) != impls[base].arity:
                raise ValueError("invalid implementation witness")
            witnesses[concrete] = impls[base], actual
        else:
            declaration = structs.get(base[1:])
            if declaration is None:
                if base == f"n{TUPLE_BASE + len(actual)}":
                    declaration = Aggregate(
                        len(actual), (), (actual,), 1, "auto", (), ()
                    )
                    layouts[concrete] = layout(declaration, [actual], layouts)
                return concrete
            if len(actual) != declaration.arity:
                raise ValueError("invalid struct arguments")
            bindings = list(actual)
            for value in declaration.terms:
                bindings.append(instantiate(value, bindings))
            variants = [
                [instantiate(t, bindings) for t in fields]
                for fields in declaration.variants
            ]
            layouts[concrete] = layout(declaration, variants, layouts)
        return concrete

    def witness_of(concrete):
        if concrete not in witnesses:
            raise ValueError("unknown trait witness")
        impl, args = witnesses[concrete]
        bindings = list(args)
        for value in impl.terms:
            bindings.append(instantiate(value, bindings))
        return impl, bindings

    def instance(key):
        ident, args = key
        fn = functions[ident]
        types = list(args)

        def resolve(kind):
            return instantiate(kind, types)

        for term in fn.terms:
            types.append(resolve(term))

        locals_ = list(map(resolve, fn.locals))
        slots = {}
        storage = {}
        addressed = {step[2] for step in fn.steps if step[0] == "field_address"}
        addressed.update(
            step[2][1:]
            for step in fn.steps
            if step[0] in ("address", "view") and step[2].startswith("v")
        )
        steps = []

        def split(index, kind):
            if int(index) >= len(fn.locals) or locals_[int(index)] != kind:
                raise ValueError("aggregate local type mismatch")
            if kind not in layouts:
                return [index]
            if index not in slots:
                leaves = layouts[kind].leaves
                slots[index] = [str(len(locals_) + i) for i in range(len(leaves))]
                locals_.extend(ty for _, ty in leaves)
            return slots[index]

        def values(value, kind):
            if kind not in layouts:
                return [value]
            if not value.startswith("v"):
                raise ValueError("expected aggregate local")
            return ["v" + out for out in split(value[1:], kind)]

        def project(kind, path):
            path = path.removeprefix("0:")
            if kind not in layouts or path not in layouts[kind].fields:
                raise ValueError("struct field out of range")
            return layouts[kind].fields[path]

        def assign(dst, kind, operands):
            outputs = split(dst, kind)
            if len(outputs) != len(operands):
                raise ValueError("invalid aggregate assignment")
            steps.extend(("set", out, value) for out, value in zip(outputs, operands))

        params = tuple(map(resolve, fn.params))
        buffers = {}
        for i, ty in enumerate(locals_[: len(fn.locals)]):
            if (
                ty in arrays
                and arrays[ty][0] == "u8"
                and layouts[ty].components is None
            ):
                buffers[str(i)] = str(len(locals_))
                locals_.append("ptr")
            elif ty in layouts:
                split(str(i), ty)

        def generic_call(dst, target, bound, indices, operands):
            dynamic = {i[1:].split(":")[0] for i in indices if i.startswith("d")}
            if not dynamic:
                name = schedule(target, bound + tuple(at(types, i) for i in indices))
                steps.append(("invoke", dst, name, *operands))
                return
            if len(dynamic) != 1:
                raise ValueError("multiple independent dynamic tables")
            pointer = dynamic.pop()
            candidates = [
                (pc, at(types, step[2]))
                for pc, step in enumerate(fn.steps)
                if step[:2] == ("table", pointer)
            ]
            if not candidates:
                raise ValueError("dynamic type set not local to caller")
            for pc, concrete in candidates:
                impl, bindings = witness_of(concrete)
                args = []
                for i in indices:
                    if not i.startswith("d"):
                        args.append(at(types, i))
                    elif ":" in i:
                        args.append(at(bindings, at(impl.parts, i.split(":")[1])))
                    else:
                        args.append(concrete)
                name = schedule(target, bound + tuple(args))
                steps.append(("if_table", "v" + pointer, str(pc)))
                steps.append(("invoke", dst, name, *operands))
                steps.append(("else",))
            steps.append(("unreachable",))
            steps.extend([("endif",)] * len(candidates))

        for pc, (op, *parts) in enumerate(fn.steps):
            if op in ("apply", "method"):
                if op == "method":
                    dst, witness, trait, method, *operands = parts
                    impl, bindings = witness_of(at(types, witness))
                    if impl.trait != trait:
                        raise ValueError("trait witness mismatch")
                    index, *indices = method.split("_")
                    target, *prefix = at(impl.methods, index).split("_")
                    bound = tuple(at(bindings, i) for i in prefix)
                else:
                    dst, callee, *operands = parts
                    target, *indices = callee.split("_")
                    bound = ()
                generic_call(dst, target, bound, indices, operands)
            elif op == "table":
                dst, witness = parts
                impl, bindings = witness_of(at(types, witness))
                entries = []
                for method in impl.methods:
                    target, *indices = method.split("_")
                    entries.append(
                        schedule(target, tuple(at(bindings, i) for i in indices))
                    )
                steps.append(("vtable", dst, str(pc), impl.trait, *entries))
            elif op == "fnptr":
                dst, callee = parts
                target, *indices = callee.split("_")
                name = schedule(target, tuple(at(types, i) for i in indices))
                steps.append(("code", dst, name))
            elif op == "const":
                dst, index = parts
                constant = at(types, index)
                if not constant.startswith("c") or not constant[1:].isdecimal():
                    raise ValueError("expected a constant argument")
                steps.append(("set", dst, "usize_" + constant[1:]))
            elif op == "fill":
                dst, target, value = parts
                kind = resolve(target)
                if kind not in arrays or at(locals_, dst) != kind:
                    raise ValueError("invalid array repetition")
                element, length = arrays[kind]
                if dst in buffers:
                    steps.append(("fill_bytes", buffers[dst], value, str(length)))
                elif length:
                    assign(dst, kind, values(value, element) * length)
                else:
                    assign(dst, kind, [])
            elif op in ("offset", "further"):
                dst, base, index, *target = parts
                size = shape_of(resolve(target[0]), layouts).size if target else 1
                steps.append(("further", dst, base, index, str(size)))
            elif op in ("size", "align"):
                dst, kind = parts
                shape = shape_of(resolve(kind), layouts)
                steps.append(
                    ("set", dst, f"usize_{shape.size if op == 'size' else shape.align}")
                )
            elif op == "construct":
                dst, kind, variant, *inputs = parts
                kind = resolve(kind)
                shape = shape_of(kind, layouts)
                if len(inputs) != at(shape.counts, variant):
                    raise ValueError("invalid constructor arity")
                flattened = [ty + "_0" for _, ty in shape.leaves]
                if shape.tags:
                    flattened[0] = (
                        shape.leaves[0][1] + "_" + str(at(shape.tags, variant))
                    )
                for i, value in enumerate(inputs):
                    ty, region, _ = project(kind, f"{variant}:{i}")
                    flattened[region] = values(value, ty)
                assign(dst, kind, flattened)
            elif op in ("variant", "variant_at"):
                dst, index, *extra = parts
                if op == "variant_at":
                    kind = resolve(extra[0])
                    if index in storage and storage[index][0] != kind:
                        raise ValueError("invalid enum storage")
                else:
                    if not index.startswith("v"):
                        raise ValueError("invalid enum operand")
                    kind = at(locals_, index[1:])
                shape = shape_of(kind, layouts)
                if not shape.tags:
                    if not shape.counts:
                        raise ValueError("expected an aggregate")
                    steps.append(("set", dst, "u32_0"))
                    continue
                if op == "variant_at":
                    local = str(len(locals_))
                    if index in storage and storage[index][1] is not None:
                        addr, ty = storage[index][1][0]
                        steps.append(("load", local, addr, ty))
                    else:
                        offset, ty = shape.leaves[0]
                        niche = shape.niches.get(0)
                        if niche:
                            ty = niche.kind
                        steps.append(("load", local, index, ty, str(offset)))
                        if niche:
                            locals_.append(ty)
                            mapping = tuple(
                                f"{guest}_{bits}"
                                for guest, bits in niche.guests.items()
                            )
                            steps.append(
                                (
                                    "decode_niche",
                                    dst,
                                    "v" + local,
                                    str(niche.host),
                                    *mapping,
                                )
                            )
                            continue
                    locals_.append(ty)
                    value = "v" + local
                else:
                    value = values(index, kind)[0]
                steps.append(("decode_tag", dst, value, *map(str, shape.tags)))
            elif op == "extract":
                dst, value, index = parts
                if not value.startswith("v"):
                    raise ValueError("expected aggregate local")
                kind = at(locals_, value[1:])
                ty, region, _ = project(kind, index)
                assign(dst, ty, values(value, kind)[region])
            elif op == "alloc":
                ptr, kind = parts
                kind = resolve(kind)
                if ptr in addressed or (
                    kind in arrays and layouts[kind].components is None
                ):
                    if ptr in storage or at(fn.locals, ptr) != "ptr":
                        raise ValueError("invalid addressable storage")
                    steps.append(("frame", ptr, str(shape_of(kind, layouts).size)))
                    storage[ptr] = kind, None
                    continue
                if kind not in layouts:
                    steps.append(("alloc", ptr, kind))
                    continue
                if ptr in storage or at(fn.locals, ptr) != "ptr":
                    raise ValueError("invalid struct storage")
                fields = []
                for _, ty in layouts[kind].leaves:
                    addr = str(len(locals_))
                    locals_.append("ptr")
                    fields.append((addr, ty))
                    steps.append(("alloc", addr, ty))
                storage[ptr] = kind, fields
            elif op == "free" and parts[0] in storage:
                _, fields = storage.pop(parts[0])
                if fields is not None:
                    steps.extend(("free", addr) for addr, _ in fields)
            elif op in ("store", "load", "field", "store_field", "field_address"):
                store = op in ("store", "store_field")
                value = parts.pop() if store else parts.pop(0)
                ptr = parts.pop(0)
                if op in ("store", "load"):
                    expected = kind = resolve(parts[0])
                    region, offset = slice(None), 0
                else:
                    path, root = parts
                    expected = resolve(root)
                    kind, region, offset = project(expected, path)
                actual, fields = storage.get(ptr, (expected, None))
                if actual != expected:
                    raise ValueError("invalid aggregate access")
                if fields is None:
                    local = value[1:] if store and value.startswith("v") else value
                    if op in ("store", "load") and local in buffers:
                        if at(locals_, local) != kind:
                            raise ValueError("array storage type mismatch")
                        steps.append(
                            (
                                op + "_bytes",
                                buffers[local],
                                "v" + ptr,
                                str(layouts[kind].size),
                            )
                        )
                        continue
                    extra = (str(offset),) if offset else ()
                    if op == "field_address":
                        steps.append(("address", value, "v" + ptr, *extra))
                    elif store:
                        steps.append(("store", ptr, kind, value, *extra))
                    else:
                        steps.append(("load", value, ptr, kind, *extra))
                    continue
                fields = fields[region]
                regs = values(value, kind) if store else split(value, kind)
                for reg, (addr, ty) in zip(regs, fields):
                    steps.append(
                        ("store", addr, ty, reg) if store else ("load", reg, addr, ty)
                    )
            elif op == "view":
                dst, base, _ = parts
                steps.append(("address", dst, base))
            elif op == "set" and parts[1].startswith("v"):
                dst, value = parts
                kind = at(locals_, value[1:])
                if dst in buffers and at(locals_, dst) == kind:
                    steps.append(
                        (
                            "load_bytes",
                            buffers[dst],
                            "v" + buffers[value[1:]],
                            str(layouts[kind].size),
                        )
                    )
                elif kind in POINTERS and at(locals_, dst) in POINTERS:
                    steps.append(("set", dst, value))
                else:
                    assign(dst, kind, values(value, kind))
            else:
                steps.append((op, *parts))
        if storage:
            raise ValueError("unterminated struct storage")
        result = resolve(fn.result)
        if result not in SCALARS | {"unit", "f32"} and result not in layouts:
            raise ValueError("unknown result layout")
        return replace(
            fn,
            name=instances[key],
            params=params,
            result=result,
            steps=steps,
            locals=tuple(locals_),
            arity=0,
            terms=(),
            aggregates={
                int(i): (layouts[locals_[int(i)]], fields)
                for i, fields in slots.items()
            },
        )

    result = []
    while pending:
        key = pending.pop()
        try:
            result.append(instance(key))
        except ValueError as error:
            if failures is not None:
                failures[key] = str(error)
            raise
    return result
