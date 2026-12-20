from __future__ import annotations

from dataclasses import dataclass, field, replace

MAX_SLOTS = 510
WIDTH = {"bool": 1, "u8": 8, "u32": 32, "i32": 32, "usize": 64, "unit": 0}
SCALARS = set(WIDTH) - {"unit"}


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
class Struct:
    arity: int
    terms: tuple[str, ...]
    fields: tuple[str, ...]


@dataclass
class Impl:
    trait: str
    methods: tuple[str, ...]
    parts: tuple[str, ...]
    arity: int
    terms: tuple[str, ...]


@dataclass
class Layout:
    size: int
    align: int
    leaves: list[tuple[int, str]]
    fields: dict[str, tuple[str, slice]]


def layout(fields: list[str], layouts: dict[str, Layout]) -> Layout:
    size, align = 0, 1
    leaves = []
    paths = {}
    for i, kind in enumerate(fields):
        if kind in SCALARS:
            width = max(1, WIDTH[kind] // 8)
            child = Layout(width, width, [(0, kind)], {})
        elif kind in layouts:
            child = layouts[kind]
        else:
            raise ValueError(f"unsupported field type {kind}")
        size = (size + child.align - 1) & -child.align
        align = max(align, child.align)
        start = len(leaves)
        if start + len(child.leaves) > MAX_SLOTS:
            raise ValueError("ARM64 frame too large")
        leaves.extend((size + offset, ty) for offset, ty in child.leaves)
        paths[str(i)] = kind, slice(start, len(leaves))
        for sub, (ty, region) in child.fields.items():
            paths[f"{i}.{sub}"] = ty, slice(start + region.start, start + region.stop)
        size += child.size
    if not size:
        raise ValueError("empty aggregate")
    return Layout((size + align - 1) & -align, align, leaves, paths)


def at(values, index):
    if not 0 <= int(index) < len(values):
        raise ValueError(f"invalid MIR index {index}")
    return values[int(index)]


def specialize(
    functions: dict[str, Function], structs: dict[str, Struct], impls: dict[str, Impl]
) -> list[Function]:
    instances = {}
    pending = []
    layouts = {}
    witnesses = {}
    instances_by_type = {}
    depths = {}
    methods = {name.split("_")[0] for impl in impls.values() for name in impl.methods}

    def schedule(ident, args):
        if ident not in functions:
            raise ValueError(f"unknown function {ident}")
        fn = functions[ident]
        if len(args) != fn.arity or any(
            kind not in SCALARS and kind not in witnesses and kind not in layouts
            for kind in args
        ):
            raise ValueError(f"unsupported type arguments for {fn.name}: {args}")
        key = ident, args
        if key not in instances:
            name = fn.name + ("__method" + ident if ident in methods else "")
            instances[key] = name + "".join("__" + kind for kind in args)
            pending.append(key)
        return instances[key]

    for ident, fn in functions.items():
        if not fn.arity and ident not in methods:
            schedule(ident, ())

    def instantiate(term, types):
        if term.startswith("g"):
            return at(types, term[1:])
        if term.startswith("p") and "_" in term:
            witness, index = term[1:].split("_")
            impl, bindings = witness_of(at(types, witness))
            return at(bindings, at(impl.parts, index))
        if not term.startswith(("n", "w")):
            return term
        base, *indices = term.split("_")
        actual = tuple(at(types, index) for index in indices)
        key = base, actual
        if key in instances_by_type:
            return instances_by_type[key]
        depth = 1 + max((depths.get(arg, 0) for arg in actual), default=0)
        if depth > 128:
            raise ValueError("MIR type depth limit")
        concrete = base if not actual else f"{base}_{len(instances_by_type)}"
        instances_by_type[key] = concrete
        depths[concrete] = depth
        if base.startswith("w"):
            if base not in impls or len(actual) != impls[base].arity:
                raise ValueError("invalid implementation witness")
            witnesses[concrete] = impls[base], actual
        else:
            declaration = structs.get(base[1:])
            if declaration is None:
                return concrete
            if len(actual) != declaration.arity:
                raise ValueError("invalid struct arguments")
            bindings = list(actual)
            for value in declaration.terms:
                bindings.append(instantiate(value, bindings))
            fields = [instantiate(t, bindings) for t in declaration.fields]
            layouts[concrete] = layout(fields, layouts)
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
            if kind not in layouts or path not in layouts[kind].fields:
                raise ValueError("struct field out of range")
            return layouts[kind].fields[path]

        def assign(dst, kind, operands):
            outputs = split(dst, kind)
            if len(outputs) != len(operands):
                raise ValueError("invalid aggregate assignment")
            steps.extend(("set", out, value) for out, value in zip(outputs, operands))

        params = tuple(map(resolve, fn.params))
        for i, ty in enumerate(locals_[: len(fn.locals)]):
            if ty in layouts:
                split(str(i), ty)
        for op, *parts in fn.steps:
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
                name = schedule(target, bound + tuple(at(types, i) for i in indices))
                steps.append(("invoke", dst, name, *operands))
            elif op == "construct":
                dst, kind, *inputs = parts
                kind = resolve(kind)
                if kind not in layouts:
                    raise ValueError("unknown struct constructor")
                flattened = []
                for i, value in enumerate(inputs):
                    ty, _ = project(kind, str(i))
                    flattened.extend(values(value, ty))
                assign(dst, kind, flattened)
            elif op == "extract":
                dst, value, index = parts
                if not value.startswith("v"):
                    raise ValueError("expected aggregate local")
                kind = at(locals_, value[1:])
                ty, region = project(kind, index)
                assign(dst, ty, values(value, kind)[region])
            elif op == "alloc":
                ptr, kind = parts
                kind = resolve(kind)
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
                steps.extend(("free", addr) for addr, _ in fields)
            elif op in ("store", "load", "field", "store_field"):
                store = op in ("store", "store_field")
                value = parts.pop() if store else parts.pop(0)
                ptr = parts.pop(0)
                if op in ("store", "load"):
                    kind = resolve(parts[0])
                    if ptr not in storage:
                        steps.append(
                            ("store", ptr, kind, value)
                            if store
                            else ("load", value, ptr, kind)
                        )
                        continue
                    expected, fields = storage[ptr]
                    if kind != expected:
                        raise ValueError("invalid aggregate access")
                else:
                    if ptr not in storage:
                        raise ValueError("unknown struct address")
                    expected, fields = storage[ptr]
                    if len(parts) > 1 and resolve(parts[1]) != expected:
                        raise ValueError("field access type mismatch")
                    kind, region = project(expected, parts[0])
                    fields = fields[region]
                regs = values(value, kind) if store else split(value, kind)
                for reg, (addr, ty) in zip(regs, fields):
                    steps.append(
                        ("store", addr, ty, reg) if store else ("load", reg, addr, ty)
                    )
            elif op == "set" and parts[1].startswith("v"):
                dst, value = parts
                kind = at(locals_, value[1:])
                assign(dst, kind, values(value, kind))
            else:
                steps.append((op, *parts))
        if storage:
            raise ValueError("unterminated struct storage")
        result = resolve(fn.result)
        if result not in SCALARS | {"unit"} and result not in layouts:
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
        result.append(instance(pending.pop()))
    return result
