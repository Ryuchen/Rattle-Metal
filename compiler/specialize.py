from dataclasses import dataclass, replace

WIDTH = {"bool": 1, "u8": 8, "u32": 32, "usize": 64, "unit": 0}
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


@dataclass
class Struct:
    arity: int
    terms: tuple[str, ...]
    fields: tuple[str, ...]


def specialize(
    functions: dict[str, Function], structs: dict[str, Struct]
) -> list[Function]:
    instances = {}
    pending = []

    def schedule(ident, args):
        if ident not in functions:
            raise ValueError(f"unknown function {ident}")
        fn = functions[ident]
        if len(args) != fn.arity or set(args) - SCALARS:
            raise ValueError(f"unsupported type arguments for {fn.name}: {args}")
        key = ident, args
        if key not in instances:
            instances[key] = fn.name + "".join("__" + kind for kind in args)
            pending.append(key)
        return instances[key]

    for ident, fn in functions.items():
        if not fn.arity:
            schedule(ident, ())

    def instance(key):
        ident, args = key
        fn = functions[ident]
        types = list(args)
        layouts = {}

        def lookup(index):
            if int(index) >= len(types):
                raise ValueError(f"missing MIR term {index}")
            return types[int(index)]

        def resolve(kind):
            return lookup(kind[1:]) if kind.startswith("g") else kind

        for term in fn.terms:
            if term.startswith("n"):
                tag, *indices = term[1:].split("_")
                if tag in structs:
                    declaration = structs[tag]
                    if len(indices) != declaration.arity or declaration.terms:
                        raise ValueError("unsupported struct parameters")
                    actual = [lookup(index) for index in indices]
                    fields = []
                    for field in declaration.fields:
                        if field.startswith("g"):
                            if int(field[1:]) >= len(actual):
                                raise ValueError("missing struct field type")
                            field = actual[int(field[1:])]
                        if field not in SCALARS:
                            raise ValueError("expected scalar struct fields")
                        fields.append(field)
                    layouts[term] = fields
            types.append(resolve(term))

        locals_ = list(map(resolve, fn.locals))
        slots = {}
        storage = {}
        steps = []

        def split(index, kind):
            if int(index) >= len(fn.locals) or locals_[int(index)] != kind:
                raise ValueError("aggregate local type mismatch")
            if index not in slots:
                slots[index] = [
                    str(len(locals_) + i) for i in range(len(layouts[kind]))
                ]
                locals_.extend(layouts[kind])
            return slots[index]

        def field_at(fields, index):
            if int(index) >= len(fields):
                raise ValueError("struct field out of range")
            return fields[int(index)]

        for op, *parts in fn.steps:
            if op == "apply":
                dst, callee, *operands = parts
                target, *indices = callee.split("_")
                name = schedule(target, tuple(lookup(i) for i in indices))
                steps.append(("invoke", dst, name, *operands))
            elif op == "construct":
                dst, kind, *values = parts
                kind = resolve(kind)
                if kind not in layouts or len(values) != len(layouts[kind]):
                    raise ValueError("unexpected struct constructor")
                steps.extend(
                    ("set", out, value) for out, value in zip(split(dst, kind), values)
                )
            elif op == "extract":
                dst, value, index = parts
                if not value.startswith("v") or value[1:] not in slots:
                    raise ValueError("expected a constructed value")
                steps.append(("set", dst, "v" + field_at(slots[value[1:]], index)))
            elif op == "alloc":
                ptr, kind = parts
                kind = resolve(kind)
                if kind not in layouts:
                    steps.append(("alloc", ptr, kind))
                    continue
                if (
                    ptr in storage
                    or int(ptr) >= len(fn.locals)
                    or locals_[int(ptr)] != "ptr"
                ):
                    raise ValueError("invalid struct storage")
                fields = []
                for field in layouts[kind]:
                    addr = str(len(locals_))
                    locals_.append("ptr")
                    fields.append((addr, field))
                    steps.append(("alloc", addr, field))
                storage[ptr] = kind, fields
            elif op == "free" and parts[0] in storage:
                _, fields = storage.pop(parts[0])
                steps.extend(("free", addr) for addr, _ in fields)
            elif op in ("field", "store_field"):
                if op == "field":
                    dst, ptr, index, *declared = parts
                else:
                    ptr, index, kind, value = parts
                    declared = [kind]
                if ptr not in storage or (
                    declared and resolve(declared[0]) != storage[ptr][0]
                ):
                    raise ValueError("unknown struct address")
                address, field = field_at(storage[ptr][1], index)
                if op == "field":
                    steps.append(("load", dst, address, field))
                else:
                    steps.append(("store", address, field, value))
            elif op in ("store", "load"):
                ptr, kind = parts[:2] if op == "store" else parts[1:]
                kind = resolve(kind)
                parts[1 if op == "store" else 2] = kind
                if ptr not in storage:
                    steps.append((op, *parts))
                    continue
                expected, fields = storage[ptr]
                if kind != expected or (op == "store" and not parts[2].startswith("v")):
                    raise ValueError("invalid aggregate access")
                index = parts[2][1:] if op == "store" else parts[0]
                for local, (addr, field) in zip(split(index, kind), fields):
                    if op == "store":
                        steps.append(("store", addr, field, "v" + local))
                    else:
                        steps.append(("load", local, addr, field))
            elif op == "set" and parts[1].startswith("v") and parts[1][1:] in slots:
                dst, value = parts
                kind = locals_[int(value[1:])]
                steps.extend(
                    ("set", out, "v" + src)
                    for out, src in zip(split(dst, kind), slots[value[1:]])
                )
            else:
                steps.append((op, *parts))
        if storage:
            raise ValueError("unterminated struct storage")
        return replace(
            fn,
            name=instances[key],
            params=tuple(map(resolve, fn.params)),
            result=resolve(fn.result),
            steps=steps,
            locals=tuple(locals_),
            arity=0,
            terms=(),
        )

    result = []
    while pending:
        result.append(instance(pending.pop()))
    return result
