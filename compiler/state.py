import hashlib
from pathlib import Path

from group import bindings, body
from scalar import lower

CALLS = {
    "emit": ("u32 u32", "unsigned(bool(emit({0})))"),
    "token": ("u32 u32", "unsigned(input[{0}])"),
    "position": ("unit u32 u32", "plan.offset = {0}; plan.accepted = {1}"),
    "history": ("unit u32 u32", "plan.prev = {0}; plan.older = {1}"),
    "rollback": (
        "unit u32 u32",
        "plan.checkpoint = {0}; plan.ple = {1}; plan.restore = true",
    ),
    "draft_range": ("unit u32 u32", "range.begin = {0}; range.end = {1}"),
}
ENTRIES = {
    "settle": ("end width keep first", "const int* input, Commit& plan", "unit"),
    "verify": ("width consumed drawn", "const int* input", "u32"),
    "checkpoint": ("end size chunk", "", "u32"),
    "resume": ("size cached draft", "Range& range", "u32"),
    "delivery": ("id generated limit", "Emit& emit", "u32"),
}


def main():
    print("#pragma once\nnamespace rattle {")
    print(
        "struct Commit { unsigned offset, accepted, prev, older, checkpoint, ple; bool restore; };"
    )
    print("struct Range { unsigned begin, end; };")
    for name, (fields, extra, kind) in ENTRIES.items():
        source = Path(f"state/{name}.rt").read_bytes()
        params = fields.split()
        declared = bindings(source.decode(), name, params, CALLS, kind)
        code = body(lower(source), params, declared, CALLS, kind)
        args = ["unsigned " + param for param in params]
        if extra:
            args.append(extra)
        result = "unsigned" if kind == "u32" else "void"
        print(
            f"// Generated from {name}.rt, SHA-256 {hashlib.sha256(source).hexdigest()}"
        )
        if "emit" in declared:
            print("template<class Emit>")
        print(f"inline {result} {name}({', '.join(args)}) {{")
        print(code.replace("uint(", "unsigned("))
        print("}")
    print("}")


if __name__ == "__main__":
    main()
