# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Adapted from compiler/backend/abi/ffi/foreign/src/shims.rt for the Darwin C host.
import re
from pathlib import Path

SCALAR = {"u32": "uint32_t", "u64": "uint64_t", "usize": "size_t", "bool": "bool"}
SIGNATURE = re.compile(
    r'(?:#\[rust_name = "([\w:]+)"\]\s*)?pub safe fn (\w+)\(([^)]*)\)(?: -> ([^\n]+))?'
)


def generate(source: str) -> tuple[str, str]:
    types = re.findall(r"pub type (\w+)", source)
    functions = SIGNATURE.findall(source)
    destructors = re.findall(r"unsafe impl Drop for (\w+)", source)
    if (
        (len(types), len(functions)) != (16, 125)
        or source.count("pub safe fn") != len(functions)
        or sorted(destructors) != sorted(types)
    ):
        raise ValueError("unexpected pinned AnTT facade")
    header = [
        "#pragma once",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdbool.h>",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "typedef struct { const uint8_t *data; size_t len; } AnTT_Bytes;",
        "// T* transfers ownership. T** borrows a handle. Returned slices borrow the input.",
        "// Strings are UTF-8. Slice pointers must be valid and non-null even for empty inputs.",
    ]
    rust = [
        "use antt_facade::{" + ", ".join(types) + "};",
        "#[repr(C)] struct Bytes { data: *const u8, len: usize }",
    ]
    for ty in types:
        header.append(f"typedef struct AnTT_{ty} AnTT_{ty};")
        name = "rattle_facade_drop_" + ty.lower()
        header.append(f"void {name}(AnTT_{ty} *owned);")
        rust.append(
            f'#[unsafe(no_mangle)] extern "C" fn {name}(owned: Box<{ty}>) {{ drop(owned); }}'
        )
    for ty, bounds in re.findall(r"pub type (\w+): ([^;]+);", source):
        rust.append(
            f"const _: fn() = || {{ fn require<T: {bounds}>() {{}} require::<{ty}>(); }};"
        )

    for path, name, params, result in functions:
        c, abi, values, inner = [], [], [], []
        args = [arg.split(":")[1].strip() for arg in params.split(",") if arg.strip()]
        for i, ty in enumerate(args):
            arg = f"a{i}"
            inner.append(f"{arg}: {ty}")
            if ty in ("&str", "&[u8]"):
                c.extend([f"const uint8_t *{arg}", f"size_t n{i}"])
                abi.extend([f"{arg}: *const u8", f"n{i}: usize"])
                expr = f"unsafe {{ std::slice::from_raw_parts({arg}, n{i}) }}"
                if ty == "&str":
                    expr = f'std::str::from_utf8({expr}).expect("invalid UTF-8")'
            elif ty in SCALAR:
                c.append(f"{SCALAR[ty]} {arg}")
                abi.append(f"{arg}: {ty}")
                expr = arg
            else:
                base = ty.split()[-1].lstrip("&")
                if base not in types:
                    raise ValueError(f"unsupported facade parameter {ty}")
                if ty.startswith("&mut "):
                    c.append(f"AnTT_{base} **{arg}")
                    abi.append(f"{arg}: *mut Box<{base}>")
                    expr = f"unsafe {{ &mut **{arg} }}"
                elif ty.startswith("&"):
                    c.append(f"AnTT_{base} *const *{arg}")
                    abi.append(f"{arg}: *const Box<{base}>")
                    expr = f"unsafe {{ &**{arg} }}"
                else:
                    c.append(f"AnTT_{base} *{arg}")
                    abi.append(f"{arg}: Box<{base}>")
                    expr = f"*{arg}"
            values.append(expr)
        if result in types:
            ret, out, convert = f"AnTT_{result} *", f"Box<{result}>", "Box::new(value)"
        elif result in ("&str", "&[u8]"):
            ret, out, convert = (
                "AnTT_Bytes",
                "Bytes",
                "Bytes { data: value.as_ptr(), len: value.len() }",
            )
        elif not result:
            ret, out, convert = "void", "()", "value"
        else:
            ret, out, convert = SCALAR[result], result, "value"
        symbol = f"rattle_facade_{name}"
        header.append(f"{ret} {symbol}({', '.join(c) or 'void'});")
        names = ", ".join(f"a{i}" for i in range(len(args)))
        rust.append(f"""#[unsafe(no_mangle)]
unsafe extern "C" fn {symbol}({", ".join(abi)}) -> {out} {{
    fn declared({", ".join(inner)}) -> {result or "()"} {{ antt_facade::{path or name}({names}) }}
    let value = declared({", ".join(values)});
    {convert}
}}""")
    header.extend(["#ifdef __cplusplus", "}", "#endif"])
    return "\n".join(header) + "\n", "\n".join(rust) + "\n"


if __name__ == "__main__":
    header, rust = generate(Path("facade.rt").read_text())
    for path, data in [(Path("facade.h"), header), (Path("facade.rs"), rust)]:
        if not path.exists() or path.read_text() != data:
            path.write_text(data)
