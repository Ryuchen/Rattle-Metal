# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import arm64
import fragments
import group
import programs
from group import bindings, externs, mir_entry

ROOT = Path(__file__).resolve().parents[1]


def read_plan(source, mir):
    src = source.read_text()
    name = source.stem
    ((header, result),) = re.findall(
        r"pub\s+fn\s+" + name + r"\s*\(([^()]*)\)\s*(?:->\s*(\w+))?\s*\{", src
    )
    kind = result or "unit"
    parameters = header.split(",") if header.strip() else []
    params = [arg.split(":")[0].strip() for arg in parameters]
    calls = {}
    for symbol, args, result in externs(src):
        if set(args) - arm64.CALLBACK_TYPES or result not in arm64.CALLBACK_TYPES | {"unit"}:
            raise ValueError(f"invalid layer operation {symbol}")
        calls[symbol] = (" ".join((result, *args)), "")
    types = tuple(arg.split(":")[1].strip() for arg in parameters)
    if set(types) - {"u32", "u64"} or kind not in ("u32", "u64", "unit"):
        raise ValueError(f"invalid scalar signature for {name}")
    declared = bindings(src, name, params, calls, kind, types)
    fn = mir_entry(mir, name, declared)
    if fn.params != types or fn.result != kind:
        raise ValueError(f"wrong entry signature for {name}")
    return fn, params, declared


def bridge(fn, params, declared, direct, contracts, types):
    name = fn.name
    if unknown := contracts.keys() - {name} - declared.keys():
        raise ValueError(f"unknown handle signatures in {name}: {unknown}")
    wide = any(
        ty in ("u64", "f64")
        for args, result in declared.values()
        for ty in (*args, result)
    )
    word = "uint64_t" if wide else "unsigned"
    slots = Counter()
    setup = []
    arity = 0
    cases = []
    callbacks = {}

    def signature(symbol, arity, result):
        out, *args = contracts.get(symbol, "-").split()
        if len(args) > arity or (result == "unit" and out != "-"):
            raise ValueError(f"invalid handles for {name}.{symbol}")
        for field in (out, *args):
            if field != "-" and field not in types:
                raise ValueError(f"unknown handle type {field}")
        return out, args + ["-"] * (arity - len(args))

    def save(kind, expr):
        index = slots[kind]
        slots[kind] += 1
        return f"rt_{kind}.put({index}, {expr})"

    output, inputs = signature(name, len(params), fn.result)
    values = []
    for arg, kind in zip(params, inputs):
        if kind == "-":
            values.append(f"unsigned({arg})")
        else:
            values.append(str(slots[kind]))
            setup.append(save(kind, arg) + ";")
    for pc, (op, *args) in enumerate(fn.steps):
        if op != "invoke":
            continue
        symbol = args[1]
        fields, result = declared[symbol]
        if symbol in arm64.PLAN_INTRINSICS:
            if arm64.PLAN_INTRINSICS[symbol][0] != (fields, result):
                raise ValueError(f"wrong intrinsic signature for {symbol}")
            continue
        if direct.get(symbol) == (fields, result):
            continue
        index = len(cases)
        callbacks[pc] = index
        out, handles = signature(symbol, len(fields), result)
        arity = max(arity, len(fields))
        if len(fields) > 6:
            raise ValueError(f"too many callback arguments for {symbol}")
        arguments = []
        for i, (kind, ty) in enumerate(zip(handles, fields)):
            if ty in ("u64", "f64"):
                if kind != "-":
                    raise ValueError("wide values cannot index handles")
                arguments.append(f"std::bit_cast<double>(rt{i})" if ty == "f64" else f"rt{i}")
            elif kind != "-":
                arguments.append(f"rt_{kind}.get(rt{i})")
            else:
                arguments.append(f"unsigned(rt{i})" if wide else f"rt{i}")
        expr = f"{symbol}({', '.join(arguments)})"
        if result in ("u64", "f64"):
            if out != "-":
                raise ValueError("wide result cannot be a handle")
            if result == "f64":
                expr = f"std::bit_cast<uint64_t>(double({expr}))"
        elif out != "-":
            expr = save(out, expr)
        stmt = f"{expr}; return 0;" if result == "unit" else f"return {expr};"
        cases.append(f"        case {index}: {stmt}")
    symbol = f"rattle_{name}"
    code = ["{"]
    for kind, size in slots.items():
        code.append(f"    rattle::Slots<{types[kind]}, {size}> rt_{kind};")
    code.extend("    " + line for line in setup)
    if not callbacks:
        if slots or output != "-":
            raise ValueError(f"pure scalar plan {name} cannot accept handles")
        scalar = {"u32": "unsigned", "u64": "uint64_t", "unit": "void"}
        args = ", ".join(scalar[t] for t in fn.params)
        ret = scalar[fn.result]
        return f'extern "C" {ret} {symbol}({args});', "", callbacks
    args = "void*, const unsigned*, Dispatch"
    if values:
        code.append("    const unsigned rt_args[] = {" + ", ".join(values) + "};")
    fields = ", ".join(f"{word} rt{i}" if i < arity else word for i in range(6))
    code.append(f"    auto rt_call = [&](unsigned rt_op, {fields}) -> {word} {{")
    code.append("        switch (rt_op) {")
    code.extend(cases)
    code.extend(
        [
            '        default: throw std::logic_error("Unknown Rattle callback");',
            "        }",
            "    };",
        ]
    )
    data = "rt_args" if values else "nullptr"
    expr = f"rattle::run(rattle::{symbol}, {data}, rt_call)"
    if output != "-":
        if output not in slots:
            raise ValueError(f"missing result storage for {name}")
        expr = f"std::move(rt_{output}.get({expr}))"
    code.append("    " + ("return " if fn.result != "unit" else "") + expr + ";")
    code.append("}")
    return f'extern "C" unsigned {symbol}({args});', "\n".join(code), callbacks


def sources(engine):
    return (
        sorted(engine.rglob("*.rt"))
        + sorted((ROOT / "state").glob("*.rt"))
        + [
            ROOT / "kernels" / f"{name}.rt"
            for name in ("accepted_history", "gate_heads", "gdn_activation")
        ]
    )


def constants(source):
    lines = ["#pragma once", "namespace rattle::model {"]
    names = set()
    scalars = {}
    for line in source.read_text().splitlines():
        if not line.strip() or line.startswith("//"):
            continue
        decl = re.fullmatch(r"pub const (\w+): (u32|&str|\[(?:&str|u32); (\d+)\]) = (.+);", line)
        if not decl or decl[1] in names:
            raise ValueError(f"invalid public constant: {line}")
        name, kind, count, literal = decl.groups()
        names.add(name)
        value = json.loads(literal)
        if kind == "u32" and type(value) is int and 0 <= value < 2**32:
            scalars[name] = value
            lines.append(f"inline constexpr unsigned {name}={value}u;")
        elif kind == "&str" and isinstance(value, str):
            lines.append(f"inline constexpr char {name}[]={json.dumps(value)};")
        elif count and isinstance(value, list) and len(value) == int(count):
            if kind.startswith("[u32"):
                if not all(type(v) is int and 0 <= v < 2**32 for v in value):
                    raise ValueError(f"invalid unsigned array: {name}")
                items = ",".join(f"{v}u" for v in value)
                lines.append(f"inline constexpr unsigned {name}[]={{{items}}};")
                continue
            if not all(isinstance(v, str) for v in value):
                raise ValueError(f"invalid string array: {name}")
            items = ",".join(map(json.dumps, value))
            lines.append(f"inline constexpr const char* {name}[]={{{items}}};")
        else:
            raise ValueError(f"invalid value for {name}")
    return "\n".join(lines + ["}", ""]), scalars


def generate(engine, mir, out):
    config = json.loads((engine / "handles.json").read_text())
    plans = {}
    kernels = []
    seen = set()
    for src in sources(engine):
        name = src.stem
        if name in seen:
            raise ValueError(f"duplicate source: {name}")
        seen.add(name)
        if src.read_bytes() != (mir / src.name).read_bytes():
            raise ValueError(f"stale MIR source for {name}")
        if src.parent.name in ("layers", "state"):
            plans[name] = read_plan(src, mir / f"{name}.mir")
        elif src not in (engine / "dispatch.rt", engine / "constants.rt") and src.parent.name not in ("decode", "helpers"):
            kernels.append(src)
    if extra := config["plans"].keys() - plans.keys():
        raise ValueError(f"unknown plans: {extra}")
    direct = {
        name: (fn.params, fn.result)
        for name, (fn, _, declared) in plans.items()
        if not declared
    }
    target = out / "rattle"
    target.mkdir(parents=True, exist_ok=True)
    header, scalars = constants(engine / "constants.rt")
    (target / "constants.h").write_text(header)
    entries = ["#pragma once", '#include "host.h"', "namespace rattle {"]
    assembly = []
    for name, (fn, params, declared) in plans.items():
        header, code, callbacks = bridge(
            fn, params, declared, direct, config["plans"].get(name, {}), config["types"]
        )
        entries.append(header)
        assembly.append(arm64.assembly(fn, declared, callbacks=callbacks))
        if not callbacks:
            continue
        digest = hashlib.sha256((mir / f"{name}.rt").read_bytes()).hexdigest()
        (target / f"{name}.inc").write_text(
            f"// Rattle-Metal {name}.rt SHA-256 {digest}\n{code}\n"
        )
    (target / "entries.h").write_text("\n".join(entries + ["}", ""]))
    (target / "plans.s").write_text(
        "// Generated by Rattle-Metal for Darwin ARM64\n" + "\n".join(assembly)
    )
    dispatch = json.loads((engine / "dispatch.json").read_text())
    wrapped = {key for name, spec in dispatch.items() if not spec.get("external") and "encoder" not in spec for key in spec.get("bodies", [name])}
    library = json.loads((engine / "metal/library.json").read_text())
    interfaces = json.loads((engine / "metal/bindings.json").read_text())
    wrapped.update(library["helpers"])
    bodies = {}
    fragments.generate(mir, engine / "kernels/decode", bodies)
    offline = {"ane_hybrid": target / "ane_hybrid.metal"}
    (target / "decode.h").write_text(programs.specializations(engine / "metal", bodies, wrapped, offline, scalars))
    (target / "programs.h").write_text(programs.generate(dispatch, mir, bodies, library, interfaces))
    for src in kernels:
        (out / (src.stem + ".h")).write_text(
            group.generate(src, mir / (src.stem + ".mir"), True) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("mir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.engine, args.mir, args.output)
