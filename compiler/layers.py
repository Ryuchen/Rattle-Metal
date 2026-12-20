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
    params = [arg.split(":")[0].strip() for arg in header.split(",")]
    calls = {}
    for symbol, args, result in externs(src):
        if set(args) - {"u32"} or result not in {"unit", "u32"}:
            raise ValueError(f"invalid layer operation {symbol}")
        calls[symbol] = (" ".join((result, *args)), "")
    declared = bindings(src, name, params, calls, kind)
    fn = mir_entry(mir, name, declared)
    if fn.params != ("u32",) * len(params) or fn.result != kind:
        raise ValueError(f"wrong entry signature for {name}")
    return fn, params, declared


def bridge(fn, params, declared, direct, contracts, types):
    name = fn.name
    if unknown := contracts.keys() - {name} - declared.keys():
        raise ValueError(f"unknown handle signatures in {name}: {unknown}")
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
        if direct.get(symbol) == (fields, result):
            continue
        index = len(cases)
        callbacks[pc] = index
        out, handles = signature(symbol, len(fields), result)
        arity = max(arity, len(fields))
        if len(fields) > 6:
            raise ValueError(f"too many callback arguments for {symbol}")
        arguments = [
            f"rt_{kind}.get(rt{i})" if kind != "-" else f"rt{i}"
            for i, kind in enumerate(handles)
        ]
        expr = f"{symbol}({', '.join(arguments)})"
        if out != "-":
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
        args = ", ".join("unsigned" for _ in params)
        ret = "void" if fn.result == "unit" else "unsigned"
        return f'extern "C" {ret} {symbol}({args});', "", callbacks
    args = "void*, const unsigned*, Dispatch"
    code.append("    const unsigned rt_args[] = {" + ", ".join(values) + "};")
    fields = ", ".join(f"unsigned rt{i}" if i < arity else "unsigned" for i in range(6))
    code.append(f"    auto rt_call = [&](unsigned rt_op, {fields}) -> unsigned {{")
    code.append("        switch (rt_op) {")
    code.extend(cases)
    code.extend(
        [
            '        default: throw std::logic_error("Unknown Rattle callback");',
            "        }",
            "    };",
        ]
    )
    expr = f"rattle::run(rattle::{symbol}, rt_args, rt_call)"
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
        elif src.parent.name != "decode":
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
    wrapped = {key for name, spec in dispatch.items() for key in spec.get("bodies", [name])}
    bodies = {}
    (target / "decode.h").write_text(
        fragments.generate(mir, engine / "kernels/decode", bodies, wrapped) + "\n"
    )
    (target / "programs.h").write_text(programs.generate(dispatch, mir, bodies))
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
