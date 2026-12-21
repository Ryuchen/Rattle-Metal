# SPDX-License-Identifier: Apache-2.0
# Adapted from Gabbro's HC, affine, attention and expert Metal kernels.
import argparse
import hashlib
import json
from pathlib import Path

from group import CALLS, bindings, body, mir_entry


def lower_fragment(folder, name, spec, operations, variant=None):
    params = spec["params"]
    calls = CALLS | operations | spec.get("operations", {})
    arguments = list(params.values())
    if variant:
        calls.update(variant["operations"])
        arguments = variant["arguments"]
    result = spec.get("result", "unit")
    source = (folder / f"{name}.rt").read_text()
    declared = bindings(source, name, list(params), calls, result)
    fn = mir_entry(folder / f"{name}.mir", name, declared)
    names = list(params)
    bounds = {f"v{names.index(key)}" for key in spec.get("unroll", [])}
    return body(fn, arguments, declared, calls, result, unroll_params=bounds)


def generate(folder: Path, source_dir: Path, bodies=None):
    lines = ["#pragma once", "namespace rattle {"]
    directory = source_dir.parents[1] / "metal"
    interfaces = json.loads((directory / "bindings.json").read_text())
    library = json.loads((directory / "library.json").read_text())
    sources = sorted(source_dir.glob("*.rt"))
    if {path.stem for path in sources} != interfaces.keys():
        raise ValueError("decode sources and fragment bindings differ")
    for source in sources:
        name = source.stem
        data = source.read_bytes()
        if data != (folder / source.name).read_bytes():
            raise ValueError(f"stale MIR source for {name}")
        spec = interfaces[name]
        local = spec.get("storage", "")
        code = lower_fragment(folder, name, spec, library["operations"])
        if bodies is not None:
            bodies[name] = local + "\n" + code
            continue
        lines.append(
            f"// Generated from {source.name}, SHA-256 {hashlib.sha256(data).hexdigest()}"
        )
        lines.append(
            f'inline constexpr char {name}[] = R"msl(\n{local}\n{code}\n)msl";'
        )
    lines.append("}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mir", type=Path)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    print(generate(args.mir, args.sources))
