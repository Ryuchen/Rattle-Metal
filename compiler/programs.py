# SPDX-License-Identifier: Apache-2.0
import re

import group
from fragments import lower_fragment

INDICES = {
    "tile": "uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]",
    "router": "uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]",
    "route_tile": "uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint p [[simdgroup_index_in_threadgroup]]",
    "score": "uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]",
    "pool": "uint block [[threadgroup_position_in_grid]], uint column [[thread_index_in_threadgroup]]",
    "radix": "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]], uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]",
    "local": "uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint2 grid [[threadgroups_per_grid]]",
    "bucket": "uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]",
    "group": "uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]",
    "grid": "uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]",
    "row": "uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]",
    "expert": "uint e [[thread_index_in_threadgroup]]",
    "thread": "uint t [[thread_index_in_threadgroup]]",
    "linear": "uint i [[thread_position_in_grid]]",
    "position": "uint3 thread_position_in_grid [[thread_position_in_grid]]",
    "window": "uint3 thread_position_in_grid [[thread_position_in_grid]], uint3 size [[threads_per_threadgroup]]",
}

def scheduling(programs, mir):
    source = (mir / "dispatch.rt").read_text()
    headers = dict(re.findall(r"pub\s+fn\s+(\w+)\s*\(([^()]*)\)\s*\{", source))
    declared = {name: (args, ty) for name, args, ty in group.externs(source)}
    functions = {fn.name: fn for fn in group.decode((mir / "dispatch.mir").read_bytes(), declared)}
    if functions.keys() != programs.keys() or headers.keys() != programs.keys():
        raise ValueError("Dispatch entries and Metal interfaces differ")
    steps = []
    for name, spec in programs.items():
        args = [p.split(":")[0].strip() for p in headers[name].split(",") if p.strip()]
        steps.extend(dispatch(functions[name], args, declared, spec))
    return steps


def dispatch(fn, args, declared, spec):
    name = fn.name
    params = []
    body = []
    calls = {}
    if "encoder" in spec:
        result = "void"
        params.extend(["auto& encoder", "MTL::ComputePipelineState* kernel"])
        body.append("    encoder.set_compute_pipeline_state(kernel);")
        kinds = {
            "in": "const A&", "out": "A&", "position": "const A*", "int": "int",
            "bytes": "const auto&", "buffer": "MTL::Buffer*", "offset": "size_t",
        }
        fields = {}
        for field in spec["encoder"]:
            role, label, *extra = field.split()
            if not label.isidentifier() or role not in kinds or role == "offset":
                raise ValueError(f"invalid binding {field} for {name}")
            if fields.setdefault(label, role) != role:
                raise ValueError(f"conflicting roles for {label}")
            symbol = "encode_" + label
            if role == "buffer":
                offset, = extra
                if offset != "0":
                    if not offset.isidentifier() or fields.setdefault(offset, "offset") != "offset":
                        raise ValueError(f"invalid offset {offset}")
                    symbol += "_" + offset
                stmt = f"encoder.set_buffer({label},{{0}},{offset})"
            elif extra:
                raise ValueError(f"unexpected fields for {label}")
            elif role == "position":
                stmt = f"if({label}) encoder.set_input_array(*{label},{{0}}); else encoder.set_bytes(0,{{0}})"
            else:
                method = {"in": "input_array", "out": "output_array"}.get(role, "bytes")
                stmt = f"encoder.set_{method}({label},{{0}})"
            calls[symbol] = ("unit u32", stmt)
        params.extend(f"{kinds[role]} {key}" for key, role in fields.items())
        launch = "encoder.dispatch_threadgroups({{{0},{1},{2}}},{{{3},{4},{5}}})"
    else:
        result = "Dispatch"
        if spec.get("standalone"):
            body.append(f'    static auto pipeline=Library({name}_source).pipeline("{name}");')
        elif spec.get("external"):
            params.append("const NS::SharedPtr<MTL::ComputePipelineState>& pipeline")
        else:
            body.append(f'    static auto pipeline=library().pipeline("{name}");')
        body.append("    Dispatch step{pipeline,{},{},{}};")
        launch = "step.groups={{{0},{1},{2}}}; step.threads={{{3},{4},{5}}}"
        for role, ref in (("input", "in"), ("output", "out"), ("scratch", "tmp")):
            calls["bind_" + role] = ("unit u32", f"step.bindings.push_back({ref}({{0}}))")
    params.extend(f"size_t {arg}" for arg in args)
    for field in spec.get("arguments", []):
        if not field.isidentifier():
            raise ValueError(f"invalid argument {field}")
        params.append(f"Binding {field}")
        calls["use_" + field] = ("unit", f"step.bindings.push_back({field})")
    calls["launch"] = ("unit u32 u32 u32 u32 u32 u32", launch)
    for symbol, (signature, _) in calls.items():
        if symbol in declared and declared[symbol] != (tuple(signature.split()[1:]), "unit"):
            raise ValueError(f"invalid dispatch operation {symbol}")
    launches = 0
    for step in fn.steps:
        if step[0] != "invoke":
            continue
        _, _, op, *values = step
        if op not in calls:
            raise ValueError(f"invalid slot or operation {op} for {name}")
        if op == "launch":
            launches += 1
            if len(values) != 6:
                raise ValueError("expected three dimensions each for grid and threads")
    if launches > 1 or result == "Dispatch" and launches != 1:
        raise ValueError(f"invalid launch count for {name}")
    body.append(group.body(fn, args, declared, calls, metal=False))
    if result == "Dispatch":
        body.append("    return step;")
    return [f'inline {result} {name}({", ".join(params)}){{', *body, "}"]



def generate(programs, mir, fragments, library, interfaces):
    for name, prelude in library["shared"].items():
        _, params, declared, calls = group.kernel_bindings(name, (mir / f"{name}.rt").read_bytes())
        fn = group.mir_entry(mir / f"{name}.mir", name, declared)
        fragments[name] = prelude + "\n" + group.body(fn, params, declared, calls)
    helpers = {name: signature + "{" + fragments[name] + "\n}" for name, signature in library["helpers"].items()}
    activation = [helpers[name] for name in library["activation"]]
    for name, variant in library["inline"].items():
        code = lower_fragment(mir, name, interfaces[name], library["operations"], variant)
        activation.extend([variant["signature"] + "{", code, "}"])
    metal = ["#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;", *helpers.values()]
    steps = scheduling(programs, mir)
    for name, spec in programs.items():
        if "encoder" in spec or spec.get("external"):
            continue
        args = []
        for role in ("inputs", "outputs"):
            for field in spec[role].split(", "):
                kind, label = field.split()
                qualifier = "const " if role == "inputs" else ""
                if not kind.endswith("&"):
                    kind += "*"
                args.append(f"device {qualifier}{kind} {label}")
        args.append(INDICES[spec["index"]])
        if "max_threads" in spec:
            metal.append(f"[[max_total_threads_per_threadgroup({int(spec['max_threads'])})]]")
        metal.append(f"kernel void {name}(" + ", ".join(args) + "){")
        if "setup" in spec:
            metal.append(library["setup"][spec["setup"]])
        bodies = spec.get("bodies", [name])
        for key in bodies:
            code = fragments[key]
            metal.append("{\n" + code + "\n}" if len(bodies) > 1 else code)
        metal.extend(library["cleanup"][key] for key in bodies if key in library["cleanup"])
        metal.append("}")
    return "\n".join([
        "#pragma once",
        *(f'#include "../{name}.h"' for name, spec in programs.items() if spec.get("standalone")),
        "namespace native::program {",
        'inline constexpr char activation[] = R"msl(',
        "#include <metal_stdlib>", "using namespace metal;", *activation, ')msl";',
        'inline Library& library(){', '    static Library lib(R"msl(',
        *metal, ')msl");', "    return lib;", "}", *steps, "}", "",
    ])


def specializations(directory, bodies, wrapped, offline, scalars):
    lines = ["#pragma once", "#include <string>", "namespace rattle::msl {"]
    entries = set()
    used = set(wrapped)

    def entry(match):
        name, params = match.groups()
        if name in entries:
            raise ValueError(f"duplicate Metal entry {name}")
        entries.add(name)
        roles = {"in": "device const", "out": "device", "uniform": "constant"}
        fields = re.sub(
            r"\b(in|out|uniform) (?=\w+[*&])", lambda m: roles[m[1]] + " ", params
        )
        return f"kernel void {name}({fields}){{"

    def fragment(match):
        name = match[1]
        used.add(name)
        return "\n" + bodies[name] + "\n"

    for path in sorted(directory.glob("*.metal.in")):
        name = path.name.removesuffix(".metal.in")
        if not name.isidentifier():
            raise ValueError(f"invalid template name {name}")
        text = re.sub(r"@kernel (\w+)\((.*?)\)\s*\{", entry, path.read_text(), flags=re.S)
        text = re.sub(r"@model\((\w+)\)", lambda m: str(scalars[m[1]]), text)
        text = re.sub(r"^[ \t]*@body\((\w+)\)", fragment, text, flags=re.M)
        params = {}

        def parameter(match):
            kind, key = match.groups()
            if params.setdefault(key, kind) != kind:
                raise ValueError(f"conflicting types for {key} in {name}")
            value = f"std::to_string({key})" if kind == "uint" else key
            return f')msl" + {value} + R"msl('

        text = re.sub(r"@(uint|source|type)\((\w+)\)", parameter, text)
        if "@" in text:
            raise ValueError(f"unknown Metal directive in {name}")
        if name in offline:
            if params:
                raise ValueError(f"offline kernel {name} requires runtime arguments")
            offline[name].write_text(text)
            continue
        if not params:
            lines.append(f'inline constexpr char {name}[] = R"msl({text})msl";')
            continue
        types = {"uint": "unsigned", "source": "const std::string&", "type": "const std::string&"}
        args = ", ".join(f"{types[t]} {k}" for k, t in params.items())
        lines.append(f"inline std::string {name}({args}){{")
        lines.append(f'    return R"msl({text})msl";')
        lines.append("}")
    if missing := bodies.keys() - used:
        raise ValueError(f"unbound Rattle bodies: {sorted(missing)}")
    lines.append("namespace entry {")
    lines.extend(f'inline constexpr char {key}[] = "{key}";' for key in sorted(entries))
    return "\n".join([*lines, "}", "}", ""])
