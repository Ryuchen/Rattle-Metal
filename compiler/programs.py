# SPDX-License-Identifier: Apache-2.0
import re

import group
from fragments import FRAGMENTS, OPERATIONS

INDICES = {
    "group": "uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]",
    "grid": "uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]",
    "row": "uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]",
    "expert": "uint e [[thread_index_in_threadgroup]]",
    "thread": "uint t [[thread_index_in_threadgroup]]",
    "linear": "uint i [[thread_position_in_grid]]",
    "position": "uint3 thread_position_in_grid [[thread_position_in_grid]]",
    "window": "uint3 thread_position_in_grid [[thread_position_in_grid]], uint3 size [[threads_per_threadgroup]]",
}

SETUP = {
    "ordered": "constexpr uint GROUPED=0; int block_meta[1],block_count[1];",
    "blocks": "constexpr uint GROUPED=1; uint experts[1];",
    "grouped": "constexpr uint width=2048; uint scale_base=row%4*width,output_row=row;",
    "offset": "uint width=layout.x,scale_base=0,output_row=layout.y+row;",
    "chunk": "h+=start*8192; scale+=start*4; out+=start*8192;",
}

PLE = """
inline half ple_activation(half dot,half divisor){
    half g=dot/divisor;
    g=sign(g)*precise::sqrt(max(abs(g),half(1e-6f)));
    auto s=1/(1+precise::exp(abs(g)));
    return g<0?s:1-s;
}
inline half ple_silu(half z){
    auto s=1/(1+precise::exp(abs(z)));
    return half(z<0?s:1-s)*z;
}
"""

MATH = """
inline half hc_gate(half x){
    float e=1.f/(1.f+metal::precise::exp(abs(float(x))));
    return half(x<0?e:1.f-e);
}
inline half gdn_silu(half x){return x*hc_gate(x);}
"""


def dimension(value):
    if isinstance(value, int) and value > 0:
        return str(value)
    if value == "lanes":
        return value
    if value == "ceil8":
        return "(rows+7)/8"
    if re.fullmatch(r"rows(?:\*[1-9][0-9]*)?", str(value)):
        return value
    raise ValueError(f"invalid grid dimension {value}")


def generate(programs, mir, fragments):
    activation = (mir / "gdn_activation.rt").read_bytes()
    _, params, declared, calls = group.kernel_bindings("gdn_activation", activation)
    fn = group.mir_entry(mir / "gdn_activation.mir", "gdn_activation", declared)
    fragments["gdn_activation"] = (
        "if (thread_position_in_grid.z == 0) {\n"
        "    uint3 pos = thread_position_in_grid;\n"
        + group.body(fn, params, declared, calls) + "\n}"
    )
    params, _, ops = FRAGMENTS["hc_activate"]
    calls = OPERATIONS | ops | {
        "get_down": ("f32 u32", "float(value)"),
        "put_active": ("unit u32 f32", "return half({1})"),
    }
    declared = group.bindings((mir / "hc_activate.rt").read_text(), "hc_activate", list(params), calls)
    fn = group.mir_entry(mir / "hc_activate.mir", "hc_activate", declared)
    epilogue = group.body(fn, ["0u"], declared, calls)
    metal = ["#include <metal_stdlib>\nusing namespace metal;", MATH, PLE]
    steps = []
    for name, spec in programs.items():
        args = []
        slots = []
        dynamic = []
        for role, op in (("inputs", "in"), ("outputs", "out")):
            fields = spec[role].split(", ")
            overrides = spec.get("bindings" if role == "outputs" else "input_bindings")
            if overrides is not None and len(overrides) != len(fields):
                raise ValueError(f"wrong binding count for {name}")
            for i, field in enumerate(fields):
                kind, label = field.split()
                qualifier = "const " if role == "inputs" else ""
                if not kind.endswith("&"):
                    kind += "*"
                args.append(f"device {qualifier}{kind} {label}")
                slot = overrides[i] if overrides else f"{op}({i})"
                if slot.isidentifier():
                    dynamic.append(f"Binding {slot}")
                elif not re.fullmatch(r"(?:in|out|tmp)\([0-9]+\)", slot):
                    raise ValueError(f"invalid slot for {name}")
                slots.append(slot)
        args.append(INDICES[spec["index"]])
        metal.append(f"kernel void {name}(" + ", ".join(args) + "){")
        if "setup" in spec:
            metal.append(SETUP[spec["setup"]])
        if spec["index"] == "window":
            metal.append("uint length=size.y;")
        if "int& length" in spec["inputs"]:
            metal.append("if(thread_position_in_grid.y>=uint(length)) return;")
        bodies = spec.get("bodies", [name])
        for key in bodies:
            code = fragments[key]
            metal.append("{\n" + code + "\n}" if len(bodies) > 1 else code)
        metal.append("}")
        grid, threads = (",".join(map(dimension, spec[k])) for k in ("grid", "threads"))
        if "lanes" in threads:
            dynamic.insert(0, "size_t lanes")
        if "rows" in grid + threads:
            dynamic.insert(0, "size_t rows")
        steps.extend([
            f'inline Dispatch {name}({", ".join(dynamic)}){{',
            f'    static auto pipeline=library().pipeline("{name}");',
            f'    return {{pipeline,{{{grid}}},{{{threads}}},{{{",".join(slots)}}}}};',
            "}",
        ])
    return "\n".join([
        "#pragma once", "namespace native::program {",
        'inline constexpr char activation[] = R"msl(',
        "#include <metal_stdlib>", "using namespace metal;", MATH,
        "inline half hc_epilogue(half value){", epilogue, "}", ')msl";',
        'inline Library& library(){', '    static Library lib(R"msl(',
        *metal, ')msl");', "    return lib;", "}", *steps, "}", "",
    ])
