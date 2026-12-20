import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from darwin import frontend

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "compiler/antt-project.json"
QSA_WIDTH = 512


def lower(source: bytes, *, native=False) -> str:
    entry = "native" if native else "lower"
    project = json.loads(PROJECT.read_text())
    project["name"] = "Input"
    with tempfile.TemporaryDirectory(dir=ROOT / ".build") as tmp:
        path = Path(tmp)
        project["mounts"] = frontend(PROJECT.parent, path)
        (path / "antt-project.json").write_text(json.dumps(project))
        module = path / "src/Lib.antt"
        module.parent.mkdir()
        data = ", ".join(map(str, source))
        module.write_text(
            f"from Scalar use {entry}\nfrom Prim.Native.String use String\n"
            "from RattleReference.Prelude use [], ◌∷◌\n"
            f"abbrev pub value : String\nvalue = {entry} [ {data} ]\n"
        )
        result = subprocess.run(
            [ROOT / ".local/antt", "nf", "--no-cache", "-j", "4", module, "value"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        return json.loads(result.stdout)


def paths(steps: list[str]):
    # MIR exits count enclosing blocks from the inside, starting at zero.
    blocks = []
    targets = {}
    live = []
    unwind = {}
    for i, step in enumerate(steps):
        if step in ("block", "loop"):
            blocks.append((len(live), []))
        elif step.startswith("alloc "):
            live.append(step.split()[1])
        elif step.startswith("free "):
            live.pop()
        elif step in ("end", "repeat"):
            _, jumps = blocks.pop()
            for jump in jumps:
                targets[jump] = i if step == "repeat" else i + 1
        elif step.startswith(("unless ", "exit ")):
            depth = 0 if step.startswith("unless ") else int(step.split()[1])
            if depth >= len(blocks):
                raise ValueError("exit outside block")
            keep, jumps = blocks[-1 - depth]
            jumps.append(i)
            unwind[i] = [f"free {slot}" for slot in reversed(live[keep:])]

    pending = [(0, [])]
    count = 0
    while pending:
        pc, path = pending.pop()
        while pc < len(steps):
            step = steps[pc]
            if step.startswith("unless "):
                condition = step.split()[1]
                pending.append(
                    (targets[pc], path + [f"reject {condition}"] + unwind[pc])
                )
                path.append(f"assume {condition}")
            elif step == "repeat":
                path.append(step)
                break
            elif step.startswith("exit "):
                path.extend(unwind[pc])
                pc = targets[pc]
                continue
            elif step not in ("block", "end"):
                path.append(step)
            pc += 1
        count += 1
        if count > 64:
            raise ValueError("too many scalar paths")
        yield path


def evaluate(path: list[str], arity: int, checked: bool, callee: str = "", kernel=()):
    names = kernel or [f"x{i}" for i in range(arity)]
    registers = {f"v{i}": name for i, name in enumerate(names)}
    storage = {}
    kinds = {}
    pointers = {}
    loop_state = {}
    tests = {}
    conditions = []
    lines = []

    def read(token: str) -> str:
        if callee and token == "unit_0":
            return "()"
        if callee and token.startswith("usize_"):
            return str(int(token[6:]))
        if token.startswith(("u32_", "u8_")):
            kind, literal = token.split("_")
            number = int(literal)
            if 0 <= number < 2 ** int(kind[1:]):
                return str(number)
        if token not in registers:
            raise ValueError(f"unsupported or uninitialized operand {token}")
        return registers[token]

    for index, step in enumerate(path):
        op, *args = step.split()
        if op == "alloc":
            slot, kind = args
            if (not callee and kind != "u32") or slot in storage:
                raise ValueError(f"invalid allocation {step}")
            kinds[slot] = kind
            storage[slot] = None
        elif op == "free":
            (slot,) = args
            if slot not in storage:
                raise ValueError(f"invalid free {step}")
            del storage[slot], kinds[slot]
        elif op == "store":
            slot, kind, value = args
            if kernel and slot in pointers and kind == "u8":
                lines.append(f"{pointers[slot]} = {read(value)};")
                continue
            if kinds.get(slot) != kind:
                raise ValueError(f"invalid store {step}")
            storage[slot] = read(value)
        elif op == "load":
            dst, slot, kind = args
            if slot in pointers and kind == "u32":
                registers["v" + dst] = pointers[slot]
            elif kinds.get(slot) == kind and storage[slot] is not None:
                registers["v" + dst] = storage[slot]
            else:
                raise ValueError(f"invalid load {step}")
        elif op == "loop" and kernel:
            if list(storage.values())[:-1] != kernel[::-1]:
                raise ValueError("expected kernel parameters and one column counter")
            counter = next(reversed(storage))
            if storage[counter] != "lane":
                raise ValueError("each column loop must start at its lane")
            storage[counter] = "col"
            loop_state = storage.copy()
        elif op == "repeat" and kernel:
            increment = re.fullmatch(r"\(col \+ ([0-9]+)\)", storage[counter])
            if not increment or not 1 <= int(increment[1]) <= 1024:
                raise ValueError("expected a constant Metal threadgroup width")
            storage[counter] = "col"
            if storage != loop_state:
                raise ValueError("only the column may change between lanes")
            return conditions, increment[1], lines
        elif op == "loop" and callee:
            counters = [slot for slot in storage if kinds[slot] == "usize"]
            if len(counters) != 1 or storage[counters[0]] != "0" or loop_state:
                raise ValueError("expected a single zero-based scan")
            counter = counters[0]
            storage[counter] = "i"
            loop_state = storage.copy()
            loop_state[counter] = "i + 1"
        elif op == "element" and callee:
            dst, base, offset, size = args
            if read(base) != "x2" or read(offset) != "i" or int(size) != QSA_WIDTH:
                raise ValueError("expected a u32[512] read at the scan index")
            if len(conditions) != 1 or conditions[0][:2] != ("i", "lt"):
                raise ValueError("array access outside scan guard")
            bound = conditions[0][2]
            if not bound.isdecimal() or not 0 < int(bound) <= int(size):
                raise ValueError("scan exceeds array length")
            pointers[dst] = "x2[i * step]"
        elif op == "address" and callee:
            dst, pointer = args
            if pointer[1:] not in pointers:
                raise ValueError("unknown element address")
            pointers[dst] = pointers[pointer[1:]]
        elif op == "view" and kernel:
            dst, base, length = args
            if read(base) != "blocks" or int(length) != QSA_WIDTH:
                raise ValueError("expected one QSA block array per row")
            registers["v" + dst] = "blocks + row * block_steps[0]"
        elif op == "call" and kernel:
            dst, fn, x, y, z = args
            if (
                fn != callee
                or read(x) != "((start + row) + 1)"
                or read(y) != "col"
                or read(z) != "blocks + row * block_steps[0]"
            ):
                raise ValueError("expected a scan of the current row and column")
            registers["v" + dst] = (
                f"any_block({read(x)}, {read(y)}, {read(z)}, block_steps[1])"
            )
        elif op in ("mul32", "add32", "sub") and kernel:
            dst, left, right = args
            symbol = {"mul32": "*", "add32": "+", "sub": "-"}[op]
            registers["v" + dst] = f"({read(left)} {symbol} {read(right)})"
        elif op in ("byte", "widen") and kernel:
            dst, value = args
            registers["v" + dst] = read(value)
        elif op == "field" and kernel:
            dst, slot, field, root = args
            if (
                kinds.get(slot) != root
                or storage.get(slot) != "mask"
                or field not in ("0", "1")
            ):
                raise ValueError("unexpected slice projection")
            registers["v" + dst] = "mask" if field == "0" else "length"
        elif op == "offset" and kernel:
            dst, base, offset = args
            pos = read(offset)
            if read(base) != "mask" or pos != "((row * stride) + col)":
                raise ValueError("expected a row-major mask write")
            if f"((length - {pos}) - 1)" not in registers.values():
                raise ValueError("missing slice bounds check")
            pointers[dst] = f"mask[{pos}]"
        elif op == "call" and callee:
            dst, fn, x, y, z = args
            inputs = [read(x), read(y), read(z)]
            if fn != callee or inputs != ["x0", "x1", "x2[i * step]"]:
                raise ValueError(
                    "expected the predicate on this column and array element"
                )
            registers["v" + dst] = f"visible({', '.join(inputs)})"
        elif op == "advance" and callee:
            dst, left, right = args
            if (read(left), read(right)) != ("i", "1"):
                raise ValueError("expected unit scan step")
            registers["v" + dst] = "i + 1"
        elif op == "repeat" and loop_state:
            if storage != loop_state:
                raise ValueError("scan must only advance its index")
            return conditions, "continue", lines
        elif op == "set":
            dst, value = args
            registers["v" + dst] = read(value)
        elif op == "div32":
            dst, left, right = args
            divisor = read(right)
            if not divisor.isdecimal() or int(divisor) == 0:
                raise ValueError("division requires a positive constant")
            registers["v" + dst] = f"({read(left)} / {divisor})"
        elif op in ("lt", "ge", "eq"):
            dst, left, right = args
            tests["v" + dst] = (read(left), op, read(right))
        elif op in ("assume", "reject"):
            (test,) = args
            if test not in tests:
                raise ValueError(f"missing condition {test}")
            x, relation, y = tests[test]
            if op == "reject":
                relation = {"lt": "ge", "ge": "lt", "eq": "ne"}[relation]
            conditions.append((x, relation, y))
        elif op in ("mul32", "add32") and not checked:
            dst, left, right = args
            x, y = read(left), read(right)
            if op == "mul32":
                overflow, operator = f"{y} != 0u && {x} > 0xffffffffu / {y}", "*"
            else:
                overflow, operator = f"{x} > 0xffffffffu - {y}", "+"
            lines.append(f"    if ({overflow}) return {{0u, 0u}};")
            lines.append(f"    unsigned t{index} = {x} {operator} {y};")
            registers["v" + dst] = f"t{index}"
        elif op == "return" and index == len(path) - 1 and not storage:
            (value,) = args
            return conditions, read(value), lines
        else:
            raise ValueError(f"unsupported instruction {step}")
    raise ValueError("missing return")


def clauses(source: str, signature: list[str]) -> list[str]:
    header = re.match(
        r"\s*pub\s+fn\s+[a-zA-Z_]\w*\s*\(([^()]*)\)\s*->\s*(u8|u32)"
        r"((?:\s*ensures\s*\{[^{}]+\})+)\s*\{",
        source,
    )
    if not header:
        raise ValueError("expected an unsigned function with explicit ensures clauses")
    params, result, contracts = header.groups()
    if re.search(r"\b(?:ensures|requires)\b", source[header.end() :]):
        raise ValueError("only the scalar predicate supports contracts")
    names = {}
    types = [result]
    for i, param in enumerate(params.split(",") if params.strip() else []):
        arg = re.fullmatch(r"\s*([a-zA-Z_]\w*)\s*:\s*u32\s*", param)
        if not arg or arg[1] == "result" or arg[1] in names:
            raise ValueError(f"unsupported parameter {param}")
        names[arg[1]] = f"x{i}"
        types.append("u32")
    if types != signature:
        raise ValueError("source and MIR signatures disagree")

    def term(value: str) -> str:
        match = re.fullmatch(r"(\w+)(?:\s*/\s*([1-9][0-9]*))?", value.strip())
        if not match:
            raise ValueError(f"unsupported contract term {value}")
        name, divisor = match.groups()
        if name in names:
            name = names[name]
        elif name != "result" and not re.fullmatch("[0-9]+", name):
            raise ValueError(f"unknown contract variable {name}")
        return f"({name} / {divisor})" if divisor else name

    goals = []
    for clause in re.findall(r"\{([^{}]+)\}", contracts):
        parts = []
        for comparison in clause.split("→"):
            lhs, op, rhs = re.split(r"([<≤≡≢])", comparison)
            parts.append(f"{term(lhs)} {op} {term(rhs)}")
        goals.append(" → ".join(parts))
    return goals


def prove(cases, goals: list[str], arity: int) -> None:
    lines = []
    variables = [f"x{i}" for i in range(arity)]
    for branch, (conditions, result, _) in enumerate(cases):
        facts = [f"{v} < 4294967296" for v in variables]
        for x, rel, y in conditions:
            if rel == "ge":
                facts.append(f"{y} ≤ {x}")
            else:
                op = {"eq": "≡", "ne": "≢", "lt": "<"}[rel]
                facts.append(f"{x} {op} {y}")
        for index, goal in enumerate(goals):
            name = f"path{branch}-claim{index}"
            binders = [f"({v} : ℕ)" for v in variables + ["result"]]
            statement = " → ".join(binders + facts + [f"result ≡ {result}", goal])
            args = (
                variables
                + ["result"]
                + [f"h{i}" for i in range(len(facts) + 1 + goal.count("→"))]
            )
            lines.extend(
                ["", f"{name} : {statement}", f"{name} {' '.join(args)} = omega"]
            )
    with tempfile.TemporaryDirectory(dir=ROOT / ".build") as tmp:
        path = Path(tmp)
        (path / "antt-project.json").write_text(
            json.dumps(
                {
                    "name": "Claims",
                    "native-extensions": ["nat"],
                    "mounts": {"std": str(ROOT / ".local/rattle/antt/lib")},
                }
            )
        )
        module = path / "src/Lib.antt"
        module.parent.mkdir()
        body = "\n".join(lines)
        nat = ["ℕ"] + [f"◌{op}◌" for op in "/<≤" if op in body]
        imports = [
            "from Prim.Native.Nat use " + ", ".join(nat),
            "from std.Path use ◌≡◌",
        ]
        if "≢" in body:
            imports.append("from std.Logic use ◌≢◌")
        module.write_text("\n".join(imports) + "\n" + body + "\n")
        subprocess.run(
            [ROOT / ".local/antt", "check", "--no-cache", module],
            check=True,
            stdout=sys.stderr,
        )


def mask_predicate(cases) -> str:
    lines = ["static inline unsigned visible(unsigned x0, unsigned x1, unsigned x2) {"]
    for conditions, result, _ in cases[:-1]:
        tests = []
        for x, rel, y in conditions:
            op = {"lt": "<", "ge": ">=", "eq": "==", "ne": "!="}[rel]
            tests.append(f"{x} {op} {y}")
        lines.append(f"    if ({' && '.join(tests) or 'true'}) return {result};")
    lines.extend([f"    return {cases[-1][1]};", "}"])
    return "\n".join(lines)


def mask_scan(scan: str) -> str:
    header, *steps = scan.split(";")
    tag, callee, *types = header.split()
    if (
        tag != "scan"
        or types != ["u32", "u32", "u32", "ptr"]
        or steps.count("loop") != 1
    ):
        raise ValueError("expected a single array scan")
    hit, advance, done = [evaluate(path, 3, True, callee) for path in paths(steps)]
    guard, match = hit[0]
    call, op, expected = match
    bound = guard[2]
    if (
        guard[:2] != ("i", "lt")
        or op != "eq"
        or not call.startswith("visible(")
        or expected not in ("0", "1")
        or hit[1] not in ("0", "1")
        or advance[:2] != ([guard, (call, "ne", expected)], "continue")
        or done[0] != [("i", "ge", bound)]
        or done[1] not in ("0", "1")
    ):
        raise ValueError("unsupported scan control flow")
    return f"""    for (unsigned i = 0; i < {bound}; ++i)
        if ({call} == {expected}) return {hit[1]};
    return {done[1]};"""


def mask_kernel(source: str, ir: str, scan_body: str) -> str:
    header, *steps = ir.split(";")
    tag, callee, result, *types = header.split()
    if tag != "kernel" or result != "unit" or steps.count("loop") != 1:
        raise ValueError("expected one column loop")
    (signature,) = re.findall(r"pub\s+fn\s+causal_mask\s*\(([^()]*)\)\s*\{", source)
    (width,) = {s.split()[-1] for s in steps if s.startswith("view ")}
    fields = {
        "blocks": (f"&[u32;{width}]", "ptr", "device const uint*"),
        "start": ("u32", "u32", "device const uint&"),
        "stride": ("u32", "u32", "device const uint&"),
        "mask": ("&mut[u8]", r"g[0-9]+", "device uchar*"),
        "row": ("u32", "u32", ""),
        "lane": ("u32", "u32", ""),
    }
    params = []
    bindings = []
    metal = []
    arguments = signature.strip().rstrip(",").split(",")
    if len(arguments) != len(fields) or len(types) != len(fields):
        raise ValueError("incomplete QSA kernel signature")
    for arg, ty in zip(arguments, types):
        name, kind = "".join(arg.split()).split(":")
        if name not in fields or name in params:
            raise ValueError(f"unsupported kernel parameter {name}")
        declared, mir, msl = fields[name]
        if kind != declared or not re.fullmatch(mir, ty):
            raise ValueError(f"kernel parameter type mismatch for {name}")
        params.append(name)
        if msl:
            metal.append(f"{msl} {name} [[buffer({len(bindings)})]]")
            bindings.append(name)
    active, done = [
        evaluate(path, len(params), True, callee, params) for path in paths(steps)
    ]
    guard, threads, writes = active
    if guard != [("col", "lt", "stride")] or done != (
        [("col", "ge", "stride")],
        "()",
        [],
    ):
        raise ValueError("expected a column loop bounded by stride")
    (write,) = writes
    if " = any_block(" not in write:
        raise ValueError("expected the scan result at each output position")
    metal.append(f"device const uint* block_steps [[buffer({len(bindings)})]]")
    bindings.append("block_steps")
    metal += [
        "uint3 group [[threadgroup_position_in_grid]]",
        "uint lane [[thread_index_in_threadgroup]]",
    ]
    ((column, _, limit),) = guard
    loop = f"for (unsigned {column} = lane; {column} < {limit}; {column} += {threads}u)"
    template = PROJECT.with_name("mask.in").read_text()
    return (
        template.replace("@SCAN@", scan_body)
        .replace("@ARGS@", ",\n    ".join(metal))
        .replace("@BINDINGS@", ", ".join(bindings))
        .replace("@THREADS@", threads)
        .replace("@WIDTH@", width)
        .replace("@LOOP@", loop)
        .replace("@WRITE@", write)
    )


def compile_source(source: bytes, mode: str) -> str:
    ir = lower(source)
    if not ir.startswith("scalar-v4 ") or "unsupported" in ir:
        raise ValueError(ir)
    scalar, _, extra = ir.partition("|")
    scan, _, kernel = extra.partition("|")
    header, *steps = scalar.split(";")
    signature = header.split()[1:]
    arity = len(signature) - 1
    checked = mode in ("check", "mask")
    if mode == "unchecked" and any(s.startswith("unless ") for s in steps):
        raise ValueError("conditional lowering requires checked mode")
    cases = [evaluate(path, arity, checked) for path in paths(steps)]
    if scan:
        if mode == "unchecked" or signature != ["u32"] * 4:
            raise ValueError("scan requires a three-argument predicate")
        body = mask_kernel(source.decode(), kernel, mask_scan(scan))
    if mode == "ir":
        return ir
    if mode == "unchecked":
        if signature != ["u32"] * 3:
            raise ValueError("expected (u32, u32) -> u32")
        _, result, lines = cases[0]
        return "\n".join(
            [
                "// Experimental. Source contracts have not been checked.",
                "struct ScalarResult { unsigned value, valid; };",
                "static inline ScalarResult evaluate(unsigned x0, unsigned x1) {",
                *lines,
                f"    return {{{result}, 1u}};",
                "}",
            ]
        )
    goals = clauses(source.decode(), signature)
    if mode == "mask":
        if not scan:
            raise ValueError("missing array scan")
        if "result ≤ 1" not in goals:
            goals.append("result ≤ 1")
    prove(cases, goals, arity)
    if mode == "mask":
        return mask_predicate(cases) + body
    return f"PASS claims={len(goals)} paths={len(cases)}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experimental Rattle scalar compiler")
    parser.add_argument("source", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("ir", "check", "emit-unchecked", "emit-mask"):
        mode.add_argument(
            "--" + option,
            action="store_const",
            dest="mode",
            const=option.removeprefix("emit-"),
        )
    args = parser.parse_args()
    (ROOT / ".build").mkdir(exist_ok=True)
    try:
        print(compile_source(args.source.read_bytes(), args.mode))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(f"{args.source}: {error}")
