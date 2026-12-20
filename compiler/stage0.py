# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Adapted from rattle/reference/stage0/stage0.sh and rattle/bootstrap/modules.sh.
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from darwin import frontend
from scalar import PROJECT, ROOT, lower

RATTLE = ROOT / ".local/rattle/rattle"
STAGE = RATTLE / "reference/stage0"


def prepare(work: Path) -> str:
    targets = frontend(PROJECT.parent, work)
    ref = Path(targets["RattleReference"])
    project = json.loads((ref / "antt-project.json").read_text())
    mounts = project["mounts"]
    mounts["RattleReference"] = str(ref)
    stage = work / "stage0"
    (stage / "src").mkdir(parents=True)
    project["name"] = "RattleStage0"
    (stage / "antt-project.json").write_text(json.dumps(project))
    # Stop at typed MIR, before the Linux executable and its system call model.
    source = (STAGE / "src/Lib.antt").read_text()
    front, _ = source.split("abbrev pub program_of :")
    (stage / "src/Lib.antt").write_text(
        front.replace("from RattleLanguage.Target use x86_64\n", "").replace(
            "from RattleMini.Source use Source\n", ""
        )
    )
    mounts["RattleStage0"] = str(stage)
    mounts["Scalar"] = targets["Scalar"]
    project["name"] = "Build"
    (work / "antt-project.json").write_text(json.dumps(project))
    (work / "src").mkdir()
    imports = (STAGE / "imports").read_text()
    return imports.replace("from RattleMini.Source use Source\n", "").replace(
        "program_of, ", ""
    )


def pieces(folder: Path):
    batch, size = [], 0
    for path in sorted(folder.rglob("*.rt")):
        parts = (
            ()
            if path == folder / "lib.rt"
            else path.relative_to(folder).with_suffix("").parts
        )
        name = "".join(f'text "{part}" ∷ ' for part in parts) + "[]"
        data = path.read_bytes()
        if batch and size >= 30000:
            yield batch
            batch, size = [], 0
        chunks = (data[i : i + 64] for i in range(0, len(data), 64))
        text = ", ".join("[ " + ", ".join(map(str, chunk)) + " ]" for chunk in chunks)
        batch.append(f"({name}, joined [ {text} ])")
        size += len(data)
    if batch:
        yield batch


def evaluate_module(module: Path, name: str) -> str:
    return subprocess.check_output(
        [
            ROOT / ".local/antt",
            "nf",
            "--no-cache",
            "--whole",
            "-j",
            "2",
            "--step-limit",
            "400000000000",
            module,
            name,
        ],
        text=True,
    )


def compare(work: Path):
    sources = sorted(Path("kernels").glob("*.rt")) + sorted(Path("state").glob("*.rt"))
    module = work / "src/Kernels.antt"
    expressions = []
    for path in sources:
        data = ", ".join(map(str, path.read_bytes()))
        expressions.append(f"lower_with core [ {data} ]")
    module.write_text(
        "from Build.Core use value\n"
        "from RattleReference.Names.Items use no_item\nfrom RattleReference.Program.Linking use Compiled\n"
        "from RattleReference.Prelude use [], ◌∷◌\n"
        "from RattleStage0 use items_of, then_named\n"
        "from Scalar use lower_with\n"
        "from Prim.Native.String use String, ◌++◌\n"
        "abbrev core : Compiled\n"
        "core = record { items = items_of (then_named (λ _. no_item) value) value; definitions = [] }\n"
        "abbrev pub kernels : String\nkernels = "
        + ' ++ "\\n" ++ '.join(expressions)
        + "\n"
    )
    result = evaluate_module(module, "kernels")
    bodies = json.loads(result).splitlines()
    if len(bodies) != len(sources):
        raise ValueError("incomplete kernel set")
    for path, actual in zip(sources, bodies):
        if not actual.startswith("scalar-v4 ") or actual != lower(path.read_bytes()):
            raise ValueError(f"{path}: unexpected core MIR {actual[:180]}")
        print("PASS full core MIR", path, flush=True)


def main():
    with tempfile.TemporaryDirectory(dir=ROOT / ".build") as tmp:
        work = Path(tmp)
        imports = prepare(work)
        src = work / "src"

        def evaluate(name, ty, expr, deps=()):
            if ty != "Parsed":
                with (src / "Lib.antt").open("a") as out:
                    out.write(f"pub mod {name}\n")
            path = src / f"{name}.antt"
            uses = "".join(f"from Build.{dep} use value as {dep}\n" for dep in deps)
            header = f"{imports}{uses}abbrev pub value : {ty}\nvalue = "
            path.write_text(header + expr + "\n")
            value = evaluate_module(path, "value")
            if not value.startswith("record {failures = [];"):
                raise ValueError(f"{name}: {value[:300]}")
            clean = re.sub(r" \{s = [^{}]*\}", "", value)
            path.write_text(f"{imports}abbrev pub value : {ty}\nvalue = {clean}\n")
            print("PASS", name, flush=True)

        core = RATTLE / "library/core/src"
        if not (core / "lib.rt").is_file():
            raise FileNotFoundError("core source missing, run make setup-bootstrap")
        batches = list(pieces(core))
        names = [f"Syntax{i}" for i in range(len(batches))]
        (src / "Lib.antt").write_text("".join(f"pub mod {name}\n" for name in names))

        def parse(i):
            evaluate(
                names[i], "Parsed", "parse_pieces [ " + ", ".join(batches[i]) + " ]"
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(parse, range(len(names))))
        limits = "(record { max_type_depth = DEFAULT_TYPE_DEPTH })"
        effort = "(record { search_depth = DEFAULT_SEARCH_DEPTH; max_macro_depth = DEFAULT_MACRO_DEPTH })"
        items = f"(no_items {limits} {effort})"
        crate = f'{items} (record {{ name = text "core"; dependencies = []; files = [] }}) (files_of [ {", ".join(names)} ])'
        evaluate("Imported", "Named", f"import_crate {crate} []", names)
        evaluate("Core", "Named", f"finish_crate {items} Imported", ["Imported"])
        with (src / "Lib.antt").open("a") as out:
            out.write("pub mod Kernels\n")
        compare(work)


if __name__ == "__main__":
    main()
