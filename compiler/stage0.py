# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Adapted from rattle/reference/stage0/stage0.sh and rattle/bootstrap/modules.sh.
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from arm64 import link, reference
from darwin import frontend
from scalar import PROJECT, ROOT, lower

RATTLE = ROOT / ".local/rattle/rattle"
STAGE = RATTLE / "reference/stage0"
COMPILER_BATCH_ITEMS = 512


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


def pieces(root: Path):
    batch, size = [], 0
    for path in sorted(root.parent.rglob("*.rt")):
        parts = (
            () if path == root else path.relative_to(root.parent).with_suffix("").parts
        )
        name = "".join(f'text "{part}" ∷ ' for part in parts) + "[]"
        data = path.read_bytes()
        # The generated ABI listings put several independent constants on a single line.
        pieces = (
            re.split(rb"(?<=; )(?=pub const )", data)
            if path.parent.parent.name == "listings"
            else [data]
        )
        for piece in pieces:
            if batch and size >= 30000:
                yield batch
                batch, size = [], 0
            chunks = (piece[i : i + 64] for i in range(0, len(piece), 64))
            text = ", ".join(
                "[ " + ", ".join(map(str, chunk)) + " ]" for chunk in chunks
            )
            batch.append(f"({name}, joined [ {text} ])")
            size += len(piece)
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


def compile_std(work: Path, crates: list[str], items: str):
    src = work / "src"
    with (src / "Lib.antt").open("a") as out:
        out.write("pub mod Probe\n")
    module = src / "Probe.antt"
    uses = "".join(f"from Build.{dep} use value as {dep}\n" for dep in crates)
    module.write_text(
        uses + "from RattleReference.Names.Items use no_item\n"
        "from RattleStage0 use items_of, then_named\n"
        + (ROOT / "compiler/Std.antt").read_text()
        + f"\nabbrev pub value : String\nvalue = probe {items}\n"
    )
    ir = json.loads(evaluate_module(module, "value"))
    link(reference(ir), {}, ROOT / ".build/stdlib.o", "", True)


def translate_library(
    work: Path, imports: str, scopes: list, cache: Path, compiler=False, start=None
):
    src = work / "src"
    cache.mkdir(parents=True, exist_ok=True)
    skipped = []
    module = src / "Batches.antt"
    (src / "Lib.antt").write_text(
        "".join(f"pub mod {name}\n" for name in scopes[-1][0]) + "pub mod Batches\n"
    )
    if not compiler:
        traits = cache / "traits"
        if not traits.exists():
            module.write_text(
                imports + "from Build.Core use value as core\n"
                "abbrev pub value : List (List ℕ × ℕ)\n"
                "value = built_in_traits (items_of (then_named (λ _. no_item) core) core)\n"
            )
            staged = work / traits.name
            staged.write_text(evaluate_module(module, "value"))
            staged.replace(traits)
        start = 0
    for crates, items in scopes:
        uses = "".join(f"from Build.{dep} use value as {dep}\n" for dep in crates)
        header = imports + uses
        if compiler:
            # Named.count starts the crate. The delayed Items index holds its exclusive end.
            named = (src / f"{crates[-1]}.antt").read_text()
            prefix, _, indexes = named.rpartition("; indexes = ")
            first = re.search(r"record \{failures = \[\]; count = (\d+);", prefix)
            limit = re.search(r"; count = (\d+); table = ", indexes)
            if not first or not limit:
                raise ValueError(f"missing item bounds for {crates[-1]}")
            begin, stop = int(first[1]), int(limit[1])
            if start is not None and begin != start:
                raise ValueError(f"noncontiguous compiler package {crates[-1]}")
            start = begin
            cuts = [
                min(i + COMPILER_BATCH_ITEMS, stop)
                for i in range(begin, stop, COMPILER_BATCH_ITEMS)
            ]
        else:
            module.write_text(
                header
                + f"abbrev pub value : List ℕ\nvalue = batch_ends 30000 {items}\n"
            )
            ends = evaluate_module(module, "value")
            if not re.fullmatch(r"(?:\d+\s*∷\s*)+\[\]\s*", ends):
                raise ValueError(f"unexpected batch boundaries: {ends[:100]}")
            cuts = [int(x) for x in re.findall(r"\d+", ends) if int(x) > start]
        if not cuts:
            raise ValueError(f"no items in {crates[-1]}")
        for end in cuts:
            path = cache / f"{crates[-1]}-{start}-{end}.antt"
            if not path.exists():
                module.write_text(
                    header
                    + f"abbrev pub value : Translated\nvalue = translate_batch {items} {start} {end}\n"
                )
                value = evaluate_module(module, "value")
                if not value.startswith("record {failures = [];"):
                    raise ValueError(f"{path.name}: {value[:300]}")
                staged = work / path.name
                staged.write_text(
                    imports
                    + "abbrev pub value : Translated\nvalue = "
                    + re.sub(r" \{s = [^{}]*\}", "", value)
                )
                staged.replace(path)
            if "failures = []; skipped = [];" not in path.read_text():
                skipped.append(path.name)
                print("skipped definitions in", path.name, flush=True)
            print(f"{crates[-1]} MIR {start}..{end} of {cuts[-1]}", flush=True)
            start = end
    if skipped:
        raise ValueError(
            f"inspect skipped definitions in {cache}: {', '.join(skipped)}"
        )
    return start


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--std", action="store_true")
    mode.add_argument("--bodies", action="store_true")
    mode.add_argument(
        "--compiler",
        action="store_true",
        help="translate every compiler crate through the bootstrap entry point",
    )
    args = parser.parse_args()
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

        def parse(module, batch):
            evaluate(module, "Parsed", "parse_pieces [ " + ", ".join(batch) + " ]")

        manifest = ["core library/core/src/lib.rt"]
        if args.std or args.bodies or args.compiler:
            manifest = (
                (ROOT / ".build/bootstrap/bootstrap.crates").read_text().splitlines()
            )
        if args.compiler and manifest[-1].split()[:2] != [
            "bootstrap",
            "compiler/cli/bootstrap/src/main.rt",
        ]:
            raise ValueError("missing bootstrap entry point")
        revision = subprocess.check_output(["git", "-C", RATTLE, "rev-parse", "HEAD"])
        inputs = hashlib.sha256(revision)
        for source in (
            Path(__file__),
            PROJECT,
            PROJECT.parent / "Darwin.antt",
            PROJECT.parent / "darwin.py",
            ROOT / ".local/antt",
        ):
            inputs.update(hashlib.sha256(source.read_bytes()).digest())
        cache = ROOT / ".build/names"
        cache.mkdir(exist_ok=True)
        limits = "(record { max_type_depth = DEFAULT_TYPE_DEPTH })"
        effort = "(record { search_depth = DEFAULT_SEARCH_DEPTH; max_macro_depth = DEFAULT_MACRO_DEPTH })"
        items = f"(no_items {limits} {effort})"
        every = "(λ _. no_item)"
        crates = []
        scopes = []
        sources = []
        for row in manifest:
            name, entry, *deps = row.split()
            base = ROOT / ".build/bootstrap" if entry.startswith("build/") else RATTLE
            root = base / entry
            if not root.is_file():
                raise FileNotFoundError(f"{root} missing, run make bootstrap-inputs")
            batches = list(pieces(root))
            inputs.update(row.encode())
            for batch in batches:
                for piece in batch:
                    inputs.update(hashlib.sha256(piece.encode()).digest())
            sources.append((name, root, deps, inputs.hexdigest()))
            if not args.compiler and name in ("std", "bootstrap"):
                break
        compiler_cache = ROOT / ".build/compiler-bodies" / inputs.hexdigest()
        if args.compiler:
            print("Compiler cache", compiler_cache, flush=True)
        (src / "Lib.antt").touch()
        below = {}
        previous_end = None
        for name, root, deps, digest in sources:
            module = name.capitalize()
            saved = cache / f"{module}-{digest}.antt"
            target = src / f"{module}.antt"
            if saved.exists():
                shutil.copyfile(saved, target)
                with (src / "Lib.antt").open("a") as out:
                    out.write(f"pub mod {module}\n")
                print("Reuse", module, flush=True)
            else:
                batches = list(pieces(root))
                names = [f"Syntax{module}{i}" for i in range(len(batches))]
                with (src / "Lib.antt").open("a") as out:
                    out.writelines(f"pub mod {part}\n" for part in names)

                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(parse, names, batches))
                deps_text = "".join(f'text "{dep}" ∷ ' for dep in deps) + "[]"
                crate = f'{items} (record {{ name = text "{name}"; dependencies = {deps_text}; files = [] }}) (files_of [ {", ".join(names)} ])'
                imported = f"Imported{module}"
                if sum(len(piece) for batch in batches for piece in batch) < 400000:
                    evaluate(module, "Named", f"name_crate {crate} []", names + crates)
                else:
                    evaluate(
                        imported, "Named", f"import_crate {crate} []", names + crates
                    )
                    evaluate(
                        module,
                        "Named",
                        f"finish_crate {items} {imported}",
                        [imported, *crates],
                    )
                staged = work / saved.name
                shutil.copyfile(target, staged)
                staged.replace(saved)
            crates.append(module)
            every = f"(then_named {every} {module})"
            items = f"(items_of {every} {module})"
            if args.compiler:
                below[name] = {module}.union(*(below[dep] for dep in deps))
                if "Std" in crates and module != "Std":
                    visible = tuple(c for c in crates if c in below[name])
                    lookup = "(λ _. no_item)"
                    for dep in visible:
                        lookup = f"(then_named {lookup} {dep})"
                    scope = (visible, f"(items_of {lookup} {module})")
                    previous_end = translate_library(
                        work,
                        imports,
                        [scope],
                        compiler_cache,
                        compiler=True,
                        start=previous_end,
                    )
                (src / "Lib.antt").write_text("".join(f"pub mod {c}\n" for c in crates))
            else:
                scopes.append((tuple(crates), items))
        if args.compiler:
            return
        if args.std or args.bodies:
            if crates != ["Core", "Os", "Access", "Global", "Alloc", "Heap", "Std"]:
                raise ValueError(f"unexpected standard library crates: {crates}")
            if args.bodies:
                translate_library(
                    work, imports, scopes, ROOT / ".build/bodies" / inputs.hexdigest()
                )
            else:
                compile_std(work, crates, items)
        else:
            with (src / "Lib.antt").open("a") as out:
                out.write("pub mod Kernels\n")
            compare(work)


if __name__ == "__main__":
    main()
