import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from arm64 import assembly, declarations
from specialize import specialize
from stage0 import ROOT, evaluate_module, prepare

# Global allocator declarations in the pinned bootstrap's global crate.
ALLOCATOR = {
    "18155": ("global_allocate", ("usize", "usize")),
    "18156": ("global_deallocate", ("raw", "usize", "usize")),
    "18157": ("global_allocate_zeroed", ("usize", "usize")),
    "18158": ("global_reallocate", ("raw", "usize", "usize", "usize")),
}


def export(work, source, cache):
    content = hashlib.sha256(source.read_bytes()).hexdigest()
    saved = cache / f"{source.stem}-{content}.ir"
    if not saved.exists():
        shutil.copyfile(source, work / "src/Batch.antt")
        result = json.loads(evaluate_module(work / "src/Export.antt", "value"))
        staged = work / saved.name
        staged.write_text(result)
        staged.replace(saved)
    return saved.read_text()


def batches(folder, work, compiler=None):
    manifest = []
    for directory in [folder, compiler] if compiler else [folder]:
        files = list(directory.glob("*.antt"))
        if not files:
            raise ValueError(f"no translated batches in {directory}")
        for path in files:
            crate, start, end = path.stem.split("-")
            manifest.append((int(start), int(end), crate, path))
    prepare(work)
    src = work / "src"
    (src / "Lib.antt").write_text("pub mod Batch\npub mod Export\n")
    module = src / "Export.antt"
    module.write_text("""from Build.Batch use value as batch
from RattleReference.Names.Items use no_items
from RattleReference.Prelude use String
from Scalar use definitions
abbrev pub value : String
value = definitions (no_items (record {max_type_depth = 128})
    (record {search_depth = 128; max_macro_depth = 128})) batch.definitions
""")
    digest = hashlib.sha256(
        module.read_bytes() + (ROOT / "compiler/src/Lib.antt").read_bytes()
    ).hexdigest()
    expected = 0
    for start, end, crate, path in sorted(manifest):
        if start != expected or start >= end:
            raise ValueError(f"noncontiguous batches at {path}")
        expected = end
        print(f"Export {crate} {start}..{end}", flush=True)
        cache = ROOT / ".build/library-ir" / path.parent.name / digest
        cache.mkdir(exist_ok=True, parents=True)
        yield path, export(work, path, cache)


def compile_items(sources, work, output, compiler=None):
    roots = set()
    sections = []
    report = {
        "sources": [],
        "skipped": [],
        "data": [],
        "templates": [],
        "compiled": {},
        "unsupported": {},
    }
    for source, ir in sources:
        report["sources"].append(source.name)
        if "failures = []; skipped = [];" not in source.read_text():
            report["skipped"].append(source.name)
        for section in ir.split("|")[1:]:
            if section.startswith(("static ", "thread ")):
                report["data"].append(section)
            else:
                if compiler and source.parent == compiler and section.startswith("fn "):
                    roots.add(section.split(" ", 2)[1])
                sections.append("|" + section)
    functions, structs, impls = declarations("".join(sections))
    if len(functions) != sum(section.startswith("|fn ") for section in sections):
        raise ValueError("duplicate library function IDs")
    imports = dict(ALLOCATOR.values())
    for fn in functions.values():
        for i, step in enumerate(fn.steps):
            if step[0] not in ("invoke", "apply"):
                continue
            _, dst, target, *args = step
            ident = target.removeprefix("item_")
            if ident in ALLOCATOR:
                fn.steps[i] = ("invoke", dst, ALLOCATOR[ident][0], *args)
            else:
                fn.steps[i] = ("apply", dst, ident, *args)
    units = {}
    type_ids = {}
    for ident, fn in functions.items():
        if compiler and ident not in roots:
            continue
        if fn.arity:
            report["templates"].append(ident)
            continue
        try:
            group = specialize(
                functions, structs, impls, roots=(ident,), type_ids=type_ids
            )
            signatures = {f.name: (f.params, f.result) for f in group}
            for f in group:
                for step in f.steps:
                    if step[0] != "invoke" or step[2] not in imports:
                        continue
                    dst, name = step[1:3]
                    result = "unit"
                    if name != "global_deallocate":
                        shape, _ = f.aggregates.get(int(dst), (None, None))
                        if (
                            shape is None
                            or shape.size != 16
                            or shape.tags != (0, 1)
                            or shape.leaves != [(0, "u64"), (8, "raw")]
                        ):
                            raise ValueError("unexpected allocator result layout")
                        result = f.locals[int(dst)]
                    signatures[name] = imports[name], result
            code = {f.name: assembly(f, signatures) for f in group}
        except ValueError as error:
            report["unsupported"][ident] = str(error)
            continue
        for name, body in code.items():
            if name in units and units[name] != body:
                raise ValueError(f"inconsistent specialization {name}")
            units[name] = body
        report["compiled"][ident] = fn.name
    if not units:
        raise ValueError("no compilable library functions")
    out = work / "library.o"
    subprocess.run(
        ["xcrun", "clang", "-arch", "arm64", "-x", "assembler", "-c", "-", "-o", out],
        input="\n".join(units.values()),
        text=True,
        check=True,
    )
    symbols = subprocess.check_output(
        ["xcrun", "nm", "-gjU", out], text=True
    ).splitlines()
    if sorted(symbols) != sorted("_rattle_" + name for name in units):
        raise ValueError("missing or unexpected library exports")
    report["object_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    summary = work / "library.json"
    summary.write_text(json.dumps(report, indent=2) + "\n")
    out.replace(output / "library.o")
    summary.replace(output / "library.json")
    for key, rows in report.items():
        if key != "object_sha256":
            print(key, len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compiler", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve(strict=True)
    compiler = args.compiler.resolve(strict=True) if args.compiler else None
    output = ROOT / ".build"
    if compiler:
        output = output / "compiler"
        output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / ".build") as tmp:
        work = Path(tmp)
        compile_items(batches(folder, work, compiler), work, output, compiler)


if __name__ == "__main__":
    main()
