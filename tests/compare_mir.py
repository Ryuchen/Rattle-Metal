import argparse
import hashlib
import re
from pathlib import Path


def digest(files):
    skipped = hashlib.sha256()
    definitions = hashlib.sha256()
    entries = refused = 0
    for path in files:
        _, marker, body = path.read_bytes().partition(
            b"record {failures = []; skipped = "
        )
        reasons, sep, items = body.rstrip().partition(b"; definitions = ")
        if (
            not marker
            or not sep
            or not reasons.endswith(b"[]")
            or not items.endswith(b"[]}")
        ):
            raise ValueError(f"unexpected translation in {path}")
        skipped.update(reasons[:-2])
        definitions.update(items[:-3])
        refused += len(re.findall(rb"\(\d+, ", reasons))
        entries += items.count(b"RattleReference.Encoding.BuiltIn.of_")
    return definitions.digest(), skipped.digest(), entries, refused


def compare(folder, linux, compiler=False):
    def boundary(crate):
        with (linux / f"Crate_{crate}").open("rb") as f:
            return int(f.read(128).split(b"count = ")[1].split(b";")[0])

    first = boundary("std_lemmas") if compiler else 0
    limit = boundary("types" if compiler else "std_lemmas")
    ends = [int(x) for x in re.findall(r"\d+", (linux / "Ends").read_text())]
    cuts = [0, *ends]
    starts = cuts[cuts.index(first) : cuts.index(limit)]
    batches = []
    for path in folder.glob("*.antt"):
        crate, start, end = path.stem.split("-")
        batches.append((int(start), int(end), crate, path))
    batches.sort()
    expected = first
    crates = []
    for start, end, crate, path in batches:
        if start != expected or end <= start:
            raise ValueError(f"noncontiguous batch at {path}")
        if not crates or crates[-1] != crate:
            crates.append(crate)
        expected = end
    required = (
        [
            "Std_lemmas",
            "Goal_lemmas",
            "Limits",
            "Base",
            "Encoding",
            "Stack",
            "Mir",
            "Memo",
            "Walk",
            "Pool",
            "Parallel",
        ]
        if compiler
        else [
            "Core",
            "Os",
            "Access",
            "Global",
            "Alloc",
            "Heap",
            "Std",
        ]
    )
    if expected != limit or crates != required:
        raise ValueError(f"incomplete translation: {expected}/{limit} items, {crates}")
    reference = digest(linux / f"Mir{start}" for start in starts)
    actual = digest(row[3] for row in batches)
    for index, name in enumerate(("definitions", "skipped items")):
        if actual[index] != reference[index]:
            raise ValueError(f"Linux and Darwin differ in {name}")
    print(
        f"PASS {limit - first} items, {actual[2]} MIR definitions, {actual[3]} identical skips"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bodies", type=Path)
    parser.add_argument("linux", type=Path)
    parser.add_argument("--compiler", action="store_true")
    args = parser.parse_args()
    compare(args.bodies, args.linux, args.compiler)
