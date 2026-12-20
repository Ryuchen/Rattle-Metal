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


def compare(folder, linux):
    with (linux / "Crate_std_lemmas").open("rb") as f:
        header = f.read(128)
    limit = int(header.split(b"count = ")[1].split(b";")[0])
    ends = [int(x) for x in re.findall(r"\d+", (linux / "Ends").read_text())]
    starts = [0, *ends[: ends.index(limit)]]
    batches = []
    for path in folder.glob("*.antt"):
        crate, start, end = path.stem.split("-")
        batches.append((int(start), int(end), crate, path))
    batches.sort()
    expected = 0
    crates = []
    for start, end, crate, path in batches:
        if start != expected or end <= start:
            raise ValueError(f"noncontiguous batch at {path}")
        if not crates or crates[-1] != crate:
            crates.append(crate)
        expected = end
    if expected != limit or crates != [
        "Core",
        "Os",
        "Access",
        "Global",
        "Alloc",
        "Heap",
        "Std",
    ]:
        raise ValueError(
            f"incomplete standard library: {expected}/{limit} items, {crates}"
        )
    reference = digest(linux / f"Mir{start}" for start in starts)
    actual = digest(row[3] for row in batches)
    for index, name in enumerate(("definitions", "skipped items")):
        if actual[index] != reference[index]:
            raise ValueError(f"Linux and Darwin differ in {name}")
    print(
        f"PASS {limit} items, {actual[2]} MIR definitions, {actual[3]} identical skips"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bodies", type=Path)
    parser.add_argument("linux", type=Path)
    args = parser.parse_args()
    compare(args.bodies, args.linux)
