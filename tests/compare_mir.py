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

    ends = [int(x) for x in re.findall(r"\d+", (linux / "Ends").read_text())]
    cuts = [0, *ends]
    manifest = Path(__file__).resolve().parents[1] / ".build/bootstrap/bootstrap.crates"
    names = [row.split()[0] for row in manifest.read_text().splitlines()]
    if names[-1] != "bootstrap":
        raise ValueError("missing bootstrap entry point")
    split = names.index("std_lemmas")
    required = names[split:] if compiler else names[:split]
    first = boundary("std_lemmas") if compiler else 0
    limit = ends[-1] if compiler else boundary("std_lemmas")
    starts = cuts[cuts.index(first) : cuts.index(limit)]
    batches = []
    for path in folder.glob("*.antt"):
        crate, start, end = path.stem.split("-")
        batches.append((int(start), int(end), crate, path))
    batches.sort()
    expected = first
    remaining = iter(batches)
    for name, next_name in zip(required, [*required[1:], None]):
        stop = boundary(next_name) if next_name else limit
        if stop <= expected:
            raise ValueError(f"invalid reference boundary for {name}")
        while expected < stop:
            batch = next(remaining, None)
            if batch is None:
                raise ValueError(
                    f"incomplete translation at {name}: {expected}/{limit}"
                )
            start, end, crate, path = batch
            if (
                crate != name.capitalize()
                or start != expected
                or not start < end <= stop
            ):
                raise ValueError(f"invalid batch for {name} at {expected}: {path}")
            expected = end
    if next(remaining, None):
        raise ValueError(f"unexpected batches after {required[-1]}")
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
