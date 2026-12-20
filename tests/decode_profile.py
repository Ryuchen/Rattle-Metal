import argparse
import json
import math
from pathlib import Path
from statistics import median


def read_steps(path: Path, count: int) -> tuple[list[int], list[float], int]:
    tokens = []
    elapsed = []
    peak = 0
    with path.open() as stream:
        for line in stream:
            if line.startswith("buffer\t"):
                continue
            fields = line.rstrip("\n").split("\t")
            if (
                len(fields) != 9
                or fields[0] != "step"
                or int(fields[1]) != len(tokens) + 1
            ):
                raise ValueError(
                    f"{path}: malformed or out-of-order step {len(tokens) + 1}"
                )
            token, ms, size = int(fields[2]), float(fields[3]), int(fields[5])
            if not 0 <= token < 248320 or not math.isfinite(ms) or ms <= 0 or size <= 0:
                raise ValueError(f"{path}: invalid measurement at step {fields[1]}")
            tokens.append(token)
            elapsed.append(ms)
            peak = max(peak, size)
    if len(tokens) != count:
        raise ValueError(f"{path}: got {len(tokens)} steps, expected {count}")
    return tokens, elapsed, peak


def summarize(paths: list[Path], count: int) -> dict:
    if count < 1:
        raise ValueError("step count must be positive")
    reference = None
    runs = []
    for path in paths:
        tokens, ms, peak = read_steps(path, count)
        if reference is None:
            reference = tokens
        for step, (actual, expected) in enumerate(zip(tokens, reference), 1):
            if actual != expected:
                raise ValueError(
                    f"{path}: token mismatch at step {step}, got {actual}, expected {expected}"
                )
        runs.append(
            {
                "file": path.name,
                "tokens_per_second": round(1000 * count / sum(ms), 3),
                "median_ms": round(median(ms), 6),
                "p95_ms": sorted(ms)[math.ceil(count * 0.95) - 1],
                "max_sampled_footprint_bytes": peak,
            }
        )
    return {"tokens": reference, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare Qwen4 profile-decode step records"
    )
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.runs, args.steps), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
