import re
import subprocess
import sys
from pathlib import Path

header, binary, prefix = sys.argv[1:]
formal = prefix == "rattle_shim_"
expected = set(re.findall(r"(rattle_(?:facade|shim)_\w+)\(", Path(header).read_text()))
names = subprocess.check_output(["xcrun", "nm", "-gjU", binary], text=True)
linked = {
    name[1:]
    for name in names.splitlines()
    if name.startswith(("_rattle_facade_", "_rattle_shim_"))
}
functions = {name for name in expected if not name.startswith("rattle_facade_drop_")}
if (
    len(expected) != 141
    or len(functions) != 125
    or not all(name.startswith(prefix) for name in functions)
    or not expected.issubset(linked)
    or any(not formal or not name.startswith(prefix) for name in linked - expected)
):
    raise SystemExit(
        f"facade symbol mismatch: {len(expected)} declared, {expected ^ linked}"
    )
print(f"PASS 125 {prefix} functions and 16 destructors linked")
