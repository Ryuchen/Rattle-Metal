import re
import subprocess
import sys
from pathlib import Path

header, binary = sys.argv[1:]
expected = set(re.findall(r"(rattle_facade_\w+)\(", Path(header).read_text()))
names = subprocess.check_output(["xcrun", "nm", "-gjU", binary], text=True)
linked = {name[1:] for name in names.splitlines() if name.startswith("_rattle_facade_")}
if len(expected) != 141 or expected != linked:
    raise SystemExit(
        f"facade symbol mismatch: {len(expected)} declared, {expected ^ linked}"
    )
print("PASS all AnTT facade functions and destructors linked")
