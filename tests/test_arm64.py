import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from packed import checksum

# Hand-encoded probe::block_col with the pinned compiler's file and MIR layouts.
HEADER = b"rattle 178810e5606b0129 mir\n" + bytes.fromhex(
    "0a00000000000000 0000 54b1246ffbbd6d1a 80000000 def405dec1872bc5"
)
EXAMPLE = HEADER + bytes.fromhex(
    "01 0100000000000000 10 70726f62653a3a626c6f636b5f636f6c 3e000000"
    "0000 030400000006020602 0602 030400000006020602 00 0422000000"
    "0002020200060200000106020400000000000000 0003020000060200020001 0d0003"
    "0000 4dea399d2c5d60e5"
)
DRIVER = [sys.executable, "-B", "compiler/arm64.py"]


class Native(unittest.TestCase):
    def test_packed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "qsa.mir")
            target = Path(tmp, "qsa")
            source.write_bytes(EXAMPLE)
            command = [*DRIVER, "--entry", "block_col", source, "-o", target]
            subprocess.run(command, check=True)
            self.assertEqual(subprocess.check_output([target, "127", "3"]), b"511\n")
            self.assertEqual(
                subprocess.check_output([target, "1073741823", "3"]), b"4294967295\n"
            )
            self.assertEqual(
                subprocess.run([target, "1073741824", "0"], check=False).returncode,
                -signal.SIGTRAP,
            )
            for arg in ["-1", "4294967296", "3x"]:
                error = subprocess.run(
                    [target, "1", arg], capture_output=True, check=False
                )
                self.assertEqual(error.returncode, 64)
                self.assertEqual(error.stderr, b"invalid u32 at argument 2\n")
            before = target.read_bytes()
            source.write_bytes(EXAMPLE[:-1] + b"\0")
            failed = subprocess.run(command, capture_output=True, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"checksum mismatch", failed.stderr)
            self.assertEqual(target.read_bytes(), before)

    def test_packed_branch(self):
        # min(a, b) assigns v3 on each incoming path before returning it.
        def minimum(other):
            body = bytes.fromhex(
                "00020217 0602 0000 0001080002 0205000000 0003000000" + other + "0d0003"
            )
            function = (
                bytes.fromhex("0000 030400000006020602 0602 0303000000010602 00 04")
                + len(body).to_bytes(4, "little")
                + body
            )
            unit = (
                bytes.fromhex("01 0100000000000000 07")
                + b"minimum"
                + len(function).to_bytes(4, "little")
                + function
                + bytes(2)
            )
            return HEADER + unit + checksum(unit)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "minimum.mir")
            target = Path(tmp, "minimum")
            command = [*DRIVER, "--entry", "minimum", source, "-o", target]
            source.write_bytes(minimum("0205000000 0003000001"))
            subprocess.run(command, check=True)
            for args in [("1", "7"), ("7", "1")]:
                self.assertEqual(subprocess.check_output([target, *args]), b"1\n")
            source.write_bytes(minimum("00"))
            error = subprocess.run(command, capture_output=True, check=False)
            self.assertNotEqual(error.returncode, 0)
            self.assertIn(b"read before assignment: v3", error.stderr)

    def test_darwin(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "probe")
            subprocess.run(
                [
                    *DRIVER,
                    "--entry",
                    "probe",
                    "tests/frontend/darwin.rt",
                    "tests/frontend/qsa.rt",
                    "-o",
                    target,
                ],
                check=True,
            )
            for n, extra in [(0, 0), (3, 15)]:
                result = subprocess.check_output([target, str(n)], text=True)
                self.assertEqual(result, f"{os.sysconf('SC_PAGE_SIZE') + extra}\n")


if __name__ == "__main__":
    unittest.main()
