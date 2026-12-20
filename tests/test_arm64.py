import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from library import compile_items
from packed import Reader, checksum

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


def ident(value):
    return value.to_bytes(8, "little")


def sequence(*items):
    data = b"".join(items)
    return bytes([len(items) + 1]) + len(data).to_bytes(4, "little") + data


def item(ident, name, data):
    return (
        ident.to_bytes(8, "little")
        + bytes([len(name)])
        + name
        + len(data).to_bytes(4, "little")
        + data
    )


class Native(unittest.TestCase):
    def test_packed_array_terms(self):
        reader = Reader(b"\x05" + ident(17) + b"\x06\x02\x03")
        self.assertEqual((reader.term(), reader.term()), ("c17", "a2_3"))
        reader.done()

    def test_library_generic_layouts(self):
        ir = (
            "|type 1 1/1 auto/g0"
            "|fn 2 _102 usize 1//usize;size 0 g0;return v0"
            "|fn 3 _97 usize 0 u32 n1_0//usize;call 0 2_1;return v0"
            "|fn 4 _98 usize 0 u64 n1_0//usize;call 0 2_1;return v0"
            "|fn 5 _103 usize 2 a0_1/unit usize/usize usize;size 2 g2;advance 3 v2 v1;return v3"
            "|fn 6 _99 usize 0 u16 c8192//usize;call 0 5_0_1 unit_0 usize_3;return v0"
            "|fn 7 _100 usize 0 u64 c0 a0_1//usize;align 0 g2;return v0"
            "|static 10 bytes 3 0 255 97"
            "|fn 11 _104 u8 0 u8 c1024 a0_1//ptr ptr u8 g2 ptr g2 ptr ptr usize u8;"
            "static 0 10;further 1 v0 usize_1 u8;load 2 1 u8;fill 3 g2 v2;"
            "alloc 4 g2;store 4 g2 v3;load 5 4 g2;free 4;alloc 6 g2;store 6 g2 v5;"
            "const 8 1;further 7 v6 v8 u8;further 7 v7 isize_18446744073709551615 u8;"
            "load 9 7 u8;free 6;return v9"
            "|impl 8 18446744099479355398 0// 3"
            "|fn 9 _101 usize 0 w8//ptr usize;table 0 0;"
            "dispatch 1 v0 18446744099479355398 0;return v1"
        )
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            work = output / "build"
            work.mkdir()
            batch = work / "Batch.antt"
            batch.write_text("failures = []; skipped = [];")
            compile_items([(batch, ir)], work, output)
            main = work / "main.c"
            main.write_text(
                "#include <stdio.h>\n"
                "extern unsigned char rattle_h(void);\n"
                "extern size_t rattle_a(void), rattle_b(void), rattle_c(void), rattle_d(void), rattle_e(void);\n"
                'int main(void) { printf("%zu %zu %zu %zu %zu", rattle_a(), rattle_b(), rattle_c(), rattle_d(), rattle_e()); return rattle_h() == 255 ? 0 : 1; }'
            )
            exe = work / "check"
            subprocess.run(
                ["xcrun", "clang", main, output / "library.o", "-o", exe], check=True
            )
            self.assertEqual(subprocess.check_output([exe]), b"4 8 16387 8 4")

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

    def test_packed_signed_product(self):
        i64 = bytes.fromhex("0608")
        body = sequence(
            bytes.fromhex("0002020200060800000001"), bytes.fromhex("0d0002")
        )
        function = bytes(2) + sequence(i64, i64) + i64 + sequence(i64) + b"\0" + body
        unit = b"\1" + item(1, b"product", function) + bytes(2)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "product.mir")
            source.write_bytes(HEADER + unit + checksum(unit))
            obj = Path(tmp, "product.o")
            subprocess.run([*DRIVER, "-c", source, "-o", obj], check=True)
            main = Path(tmp, "main.c")
            main.write_text(
                "#include <stdint.h>\n"
                "extern int64_t rattle_product(int64_t, int64_t);\n"
                "int main(int argc, char **argv) {\n"
                "    return rattle_product(INT64_MIN, argc == 1 ? 1 : -1) != INT64_MIN;\n"
                "}\n"
            )
            exe = Path(tmp, "check")
            subprocess.run(["xcrun", "clang", main, obj, "-o", exe], check=True)
            subprocess.run([exe], check=True)
            self.assertEqual(
                subprocess.run([exe, "overflow"], check=False).returncode,
                -signal.SIGTRAP,
            )

    def test_packed_pointer(self):
        # Copy a raw pointer through a non-null local before returning it.
        body = sequence(bytes.fromhex("0001000000"), bytes.fromhex("0d0001"))
        function = (
            bytes(2) + sequence(b"\x04") + b"\x05" + sequence(b"\x05") + b"\0" + body
        )

        # Recover the byte displacement through an exposed address.
        def intrinsic(dst, op, *args):
            return bytes([0, dst, 27, op]) + sequence(*(bytes([0, x]) for x in args))

        body = sequence(
            intrinsic(2, 9, 0, 1),
            intrinsic(3, 13, 2),
            intrinsic(4, 14, 3),
            intrinsic(5, 11, 4),
            intrinsic(6, 12, 0, 5),
            intrinsic(7, 10, 6, 0),
            bytes.fromhex("0d0007"),
        )
        delta = (
            bytes(2)
            + sequence(b"\x04", b"\x03")
            + b"\x03"
            + sequence(b"\x04", b"\x02", b"\x04", b"\x02", b"\x04", b"\x03")
            + b"\0"
            + body
        )
        unit = (
            b"\2" + item(1, b"nonnull", function) + item(2, b"delta", delta) + bytes(2)
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "pointer.mir")
            source.write_bytes(HEADER + unit + checksum(unit))
            obj = Path(tmp, "pointer.o")
            subprocess.run([*DRIVER, "-c", source, "-o", obj], check=True)
            main = Path(tmp, "main.c")
            main.write_text(
                "extern void *rattle_nonnull(void *);\n"
                "extern long rattle_delta(void *, long);\n"
                "int main(int argc, char **argv) {\n"
                "    char data[8];\n"
                "    if (rattle_delta(data + 5, -3) != -3) return 2;\n"
                "    return rattle_nonnull(argc == 1 ? argv : 0) != argv;\n"
                "}\n"
            )
            exe = Path(tmp, "check")
            subprocess.run(["xcrun", "clang", main, obj, "-o", exe], check=True)
            subprocess.run([exe], check=True)
            self.assertEqual(
                subprocess.run([exe, "null"], check=False).returncode, -signal.SIGTRAP
            )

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

    def test_generic_struct(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "pair")
            subprocess.run(
                [
                    *DRIVER,
                    "--entry",
                    "pair_sum",
                    "tests/frontend/pair.rt",
                    "-o",
                    target,
                ],
                check=True,
            )
            self.assertEqual(subprocess.check_output([target, "31", "11"]), b"42\n")
            self.assertEqual(subprocess.check_output([target, "11", "31"]), b"11\n")
            names = subprocess.check_output(
                ["xcrun", "nm", "-gj", target], text=True
            ).splitlines()
            self.assertEqual(
                sorted(name for name in names if name.startswith("_rattle_identity")),
                ["_rattle_identity__u32", "_rattle_identity__usize"],
            )

    def test_packed_struct(self):
        u32 = bytes.fromhex("0602")
        t = bytes.fromhex("0900")
        pair = bytes.fromhex("0901")
        declaration = (
            b"\x00\x01\x00"
            + sequence(sequence(t, t))
            + bytes(3)
            + (1).to_bytes(8, "little")
            + bytes(2)
        )
        identity = (
            b"\x01\x00" + sequence(t) + t + bytes(2) + sequence(bytes.fromhex("0d0000"))
        )
        terms = sequence(
            b"\0" + u32, b"\x04" + (3).to_bytes(8, "little") + sequence(b"\0")
        )
        # Construct Pair<u32>, extract the second field and pass it to identity<u32>.
        body = sequence(
            bytes.fromhex("00020a090100") + sequence(b"\0\0", b"\0\1"),
            bytes.fromhex("00030b00020001"),
            bytes.fromhex("040400")
            + (2).to_bytes(8, "little")
            + sequence(b"\0\0")
            + sequence(b"\0\3"),
            bytes.fromhex("0d0004"),
        )
        main = (
            b"\0"
            + terms
            + sequence(u32, u32)
            + u32
            + sequence(pair, u32, u32)
            + b"\0"
            + body
        )
        unit = (
            b"\2"
            + item(1, b"second", main)
            + item(2, b"identity", identity)
            + b"\1"
            + item(3, b"Pair", declaration)
            + b"\0"
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "second.mir")
            target = Path(tmp, "second")
            source.write_bytes(HEADER + unit + checksum(unit))
            subprocess.run(
                [*DRIVER, "--entry", "second", source, "-o", target], check=True
            )
            self.assertEqual(subprocess.check_output([target, "11", "31"]), b"31\n")

    def test_packed_trait(self):
        u32 = bytes.fromhex("0602")
        score = (
            bytes(2)
            + sequence(u32)
            + u32
            + bytes(2)
            + sequence(bytes.fromhex("0d0000"))
        )
        terms = sequence(b"\x08" + ident(3) + b"\0")
        declaration = b"\1" + ident(4) + bytes(4) + sequence(ident(2) + b"\0")

        def dispatch(trait):
            call = (
                bytes.fromhex("0401010000")
                + ident(trait)
                + bytes(2)
                + sequence(bytes(2))
            )
            body = (
                b"\0"
                + terms
                + sequence(u32)
                + u32
                + sequence(u32)
                + b"\0"
                + sequence(call, bytes.fromhex("0d0001"))
            )
            unit = (
                b"\2"
                + item(1, b"dispatch", body)
                + item(2, b"score", score)
                + b"\1"
                + item(3, b"impl", declaration)
                + b"\0"
            )
            return HEADER + unit + checksum(unit)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "dispatch.mir")
            target = Path(tmp, "dispatch")
            command = [*DRIVER, "--entry", "dispatch", source, "-o", target]
            source.write_bytes(dispatch(4))
            subprocess.run(command, check=True)
            self.assertEqual(subprocess.check_output([target, "31"]), b"31\n")
            source.write_bytes(dispatch(5))
            error = subprocess.run(command, capture_output=True, check=False)
            self.assertNotEqual(error.returncode, 0)
            self.assertIn(b"trait witness mismatch", error.stderr)

    def test_dynamic_method(self):
        u32 = bytes.fromhex("0602")

        def constant(n):
            return b"\1" + u32 + ident(n)

        def method(n):
            return (
                bytes(2)
                + sequence(u32)
                + u32
                + bytes(2)
                + sequence(b"\r" + constant(n))
            )

        def witness(fn):
            return (
                b"\1"
                + ident(6)
                + b"\0"
                + sequence(b"\0" + u32)
                + sequence(b"\0")
                + b"\0"
                + sequence(ident(fn) + b"\0")
            )

        generic = b"\x09\x00"
        apply = (
            b"\2\0"
            + sequence(generic)
            + u32
            + sequence(u32)
            + b"\0"
            + sequence(
                bytes.fromhex("0401010001") + ident(6) + bytes(2) + sequence(bytes(2)),
                bytes.fromhex("0d0001"),
            )
        )
        terms = sequence(b"\x08" + ident(4) + b"\0", b"\x08" + ident(5) + b"\0")
        body = sequence(
            bytes.fromhex("00010217 0602 0000") + constant(1),
            bytes.fromhex("080001")
            + sequence(bytes.fromhex("00021800"))
            + sequence(bytes.fromhex("00021801")),
            bytes.fromhex("04030101 0002") + ident(6) + bytes(2) + sequence(bytes(2)),
            bytes.fromhex("040400")
            + ident(7)
            + sequence(bytes.fromhex("02000200"), bytes.fromhex("010002"))
            + sequence(bytes(2)),
            bytes.fromhex("0005020000060200030004"),
            bytes.fromhex("0d0005"),
        )
        main = (
            b"\0"
            + terms
            + sequence(u32)
            + u32
            + sequence(b"\1", b"\5", u32, u32, u32)
            + b"\0"
            + body
        )
        unit = (
            b"\4"
            + item(7, b"apply", apply)
            + item(1, b"choose", main)
            + item(2, b"left", method(7))
            + item(3, b"right", method(11))
            + b"\2"
            + item(4, b"A", witness(2))
            + item(5, b"B", witness(3))
            + b"\0"
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "choose.mir")
            target = Path(tmp, "choose")
            source.write_bytes(HEADER + unit + checksum(unit))
            subprocess.run(
                [*DRIVER, "--entry", "choose", source, "-o", target], check=True
            )
            self.assertEqual(subprocess.check_output([target, "0"]), b"14\n")
            self.assertEqual(subprocess.check_output([target, "1"]), b"22\n")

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
