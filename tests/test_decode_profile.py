import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from decode_profile import summarize


class ProfileTest(unittest.TestCase):
    def test_compare(self):
        with TemporaryDirectory() as directory:
            a, b = (Path(directory) / name for name in ("a", "b"))
            first = "step\t1\t7\t10\t1\t20\t0\t1\t1\n"
            second = "step\t2\t9\t30\t1\t50\t0\t1\t1\n"
            a.write_text(first + "buffer\t1\n" + second)
            b.write_text(first + second)
            result = summarize([a, b], 2)
            self.assertEqual(result["tokens"], [7, 9])
            self.assertEqual(
                result["runs"][1],
                {
                    "file": "b",
                    "tokens_per_second": 50,
                    "median_ms": 20,
                    "p95_ms": 30,
                    "max_sampled_footprint_bytes": 50,
                },
            )
            b.write_text(first + second.replace("\t9\t", "\t8\t"))
            with self.assertRaisesRegex(ValueError, "token mismatch at step 2"):
                summarize([a, b], 2)
            b.write_text(first)
            with self.assertRaisesRegex(ValueError, "got 1 steps, expected 2"):
                summarize([a, b], 2)


if __name__ == "__main__":
    unittest.main()
