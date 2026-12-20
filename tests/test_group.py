import unittest

from group import body
from specialize import Function


class MetalLoops(unittest.TestCase):
    def test_discarded_atomic_result(self):
        fn = Function(
            "count", (), "unit",
            [("invoke", "0", "increment"), ("return", "unit_0")],
            ("u32",),
        )
        calls = {"increment": ("u32", "atomic_fetch_add_explicit(&n,1u,memory_order_relaxed)")}
        self.assertEqual(
            body(fn, [], {"increment": "u32"}, calls),
            "    (void)(atomic_fetch_add_explicit(&n,1u,memory_order_relaxed));",
        )

    def test_counted_loop(self):
        fn = Function(
            "sum",
            (),
            "u32",
            [
                ("set", "0", "u32_0"),
                ("set", "1", "u32_0"),
                ("block",),
                ("loop",),
                ("lt", "2", "v1", "u32_8", "u32"),
                ("if", "v2"),
                ("add32", "0", "v0", "v1", "u32"),
                ("add32", "1", "v1", "u32_1", "u32"),
                ("else",),
                ("exit", "1"),
                ("endif",),
                ("repeat",),
                ("end",),
                ("return", "v0"),
            ],
            ("u32", "u32", "bool"),
        )
        self.assertEqual(
            body(fn, [], {}, result="u32"),
            """    auto v0 = 0u;
    auto v1 = 0u;
    #pragma clang loop unroll(full)
    for (; v1 < 8u; v1 += 1u) {
        v0 = (v0 + v1);
    }
    return v0;""",
        )
        fn.steps.insert(6, ("set", "3", "v2"))
        fn.locals += ("bool",)
        code = body(fn, [], {}, result="u32")
        self.assertIn("auto v2 = (v1 < 8u);", code)
        self.assertIn("auto v3 = v2;", code)


if __name__ == "__main__":
    unittest.main()
