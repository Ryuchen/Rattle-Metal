import unittest

from group import body
from programs import dispatch
from specialize import Function


class Dispatch(unittest.TestCase):
    def test_specialized_pipeline(self):
        spec = {"external": True, "arguments": ["dest"]}
        slots = {"bind_input": (("u32",), "unit"), "use_dest": ((), "unit"), "launch": (("u32",) * 6, "unit")}
        fn = Function(
            "score", ("u32",) * 3, "unit",
            [
                ("invoke", "3", "bind_input", "u32_0"),
                ("invoke", "4", "use_dest"),
                ("add32", "5", "v1", "u32_7", "u32"),
                ("div32", "6", "v5", "u32_8", "u32"),
                ("add32", "7", "v0", "u32_7", "u32"),
                ("div32", "8", "v7", "u32_8", "u32"),
                ("invoke", "9", "launch", "v6", "v8", "u32_1", "v2", "u32_1", "u32_1"),
                ("return", "unit_0"),
            ],
            ("u32",) * 3 + ("unit", "unit") + ("u32",) * 4 + ("unit",),
        )
        args = ["rows", "columns", "lanes"]
        lines = dispatch(fn, args, slots, spec)
        self.assertEqual(lines[2], """    step.bindings.push_back(in(0u));
    step.bindings.push_back(dest);
    auto v5 = (columns + 7u);
    auto v6 = (v5 / 8u);
    auto v7 = (rows + 7u);
    auto v8 = (v7 / 8u);
    step.groups={v6,v8,1u}; step.threads={lanes,1u,1u};""")
        with self.assertRaisesRegex(ValueError, "invalid slot"):
            dispatch(fn, args, slots, {"external": True})
        fn.steps[-2] = fn.steps[-2][:-1]
        with self.assertRaisesRegex(ValueError, "three dimensions"):
            dispatch(fn, args, slots, spec)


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
        steps = fn.steps[1:]
        steps[3] = ("lt", "2", "v1", "v0", "u32")
        steps.pop(5)
        steps[-1] = ("return", "v1")
        bounded = Function("count", ("u32",), "u32", steps, fn.locals)
        self.assertNotIn("unroll", body(bounded, ["n"], {}, result="u32"))
        code = body(bounded, ["n"], {}, result="u32", unroll_params={"v0"})
        self.assertIn("#pragma clang loop unroll(full)\n    for (; v1 < n; v1 += 1u)", code)
        fn.steps.insert(6, ("set", "3", "v2"))
        fn.locals += ("bool",)
        code = body(fn, [], {}, result="u32")
        self.assertIn("auto v2 = (v1 < 8u);", code)
        self.assertIn("auto v3 = v2;", code)


if __name__ == "__main__":
    unittest.main()
