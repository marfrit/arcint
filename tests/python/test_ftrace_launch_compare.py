#!/usr/bin/env python3
"""0276: the launch-count comparison of card row C3 (tests L1..L7).

tools/ftrace_launch_compare.py is pure file logic, so these tests run it on fixtures written here;
they are green at commit (the tool is part of this patch). The card leg runs the same tool on the
shim's counter file (tests/ftrace/cl_launch_count.c) beside the trace of row C3; it compares only
the two files, it does not run the card.

  python3 -I -B tests/python/test_ftrace_launch_compare.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, os.pardir, os.pardir, "tools", "ftrace_launch_compare.py")


def node(**kw):
    rec = {"record": "node", "graph": 1, "id": 1}
    rec.update(kw)
    return rec


class Compare(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, lines):
        p = os.path.join(self.dir.name, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write("".join(l + "\n" for l in lines))
        return p

    def trace(self, recs):
        first = [json.dumps({"schema": "fusionator-trace", "version": 1, "producer": "arcint/0",
                             "record": "header"})]
        return self.write("t.jsonl", first + [json.dumps(r) for r in recs])

    def counts(self, rows, total=None):
        lines = ["# cl_launch_count v1"] + ["%s\t%d" % (n, c) for n, c in rows]
        if total is None:
            total = sum(c for _, c in rows)
        return self.write("c.txt", lines + ["#total\t%d" % total])

    def compare(self, *args):
        r = subprocess.run([sys.executable, "-I", "-B", TOOL] + list(args), capture_output=True,
                           text=True)
        return r.returncode, r.stdout

    # L1 every name equal (a kernel with launches 2, one with the default 1, a view with none)
    def test_L1_equal(self):
        t = self.trace([node(kernel="k1", launches=2), node(kernel="k2"), node(kernel=None)])
        c = self.counts([("k1", 2), ("k2", 1)])
        rc, out = self.compare(t, c)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("\n"), 3)
        self.assertIn("launch compare: 2 names, 0 differ: PASS", out)

    # L2 one count differs -> DIFF, the other name still ok
    def test_L2_one_differs(self):
        t = self.trace([node(kernel="k1", launches=2), node(kernel="k2")])
        c = self.counts([("k1", 3), ("k2", 1)])
        rc, out = self.compare(t, c)
        self.assertEqual(rc, 1, out)
        self.assertIn("k1\tshim=3\ttrace=2\tDIFF", out)
        self.assertIn("k2\tshim=1\ttrace=1\tok", out)
        self.assertIn("launch compare: 2 names, 1 differ: FAIL", out)

    # L3 a shim-only name the coordinator classes outside-graph -> it passes
    def test_L3_outside_graph_passes(self):
        t = self.trace([node(kernel="k1", launches=2), node(kernel="k2")])
        c = self.counts([("convert_q4", 5), ("k1", 2), ("k2", 1)])
        rc, out = self.compare(t, c, "--outside-graph", "convert_q4")
        self.assertEqual(rc, 0, out)
        self.assertIn("convert_q4\tshim=5\ttrace=0\toutside", out)
        self.assertIn("launch compare: 3 names, 0 differ: PASS", out)

    # L4 the same name without --outside-graph -> FAIL, it differs
    def test_L4_outside_name_without_flag(self):
        t = self.trace([node(kernel="k1", launches=2), node(kernel="k2")])
        c = self.counts([("convert_q4", 5), ("k1", 2), ("k2", 1)])
        rc, out = self.compare(t, c)
        self.assertEqual(rc, 1, out)
        self.assertIn("convert_q4\tshim=5\ttrace=0\tDIFF", out)
        self.assertIn("launch compare: 3 names, 1 differ: FAIL", out)

    # L5 an --outside-graph name the trace does count -> FAIL
    def test_L5_outside_name_counted(self):
        t = self.trace([node(kernel="k1", launches=2)])
        c = self.counts([("k1", 2)])
        rc, out = self.compare(t, c, "--outside-graph", "k1")
        self.assertEqual(rc, 1, out)
        self.assertIn("k1\tshim=2\ttrace=2\tDIFF", out)
        self.assertIn("launch compare: 1 names, 1 differ: FAIL", out)

    # L6 ggml.kernels plus a first record's ggml.unattributed_launches
    def test_L6_kernels_and_unattributed(self):
        t = self.trace([node(kernel=None, **{"ggml.unattributed_launches": {"pre": 4}}),
                        node(kernel=None, **{"ggml.kernels": {"a": 2, "b": 1}})])
        c = self.counts([("a", 2), ("b", 1), ("pre", 4)])
        rc, out = self.compare(t, c)
        self.assertEqual(rc, 0, out)
        self.assertIn("launch compare: 3 names, 0 differ: PASS", out)

    # L7 a counter file of #not-started -> rc 2 with its own message
    def test_L7_not_started(self):
        t = self.trace([node(kernel="k1")])
        c = self.write("c.txt", ["# cl_launch_count v1", "#not-started"])
        rc, out = self.compare(t, c)
        self.assertEqual(rc, 2, out)
        self.assertIn("launch compare: the counter never started (the trace file was not opened)",
                      out)


if __name__ == "__main__":
    unittest.main(verbosity=0)
