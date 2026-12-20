#!/usr/bin/env python3
"""Unit tests for tools/compare_b70_sweeps.py."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import compare_b70_sweeps as cb  # noqa: E402


class TestCompareB70Sweeps(unittest.TestCase):
    def test_markdown_and_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "00-base.log"), "w", encoding="utf-8") as fh:
                fh.write(
                    "| model | pp4096 | 1500.00 ± 5.00 |\n"
                    "| model | tg128 | 90.00 ± 0.50 |\n"
                    "ctx_other: 0 reused / 100 built\n"
                    "KINFO kernel_a sg=16 sgcount=8 spill=0 private=0 local_mem=0\n"
                )
            with open(os.path.join(td, "01-cvt_fuse.log"), "w", encoding="utf-8") as fh:
                fh.write(
                    "| model | pp4096 | 1650.00 ± 3.00 |\n"
                    "| model | tg128 | 92.70 ± 0.40 |\n"
                    "CVT_FUSE_CHECK: 0 differing\n"
                    "ctx_other: 98 reused / 2 built\n"
                    "KINFO kernel_q5_K sg=16 sgcount=8 spill=1408 private=0 local_mem=0\n"
                )
            with open(os.path.join(td, "02-bad.log"), "w", encoding="utf-8") as fh:
                fh.write(
                    "| model | pp4096 | 1400.00 ± 3.00 |\n"
                    "feature device CHECK: 46 mismatches\n"
                )

            arms = cb.load_sweep_dir(td)
            self.assertEqual(len(arms), 3)
            self.assertEqual(arms[1].check_status, "PASS")
            self.assertEqual(arms[1].max_spill, 1408)
            self.assertEqual(arms[1].spill_kernels, 1)
            self.assertEqual(arms[1].reused_built, "98/2")
            self.assertEqual(arms[2].check_status, "FAIL")

            md = cb.render_markdown({td: arms})
            self.assertIn("+10.0%", md)
            self.assertIn("+3.0%", md)
            self.assertIn("1408 (1k)", md)
            self.assertIn("98/2", md)
            self.assertIn("PASS", md)
            self.assertIn("FAIL", md)


if __name__ == "__main__":
    unittest.main()
