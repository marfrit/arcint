#!/usr/bin/env python3
"""Unit tests for tools/audit_q5k_isa.py."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import audit_q5k_isa as aq  # noqa: E402


class TestAuditQ5kIsa(unittest.TestCase):
    def test_kinfo_parsing_and_filter(self) -> None:
        sample = "\n".join([
            "KINFO kernel_mul_mv_q5_K_f32 sg=16 sgcount=8 spill=0 private=0 local_mem=4096 wg_max=1024 wg_pref_mult=16 compile_wg=0,0,0 local=16,8,1 global=16,8,1",
            "KINFO kernel_mul_mm_id_q5_K_f32 sg=16 sgcount=16 spill=1408 private=0 local_mem=8192 wg_max=512 wg_pref_mult=16 compile_wg=0,0,0 local=16,16,1 global=16,16,1",
            "KINFO kernel_mul_mv_q4_K_f32 sg=16 sgcount=8 spill=512 private=0 local_mem=0 wg_max=1024 wg_pref_mult=16 compile_wg=0,0,0 local=16,8,1 global=16,8,1",
        ])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "kinfo.log")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(sample)
            res = aq.audit_paths([p])
            self.assertEqual(len(res), 2)
            self.assertEqual(res[0].flags, [])
            self.assertEqual(res[1].spill_bytes, 1408)
            self.assertEqual(res[1].flags, ["SPILL"])

            res_all = aq.audit_paths([p], pattern_str="all")
            self.assertEqual(len(res_all), 3)

    def test_asm_indirect_grf_loops_and_retry(self) -> None:
        asm = "\n".join([
            "//.kernel kernel_mul_mv_q5_K_q8_1",
            "// numGRF=128",
            "L1:",
            "(W) load.ugm.d32x4.a64 r10:4 [r4] {$0}",
            "mov (1) a0.0 r12.0<0;1,0>:uw",
            "add (8) r20.0<1>:f r[a0.0,0]:f r10.0<8;8,1>:f",
            "jmpi L1",
            "L2:",
            "dpas.8x8 (16) r30.0 r30.0 r40.0 r50.0",
            "goto L2",
            "L3:",
            "load.slm.d32 r1 [r2] {$1}",
            "jmpi L3",
        ])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "OCL_asm_1_q5k.asm")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(asm)
            res = aq.audit_paths([p], max_loops=2)
            self.assertEqual(len(res), 1)
            f = res[0]
            self.assertEqual(f.kernel, "kernel_mul_mv_q5_K_q8_1")
            self.assertEqual(f.num_grf, 128)
            self.assertEqual(f.loops, 3)
            self.assertEqual(f.dpas, 1)
            self.assertEqual(f.load_ugm, 1)
            self.assertEqual(f.load_slm, 1)
            self.assertGreaterEqual(f.indirect_grf, 1)
            self.assertTrue(f.retry_dump)
            self.assertIn("RETRY_ROLLED", f.flags)
            self.assertIn("INDIRECT_GRF", f.flags)
            self.assertIn("ROLLED_LOOP", f.flags)

    def test_zeinfo_spill_detection(self) -> None:
        ze = "\n".join([
            "kernels:",
            "  - name: kernel_mul_mm_q5_K_clean",
            "    execution_env:",
            "      grf_count: 128",
            "  - name: kernel_mul_mm_q5_K_spilled",
            "    execution_env:",
            "      per_thread_memory_buffers:",
            "        - type: scratch",
            "      spill_size: 2048",
        ])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "build.zeinfo")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(ze)
            res = aq.audit_paths([p])
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].kernel, "kernel_mul_mm_q5_K_spilled")
            self.assertEqual(res[0].flags, ["SPILL"])
            self.assertEqual(res[0].spill_bytes, 2)

    def test_strict_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "kinfo.log")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(
                    "KINFO kernel_q5_K_bad sg=16 sgcount=8 spill=64 private=0 local_mem=0 "
                    "wg_max=512 wg_pref_mult=16 compile_wg=0,0,0 local=16,8,1 global=16,8,1\n"
                )
            self.assertEqual(aq.main(["--strict", p]), 1)
            self.assertEqual(aq.main([p]), 0)


if __name__ == "__main__":
    unittest.main()
