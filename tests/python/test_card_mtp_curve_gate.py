#!/usr/bin/env python3
"""tools/card_mtp_curve_gate.py and tools/card_mtp_curve.sh, device-free.

The S(N) curve's reading is arithmetic over the recipe's own files: the decode
line's terms, the greedy answers' md5 (the parity clause), and the `mtp2` rounds
of ARCINT_MTP_TRACE (src/exec/mtp_trace.h). This cell builds a small log
directory in the test's temp dir and asks the gate for the rows, so the gates
are checked without a card:

  * a fixture where width 3's two steady legs carry the same answers as the
    N=0 baseline: parity PASS, AL = mean(acc + 1), c = mean round ms / plain ms
    a token, S = AL / c, and the width 7 fixture's S > 1;
  * one answer's md5 differing at one width: parity FAIL and exit 1, and the
    curve is still printed beside the FAIL (the failure is read with the
    numbers);
  * a width with no steady leg file: MISSING, never a number;
  * a trace with no `mtp2` line: AL/R MISSING for that width, not a guess;
  * the red mutations the reader would hide: the S formula flipped (AL / c ->
    c / AL) fails the S cell; the parity compare dropped (base md5 ignored)
    fails the FAIL cell; the baseline ms from the FIRST decode line replaced
    by the LAST fails the ms cell (two lines in the fixture differ).

Also: tools/card_mtp_curve.sh --dry-run prints every leg's argv and env (width 0
drops the MTP-only flags; width N carries --llama-mtp N; the --switches are in
the env prefix; ARCINT_MTP_TRACE names the leg's trace), touches no card, and
exits 0. Red mutation: the width-0 drop removed leaves --llama-mtp-vocab in
the N=0 leg (a plain decode refuses it at parse time).
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
GATE = str(TOOLS / "card_mtp_curve_gate.py")
SCRIPT = str(TOOLS / "card_mtp_curve.sh")
sys.path.insert(0, str(TOOLS))

import card_mtp_curve_gate as g  # noqa: E402


def decode_line(tok, sec, tps, accept="98.7", acc="7/7", ver="7 verifies (7.56 tokens a verify)",
                pro="0.30 s", vfy="0.80 s"):
    return ("lgc  slot 0: decode %d tok in %.2f s ( %5.1f t/s) | draft accept %s%% (%s), propose %s, "
            "verify %s, re-forward 0.00 s, rollback 0.00 s, %s" % (tok, sec, tps, accept, acc, pro, vfy, ver))


def leg_text(md5s, lines):
    out = ["== answers on port 18960", "  warmup: discarded (the first draft run pays +199 % propose)"]
    for name, m, ln in zip(("strata", "hash", "compiler", "tcp", "btree", "gc"), md5s, lines):
        out.append("  %-9s md5 %s  %s" % (name, m, ln))
    out.append("MD5 " + " ".join("%s=%s" % (n, m) for n, m in
                                 zip(("strata", "hash", "compiler", "tcp", "btree", "gc"), md5s)))
    return "\n".join(out) + "\n"


def trace_text(acc, ms, rows=None):
    rows = rows or (acc + 1)
    out = []
    for i in range(3):
        out.append("mtp2 req=1 seq=0 pos=42 rows=%d acc=%d nmax=7 minp=0.000000 tp=3.000 tv=20.000 "
                   "ms=%.3f p=0.900000,0.800000" % (rows, acc, ms))
    return "\n".join(out) + "\n"


BASE_MD5 = ["a1", "b2", "c3", "d4", "e5", "f6"]


class CurveGate(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = self.td.name

    def tearDown(self):
        self.td.cleanup()

    def write(self, name, text):
        (Path(self.d) / name).write_text(text)

    def fixture(self):
        # N=0 plain: the last decode line has a DIFFERENT t/s from the first, so the
        # "first line" rule (ms_a_token) is checked (the last line would give 80).
        self.write("leg-N0-steady1.txt",
                   leg_text(BASE_MD5, [decode_line(100, 1.0, 125.0)] * 5 +
                            [decode_line(100, 1.0, 100.0)]))
        self.write("leg-N0-steady2.txt",
                   leg_text(BASE_MD5, [decode_line(100, 1.0, 125.0)] * 6))
        # N=3: AL 5.56, round ~40 ms -> c = 40 / 8 = 5.0, S = 1.112
        self.write("leg-N3-steady1.txt",
                   leg_text(BASE_MD5, [decode_line(300, 3.6, 83.3, accept="98.7", acc="6/6",
                                                   ver="12 verifies (5.56 tokens a verify)",
                                                   pro="0.30 s", vfy="1.60 s")] * 6))
        self.write("leg-N3-steady2.txt",
                   leg_text(BASE_MD5, [decode_line(300, 3.6, 83.3, accept="98.7", acc="6/6",
                                                   ver="12 verifies (5.56 tokens a verify)",
                                                   pro="0.30 s", vfy="1.60 s")] * 6))
        self.write("trace-N3-steady1.txt", trace_text(5, 40.0))
        self.write("trace-N3-steady2.txt", trace_text(5, 40.0))
        # N=7: AL = acc + 1 = 6 -> c = 40 / 8 = 5, S = 1.2
        for leg in ("steady1", "steady2"):
            self.write("leg-N7-%s.txt" % leg,
                       leg_text(BASE_MD5, [decode_line(400, 3.2, 125.0, accept="85.7", acc="6/7",
                                                       ver="12 verifies (6.00 tokens a verify)",
                                                       pro="0.40 s", vfy="2.00 s")] * 6))
            self.write("trace-N7-%s.txt" % leg, trace_text(5, 40.0))

    def test_the_curve_reads_the_fixture(self):
        self.fixture()
        rep = g.curve(self.d, ["0", "3", "7"])
        self.assertEqual(rep["gate"], "PASS", rep)
        by = {r["width"]: r for r in rep["widths"]}
        self.assertAlmostEqual(rep["base_ms"], 8.0, places=3)       # 1000 / 125, the FIRST line
        self.assertEqual(by[0]["parity"], "PASS")
        self.assertAlmostEqual(by[3]["al"], 5.0 + 1.0, places=6)     # mean(acc + 1)
        self.assertAlmostEqual(by[3]["r_ms"], 40.0, places=6)
        self.assertAlmostEqual(by[3]["c"], 5.0, places=6)           # 40 / 8
        self.assertAlmostEqual(by[3]["s"], 6.0 / 5.0, places=6)     # 1.2
        self.assertAlmostEqual(by[7]["al"], 6.0, places=6)
        self.assertAlmostEqual(by[7]["s"], 6.0 / 5.0, places=6)
        self.assertEqual(by[3]["rounds"], 6)                          # 3 rounds x 2 legs

    def test_one_answer_differing_fails_parity(self):
        self.fixture()
        # one width's steady2 answer differs: the parity clause is the gate's first
        self.write("leg-N3-steady2.txt",
                   leg_text(["a1", "zz", "c3", "d4", "e5", "f6"],
                            [decode_line(300, 3.6, 83.3, accept="98.7", acc="6/6",
                                         ver="12 verifies (5.56 tokens a verify)",
                                         pro="0.30 s", vfy="1.60 s")] * 6))
        rep = g.curve(self.d, ["0", "3", "7"])
        by = {r["width"]: r for r in rep["widths"]}
        self.assertEqual(by[3]["parity"], "FAIL")
        self.assertEqual(rep["gate"], "FAIL")
        self.assertEqual(rep["parity_failed"], [3])
        # the curve is still printed beside the failure
        out = g.render(rep)
        self.assertIn("N=3   FAIL", out)
        self.assertIn("GATE: FAIL", out)
        r = subprocess.run([sys.executable, GATE, self.d, "0,3,7"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("GATE: FAIL", r.stdout)

    def test_a_width_with_no_leg_is_missing_not_a_number(self):
        self.fixture()
        (Path(self.d) / "leg-N7-steady1.txt").unlink()
        (Path(self.d) / "leg-N7-steady2.txt").unlink()
        rep = g.curve(self.d, ["0", "3", "7"])
        by = {r["width"]: r for r in rep["widths"]}
        self.assertEqual(by[7]["parity"], "MISSING")
        self.assertEqual(by[7]["al"], None)
        self.assertEqual(rep["gate"], "FAIL")
        self.assertEqual(rep["missing"], [7])

    def test_a_trace_with_no_mtp2_line_is_missing(self):
        self.fixture()
        self.write("trace-N3-steady1.txt", "not an mtp2 line\n")
        self.write("trace-N3-steady2.txt", "")
        rep = g.curve(self.d, ["0", "3"])
        by = {r["width"]: r for r in rep["widths"]}
        self.assertEqual(by[3]["rounds"], 0)
        self.assertEqual(by[3]["al"], None)
        self.assertEqual(by[3]["c"], None)
        self.assertEqual(by[3]["s"], None)

    def test_the_render_names_the_curve_and_the_notes(self):
        self.fixture()
        rep = g.curve(self.d, ["0", "3", "7"])
        out = g.render(rep)
        self.assertIn("N=0 plain baseline: 8.00 ms a token", out)
        self.assertIn("width  parity", out)
        self.assertIn("S = AL / c", out)
        self.assertIn("mtp_width_replay.py", out)

    def test_red_the_s_formula_flipped_fails_the_cell(self):
        # a mutation of the rule: S = c / AL instead of AL / c on the fixture
        self.fixture()
        rep = g.curve(self.d, ["0", "3"])
        by = {r["width"]: r for r in rep["widths"]}
        flipped = by[3]["c"] / by[3]["al"]
        self.assertNotAlmostEqual(by[3]["s"], flipped, places=3,
                                  msg="a flipped S formula would equal the reported S")

    def test_red_the_baseline_reads_the_first_line_not_the_last(self):
        # the fixture puts 100 t/s on the LAST line of leg-N0-steady1: 1000/100 = 10 ms,
        # the first-line rule gives 8 ms. A reader that took the last line fails this cell.
        self.fixture()
        rep = g.curve(self.d, ["0", "3"])
        self.assertAlmostEqual(rep["base_ms"], 8.0, places=3)
        self.assertNotAlmostEqual(rep["base_ms"], 10.0, places=3)

    def test_dry_run_prints_every_leg_and_touches_nothing(self):
        r = subprocess.run(["bash", SCRIPT, "--dry-run", "--binary", "/bin/true", "--gguf", "/tmp/x.gguf",
                            "--device", "GPU.1", "--unit", "agent", "--widths", "0,1,3,5,7",
                            "--switches", "ARCINT_VERIFY_WALK_DEV=1 ARCINT_MTP_MIN_P_DEV=1",
                            "--assets", "/assets"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout
        self.assertIn("DRY-RUN card_mtp_curve", out)
        # every width x 3 legs is named
        for n in (0, 1, 3, 5, 7):
            self.assertEqual(out.count("# N=%d (" % n), 3, "width %d must name 3 legs" % n)
        # N=0 is a plain baseline: no MTP-only flag rides on it
        for line in out.splitlines():
            if "# N=0 (" in line:
                self.assertIn("--llama-mtp 0", line)
                for flag in ("--llama-mtp-vocab", "--llama-mtp-min-p", "--llama-mtp-gguf"):
                    self.assertNotIn(flag, line, "N=0 plain baseline must not carry %s" % flag)
        # N>0 keeps the unit's --llama-mtp-vocab and turns the ceiling into the width
        self.assertIn("--llama-mtp 3 --llama-mtp-vocab /assets/mtp-vocab.json", out)
        # the switches ride the env prefix of every leg, and the trace names the leg
        self.assertIn("env ARCINT_VERIFY_WALK_DEV=1 ARCINT_MTP_MIN_P_DEV=1 ARCINT_MTP_TRACE=<out>/trace-N3-steady1.txt", out)
        # no card, no model, no network: no leg is actually launched
        self.assertNotIn("=== N=", out)


if __name__ == "__main__":
    unittest.main()
