"""Patch 0284: T-V, the dev gate that reads the catalogue with both validators.

The trace's fusion catalogue is a new field in a version the analyzer has never seen: a 1.0 reader must tolerate
it and a 1.1 reader must use it. Only the binaries say what either of them does, so this is a dev gate run by
command, not a ctest - and it is the only cell of this branch that names the reader at all.

  * the 1.1 reader accepts the file the catalogue is written into, warns about nothing but the device the trace
    does not have, and counts the records the driver made (test_v11_reader_accepts_the_catalogue);
  * the 1.0 reader accepts the same file with its version warning on top (test_v10_reader_ignores_it).

Run: ARCINT_GGML_FTRACE=<build>/bin/test-ggml-ftrace FUSIONATOR_BIN=<the 1.1 reader> \
     FUSIONATOR_BIN_V10=<the 1.0 reader> python3 -I -B tests/python/test_ftrace_fusions_validate.py
A binary that is not named is a failure, never a skip. At this commit both names carry the 1.0 reader, and the
stub writes no catalogue at all: red until the writer keeps one (0285).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_ftrace_writer_run as W  # noqa: E402  (the module: the knob names, never its TestCase)

BIN = "ARCINT_GGML_FTRACE"
V11 = "FUSIONATOR_BIN"
V10 = "FUSIONATOR_BIN_V10"

FINDING = re.compile(r":\d+: ([WE]\d{3}) ")


def run_driver(binary, trace):
    """Arm FU: TRACE, STEPS 1, SKIP 0, --sequence-fusions, in an empty cwd."""
    d = tempfile.mkdtemp(prefix="ftrace-v-")
    try:
        p = subprocess.run([binary, "--sequence-fusions"],
                           env={"PATH": os.environ.get("PATH", ""), "GGML_NO_BACKTRACE": "1",
                                W.K_TRACE: trace, W.K_STEPS: "1", W.K_SKIP: "0"},
                           cwd=d, capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout, p.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


def validate(binary, trace):
    p = subprocess.run([binary, "validate", trace], capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="ftrace-vd-")
        cls.trace = os.path.join(cls.tmp, "f.ftrace.jsonl")
        cls.bin = os.environ.get(BIN) or ""
        cls.new = os.environ.get(V11) or ""
        cls.old = os.environ.get(V10) or ""
        cls.lines = None
        if cls.bin and os.path.exists(cls.bin):
            run_driver(cls.bin, cls.trace)
            if os.path.exists(cls.trace):
                with open(cls.trace, "r", encoding="utf-8") as f:
                    cls.lines = [l for l in f.read().split("\n") if l.strip()]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def ready(self, which):
        for name, var in ((self.bin, BIN), (self.new if which == "new" else self.old,
                                            V11 if which == "new" else V10)):
            if not name or not os.path.exists(name):
                self.fail("%s names no binary (%r)" % (var, name))
        if self.lines is None:
            self.fail("arm FU wrote no trace file")
        return self.lines

    def header(self):
        return self.lines[0]

    # ---------------------------------------------------------------- V1

    def test_v11_reader_accepts_the_catalogue(self):
        lines = self.ready("new")
        problems = []
        head = lines[0]
        if '"version":"1.1"' not in head:
            problems.append("line 1 does not say 1.1: %s" % head[:80])
        if '"fusion_catalogue":' not in head:
            problems.append("line 1 has no fusion_catalogue key")
        rc, out, err = validate(self.new, self.trace)
        last = out.strip().split("\n")[-1] if out.strip() else ""
        if rc != 0:
            problems.append("validate rc %d (stderr: %r)" % (rc, err[:200]))
        if last != "OK 13 records, 2 phases, 2 steps, 1 warnings":
            problems.append("last stdout line %r, expected the 13 records, 2 phases, 2 steps and the one "
                            "warning of a structure-only trace" % last)
        findings = [l for l in err.split("\n") if FINDING.search(l)]
        if len(findings) != 1 or " W003 " not in findings[0]:
            problems.append("findings %r, expected exactly one line with W003" % findings)
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- V2

    def test_v10_reader_ignores_it(self):
        lines = self.ready("old")
        problems = []
        head = lines[0]
        if '"version":"1.1"' not in head or '"fusion_catalogue":' not in head:
            problems.append("line 1 is not a catalogue header: %s" % head[:80])
        rc, out, err = validate(self.old, self.trace)
        last = out.strip().split("\n")[-1] if out.strip() else ""
        if rc != 0:
            problems.append("validate rc %d (stderr: %r)" % (rc, err[:200]))
        if last != "OK 13 records, 2 phases, 2 steps, 2 warnings":
            problems.append("last stdout line %r, expected the same file with the version warning added" % last)
        codes = [m.group(1) for m in (FINDING.search(l) for l in err.split("\n")) if m]
        if codes != ["W001", "W003"]:
            problems.append("finding codes %s, expected W001 and W003" % codes)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
