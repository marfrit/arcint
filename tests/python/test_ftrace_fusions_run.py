"""Patch 0284: T-F, the fusion catalogue's path through the writer.

The driver is `--sequence-fusions` of test-ggml-ftrace: it declares twelve fusions in the order a backend's pass
would (two good ones, a third with a reason, then the ones a writer must refuse - a call with no struct, one with
no name, one with an empty name, a name declared twice, chains absent, chains empty, a state outside the enum, a
downgraded entry with no reason and with an empty one - and a thirteenth after the header is written), then walks
the two graph calls of a run through it and closes. The knob comes from this test's environment, so the arm is the
contract: what the header must say, what the records must not change, and what each rejected call must print.

The expected header is written out as JSON text, key order included: a catalogue that arrives with the right
items in the wrong order, or without the state a call carried, is a different trace. The records of the two graphs
are the ones arm W of test_ftrace_writer_run.py expects, with this arm's step and position: a declared fusion
must not move a node record by one field.

The warning sequence is pinned by what each line names. Which check rejected a call is the rule; the wording of a
WARN line belongs to the writer, so a line is demanded by its prefix, its position and the fusion it refers to -
the two refusals that have no name to refer to (the call with no struct and the one with no name) by the absence
of every name of this run.

Run: ARCINT_GGML_FTRACE=<build>/bin/test-ggml-ftrace python3 -I -B tests/python/test_ftrace_fusions_run.py
A missing binary is a failure, never a skip. Red until the writer keeps a catalogue (0285).
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_ftrace_writer_run import (  # noqa: E402  (the neighbour module: the records, the arms, the parser)
    HEADER, INFO, K_FLAGS, K_SKIP, K_STEPS, K_TRACE, NODES, parse, variant)

BIN = "ARCINT_GGML_FTRACE"

# line 1 of arm FU: the same header as arm W's, at version 1.1, with the three fusions the writer must have kept
# - in call order, each with its state, its reason only where there is one, its switch only where there is one.
# %s is the driver's own version text (ggml_version / ggml_commit).
CAT_HEADER = r"""{"record":"header","schema":"fusionator-trace","version":"1.1","producer":{"name":"ggml","version":"%s","backend":"none","adapter":"ggml-ftrace 1 (structure-only)"},"device":{"name":"none (structure-only)","bandwidth_gbs":{"value":1,"method":"not measured: a structure-only trace has no device; placeholder 1"},"launch_cost_us":{"value":0,"method":"not measured: a structure-only trace has no device"}},"run":{"model":"tiny test graph","n_ctx":256,"kv_dtype":"f16:f16","warm":false,"steps":1,"skip":0,"depth_tokens":100},"fusion_catalogue":[{"name":"rms_norm_mul","chains":[["RMS_NORM","MUL"]],"state":"on","switch":"GGML_OPENCL_DISABLE_FUSION (set: every fusion off)"},{"name":"ssm_conv_add","chains":[["SSM_CONV","ADD"]],"state":"off","reason":"opt-in: GGML_OPENCL_FUSE_CONV_ADD=1 turns it on","switch":"GGML_OPENCL_FUSE_CONV_ADD (default off; 1 turns it on)"},{"name":"ngpt","chains":[["RMS_NORM","SCALE","SUB","MUL","ADD","RMS_NORM","SCALE"]],"state":"downgraded","reason":"path=fallback reason=not-built what=ngpt_slerp"}]}"""

# the ten refusals, in the order of the driver's calls: the fusion a line has to name, None for a call that has
# no name to name (the NULL struct, the entry with no name, the one with an empty name)
REFUSALS = (None, None, "rms_norm_mul", "no_chains", "empty_chains", "bad_state", "no_reason", "empty_reason",
            None, "late")

# every name this run declares, for the lines that must name none of them
CALLED = ("rms_norm_mul", "ssm_conv_add", "ngpt", "no_chains", "empty_chains", "bad_state", "no_reason",
          "empty_reason", "late")


class Fusions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin = os.environ.get(BIN) or ""
        cls.tmp = tempfile.mkdtemp(prefix="ftrace-fu-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def arm(self, name, vars=None, mode="--sequence-fusions"):
        """One run of the driver: a fresh empty cwd under the tree, PATH + GGML_NO_BACKTRACE + the arm."""
        if not self.bin or not os.path.exists(self.bin):
            self.fail("%s names no test binary (%r)" % (BIN, self.bin))
        d = os.path.join(self.tmp, name)
        os.makedirs(os.path.join(d, "cwd"), exist_ok=True)
        env = {"PATH": os.environ.get("PATH", ""), "GGML_NO_BACKTRACE": "1"}
        for k, v in (vars or {}).items():
            env[k] = v
        p = subprocess.run([self.bin, mode], env=env, cwd=os.path.join(d, "cwd"),
                           capture_output=True, text=True, timeout=120)
        r = {"rc": p.returncode, "out": p.stdout, "err": p.stderr, "dir": d,
             "cwd": os.path.join(d, "cwd"),
             "ft": [l for l in p.stderr.split("\n") if "ggml_ftrace:" in l]}
        pre = "ggml ftrace fusions: "
        lines = [l for l in p.stdout.split("\n") if l.startswith(pre)]
        r["enabled"] = next((l for l in lines if "enabled=" in l), "<no fusions line>")
        ver = [l for l in lines if l.startswith(pre + "version ")]
        r["version"] = ver[0][len(pre + "version "):] if ver else ""
        return r

    def fu(self):
        """Arm FU: TRACE <tmp>/FU/f.ftrace.jsonl, STEPS 1, SKIP 0, --sequence-fusions."""
        if not hasattr(self, "_fu"):
            trace = os.path.join(self.tmp, "FU", "f.ftrace.jsonl")
            r = self.arm("FU", {K_TRACE: trace, K_STEPS: "1", K_SKIP: "0"})
            r["trace"] = trace
            self._fu = r
        return self._fu

    def file_lines(self, path):
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return f.read().split("\n")

    # ---------------------------------------------------------------- F1

    def test_fusions_line(self):
        r = self.fu()
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0 (stderr: %r)" % (r["rc"], r["err"][:200]))
        want = "ggml ftrace fusions: enabled=1 returns 1 1"
        if r["enabled"] != want:
            problems.append("fusions line %r, expected %r" % (r["enabled"], want))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- F2

    def test_header_carries_the_catalogue(self):
        r = self.fu()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file %s was not written" % r["trace"]], [])
            return
        got = lines[0]
        self.assertEqual(got, CAT_HEADER % r["version"])

    # ---------------------------------------------------------------- F3

    def test_records_untouched(self):
        r = self.fu()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        problems = []
        if lines and lines[-1] == "":
            lines = lines[:-1]
        if len(lines) != 13:
            problems.append("%d lines, expected 13" % len(lines))
        for i, l in enumerate(lines):
            if not l.strip():
                problems.append("line %d is blank" % (i + 1))
                continue
            try:
                parse(l)
            except Exception as e:
                problems.append("line %d is not strict JSON: %s" % (i + 1, e))
        if problems:
            self.assertEqual(problems, [])
            return
        want = ([variant(l, step=0, pos0=100) for l in NODES] +
                [variant(l, phase="decode", step=0, rows=1, pos0=104) for l in NODES])
        self.assertEqual([parse(l) for l in lines[1:13]], [parse(l) for l in want])

    # ---------------------------------------------------------------- F4

    def test_warn_lines(self):
        r = self.fu()
        problems = []
        want_info = INFO % (r["trace"], 1, 0)
        if r["ft"][:1] != [want_info]:
            problems.append("first ggml_ftrace line %r, expected the INFO line %r" % (r["ft"][:1], want_info))
        got = r["ft"][1:]
        if len(got) != len(REFUSALS):
            problems.append("%d ggml_ftrace lines after INFO, expected %d (one per rejected call): %r"
                            % (len(got), len(REFUSALS), got))
        self.assertEqual(problems, [])
        for i, want in enumerate(REFUSALS):
            if i >= len(got):
                problems.append("refusal %d (%s) has no line" % (i + 1, want or "no name"))
                continue
            line = got[i]
            if not line.startswith("ggml_ftrace: "):
                problems.append("line %d is not a ggml_ftrace line: %r" % (i + 1, line))
            named = [n for n in CALLED if n in line]
            if want is None:
                if named:
                    problems.append("refusal %d names %s, expected a call without a name: %r"
                                    % (i + 1, named[0], line))
            elif want not in named:
                problems.append("refusal %d does not name %s: %r" % (i + 1, want, line))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- F5

    def test_knob_unset_declares_nothing(self):
        r = self.arm("off")
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        if r["enabled"] != "ggml ftrace fusions: enabled=0 returns 0 0":
            problems.append("fusions line %r" % r["enabled"])
        if r["ft"]:
            problems.append("ggml_ftrace lines: %r" % r["ft"])
        if sorted(os.listdir(r["cwd"])) != []:
            problems.append("the cwd holds %s" % sorted(os.listdir(r["cwd"])))
        if sorted(os.listdir(r["dir"])) != ["cwd"]:
            problems.append("the arm's directory holds %s" % sorted(os.listdir(r["dir"])))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- F6

    def test_sequence_mode_stays_1_0(self):
        trace = os.path.join(self.tmp, "W", "w.ftrace.jsonl")
        r = self.arm("W", {K_TRACE: trace, K_STEPS: "2", K_SKIP: "1", K_FLAGS: 'cell "q" \\ x'},
                     mode="--sequence")
        problems = []
        lines = self.file_lines(trace)
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        got = parse(lines[0])
        if got[2][1] != "1.0":
            problems.append("version %r, expected 1.0 (no fusion is declared on this path)" % (got[2][1],))
        if any(k == "fusion_catalogue" for k, _ in got):
            problems.append("the header carries a fusion_catalogue key")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
