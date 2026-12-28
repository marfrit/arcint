"""Patch 0276: T-W, the Fusionator trace writer's path through the product functions.

The driver is the `--sequence` mode of test-ggml-ftrace (0276): it builds one real ggml graph, sets the
run facts and walks seven graph calls through the trace's process state. The knob comes from this
test's environment, so the arm is the contract: what the writer must print, in what order, and what
must not exist when the knob is off.

The expected file of arm W is written out as JSON text (25 lines) so the record order, the key order
and the escapes are compared, not a parsed approximation of them. Key order is kept by
`object_pairs_hook=list`; `parse_constant` raises, so NaN / Infinity in a number field is a failure.

The four phases beyond arm W's own two (prefill step 1 with its split, prefill step 2, decode step 1)
are one step each of the same rule: a new step on a new ubatch, the same step while the ubatch
generation holds. `steps` limits the graphs recorded a phase, `skip` the graphs dropped before the
first recording, so the seven calls of the driver give the return pattern arm 1 states.

Method 15 drives a second mode, `--sequence-phases`, whose rows deliberately disagree with the phase names
(4 rows for a verify, 1 for a draft): it is the rule that the step counter belongs to the phase and not to the
ubatch's rows, which the seven calls of arm W cannot show because their rows match their phases.

Run: ARCINT_GGML_FTRACE=<build>/bin/test-ggml-ftrace python3 -I -B tests/python/test_ftrace_writer_run.py
A missing binary is a failure, never a skip. Red until the implementation (0277-0279) exists.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

BIN = "ARCINT_GGML_FTRACE"
K_TRACE = "GGML_OPENCL_FUSIONATOR_TRACE"
K_STEPS = "GGML_OPENCL_FUSIONATOR_STEPS"
K_SKIP = "GGML_OPENCL_FUSIONATOR_SKIP"
K_FLAGS = "GGML_OPENCL_FUSIONATOR_FLAGS"
# 0730 (TQ #493): the SYCL names the neutral writer reads when the OpenCL ones are unset
KS_TRACE = "GGML_SYCL_FUSIONATOR_TRACE"
KS_STEPS = "GGML_SYCL_FUSIONATOR_STEPS"
KS_SKIP = "GGML_SYCL_FUSIONATOR_SKIP"
KS_FLAGS = "GGML_SYCL_FUSIONATOR_FLAGS"

# the header of arm W; %s is the driver's own version text (ggml_version / ggml_commit)
HEADER = r"""{"record":"header","schema":"fusionator-trace","version":"1.0","producer":{"name":"ggml","version":"%s","backend":"none","adapter":"ggml-ftrace 1 (structure-only)"},"device":{"name":"none (structure-only)","bandwidth_gbs":{"value":1,"method":"not measured: a structure-only trace has no device; placeholder 1"},"launch_cost_us":{"value":0,"method":"not measured: a structure-only trace has no device"}},"run":{"model":"tiny test graph","n_ctx":256,"kv_dtype":"f16:f16","flags":"cell \"q\" \\ x","warm":true,"steps":2,"skip":1,"depth_tokens":104}}"""

# prefill step 1, split 0, pos0 104: the six records of the driver's graph (the empty node is omitted)
NODES = [
    r"""{"record":"node","phase":"prefill","step":1,"id":"n0","op":"ADD","dtype":"f32","ne":[8,4,1,1],"nb":[4,32,128,128],"inputs":[{"leaf":"a","kind":"input","dtype":"f32","ne":[8,4,1,1],"nb":[4,32,128,128]},{"leaf":"w","dtype":"f32","ne":[8,4,1,1],"nb":[4,32,128,128]}],"view":false,"inplace":false,"kernel":"unmeasured:ADD","device_us":null,"device_us_absent":"not-measured","name":"sum","ggml.split":0,"ggml.graph_nodes":7,"ggml.omitted_empty":1,"ggml.rows":4,"ggml.pos0":104}""",
    r"""{"record":"node","phase":"prefill","step":1,"id":"n1","op":"RESHAPE","dtype":"f32","ne":[32,1,1,1],"nb":[4,128,128,128],"inputs":["n0"],"view":true,"inplace":false,"view_of":"n0","view_offs":0,"kernel":null,"device_us":null,"device_us_absent":"view","name":"flat"}""",
    r"""{"record":"node","phase":"prefill","step":1,"id":"n2","op":"SCALE","dtype":"f32","ne":[32,1,1,1],"nb":[4,128,128,128],"inputs":["n1"],"view":false,"inplace":false,"kernel":"unmeasured:SCALE","device_us":null,"device_us_absent":"not-measured","name":"scaled"}""",
    r"""{"record":"node","phase":"prefill","step":1,"id":"n3","op":"VIEW","dtype":"f32","ne":[16,1,1,1],"nb":[4,64,64,64],"inputs":["n2"],"view":true,"inplace":false,"view_of":"n2","view_offs":64,"kernel":null,"device_us":null,"device_us_absent":"view","name":"half"}""",
    r"""{"record":"node","phase":"prefill","step":1,"id":"n4","op":"SILU","dtype":"f32","ne":[16,1,1,1],"nb":[4,64,64,64],"inputs":["n3"],"view":false,"inplace":false,"kernel":"unmeasured:SILU","device_us":null,"device_us_absent":"not-measured","name":"act"}""",
    r"""{"record":"node","phase":"prefill","step":1,"id":"n5","op":"CPY","dtype":"f32","ne":[16,1,1,1],"nb":[4,64,64,64],"inputs":["n4",{"leaf":"c","dtype":"f32","ne":[16,1,1,1],"nb":[4,64,64,64]}],"view":false,"inplace":true,"inplace_of":"c","kernel":"unmeasured:CPY","device_us":null,"device_us_absent":"not-measured","name":"out"}""",
]

# the header of arm 13, where the bad counts fall back to the defaults and no flags text is set
HEADER_DEFAULTS = r"""{"model":"tiny test graph","n_ctx":256,"kv_dtype":"f16:f16","warm":false,"steps":2,"skip":0,"depth_tokens":100}"""

INFO = "ggml_ftrace: tracing to %s: %d graphs a phase after %d skipped; timings under this knob are not speed figures"
WARN_EMPTY = "ggml_ftrace: %s is empty: no trace is written" % K_TRACE
WARN_STEPS = "ggml_ftrace: %s=%%s is not a count 1..1000000: 2 is used" % K_STEPS
WARN_SKIP = "ggml_ftrace: %s=%%s is not a count 0..1000000: 0 is used" % K_SKIP
WARN_OPEN = "ggml_ftrace: cannot open %s (%s): no trace is written"


def variant(text, split=0, step=1, phase="prefill", rows=4, pos0=104):
    """One of the four arms of the expected file, from a base record line."""
    t = text
    if phase != "prefill":
        t = t.replace('"phase":"prefill"', '"phase":"%s"' % phase)
    if step != 1:
        t = t.replace('"step":1', '"step":%d' % step)
    if split:
        t = t.replace('"ggml.split":0', '"ggml.split":%d' % split)
    if rows != 4:
        t = t.replace('"ggml.rows":4', '"ggml.rows":%d' % rows)
    if pos0 != 104:
        t = t.replace('"ggml.pos0":104', '"ggml.pos0":%d' % pos0)
    if split:
        for k in range(5, -1, -1):
            t = t.replace('"n%d"' % k, '"n%d"' % (k + 7))
    return t


def expected_file(version):
    """The 25 lines of arm W."""
    out = [HEADER % version]
    out += [variant(l) for l in NODES]
    out += [variant(l, split=1) for l in NODES]
    out += [variant(l, step=2, pos0=108) for l in NODES]
    out += [variant(l, phase="decode", rows=1, pos0=117) for l in NODES]
    return out


def parse(line):
    return json.loads(line, object_pairs_hook=list,
                      parse_constant=lambda c: (_ for _ in ()).throw(AssertionError("not a number: " + c)))


class Writer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin = os.environ.get(BIN) or ""
        cls.tmp = tempfile.mkdtemp(prefix="ftrace-w-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def arm(self, name, vars=None, mode="--sequence"):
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
        m = {}
        for line in p.stdout.split("\n"):
            if line.startswith("ggml ftrace sequence: "):
                head = line[len("ggml ftrace sequence: "):].split(" ")[0].split("=")[0]
                m[head] = line
        r["seq"] = m
        r["version"] = m.get("version", "").split("version ", 1)[-1] if "version" in m else ""
        r["enabled"] = m.get("enabled", "")
        return r

    def w(self):
        """Arm W: TRACE <tmp>/W/w.ftrace.jsonl, STEPS 2, SKIP 1, FLAGS cell "q" \ x."""
        if not hasattr(self, "_w"):
            trace = os.path.join(self.tmp, "W", "w.ftrace.jsonl")
            r = self.arm("W", {K_TRACE: trace, K_STEPS: "2", K_SKIP: "1",
                               K_FLAGS: 'cell "q" \\ x'})
            r["trace"] = trace
            self._w = r
        return self._w

    def file_lines(self, path):
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return f.read().split("\n")

    # ---------------------------------------------------------------- 1

    def test_sequence_line(self):
        r = self.w()
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0 (stderr: %r)" % (r["rc"], r["err"][:200]))
        want = "enabled=1 returns 0 1 1 1 0 0 1"
        got = r["enabled"].split(": ", 1)[-1] if "enabled" in r["seq"] else "<no sequence line>"
        if got != want:
            problems.append("sequence line %r, expected %r" % (got, want))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 2

    def test_info_line_once(self):
        r = self.w()
        want = INFO % (r["trace"], 2, 1)
        self.assertEqual(r["ft"], [want])

    # ---------------------------------------------------------------- 3

    def test_file_shape(self):
        r = self.w()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file %s was not written" % r["trace"], 0], [0])
            return
        problems = []
        if lines and lines[-1] == "":
            lines = lines[:-1]
        if len(lines) != 25:
            problems.append("%d lines, expected 25" % len(lines))
        for i, l in enumerate(lines):
            if not l.strip():
                problems.append("line %d is blank" % (i + 1))
                continue
            try:
                parse(l)
            except Exception as e:
                problems.append("line %d is not strict JSON: %s" % (i + 1, e))
        with open(r["trace"], "rb") as f:
            blob = f.read()
        if blob and not blob.endswith(b"\n"):
            problems.append("the file does not end in a newline")
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 4

    def test_header(self):
        r = self.w()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        want = parse(HEADER % r["version"])
        got = parse(lines[0])
        self.assertEqual(got, want)

    # ---------------------------------------------------------------- 5

    def test_step_sequence(self):
        r = self.w()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        got = []
        for l in lines[1:25]:
            d = dict(parse(l))
            got.append((d["phase"], d["step"]))
        want = [("prefill", 1)] * 12 + [("prefill", 2)] * 6 + [("decode", 1)] * 6
        self.assertEqual(got, want)

    # ---------------------------------------------------------------- 6

    def test_first_graph_records(self):
        r = self.w()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        self.assertEqual([parse(l) for l in lines[1:7]], [parse(l) for l in NODES])

    # ---------------------------------------------------------------- 7

    def test_second_split(self):
        r = self.w()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        want = [variant(l, split=1) for l in NODES]
        self.assertEqual([parse(l) for l in lines[7:13]], [parse(l) for l in want])

    # ---------------------------------------------------------------- 8

    def test_later_steps(self):
        r = self.w()
        lines = self.file_lines(r["trace"])
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        want = ([variant(l, step=2, pos0=108) for l in NODES] +
                [variant(l, phase="decode", rows=1, pos0=117) for l in NODES])
        self.assertEqual([parse(l) for l in lines[13:25]], [parse(l) for l in want])

    # ---------------------------------------------------------------- 9

    def test_no_stray_files(self):
        r = self.w()
        in_cwd = sorted(os.listdir(r["cwd"]))
        in_dir = sorted(x for x in os.listdir(r["dir"]) if x != "cwd")
        self.assertEqual([in_cwd, in_dir], [[], ["w.ftrace.jsonl"]])

    # ---------------------------------------------------------------- 10

    def test_knob_unset_writes_nothing(self):
        r = self.arm("off")
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        if r["enabled"] != "ggml ftrace sequence: enabled=0 returns 0 0 0 0 0 0 0":
            problems.append("sequence line %r" % r["enabled"])
        if sorted(os.listdir(r["cwd"])) != []:
            problems.append("the cwd holds %s" % sorted(os.listdir(r["cwd"])))
        if r["ft"]:
            problems.append("ggml_ftrace lines: %r" % r["ft"])
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 11

    def test_knob_unset_ignores_the_others(self):
        r = self.arm("off2", {K_STEPS: "bogus", K_SKIP: "-1", K_FLAGS: "x"})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        if r["enabled"] != "ggml ftrace sequence: enabled=0 returns 0 0 0 0 0 0 0":
            problems.append("sequence line %r" % r["enabled"])
        if sorted(os.listdir(r["cwd"])) != []:
            problems.append("the cwd holds %s" % sorted(os.listdir(r["cwd"])))
        if r["ft"]:
            problems.append("ggml_ftrace lines: %r" % r["ft"])
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 12

    def test_empty_trace_warns_once(self):
        r = self.arm("empty", {K_TRACE: ""})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        if r["enabled"] != "ggml ftrace sequence: enabled=0 returns 0 0 0 0 0 0 0":
            problems.append("sequence line %r" % r["enabled"])
        if r["ft"] != [WARN_EMPTY]:
            problems.append("ggml_ftrace lines %r, expected exactly the empty-text WARN" % r["ft"])
        if sorted(os.listdir(r["cwd"])) != []:
            problems.append("the cwd holds %s" % sorted(os.listdir(r["cwd"])))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 13

    def test_bad_counts_warn_once_and_take_the_defaults(self):
        trace = os.path.join(self.tmp, "b.ftrace.jsonl")
        r = self.arm("bad", {K_TRACE: trace, K_STEPS: "0", K_SKIP: "x"})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        got = r["enabled"].split(": ", 1)[-1] if "enabled" in r["seq"] else "<none>"
        if got != "enabled=1 returns 1 1 1 0 0 1 1":
            problems.append("sequence line %r" % got)
        want = [WARN_STEPS % "0", WARN_SKIP % "x", INFO % (trace, 2, 0)]
        if r["ft"] != want:
            problems.append("ggml_ftrace lines %r, expected %r" % (r["ft"], want))
        lines = self.file_lines(trace)
        if lines is None:
            problems.append("the trace file was not written")
        else:
            run = dict(parse(lines[0]))["run"]
            if run != parse(HEADER_DEFAULTS):
                problems.append("header run %r, expected %r" % (run, parse(HEADER_DEFAULTS)))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 14

    def test_unwritable_path_warns_once(self):
        trace = os.path.join(self.tmp, "no-such-dir", "u.jsonl")
        r = self.arm("unwritable", {K_TRACE: trace, K_STEPS: "2", K_SKIP: "0"})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        got = r["enabled"].split(": ", 1)[-1] if "enabled" in r["seq"] else "<none>"
        if got != "enabled=1 returns 0 0 0 0 0 0 0":
            problems.append("sequence line %r" % got)
        want = [INFO % (trace, 2, 0), WARN_OPEN % (trace, "No such file or directory")]
        if r["ft"] != want:
            problems.append("ggml_ftrace lines %r, expected %r" % (r["ft"], want))
        if os.path.exists(trace):
            problems.append("the unwritable path was created")
        if sorted(os.listdir(r["cwd"])) != []:
            problems.append("the cwd holds %s" % sorted(os.listdir(r["cwd"])))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 15

    def test_step_counter_is_the_phases_own(self):
        """The step counter is the phase's own, not the ubatch's rows.

        --sequence-phases (test-ggml-ftrace) names every phase itself and pairs the rows to mislead: a prefill
        chunk and a dspark verify over 4 rows, a decode and an mtp draft of 1 row, two graphs per phase, under
        STEPS 2 SKIP 1. A phase's counter starts at its own 0, so each of the four records one graph at its own
        step 1 and the returns are 0 1 for every phase. Rows key nothing: a verify of several rows is a verify
        and a draft of one row is a draft.
        """
        trace = os.path.join(self.tmp, "PH", "ph.ftrace.jsonl")
        r = self.arm("PH", {K_TRACE: trace, K_STEPS: "2", K_SKIP: "1"}, mode="--sequence-phases")
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0 (stderr: %r)" % (r["rc"], r["err"][:200]))
        line = [l for l in r["out"].split("\n") if l.startswith("ggml ftrace phases: ")]
        want = "ggml ftrace phases: enabled=1 returns 0 1 0 1 0 1 0 1"
        if line != [want]:
            problems.append("phases line %r, expected %r" % (line, want))
        lines = self.file_lines(trace)
        if lines is None:
            self.assertEqual(["the trace file was not written"], [])
            return
        steps = {}
        for l in lines[1:]:
            if not l.strip():
                continue
            d = dict(parse(l))
            if d.get("record") == "node":
                steps.setdefault(d["phase"], set()).add(d["step"])
        for ph in ("prefill", "decode", "mtp", "dspark-verify"):
            got = sorted(steps.get(ph) or [])
            if got != [1]:
                problems.append("phase %s records steps %s, expected [1]: the graph of a phase counts in that "
                                "phase's own counter, whose first recorded step under SKIP 1 is 1"
                                % (ph, got))
        if sorted(os.listdir(r["cwd"])) != []:
            problems.append("the cwd holds %s" % sorted(os.listdir(r["cwd"])))
        self.assertEqual(problems, [])

    # ------------------------------------------------- 16 (0730, TQ #493: the SYCL knob names)

    def test_sycl_knob_alone_traces(self):
        """The SYCL names alone drive the writer: a SYCL run sets no OpenCL name."""
        trace = os.path.join(self.tmp, "sycl", "s.ftrace.jsonl")
        r = self.arm("sycl", {KS_TRACE: trace, KS_STEPS: "2", KS_SKIP: "1"})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0 (stderr: %r)" % (r["rc"], r["err"][:200]))
        if r["enabled"] != "ggml ftrace sequence: enabled=1 returns 0 1 1 1 0 0 1":
            problems.append("sequence line %r" % r["enabled"])
        if r["ft"] != [INFO % (trace, 2, 1)]:
            problems.append("ggml_ftrace lines %r, expected the INFO naming the SYCL path" % r["ft"])
        lines = self.file_lines(trace)
        if lines is None:
            problems.append("the trace file was not written")
        else:
            run = dict(dict(parse(lines[0]))["run"])
            if run.get("steps") != 2 or run.get("skip") != 1:
                problems.append("header run %r, expected steps 2 skip 1" % run)
        self.assertEqual(problems, [])

    def test_sycl_knob_warns_name_the_sycl_knob(self):
        """A bad SYCL count warns in the SYCL name: the text names the knob that was read."""
        trace = os.path.join(self.tmp, "syclbad", "s.ftrace.jsonl")
        r = self.arm("syclbad", {KS_TRACE: trace, KS_STEPS: "0", KS_SKIP: "x"})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        want = [WARN_STEPS.replace(K_STEPS, KS_STEPS) % "0",
                WARN_SKIP.replace(K_SKIP, KS_STEPS.replace("_STEPS", "_SKIP")) % "x",
                INFO % (trace, 2, 0)]
        if r["ft"] != want:
            problems.append("ggml_ftrace lines %r, expected %r" % (r["ft"], want))
        lines = self.file_lines(trace)
        if lines is None:
            problems.append("the trace file was not written")
        else:
            run = dict(parse(lines[0]))["run"]
            if run != parse(HEADER_DEFAULTS):
                problems.append("header run %r, expected %r" % (run, parse(HEADER_DEFAULTS)))
        self.assertEqual(problems, [])

    def test_opencl_knob_wins_over_sycl(self):
        """Both names set: the OpenCL one is read and the SYCL file is never created."""
        ocl = os.path.join(self.tmp, "both", "ocl.ftrace.jsonl")
        sycl = os.path.join(self.tmp, "both", "sycl.ftrace.jsonl")
        r = self.arm("both", {K_TRACE: ocl, K_STEPS: "2", K_SKIP: "1",
                              KS_TRACE: sycl, KS_STEPS: "3", KS_SKIP: "0"})
        problems = []
        if r["rc"] != 0:
            problems.append("rc %d, expected 0" % r["rc"])
        if r["ft"] != [INFO % (ocl, 2, 1)]:
            problems.append("ggml_ftrace lines %r, expected the INFO naming the OpenCL path" % r["ft"])
        lines = self.file_lines(ocl)
        if lines is None:
            problems.append("the OpenCL trace file was not written")
        else:
            run = dict(dict(parse(lines[0]))["run"])
            if run.get("steps") != 2 or run.get("skip") != 1:
                problems.append("header run %r: the OpenCL steps/skip won, expected 2/1" % run)
        if os.path.exists(sycl):
            problems.append("the SYCL path was written while the OpenCL name was set")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
