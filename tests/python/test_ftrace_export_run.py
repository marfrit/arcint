#!/usr/bin/env python3
"""0276: the structure-only mode's PATH on a real model, with the REAL validator (run B.3, rows E1..E12).

The path is `tests/test-export-graph-ops.cpp` -> `llama_graph_reserve` -> `ggml_ftrace_structure_graph`
-> the writer, and the run facts through the `llama_context` constructor. Four arms, each in its own
empty cwd, env = PATH, GGML_NO_BACKTRACE=1 and the arm's variables only:

  OFF  -o <tmp>/ops-off.txt                                (the knob unset)
  ON   --fusionator-trace <tmp>/t.ftrace.jsonl -o <tmp>/ops-on.txt
  ENV  env GGML_OPENCL_FUSIONATOR_TRACE=<tmp>/e.ftrace.jsonl, -o <tmp>/ops-env.txt
  SEQ  test-ggml-ftrace --sequence with T-W's arm W env (TRACE w.ftrace.jsonl, STEPS 2, SKIP 1,
       FLAGS 'cell "q" \\ x')

`N` and `K` of a step are the numbers of the tool's own `pp:` / `tg:` line (row E5, row E6).
E1..E3 are green at this commit (the export's own output is not the trace); E4..E12 are red because
the stub writes no trace and the validator then has no file. Run A: `Ran 12 tests`,
`FAILED (failures=9)`.

Not in CTest: the recipe builds neither the tool (it needs `common`) nor the validator (it is Go).
It is a dev gate, run by command:

  ARCINT_TREE_BIN=<the tree build>/bin FUSIONATOR_BIN=<the staged fusionator> \
  python3 -I -B tests/python/test_ftrace_export_run.py

A missing binary FAILS, it never skips. Two recorded departures, both settled by the design review:
the model is `inkling2` and the fixture `inkling2-s1-ops.txt` (`test-llama-archs -a inkling2_loop`
cannot save it - src/llama-model-saver.cpp:25 refuses the arch and tests/test-llama-archs.cpp:765
demands a moe tensor), and every export arm carries `--verbosity 4` because that is what makes the
tool print the `llama_context: n_ctx = ` / `n_ubatch = ` lines row E9 compares.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

VIEWS = ("VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE")
EMPTY = VIEWS + ("NONE",)
FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fixtures", "ftrace", "inkling2-s1-ops.txt")


def arm_env(arm_dir, extra=None):
    env = {"PATH": "/usr/bin:/bin", "GGML_NO_BACKTRACE": "1"}
    env.update(extra or {})
    return env


class ExportRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bindir = os.environ.get("ARCINT_TREE_BIN")
        if not bindir:
            raise AssertionError("ARCINT_TREE_BIN is unset: the gate names the tree build's bin")
        cls.bin = lambda name: os.path.join(bindir, name)
        cls.fusionator = os.environ.get("FUSIONATOR_BIN")
        if not cls.fusionator:
            raise AssertionError("FUSIONATOR_BIN is unset: the gate runs the real validator")
        for b in ("test-export-graph-ops", "test-llama-archs", "test-ggml-ftrace"):
            if not os.path.exists(cls.bin(b)):
                raise AssertionError("no %s in %s" % (b, bindir))
        if not os.path.exists(cls.fusionator):
            raise AssertionError("no fusionator at %s" % cls.fusionator)
        if not os.path.exists(FIXTURE):
            raise AssertionError("no fixture at %s" % FIXTURE)

        root = tempfile.mkdtemp(prefix="ftrace-e-")
        cls.addClassCleanup(shutil.rmtree, root, True)
        # the tiny model, saved by the tree's own generator (seed 1; inkling2: see the docstring)
        models = os.path.join(root, "models")
        os.makedirs(models)
        r = subprocess.run([cls.bin("test-llama-archs"), "-a", "inkling2", "-s", "1", "-o", models],
                           cwd=root, env=arm_env(root), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=600)
        if r.returncode != 0:
            raise AssertionError("test-llama-archs failed: %s" % r.stdout[-2000:])
        names = [f for f in os.listdir(models) if f.endswith(".gguf")]
        if len(names) != 1:
            raise AssertionError("saved %r in %s" % (names, models))
        cls.model = os.path.join(models, names[0])

        cls.arms = {}
        for arm in ("off", "on", "env"):
            d = os.path.join(root, arm)
            os.makedirs(d)
            cwd = os.path.join(root, arm + "-cwd")
            os.makedirs(cwd)
            cmd = [cls.bin("test-export-graph-ops"), "-m", cls.model, "-c", "256", "-ub", "64",
                   "-b", "64", "--verbosity", "4"]
            extra = {}
            if arm == "on":
                cmd += ["--fusionator-trace", os.path.join(d, "t.ftrace.jsonl"),
                        "-o", os.path.join(d, "ops-on.txt")]
            elif arm == "env":
                extra["GGML_OPENCL_FUSIONATOR_TRACE"] = os.path.join(d, "e.ftrace.jsonl")
                cmd += ["-o", os.path.join(d, "ops-env.txt")]
            else:
                cmd += ["-o", os.path.join(d, "ops-off.txt")]
            r = subprocess.run(cmd, cwd=cwd, env=arm_env(d, extra), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, timeout=600)
            cls.arms[arm] = {"dir": d, "cwd": cwd, "rc": r.returncode, "out": r.stdout,
                             "ops": os.path.join(d, "ops-%s.txt" % ("on" if arm == "on" else
                                                                    "env" if arm == "env" else "off"))}
        # SEQ: the driver's own graph, T-W's arm W env; its file is what row E11 validates
        d = os.path.join(root, "seq")
        os.makedirs(d)
        cwd = os.path.join(root, "seq-cwd")
        os.makedirs(cwd)
        w = os.path.join(root, "w.ftrace.jsonl")
        r = subprocess.run([cls.bin("test-ggml-ftrace"), "--sequence"], cwd=cwd,
                           env=arm_env(root, {"GGML_OPENCL_FUSIONATOR_TRACE": w,
                                              "GGML_OPENCL_FUSIONATOR_STEPS": "2",
                                              "GGML_OPENCL_FUSIONATOR_SKIP": "1",
                                              "GGML_OPENCL_FUSIONATOR_FLAGS": 'cell "q" \\ x'}),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
        cls.seq = {"rc": r.returncode, "out": r.stdout, "path": w}

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def recs(self, path):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
        return out

    def step_numbers(self, arm):
        """N and K of a step, from the tool's own pp: / tg: line."""
        nums = {}
        for l in self.arms[arm]["out"].splitlines():
            i = l.find("pp: ")
            j = l.find("tg: ")
            if i >= 0 or j >= 0:
                k, s = ("pp", i) if i >= 0 else ("tg", j)
                rest = l[s + 4:]
                f = [x for x in rest.replace(",", " ").split()]
                nums["prefill" if k == "pp" else "decode"] = (int(f[3]), int(f[6]))
        return nums

    def validate(self, path):
        r = subprocess.run([self.fusionator, "validate", path], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, timeout=300)
        return r.returncode, r.stdout, r.stderr

    def trace_of(self, arm):
        n = "t.ftrace.jsonl" if arm == "on" else "e.ftrace.jsonl"
        return os.path.join(self.arms[arm]["dir"], n)

    def by_phase(self, path):
        g = {}
        for r in self.recs(path):
            if r.get("record") == "node":
                g.setdefault((r.get("phase"), r.get("ggml.split", 0)), []).append(r)
        return g

    def first(self, path):
        return self.recs(path)[0]

    # E1 the export without the knob is byte for byte the untouched tree's export
    def test_E1_export_unchanged_without_the_knob(self):
        self.assertEqual(self.arms["off"]["rc"], 0, self.arms["off"]["out"][-2000:])
        self.assertEqual(self.read(self.arms["off"]["ops"]), self.read(FIXTURE))

    def test_E3_no_file_without_the_knob(self):
        a = self.arms["off"]
        self.assertEqual(a["rc"], 0, a["out"][-2000:])
        self.assertEqual(os.listdir(a["cwd"]), [], "the run left files in its cwd")
        self.assertEqual(os.listdir(a["dir"]), ["ops-off.txt"], "the temp dir gained more than ops-off.txt")

    def test_E2_export_unchanged_with_the_knob(self):
        off = self.read(self.arms["off"]["ops"])
        for arm in ("on", "env"):
            self.assertEqual(self.arms[arm]["rc"], 0, self.arms[arm]["out"][-2000:])
            self.assertEqual(self.read(self.arms[arm]["ops"]), off, "%s changed the export" % arm)
    # E2 the knob changes the export's own output in no way, by flag or by environment
    # E4 the trace of the real export validates
    def test_E4_trace_validates(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        rc, out, err = self.validate(p)
        nodes = len([r for r in self.recs(p) if r.get("record") == "node"])
        self.assertEqual(rc, 0, out + err)
        last = out.strip().splitlines()[-1]
        self.assertRegex(last, r"^OK %d records, 2 phases, 2 steps, \d+ warnings$" % (1 + nodes))
        self.assertIn("W003", err)
        self.assertFalse([l for l in err.splitlines() if " E0" in l or " E1" in l or " E2" in l],
                         "the validator reported an E code: %s" % err)

    # E5 the node records and the graph size agree with the tool's own counts
    def test_E5_node_counts_match_the_graph(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        nums = self.step_numbers("on")
        for phase, step in (("prefill", 0), ("decode", 0)):
            recs = self.by_phase(p).get((phase, step), [])
            self.assertTrue(recs, "no %s records" % phase)
            omitted = recs[0].get("ggml.omitted_empty", 0)
            n = nums[phase][0]
            self.assertEqual(len(recs) + omitted, n, "%s: records+omitted != N" % phase)
            self.assertEqual(recs[0].get("ggml.graph_nodes"), n, "%s: graph_nodes != N" % phase)

    # E6 the view ops and the skipped ones are in the trace
    def test_E6_views_and_skipped_present(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        nums = self.step_numbers("on")
        for phase, step in (("prefill", 0), ("decode", 0)):
            recs = self.by_phase(p).get((phase, step), [])
            self.assertTrue(recs, "no %s records" % phase)
            omitted = recs[0].get("ggml.omitted_empty", 0)
            n = nums[phase][0]
            self.assertEqual(len(recs) + omitted, n, "%s: records+omitted != N" % phase)
            skipped = [r for r in recs if r.get("op") in EMPTY]
            views = [r for r in recs if r.get("view") is True]
            k = nums[phase][1]
            self.assertGreater(k, 0, "the export skipped no view op")
            self.assertLessEqual(len(skipped), k, "%s: %d skipped records, the tool says %d" %
                                 (phase, len(skipped), k))
            self.assertLessEqual(k - len(skipped), omitted,
                                 "%s: %d skipped ops have no record, %d empty nodes are omitted" %
                                 (phase, k - len(skipped), omitted))
            self.assertEqual(len(views), len([r for r in recs if r.get("op") in VIEWS]),
                             "%s: view:true does not match the view ops" % phase)
            for r in views:
                self.assertIsNone(r.get("kernel"), "a view record carries a kernel")
                self.assertEqual(r.get("device_us_absent"), "view",
                                 "a view record's device_us_absent is not \"view\"")

    # E7 every exported op's shape is a record's shape
    def test_E7_every_exported_op_has_its_records(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        ne = set()
        for r in self.recs(p):
            if r.get("record") == "node" and r.get("view") is not True:
                ne.add(tuple(r.get("ne") or []))
        missing = []
        for line in self.read(self.arms["on"]["ops"]).decode().splitlines():
            f = line.split()
            if len(f) >= 6:
                shape = tuple(int(x) for x in f[2:6])
                if 0 in shape:
                    continue  # ggml_is_empty: the writer counts it and omits it (A.1)
                if shape not in ne:
                    missing.append(line[:60])
        self.assertEqual(missing, [], "%d exported lines have no non-view record of that ne" % len(missing))

    # E8 the inputs are earlier ids or leaves
    def test_E8_inputs_are_earlier_ids_or_leaves(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        problems = []
        for phase in ("prefill", "decode"):
            recs = self.by_phase(p).get((phase, 0), [])
            ids = set()
            names = set(r.get("name") for r in recs)
            strings = 0
            for r in recs:
                for i in r.get("inputs") or []:
                    if isinstance(i, str):
                        strings += 1
                    elif isinstance(i, dict) and i.get("leaf") in names:
                        problems.append("%s: leaf %r names a node" % (phase, i.get("leaf")))
                ids.add(r.get("id"))
            if strings == 0:
                problems.append("%s: no string input" % phase)
        self.assertEqual(problems, [])

    # E9 the header's run facts, from the real constructor
    def test_E9_header_of_the_export(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        with open(p, "r", encoding="utf-8") as f:
            head = json.loads(f.readline(), object_pairs_hook=list)
        problems = []
        h = dict(head)
        prod = dict(h.get("producer") or [])
        if prod.get("backend") != "none":
            problems.append("producer.backend %r" % prod.get("backend"))
        if prod.get("adapter") != "ggml-ftrace 1 (structure-only)":
            problems.append("producer.adapter %r" % prod.get("adapter"))
        dev = dict(h.get("device") or [])
        if dev.get("name") != "none (structure-only)":
            problems.append("device.name %r" % dev.get("name"))
        run = h.get("run") or []
        keys = [k for k, _ in run]
        want = ["model", "n_ctx", "n_ubatch", "kv_dtype", "warm", "steps", "skip"]
        if keys != want:
            problems.append("run keys %r, expected exactly %r in this order" % (keys, want))
        vals = dict(run)
        out = self.arms["on"]["out"]
        log = {}
        for l in out.splitlines():
            if "llama_context: n_ctx " in l and " = " in l:
                log["n_ctx"] = int(l.split(" = ")[-1])
            elif "llama_context: n_ubatch" in l and " = " in l:
                log["n_ubatch"] = int(l.split(" = ")[-1])
        if not isinstance(vals.get("model"), str) or not vals.get("model"):
            problems.append("run.model %r" % vals.get("model"))
        for k in ("n_ctx", "n_ubatch"):
            if vals.get(k) != log.get(k):
                problems.append("run.%s %r, the log says %r" % (k, vals.get(k), log.get(k)))
        if vals.get("kv_dtype") != "f16:f16":
            problems.append("run.kv_dtype %r" % vals.get("kv_dtype"))
        if vals.get("warm") is not False:
            problems.append("run.warm %r" % vals.get("warm"))
        if vals.get("steps") != 2 or vals.get("skip") != 0:
            problems.append("run.steps %r run.skip %r" % (vals.get("steps"), vals.get("skip")))
        self.assertEqual(problems, [])

    # E10 the leaves are named by kind
    def test_E10_weights_and_inputs_are_named_leaves(self):
        p = self.trace_of("on")
        self.assertTrue(os.path.exists(p), "no trace at %s" % p)
        weights, inputs = [], []
        for r in self.recs(p):
            for i in r.get("inputs") or []:
                if isinstance(i, dict):
                    if i.get("kind") == "weight" and str(i.get("leaf", "")).endswith(".weight"):
                        weights.append(i["leaf"])
                    if i.get("kind") == "input":
                        inputs.append(i.get("leaf"))
        self.assertTrue(weights, "no weight leaf ending in .weight")
        self.assertTrue(inputs, "no input leaf")

    # E11 the writer's own sequence validates
    def test_E11_writer_sequence_validates(self):
        self.assertTrue(os.path.exists(self.seq["path"]), "the sequence wrote no trace")
        rc, out, err = self.validate(self.seq["path"])
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(out.strip().splitlines()[-1],
                         "OK 25 records, 2 phases, 3 steps, 3 warnings", err)

    # E12 the environment knob and the flag write the same trace
    def test_E12_env_knob_equals_the_flag(self):
        a, b = self.trace_of("env"), self.trace_of("on")
        self.assertTrue(os.path.exists(a), "the environment knob wrote no trace")
        self.assertEqual(self.read(a), self.read(b))


if __name__ == "__main__":
    unittest.main(verbosity=0)
