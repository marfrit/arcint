"""Patch 0274's device-free site cell: the four Inkling switches' text, read through the product's
own reader sites.

Inkling 2 Mini's four fused arms - GGML_OPENCL_DEPTH_MIX, GGML_OPENCL_LOOP_CONTROL,
GGML_OPENCL_FA_PORT, GGML_OPENCL_FA_PORT_SPLIT - are read in more than one place, and today three
different text rules sit behind them: GGML_OPENCL_FA_PORT=on turns the port OFF while
GGML_OPENCL_DEPTH_MIX=on turns the mix on. The decision is one rule for all four: the bool words in
any letter case, a mode word of that switch in any letter case with its 1.8.4 meaning, and any
other text one WARN a switch a process followed by EXACTLY the unset behaviour.

This cell runs the product's parse, not a copy of it. The binary is the patched tree's own
tests/test-llama-archs.cpp in its --switch-cell mode: it builds the tiny inkling2_loop model with no
device, reserves a graph at 1, 2, 9 and 16 rows and prints what the graph carries and what the
model's own lines say. The reader sites reached are src/models/inkling2.cpp's
inkling2_depth_mix_on (:203), inkling2_depth_mix_fold_on (:209), inkling2_loop_control_mode
(:353-354), _min_rows (:365), _all_layers (:369) and the port's model reader (:567), and by the same
process src/llama-graph.cpp's graph-input reader (:4550).

The sites read the environment into function-local statics, so ONE process is ONE text: every case
here is its own process, with only that case's variables in its environment.

Red at the 0274 commit by design: methods 2, 4, 6, 7, 14, 15, 16 and 17 (eight of the seventeen).
What this cell does NOT reach is the OpenCL backend's own readers (ggml-opencl.cpp:13774, :14000,
:22872, :23021-23022, :23094) and the graph inputs' effect on the served graph: those need the card.
"""
import os
import subprocess
import unittest

ROWS = (1, 2, 9, 16)

# section A's WARN text, as a literal a case: the format is
#   ggml: <NAME>=<text> is not a value of this switch (<list>): the unset value is used (<chosen>)
LIST_BOOL = "1, on, true, yes, 0, off, false, no"
LIST_MIX = LIST_BOOL + ", nofold"
LIST_LOOP = LIST_BOOL + ", f32, f32-t2, f32-prompt, f32-onewg, bf16, all-layers"

WARN_FA_PORT_BOGUS = ("ggml: GGML_OPENCL_FA_PORT=bogus is not a value of this switch (%s): "
                      "the unset value is used (on)" % LIST_BOOL)
WARN_DEPTH_MIX_BOGUS = ("ggml: GGML_OPENCL_DEPTH_MIX=bogus is not a value of this switch (%s): "
                        "the unset value is used (on)" % LIST_MIX)
WARN_LOOP_BOGUS = ("ggml: GGML_OPENCL_LOOP_CONTROL=bogus is not a value of this switch (%s): "
                   "the unset value is used (f32)" % LIST_LOOP)
WARN_DEPTH_MIX_2 = ("ggml: GGML_OPENCL_DEPTH_MIX=2 is not a value of this switch (%s): "
                    "the unset value is used (on)" % LIST_MIX)
WARN_LOOP_F32_T3 = ("ggml: GGML_OPENCL_LOOP_CONTROL=f32-t3 is not a value of this switch (%s): "
                    "the unset value is used (f32)" % LIST_LOOP)
WARN_FA_PORT_EMPTY = ("ggml: GGML_OPENCL_FA_PORT= is not a value of this switch (%s): "
                      "the unset value is used (on)" % LIST_BOOL)

MIX = "GGML_OPENCL_DEPTH_MIX"
LOOP = "GGML_OPENCL_LOOP_CONTROL"
PORT = "GGML_OPENCL_FA_PORT"
SPLIT = "GGML_OPENCL_FA_PORT_SPLIT"


def _binary():
    raw = os.environ.get("ARCINT_LLAMA_ARCHS")
    if not raw:
        raise unittest.SkipTest("ARCINT_LLAMA_ARCHS is unset: the patched test-llama-archs is not available")
    return raw


BINARY = _binary()


def run_cell(variables):
    """One process, one text. Returns (cells, warn, lines): cells maps a row count to the five
    numbers the mode prints, warn is the count of the run's unknown-text lines, lines are those
    lines. Only the case's variables are in the environment, plus PATH and GGML_NO_BACKTRACE."""
    env = {"PATH": os.environ.get("PATH", ""), "GGML_NO_BACKTRACE": "1"}
    env.update(variables)
    proc = subprocess.run([BINARY, "-s", "1", "--switch-cell"], env=env,
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise AssertionError("the switch cell exited %d\nstdout:\n%s\nstderr:\n%s"
                             % (proc.returncode, proc.stdout, proc.stderr))
    cells, warn, lines = {}, None, []
    for line in proc.stdout.splitlines():
        if not line.startswith("switch-cell "):
            continue
        body = line[len("switch-cell "):]
        if body.startswith("line: "):
            lines.append(body[len("line: "):])
        elif body.startswith("warn="):
            warn = int(body[len("warn="):])
        elif body.startswith("rows="):
            fields = dict(f.split("=", 1) for f in body.split())
            cells[int(fields["rows"])] = {k: int(v) for k, v in fields.items() if k != "rows"}
    if warn is None or sorted(cells) != sorted(ROWS):
        raise AssertionError("the switch cell printed no complete cell set\nstdout:\n%s" % proc.stdout)
    return cells, warn, lines


def problems(label, run, want_mix=None, want_fold=None, want_lc=(), not_lc=(), want_port=None,
             want_nodes=None, want_warn=0):
    """Every expectation of one run, as the list of what is wrong with it (empty when it is right).

    The shorthands of the brief: MIX = depth_mix > 0 at 16 rows, FOLD = folded > 0 at 16 rows,
    LC(n) = lc_refused == 1 at n rows, PORT = port_refused == 1 at 16 rows and == 0 at 1 and 2 rows
    (the port is a prompt graph's, more than 8 rows)."""
    cells, warn, lines = run
    bad = []
    if want_mix is True and cells[16]["depth_mix"] <= 0:
        bad.append("%s: the mix is off at 16 rows (depth_mix=%d)" % (label, cells[16]["depth_mix"]))
    if want_mix is False:
        for n in ROWS:
            if cells[n]["depth_mix"] != 0:
                bad.append("%s: the mix is on at %d rows (depth_mix=%d)" % (label, n, cells[n]["depth_mix"]))
    if want_fold is True and cells[16]["folded"] <= 0:
        bad.append("%s: the fold is off at 16 rows (folded=%d)" % (label, cells[16]["folded"]))
    if want_fold is False:
        for n in ROWS:
            if cells[n]["folded"] != 0:
                bad.append("%s: the fold is on at %d rows (folded=%d)" % (label, n, cells[n]["folded"]))
    for n in want_lc:
        if cells[n]["lc_refused"] != 1:
            bad.append("%s: the loop arm did not refuse at %d rows" % (label, n))
    for n in not_lc:
        if cells[n]["lc_refused"] != 0:
            bad.append("%s: the loop arm refused at %d rows" % (label, n))
    if want_port is True:
        if cells[16]["port_refused"] != 1:
            bad.append("%s: the port did not refuse at 16 rows" % label)
        for n in (1, 2):
            if cells[n]["port_refused"] != 0:
                bad.append("%s: the port refused at %d rows" % (label, n))
    if want_port is False:
        for n in ROWS:
            if cells[n]["port_refused"] != 0:
                bad.append("%s: the port refused at %d rows" % (label, n))
    if want_nodes is not None:
        for n, positive in sorted(want_nodes.items()):
            got = cells[n]["loop_control"]
            if positive and got <= 0:
                bad.append("%s: no LOOP_CONTROL node at %d rows" % (label, n))
            if not positive and got != 0:
                bad.append("%s: %d LOOP_CONTROL node(s) at %d rows" % (label, got, n))
    if warn != want_warn:
        bad.append("%s: %d unknown-text line(s), want %d: %s" % (label, warn, want_warn, lines))
    return bad


def one_line(label, run, want):
    """The run's one unknown-text line must be exactly this text, once."""
    cells, warn, lines = run
    if warn != 1 or lines != [want]:
        return ["%s: want exactly the line %r once, got %d line(s): %s" % (label, want, warn, lines)]
    return []


class InklingSwitchSitesRun(unittest.TestCase):

    # ---- the unset case: the production unit's value ----

    def test_unset_is_the_default(self):
        run = run_cell({})
        bad = problems("unset", run, want_mix=True, want_fold=True, want_lc=(1, 16), want_port=True,
                       want_nodes={n: False for n in ROWS})
        self.assertEqual(bad, [])

    # ---- GGML_OPENCL_FA_PORT ----

    def test_fa_port_on_words_are_on(self):
        bad = []
        for text in ("1", "on", "true", "yes", "ON"):
            label = "%s=%s" % (PORT, text)
            bad += problems(label, run_cell({PORT: text}), want_port=True)
        self.assertEqual(bad, [])

    def test_fa_port_off_words_are_off(self):
        bad = []
        for text in ("0", "off", "false", "no", "OFF"):
            label = "%s=%s" % (PORT, text)
            bad += problems(label, run_cell({PORT: text}), want_port=False)
        self.assertEqual(bad, [])

    def test_fa_port_bogus_warns_once_and_takes_the_default(self):
        run = run_cell({PORT: "bogus"})
        bad = problems("%s=bogus" % PORT, run, want_port=True, want_warn=1)
        bad += one_line("%s=bogus" % PORT, run, WARN_FA_PORT_BOGUS)
        self.assertEqual(bad, [])

    # ---- GGML_OPENCL_DEPTH_MIX ----

    def test_depth_mix_nofold_keeps_its_meaning(self):
        run = run_cell({MIX: "nofold"})
        bad = problems("%s=nofold" % MIX, run, want_mix=True, want_fold=False)
        self.assertEqual(bad, [])

    def test_depth_mix_bool_words(self):
        bad = []
        for text in ("1", "on", "YES"):
            label = "%s=%s" % (MIX, text)
            bad += problems(label, run_cell({MIX: text}), want_mix=True, want_fold=True)
        for text in ("0", "off", "false", "no", "OFF"):
            label = "%s=%s" % (MIX, text)
            bad += problems(label, run_cell({MIX: text}), want_mix=False, want_fold=False)
        self.assertEqual(bad, [])

    def test_depth_mix_bogus_warns_once_and_is_on(self):
        run = run_cell({MIX: "bogus"})
        bad = problems("%s=bogus" % MIX, run, want_mix=True, want_fold=True, want_warn=1)
        bad += one_line("%s=bogus" % MIX, run, WARN_DEPTH_MIX_BOGUS)
        self.assertEqual(bad, [])

    # ---- GGML_OPENCL_LOOP_CONTROL: every mode word keeps its 1.8.4 meaning ----

    def test_loop_control_f32_keeps_its_meaning(self):
        run = run_cell({LOOP: "f32"})
        bad = problems("%s=f32" % LOOP, run, want_lc=(1, 2, 9), want_nodes={n: False for n in ROWS})
        self.assertEqual(bad, [])

    def test_loop_control_bf16_keeps_its_meaning(self):
        run = run_cell({LOOP: "bf16"})
        bad = problems("%s=bf16" % LOOP, run, want_lc=(9, 16), not_lc=(1, 2))
        self.assertEqual(bad, [])

    def test_loop_control_f32_t2_keeps_its_meaning(self):
        run = run_cell({LOOP: "f32-t2"})
        bad = problems("%s=f32-t2" % LOOP, run, want_lc=(2, 9), not_lc=(1,))
        self.assertEqual(bad, [])

    def test_loop_control_f32_prompt_keeps_its_meaning(self):
        run = run_cell({LOOP: "f32-prompt"})
        bad = problems("%s=f32-prompt" % LOOP, run, want_lc=(9,), not_lc=(1, 2))
        self.assertEqual(bad, [])

    def test_loop_control_f32_onewg_keeps_its_meaning(self):
        run = run_cell({LOOP: "f32-onewg"})
        bad = problems("%s=f32-onewg" % LOOP, run, want_lc=(1,))
        self.assertEqual(bad, [])

    def test_loop_control_all_layers_keeps_its_meaning(self):
        run = run_cell({LOOP: "all-layers"})
        bad = problems("%s=all-layers" % LOOP, run, not_lc=ROWS, want_nodes={1: True, 16: True})
        self.assertEqual(bad, [])

    def test_loop_control_bool_words(self):
        bad = []
        for text in ("1", "on", "TRUE"):
            label = "%s=%s" % (LOOP, text)
            bad += problems(label, run_cell({LOOP: text}), want_lc=(1,))
        for text in ("0", "off", "false", "no", "OFF"):
            label = "%s=%s" % (LOOP, text)
            bad += problems(label, run_cell({LOOP: text}), not_lc=ROWS)
        self.assertEqual(bad, [])

    def test_loop_control_bogus_warns_once_and_runs_f32(self):
        run = run_cell({LOOP: "bogus"})
        bad = problems("%s=bogus" % LOOP, run, want_lc=(1,), want_warn=1)
        bad += one_line("%s=bogus" % LOOP, run, WARN_LOOP_BOGUS)
        self.assertEqual(bad, [])

    # ---- three switches at once: one line each, and every one takes its default ----

    def test_three_unknown_texts_warn_once_each(self):
        run = run_cell({MIX: "2", LOOP: "f32-t3", PORT: ""})
        bad = problems("three unknown texts", run, want_mix=True, want_fold=True, want_lc=(1,),
                       want_port=True, want_warn=3)
        lines = run[2]
        for want in (WARN_DEPTH_MIX_2, WARN_LOOP_F32_T3, WARN_FA_PORT_EMPTY):
            if lines.count(want) != 1:
                bad.append("three unknown texts: the line %r is not there exactly once: %s" % (want, lines))
        self.assertEqual(bad, [])

    # ---- letter case never matters, for the mode words too ----

    def test_mode_words_in_another_letter_case(self):
        bad = []
        bad += problems("%s=NOFOLD" % MIX, run_cell({MIX: "NOFOLD"}), want_mix=True, want_fold=False)
        bad += problems("%s=BF16" % LOOP, run_cell({LOOP: "BF16"}), want_lc=(9,), not_lc=(1, 2))
        bad += problems("%s=All-Layers" % LOOP, run_cell({LOOP: "All-Layers"}), not_lc=ROWS,
                        want_nodes={1: True, 16: True})
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()