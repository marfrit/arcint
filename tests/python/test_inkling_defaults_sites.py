"""Patch 0263's device-free source cell: every Inkling switch site reads its default through the
one pure function of that switch.

Inkling 2 Mini's four fused arms - GGML_OPENCL_DEPTH_MIX, GGML_OPENCL_LOOP_CONTROL,
GGML_OPENCL_FA_PORT, GGML_OPENCL_FA_PORT_SPLIT - are each read in more than one place: the model
(src/models/inkling2.cpp), the graph inputs (src/llama-graph.cpp) and the OpenCL backend
(ggml/src/ggml-opencl/ggml-opencl.cpp). 1.8.5 turns all four from opt-in into the production unit's
default: unset reads what the unit's value reads. A default that one site computes inline and
another gets from a function is a default the three sites can disagree on, and the disagreement
would show as a graph the backend refuses - not as a failed test.

So this cell asserts the shape of the code: for every switch, each site of the table above is a
call of that switch's pure function - ggml_depth_mix_switch / ggml_depth_mix_fold_switch,
ggml_loop_control_mode / _min_rows / _small_on / _all_layers, fa_port_switch / fa_port_split_switch -
and no product file outside those three reads a switch name at all. There is exactly one place
where the unset case can be changed, and it is the place the C++ cell (test-inkling-defaults.cpp)
tests.

Red at the 0263 commit for the two FA_PORT items: the three GGML_OPENCL_FA_PORT readers are still
inline "e != nullptr && atoi(e) != 0" parses and the key split's reader still goes through
ggml_cl_port_env_int, so nothing calls fa_port_switch or fa_port_split_switch yet. Green: the
depth-mix and loop-control sites (they already go through the ggml functions), the two WARN texts,
the loop-control site's clamp for an unknown text (in its inline form today, in the pure helper's
form if the implementation extracts one), the model-side scope, the backend's reader counts, and
the test's own reader in test-backend-ops.cpp.

A source check, not a run: the switches decide which graph nodes exist and which kernel is launched,
which needs the card. What text can show without a device is that the model, the graph inputs and
the backend cannot disagree on a default, and that no other served model's graph reads a switch.
What it does not show - that the other models' served graphs are node-for-node unchanged on the
card - is the card's.
"""
import os
import re
import unittest
from pathlib import Path

PROD_DIRS = ("src", "ggml/src", "ggml/include")
PROD_EXT = (".c", ".cpp", ".h", ".hpp")

MODEL = "src/models/inkling2.cpp"
GRAPH = "src/llama-graph.cpp"
OPENCL = "ggml/src/ggml-opencl/ggml-opencl.cpp"

WARN_CHAIN = ('GGML_OPENCL_LOOP_CONTROL=%s is not a value (0, off, 1, f32, f32-t2, f32-prompt, '
              'f32-onewg, bf16, all-layers): the chain is emitted\\n')
WARN_ARM = ('ggml_opencl: GGML_OPENCL_LOOP_CONTROL=%s is not a value (0, off, 1, f32, f32-t2, f32-prompt, '
            'f32-onewg, bf16, all-layers): the arm is off\\n')


def _llama_root():
    raw = os.environ.get("LLAMA_SRC")
    if not raw:
        raise unittest.SkipTest("LLAMA_SRC is unset: the patched llama tree is not available")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / OPENCL).exists():
            return cand
    raise AssertionError("LLAMA_SRC names no llama tree with " + OPENCL)


ROOT = _llama_root()


def product_files(sub=None):
    """Every .c, .cpp and .h under src/, ggml/src/ and ggml/include/, as paths relative to the tree.
    With sub, only that directory (still relative to the tree)."""
    out = []
    for base in ((ROOT / sub,) if sub is not None else tuple(ROOT / d for d in PROD_DIRS)):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in PROD_EXT:
                out.append(p.relative_to(ROOT).as_posix())
    return out


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


def occ(rel, needle):
    return read(rel).count(needle)


class InklingDefaultsSites(unittest.TestCase):

    def assertOffenders(self, bad, what):
        """One message naming every offending file and its counts; no subTest, so the counts are exact."""
        self.assertEqual([], bad, "%s\n%s" % (what, "\n".join(bad)))

    # ---- the two items 0263 asks for: the FA_PORT readers and the split reader ----

    def test_fa_port_sites(self):
        # the QUOTED name, not the getenv form: a reader that reaches the switch through
        # ggml_cl_port_env_int or any other helper is an offender here, not an unseen second parse
        needle = '"GGML_OPENCL_FA_PORT"'
        call = re.compile(r'fa_port_switch\(\s*getenv\(\s*"GGML_OPENCL_FA_PORT"\s*\)\s*\)')
        want = {MODEL: 1, GRAPH: 1, OPENCL: 1}
        bad = []
        for rel in product_files():
            text = read(rel)
            n, inside = text.count(needle), len(call.findall(text))
            w = want.get(rel, 0)
            if n != w or inside != w:
                bad.append("%s: %d occurrences of \"GGML_OPENCL_FA_PORT\", %d of them inside "
                           "fa_port_switch(getenv(\"GGML_OPENCL_FA_PORT\")), want %d and %d" % (rel, n, inside, w, w))
        self.assertOffenders(bad, "each of the three FA_PORT readers must be the expression "
                                  "fa_port_switch(getenv(\"GGML_OPENCL_FA_PORT\")), and no other product file may read the switch")

    def test_fa_port_split_site(self):
        needle = '"GGML_OPENCL_FA_PORT_SPLIT"'
        call = re.compile(r'fa_port_split_switch\(\s*getenv\(\s*"GGML_OPENCL_FA_PORT_SPLIT"\s*\)\s*,\s*'
                          r'ggml_cl_port_env_int\(\s*"GGML_OPENCL_FA_PORT_SPLIT_FORCE"\s*,\s*0\s*\)\s*\)')
        want = {OPENCL: 1}
        bad = []
        for rel in product_files():
            text = read(rel)
            n, inside = text.count(needle), len(call.findall(text))
            w = want.get(rel, 0)
            if n != w or inside != w:
                bad.append("%s: %d occurrences of \"GGML_OPENCL_FA_PORT_SPLIT\", %d of them inside "
                           "fa_port_split_switch(getenv(\"GGML_OPENCL_FA_PORT_SPLIT\"), "
                           "ggml_cl_port_env_int(\"GGML_OPENCL_FA_PORT_SPLIT_FORCE\", 0)), want %d and %d"
                           % (rel, n, inside, w, w))
        self.assertOffenders(bad, "the key split's reader must be the one call of fa_port_split_switch, "
                                  "and no other product file may name the switch")

    def test_split_test_reader(self):
        needle = '"GGML_OPENCL_FA_PORT_SPLIT"'
        call = re.compile(r'fa_port_split_switch\(\s*getenv\(\s*"GGML_OPENCL_FA_PORT_SPLIT"\s*\)\s*,\s*force\s*\)')
        text = read("tests/test-backend-ops.cpp")
        n, inside = text.count(needle), len(call.findall(text))
        self.assertEqual((n, inside), (1, 1),
                         "tests/test-backend-ops.cpp: %d occurrences of \"GGML_OPENCL_FA_PORT_SPLIT\", %d of them "
                         "inside fa_port_split_switch(getenv(\"GGML_OPENCL_FA_PORT_SPLIT\"), force): the test must "
                         "follow the product's one parse instead of repeating it" % (n, inside))

    # ---- the controls: the two switches that already go through their function ----

    def test_depth_mix_sites(self):
        needle = '"GGML_OPENCL_DEPTH_MIX"'
        sw = re.compile(r'ggml_depth_mix_switch\(\s*getenv\(\s*"GGML_OPENCL_DEPTH_MIX"\s*\)\s*\)')
        fold = re.compile(r'ggml_depth_mix_fold_switch\(\s*getenv\(\s*"GGML_OPENCL_DEPTH_MIX"\s*\)\s*\)')
        want = {MODEL: (2, 1, 1), OPENCL: (1, 1, 0)}
        bad = []
        for rel in product_files():
            text = read(rel)
            got = (text.count(needle), len(sw.findall(text)), len(fold.findall(text)))
            w = want.get(rel, (0, 0, 0))
            if got != w or got[0] != got[1] + got[2]:
                bad.append("%s: %d occurrences of \"GGML_OPENCL_DEPTH_MIX\", %d inside "
                           "ggml_depth_mix_switch(...) + %d inside ggml_depth_mix_fold_switch(...), want %s"
                           % (rel, got[0], got[1], got[2], str(w)))
        self.assertOffenders(bad, "the depth mix's three sites must each be a call of its switch's function, "
                                  "and no other product file may read the switch")

    def test_loop_control_sites(self):
        needle = '"GGML_OPENCL_LOOP_CONTROL"'
        mode = re.compile(r'const char \* e = getenv\(\s*"GGML_OPENCL_LOOP_CONTROL"\s*\)\s*;\s*'
                          r'const int m = ggml_loop_control_mode\(e\)')
        mn = re.compile(r'ggml_loop_control_min_rows\(\s*getenv\(\s*"GGML_OPENCL_LOOP_CONTROL"\s*\)\s*\)')
        allayers = re.compile(r'ggml_loop_control_all_layers\(\s*getenv\(\s*"GGML_OPENCL_LOOP_CONTROL"\s*\)\s*\)')
        small = re.compile(r'ggml_loop_control_small_on\(\s*getenv\(\s*"GGML_OPENCL_LOOP_CONTROL"\s*\)\s*\)')
        want = {MODEL: (3, 1, 1, 1, 0), OPENCL: (2, 1, 0, 0, 1)}
        bad = []
        for rel in product_files():
            text = read(rel)
            got = (text.count(needle), len(mode.findall(text)), len(mn.findall(text)),
                   len(allayers.findall(text)), len(small.findall(text)))
            w = want.get(rel, (0, 0, 0, 0, 0))
            if got != w or got[0] != got[1] + got[2] + got[3] + got[4]:
                bad.append("%s: %d occurrences of \"GGML_OPENCL_LOOP_CONTROL\" (mode %d, min_rows %d, "
                           "all_layers %d, small_on %d), want %s" % (rel, got[0], got[1], got[2], got[3], got[4], str(w)))
        self.assertOffenders(bad, "the loop control's five sites must each be a call of the knob's function, the "
                                  "mode read the two-step form, and no other product file may read the switch")

    def test_warn_texts(self):
        bad = []
        for needle, home in ((WARN_CHAIN, MODEL), (WARN_ARM, OPENCL)):
            for rel in product_files():
                n = occ(rel, needle)
                if n != (1 if rel == home else 0):
                    bad.append("%s: %d occurrences of the WARN text ending \"%s\", want %d"
                               % (rel, n, needle[-30:], 1 if rel == home else 0))
        self.assertOffenders(bad, "the two WARN texts must stay exactly as they are, once a process, each in its "
                                  "own file - no new line for the unset case, no lost line for an unknown text")

    def test_unknown_loop_control_text_switches_the_arm_off(self):
        """The site's own step from the parse function's -1 to 0, at both sites.

        ggml_loop_control_mode returns -1 for a text that is not a value ("BF16", "F32", "f32-t3",
        "on", "2", the empty text). Neither site may hand that -1 to the graph or the dispatch: the
        model's step (src/models/inkling2.cpp) and the backend's step
        (ggml/src/ggml-opencl/ggml-opencl.cpp) each read the mode into m, warn once a process and
        return 0, so an unknown text leaves the unfused chain and the arm OFF - never a mode the
        operator did not name. The step is a lambda in a translation unit the device-free cells
        cannot enter (both functions are file-static and read getenv themselves), so what pins it is
        the text: the mode read, the guard, the WARN with its exact text, and the return 0 must stand
        in that order in both files - OR the site must end in the pure helper the brief allows the
        implementation to extract, ggml_loop_control_arm(int mode), which then carries the clamp in
        ggml.c and must be declared in ggml.h. Either form is green; a site that hands -1 on is red
        in both, and the helper's own rows belong to test-inkling-defaults.cpp.
        """
        step = re.compile(r'const int m = ggml_loop_control_mode\(e\);\s*if \(m < 0\) \{\s*'
                          r'(?:LLAMA_LOG_WARN|GGML_LOG_WARN)\([^;]*;\s*return 0;\s*\}\s*return m;')
        warn = {MODEL: 'LLAMA_LOG_WARN("GGML_OPENCL_LOOP_CONTROL=%s is not a value',
                OPENCL: 'GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_LOOP_CONTROL=%s is not a value'}
        helper_in = re.compile(r'return\s+ggml_loop_control_arm\(')
        # the helper, if the sites use it, is defined once in ggml.c and declared once in ggml.h
        gate = read("ggml/src/ggml.c")
        decl = read("ggml/include/ggml.h")
        arm = re.compile(r'int ggml_loop_control_arm\(int mode\)\s*\{[^}]*return mode < 0 \? 0 : mode;')
        bad = []
        used_helper = 0
        for rel in (MODEL, OPENCL):
            text = read(rel)
            n, guarded, via_helper = len(step.findall(text)), text.count(warn[rel]), len(helper_in.findall(text))
            if n == 0 and via_helper == 0:
                bad.append("%s: neither the site's own step (mode read, WARN of the exact text, return 0) "
                           "nor a return ggml_loop_control_arm(...): %d inline step(s), %d helper call(s), "
                           "%d WARN of that text"
                           % (rel, n, via_helper, guarded))
            if n and guarded != 1:
                bad.append("%s: %d inline step(s) but %d WARN of the exact text, want the WARN once"
                           % (rel, n, guarded))
            used_helper += 1 if via_helper else 0
        if used_helper:
            if len(arm.findall(gate)) != 1:
                bad.append("ggml/src/ggml.c: %d definition(s) of ggml_loop_control_arm(int mode) mapping "
                           "mode < 0 to 0, want 1 (the sites call it)" % len(arm.findall(gate)))
            if len(re.findall(r'\bggml_loop_control_arm\s*\(int', decl)) != 1:
                bad.append("ggml/include/ggml.h: %d declaration(s) of ggml_loop_control_arm(int), want 1"
                           % len(re.findall(r'\bggml_loop_control_arm\s*\(int', decl)))
        self.assertOffenders(bad, "an unknown GGML_OPENCL_LOOP_CONTROL text must leave the model's chain and the "
                                  "OpenCL arm off at the site, not hand -1 on: the mode read, the WARN, the return 0 "
                                  "in that order - or the pure helper that carries the clamp")

    # ---- the scope: no other served model reads a switch or emits one of the ops ----

    def test_model_side_is_inkling_only(self):
        read_re = re.compile(r'GGML_OPENCL_(LOOP_CONTROL|DEPTH_MIX|FA_PORT)|ggml_depth_mix_switch|'
                             r'ggml_depth_mix_fold_switch|ggml_loop_control_(mode|min_rows|small_on|all_layers)|'
                             r'fa_port_switch|fa_port_split_switch')
        allowed = {MODEL, GRAPH}
        bad = []
        for rel in product_files("src"):
            if rel in allowed:
                continue
            hits = [i + 1 for i, ln in enumerate(read(rel).splitlines()) if read_re.search(ln)]
            if hits:
                bad.append("%s: %d lines read an Inkling switch or function: %s"
                           % (rel, len(hits), ", ".join(str(h) for h in hits[:8])))
        lines = read(GRAPH).splitlines()
        starts = [i for i, ln in enumerate(lines)
                  if ln.startswith("llm_graph_input_mem_hybrid_iswa_rel * "
                                   "llm_graph_context::build_inp_mem_hybrid_iswa_rel(")]
        self.assertEqual(len(starts), 1, "the graph-input builder is not found exactly once in %s" % GRAPH)
        end = None
        for j in range(starts[0] + 1, len(lines)):
            if lines[j] == "}":
                end = j
                break
        if end is None:
            self.fail("the body of build_inp_mem_hybrid_iswa_rel has no closing brace")
        outside = [i + 1 for i, ln in enumerate(lines) if read_re.search(ln) and not (starts[0] <= i <= end)]
        self.assertEqual([], outside, "%s: %d switch reads outside build_inp_mem_hybrid_iswa_rel (lines %d-%d): %s"
                         % (GRAPH, len(outside), starts[0] + 1, end + 1, ", ".join(str(o) for o in outside)))

        bad_ctor = []
        for rel in product_files("src"):
            text = read(rel)
            n = len(re.findall(r"\bggml_depth_mix\(", text)) + len(re.findall(r"\bggml_loop_control\(", text))
            if n and rel != MODEL:
                bad_ctor.append("%s: %d calls of ggml_depth_mix( / ggml_loop_control(" % (rel, n))
        self.assertEqual([], bad_ctor, "only the Inkling model emits the two ops: " + "; ".join(bad_ctor))

        bad_fn = []
        want_fn = {"src/llama-graph.h", GRAPH, MODEL}
        for rel in product_files("src"):
            n = occ(rel, "build_inp_mem_hybrid_iswa_rel(")
            if (n > 0) != (rel in want_fn):
                bad_fn.append("%s: %d occurrences of build_inp_mem_hybrid_iswa_rel(, expected only in %s"
                              % (rel, n, ", ".join(sorted(want_fn))))
        self.assertOffenders(bad_fn, "the graph inputs that carry the port's sources are built only for Inkling's graph")

        self.assertOffenders(bad, "no other model's file may read an Inkling switch or function")

    def test_backend_reader_counts(self):
        want = {"ggml_cl_port_on()": 3, "ggml_cl_port_split_on()": 3, "ggml_cl_depth_mix_on()": 3,
                "ggml_cl_loop_control_mode()": 6, "ggml_cl_loop_control_small_on()": 4}
        text = read(OPENCL)
        bad = []
        for name, w in want.items():
            n = text.count(name)
            if n != w:
                bad.append("%s: %d occurrences of %s, want %d" % (OPENCL, n, name, w))
        self.assertOffenders(bad, "the backend's readers must not multiply: a new call site of one of them "
                                  "needs a new row here")
        missed = []
        for i, ln in enumerate(text.splitlines()):
            if "ggml_cl_port_on()" in ln and ln.strip() != "static bool ggml_cl_port_on() {":
                if "&& fa_port_carries(" not in ln:
                    missed.append("%s:%d: %s" % (OPENCL, i + 1, ln.strip()))
        self.assertEqual([], missed, "the port may only act on a call that carries the sources Inkling's graph "
                                     "attaches; every use of ggml_cl_port_on() must read && fa_port_carries(): "
                                     + "; ".join(missed))


if __name__ == "__main__":
    unittest.main()
