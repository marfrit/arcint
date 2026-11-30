"""Patch 0274's device-free source cell: every Inkling switch site reads its text through the one
parse helper, and the helper is the only place a switch's name or rule lives.

Inkling 2 Mini's four fused arms - GGML_OPENCL_DEPTH_MIX, GGML_OPENCL_LOOP_CONTROL,
GGML_OPENCL_FA_PORT, GGML_OPENCL_FA_PORT_SPLIT - are each read in more than one place: the model
(src/models/inkling2.cpp), the graph inputs (src/llama-graph.cpp) and the OpenCL backend
(ggml/src/ggml-opencl/ggml-opencl.cpp). 0263 gave them one default per switch; 0274 gives them one
TEXT RULE: the bool words in any letter case, a mode word of that switch in any letter case with
its 1.8.4 meaning, and any other text one WARN a switch a process and then exactly the unset
behaviour. A rule that one site computes inline and another gets from a function is a rule the
sites can disagree on, and the disagreement would show as a graph the backend refuses - not as a
failed test.

So this cell asserts the shape of the code: every site hands its switch's per-switch function
ggml_inkling_switch_env(<switch>), the four quoted names and the one WARN text live only in
ggml/src/ggml.c, and no site keeps a clamp or a parse of its own. The values themselves are the
C++ cell's (test-inkling-switch-parse.cpp) and the running site cell's
(test_inkling_switch_sites_run.py).

Red at the 0274 commit for the seven items that need the implementation: the three FA_PORT readers,
the split's reader, the depth-mix and loop-control sites, the WARN text, the sites' own clamp, and
the names outside the helper. Green: the test's own readers in test-backend-ops.cpp (flipped in this
patch), the model-side scope, and the backend's reader counts.

A source check, not a run: the switches decide which graph nodes exist and which kernel is launched,
which needs the card. What text can show without a device is that the model, the graph inputs and
the backend cannot disagree on what a text means, and that no other served model's graph reads a
switch. What it does not show - that the other models' served graphs are node-for-node unchanged on
the card - is the card's.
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
GATE = "ggml/src/ggml.c"

WARN_CHAIN = ('GGML_OPENCL_LOOP_CONTROL=%s is not a value (0, off, 1, f32, f32-t2, f32-prompt, '
              'f32-onewg, bf16, all-layers): the chain is emitted\\n')
WARN_ARM = ('ggml_opencl: GGML_OPENCL_LOOP_CONTROL=%s is not a value (0, off, 1, f32, f32-t2, f32-prompt, '
            'f32-onewg, bf16, all-layers): the arm is off\\n')
WARN_ONE = r'ggml: %s=%s is not a value of this switch (%s): the unset value is used (%s)\n'

SWITCHES = ("GGML_OPENCL_DEPTH_MIX", "GGML_OPENCL_LOOP_CONTROL", "GGML_OPENCL_FA_PORT",
            "GGML_OPENCL_FA_PORT_SPLIT")
ENUMS = ("GGML_INKLING_SWITCH_DEPTH_MIX", "GGML_INKLING_SWITCH_LOOP_CONTROL",
         "GGML_INKLING_SWITCH_FA_PORT", "GGML_INKLING_SWITCH_FA_PORT_SPLIT")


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


def strip_comments(text):
    """The code without its comments: comment bytes become spaces, newlines are kept, and string and
    character literals are left whole (so a // inside a literal is not a comment). A name that a
    comment mentions is not a name the code reads."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in '"\'':
            quote = c
            out.append(c)
            i += 1
            while i < n:
                if text[i] == '\\' and i + 1 < n:
                    out.append(text[i])
                    out.append(text[i + 1])
                    i += 2
                    continue
                out.append(text[i])
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '/':
            while i < n and text[i] != '\n':
                out.append(' ')
                i += 1
            continue
        if c == '/' and i + 1 < n and text[i + 1] == '*':
            out.append('  ')
            i += 2
            while i < n and not (text[i] == '*' and i + 1 < n and text[i + 1] == '/'):
                out.append('\n' if text[i] == '\n' else ' ')
                i += 1
            if i < n:
                out.append('  ')
                i += 2
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def code(rel):
    return strip_comments(read(rel))


# the reader-site functions of the loop control, by name: the clamp and the unknown-text line are
# searched in these bodies only, not in the whole file (an unrelated "if (m < 0)" elsewhere in the
# backend is not a site's clamp)
SITE_FUNCTIONS = {
    MODEL: ("inkling2_loop_control_mode", "inkling2_loop_control_min_rows", "inkling2_loop_control_all_layers"),
    OPENCL: ("ggml_cl_loop_control_mode", "ggml_cl_loop_control_small_on"),
}


def function_body(rel, name):
    """One file-static reader function's body, from its definition to the matching closing brace.
    The forward declarations end with ';', so they are not definitions."""
    text = code(rel)
    m = re.search(r'^static\b[^;\n]*\b' + re.escape(name) + r'\(\)\s*\{', text, re.M)
    if not m:
        raise AssertionError("%s: the reader function %s() is not defined" % (rel, name))
    depth, i = 0, m.end() - 1
    while i < len(text):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[m.start():i + 1]
        i += 1
    raise AssertionError("%s: the body of %s() has no closing brace" % (rel, name))


def occ(rel, needle):
    return read(rel).count(needle)


def env_call(enum):
    """The expression a site must hand its per-switch function, whitespace between the tokens."""
    return r'ggml_inkling_switch_env\(\s*' + enum + r'\s*\)'


class InklingDefaultsSites(unittest.TestCase):

    def assertOffenders(self, bad, what):
        """One message naming every offending file and its counts; no subTest, so the counts are exact."""
        self.assertEqual([], bad, "%s\n%s" % (what, "\n".join(bad)))

    # ---- the port's three readers and the key split's one ----

    def test_fa_port_sites(self):
        needle = 'GGML_INKLING_SWITCH_FA_PORT)'
        call = re.compile(r'fa_port_switch\(\s*' + env_call('GGML_INKLING_SWITCH_FA_PORT') + r'\s*\)')
        want = {MODEL: 1, GRAPH: 1, OPENCL: 1}
        bad = []
        for rel in product_files():
            if rel == GATE:
                continue   # the helper's own body names the enum; it is not a reader site
            text = read(rel)
            n, inside = text.count(needle), len(call.findall(text))
            w = want.get(rel, 0)
            if n != w or inside != w:
                bad.append("%s: %d occurrences of GGML_INKLING_SWITCH_FA_PORT), %d of them inside "
                           "fa_port_switch(ggml_inkling_switch_env(GGML_INKLING_SWITCH_FA_PORT)), want %d and %d"
                           % (rel, n, inside, w, w))
        self.assertOffenders(bad, "each of the three FA_PORT readers must hand fa_port_switch the helper's text, "
                                  "and no other product file may read the switch")

    def test_fa_port_split_site(self):
        needle = 'GGML_INKLING_SWITCH_FA_PORT_SPLIT)'
        call = re.compile(r'fa_port_split_switch\(\s*' + env_call('GGML_INKLING_SWITCH_FA_PORT_SPLIT') + r'\s*,\s*'
                          r'ggml_cl_port_env_int\(\s*"GGML_OPENCL_FA_PORT_SPLIT_FORCE"\s*,\s*0\s*\)\s*\)')
        want = {OPENCL: 1}
        bad = []
        for rel in product_files():
            if rel == GATE:
                continue   # the helper's own body names the enum; it is not a reader site
            text = read(rel)
            n, inside = text.count(needle), len(call.findall(text))
            w = want.get(rel, 0)
            if n != w or inside != w:
                bad.append("%s: %d occurrences of GGML_INKLING_SWITCH_FA_PORT_SPLIT), %d of them inside "
                           "fa_port_split_switch(ggml_inkling_switch_env(GGML_INKLING_SWITCH_FA_PORT_SPLIT), "
                           "ggml_cl_port_env_int(\"GGML_OPENCL_FA_PORT_SPLIT_FORCE\", 0)), want %d and %d"
                           % (rel, n, inside, w, w))
        self.assertOffenders(bad, "the key split's reader must hand fa_port_split_switch the helper's text and "
                                  "keep the FORCE knob's own parse, and no other product file may name the switch")

    def test_test_readers(self):
        text = read("tests/test-backend-ops.cpp")
        bad = []
        for name in ('"GGML_OPENCL_LOOP_CONTROL"', '"GGML_OPENCL_FA_PORT_SPLIT"'):
            n = text.count('getenv(' + name + ')')
            if n:
                bad.append("tests/test-backend-ops.cpp: %d getenv(%s), want 0" % (n, name))
        for enum, w in (('GGML_INKLING_SWITCH_LOOP_CONTROL', 2), ('GGML_INKLING_SWITCH_FA_PORT_SPLIT', 1)):
            n = text.count('ggml_inkling_switch_env(' + enum + ')')
            if n != w:
                bad.append("tests/test-backend-ops.cpp: %d occurrences of ggml_inkling_switch_env(%s), want %d"
                           % (n, enum, w))
        self.assertOffenders(bad, "the backend-ops test must follow the product's one parse instead of repeating it")

    # ---- the two switches whose sites already go through their per-switch function ----

    def test_depth_mix_sites(self):
        needle = 'ggml_inkling_switch_env(GGML_INKLING_SWITCH_DEPTH_MIX)'
        sw = re.compile(r'ggml_depth_mix_switch\(\s*' + env_call('GGML_INKLING_SWITCH_DEPTH_MIX') + r'\s*\)')
        fold = re.compile(r'ggml_depth_mix_fold_switch\(\s*' + env_call('GGML_INKLING_SWITCH_DEPTH_MIX') + r'\s*\)')
        want = {MODEL: (2, 1, 1), OPENCL: (1, 1, 0)}
        bad = []
        for rel in product_files():
            text = read(rel)
            got = (text.count(needle), len(sw.findall(text)), len(fold.findall(text)))
            w = want.get(rel, (0, 0, 0))
            if got != w or got[0] != got[1] + got[2]:
                bad.append("%s: %d occurrences of %s, %d inside ggml_depth_mix_switch(...) + %d inside "
                           "ggml_depth_mix_fold_switch(...), want %s" % (rel, got[0], needle, got[1], got[2], str(w)))
        self.assertOffenders(bad, "the depth mix's three sites must each hand its switch's function the helper's "
                                  "text, and no other product file may read the switch")

    def test_loop_control_sites(self):
        needle = 'ggml_inkling_switch_env(GGML_INKLING_SWITCH_LOOP_CONTROL)'
        e = env_call('GGML_INKLING_SWITCH_LOOP_CONTROL')
        mode = re.compile(r'ggml_loop_control_mode\(\s*' + e + r'\s*\)')
        mn = re.compile(r'ggml_loop_control_min_rows\(\s*' + e + r'\s*\)')
        allayers = re.compile(r'ggml_loop_control_all_layers\(\s*' + e + r'\s*\)')
        small = re.compile(r'ggml_loop_control_small_on\(\s*' + e + r'\s*\)')
        want = {MODEL: (3, 1, 1, 1, 0), OPENCL: (2, 1, 0, 0, 1)}
        bad = []
        for rel in product_files():
            text = read(rel)
            got = (text.count(needle), len(mode.findall(text)), len(mn.findall(text)),
                   len(allayers.findall(text)), len(small.findall(text)))
            w = want.get(rel, (0, 0, 0, 0, 0))
            if got != w or got[0] != got[1] + got[2] + got[3] + got[4]:
                bad.append("%s: %d occurrences of %s (mode %d, min_rows %d, all_layers %d, small_on %d), want %s"
                           % (rel, got[0], needle, got[1], got[2], got[3], got[4], str(w)))
        self.assertOffenders(bad, "the loop control's five sites must each hand its knob's function the helper's "
                                  "text, and no other product file may read the switch")

    # ---- the one WARN, and no clamp of a site's own ----

    def test_warn_text(self):
        bad = []
        for rel in product_files():
            n = occ(rel, WARN_ONE)
            if n != (1 if rel == GATE else 0):
                bad.append("%s: %d occurrences of the one WARN format, want %d"
                           % (rel, n, 1 if rel == GATE else 0))
        for needle in (WARN_CHAIN, WARN_ARM):
            for rel in product_files():
                n = occ(rel, needle)
                if n:
                    bad.append("%s: %d occurrences of the old WARN text ending \"%s\", want 0"
                               % (rel, n, needle[-30:]))
        self.assertOffenders(bad, "one WARN text, in the helper only: the two old texts go with the sites' own "
                                  "steps, and no site may print a line of its own")

    def test_sites_keep_no_clamp_of_their_own(self):
        """The helper hands a site NULL, "1", "0" or a mode word - never -1 - so a site that still
        maps a negative mode to 0, or still prints an unknown-text line, is a site that kept its own
        rule. Both the model's step (src/models/inkling2.cpp) and the backend's
        (ggml/src/ggml-opencl/ggml-opencl.cpp) must be gone."""
        step = re.compile(r'ggml_loop_control_mode\([^;]*;\s*if \(m < 0\)')
        bad = []
        for rel in (MODEL, OPENCL):
            text = "\n".join(function_body(rel, name) for name in SITE_FUNCTIONS[rel])
            n_step, n_clamp, n_warn = len(step.findall(text)), text.count('if (m < 0)'), text.count(' is not a value ')
            if n_step or n_clamp or n_warn:
                bad.append("%s: in the reader functions %s: %d mode read(s) followed by if (m < 0), "
                           "%d if (m < 0), %d unknown-text line(s), want 0 of each"
                           % (rel, ", ".join(SITE_FUNCTIONS[rel]), n_step, n_clamp, n_warn))
        self.assertOffenders(bad, "an unknown text is the helper's business: a site can no longer receive -1, "
                                  "so neither the clamp nor the line may stay")

    def test_names_only_in_the_helper(self):
        """The four variable names are the helper's: a second quoted name is a second getenv, and
        an atoi on a line that names a switch is a second rule."""
        bad = []
        for name in SWITCHES:
            needle = '"%s"' % name
            for rel in product_files():
                n = code(rel).count(needle)
                if n != (1 if rel == GATE else 0):
                    bad.append("%s: %d occurrences of %s in the code, want %d" % (rel, n, needle, 1 if rel == GATE else 0))
        named = re.compile(r'\b(?:%s|%s)\b' % ("|".join(SWITCHES), "|".join(ENUMS)))
        for rel in product_files():
            hits = [i + 1 for i, ln in enumerate(code(rel).splitlines()) if 'atoi(' in ln and named.search(ln)]
            if hits:
                bad.append("%s: %d line(s) parse a switch with atoi: %s"
                           % (rel, len(hits), ", ".join(str(h) for h in hits[:8])))
        self.assertOffenders(bad, "the four names live in the helper once each, and no product file may keep a "
                                  "parse of its own beside it")

    # ---- the scope: no other served model reads a switch or emits one of the ops ----

    def test_model_side_is_inkling_only(self):
        read_re = re.compile(r'GGML_OPENCL_(LOOP_CONTROL|DEPTH_MIX|FA_PORT)|ggml_depth_mix_switch|'
                             r'ggml_depth_mix_fold_switch|ggml_loop_control_(mode|min_rows|small_on|all_layers)|'
                             r'fa_port_switch|fa_port_split_switch|'
                             r'ggml_inkling_switch_(env|value|name)|GGML_INKLING_SWITCH_')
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