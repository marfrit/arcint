#!/usr/bin/env python3
''''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""A lever ships off unless a proof for flipping it is on record, and the record is checked.

The rule: OFF BY DEFAULT, ON ONLY IF PROVEN - a lever may ship default-on only when it is
measured to gain speed with correctness intact. A decode lever proves itself on the decode path:
token parity on the served prompts and mean KL no more than 0.03 nats worse than the baseline arm.
A prefill lever cannot: a prompt-side fusion leaves the decode graph alone, so no decode KL figure
of it exists to be compared. It proves itself on the prefill path instead: byte-exact CHECK rows
on the shipped tree (0 differing), a mean KL no more than 0.03 nats against the all-off baseline
arm with argmax agreement at most one point below 1.0, and a byte-identical greedy answer set.
Either proof is a section of the decision record
(docs/decisions/2026-12-18-audited-levers-off-unless-proven.md) headed by the switch name, stating
that measurement, and naming a record of it - and that record is read: it has to resolve inside
this tree, it must not be the decision record itself, and it must carry a section of its own headed
by the switch with the same measurement in it. A file that merely mentions the switch somewhere is
not a proof. A pin turned on without such a section is a finding, and so is a section that does not
resolve; the value here is "off until proven", never "off forever". A section that states a KL
figure worse than the bar is no proof whichever shape it names, and so is one that states there is
no measurement or that the decision is off - the words of a condition that would reverse it are not
a measurement. Sections split on any heading, a bare heading carries no body, and a record is the
same file as the decision record by inode, not by path: a hardlink of it is still it.

Two sets, kept apart on purpose:

  * AUDITED: the levers the off-unless-proven rule covers - the eight switch names left after the
    operator's head-default decision of 19.12.2026 released the nine G1 decode levers on as a set
    (their modes then pinned by the audit ruling of 20.12.2026). Each is 0 unless its proof
    resolves; the three prefill levers of 1.9.6 have theirs and ship on, the other five are still
    0. The place for the next names a decision delivers is marked.
  * FROZEN_SHIPPED: every other switch of the lever table, the nine G1 decode levers the operator
    released as ON for the 1.9.6 head (three of them in the proof arm's mode 2), plus the one
    audited switch that is a measured threshold rather than an on/off. Their shipped value is
    frozen so that a change to a default no decision covers is a deliberate edit that shows in the
    diff. A pin here can never satisfy the off-unless-proven rule: the rule reads AUDITED only.

A decode switch is read out of ggml_cl_lever_default, whose semantics are C's: the first matching
row wins. The parser therefore reads only that function's body, on comment-stripped text, and
refuses a duplicate row, an inactive (commented) row, a row whose text it cannot parse, and a
preprocessor conditional over the table - a region it cannot account for is a failure, never a skip.
Comment-stripping follows C's own splicing: a backslash-newline joins the next line into a //
comment, so a row under a '// ... \' line is a commented row, never the table. The body beyond the
table is pinned as the resolver's contract too - it may name no lever, carry no string literal or
nonzero constant, and must still return the environment verbatim, the table's row, then 0 - because
a special case there forces a lever on with the table unchanged. A prefill switch is not in that
table: it is read by a plain parse at its site, and the cell judges that parse - the getenv must be
the only read of the switch, the statement that decides its value must be exactly the one recorded
here (so an added operand cannot turn it on), and the variable it lands in may be assigned nowhere
else (so a later write cannot replace the environment's answer with a constant).

The applied tree is not optional: this cell gates what that tree ships, so an unset LLAMA_SRC or a
tree without the backend is a failure, not a skip - a gate that cannot see what it gates passes for
the wrong reason otherwise.

Device-free: the lever values and the parse sites are source text; no card, no OpenCL compiler.
Which levers launch and what they cost is the card's business, never this cell's.
"""
import os
import re
import unittest
from pathlib import Path

OPENCL = Path("ggml/src/ggml-opencl/ggml-opencl.cpp")
REGISTRY = Path("docs/switches.md")
# the record a proof goes into: one section a switch, with the measurement and a record path
PROOF_RECORD = Path("docs/decisions/2026-12-18-audited-levers-off-unless-proven.md")

PROOF_WORDS = ("parity", "kl")
PROOF_KL_LIMIT = 0.03
# a prefill proof's shape: no decode KL of a prompt-side fusion exists, so the record states the
# prompt-side evidence instead - the byte-exact CHECK rows, a KL against the all-off arm (same bar),
# the argmax agreement and a byte-identical answer set
PREFILL_PROOF_WORDS = ("prefill", "check", "baseline")
PREFILL_EXACT_RE = re.compile(r"\b0\s+(?:of\s+[\d,]+\s+)?differ", re.I)
PREFILL_BASELINE_RE = re.compile(r"\ball[- ]off\b|\bbaseline\b", re.I)
PREFILL_ARGMAX_RE = re.compile(r"\bargmax\b[^\n]*?(\d+\.\d+)", re.I)
PREFILL_ARGMAX_FLOOR = 0.99      # the bar: at most one point of agreement below 1.0
PREFILL_ANSWERS_RE = re.compile(r"\bbyte[- ]identical\b", re.I)
PROOF_RULE = (
    "a proof is a section of docs/decisions/2026-12-18-audited-levers-off-unless-proven.md headed by "
    "the switch name, stating either the decode measurement - token parity and a mean KL no more than "
    "0.03 nats worse than the baseline arm - or the prefill measurement: byte-exact CHECK rows on the "
    "shipped tree with 0 differing, a mean KL no more than 0.03 nats against the all-off baseline arm "
    "with argmax agreement at most one point below 1.0, and a byte-identical greedy answer set. It "
    "names a record that resolves inside this tree and carries a section of its own for that switch "
    "with the same measurement")

TABLE_RE = re.compile(r"static int ggml_cl_lever_default\(const char \* name\) \{(.*?)\n\}", re.S)
ENTRY_RE = re.compile(r'\{\s*"([A-Z0-9_]+)"\s*,\s*(-?\d+)\s*\}')


class Pin:
    """one decode/shipped switch: the value it ships and where that value comes from."""

    __slots__ = ("value", "source", "proof")

    def __init__(self, value, source, proof=None):
        self.value = value
        self.source = source
        self.proof = proof      # a note on the record a flip would have to cite

    def repin(self, value):
        """the same switch pinned at another value (the fixtures' flips)."""
        other = self.__class__.__new__(self.__class__)
        for slot in ("value", "source", "proof"):
            setattr(other, slot, getattr(self, slot))
        other.value = value
        return other


class PrefillPin(Pin):
    """one prefill switch: pinned by the text of every parse it has, not by a table row."""

    __slots__ = ("sites", "vars", "reads", "value_re")

    def __init__(self, value, source, sites, vars=(), reads=1, proof=None, value_re=None):
        Pin.__init__(self, value, source, proof)
        self.sites = sites      # statements that must each occur exactly once (normalized)
        self.vars = vars        # (variable, every statement allowed to assign it), normalized
        self.reads = reads      # getenv calls the parse makes (a doubled read is still one door)
        # the default the parse yields when the variable is unset: one pattern or a tuple of them,
        # each whose group(1) must be the pinned number (None: the pin is the parse's off form)
        self.value_re = value_re

    def repin(self, value):
        other = Pin.repin(self, value)
        for slot in ("sites", "vars", "reads", "value_re"):
            setattr(other, slot, getattr(self, slot))
        return other

    def patterns(self):
        if self.value_re is None:
            return ()
        return self.value_re if isinstance(self.value_re, tuple) else (self.value_re,)


class ValuePin(Pin):
    """a switch that is not off/on but a measured number: the pin is the number."""

    __slots__ = ("sites", "value_re")

    def __init__(self, value, source, sites, value_re, proof=None):
        Pin.__init__(self, value, source, proof)
        self.sites = sites        # statements that must each occur exactly once (normalized)
        self.value_re = value_re  # the group(1) of this regex over the site is the default

    def repin(self, value):
        other = Pin.repin(self, value)
        for slot in ("sites", "value_re"):
            setattr(other, slot, getattr(self, slot))
        return other


KEEP = "B6: off unless a proof is on record"
GATE = "int-lam verdict: keep opt-in"
# the three prefill levers: the prefill measurement passed all three on both served models (byte-exact
# CHECK rows, a KL of 0.0000 nats against the all-off arm, argmax agreement 1.0000, byte-identical
# answers), so the operator's measurement-gated ruling of 2026-12-21 ships them on, =0 killing each
PREFILL_PROVEN = ("operator ruling 2026-12-21: the prefill measurement proved this lever on both served "
                  "models (0 differing CHECK rows, 0.0000 nats against the all-off arm, argmax 1.0000, "
                  "byte-identical answers); =0 is the kill switch")
# the modes the operator's ruling of 20.12.2026 pins the six single-mode levers of the nine at
G1_SET = ("operator audit ruling 2026-12-20: the nine G1 decode levers ship on as a set, in the modes "
          "the proven g1nine proof arm carried")
# and the three whose mode the same ruling pins at the proof arm's 2
G1_MODE2 = ("operator audit ruling 2026-12-20: the mode (2) the proven g1nine proof arm carried for "
            "this lever")

# --- the switches this order covers: 0 unless a proof resolves -------------------------------
AUDITED = {
    # decode half: table rows of ggml_cl_lever_default
    # The nine G1 decode levers moved to the operator's head-default decision of 19.12.2026
    # (docs/decisions/2026-12-19-head-defaults.md): they ship ON as a set, in the modes the audit
    # ruling of 20.12.2026 pinned to the proven proof arm, and are pinned in FROZEN_SHIPPED below,
    # with the environment override kept as the off switch.
    "GGML_OPENCL_FUSE_QK_NORM_ROPE": Pin(0, "B2/B3: the card A/B recorded no gain, so off"),
    "GGML_OPENCL_GDN_RS_INTEL":    PrefillPin(
        0, "B2/B3: off, its own build is not measured",
        sites=("if (getenv(\"GGML_OPENCL_GDN_RS_INTEL\") != nullptr && "
               "atoi(getenv(\"GGML_OPENCL_GDN_RS_INTEL\")) != 0) {",),
        reads=2),
    "GGML_OPENCL_MV_Q8_ROWSPLIT_MC": PrefillPin(
        0, "B2/B3: off, the rowsplit few-column form is not measured on its own",
        sites=("int mv_q8_rowsplit_mc = 0;",
               "if (const char * e = getenv(\"GGML_OPENCL_MV_Q8_ROWSPLIT_MC\")) {",
               "backend_ctx->mv_q8_rowsplit_mc = atoi(e);"),
        vars=(("mv_q8_rowsplit_mc", ("mv_q8_rowsplit_mc = 0;",
                                     "mv_q8_rowsplit_mc = atoi(e);")),)),
    # prefill half: a plain parse at the site; the statements below are that parse. The three levers
    # ship ON: a prompt-side fusion cannot state a decode KL, so its proof is its own shape (byte-exact
    # CHECK rows, a prefill KL against the all-off arm, argmax agreement, byte-identical answers), and
    # the parse's unset default is the number the pin holds. =0 is each one's kill switch.
    "GGML_OPENCL_CVT_FUSE":        PrefillPin(
        7, PREFILL_PROVEN,
        sites=('if (g_cvtf_mask < 0) { const char * e = getenv("GGML_OPENCL_CVT_FUSE"); '
               'g_cvtf_mask = e != nullptr ? atoi(e) : 7; }',),
        vars=(("g_cvtf_mask", ("g_cvtf_mask = -1;",
                               "g_cvtf_mask = e != nullptr ? atoi(e) : 7;",
                               "g_cvtf_mask = mask;")),),
        value_re=r"g_cvtf_mask = e != nullptr \? atoi\(e\) : (\d+)"),
    # the tile lever has two doors: the build at load and the dispatch that launches it, and each door
    # reads its own default
    "GGML_OPENCL_F32MM_BM":        PrefillPin(
        1, PREFILL_PROVEN,
        sites=("const char * bm_e = getenv(\"GGML_OPENCL_F32MM_BM\");",
               "const int    bm_v = bm_e != nullptr ? atoi(bm_e) : 1;",
               "if (bm_v != 0) {",
               "static const char * fbm_e = getenv(\"GGML_OPENCL_F32MM_BM\");",
               "static const int    fbm_v  = fbm_e  != nullptr ? atoi(fbm_e) : 1;",
               "static const bool   fbm_on  = fbm_v != 0;"),
        vars=(("bm_e", ("bm_e = getenv(\"GGML_OPENCL_F32MM_BM\");",)),
              ("bm_v", ("bm_v = bm_e != nullptr ? atoi(bm_e) : 1;",)),
              ("fbm_e", ("fbm_e = getenv(\"GGML_OPENCL_F32MM_BM\");",)),
              ("fbm_v", ("fbm_v = fbm_e != nullptr ? atoi(fbm_e) : 1;",)),
              ("fbm_on", ("fbm_on = fbm_v != 0;",))),
        value_re=(r"bm_v = bm_e != nullptr \? atoi\(bm_e\) : (\d+)",
                  r"fbm_v = fbm_e != nullptr \? atoi\(fbm_e\) : (\d+)")),
    "GGML_OPENCL_F32MM_GATE1":     PrefillPin(
        1, PREFILL_PROVEN,
        sites=("const char * g1_e = getenv(\"GGML_OPENCL_F32MM_GATE1\");",
               "const int    g1_v = g1_e != nullptr ? atoi(g1_e) : 1;",
               "if (g1_v != 0) {",
               "static const char * fg1_e = getenv(\"GGML_OPENCL_F32MM_GATE1\");",
               "static const int    fg1_v  = fg1_e  != nullptr ? atoi(fg1_e) : 1;",
               "static const bool   fg1_on  = fg1_v != 0;"),
        vars=(("g1_e", ("g1_e = getenv(\"GGML_OPENCL_F32MM_GATE1\");",)),
              ("g1_v", ("g1_v = g1_e != nullptr ? atoi(g1_e) : 1;",)),
              ("fg1_e", ("fg1_e = getenv(\"GGML_OPENCL_F32MM_GATE1\");",)),
              ("fg1_v", ("fg1_v = fg1_e != nullptr ? atoi(fg1_e) : 1;",)),
              ("fg1_on", ("fg1_on = fg1_v != 0;",))),
        value_re=(r"g1_v = g1_e != nullptr \? atoi\(g1_e\) : (\d+)",
                  r"fg1_v = fg1_e != nullptr \? atoi\(fg1_e\) : (\d+)")),
    "GGML_OPENCL_HC_NORM_ROW":     PrefillPin(
        1, PREFILL_PROVEN,
        sites=("static const char * hcr_e = getenv(\"GGML_OPENCL_HC_NORM_ROW\");",
               "static const int    hcr_v = hcr_e != nullptr ? atoi(hcr_e) : 1;",
               "static const bool   on    = hcr_v != 0;"),
        # the local it lands in (`on`) is a name other sites use too, so the const site above is
        # what pins it; the two names that are this parse's own are confined
        vars=(("hcr_e", ("hcr_e = getenv(\"GGML_OPENCL_HC_NORM_ROW\");",)),
              ("hcr_v", ("hcr_v = hcr_e != nullptr ? atoi(hcr_e) : 1;",))),
        value_re=r"hcr_v = hcr_e != nullptr \? atoi\(hcr_e\) : (\d+)"),
    # the flat q8_0 few-column product: a number, not an on/off, and it changes the numerics of the
    # products it takes - so it ships 0 (off) until a served speed row prices it, and a start that
    # wants it states the columns a launch. (FEWQ_EXACT=1 sets 8 on its own, an arm that asks for it.)
    "GGML_OPENCL_MV_Q8_FLAT_MC":   ValuePin(
        0, "operator audit ruling 2026-12-20: default 0, the flat few-column product is opt-in until a "
           "served speed row prices it",
        sites=("int mv_q8_flat_mc = 0,",),
        value_re=r"int mv_q8_flat_mc = (\d+),"),
}

# the four names another order delivers: add them here (with their sites) when they arrive
AUDITED_TO_ADD = ()

# --- every other switch of the table: the shipped value is frozen, the rule does not read it ---
CONCAT_SMALL_MAX_PIN = ValuePin(
    16384, "B2/B3: the measured threshold; a change needs a recorded decision",
    sites=("const size_t v = e != nullptr ? (size_t) atoll(e) : (size_t) 16384;",),
    value_re=r"e != nullptr \? \(size_t\) atoll\(e\) : \(size_t\) (\d+)")

FROZEN_SHIPPED = {
    # the nine G1 decode levers the operator released as ON for the 1.9.6 head, as a set, in the modes
    # its proof arm carried (the audit ruling of 20.12.2026): three at 2, six at 1
    "GGML_OPENCL_TOPK_NIB":         Pin(2, G1_MODE2),
    "GGML_OPENCL_PICK_WIDE":        Pin(1, G1_SET),
    "GGML_OPENCL_IDX_PAD_SG":       Pin(1, G1_SET),
    "GGML_OPENCL_KQ_GU_SPLIT":      Pin(1, G1_SET),
    "GGML_OPENCL_KQ_RED_SPLIT":     Pin(1, G1_SET),
    "GGML_OPENCL_KQ_RED_TAIL1":     Pin(2, G1_MODE2),
    "GGML_OPENCL_ROUTER_RED1":      Pin(1, G1_SET),
    "GGML_OPENCL_ROUTER_TAIL1":     Pin(2, G1_MODE2),
    "GGML_OPENCL_SHEXP_GATE_RED1":  Pin(1, G1_SET),
    "GGML_OPENCL_CONCAT_SMALL_MAX": CONCAT_SMALL_MAX_PIN,
    "GGML_OPENCL_FUSE_SHEXP2":      Pin(2, "frozen: the value the series ships"),
    "GGML_OPENCL_MV_Q8_R5G":        Pin(11, "frozen: the value the series ships"),
    "GGML_OPENCL_MV_Q8_R5G_NR":     Pin(2, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_GDN_CONV":    Pin(2, "frozen: the value the series ships"),
    "GGML_OPENCL_FA_SPLIT_GQA":     Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FA_MERGE_PIPE":    Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FA_LIST":          Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_TOPK_SLM":         Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_Q8":      Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_FWHT_SET_ROWS": Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_PAD":     Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_POOL":    Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_NORM_ROPE": Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_FWHT_GATE":   Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FWHT_SG":          Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_MOE_DOWN_RED": Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_TOPK_QUANT":  Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_ROUTER_TOPK": Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_MOE_GU_IQ":   Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_KQ_RL":            Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_GDN_GRF128":       Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_GDN_CPY1":    Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_FUSE_GDN_OUT":     Pin(1, "frozen: the value the series ships"),
    "GGML_OPENCL_TOPK_SCAN":        Pin(1, "frozen: the value the series ships"),
}

PINS = dict(AUDITED)
for _name, _pin in FROZEN_SHIPPED.items():
    assert _name not in PINS, "%s is in both sets" % _name
    PINS[_name] = _pin


def decode_proof_section(switch, date="2026-12-18"):
    """a decision-record section that proves `switch` with the decode measurement."""
    return ("### `%s` - proven %s\n\ntoken parity: equal\nmean KL: 0.01 nats\n"
            "record: docs/measurement-%s.md\n" % (switch, date, switch.lower()))


def proof_record_file(switch):
    """the record a proof section names: it must carry the switch's own measurement section.

    The switch name lives in the section heading only: a title naming it would be the first
    section _switch_section finds, and an empty one is no measurement.
    """
    return ("# the measurement\n\n## %s at the shipped depth\n\ntoken parity: identical ids "
            "to the baseline arm\nmean KL: 0.01 nats\n" % switch)


def norm(text):
    return " ".join(text.split())


def repo_root():
    return Path(__file__).resolve().parents[2]


def applied_tree():
    """the tree the lever values come from; not being able to read it is a failure, not a skip."""
    raw = os.environ.get("LLAMA_SRC")
    if not raw:
        raise AssertionError("LLAMA_SRC is unset: this cell gates the shipped defaults of the applied "
                             "tree and cannot see it, so it fails rather than passing with nothing read")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / OPENCL).is_file():
            return cand
    raise AssertionError("LLAMA_SRC names no tree holding %s: the cell that gates the shipped "
                         "defaults cannot read them" % OPENCL)


def _strip_comments(text):
    """the text as the compiler sees it: C comments removed, with the commented text kept aside.

    Returns (code, comments): a row inside a comment is not a row to C, and a lever default found
    in one is a hidden default rather than a harmless remark.
    """
    comments, out, i, n = [], [], 0, len(text)
    while i < n:
        if text.startswith("//", i):
            # C splices a backslash-newline (translation phase 2) into a // comment: the comment
            # runs on until a line that does not end in a backslash, so a row under a
            # '// ... \' line is commented to C and must not be read as the table here. Without
            # the splice, a decoy (or the real) row under such a line is code to this parse and a
            # comment to the compiler - the shipped value a reader sees and the one the build runs
            # would be different files.
            j, end = i, n
            while j < n:
                k = text.find("\n", j)
                if k < 0:
                    end = n
                    break
                if k > 0 and (text[k - 1] == "\\"
                              or (k > 1 and text[k - 1] == "\r" and text[k - 2] == "\\")):
                    j = k + 1          # spliced: the comment continues on the next line
                    continue
                end = k
                break
            comments.append(text[i:end])
            i = end
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            comments.append(text[i:j])
            i = j
        elif text[i] == '"' or text[i] == "'":
            q, j = text[i], i + 1
            while j < n and text[j] != q:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out), comments


FUNCTION_RE = re.compile(r"static int ggml_cl_lever_default\s*\(\s*const char \*\s*name\s*\)\s*\{")


def _function_body(text):
    """ggml_cl_lever_default's body, comment-stripped, found by brace matching on that text.

    Working on the stripped text is what makes a comment harmless: a brace inside one closes
    nothing, and a decoy initializer inside one is not a table. The body is the only place a table
    can live, so a row outside it is never read.
    """
    code, comments = _strip_comments(text)
    m = FUNCTION_RE.search(code)
    if m is None:
        raise AssertionError("ggml_cl_lever_default is not in ggml-opencl.cpp")
    start = code.index("{", m.start())
    depth = 0
    for i in range(start, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[start + 1:i], comments
    raise AssertionError("ggml_cl_lever_default's body is not closed: the parse cannot tell where "
                         "its table ends")


def _initializer(body, comments):
    """the text between the table's opening brace and its matching close, inside the body."""
    at = body.find("d[] = {")
    if at < 0:
        raise AssertionError("ggml_cl_lever_default's table initializer is not in its body")
    at = body.index("{", at)
    depth = 0
    for i in range(at, len(body)):
        if body[i] == "{":
            depth += 1
        elif body[i] == "}":
            depth -= 1
            if depth == 0:
                init = body[at + 1:i]
                for comment in comments:
                    for name in re.findall(r'"([A-Z0-9_]+)"\s*,\s*-?\d*', comment):
                        if name in init or name in body:
                            pass        # handled by the caller's commented-row rule below
                return init, body[at:i + 1]
    raise AssertionError("ggml_cl_lever_default's table initializer is not closed inside its body")


def lever_table(text):
    """name -> shipped default of ggml_cl_lever_default, exactly as C resolves it.

    C reads the initializer's entries in source order and returns the first row whose name matches.
    This parse therefore reads only the function's own body, on comment-stripped text (a commented
    row is not a row, and a decoy initializer in a comment is not a table), requires every entry of
    the initializer to be a row it can read, refuses a name twice, and refuses a row hidden in a
    comment or behind a preprocessor conditional - a region it cannot account for is not skipped.
    """
    body, comments = _function_body(text)
    for comment in comments:
        for name, _value in ENTRY_RE.findall(comment):
            raise AssertionError("a commented row carries a lever default for %s: C does not read it, "
                                 "so the shipped value is not the one a reader sees" % name)
    if "#" in body:
        raise AssertionError("ggml_cl_lever_default's body carries a preprocessor directive (%r): a "
                             "conditional region over the table is not modelled, so the parse cannot "
                             "say what C compiles" % body[body.index("#"):][:40].split("\n")[0])
    init, _whole = _initializer(body, comments)
    values = {}
    entries, depth, current = [], 0, []
    for ch in init:
        if ch == "{":
            depth += 1
        if depth > 0:
            current.append(ch)
        if ch == "}":
            depth -= 1
            if depth == 0:
                entries.append("".join(current))
                current = []
    for entry in entries:
        m2 = re.fullmatch(r'\{\s*"([A-Z0-9_]+)"\s*,\s*(-?\d+)\s*\}\s*,?', entry.strip())
        if m2 is None:
            raise AssertionError("an entry of ggml_cl_lever_default cannot be read as a row: %r - a "
                                 "row this parse skips could be a lever's shipped default"
                                 % norm(entry)[:70])
        name, value = m2.group(1), int(m2.group(2))
        if name in values:
            raise AssertionError("ggml_cl_lever_default has more than one row for %s: C returns the "
                                 "first, so the table is ambiguous" % name)
        values[name] = value
    if not values:
        raise AssertionError("ggml_cl_lever_default's table parsed to nothing")
    return values


# the resolver's contract beyond its table: the environment's value returned verbatim (the kill
# switch), the matched row returned, then 0 for a name the table does not carry
RESOLVER_CONTRACT = ("getenv(name)", "atoi(e)", "d[i].second")


def resolver_findings(text):
    """what is wrong with ggml_cl_lever_default's body beyond its table, [] when it is the contract.

    The table's rows pin the shipped values; the body around them is the resolver's whole contract
    and nothing more. A body that names a lever, carries a string literal or a nonzero constant
    outside the table, or stops returning the environment or the row, can force a lever on - or off
    - with the table unchanged (a special case before the lookup, a flipped fallback, a dropped env
    door), so each of those is a finding.
    """
    body, comments = _function_body(text)
    _init, whole = _initializer(body, comments)
    rest = body.replace(whole, "", 1)
    out = []
    for name in sorted(set(re.findall(r"GGML_OPENCL_[A-Z0-9_]+", rest))):
        out.append("the resolver names %s outside its table: a special case forces a value the "
                   "table does not carry" % name)
    if '"' in rest or "'" in rest:
        out.append("the resolver carries a string literal outside its table: a comparison against "
                   "a name forces a value the table does not carry")
    for m in re.finditer(r"\breturn\b([^;]*);", rest):
        expr = norm(m.group(1))
        if re.search(r"\d", expr) and not re.fullmatch(r"0+", expr):
            out.append("the resolver returns %s outside its table: a constant forces a value the "
                       "table does not carry" % expr)
    for needle in RESOLVER_CONTRACT:
        if needle not in rest:
            out.append("the resolver no longer carries %r: the recorded contract is the "
                       "environment's value verbatim, the table's row, then 0" % needle)
    return out


def assignments(text, var):
    """every statement that assigns `var`, normalized (an augmented write included)."""
    pat = re.compile(r"\b%s\s*(?:[+\-*/%%]?=|\+\+|--)[^;]*;" % re.escape(var))
    return [norm(m.group(0)) for m in pat.finditer(text)]


def _in_line_comment(line, idx):
    """is the token at idx inside a // comment of this line? (a string before it is walked over)"""
    in_string = False
    i = 0
    while i < idx:
        c = line[i]
        if in_string:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "/" and i + 1 < len(line) and line[i + 1] == "/":
            return True
        i += 1
    return False


def prefill_findings(text, pins=None, proven=()):
    """what is wrong with the prefill parses; [] when each is exactly the pinned parse.

    A pin that ships a lever off and is not proven is held to its off form; a pin that ships a
    lever on is held to the parse and the default recorded here, which is the stronger reading: a
    proven lever still has to ship the value the cell pins, and a lever whose proof resolves is not
    excused from it.

    Judged: the switch is read by exactly the parses recorded here (a code occurrence outside
    them is a second door), every recorded statement is present exactly once - so a wider
    condition is not the recorded one - the variables the parse lands in are written nowhere
    but where it is recorded, so a later statement cannot replace the environment's answer, and
    the default a shipped-on parse yields when the variable is unset is the pinned number (the
    kill switch stays a kill switch).
    """
    pins = {n: p for n, p in (PINS if pins is None else pins).items()
            if isinstance(p, PrefillPin) and not isinstance(p, ValuePin)}
    flat = norm(text)
    out = []
    for name, pin in sorted(pins.items()):
        if pin.value != 0 and name in proven and not pin.patterns():
            continue
        code_mentions = 0
        for line in text.split("\n"):
            start = 0
            while True:
                at = line.find(name, start)
                if at < 0:
                    break
                start = at + 1
                after = line[at + len(name): at + len(name) + 1]
                if after.isalnum() or after == "_":
                    continue          # a longer name that starts with this one
                is_read = 'getenv("' in line[max(0, at - 8):at]
                if not is_read and _in_line_comment(line, at):
                    continue          # a comment mentioning the switch reads nothing
                code_mentions += 1
                if not any(norm(site) in norm(line) for site in pin.sites):
                    out.append("%s: a parse outside the recorded ones: %r" % (name, norm(line)[:90]))
        if code_mentions == 0:
            out.append("%s: no code reads the switch any more (its parse moved or was dropped)" % name)
        for site in pin.sites:
            n = flat.count(norm(site))
            if n != 1:
                out.append("%s: the recorded parse %r occurs %d times" % (name, norm(site)[:70], n))
        for var, allowed in pin.vars:
            found = set(assignments(text, var))
            for stmt in sorted(found - {norm(a) for a in allowed}):
                out.append("%s: %s is written outside the parse (%r): a later statement can replace "
                           "the environment's answer" % (name, var, stmt[:70]))
            for stmt in sorted({norm(a) for a in allowed} - found):
                out.append("%s: the recorded write of %s is gone (%r)" % (name, var, stmt[:70]))
        for pattern in pin.patterns():
            m = re.search(norm(pattern), flat)
            if m is None:
                out.append("%s: the parse yields no default number any more (%s)" % (name, pattern))
            elif int(m.group(1)) != pin.value:
                out.append("%s: the parse yields %s when the variable is unset, pinned %d (%s)"
                           % (name, m.group(1), pin.value, pin.source))
    return out


def registry_rows(text):
    """switch -> the evidence cells of its row(s) in the switch registry."""
    rows = {}
    for line in text.split("\n"):
        m = re.match(r"^\|\s*`([A-Z0-9_]+)`\s*\|", line)
        if m is None:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        evidence = cells[-1] if len(cells) >= 5 else ""
        rows.setdefault(m.group(1), []).append(evidence)
    return rows


PROOF_HEAD_RE = re.compile(r"^#{1,6}\s+")


def proof_sections(text):
    """switch -> the body of the record's section for it (a heading of any level naming the switch).

    Every heading closes the section above it, not only '### ': a bare heading with no body must not
    swallow the sections below it, whose record paths and figures are theirs and not its.
    """
    sections, current, body = {}, None, []
    for line in text.split("\n"):
        if PROOF_HEAD_RE.match(line):
            if current is not None:
                sections[current] = "\n".join(body)
            current, body = None, []
            for name in re.findall(r"`(GGML_OPENCL_[A-Z0-9_]+)`", line):
                current = name
            continue
        if current is not None:
            body.append(line)
    if current is not None:
        sections[current] = "\n".join(body)
    return sections


RECORD_PATH_RE = re.compile(r"[A-Za-z0-9_./+-]+\.(?:md|tsv|txt|json)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
PARITY_RE = re.compile(r"\bparity\b", re.I)
KL_RE = re.compile(r"\bkl\b", re.I)
NATS_RE = re.compile(r"(\d+\.\d+)\s*nats", re.I)
# a section that states the absence of a measurement, or a decision to keep the lever off, is no
# proof of an on-flip whichever words of the measurement shape it also carries: the audit record's
# GDN_RS_INTEL section says 'There is none in this record' and 'Decision: off', while its 'what
# would reverse it' sentence names parity, KL and 0.03 nats, and the lexical check alone accepted
# it. The words of a condition that would reverse a switch are not a measurement of it.
NO_MEASUREMENT_RE = re.compile(
    r"(?:\bno\s+measurement\b|\bthere\s+is\s+none\b|\bnone\s+in\s+this\s+record\b"
    r"|\bnot\s+measured\b|\bunmeasured\b|\bdecision:\s*off\b|\bdoes\s+not\s+ship\s+on\b"
    r"|\bship(?:s|ping)?\s+off\b|\bno\s+exactness\b)", re.I)


def sections(text):
    """[(heading, body)] of a markdown record: every heading and what stands under it."""
    out = []
    marks = list(HEADING_RE.finditer(text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group(2).strip(), text[m.end():end]))
    return out


def _measurement_in_section(body):
    """does this section state a proof of its lever? A decode one or a prefill one.

    Neither shape may carry a KL figure worse than the bar: a section that states one is no proof,
    whichever shape it also fills (a prefill section may not smuggle in a decode regression). A
    section that states there is no measurement, or that the decision is off, is no proof whichever
    words of the shapes it also carries: the audit record's own off-decisions name parity, KL and
    the bar in their 'what would reverse it' sentences.
    """
    if NO_MEASUREMENT_RE.search(body):
        return False
    figures = [float(v) for v in NATS_RE.findall(body)]
    if any(v > PROOF_KL_LIMIT for v in figures):
        return False
    if PARITY_RE.search(body) and KL_RE.search(body) and figures:
        return True
    return _prefill_measurement_in_section(body)


def _prefill_measurement_in_section(body):
    """the prefill shape: byte-exact CHECK rows, a KL against the all-off arm, the argmax agreement
    and a byte-identical answer set.

    A prompt-side fusion cannot move a decode-path KL, so a bare KL figure proves nothing about it;
    what it has to show is that it changes no byte any site computes (the CHECK rows), that the
    answers do not move (the KL against the all-off arm, the argmax agreement) and that the greedy
    text is the same file's (the byte-identical answer set). The KL bar itself is applied by the
    caller, which reads every nats figure in the section.
    """
    low = body.lower()
    for word in PREFILL_PROOF_WORDS:
        if word not in low:
            return False
    if not PREFILL_EXACT_RE.search(body):
        return False
    if not KL_RE.search(body) or not NATS_RE.search(body):
        return False
    argmax = PREFILL_ARGMAX_RE.search(body)
    if argmax is None or float(argmax.group(1)) < PREFILL_ARGMAX_FLOOR:
        return False
    return bool(PREFILL_ANSWERS_RE.search(body))


def _switch_section(text, switch):
    """the body of the record's section whose heading names this switch, or None."""
    for heading, body in sections(text):
        if re.search(r"(^|[^A-Za-z0-9_])%s([^A-Za-z0-9_]|$)" % re.escape(switch), heading):
            return body
    return None


def _same_file(a, b):
    """inode identity when both paths exist: a hardlink of a file is that file.

    Path.resolve() follows symlinks but two names of one inode resolve to different paths, so a
    path comparison alone let a hardlink of the decision record pass as a proof of itself.
    """
    try:
        if os.path.samefile(str(a), str(b)):
            return True
    except OSError:
        pass
    return Path(a).resolve() == Path(b).resolve()


def _confined(raw, root, own):
    """the path a proof names, if it is inside the tree, is not the decision record itself, exists."""
    candidate = Path(raw)
    if candidate.is_absolute():
        return None, "an absolute path is not a path in this tree"
    base = Path(root).resolve()
    resolved = (base / candidate).resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        return None, "the path leaves the tree (%s)" % raw
    if _same_file(resolved, own):
        return None, "the decision record cannot be its own proof"
    if not resolved.is_file():
        return None, "no such file"
    return resolved, None


def _resolved_records(body, switch, root):
    """(records that resolve, the reasons the others do not)."""
    own = (Path(root) / PROOF_RECORD).resolve()
    good, bad = [], []
    for raw in RECORD_PATH_RE.findall(body):
        path, why = _confined(raw, root, own)
        if path is None:
            bad.append("%s: %s" % (raw, why))
            continue
        record = path.read_text(errors="replace")
        section = _switch_section(record, switch)
        if section is None:
            bad.append("%s: the record has no section headed by %s" % (raw, switch))
            continue
        if not _measurement_in_section(section):
            bad.append("%s: its section for %s states no measurement within the bar" % (raw, switch))
            continue
        good.append(raw)
    return good, bad


def proven_switches(record_text=None, root=None):
    """the switches whose section of the decision record resolves to a per-switch record."""
    root = repo_root() if root is None else Path(root)
    if record_text is None:
        record_text = (root / PROOF_RECORD).read_text()
    out = set()
    for name, body in proof_sections(record_text).items():
        if not _measurement_in_section(body):
            continue
        if _resolved_records(body, name, root)[0]:
            out.add(name)
    return out


def proof_findings(pins=None, record_text=None, root=None):
    """an audited pin that ships on must resolve to a proof in the decision record."""
    pins = PINS if pins is None else pins
    root = repo_root() if root is None else Path(root)
    if record_text is None:
        record_path = root / PROOF_RECORD
        if not record_path.is_file():
            return ["the proof record %s is missing: no lever can be pinned on" % PROOF_RECORD]
        record_text = record_path.read_text()
    sections_ = proof_sections(record_text)
    out = []
    for name, pin in sorted(pins.items()):
        if pin.value == 0 or name not in AUDITED:
            continue
        if name not in sections_:
            out.append("%s: pinned on (%d) and the record has no section for it - %s"
                       % (name, pin.value, PROOF_RULE))
            continue
        body = sections_[name]
        figures = [float(v) for v in NATS_RE.findall(body)]
        if any(v > PROOF_KL_LIMIT for v in figures):
            out.append("%s: the record's section states a KL of %s nats, worse than %s"
                       % (name, max(figures), PROOF_KL_LIMIT))
        elif not _measurement_in_section(body):
            out.append("%s: the record's section states no proof - %s" % (name, PROOF_RULE))
        good, bad = _resolved_records(body, name, root)
        if not good:
            out.append("%s: no record it names resolves (%s)" % (name, "; ".join(bad) or "none named"))
    return out


def value_findings(text, pins=None):
    """a value pin's number: the site must be there once, and the number it yields is the pin's."""
    pins = {n: p for n, p in (PINS if pins is None else pins).items() if isinstance(p, ValuePin)}
    flat = norm(text)
    out = []
    for name, pin in sorted(pins.items()):
        for site in pin.sites:
            n = flat.count(norm(site))
            if n != 1:
                out.append("%s: the recorded site %r occurs %d times" % (name, norm(site)[:70], n))
        m = re.search(norm(pin.value_re), flat)
        if m is None:
            out.append("%s: the site yields no default number any more (%s)" % (name, pin.value_re))
            continue
        if int(m.group(1)) != pin.value:
            out.append("%s: the tree ships %s, pinned %d (%s)" % (name, m.group(1), pin.value, pin.source))
    return out


def shipped_values(text):
    """switch -> the value the tree ships: a table row, the default a parse yields, or 0 while a
    parse holds its off form."""
    table = lever_table(text)
    proven = proven_switches()
    values = {}
    for name, pin in PINS.items():
        if isinstance(pin, ValuePin):
            flat = norm(text)
            m = re.search(norm(pin.value_re), flat)
            values[name] = int(m.group(1)) if m else None
        elif isinstance(pin, PrefillPin):
            if pin.patterns():
                # a shipped-on parse: the number it yields when the variable is unset. A parse whose
                # doors disagree yields a tuple, which no pin can equal.
                flat = norm(text)
                numbers = []
                for pattern in pin.patterns():
                    m = re.search(norm(pattern), flat)
                    numbers.append(int(m.group(1)) if m else None)
                values[name] = numbers[0] if all(n == numbers[0] for n in numbers) else tuple(numbers)
            elif pin.value != 0 and name in proven:
                values[name] = pin.value
            else:
                values[name] = 1 if prefill_findings(text, {name: pin}, proven) else 0
        else:
            values[name] = table.get(name)
    return values


def drift_findings(values, pins=None):
    """every pin's shipped value, against the value it is pinned at."""
    pins = PINS if pins is None else pins
    out = []
    for name in sorted(pins):
        pin = pins[name]
        actual = values.get(name)
        if actual is None:
            out.append("%s: not in the applied tree (renamed, dropped, or its parse moved)" % name)
            continue
        if actual != pin.value:
            out.append("%s: ships %s, pinned %d (%s)" % (name, actual, pin.value, pin.source))
    return out


class ShippedDefaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = applied_tree()
        cls.text = (cls.root / OPENCL).read_text()

    def test_audited_switch_ships_its_pinned_value(self):
        self.assertEqual(drift_findings(shipped_values(self.text), AUDITED), [])

    def test_frozen_switch_ships_its_frozen_value(self):
        self.assertEqual(drift_findings(shipped_values(self.text), FROZEN_SHIPPED), [])

    def test_value_sites_yield_the_pinned_number(self):
        self.assertEqual(value_findings(self.text), [])

    def test_the_resolver_body_beyond_its_table_is_the_contract(self):
        # the table pins the values; the body around them may force none: a named special case, a
        # constant, a string or a dropped env/table read there moves a lever with the table
        # unchanged, so the body is pinned as the contract too
        self.assertEqual(resolver_findings(self.text), [])

    def test_prefill_parses_are_exactly_the_pinned_ones(self):
        # the proven set is passed on the gate path too: a lever whose proof resolves is not excused
        # from its pin, and a lever without a proof is held to its off form (see prefill_findings)
        self.assertEqual(prefill_findings(self.text, proven=proven_switches()), [])

    def test_every_table_row_is_in_exactly_one_set(self):
        for name in sorted(lever_table(self.text)):
            self.assertIn(name, PINS, "%s has a shipped default and no pin: add it to AUDITED with its "
                                      "source, or to FROZEN_SHIPPED" % name)

    def test_the_audited_set_is_the_remaining_switch_names(self):
        # the nine G1 decode levers left this set on 19.12.2026 (operator head decision), their modes
        # pinned on 20.12.2026 (audit ruling): they are pinned in FROZEN_SHIPPED. What is left here is
        # the audited set: the three prefill levers the 2026-12-21 measurement proved on, and the five
        # switches still off unless proven
        self.assertEqual(set(AUDITED), {
            "GGML_OPENCL_CVT_FUSE", "GGML_OPENCL_F32MM_BM", "GGML_OPENCL_F32MM_GATE1",
            "GGML_OPENCL_HC_NORM_ROW",
            # the four the B2/B3 order decided: three off-unless-proven
            "GGML_OPENCL_FUSE_QK_NORM_ROPE", "GGML_OPENCL_GDN_RS_INTEL",
            "GGML_OPENCL_MV_Q8_ROWSPLIT_MC",
            # and the flat few-column product, whose numerics change the audit ruling of 20.12.2026
            # put behind its own switch at 0
            "GGML_OPENCL_MV_Q8_FLAT_MC",
        })
        self.assertEqual(len(AUDITED), 8, "eight switch names of the audited set")
        self.assertEqual({n for n, p in AUDITED.items() if p.value != 0},
                         {"GGML_OPENCL_CVT_FUSE", "GGML_OPENCL_F32MM_BM", "GGML_OPENCL_F32MM_GATE1",
                          "GGML_OPENCL_HC_NORM_ROW"},
                         "the audited set's shipped-on members changed without a decision")
        self.assertEqual(AUDITED_TO_ADD, (), "the place for the next names a decision delivers")

    def test_the_record_names_the_rule_and_the_scope(self):
        text = (repo_root() / PROOF_RECORD).read_text()
        self.assertIn("0.03 nats", text, "the record does not state the KL bar")
        self.assertIn("parity", text.lower(), "the record does not state token parity")
        for name in sorted(AUDITED):
            self.assertIn(name, text, "the record does not name %s, so no proof for it could live there"
                          % name)
        # the threshold switch is not an on/off and lives in its own table of the record
        self.assertIn("GGML_OPENCL_CONCAT_SMALL_MAX", text)
        self.assertIn("16384", text)
        # the record's proofs, read back: the set of switches whose sections resolve is exactly the
        # audited switches the tree ships on, so a proof added or dropped for another switch shows here
        self.assertEqual(proven_switches(),
                         {name for name, pin in AUDITED.items() if pin.value != 0},
                         "the record's proofs and the audited switches that ship on disagree: a proof "
                         "section belongs there with its record, and nothing else")

    def test_the_registry_names_every_audited_switch(self):
        rows = registry_rows((repo_root() / REGISTRY).read_text())
        for name in sorted(AUDITED):
            self.assertIn(name, rows, "the switch registry has no row for %s, so no proof for it could "
                                      "be recorded" % name)


class TheRule(unittest.TestCase):
    """the rule on synthetic values: off unless a recorded proof says otherwise."""

    def test_a_flip_without_a_proof_is_a_finding(self):
        # ROWSPLIT_MC has no proof on record, so a tree that ships it on is red
        values = {name: pin.value for name, pin in PINS.items()}
        values["GGML_OPENCL_MV_Q8_ROWSPLIT_MC"] = 1
        found = drift_findings(values, AUDITED)
        self.assertEqual(len(found), 1)
        self.assertIn("ships 1, pinned 0", found[0])

    def test_a_pinned_on_value_without_a_record_section_is_a_finding(self):
        pins = self._pins_with()
        found = proof_findings(pins=pins, record_text="# record\n\nno sections at all\n")
        self.assertEqual(len(found), 1)
        self.assertIn("no section for it", found[0])

    def test_the_record_missing_altogether_is_a_finding(self):
        pins = self._pins_with()
        out = proof_findings(pins=pins, record_text=None, root=Path("/nonexistent-tree"))
        self.assertEqual(len(out), 1)
        self.assertIn("is missing", out[0])

    def _tmp_root(self, files):
        """a throwaway tree holding the records a fixture names."""
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, text in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return root

    def test_a_proof_row_that_does_not_resolve_is_a_finding(self):
        pins = self._pins_with()
        record = ("### `GGML_OPENCL_F32MM_BM` - proven 2026-12-18\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: docs/no-such-record.md\n")
        root = self._tmp_root({})
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertEqual(len(found), 1)
        self.assertIn("no record it names resolves", found[0])
        self.assertIn("no such file", found[0])

    def test_a_record_that_exists_but_names_no_switch_is_a_finding(self):
        # existence is not a proof: the record has to be a record of THIS lever's measurement
        pins = self._pins_with()
        root = self._tmp_root({"CHANGELOG.md": "an unrelated change log entry\n"})
        record = ("### `GGML_OPENCL_F32MM_BM` - proven 2026-12-18\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: CHANGELOG.md\n")
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertEqual(len(found), 1)
        self.assertIn("no section headed by GGML_OPENCL_F32MM_BM", found[0])

    def test_a_whole_file_that_happens_to_carry_the_words_is_no_proof(self):
        # the reviewer's probe: the switch registry names every switch and states the rule, so a
        # whole-file substring match would accept it as a proof for any of them
        pins = self._pins_with()
        root = repo_root()
        record = ("### `GGML_OPENCL_F32MM_BM` - proven 2026-12-18\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: docs/switches.md\n")
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertTrue(found, "a file that merely names the switch and the rule passed as a proof")
        self.assertIn("no section headed by GGML_OPENCL_F32MM_BM", " ".join(found))
        self.assertNotIn("GGML_OPENCL_F32MM_BM", proven_switches(record_text=record, root=root))

    def test_a_path_that_leaves_the_tree_is_no_proof(self):
        pins = self._pins_with()
        root = self._tmp_root({"docs/ok.md":
                               "## GGML_OPENCL_F32MM_BM\ntoken parity: equal\nmean KL: 0.01 nats\n"})
        outside = Path(root).parent / "outside-record.md"
        outside.write_text("## GGML_OPENCL_F32MM_BM\ntoken parity: equal\nmean KL: 0.01 nats\n")
        self.addCleanup(outside.unlink)
        for spelling in ("../outside-record.md", str(outside)):
            record = ("### `GGML_OPENCL_F32MM_BM` - proven\ntoken parity: equal\nmean KL: 0.01 nats\n"
                      "record: %s\n" % spelling)
            found = proof_findings(pins=pins, record_text=record, root=root)
            self.assertTrue(found, "the path %r was accepted as a record in this tree" % spelling)

    def test_a_section_figure_worse_than_the_bar_is_a_finding(self):
        pins = self._pins_with()
        root = self._tmp_root({"docs/ok.md":
                               "## GGML_OPENCL_F32MM_BM\ntoken parity: equal\nmean KL: 0.01 nats\n"})
        record = ("### `GGML_OPENCL_F32MM_BM` - proven\ntoken parity: equal\nmean KL: 0.01 nats\n"
                  "a second row read 0.05 nats on another depth\nrecord: docs/ok.md\n")
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertTrue(found, "a section stating a figure worse than the bar passed")

    def test_the_decision_record_cannot_be_its_own_proof(self):
        # the same file under another spelling is still the same file
        pins = self._pins_with()
        text = "### `GGML_OPENCL_F32MM_BM` - proven\ntoken parity: equal\nmean KL: 0.01 nats\n"
        root = repo_root()
        for spelling in (str(PROOF_RECORD), "./" + str(PROOF_RECORD)):
            record = text + "record: %s\n" % spelling
            found = proof_findings(pins=pins, record_text=record, root=root)
            self.assertEqual(len(found), 1, "the record passed as its own proof via %r" % spelling)

    def test_a_hardlink_of_the_record_is_not_its_own_proof(self):
        # inode identity, not path identity: a hardlink resolves to its own path, so the old
        # resolved-path comparison let a clone of the decision record prove the record itself
        pins = self._pins_with()
        text = "### `GGML_OPENCL_F32MM_BM` - proven\ntoken parity: equal\nmean KL: 0.01 nats\n"
        root = self._tmp_root({str(PROOF_RECORD): text})
        link = root / "docs/record-clone.md"
        link.parent.mkdir(parents=True, exist_ok=True)
        os.link(str(root / PROOF_RECORD), str(link))
        self.assertTrue(_same_file(link, root / PROOF_RECORD),
                        "the probe did not build: the two names are not one inode")
        record = text + "record: docs/record-clone.md\n"
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertTrue(found, "a hardlink of the decision record passed as its own proof")
        self.assertTrue(any("cannot be its own proof" in f for f in found), found)
        self.assertNotIn("GGML_OPENCL_F32MM_BM", proven_switches(record_text=record, root=root))

    def test_a_hardlink_of_a_proof_record_still_resolves(self):
        # the check is against the decision record, not against hardlinks as such
        pins = self._pins_with()
        root = self._tmp_root({"docs/measurement-bm-tile.md":
                               "# the tile's measurement\n\n## GGML_OPENCL_F32MM_BM at 2,048 rows\n\n"
                               "token parity: identical ids to the baseline arm\nmean KL: 0.01 nats\n"})
        link = root / "docs/tile-clone.md"
        os.link(str(root / "docs/measurement-bm-tile.md"), str(link))
        record = ("### `GGML_OPENCL_F32MM_BM` - proven 2026-12-18\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: docs/tile-clone.md\n")
        self.assertEqual(proof_findings(pins=pins, record_text=record, root=root), [])

    def test_proving_any_audited_switch_works(self):
        # the fixtures are not tied to one name: a proof section and a record for ANY audited switch
        # resolve the same way - a false negative here would keep a proven lever off (TQ #367 (6))
        for name in sorted(AUDITED):
            with self.subTest(switch=name):
                pins = self._pins_with(name, 1)
                root = self._tmp_root({"docs/measurement-%s.md" % name.lower():
                                       proof_record_file(name)})
                record = decode_proof_section(name)
                self.assertEqual(proof_findings(pins=pins, record_text=record, root=root), [],
                                 "a valid proof for %s did not resolve" % name)
                self.assertEqual(proven_switches(record_text=record, root=root), {name})

    def test_strip_comments_splices_a_backslash_newline(self):
        # C's translation phase 2: a backslash-newline joins the next line into a // comment, so a
        # row under a '// ... \' line is commented to C and must not be code here (TQ #367 (1))
        for tail in ("\n", "\r\n"):
            text = '// fallback table: \\' + tail + '{ "GGML_OPENCL_TOPK_NIB", 1 },' + tail + 'real;\n'
            code, comments = _strip_comments(text)
            self.assertNotIn("GGML_OPENCL_TOPK_NIB", code,
                             "the spliced row was read as code: the parse and C disagree")
            self.assertTrue(any("GGML_OPENCL_TOPK_NIB" in c for c in comments),
                            "the spliced row was not kept as a comment")
            self.assertIn("real;", code, "the comment ran past the line that ends it")

    def test_a_section_stating_no_measurement_is_no_proof(self):
        # the audit record's off-decisions: 'The measurement. There is none in this record' and
        # 'Decision: off', while the 'what would reverse it' sentences name parity, KL and 0.03 nats,
        # which satisfied the lexical check alone (TQ #367 (2))
        audit = (repo_root() / "docs/audit-b2-b3-decisions.md").read_text()
        for name in ("GGML_OPENCL_GDN_RS_INTEL", "GGML_OPENCL_MV_Q8_ROWSPLIT_MC",
                     "GGML_OPENCL_FUSE_QK_NORM_ROPE"):
            section = _switch_section(audit, name)
            self.assertIsNotNone(section, "the audit record has no section for %s" % name)
            self.assertFalse(_measurement_in_section(section),
                             "%s: a section stating there is no measurement passed as a proof" % name)
        gdn = _switch_section(audit, "GGML_OPENCL_GDN_RS_INTEL")
        self.assertTrue(PARITY_RE.search(gdn) and KL_RE.search(gdn) and NATS_RE.search(gdn),
                        "the decoy wording changed: the cell no longer proves the point")

    def test_a_record_whose_section_states_no_measurement_is_no_proof(self):
        # the same decoy at the resolver: the decision record's section may fill the shape, but the
        # record it names must carry a measurement of its own, not the absence of one
        pins = self._pins_with("GGML_OPENCL_GDN_RS_INTEL", 1)
        record = ("### `GGML_OPENCL_GDN_RS_INTEL` - proven\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: docs/audit-b2-b3-decisions.md\n")
        root = repo_root()
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertTrue(found, "a record stating there is no measurement passed as a proof")
        self.assertNotIn("GGML_OPENCL_GDN_RS_INTEL",
                         proven_switches(record_text=record, root=root))

    def test_proof_sections_split_on_any_heading(self):
        # every heading closes the section above it, not only '### ': a bare heading carries no body,
        # and a section under a '## ' heading belongs to that heading's switch
        record = ("# the record\n\n## context\n\n### `GGML_OPENCL_CVT_FUSE` - proven\n"
                  "## `GGML_OPENCL_F32MM_BM` - proven\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: docs/ok.md\n")
        secs = proof_sections(record)
        self.assertIn("GGML_OPENCL_CVT_FUSE", secs)
        self.assertEqual(secs["GGML_OPENCL_CVT_FUSE"].strip(), "",
                         "a bare heading carried the section below it")
        self.assertIn("token parity", secs["GGML_OPENCL_F32MM_BM"])
        self.assertNotIn("GGML_OPENCL_F32MM_BM", secs["GGML_OPENCL_CVT_FUSE"])

    def test_a_bare_heading_cannot_borrow_a_later_sections_proof(self):
        # a '### <switch> - proven' heading with no body must not swallow a later section's record
        # path: the old parse split only on '### ', so the '## ' section below ran into it (TQ #367 (3))
        pins = self._pins_with("GGML_OPENCL_CVT_FUSE", 1)
        root = self._tmp_root({"docs/elsewhere.md":
                               "## GGML_OPENCL_CVT_FUSE\ntoken parity: equal\nmean KL: 0.01 nats\n"})
        record = ("### `GGML_OPENCL_CVT_FUSE` - proven\n"
                  "## the unrelated section\n\ntoken parity: equal\nmean KL: 0.01 nats\n"
                  "record: docs/elsewhere.md\n\n"
                  "### `GGML_OPENCL_F32MM_BM` - proven\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\n")
        found = proof_findings(pins=pins, record_text=record, root=root)
        self.assertTrue(found, "a bare heading swallowed a later section's record as its proof")
        self.assertNotIn("GGML_OPENCL_CVT_FUSE", proven_switches(record_text=record, root=root))

    def test_a_proof_backed_pin_is_allowed(self):
        pins = self._pins_with()
        root = self._tmp_root({"docs/measurement-bm-tile.md":
                               "# the tile's measurement\n\n## GGML_OPENCL_F32MM_BM at 2,048 rows\n\n"
                               "token parity: identical ids to the baseline arm\n"
                               "mean KL: 0.01 nats\n"})
        record = ("### `GGML_OPENCL_F32MM_BM` - proven 2026-12-18\n\ntoken parity: equal\n"
                  "mean KL: 0.01 nats\nrecord: docs/measurement-bm-tile.md\n")
        self.assertEqual(proof_findings(pins=pins, record_text=record, root=root), [])

    # the prefill shape: a prompt-side fusion has no decode KL of its own to compare, so its proof is
    # the prompt-side evidence - the byte compare, a KL against the all-off arm, the argmax agreement
    # and the answer set. The cells below are that shape, its four missing parts and the bar. The
    # fixtures name their switch, so a cell can be written against any audited name, not only the
    # tile's: proving another switch must not fail a synthetic test by spelling.
    def _prefill_record(self, switch="GGML_OPENCL_F32MM_BM"):
        return ("### `%s` - proven 2026-12-21\n\n"
                "arm: the lever, on the prefill graph, against the all-off baseline arm\n"
                "CHECK rows: 0 differing, every site\n"
                "mean KL: 0.0000 nats against the all-off baseline arm\n"
                "argmax agreement: 1.0000\n"
                "answers: byte-identical to the all-off arm\n"
                "record: docs/measurement-prefill.md\n" % switch)

    def _prefill_record_file(self, switch="GGML_OPENCL_F32MM_BM"):
        return ("# the prefill measurement\n\n## %s on the prefill graph\n\n"
                "arm: the prefill graph, against the all-off baseline arm\n"
                "CHECK rows: 0 differing, every site\n"
                "mean KL: 0.0000 nats against the all-off baseline arm\n"
                "argmax agreement: 1.0000\n"
                "answers: byte-identical to the all-off arm\n" % switch)

    def _prefill_root(self, switch="GGML_OPENCL_F32MM_BM"):
        return self._tmp_root({"docs/measurement-prefill.md": self._prefill_record_file(switch)})

    def _pins_with(self, on="GGML_OPENCL_F32MM_BM", value=1):
        """the audited pins at 0 (their off form) except the one a cell is about, which is pinned on."""
        pins = {}
        for name, pin in PINS.items():
            pins[name] = pin.repin(0) if name in AUDITED else pin
        pins[on] = PINS[on].repin(value)
        return pins

    def _repin_bm(self, value=1):
        return self._pins_with("GGML_OPENCL_F32MM_BM", value)

    def test_a_prefill_proof_is_a_proof(self):
        # a prefill fusion has no decode KL to state: its proof is the prompt-side measurement
        record = self._prefill_record()
        root = self._prefill_root()
        self.assertEqual(proof_findings(pins=self._repin_bm(), record_text=record, root=root), [])
        self.assertEqual(proven_switches(record_text=record, root=root), {"GGML_OPENCL_F32MM_BM"})

    def test_a_prefill_proof_resolves_for_any_audited_switch(self):
        # the shape is switch-independent: a proof for any audited name resolves the same way, so a
        # false negative here cannot keep a proven lever off
        for name in ("GGML_OPENCL_GDN_RS_INTEL", "GGML_OPENCL_CVT_FUSE", "GGML_OPENCL_HC_NORM_ROW"):
            with self.subTest(switch=name):
                root = self._prefill_root(name)
                record = self._prefill_record(name)
                pins = self._pins_with(name, 1)
                self.assertEqual(proof_findings(pins=pins, record_text=record, root=root), [],
                                 "a valid prefill proof for %s did not resolve" % name)
                self.assertEqual(proven_switches(record_text=record, root=root), {name})

    def test_a_prefill_section_without_the_byte_compare_is_no_proof(self):
        record = self._prefill_record().replace("CHECK rows: 0 differing, every site\n", "")
        self.assertTrue(proof_findings(pins=self._repin_bm(), record_text=record, root=self._prefill_root()),
                        "a prefill section without its CHECK rows passed as a proof")
        self.assertNotIn("GGML_OPENCL_F32MM_BM", proven_switches(record_text=record, root=self._prefill_root()))

    def test_a_prefill_section_with_a_differing_byte_is_no_proof(self):
        record = self._prefill_record().replace("CHECK rows: 0 differing, every site",
                                                "CHECK rows: 37 differing, every site")
        self.assertTrue(proof_findings(pins=self._repin_bm(), record_text=record, root=self._prefill_root()),
                        "CHECK rows with differing bytes passed as a proof")

    def test_a_prefill_section_without_its_kl_is_no_proof(self):
        record = self._prefill_record().replace("mean KL: 0.0000 nats against the all-off baseline arm\n", "")
        self.assertTrue(proof_findings(pins=self._repin_bm(), record_text=record, root=self._prefill_root()),
                        "a prefill section with no KL against the all-off arm passed as a proof")

    def test_a_prefill_section_with_an_argmax_below_the_bar_is_no_proof(self):
        record = self._prefill_record().replace("argmax agreement: 1.0000", "argmax agreement: 0.9850")
        self.assertTrue(proof_findings(pins=self._repin_bm(), record_text=record, root=self._prefill_root()),
                        "an argmax agreement more than a point below 1.0 passed as a proof")

    def test_a_prefill_section_without_the_answer_set_is_no_proof(self):
        record = self._prefill_record().replace("answers: byte-identical to the all-off arm\n", "")
        self.assertTrue(proof_findings(pins=self._repin_bm(), record_text=record, root=self._prefill_root()),
                        "a prefill section with no byte-identical answer set passed as a proof")

    def test_a_prefill_section_may_not_carry_a_kl_over_the_bar(self):
        # the prefill shape is not a door around the bar: a stated figure worse than 0.03 nats is no
        # proof, whichever shape the section otherwise fills
        record = self._prefill_record().replace(
            "record: docs/measurement-prefill.md",
            "a decode row read 0.05 nats on another depth\nrecord: docs/measurement-prefill.md")
        self.assertTrue(proof_findings(pins=self._repin_bm(), record_text=record, root=self._prefill_root()),
                        "a prefill section stating a KL worse than the bar passed")

    def test_a_decode_section_still_needs_its_kl_figure(self):
        # parity alone is not the decode proof: the KL figure is what carries the bar
        pins = self._pins_with()
        root = self._tmp_root({"docs/measurement-bm-tile.md":
                               "# the tile's measurement\n\n## GGML_OPENCL_F32MM_BM at 2,048 rows\n\n"
                               "token parity: identical ids to the baseline arm\n"})
        record = ("### `GGML_OPENCL_F32MM_BM` - proven 2026-12-18\n\ntoken parity: equal\n"
                  "record: docs/measurement-bm-tile.md\n")
        self.assertTrue(proof_findings(pins=pins, record_text=record, root=root),
                        "a decode section with no KL figure passed as a proof")

    def test_a_flat_mc_default_flip_is_a_finding(self):
        # the number the audit ruling of 20.12.2026 put behind its switch: a tree that ships it on fails
        values = {name: pin.value for name, pin in PINS.items()}
        values["GGML_OPENCL_MV_Q8_FLAT_MC"] = 8
        found = drift_findings(values, AUDITED)
        self.assertEqual(len(found), 1)
        self.assertIn("ships 8, pinned 0", found[0])

    def test_a_shipped_on_pin_is_judged_with_and_without_its_proof(self):
        # a lever that ships a default is judged by the parse it records, not excused by its proof:
        # the proof says why it may be on, the pin says what it has to look like
        text = "int f(void) { return 0; }"
        pins = {"GGML_OPENCL_F32MM_BM": PINS["GGML_OPENCL_F32MM_BM"].repin(1)}
        self.assertNotEqual(prefill_findings(text, pins), [])
        self.assertNotEqual(prefill_findings(text, pins, proven={"GGML_OPENCL_F32MM_BM"}), [],
                            "a proven lever's parse went unread")

    def test_a_prefill_default_flip_is_a_finding(self):
        # the kill switch the operator's ruling left in place: a tree that ships the lever off fails
        text = (applied_tree() / OPENCL).read_text()
        for old, new in (("g_cvtf_mask = e != nullptr ? atoi(e) : 7;",
                          "g_cvtf_mask = e != nullptr ? atoi(e) : 0;"),
                         ("static const int    fbm_v  = fbm_e  != nullptr ? atoi(fbm_e) : 1;",
                          "static const int    fbm_v  = fbm_e  != nullptr ? atoi(fbm_e) : 0;"),
                         ("const int    g1_v = g1_e != nullptr ? atoi(g1_e) : 1;",
                          "const int    g1_v = g1_e != nullptr ? atoi(g1_e) : 0;"),
                         ("static const int    hcr_v = hcr_e != nullptr ? atoi(hcr_e) : 1;",
                          "static const int    hcr_v = hcr_e != nullptr ? atoi(hcr_e) : 0;")):
            mutated = text.replace(old, new)
            self.assertNotEqual(mutated, text, "the mutation did not apply: the parse moved")
            found = prefill_findings(mutated)
            self.assertTrue(found, "a prefill lever flipped back to off still passed its pin (%s)" % new)
        values = {n: p.value for n, p in PINS.items()}
        values["GGML_OPENCL_CVT_FUSE"] = 0
        self.assertIn("ships 0, pinned 7", drift_findings(values, AUDITED)[0])

    def test_a_missing_switch_is_a_finding(self):
        values = {name: pin.value for name, pin in PINS.items()}
        del values["GGML_OPENCL_TOPK_NIB"]
        self.assertIn("not in the applied tree", drift_findings(values)[0])

    def test_a_frozen_switch_is_not_held_to_the_rule(self):
        # the off-unless-proven rule reads AUDITED only: a frozen shipped row keeps its value
        self.assertNotIn("GGML_OPENCL_CONCAT_SMALL_MAX", AUDITED)
        self.assertTrue(isinstance(FROZEN_SHIPPED["GGML_OPENCL_CONCAT_SMALL_MAX"], ValuePin))
        self.assertEqual(proof_findings(), [])


class Mutations(unittest.TestCase):
    """the two ways a prefill pin could pass while the lever is on: a widened condition and a
    later write of the variable. Both are red cells against the applied tree."""

    @classmethod
    def setUpClass(cls):
        cls.text = (applied_tree() / OPENCL).read_text()

    def test_a_widened_condition_is_a_finding(self):
        old = "if (bm_v != 0) {"
        mutated = self.text.replace(old, "if (bm_v != 0 || true) {")
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the parse text moved")
        found = prefill_findings(mutated)
        self.assertTrue(found, "a condition with an added operand still passed the pin")
        self.assertTrue(any("F32MM_BM" in f for f in found), found)

    def test_the_gate_path_hands_the_proven_set_to_the_parse_check(self):
        # the gate cell's own call must hand the proven set to the check, so a proven lever's parse
        # is read against what the proof allows; the pin itself never stops being checked
        source = Path(__file__).read_text()
        call = "self.assertEqual(prefill_findings(self.text, proven=proven_switches()), [])"
        self.assertIn(call, source,
                      "the tree cell calls prefill_findings without the proven set, so the check "
                      "cannot tell a proven lever's parse from an unproven one")
        pins = {"GGML_OPENCL_F32MM_BM": PINS["GGML_OPENCL_F32MM_BM"].repin(1)}
        widened = self.text.replace("if (bm_v != 0) {", "if (bm_v != 0 || true) {")
        self.assertNotEqual(widened, self.text, "the mutation did not apply: the parse moved")
        self.assertTrue(prefill_findings(widened, pins), "a widened parse was not reported")
        self.assertTrue(prefill_findings(widened, pins, proven=frozenset({"GGML_OPENCL_F32MM_BM"})),
                        "a proven lever's widened parse went unreported")

    def test_a_post_hoc_default_write_is_a_finding(self):
        old = "g_cvtf_mask = e != nullptr ? atoi(e) : 7;"
        mutated = self.text.replace(
            old, old + " if (g_cvtf_mask == 7) g_cvtf_mask = 0;")
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the parse text moved")
        found = prefill_findings(mutated)
        self.assertTrue(found, "a second write of the parsed variable still passed the pin")
        self.assertTrue(any("CVT_FUSE" in f for f in found), found)

    def test_a_second_read_of_the_switch_is_a_finding(self):
        old = 'const char * g1_e = getenv("GGML_OPENCL_F32MM_GATE1");'
        mutated = self.text.replace(
            old, old + '\n            if (getenv("GGML_OPENCL_F32MM_GATE1")) { }')
        found = prefill_findings(mutated)
        self.assertTrue(found, "a second parse of the switch still passed the pin")

    def test_a_decoy_initializer_in_a_comment_is_a_finding(self):
        # the reviewer's probe: a comment carrying the table in front of the function, and the real
        # row flipped - a parse that searches the file instead of the body reads the decoy
        body = self.text[self.text.index("static int ggml_cl_lever_default"):]
        rows = sorted((name, pin.value) for name, pin in PINS.items())[:3]
        decoy = "// d[] = { " + ", ".join('{ "%s", %d }' % (n, v) for n, v in rows) + " }\n"
        flipped = body.replace('{ "GGML_OPENCL_TOPK_NIB", 2 }', '{ "GGML_OPENCL_TOPK_NIB", 1 }', 1)
        mutated = self.text[:self.text.index("static int ggml_cl_lever_default")] + decoy + flipped
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the table moved")
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def test_an_unbalanced_brace_in_a_comment_does_not_truncate_the_table(self):
        # a brace inside a comment closes nothing; counting braces in raw text would cut the table
        # short and report the levers behind the cut as absent
        old = '{ "GGML_OPENCL_ROUTER_TAIL1", 2 }'
        mutated = self.text.replace(old, old + " /* } */", 1)
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the row moved")
        table = lever_table(mutated)
        self.assertEqual(set(table), set(lever_table(self.text)),
                         "a comment's brace truncated the table")

    def test_a_row_behind_a_preprocessor_conditional_is_a_finding(self):
        # a region the parse cannot model is a failure, not a skip
        old = '{ "GGML_OPENCL_KQ_RED_SPLIT", 1 }'
        mutated = self.text.replace(old, "#if 0\n" + old + "\n#endif", 1)
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the row moved")
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def test_an_unreadable_table_row_is_a_finding(self):
        # an entry the parser cannot read must fail, not be skipped: C would evaluate it, and the
        # first row wins there, so a skipped row can be a lever's real default
        old = '{ "GGML_OPENCL_TOPK_NIB", 2 }'
        mutated = self.text.replace(old, '{ "GGML_OPENCL_TOPK_NIB", 0x2 }, ' + old, 1)
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the row moved")
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def test_a_block_commented_row_is_a_finding(self):
        # a row inside a block comment is not a row to C; the tree must not carry a lever default
        # in one, because the value a reader sees would not be the value the build runs
        old = '{ "GGML_OPENCL_FUSE_SHEXP2", 2 }'
        mutated = self.text.replace(old, "/* " + old + " */", 1)
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the row moved")
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def test_a_duplicate_table_row_is_a_finding(self):
        old = '{ "GGML_OPENCL_TOPK_NIB", 2 }'
        mutated = self.text.replace(old, old + ', { "GGML_OPENCL_TOPK_NIB", 1 }')
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def test_a_commented_table_row_is_a_finding(self):
        old = '{ "GGML_OPENCL_KQ_RED_SPLIT", 1 }'
        mutated = self.text.replace(old, '// { "GGML_OPENCL_KQ_RED_SPLIT", 2 }')
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the row moved")
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def test_a_row_under_a_spliced_comment_is_a_finding(self):
        # the reviewer's probe (TQ #367 (1)): C splices a backslash-newline into the // comment, so
        # the row below a '// ... \' line is commented to C; the old parse ended the comment at the
        # raw newline, read the row as the shipped table and the cell stayed green while C returned
        # the fallback
        old = '{ "GGML_OPENCL_TOPK_NIB", 2 }'
        mutated = self.text.replace(old, "// fallback table: \\\n" + old, 1)
        self.assertNotEqual(mutated, self.text, "the mutation did not apply: the row moved")
        with self.assertRaises(AssertionError):
            lever_table(mutated)

    def _resolver_mutated(self, old, new):
        # a mutation inside ggml_cl_lever_default's body, with the table left untouched
        start = self.text.index("static int ggml_cl_lever_default")
        end = self.text.index("\n}", start) + 2
        region = self.text[start:end]
        mutated = region.replace(old, new, 1)
        self.assertNotEqual(mutated, region, "the mutation did not apply: the resolver moved")
        return self.text[:start] + mutated + self.text[end:]

    def test_a_resolver_special_case_forcing_a_lever_on_is_a_finding(self):
        # the table unchanged, the body forcing the lever: a named special case before the lookup
        # (TQ #367 (4))
        mutated = self._resolver_mutated(
            "    const char * e = getenv(name);",
            '    if (strcmp(name, "GGML_OPENCL_FUSE_QK_NORM_ROPE") == 0) return 1;\n'
            "    const char * e = getenv(name);")
        self.assertEqual(lever_table(mutated), lever_table(self.text),
                         "the probe changed the table too")
        found = resolver_findings(mutated)
        self.assertTrue(found, "a resolver special case forcing a lever on passed the gate")
        self.assertTrue(any("FUSE_QK_NORM_ROPE" in f for f in found), found)

    def test_a_flipped_resolver_fallback_is_a_finding(self):
        # the table unchanged, the fallback flipped: an unknown name now answers on
        mutated = self._resolver_mutated("    return 0;", "    return 1;")
        self.assertEqual(lever_table(mutated), lever_table(self.text),
                         "the probe changed the table too")
        found = resolver_findings(mutated)
        self.assertTrue(found, "a flipped resolver fallback passed the gate")

    def test_a_dropped_resolver_env_door_is_a_finding(self):
        # the table unchanged, the environment door dropped: the =0 kill switch would stop working
        mutated = self._resolver_mutated("    const char * e = getenv(name);",
                                         "    const char * e = nullptr;")
        self.assertEqual(lever_table(mutated), lever_table(self.text),
                         "the probe changed the table too")
        found = resolver_findings(mutated)
        self.assertTrue(found, "a resolver that no longer reads the environment passed the gate")

    def test_a_dropped_resolver_table_read_is_a_finding(self):
        # the table unchanged, the lookup's row read dropped: the resolver would answer 0 for every
        # name, flipping every shipped-on lever with the table untouched
        mutated = self._resolver_mutated("            return d[i].second;", "            continue;")
        self.assertEqual(lever_table(mutated), lever_table(self.text),
                         "the probe changed the table too")
        found = resolver_findings(mutated)
        self.assertTrue(found, "a resolver that no longer returns the table's row passed the gate")


if __name__ == "__main__":
    unittest.main()