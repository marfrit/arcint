#!/usr/bin/env python3
''''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""A decode or prefill lever ships off unless a proof for flipping it is on record.

The rule (B6): OFF BY DEFAULT, ON ONLY IF PROVEN. A lever may ship default-on only when it is
measured to gain speed with correctness intact - token parity on the served prompts and mean KL no
more than 0.03 nats worse than the baseline arm on the decode path. Where such a proof goes:

  %s

So the value here is not "off forever": it is "off until a proof exists", and flipping a switch
means editing this table with the proof that justifies it. A flip without one fails the build.

Scope: the twelve levers under audit. Eleven of their switches are decode switches of
ggml_cl_lever_default (the nine the intake-laminar gate kept opt-in: topk_nib, pick_wide,
idx_pad_sg, kq_gu_split, kq_red_split, kq_red_tail1, router_red1, router_tail1, shexp_gate_red1),
and four are prefill switches parsed straight from the environment (CVT_FUSE, and the two switches
of the F32MM tile lever, BM and GATE1, and HC_NORM_ROW) - thirteen switch names for twelve levers.
Everything else the table carries is out of this decision's scope and pinned at the value the
series ships, so a move there is also a deliberate edit with a source, never a silent side effect.

The catalogue-style cells cannot hold a default (they follow whatever the code says); this one
holds the approved value. Device-free: the levers are read out of the applied tree (LLAMA_SRC),
no card, no OpenCL compiler. Which levers actually launch, and how they price, is the card's -
never this cell.
"""
import os
import re
import unittest
from pathlib import Path

PROOF_RECORD = (
    "a speed measurement with token parity on the served prompts and mean KL no more than 0.03 nats "
    "worse than the baseline arm on the decode path, recorded with the window that produced it and "
    "cited in the switch registry (docs/switches.md)"
)

OPENCL = Path("ggml/src/ggml-opencl/ggml-opencl.cpp")
TABLE_RE = re.compile(r"static int ggml_cl_lever_default\(const char \* name\) \{(.*?)\n\}", re.S)
ENTRY_RE = re.compile(r'\{\s*"([A-Z0-9_]+)"\s*,\s*(-?\d+)\s*\}')


class Pin:
    """one switch: the value it ships, where that value comes from, and what a flip must name."""

    __slots__ = ("value", "source", "site", "proof")

    def __init__(self, value, source, site=None, proof=None):
        self.value = value
        self.source = source
        self.site = site      # a prefill switch: the parse text that is its off-when-unset shape
        self.proof = proof    # a non-zero value must carry where its proof is recorded


KEEP = "B6: off unless a proof is on record"
GATE = "int-lam verdict: keep opt-in"

PINS = {
    # --- the audit's twelve, decode half: off, each with the gate row that says why
    "GGML_OPENCL_TOPK_NIB":        Pin(0, GATE + " (trace row NO)"),
    "GGML_OPENCL_PICK_WIDE":       Pin(0, GATE + " (trace row NO)"),
    "GGML_OPENCL_IDX_PAD_SG":      Pin(0, GATE + " (trace row NO)"),
    "GGML_OPENCL_KQ_GU_SPLIT":     Pin(0, GATE + " (trace row NO)"),
    "GGML_OPENCL_KQ_RED_SPLIT":    Pin(0, GATE + " (trace row NO)"),
    "GGML_OPENCL_KQ_RED_TAIL1":    Pin(0, GATE + " (trace row NO)"),
    "GGML_OPENCL_ROUTER_RED1":     Pin(0, GATE + " (no per-lever proof)"),
    "GGML_OPENCL_ROUTER_TAIL1":    Pin(0, GATE + " (no per-lever proof)"),
    "GGML_OPENCL_SHEXP_GATE_RED1": Pin(0, GATE + " (CHECK cut)"),

    # --- the audit's twelve, prefill half: off in their own parse, pinned by that text
    "GGML_OPENCL_CVT_FUSE":        Pin(0, KEEP, site='g_cvtf_mask = e != nullptr ? atoi(e) : 0;'),
    "GGML_OPENCL_F32MM_BM":        Pin(0, KEEP, site="bm_e != nullptr && atoi(bm_e) != 0"),
    "GGML_OPENCL_F32MM_GATE1":     Pin(0, KEEP, site="g1_e != nullptr && atoi(g1_e) != 0"),
    "GGML_OPENCL_HC_NORM_ROW":     Pin(0, KEEP,
                                       site='getenv("GGML_OPENCL_HC_NORM_ROW"); return e != nullptr && atoi(e) != 0;'),

    # --- out of this decision's scope: pinned at what the series ships, no proof asked
    "GGML_OPENCL_FUSE_SHEXP2":      Pin(2, "out of scope: the value the series ships"),
    "GGML_OPENCL_MV_Q8_R5G":        Pin(11, "out of scope: the value the series ships"),
    "GGML_OPENCL_MV_Q8_R5G_NR":     Pin(2, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_GDN_CONV":    Pin(2, "out of scope: the value the series ships"),
    "GGML_OPENCL_FA_SPLIT_GQA":     Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FA_MERGE_PIPE":    Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FA_LIST":          Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_TOPK_SLM":         Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_Q8":      Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_FWHT_SET_ROWS": Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_PAD":     Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_POOL":    Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_IDX_NORM_ROPE": Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_FWHT_GATE":   Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FWHT_SG":          Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_QK_NORM_ROPE": Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_MOE_DOWN_RED": Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_TOPK_QUANT":  Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_ROUTER_TOPK": Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_MOE_GU_IQ":   Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_KQ_RL":            Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_GDN_GRF128":       Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_GDN_CPY1":    Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_FUSE_GDN_OUT":     Pin(1, "out of scope: the value the series ships"),
    "GGML_OPENCL_TOPK_SCAN":        Pin(1, "out of scope: the value the series ships"),
}

# the levers under audit: thirteen switches, twelve levers (the F32MM tile is two switches)
AUDITED = {name for name, pin in PINS.items() if pin.source.startswith((GATE, KEEP))}

# a switch whose parse says "on unless the environment says 0": the shapes a flip to default-on takes
FLIP_SHAPES = (
    r'getenv\("%s"\)\s*==\s*nullptr\s*\|\|',
    r'getenv\("%s"\)\s*!=\s*nullptr\s*\?\s*atoi\([^)]*\)\s*:\s*(?:1|true)\b',
)


def _llama_root():
    raw = os.environ.get("LLAMA_SRC")
    if not raw:
        raise unittest.SkipTest("LLAMA_SRC is unset: the patched llama tree is not available")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / OPENCL).exists():
            return cand
    raise unittest.SkipTest("LLAMA_SRC has no ggml-opencl/ggml-opencl.cpp: the tree lacks the series")


def lever_table(text):
    """name -> shipped default, read out of ggml_cl_lever_default."""
    m = TABLE_RE.search(text)
    if m is None:
        raise AssertionError("ggml_cl_lever_default is not in ggml-opencl.cpp")
    pairs = ENTRY_RE.findall(m.group(1))
    if not pairs:
        raise AssertionError("ggml_cl_lever_default's table parsed to nothing")
    return {name: int(value) for name, value in pairs}


def shipped_values(text):
    """switch -> the value the tree ships; a prefill switch is 1 when its parse runs by default."""
    table = lever_table(text)
    values = {}
    for name, pin in PINS.items():
        if pin.site is None:
            if name in table:
                values[name] = table[name]
            continue
        if name not in text:
            continue
        flipped = any(re.search(shape % re.escape(name), text) for shape in FLIP_SHAPES)
        off_shape = pin.site.replace("\n", r"\s*") in re.sub(r"\s+", " ", text)
        values[name] = 0 if off_shape and not flipped else 1
    return values


def pin_findings(values, pins=None, audited=None):
    """what is wrong with the values the tree ships; [] when the pins hold."""
    pins = PINS if pins is None else pins
    audited = AUDITED if audited is None else audited
    out = []
    for name in sorted(pins):
        pin = pins[name]
        actual = values.get(name)
        if actual is None:
            out.append("%s: not in the applied tree (renamed, dropped, or its parse moved)" % name)
            continue
        if actual != pin.value:
            out.append("%s: ships %s, pinned %d (%s)" % (name, actual, pin.value, pin.source))
        if name in audited and pin.value != 0 and not pin.proof:
            out.append("%s: pinned on without a proof on record (%s)" % (name, PROOF_RECORD))
    return out


class ShippedDefaults(unittest.TestCase):
    def setUp(self):
        self.text = (_llama_root() / OPENCL).read_text()
        self.values = shipped_values(self.text)

    def test_every_pinned_switch_ships_the_pinned_value(self):
        self.assertEqual(pin_findings(self.values), [])

    def test_no_lever_of_the_table_is_missing_from_the_pins(self):
        # a new lever starts with a pin: its default is a decision with a source, not whatever the
        # patch that added it happened to write
        for name in sorted(lever_table(self.text)):
            self.assertIn(name, PINS, "%s has a shipped default and no pin: add one naming the "
                                       "proof or the gate that keeps it off" % name)

    def test_the_audited_set_is_the_twelve_levers(self):
        self.assertEqual(AUDITED, {
            # nine decode switches
            "GGML_OPENCL_TOPK_NIB", "GGML_OPENCL_PICK_WIDE", "GGML_OPENCL_IDX_PAD_SG",
            "GGML_OPENCL_KQ_GU_SPLIT", "GGML_OPENCL_KQ_RED_SPLIT", "GGML_OPENCL_KQ_RED_TAIL1",
            "GGML_OPENCL_ROUTER_RED1", "GGML_OPENCL_ROUTER_TAIL1", "GGML_OPENCL_SHEXP_GATE_RED1",
            # three prefill levers: CVT_FUSE, the F32MM tile (BM and GATE1), HC_NORM_ROW
            "GGML_OPENCL_CVT_FUSE", "GGML_OPENCL_F32MM_BM", "GGML_OPENCL_F32MM_GATE1",
            "GGML_OPENCL_HC_NORM_ROW",
        })
        self.assertEqual(len(AUDITED), 13, "thirteen switch names for twelve levers")

    def test_no_prefill_switch_has_a_default_on_shape(self):
        # the prefill levers are not rows of ggml_cl_lever_default; their parse is where they can be
        # flipped, so the shapes a flip takes are checked directly
        for name, pin in PINS.items():
            if pin.site is None:
                continue
            for shape in FLIP_SHAPES:
                self.assertIsNone(re.search(shape % re.escape(name), self.text),
                                  "%s has a default-on parse (%s)" % (name, shape))


class TheRule(unittest.TestCase):
    """the rule itself, on synthetic values: off by default, on only with a proof on record."""

    def test_a_flip_without_a_proof_is_a_finding(self):
        values = {name: pin.value for name, pin in PINS.items()}
        values["GGML_OPENCL_F32MM_BM"] = 1
        self.assertEqual(len(pin_findings(values)), 1)
        self.assertIn("ships 1, pinned 0", pin_findings(values)[0])

    def test_a_pinned_on_value_with_a_proof_is_allowed(self):
        # the rule is "off until proven", not "off forever": an entry may be turned on by naming the
        # measurement that justifies it
        pins = dict(PINS)
        pins["GGML_OPENCL_F32MM_BM"] = Pin(1, KEEP, site=PINS["GGML_OPENCL_F32MM_BM"].site,
                                           proof="window <label>: token parity, KL within 0.03 nats")
        values = {name: pin.value for name, pin in pins.items()}
        values["GGML_OPENCL_F32MM_BM"] = 1
        self.assertEqual(pin_findings(values, pins=pins), [])

    def test_a_pinned_on_value_without_a_proof_is_a_finding(self):
        pins = dict(PINS)
        pins["GGML_OPENCL_CVT_FUSE"] = Pin(1, KEEP, site=PINS["GGML_OPENCL_CVT_FUSE"].site)
        values = {name: pin.value for name, pin in pins.items()}
        values["GGML_OPENCL_CVT_FUSE"] = 1
        found = pin_findings(values, pins=pins)
        self.assertEqual(len(found), 1)
        self.assertIn("without a proof on record", found[0])

    def test_a_missing_switch_is_a_finding(self):
        values = {name: pin.value for name, pin in PINS.items()}
        del values["GGML_OPENCL_TOPK_NIB"]
        self.assertIn("not in the applied tree", pin_findings(values)[0])


if __name__ == "__main__":
    unittest.main()