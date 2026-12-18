"""The OpenCL decode levers' shipped defaults are the gate's, not the code's.

`ggml_cl_lever_default` in ggml-opencl.cpp is the one place a lever's default lives; every
lever site parses the switch through it. The catalogue tests (tests/test-opencl-fusions.cpp,
Tests/python/test_fuse_qk_norm_rope.py's table read) cannot hold a default: they follow
whatever the table says, so a flip rewrites the expectation and the gate passes. This cell
holds the approved value instead - a flip, or a new lever, fails the build until the table
below names the gate row that approved it.

The approval record is the intake-laminar gate verdict (INT-LAM-VERDICT.md):

  * decision 1: only `id2_tile_32x16` and `fa_mcls_gate` ship default-on. Neither is a row of
    this table (the id2 tile is a compile-time shape, the class-map rule is n_kv >= 20480 in
    ggml-opencl-fa-mcls-route.h), so no row here is default-on on that decision's account.
  * decision 2: "Keep opt-in: all 16 other table levers".
  * decision 3: "Never promote without a CHECK row" - the levers whose Qwen4 trace row is NO
    (pick_wide, idx_pad_sg, kq_gu_split, kq_red_split, kq_red_tail1, topk_nib), the two whose
    per-lever proof does not exist (router_red1, router_tail1: the fused-router CHECK is not
    the bit), and shexp_gate_red1, whose CHECK was cut.

So the nine levers the verdict rules on are pinned at 0 (unset is off, a value turns the lever
on). The other rows of the table are older than this gate and not ruled on by it; they are
pinned at the value the tree carries, so that moving one of them is a deliberate edit here
with a named source, not a silent side effect of a patch.

Device-free: the table is source text of the applied tree (LLAMA_SRC), no card, no OpenCL.
The launch side of every one of these levers is the card's (the gate's rows in the window
record), never this cell.
"""
import os
import re
import unittest
from pathlib import Path

# switch -> (value with nothing set in the environment, where that value is approved)
APPROVED = {
    # int-lam verdict decision 2/3: keep opt-in (six trace rows NO, two with no per-lever
    # proof, one with its CHECK cut). Unset must be off.
    "GGML_OPENCL_TOPK_NIB":         (0, "int-lam verdict: trace row NO, keep opt-in"),
    "GGML_OPENCL_PICK_WIDE":        (0, "int-lam verdict: trace row NO, keep opt-in"),
    "GGML_OPENCL_IDX_PAD_SG":       (0, "int-lam verdict: trace row NO, keep opt-in"),
    "GGML_OPENCL_KQ_GU_SPLIT":      (0, "int-lam verdict: trace row NO, keep opt-in"),
    "GGML_OPENCL_KQ_RED_SPLIT":     (0, "int-lam verdict: trace row NO, keep opt-in"),
    "GGML_OPENCL_KQ_RED_TAIL1":     (0, "int-lam verdict: trace row NO, keep opt-in"),
    "GGML_OPENCL_ROUTER_RED1":      (0, "int-lam verdict: no per-lever proof, never promote"),
    "GGML_OPENCL_ROUTER_TAIL1":     (0, "int-lam verdict: no per-lever proof, never promote"),
    "GGML_OPENCL_SHEXP_GATE_RED1":  (0, "int-lam verdict: CHECK CUT, keep opt-in"),
    # older than the int-lam gate, not ruled on by it: pinned at the value the series carries
    "GGML_OPENCL_FUSE_SHEXP2":      (2, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_MV_Q8_R5G":        (11, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_MV_Q8_R5G_NR":     (2, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_GDN_CONV":    (2, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FA_SPLIT_GQA":     (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FA_MERGE_PIPE":    (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FA_LIST":          (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_TOPK_SLM":         (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_IDX_Q8":      (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_FWHT_SET_ROWS": (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_IDX_PAD":     (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_IDX_POOL":    (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_IDX_NORM_ROPE": (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_FWHT_GATE":   (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FWHT_SG":          (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_QK_NORM_ROPE": (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_MOE_DOWN_RED": (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_TOPK_QUANT":  (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_ROUTER_TOPK": (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_MOE_GU_IQ":   (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_KQ_RL":            (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_GDN_GRF128":       (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_GDN_CPY1":    (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_FUSE_GDN_OUT":     (1, "before the int-lam gate, not ruled on by it"),
    "GGML_OPENCL_TOPK_SCAN":        (1, "before the int-lam gate, not ruled on by it"),
}

TABLE_RE = re.compile(r"static int ggml_cl_lever_default\(const char \* name\) \{(.*?)\n\}",
                      re.S)
ENTRY_RE = re.compile(r'\{\s*"([A-Z0-9_]+)"\s*,\s*(-?\d+)\s*\}')


def _llama_root():
    raw = os.environ.get("LLAMA_SRC")
    if not raw:
        raise unittest.SkipTest("LLAMA_SRC is unset: the patched llama tree is not available")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / "ggml" / "src" / "ggml-opencl" / "ggml-opencl.cpp").exists():
            return cand
    raise unittest.SkipTest("LLAMA_SRC has no ggml-opencl/ggml-opencl.cpp: the tree lacks the series")


def lever_table():
    """name -> shipped default, read out of the applied tree's ggml_cl_lever_default."""
    text = (_llama_root() / "ggml" / "src" / "ggml-opencl" / "ggml-opencl.cpp").read_text()
    m = TABLE_RE.search(text)
    if m is None:
        raise AssertionError("ggml_cl_lever_default is not in ggml-opencl.cpp")
    pairs = ENTRY_RE.findall(m.group(1))
    if not pairs:
        raise AssertionError("ggml_cl_lever_default's table parsed to nothing")
    return {name: int(value) for name, value in pairs}


class LeverDefaults(unittest.TestCase):
    """The shipped default of every lever against the gate's approval."""

    def setUp(self):
        self.table = lever_table()

    def test_every_approved_lever_has_the_approved_default(self):
        for switch, (approved, why) in sorted(APPROVED.items()):
            with self.subTest(switch=switch):
                self.assertIn(switch, self.table,
                              "%s is in the approved table but no longer in "
                              "ggml_cl_lever_default" % switch)
                self.assertEqual(self.table[switch], approved,
                                 "%s: approved %d (%s)" % (switch, approved, why))

    def test_no_lever_is_missing_from_the_approved_table(self):
        # a new lever starts with a row here: its default is a decision with a source, not
        # whatever the patch that added it happened to write
        for switch in sorted(self.table):
            self.assertIn(switch, APPROVED,
                          "%s has a shipped default and no approved row in this table: add one "
                          "naming the gate that approved it" % switch)

    def test_the_gate_rules_on_the_nine(self):
        # the nine the verdict names are exactly the nine rows it keeps opt-in; a row that
        # claims the verdict's approval while the verdict does not name it is not a gate row
        verdict_rows = {s for s, (_, why) in APPROVED.items() if why.startswith("int-lam verdict")}
        self.assertEqual(verdict_rows, {
            "GGML_OPENCL_TOPK_NIB", "GGML_OPENCL_PICK_WIDE", "GGML_OPENCL_IDX_PAD_SG",
            "GGML_OPENCL_KQ_GU_SPLIT", "GGML_OPENCL_KQ_RED_SPLIT", "GGML_OPENCL_KQ_RED_TAIL1",
            "GGML_OPENCL_ROUTER_RED1", "GGML_OPENCL_ROUTER_TAIL1", "GGML_OPENCL_SHEXP_GATE_RED1",
        })


if __name__ == "__main__":
    unittest.main()