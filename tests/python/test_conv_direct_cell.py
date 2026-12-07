"""Patch 0295's device-free site cell: GGML_OPENCL_DYN_CONV=direct read by the model's own reader site.

In the direct layout every conv site of Inkling 2 Mini (the K and V convolutions, the attention-post and the FFN-post
ones) becomes one GGML_OP_DYN_CONV that reads cur and the history where they lie, when the switch reads `direct` AND
the layer's backend declares the op (GGML_DYN_CONV_CAPABILITY_PROC through its registry). Every other layer keeps the
chain node for node, and the model says why in one line a process, the line item C3 prints for the same guard:
DOWNGRADE src=llama op=DYN_CONV path=chain reason=layer-backend device=<name>. The switch is read through patch 0274's
helper: `direct` is the switch's own mode word, in any letter case; any other text that is no value is one WARN and
then the unset value (off).

The binary is the patched tree's own tests/test-llama-archs.cpp in its --dyn-conv-cell mode (item C3's): the tiny
inkling2_loop model with no device (every layer the CPU's, whose registry declares no such capability), a graph
reserved at 1, 4 and 16 rows, and for each the count of DYN_CONV, SSM_CONV, CONT and MUL nodes, the node count and a
signature of the node sequence; then every line of the run that names the op or the switch. One process is one text.

What a CPU shows: the mode word in its spellings, the model's refusal on a layer without the capability, and the
chain unchanged node for node. What it cannot show: a layer whose backend declares the op. That is the same mode run
with -b <the OpenCL device> on the card, where every site is the op (the card rows).

Red at the 0295 commit by design: test_direct, test_DIRECT and test_Direct (no refusal line: the model reads the
mode word as off until 0296), three of the four; test_unknown_directs is green (the helper's WARN names the new word
from 0295 on).
"""
import os
import re
import subprocess
import unittest

ROWS = (1, 4, 16)
SWITCH = "GGML_OPENCL_DYN_CONV"
LINE_CPU = "DOWNGRADE src=llama op=DYN_CONV path=chain reason=layer-backend device=CPU"
WARN_DIRECTS = ("ggml: GGML_OPENCL_DYN_CONV=directs is not a value of this switch "
                "(1, on, true, yes, 0, off, false, no, direct): the unset value is used (off)")

# the reserved graph of the chain at each row count, as the 0293 tree reserves it for every text: (SSM_CONV,
# CONT, MUL, nodes, the signature of the node sequence)
CHAIN = {
    # 74e7f44 with the series: 835 / 844 nodes against the 3e4dfa8 tree's 846 / 855, 11 fewer. Derived per
    # upstream commit from an op-by-op diff of both trees' reserved graphs (4 layers, each with its MoE block and its
    # loop control; 11 chain mix column reads):
    #   -32  a38695013 (#28898) the expert scale is a source of ggml_mul_mat_id_ext: for gate_up and down of each
    #        layer the RESHAPE of the scale, its REPEAT, GET_ROWS and the MUL are gone (-8 of each)
    #   -8   2d5b3ddde (#33053) the indexed bias: each layer's kq_b PERMUTE and its CONT are gone (-4 of each)
    #   +5   abca69200 (#32948) control() as one rms_norm over two rows: per control -1 RMS_NORM, +2 RESHAPE (the
    #        rows) +1 RESHAPE (back to 2-D), 4 controls = +8; the zero sinks one FILL a graph, cached by head
    #        count: -3 FILL. Its mix_stack() is not reached: the port's mix() keeps 0148's store
    #   0    0a7675746 (#31913) the state cleared with FILL instead of SCALE(0): -4 SCALE, +4 FILL
    #   +13  7b74cb92d (#30139) recurrent states read in place: per layer the move CPY and two VIEWs of the cache
    #        (the move's destination, the readers' source), +12; the s_copy rows' VIEW once, +1
    #   +11  396ed2cce (#32855) mix() returns [n_queries, n_embd, n_tokens]: each chain column read is
    #        reshape_2d(cont(view_3d)), one RESHAPE more a read (0206 reads it so since the 74e7f44 port), 11 reads
    # Sum -11 (CONT 41 -> 37, MUL 58 -> 50). The dynamic sites' chain itself is unchanged (16 SSM_CONV).
    1: (16, 37, 50, 835, "b05cc6f2fe2ebe98"),
    4: (16, 37, 50, 844, "4437b5293bf5af0c"),
    16: (16, 37, 50, 844, "4437b5293bf5af0c"),
}

CELL = re.compile(r"^dyn-conv-cell rows=(\d+) dyn_conv=(\d+) ssm_conv=(\d+) cont=(\d+) mul=(\d+) nodes=(\d+) "
                  r"sig=([0-9a-f]{16})$")


def binary():
    raw = os.environ.get("ARCINT_LLAMA_ARCHS") or ""
    if not raw:
        raise AssertionError("ARCINT_LLAMA_ARCHS is unset: the patched test-llama-archs is not available")
    return raw


def run_cell(variables):
    """One process, one text. Returns (cells, lines): cells maps a row count to its numbers, lines are the run's
    lines that name the op or the switch."""
    env = {"PATH": os.environ.get("PATH", ""), "GGML_NO_BACKTRACE": "1"}
    env.update(variables)
    proc = subprocess.run([binary(), "-s", "1", "--dyn-conv-cell"], env=env,
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise AssertionError("the cell exited %d\nstdout:\n%s\nstderr:\n%s"
                             % (proc.returncode, proc.stdout, proc.stderr))
    cells, n_lines, lines = {}, None, []
    for line in proc.stdout.splitlines():
        m = CELL.match(line)
        if m:
            cells[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)),
                                      int(m.group(6)), m.group(7))
        elif line.startswith("dyn-conv-cell lines="):
            n_lines = int(line[len("dyn-conv-cell lines="):])
        elif line.startswith("dyn-conv-cell line: "):
            lines.append(line[len("dyn-conv-cell line: "):])
    if n_lines is None or n_lines != len(lines):
        raise AssertionError("the cell's line count %s does not match its %d lines\n%s"
                             % (n_lines, len(lines), proc.stdout))
    return cells, lines


class ConvDirectCell(unittest.TestCase):

    def check(self, variables, want_lines):
        cells, lines = run_cell(variables)
        self.assertEqual(sorted(cells), list(ROWS), "the cell printed rows %s, expected %s" % (sorted(cells), ROWS))
        for r in ROWS:
            dyn, ssm, cont, mul, nodes, sig = cells[r]
            self.assertEqual(dyn, 0, "%s: %d DYN_CONV nodes at %d rows on a CPU layer, expected 0"
                             % (variables, dyn, r))
            self.assertEqual((ssm, cont, mul, nodes, sig), CHAIN[r],
                             "%s: the graph at %d rows is (SSM_CONV, CONT, MUL, nodes, signature) %s, expected the "
                             "chain's %s" % (variables, r, (ssm, cont, mul, nodes, sig), CHAIN[r]))
        self.assertEqual(lines, want_lines, "%s: the run's lines naming the op or the switch are %s, expected %s"
                         % (variables, lines, want_lines))

    def test_direct(self):
        self.check({SWITCH: "direct"}, [LINE_CPU])

    def test_DIRECT(self):
        self.check({SWITCH: "DIRECT"}, [LINE_CPU])

    def test_Direct(self):
        self.check({SWITCH: "Direct"}, [LINE_CPU])

    def test_unknown_directs(self):
        self.check({SWITCH: "directs"}, [WARN_DIRECTS])


if __name__ == "__main__":
    unittest.main()
