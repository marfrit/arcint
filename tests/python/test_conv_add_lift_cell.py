"""Patch 0442's device-free cell: the OpenCL conv + add fusion's rule on the product's own reserved graph.

Inkling 2's dynamic-tap convolutions (the K and V sites of the full-attention layers) are built by convolve()
(src/models/inkling2.cpp) as SSM_CONV, its RESHAPE, then the first lag's term (a window of x made contiguous, the
lag's tap, their MUL), then the ADD of the conv and that term. Before 0442 the rule (ggml-opencl-conv-add.h) fused
only an ADD right behind the RESHAPE and refused these sites `not-adjacent`, which the backend logged as
DOWNGRADE op=SSM_CONV_ADD path=chain reason=not-adjacent, 16 sites a verify step on Inkling 2 Mini. 0442 reads
through up to GGML_CL_CONV_ADD_LIFT_MAX nodes of view, copy and MUL ops that do not read the conv, and the dispatch
runs them ahead of the fused launch.

The binary is the patched tree's tests/test-llama-archs.cpp in its --conv-add-cell mode: the tiny inkling2_loop
model with no device, its graph reserved at 1, 4 and 16 rows, and the rule called on every SSM_CONV node of each.
The rule is pure (the graph only), so the CPU shows what the OpenCL dispatch would decide; the fused launch itself
is the card's (test-backend-ops SSM_CONV_ADD_DYN_TWIN).

Red on a tree without 0442: the mode does not exist and the cell exits nonzero.
"""
import os
import re
import subprocess
import unittest

ROWS = (1, 4, 16)
LIFT = "VIEW TRANSPOSE CONT RESHAPE RESHAPE VIEW MUL RESHAPE"
CELL = re.compile(r"^conv-add-cell rows=(\d+) ssm_conv=(\d+) fuse=(\d+) adjacent=(\d+) lifted=(\d+) refuse=(\d+) "
                  r"none=(\d+) bad_lift=(\d+)$")
REFUSE = re.compile(r"^conv-add-cell rows=(\d+) refuse=(\S+) n=(\d+)$")
MODEL = re.compile(r"^conv-add-cell model layers=(\d+) full=(\d+)$")
ALLOC = re.compile(r"^conv-add-cell rows=(\d+) alloc launches=(\d+) over_src=(\d+) add_over=(\d+) refuse=(\d+)$")
LIFTED = re.compile(r"^conv-add-cell rows=(\d+) lift=(.+) n=(\d+)$")


def run_cell():
    raw = os.environ.get("ARCINT_LLAMA_ARCHS") or ""
    if not raw:
        raise AssertionError("ARCINT_LLAMA_ARCHS is unset: the patched test-llama-archs is not available")
    env = {"PATH": os.environ.get("PATH", ""), "GGML_NO_BACKTRACE": "1"}
    proc = subprocess.run([raw, "-s", "1", "--conv-add-cell"], env=env, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise AssertionError("the cell exited %d\nstdout:\n%s\nstderr:\n%s"
                             % (proc.returncode, proc.stdout, proc.stderr))
    cells, refusals, lifts, allocs, model = {}, {}, {}, {}, None
    for line in proc.stdout.splitlines():
        m = MODEL.match(line)
        if m:
            model = (int(m.group(1)), int(m.group(2)))
            continue
        m = ALLOC.match(line)
        if m:
            allocs[int(m.group(1))] = tuple(int(g) for g in m.groups()[1:])
            continue
        m = CELL.match(line)
        if m:
            cells[int(m.group(1))] = tuple(int(g) for g in m.groups()[1:])
            continue
        m = REFUSE.match(line)
        if m:
            refusals.setdefault(int(m.group(1)), {})[m.group(2)] = int(m.group(3))
            continue
        m = LIFTED.match(line)
        if m:
            lifts.setdefault(int(m.group(1)), {})[m.group(2)] = int(m.group(3))
    return cells, refusals, lifts, allocs, model, proc.stdout


class ConvAddLiftCell(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cells, cls.refusals, cls.lifts, cls.allocs, cls.model, cls.out = run_cell()

    def counts(self):
        # (SSM_CONV, dynamic-tap sites) of the model the cell built: four convolutions a layer (K, V, attn-post,
        # ffn-post), K and V with dynamic taps on a full-attention layer
        self.assertIsNotNone(self.model, self.out)
        layers, full = self.model
        self.assertGreater(full, 0, "the model has no full-attention layer: no dynamic site to check\n" + self.out)
        return 4 * layers, 2 * full

    def test_rows(self):
        self.assertEqual(sorted(self.cells), list(ROWS), self.out)

    def test_no_not_adjacent(self):
        # the key this patch removes: no SSM_CONV of the product graph is refused `not-adjacent`
        for r in ROWS:
            self.assertNotIn("not-adjacent", self.refusals.get(r, {}),
                             "rows %d: refusals %s\n%s" % (r, self.refusals.get(r), self.out))

    def test_dynamic_sites_fuse_lifted(self):
        # every convolution fuses: the dynamic sites with the first lag's eight nodes lifted, the static ones adjacent
        convs, dynamic = self.counts()
        for r in ROWS:
            self.assertEqual(self.cells[r], (convs, convs, convs - dynamic, dynamic, 0, 0, 0),
                             "rows %d: (ssm_conv, fuse, adjacent, lifted, refuse, none, bad_lift) is %s\n%s"
                             % (r, self.cells[r], self.out))
            self.assertEqual(self.lifts.get(r), {LIFT: dynamic},
                             "rows %d: lifted sequences %s, expected only %r\n%s" % (r, self.lifts.get(r), LIFT, self.out))

    def test_allocator_addresses(self):
        # the graph allocator on the whole graph: both launches of every lifted site (the CONT and the MUL) have
        # memory, none of it the conv's sources or the ADD's result, and the lift rule accepts every site
        _, dynamic = self.counts()
        for r in ROWS:
            self.assertEqual(self.allocs.get(r), (2 * dynamic, 0, 0, 0),
                             "rows %d: (launches, over_src, add_over, refuse) is %s\n%s" % (r, self.allocs.get(r), self.out))


if __name__ == "__main__":
    unittest.main()
