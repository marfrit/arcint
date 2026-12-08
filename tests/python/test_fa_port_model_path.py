"""Patch 0353's model-path cell: the FA port's slot carries the table the model passes.

The release measured, on the card, that patch 0353's form left `fa_port_next.table_today` null: it dropped
the permute that built the slot's table and with it the assignment, so `build_attn_mha`'s
`GGML_ASSERT(fa_port_next.table_today != nullptr)` fired while the graph was reserved (Inkling 2 with the
port switch on and a prompt batch of more than 8 rows). The synthetic tensor test could not see it - a
reserved graph on the model's own path can.

This cell runs the product's own graph builder, not a copy of it: the patched tree's
`tests/test-llama-archs.cpp` in its `--fa-port-cell` mode builds the file's tiny inkling2_loop model with
no device (every layer is the CPU's), enables flash attention and reserves the graph at 1, 2, 9 and 16
rows. The model's port block is gated by the layer's backend (`fa_port_layer_attaches`), so a CPU-only
host needs the product's own red switch to attach the port's sources on every layer:
`GGML_OPENCL_FA_PORT=1` with `GGML_OPENCL_FA_PORT_RED=5` (guard 0). Then `port_src` counts the
FLASH_ATTN nodes carrying the port's per-query sinks (`src[18]`) - 0 at 1 and 2 rows (a decode and a
verify keep today's graph), equal to the node count at 9 and 16 rows.

What this cell deliberately does NOT reach is the dense fallback: `dense_fallback` (a `kq_mask_rel_pos`
node) needs a layer backend whose `supports_op` declines the port op, which is the card's OpenCL. That
arm is the release's: `test-llama-archs --fa-port-cell` on the card with `GGML_OPENCL_FA_PORT=1` and the
port's own switch, the rows 9 and 16 asserting `dense_fallback >= 1`. It is not a gate here - a test that
cannot go red on this host is not a gate, and the null slot table is what went red.

Red before patch 0353's assignment line: the rows-9 reserve aborts at `GGML_ASSERT(fa_port_next.table_today
!= nullptr)` (rc 134), the mode's rows 1 and 2 printed first. Green after: rc 0 and the counts below.
"""
import os
import subprocess
import unittest

ROWS = (1, 2, 9, 16)

PORT = "GGML_OPENCL_FA_PORT"
RED_GUARD = "GGML_OPENCL_FA_PORT_RED"   # 5: the form before the layer guard, every layer attaches


def _binary():
    raw = os.environ.get("ARCINT_LLAMA_ARCHS")
    if not raw:
        raise unittest.SkipTest("ARCINT_LLAMA_ARCHS is unset: the patched test-llama-archs is not available")
    return raw


BINARY = _binary()


def run_cell(variables):
    """One process, one text: the cell reads the port's switch into a function-local static, so every
    case is its own process with only that case's variables in its environment."""
    env = {"PATH": os.environ.get("PATH", ""), "GGML_NO_BACKTRACE": "1"}
    env.update(variables)
    proc = subprocess.run([BINARY, "-s", "1", "--fa-port-cell"], env=env,
                          capture_output=True, text=True, timeout=300)
    cells = {}
    for line in proc.stdout.splitlines():
        if not line.startswith("fa-port-cell "):
            continue
        fields = dict(f.split("=", 1) for f in line[len("fa-port-cell "):].split())
        cells[int(fields["rows"])] = {k: int(v) for k, v in fields.items() if k != "rows"}
    return proc, cells


class FaPortModelPath(unittest.TestCase):
    def check(self, label, variables, want_src):
        proc, cells = run_cell(variables)
        if proc.returncode != 0:
            raise AssertionError("%s: the cell exited %d\nstdout:\n%s\nstderr:\n%s"
                                 % (label, proc.returncode, proc.stdout, proc.stderr))
        self.assertEqual(sorted(cells), sorted(ROWS),
                         "%s: the cell printed no complete row set\nstdout:\n%s" % (label, proc.stdout))
        for n in ROWS:
            want = want_src(n, cells[n]["flash_nodes"])
            self.assertEqual(cells[n]["port_src"], want,
                             "%s: %d rows carry %d port sources, want %d (%s)"
                             % (label, n, cells[n]["port_src"], want, cells[n]))
            self.assertEqual(cells[n]["dense_fallback"], 0,
                             "%s: %d rows built %d dense fallback nodes; a device-free run must build none (%s)"
                             % (label, n, cells[n]["dense_fallback"], cells[n]))

    def test_port_path_forced(self):
        """The red form: every layer attaches the port's sources. A prompt graph (9 and 16 rows) carries
        them on every FLASH_ATTN node; a decode and a verify (1 and 2 rows) carry none."""
        self.check("port path forced", {PORT: "1", RED_GUARD: "5"},
                   lambda n, f: 0 if n <= 2 else f)

    def test_guarded(self):
        """With the layer guard in place a CPU layer attaches nothing: no sources at any row."""
        self.check("guarded", {PORT: "1"}, lambda n, f: 0)

    def test_switch_off(self):
        self.check("switch off", {PORT: "0"}, lambda n, f: 0)


if __name__ == "__main__":
    unittest.main()
