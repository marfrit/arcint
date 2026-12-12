"""Patch 0288's text cell: GGML_OPENCL_FUSE_CONV_ADD unset is `tail`, in the text the helper's WARN names as the
unset value and in the switch's row of docs/switches.md.

The value the backend runs is the C++ cells' (the llama tree's test-opencl-conv-tail.cpp switch rows and
test-opencl-conv-add.cpp's unset row): ggml_cl_conv_add_wanted hands 2 for the helper's NULL. This cell checks the
two texts that state it, so a reader of the log line or of the documentation is told the value that runs. A source
and text check, not a run: that a served graph takes the tail with nothing set is the card's.

Red at the 0288 test commit by design: test_warn_unset_text and test_switches_row (2 of 3). Green there: the
reader control, which shows the cell reads the patched tree.
"""
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "switches.md"
GATE = "ggml/src/ggml.c"
OPENCL = "ggml/src/ggml-opencl/ggml-opencl.cpp"

ROW = "| `GGML_OPENCL_FUSE_CONV_ADD` | "
DEFAULT = "tail (0288)"
ON_WORDS = "`1`, `on`, `true`, `yes`: item C alone, exactly as card-proven"
READER = "ggml_cl_conv_add_wanted(ggml_inkling_switch_env(GGML_INKLING_SWITCH_FUSE_CONV_ADD))"
UNSET = re.compile(r'static const char \* const ggml_inkling_switch_unset\[GGML_INKLING_SWITCH_COUNT\] = \{([^}]*)\};')
UNSET_WANT = ["on", "f32", "on", "on", "tail", "off", "off"]


class ConvAddDefaultText(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        raw = os.environ.get("LLAMA_SRC")
        if not raw:
            raise unittest.SkipTest("LLAMA_SRC is unset: the patched llama tree is not available")
        cls.llama = Path(raw)
        if not (cls.llama / GATE).exists():
            raise AssertionError("LLAMA_SRC names no llama tree with " + GATE)

    def read(self, rel):
        return (self.llama / rel).read_text(encoding="utf-8", errors="replace")

    def test_reader_control(self):
        n = self.read(OPENCL).count(READER)
        self.assertEqual(n, 1, "the switch's reader occurs %d times in %s, expected one" % (n, OPENCL))

    def test_warn_unset_text(self):
        found = UNSET.findall(self.read(GATE))
        self.assertEqual(len(found), 1,
                         "the unset-text table occurs %d times in %s, expected one" % (len(found), GATE))
        got = re.findall(r'"([^"]*)"', found[0])
        self.assertEqual(got, UNSET_WANT,
                         "the WARN's unset texts are %s, expected %s (the fifth: GGML_OPENCL_FUSE_CONV_ADD, "
                         "the sixth: GGML_OPENCL_DYN_CONV)"
                         % (got, UNSET_WANT))

    def test_switches_row(self):
        rows = [l for l in DOC.read_text(encoding="utf-8").splitlines() if l.startswith(ROW)]
        self.assertEqual(len(rows), 1,
                         "docs/switches.md has %d rows for GGML_OPENCL_FUSE_CONV_ADD, expected one" % len(rows))
        cols = [c.strip() for c in rows[0].split(" | ")]
        self.assertTrue(len(cols) > 1 and cols[1] == DEFAULT and ON_WORDS in rows[0],
                        "the row's default column is %r, expected %r, and the row %s the on words' text %r"
                        % (cols[1] if len(cols) > 1 else None, DEFAULT,
                           "carries" if ON_WORDS in rows[0] else "lacks", ON_WORDS))


if __name__ == "__main__":
    unittest.main()
