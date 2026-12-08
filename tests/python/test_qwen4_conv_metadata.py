#!/usr/bin/env python3
"""Device-free test for the qwen4exp converter's dense/MoE metadata rule.

The rule lives in `conversion/qwen4exp.py` (Qwen4ExpTextModel.set_vocab / the metadata
block that writes `mlp_only_layers` and `moe_every_n_layers`). That module imports torch,
which the unit tests do not have, so this test does not import it: it builds the patched
file from the shipped patch series, cuts the rule block out of the source text, and
executes exactly those statements against a recording writer stub. The assertions
therefore run the converter's own code, not a copy of its rule.

Source of the patched file: the pristine upstream tarball plus every patch in
`contrib/llama.cpp/patches/` that touches `conversion/qwen4exp.py`, applied with
`git apply --include`. No model, no network, no torch.

Red: run with `GGML_QWEN4_CONV_RED=1`; the extracted block is then perturbed (the
per-layer predicate inverted) and the same assertions must fail.
"""
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PATCH_DIR = ROOT / "contrib" / "llama.cpp" / "patches"
TARBALL_CANDIDATES = (
    os.environ.get("GGML_QWEN4_TARBALL"),
    os.environ.get("LLAMA_SRC_TARBALL"),
    str(ROOT.parent / "llama-74e7f44.tar.gz"),
    str(Path.home() / "src" / "llama-74e7f44.tar.gz"),
)
TARGET = "conversion/qwen4exp.py"
RED = os.environ.get("GGML_QWEN4_CONV_RED") == "1"

START = "# the dense/MoE rule"
END = "self.gguf_writer.add_moe_every_n_layers(step)"


def _extract_member(tar_path: Path, name: str, dest: Path) -> bool:
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith("/" + name) or m.name == name:
                src = tf.extractfile(m)
                if src is None:
                    return False
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(src.read())
                return True
    return False


def patched_source(tmp: Path) -> str:
    """The converter file after the series' patches, without touching a git tree."""
    file = tmp / TARGET
    for cand in TARBALL_CANDIDATES:
        if cand and Path(cand).is_file() and _extract_member(Path(cand), TARGET, file):
            break
    else:
        raise unittest.SkipTest("no llama.cpp tarball: set GGML_QWEN4_TARBALL or LLAMA_SRC_TARBALL")
    for patch in sorted(PATCH_DIR.glob("*.patch")):
        text = patch.read_text(encoding="utf-8", errors="replace")
        if f"b/{TARGET}" not in text:
            continue
        # `git apply` needs a repository for --include; a bare `--directory` copy does not
        subprocess.run(["git", "init", "-q", str(tmp)], check=True)
        r = subprocess.run(["git", "-C", str(tmp), "apply", "--include", TARGET,
                            "--whitespace=nowarn", str(patch)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise AssertionError(f"{patch.name} did not apply to {TARGET}: {r.stderr.strip()}")
    return file.read_text(encoding="utf-8")


def rule_block(src: str) -> str:
    i = src.find(START)
    if i < 0:
        raise AssertionError("the dense/MoE rule comment is gone from the converter")
    j = src.find(END, i)
    if j < 0:
        raise AssertionError("the rule no longer ends at add_moe_every_n_layers(step)")
    block = src[i:j + len(END)]
    if RED:
        block = block.replace("[i in mlp_only for i in range(n_layer)]",
                              "[i not in mlp_only for i in range(n_layer)]", 1)
    return block


class Writer:
    def __init__(self):
        self.mlp_only = None
        self.step = None

    def add_mlp_only_layers(self, value):
        self.mlp_only = list(value)

    def add_moe_every_n_layers(self, value):
        self.step = value


def run_rule(block: str, hp: dict, tensors: list, block_count: int):
    """Execute the converter's statements with `self` = a minimal stand-in."""
    writer = Writer()

    class Self:
        pass

    me = Self()
    me.model_tensors = tensors
    me.gguf_writer = writer
    me.block_count = block_count
    env = {"self": me, "hp": hp, "n_layer": hp["num_hidden_layers"],
           "ValueError": ValueError, "block_count": block_count}
    body = "\n".join("    " + l for l in block.splitlines())
    exec(compile("if True:\n" + body + "\n", "<qwen4exp-rule>", "exec"), env)
    return writer


class Qwen4ConvMetadataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="q4conv."))
        cls.block = rule_block(patched_source(cls.tmp))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_a_mlp_only_listed_layer_and_step_2(self):
        w = run_rule(self.block,
                     {"num_hidden_layers": 4, "mlp_only_layers": [3], "decoder_sparse_step": 2},
                     ["model.layers.0.mlp.experts.0.gate_proj.weight"], 4)
        self.assertEqual(w.mlp_only, [False, False, False, True])
        self.assertEqual(w.step, 2)

    def test_b_key_absent_all_false_step_1(self):
        w = run_rule(self.block, {"num_hidden_layers": 4},
                     ["model.layers.0.mlp.experts.0.gate_proj.weight"], 4)
        self.assertEqual(w.mlp_only, [False, False, False, False])
        self.assertEqual(w.step, 1)

    def test_c_dense_checkpoint_mtp_block_dense(self):
        w = run_rule(self.block, {"num_hidden_layers": 4}, ["model.layers.0.mlp.gate_proj.weight"], 5)
        self.assertEqual(w.mlp_only, [False, False, False, False, True])
        self.assertEqual(w.step, 1)

    def test_c2_moe_checkpoint_mtp_block_not_dense(self):
        w = run_rule(self.block, {"num_hidden_layers": 4},
                     ["model.layers.0.mlp.experts.0.gate_proj.weight"], 5)
        self.assertEqual(w.mlp_only, [False, False, False, False, False])

    def test_d_out_of_range_id_raises(self):
        with self.assertRaises(ValueError):
            run_rule(self.block, {"num_hidden_layers": 4, "mlp_only_layers": [4]},
                     ["model.layers.0.mlp.experts.0.gate_proj.weight"], 4)

    def test_e_step_zero_raises(self):
        with self.assertRaises(ValueError):
            run_rule(self.block, {"num_hidden_layers": 4, "decoder_sparse_step": 0},
                     ["model.layers.0.mlp.experts.0.gate_proj.weight"], 4)


if __name__ == "__main__":
    unittest.main()
