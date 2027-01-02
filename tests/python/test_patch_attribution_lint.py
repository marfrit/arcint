#!/usr/bin/env python3
''''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""The attribution lint: its rules, its frozen list, and the tree it runs on.

tools/patch_attribution_lint.py holds a patch to three things - a Co-Authored-By trailer the grammar
accepts (every patch whose series key is not in the frozen list), an address that does not name a
vendor the trailer's model is not, and a series the frozen list agrees with in both directions. A
contradiction recorded before the lint existed is a frozen exception and is reported, never
corrected: this tree does not invent attribution.

The cells here build a small patch series in a temporary directory and ask the lint for its exit
code, so every rule has a case that fails when the rule is dropped:

  * a patch added after the frozen list without a trailer fails; the same patch listed in the
    frozen list passes; a placeholder trailer (a bare "x") counts as none and fails;
  * an address naming another vendor fails without an exception, is reported with one, and a
    lookalike domain (notanthropic.com) names nobody;
  * the frozen list itself is pinned: its key count, the hash of its sorted keys and the exception
    set, so a key appended to silence the lint fails here;
  * a key in the frozen list whose patch is gone fails, and so does a series whose unattributed
    count and frozen list disagree.

The last cells run the lint on this tree: the exact patch count, the exact attribution-unknown
count, the reported exception, and no finding. Standard library only (the recipe's ctest has
python3 and nothing else).
"""
import hashlib
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ARC_ROOT = Path(__file__).resolve().parents[2]
LINT = ARC_ROOT / "tools" / "patch_attribution_lint.py"
PATCHES = ARC_ROOT / "contrib" / "llama.cpp" / "patches"
BASELINE = ARC_ROOT / "contrib" / "llama.cpp" / "patch-attribution-baseline.txt"

# the frozen list as this tree carries it: a key added or removed is a decision somebody records
EXPECTED_PATCHES = 505   # 0587-0600: paged predicate, verify top-k, two async reads, nGPT, NVFP4 rows, the Q4_K/F32 tiles, unroll, IQ3_S wide/2D, HC decode, DFlash walk; 0601-0604: NVFP4/MXFP4/Q4_0; 0605: arcwell NVMe->VRAM P2P DMA; 0606: the greedy verify's reduction on the device; 0612: the masked argmax fold; 0613: dflash2 conv; 0614/0615: Dory 2.0 (rect GDN, dory2 arch + dynamic loops); 0616/0617: Neutrino-2 FV51 (TQ #457); 0618: nanbeige looped arch (TQ #470); 0619: dory2 OpenCL rect-GDN + sin/cos (TQ #450); 0620: Neutrino-2 FV51 OpenCL kernels (TQ #458); 0621: Neutrino-2 EAGLE-3 v2 NF4 draft head (TQ #459); 0622: Dory 2.0 rs_replay GDP rollback (TQ #454); 0623: Neutrino-2 OpenCL SLM + route-packed BM=8 trellis kernels (TQ #474); 0624: Neutrino-2 FV51 cb65k + SG16 XMX INT8 DPAS trellis/repack + BM=8/DPAS NF + F16 LOOP_CONTROL (TQ #474); 0625: Neutrino-2 FV51 INT8 DPAS NF, K-split MoE/LM cache, SG16 rot, moe_combine fusion & EAGLE-3 GPU placement (TQ #474); 0700: sycl AOT PUBLIC target_link_options for static builds; 0701: sycl opt-in ggml-ftrace hooks; 0702: sycl oneDNN FA quantized-KV K>=256 threshold; 0703: sycl XMX 1/4-4/4 dense+MoE online-dequant ESIMD GEMM; 0704: sycl Xe2 INT8 DPAS dense Q4_K ESIMD prefill GEMM; 0705: sycl downgrade lines and counts; 0706: sycl Inkling-2 fusions (upstream PR #34401); 0707: sycl IQ4_NL/IQ4_XS bit-logic decode (upstream PR #35201); 0708: sycl FA kv_rows (upstream PR #33487); 0709: sycl FA indexed bias in the SYCL kernels (TQ #490A); 0730: sycl Fusionator trace exporter (TQ #493); 0731: sycl Fusionator trace drain floor calibration + real-kernel hardware event profiling (TQ #527); 0740: sycl GDN replay kernel + dispatch; 0741: sycl GDN rows-form decline (TQ #495); 0710: sycl Inkling-2 dedicated ops (SITU, NORM_CLIP, DEPTH_MIX, LOOP_CONTROL, DYN_CONV, CONV_STATE_STORE); 0722: sycl bin_bcast mixed-type ADD/SUB/MUL/DIV + supports_op gate (TQ #496); 0720: sycl TILE FA reads q8_0 / q4_0 K/V in-kernel (no F16 staging copy); 0742: sycl oneDNN FA quantized-KV staging cap + decode-graph reservation decline (TQ #495); 0745: sycl Xe2 INT8 DPAS IQ4_NL ESIMD GEMM for MUL_MAT and MUL_MAT_ID (TQ #504); 0744: sycl DPAS FA decode kernel reads a q8_0 K with a q4_0 V (TQ #503); 0748: sycl oneDNN GEMM set_deterministic(true) + GGML_SYCL_DNN_DETERMINISTIC (TQ #512); 0749: sycl GGML_OP_TOP_K_MASK (TQ #512); 0750: sycl ggml_top_k_ordered (TQ #512); 0746: sycl Xe2 INT8 DPAS dense Q8_0 ESIMD GEMM (reordered weights); 0747: sycl DPAS FA kernel takes the prefill rows too (TQ #513); 0751: sycl ggml_backend_sycl_verify_walk - the greedy verify's reduction on the device (TQ #516); 0752: sycl the graph replay path's counters and the GGML_SYCL_GRAPH_LOG line; 0753: sycl the broadcast f32 MUL_MAT collapses into one flat 2D GEMM; 0754: sycl DPAS FA kernel wide prefill tile (NR16 = 4, KG = 2); 0756: sycl LOOP_CONTROL prefill arm (four oneDNN GEMMs at nt >= 64); 0757: sycl DPAS FA wide prefill tile keeps the 128-register file; 0759: opt-in test-backend-ops CPU reference cache (GGML_TBO_REF_CACHE); 0758: sycl B70 Qwen4 prefill XMX (BN=64 ESIMD MoE, 2-col SLM GDN, D=256 wide FA, tail-masked q8_0 i8 DPAS, float4 HC); 0760: sycl IQ4_NL routed DPAS 1-message packed load + 2-block prefetch (TQ #529, AOT-clean); 0761: sycl Xe2 ISA micro-op fixes + Laminar memory-bound prefill/decode fast paths; 0762: sycl SLM-tiled 32x32 LIGHTNING_INDEXER prefill; 0763: sycl fused moe_combine (MUL + K_exp VIEWs + K_exp-1 ADDs); 0764: sycl bounded kv_rows FA gather - MKL reads the row list natively, oneDNN declines past the staging cap (TQ #509); 0765: sycl Inkling Laminar sweep (LOOP_CONTROL small-nt, DEPTH_MIX float4, SITU float4, SUB odd-ne0 row-scalar, CONCAT tiled transpose); 0766: sycl elementwise decode fusions (UNARY->SCALE, SCALE->MUL) + fusion catalogue rows; 0767: sycl Q8_0 routed MoE INT8 DPAS + eager reorder; 0768: sycl MUL_MAT_f32(K=16)+SUB bias SLM fusion (TQ #539); 0769: sycl IQ4_NL MoE 2D coalesced quant + adaptive TMM=64 (TQ #540); 0770: sycl Xe2 ISA Wave 1 eliminate private VRAM arrays in depth_mix & gdn_rpl (TQ #541); 0771: sycl Xe2 ISA Wave 2 eliminate private VRAM arrays in topk-moe, ssm_conv, lightning-indexer + fusion bounds fix (TQ #542); 0772: sycl Q4_K routed MoE INT8 DPAS + reorder-gate B1 fix; 0773: sycl GDN SLM2 FMA-folded wave-adaptive prefill (TQ #536); 0774: sycl Q5_K/Q6_K/IQ4_XS routed MoE INT8 DPAS + 2D quant + unified reorder mirror (TQ #538); 0775: sycl ggml_backend_sycl_dflash_walk device lattice walk (TQ #501); 0776: sycl unlock 0766 unary_scale (2D strided + sc/un reuse) & 0768 mm_f32_k16_sub_bias (pool alias staging, 48/48 layers) (TQ #543); 0777: sycl generalize im2col KW=4 fast path to arbitrary s0>=1, d0>=1 (28.5x Qwen4 ple_conv1d) (TQ #544); 0778: sycl Qwen4 decode dmmv_q8_0 WG=1/WG=16 + silu_dmmv_q8_0 + dmmv_q8_0_scale + dot_sigmoid_mul_add (-362 launches/tok, TQ #545); 0779: sycl laminar GDN output norm+gate (rms_norm_mul_sigmoid_mul) + MoE router norm+scale (row_sum_norm_scale) (TQ #546); 0780: sycl DFlash2 grouped causal conv kernel + supports_op (TQ #519); 0781: dflash2's h_nextn_dev row count + the verify top-k ids view into the graph (TQ #550); 0782: sycl IQ3_S routed MoE INT8 DPAS arm (TQ #553, Wave B); 0783: sycl laminar multi-column F32 matvec 1<=N<=8 + dot_sigmoid_mul_add (TQ #554)
EXPECTED_UNKNOWN = 339
EXPECTED_KEYS_SHA256 = "d1d20be87765502c1c2f608a36dcfa86ecc10f7f1319bb8b0e274343ddfb658f"
EXPECTED_EXCEPTIONS = {"0571"}

PATCH_BODY = """
diff --git a/x.txt b/x.txt
--- a/x.txt
+++ b/x.txt
@@ -1 +1 @@
-a
+b
"""


def patch_text(subject, trailers=()):
    head = "0000: %s\n\nthe body.\n" % subject
    for t in trailers:
        head += "\nCo-Authored-By: %s\n" % t
    return head + PATCH_BODY


def baseline_keys():
    """the keys of the frozen list, as the lint reads them."""
    keys = set()
    for line in BASELINE.read_text().split("\n"):
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(line)
    return keys


class AttributionLint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = self.root / "contrib" / "llama.cpp" / "patches"
        self.patches.mkdir(parents=True)
        self.baseline = self.root / "contrib" / "llama.cpp" / "patch-attribution-baseline.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def frozen(self, keys=(), exceptions=()):
        text = "# frozen\n" + "".join("%s\n" % k for k in keys)
        text += "".join("#EXCEPTION %s\n" % k for k in exceptions)
        self.baseline.write_text(text)

    def lint(self, *args):
        return subprocess.run([sys.executable, str(LINT), "--root", str(self.root)] + list(args),
                              capture_output=True, text=True)

    def test_a_new_patch_without_a_trailer_fails(self):
        (self.patches / "0100-new.patch").write_text(patch_text("a new patch"))
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("no Co-Authored-By trailer", r.stdout)

    def test_a_frozen_patch_without_a_trailer_passes(self):
        (self.patches / "0100-old.patch").write_text(patch_text("an old patch"))
        self.frozen(keys=["0100"])
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_new_patch_with_a_trailer_passes(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["Some Model <noreply@example.invalid>"]))
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_placeholder_trailer_is_no_trailer(self):
        # a bare "x" satisfies "has a Co-Authored-By line" but names nobody
        (self.patches / "0100-new.patch").write_text(patch_text("a new patch", ["x"]))
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 1, "a placeholder passed as attribution")
        self.assertIn("placeholder", r.stdout)

    def test_an_address_without_a_name_is_a_finding(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["<noreply@example.invalid>"]))
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 1)
        self.assertIn("no name beside the address", r.stdout)

    def test_an_address_that_names_another_vendor_fails(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["DeepSeek V4.1 Flash (cloud, qwenplan) <noreply@anthropic.com>"]))
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("naming anthropic", r.stdout)

    def test_a_lookalike_domain_names_nobody(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["DeepSeek V4.1 Flash <noreply@notanthropic.com>"]))
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 0, "a lookalike domain was read as the vendor's: " + r.stdout)

    def test_the_frozen_exception_is_reported_not_failed(self):
        (self.patches / "0100-old.patch").write_text(
            patch_text("an old patch", ["DeepSeek V4.1 Flash <noreply@anthropic.com>"]))
        self.frozen(keys=[], exceptions=["0100"])
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("frozen exception", r.stdout)
        self.assertIn("recorded, not corrected", r.stdout)

    def test_an_exception_whose_contradiction_is_gone_fails(self):
        (self.patches / "0100-old.patch").write_text(
            patch_text("an old patch", ["DeepSeek V4.1 Flash <noreply@deepseek.com>"]))
        self.frozen(keys=[], exceptions=["0100"])
        r = self.lint()
        self.assertEqual(r.returncode, 1, "a stale exception passed")
        self.assertIn("no longer applies", r.stdout)

    def test_a_neutral_address_passes(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["DeepSeek V4.1 Flash (cloud, qwenplan) <noreply@example.invalid>"]))
        self.frozen()
        self.assertEqual(self.lint().returncode, 0)
        (self.patches / "0100-new.patch").write_text(patch_text("a new patch", ["pi ds41-flash-mid"]))
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_key_in_the_frozen_list_without_a_patch_fails(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["Some Model <noreply@example.invalid>"]))
        self.frozen(keys=["0100", "0101"])
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("no such patch", r.stdout)

    def test_a_series_and_a_frozen_list_that_disagree_fail(self):
        (self.patches / "0100-old.patch").write_text(patch_text("an old patch"))
        (self.patches / "0101-old.patch").write_text(patch_text("another old patch"))
        self.frozen(keys=["0100"])       # 0101 is unattributed and not listed
        r = self.lint()
        self.assertEqual(r.returncode, 1)
        self.assertIn("the frozen list", " ".join(r.stdout.split()))

    def test_an_empty_series_fails(self):
        self.frozen()
        r = self.lint()
        self.assertEqual(r.returncode, 1, "an empty patch directory passed")
        self.assertIn("the patch directory is empty", r.stdout)

    def test_the_report_lists_the_unknown_attribution(self):
        (self.patches / "0100-old.patch").write_text(patch_text("an old patch"))
        (self.patches / "0101-new.patch").write_text(
            patch_text("a new patch", ["Some Model <noreply@example.invalid>"]))
        self.frozen(keys=["0100"])
        r = self.lint("--report")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("attribution unknown (1 patches", r.stdout)
        self.assertIn("0100-old.patch", r.stdout)


class FrozenList(unittest.TestCase):
    """the frozen list is an expectation, not a place to silence the lint."""

    def test_the_frozen_list_is_the_one_that_was_recorded(self):
        keys = baseline_keys()
        self.assertEqual(len(keys), EXPECTED_UNKNOWN, "the frozen attribution-unknown count changed")
        digest = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
        self.assertEqual(digest, EXPECTED_KEYS_SHA256, "a key was added to or removed from the frozen list")

    def test_the_exception_set_is_the_one_that_was_recorded(self):
        text = BASELINE.read_text()
        exceptions = {line.split()[1] for line in text.split("\n") if line.startswith("#EXCEPTION")}
        self.assertEqual(exceptions, EXPECTED_EXCEPTIONS)

    def test_the_frozen_list_carries_no_commit_sha(self):
        # keys are series numbers: a name with a sha in it is what this replaced
        for line in BASELINE.read_text().split("\n"):
            if not line.strip() or line.startswith("#"):
                continue
            self.assertRegex(line.strip(), r"^\d{4}(-\d{2})?[a-z]*\d*$",
                             "the frozen list line %r is not a bare series key" % line)


class ThisTree(unittest.TestCase):
    def test_the_lint_passes_on_this_tree(self):
        r = subprocess.run([sys.executable, str(LINT), "--root", str(ARC_ROOT)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 finding(s)", r.stdout)

    def test_the_series_and_the_counts_are_the_ones_recorded(self):
        patches = sorted(PATCHES.glob("*.patch"))
        self.assertEqual(len(patches), EXPECTED_PATCHES, "the series size changed: re-read the frozen list")
        r = subprocess.run([sys.executable, str(LINT), "--root", str(ARC_ROOT)],
                           capture_output=True, text=True)
        self.assertIn("%d patches, " % EXPECTED_PATCHES, r.stdout)
        self.assertIn("%d attribution unknown (frozen)" % EXPECTED_UNKNOWN, r.stdout)
        self.assertIn("1 frozen exception(s)", r.stdout)

    def test_the_recorded_contradiction_is_reported_and_left_alone(self):
        r = subprocess.run([sys.executable, str(LINT), "--root", str(ARC_ROOT)],
                           capture_output=True, text=True)
        self.assertIn("0571", r.stdout)
        self.assertIn("recorded, not corrected", r.stdout)
        self.assertNotIn("invented", r.stdout.lower())


if __name__ == "__main__":
    unittest.main()
