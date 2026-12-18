#!/usr/bin/env python3
''''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""The attribution lint: its two rules, and the tree it runs on.

tools/patch_attribution_lint.py holds a patch to two things - a Co-Authored-By trailer in its
message header (for every patch that is not in the frozen baseline of patches whose attribution
was never recorded), and an address that does not name a vendor the trailer's model does not. The
cells here build a small patch series in a temporary directory and ask the lint for its exit code,
so each rule has a case that fails when the rule is dropped:

  * a patch added after the baseline without a trailer -> exit 1, and the same patch in the
    baseline -> exit 0 (the grandfathering is not a blanket exemption);
  * a trailer whose address names another vendor -> exit 1 (the case the tree carried: a DeepSeek
    model with an @anthropic.com address), and its corrected form -> exit 0;
  * a neutral address (example.invalid) or a trailer without an address -> exit 0: neither names
    a vendor, so neither contradicts the model;
  * a baseline entry whose patch is gone -> reported, not failed (a rename is not a lie).

The last cell runs the lint on this tree: the frozen baseline plus whatever the series carries.
It is the cell that fails when a patch lands without a trailer or with a contradictory one.
Standard library only (the recipe's 'ctest -L unit' has python3 and nothing else).
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ARC_ROOT = Path(__file__).resolve().parents[2]
LINT = ARC_ROOT / "tools" / "patch_attribution_lint.py"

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


class AttributionLint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = self.root / "contrib" / "llama.cpp" / "patches"
        self.patches.mkdir(parents=True)
        self.baseline = self.root / "contrib" / "llama.cpp" / "patch-attribution-baseline.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def baseline_of(self, *names):
        self.baseline.write_text("# frozen\n" + "".join("%s\n" % n for n in names))

    def lint(self, *args):
        return subprocess.run([sys.executable, str(LINT), "--root", str(self.root)] + list(args),
                              capture_output=True, text=True)

    def test_a_new_patch_without_a_trailer_fails(self):
        (self.patches / "0100-new.patch").write_text(patch_text("a new patch"))
        self.baseline_of()
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("no Co-Authored-By trailer", r.stdout)

    def test_a_baselined_patch_without_a_trailer_passes(self):
        # the frozen list is what makes the rule forward-looking: what was never recorded stays
        # unknown instead of being guessed
        (self.patches / "0100-old.patch").write_text(patch_text("an old patch"))
        self.baseline_of("0100-old.patch")
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_new_patch_with_a_trailer_passes(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["Some Model <noreply@example.invalid>"]))
        self.baseline_of()
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_an_address_that_names_another_vendor_fails(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["DeepSeek V4.1 Flash (cloud, qwenplan) <noreply@anthropic.com>"]))
        self.baseline_of()
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("names anthropic", r.stdout)

    def test_a_claude_model_with_another_vendors_address_fails(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["Claude 5.5 <noreply@deepseek.com>"]))
        self.baseline_of()
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_a_neutral_address_passes(self):
        # example.invalid and a missing address name no vendor, so there is nothing to contradict
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["DeepSeek V4.1 Flash (cloud, qwenplan) <noreply@example.invalid>"]))
        self.baseline_of()
        self.assertEqual(self.lint().returncode, 0)
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["pi ds41-flash-mid"]))
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_grandfathered_patch_with_a_bad_address_still_fails(self):
        # the baseline exempts a patch from having a trailer, not from being held to the one it has
        (self.patches / "0100-old.patch").write_text(
            patch_text("an old patch", ["DeepSeek V4.1 Flash <noreply@anthropic.com>"]))
        self.baseline_of("0100-old.patch")
        r = self.lint()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_a_baseline_entry_without_a_patch_is_reported(self):
        (self.patches / "0100-new.patch").write_text(
            patch_text("a new patch", ["Some Model <noreply@example.invalid>"]))
        self.baseline_of("0100-gone.patch")
        r = self.lint()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0100-gone.patch is in the baseline and no longer in the series", r.stdout)

    def test_the_report_lists_the_unknown_attribution(self):
        (self.patches / "0100-old.patch").write_text(patch_text("an old patch"))
        (self.patches / "0101-new.patch").write_text(
            patch_text("a new patch", ["Some Model <noreply@example.invalid>"]))
        self.baseline_of("0100-old.patch")
        r = self.lint("--report")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("attribution unknown (1 patches", r.stdout)
        self.assertIn("0100-old.patch", r.stdout)

    def test_the_tree_passes(self):
        # the series as it stands: a new patch without a trailer or with a contradictory address
        # is what turns this cell red
        r = subprocess.run([sys.executable, str(LINT), "--root", str(ARC_ROOT)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 finding(s)", r.stdout)


if __name__ == "__main__":
    unittest.main()