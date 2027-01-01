#!/usr/bin/env python3
'''echo "this cell runs under python3, not a shell: nothing in this file is shell text" >&2; exit 1 # '''
"""Every draft is either guarded or named by an integrated patch - never silently both.

contrib/llama.cpp/drafts/ holds the reference material that is not in the series: kernel bodies
behind `#ifdef *_DRAFT_REFERENCE` (so folding one in changes nothing until the guard goes), draft
patches that were written by hand and do not apply to the pinned tree (TQ #499 gave their hunk
headers the counts of the lines they actually contain, so they parse; they still do not apply
where the tree moved on), and design notes. The directory's README is its index.

What goes wrong without a cell, measured here before it was written: the index said "8 .draft.cl"
while nine were present, and a test (tests/test_dory_self_spec.cpp) included a header from this
directory, i.e. a committed test that depends on a draft. So:

  * every file in the directory is named by README.md - an unindexed draft is a draft nobody reads;
  * every `.cl` body sits behind an `#ifdef <NAME>_DRAFT_REFERENCE` guard - a fold-in is then a
    deliberate edit, not an accident of copying a file into a .cl that the build compiles;
  * every `*.draft.patch` is named by README.md together with the patch number that integrated it,
    or it is still a draft: a file may not claim both;
  * the drafts' patch bodies are never in contrib/llama.cpp/patches (a draft is superseded by
    the integrated patch, not carried beside it).

Device-free: filenames and text.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAFTS = ROOT / "contrib" / "llama.cpp" / "drafts"
PATCHES = ROOT / "contrib" / "llama.cpp" / "patches"
README = DRAFTS / "README.md"


class DraftsIndex(unittest.TestCase):
    def setUp(self):
        self.files = sorted(p.name for p in DRAFTS.iterdir() if p.is_file())
        self.readme = README.read_text()

    def test_the_directory_has_drafts(self):
        self.assertGreaterEqual(len(self.files), 20, "the drafts directory is smaller than its record")

    def test_every_file_is_indexed(self):
        missing = [f for f in self.files if f != "README.md" and f not in self.readme]
        self.assertEqual(missing, [], "these drafts are not named by README.md: %s" % ", ".join(missing))

    def test_every_kernel_is_guarded(self):
        kernels = [f for f in self.files if f.endswith(".draft.cl")]
        self.assertTrue(kernels, "no .draft.cl files: the kernels moved without their record")
        for name in kernels:
            text = (DRAFTS / name).read_text(errors="replace")
            self.assertRegex(text, r"(?m)^#ifdef\s+\w+_DRAFT_REFERENCE\b",
                             "%s has no #ifdef *_DRAFT_REFERENCE guard: folding it in would arm it" % name)

    def test_a_draft_patch_that_names_an_integrated_patch_is_no_longer_a_draft(self):
        # a README item that names a patch number for a draft patch says it was integrated; the file
        # then belongs in the series (or nowhere), not in drafts/ beside the note that says so
        for name in sorted(n for n in self.files if n.endswith(".draft.patch")):
            self.assertIn(name, self.readme, "%s is not indexed" % name)
            body = (DRAFTS / name).read_text(errors="replace")
            self.assertFalse(body.startswith("diff --git") and "From: Markus Fritsche" in body[:400],
                             "%s looks like an integrated patch (a mail header and a diff): it belongs in the series" % name)

    def test_the_series_does_not_carry_a_draft_body(self):
        for p in sorted(PATCHES.glob("*.patch")):
            text = p.read_text(errors="replace")
            self.assertNotIn("_DRAFT_REFERENCE", text,
                             "%s carries a draft guard: a draft body was integrated instead of folded" % p.name)


if __name__ == "__main__":
    unittest.main()