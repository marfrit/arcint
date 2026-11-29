"""1.8.5's device-free source cell: --llama-swa-window's three states reach the load line.

The option becomes the code default for Inkling 2 Mini only: a start that names neither flag
resolves the state (-1) through the per-model default of src/core/swa_window.h, while
--llama-swa-window and --no-llama-swa-window keep today's meaning (1 and 0). The pure rules -
swa_window_model_default, swa_window_effective, swa_window_dory_refused - are tested by
tests/test_swa_window_default.cpp; this cell pins the sites that have to use them, because what is
decided there is a cache size, a log line and a start-up refusal, all of which need a served model
to observe.

It asserts, in src/exec/backend_llama.cpp:
  - the load line's read and the context's cp.swa_full both go through swa_window_effective, and no
    site reads the old bool any more (four sites do today);
  - the keep line names who decided: one text for a start whose model default turned the window on,
    one for a start the flag turned on, the bare text gone, and the "no sliding-window layers"
    warning unchanged;
  - the Dory last_loop refusal stands on swa_window_dory_refused, so the new default can never
    refuse a Dory start, and its message text is unchanged;
  - config.cpp parses both flag texts and config.h carries the three-state field.

A source check, not a run: the cache arithmetic, the resume and the refusal need a card and a GGUF.
Red at this commit (all four items: the sites still read the bool, the keep line names nobody, the
Dory refusal reads the bool, and --no-llama-swa-window is no option).
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BACKEND = "src/exec/backend_llama.cpp"
CONFIG_CPP = "src/config.cpp"
CONFIG_H = "src/config.h"

KEEP_DEFAULT = ('"--llama-swa-window: the sliding-window layers keep %d cells + a ubatch '
                '(the Inkling default; --no-llama-swa-window turns it off)"')
KEEP_FLAG = '"--llama-swa-window: the sliding-window layers keep %d cells + a ubatch (set by --llama-swa-window)"'
KEEP_BARE = '"--llama-swa-window: the sliding-window layers keep %d cells + a ubatch"'
WARN_NONE = '"--llama-swa-window: this model has no sliding-window layers, the flag changes nothing"'
DORY_THROW = '"--llama-swa-window with a last_loop Dory KV: that mode\'s prefill is chunk-boundary "'


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


class SwaWindowDefaultSites(unittest.TestCase):

    def assertOffenders(self, bad, what):
        self.assertEqual([], bad, "%s\n%s" % (what, "\n".join(bad)))

    def test_load_line_resolves_the_state(self):
        text = read(BACKEND)
        bad = []
        for name, pat in (("the load line's read of the option", r"swa_window_\s*=\s*[^;]*;"),
                          ("the context's SWA cache type", r"cp\.swa_full\s*=\s*[^;]*;")):
            hits = re.findall(pat, text)
            through = [h for h in hits if "swa_window_effective(" in h]
            if len(hits) != 1 or len(through) != 1:
                bad.append("%s: %d assignment(s) (%s), %d of them through swa_window_effective(...), want 1 and 1"
                           % (name, len(hits), "; ".join(h.strip() for h in hits[:3]), len(through)))
        stale = re.findall(r"cfg\.llama_swa_window(?!_state)", text)
        if stale:
            bad.append("%s: %d site(s) still read the old bool cfg.llama_swa_window: the state decides"
                       % (BACKEND, len(stale)))
        self.assertOffenders(bad, "the SWA cache of a start must be what swa_window_effective(state, arch) says, "
                                  "at the load line and in the context params")

    def test_load_line_names_who_decided(self):
        text = read(BACKEND)
        want = {KEEP_DEFAULT: 1, KEEP_FLAG: 1, KEEP_BARE: 0, WARN_NONE: 1}
        bad = []
        for needle, w in want.items():
            n = text.count(needle)
            if n != w:
                bad.append("%s: %d occurrences of %s, want %d" % (BACKEND, n, needle, w))
        self.assertOffenders(bad, "the keep line says whether the model's default or --llama-swa-window decided "
                                  "(the bare text stays only while nobody is named), and the no-SWA-layers "
                                  "warning is unchanged")

    def test_dory_site_uses_the_rule(self):
        text = read(BACKEND)
        bad = []
        n = text.count("swa_window_dory_refused(")
        if n != 1:
            bad.append("%s: %d use(s) of swa_window_dory_refused(...), want 1: the last_loop refusal may follow "
                       "the flag, never the model's default" % (BACKEND, n))
        if text.count(DORY_THROW) != 1:
            bad.append("%s: the last_loop refusal's message must stay exactly as it is (1 occurrence)" % BACKEND)
        self.assertOffenders(bad, "the Dory last_loop refusal must go through the pure rule and keep its text")

    def test_config_offers_both_flags(self):
        bad = []
        cpp = read(CONFIG_CPP)
        for needle, w in (('"--llama-swa-window"', 1), ('"--no-llama-swa-window"', 1)):
            n = cpp.count(needle)
            if n != w:
                bad.append("%s: %d occurrence(s) of %s, want %d" % (CONFIG_CPP, n, needle, w))
        if read(CONFIG_H).count("llama_swa_window_state = -1") != 1:
            bad.append("%s: the three-state field (unset -1) must be declared exactly once" % CONFIG_H)
        self.assertOffenders(bad, "the CLI carries both the flag and its --no- twin, and the config keeps the "
                                  "unset state apart from both")


if __name__ == "__main__":
    unittest.main()
