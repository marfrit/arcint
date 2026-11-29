"""1.8.5's device-free source cell: --llama-swa-window's three states reach the load line.

The option becomes the code default for Inkling 2 Mini only: a start that names neither flag
resolves the state (-1) through the per-model default of src/core/swa_window.h, while
--llama-swa-window and --no-llama-swa-window keep today's meaning (1 and 0). The pure rules -
swa_window_model_default, swa_window_effective, swa_window_dory_refused - are tested by
tests/test_swa_window_default.cpp; this cell pins the sites that have to use them, because what is
decided there is a cache size, a log line and a start-up refusal, all of which need a served model
to observe.

It asserts, in src/exec/backend_llama.cpp:
  - the load line's read of the option and the context's cp.swa_full both go through
    swa_window_effective, and no site reads the old bool any more (four sites do today). The two are
    found as assignment STATEMENTS at the start of a line: the member's own declaration
    ("bool swa_window_ = false;") is a declaration, not a site, and a cp.swa_full written from the
    member the load line resolved is a resolved site, not a bypass;
  - the keep line names who decided: one text for a start whose model default turned the window on,
    one for a start the flag turned on, the bare text gone, and the "no sliding-window layers"
    warning unchanged;
  - and each of those two texts is tied to the path that prints it: the state test nearest before the
    text must read the state as UNSET (the model's default) for the "Inkling default" text and as SET
    (the flag) for the "set by --llama-swa-window" text. A site that hands both texts to the same
    path, or swaps them, is red; either text printed by a call no state test selects is red. Both
    shapes are green: separate branches on the state, or one conditional expression on the state
    (the arm after the ':' is read as the negated test);
  - the Dory last_loop refusal stands on swa_window_dory_refused AND is handed the three-state field,
    so the new default can never refuse a Dory start; its message text is unchanged;
  - config.cpp parses both flag texts and config.h carries the three-state field.

A source check, not a run: the cache arithmetic, the resume and the refusal need a card and a GGUF.
Red at this commit (all five items: the sites still read the bool, the keep line names nobody and no
text is tied to a state, the Dory refusal reads the bool, and --no-llama-swa-window is no option).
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

# The state, read at a site: the field itself or a local that carries it (the name keeps "state").
STATE = r"(?:cfg\s*\.\s*)?[A-Za-z_]\w*state\w*"
# how a site asks which of the three states it is in
UNSET_TEST = re.compile(STATE + r"\s*(?:<\s*0|==\s*-1)")
SET_TEST = re.compile(STATE + r"\s*(?:>\s*0|==\s*1)")
# an assignment statement: the name at the start of the line, so a declaration ("bool x = false;")
# is not counted as a site
ASSIGN = r"^[ \t]*%s[ \t]*=[ \t]*[^;]*;"


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


class SwaWindowDefaultSites(unittest.TestCase):

    def assertOffenders(self, bad, what):
        self.assertEqual([], bad, "%s\n%s" % (what, "\n".join(bad)))

    def test_load_line_resolves_the_state(self):
        text = read(BACKEND)
        bad = []
        load = re.findall(ASSIGN % r"swa_window_", text, re.M)
        if len(load) != 1:
            bad.append("%s: %d assignment statement(s) of swa_window_ (%s), want 1 - the member's "
                       "declaration is not a site"
                       % (BACKEND, len(load), "; ".join(h.strip() for h in load[:3])))
        cp = re.findall(ASSIGN % r"cp\.swa_full", text, re.M)
        if len(cp) != 1:
            bad.append("%s: %d assignment statement(s) of cp.swa_full (%s), want 1"
                       % (BACKEND, len(cp), "; ".join(h.strip() for h in cp[:3])))
        if load and "swa_window_effective(" not in load[0]:
            bad.append("%s: the load line's read (%s) does not go through swa_window_effective(state, "
                       "arch): the state decides, not the bool" % (BACKEND, load[0].strip()))
        if cp:
            # resolved here, or the member the load line resolved - and only if that one resolved
            resolved = load and "swa_window_effective(" in load[0]
            if "swa_window_effective(" not in cp[0] and not (resolved and "swa_window_" in cp[0]):
                bad.append("%s: the context's SWA cache type (%s) is neither resolved by "
                           "swa_window_effective(state, arch) nor the member that was: the state decides"
                           % (BACKEND, cp[0].strip()))
        stale = re.findall(r"cfg\.llama_swa_window(?!_state)", text)
        if stale:
            bad.append("%s: %d site(s) still read the old bool cfg.llama_swa_window: the state decides"
                       % (BACKEND, len(stale)))
        self.assertOffenders(bad, "the SWA cache of a start must be what swa_window_effective(state, arch) says, "
                                  "at the load line and in the context params")

    def test_each_text_names_the_path_that_prints_it(self):
        """The keep line's two texts are tied to the state that selected them.

        A keep line says who decided, so a start whose model default turned the window on must not
        print the flag's text, and a start the flag turned on must not print the model's. The state
        test nearest before a text is what selects it; in a conditional expression the arm after the
        ':' belongs to the negated test. Green: an if/else or if / else-if pair on the state, or one
        conditional expression on the state. Red: the two texts swapped, both on one path, or a text
        whose nearest 400 characters name no state test at all (today's call, which names the
        resolved bool and nobody who decided).
        """
        text = read(BACKEND)
        bad = []
        for needle, who, want in ((KEEP_DEFAULT, "the model's default", "unset"),
                                  (KEEP_FLAG, "the flag", "set")):
            hits = [m.start() for m in re.finditer(re.escape(needle), text)]
            if len(hits) != 1:
                bad.append("%s: %d occurrence(s) of the keep text of %s, want 1" % (BACKEND, len(hits), who))
                continue
            pos = hits[0]
            window_start = max(0, pos - 400)
            window = text[window_start:pos]
            unset = [(m.start(), m.end()) for m in UNSET_TEST.finditer(window)]
            st = [(m.start(), m.end()) for m in SET_TEST.finditer(window)]
            if not unset and not st:
                bad.append("%s: the keep text of %s is printed by a call that names no state test in the "
                           "400 characters before it: the line must follow the state, not the resolved "
                           "bool" % (BACKEND, who))
                continue
            near_u, near_s = (unset[-1] if unset else (-1, -1)), (st[-1] if st else (-1, -1))
            if near_u[0] > near_s[0]:
                nearest, kind = near_u, "unset"
            else:
                nearest, kind = near_s, "set"
            # a ':' (never the '::' of a qualified name) between that test and the text negates it
            tail = window[nearest[1]:]
            negated = re.search(r"(?<!:):(?!:)", tail) or re.search(r"\belse\b", tail)
            if negated:
                kind = "set" if kind == "unset" else "unset"
            if kind != want:
                bad.append("%s: the keep text of %s sits on the %s path (the state test nearest before it "
                           "is the %s test%s), want the %s path"
                           % (BACKEND, who, kind, "unset" if kind == "unset" else "set",
                              ", negated by the ':' of a conditional expression" if negated else "", want))
        self.assertOffenders(bad, "each keep line must be selected by the state it names: the model-default text "
                                  "on the unset path, the flag text on the flag path")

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
        # ... and the argument is the three-state field: a call handed the resolved bool (or the old
        # bool) would let a model's own default refuse a Dory start, which the addendum forbids
        right = re.findall(r"swa_window_dory_refused\(\s*(?:cfg\s*\.\s*)?llama_swa_window_state\b", text)
        if len(right) != 1:
            bad.append("%s: %d call(s) of swa_window_dory_refused(cfg.llama_swa_window_state, ...): the refusal "
                       "follows the flag the operator set, so the state itself must be the argument"
                       % (BACKEND, len(right)))
        wrong = re.findall(r"swa_window_dory_refused\(\s*(?:swa_window_\b|cfg\s*\.\s*llama_swa_window\b)", text)
        if wrong:
            bad.append("%s: %d call(s) of swa_window_dory_refused( handed the resolved bool or the old bool "
                       "instead of the state" % (BACKEND, len(wrong)))
        if text.count(DORY_THROW) != 1:
            bad.append("%s: the last_loop refusal's message must stay exactly as it is (1 occurrence)" % BACKEND)
        self.assertOffenders(bad, "the Dory last_loop refusal must go through the pure rule with the three-state "
                                  "field as its argument, and keep its message")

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
