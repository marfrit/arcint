#!/usr/bin/env python3
"""The per-round record for a DFlash arm.

A DFlash drafter's verify round used to write no record at all: the lane's guard
was `mtp_trace_on() && !dflash_`, so a per-round reading of that arm (its
propose, its verify, the round's own duration, the accepted and emitted counts)
had nothing to read. The rule is device-free and unit-tested
(tests/test_mtp_trace.cpp: the guard driven with a DFlash-shaped arm, and one
line a round over 32 rounds); this cell pins the site that connects it, because
the line itself needs a card and a DFlash GGUF:

  - the lane's record site goes through `mtp_trace_round_recorded` (the rule the
    unit test drives with a DFlash-shaped arm), and the guard it replaced -
    `mtp_trace_on() && !dflash_` - is gone from src/exec/backend_llama.cpp. A
    call site that re-gates on the drafter's kind is red here.

The injection's share of verify is NOT in the product: it is timed from outside
(a uprobe/perf probe on the drafter's inject, one call a verify round), so this
cell asserts no counter was added for it. A new term on the stats line for
something a debugger can time is what this check refuses.

Source-text assertions, not a run: the record needs a served DFlash arm.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "src" / "exec" / "backend_llama.cpp"
DFLASH = ROOT / "src" / "exec" / "llama_dflash.cpp"
HANDLERS = ROOT / "src" / "api" / "handlers.cpp"
STATS = ROOT / "src" / "exec" / "backend.h"

RECORD_SITE = "mtp_trace_round_recorded(mtp_trace_on(), dflash_)"
OLD_GUARD = re.compile(r"mtp_trace_on\(\)\s*&&\s*!\s*dflash_")


def read(path):
    return path.read_text(encoding="utf-8")


class MtpTraceDflashArmTest(unittest.TestCase):
    def test_the_record_site_is_not_gated_on_the_drafters_kind(self):
        src = read(BACKEND)
        self.assertEqual(src.count(RECORD_SITE), 1,
                         "the verify round's record is built at one site, through the shared rule")
        self.assertIsNone(OLD_GUARD.search(src),
                          "the record may not be gated on !dflash_ again: a DFlash arm would write no line")

    def test_the_injection_stays_an_outside_observation(self):
        # The injection is one call a verify round in the drafter; a probe on it
        # answers its duration per round without a product change, and a counter
        # would be permanent. No accrued field, no term on the stats line.
        for path in (STATS, HANDLERS, DFLASH):
            self.assertNotIn("inject_seconds", read(path), "%s: the injection is not a counter" % path.name)
        self.assertNotIn("inject", read(HANDLERS).split("decode_suffix_for")[1][:4000],
                         "the decode line carries no injection term")


if __name__ == "__main__":
    unittest.main()