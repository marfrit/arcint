#!/usr/bin/env python3
"""The card-window harness's verdict logic, without a card (TQ #465).

The harness gates the arcint 2.0.0 release window, so its verdicts are checked
before anyone spends a window on it: the q8-2d cap rule (#446: a q8_0
downgrade is only designed above 32,768 rows), the zero-downgrade gate
(/props + log), the KL line parser, the OWED-not-FAIL dep logic, the dry-run
exit, the marker discipline (tests/test_markers.cpp's rule applied to the new
docs and units), the keep patterns of tools/quantize_dory2.sh against the
shipped Dory 2.0 file's real tensor names (docs/quant-dory2-audit.md §1,
measured-here 2026-12-26), and the two systemd unit templates' shape.
"""
import configparser
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import verify_2_0_0_card_window as vw  # noqa: E402

HARNESS = TOOLS / "verify_2_0_0_card_window.py"
QUANTIZE = TOOLS / "quantize_dory2.sh"

# Representative Dory 2.0 tensor names, from the shipped BF16 file's header
# (measured-here, 2026-12-26, read-only; docs/quant-dory2-audit.md §1).
DORY2_KEEP_NAMES = [
    "loop_cond_up.weight", "loop_cond_down.weight",
    "loop_entry_gamma.weight", "loop_entry_beta.weight",
    "loop_exit_gate.weight", "loop_input_mix.weight",
    "state_update.weight",
    "blk.14.loop_gate.weight", "blk.51.loop_gamma.weight", "blk.14.loop_beta.weight",
    "blk.14.loop_adapter_up.weight", "blk.14.loop_adapter_gate.weight",
    "blk.14.loop_adapter_down.weight",
    "blk.0.ssm_alpha.weight", "blk.23.ssm_beta.weight", "blk.0.ssm_out.weight",
]
DORY2_QUANTIZED_NAMES = [
    "blk.0.attn_q.weight", "blk.0.attn_v.weight", "blk.0.attn_gate.weight",
    "blk.1.ffn_up.weight", "blk.1.ffn_down.weight",
    "token_embd.weight", "output.weight",
]
DORY2_UNQUANTIZED_NAMES = [
    "blk.0.attn_norm.weight", "blk.0.ssm_norm.weight", "output_norm.weight",
    "loop_entry_norm.weight", "state_alpha.weight", "blk.0.ssm_a",
    "blk.0.ssm_conv1d.weight", "blk.0.ssm_dt.bias", "state_update.bias",
]

# The marker list of tests/test_markers.cpp (chat-template markers are never
# typed as one literal in docs/src/tests; that file is the guard, this applies
# the same rule to the 2.0.0 release-prep additions).
MARKERS = ["<" + "thi" + "nk>", "</" + "thi" + "nk>",
           "<" + "think" + "ing>", "</" + "think" + "ing>",
           "[" + "THINK]", "[" + "/THINK]",
           "<" + "|chan" + "nel>" + "thought", "<" + "chan" + "nel|>",
           "<" + "|tool" + "_call>", "<" + "tool" + "_call|>",
           "<" + "|im_" + "start" + "|" + ">", "<" + "|im_" + "end" + "|" + ">"]


def run_quantize_print_flags():
    """The keep patterns the shipped script would actually pass to
    llama-quantize, via its own --print-flags (a dummy input file suffices)."""
    with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
        f.write(b"GGUF")
        f.flush()
        out = subprocess.run(
            ["bash", str(QUANTIZE), "--input", f.name, "--ftype", "q8_0",
             "--print-flags"],
            capture_output=True, text=True, check=True)
    pats = []
    for line in out.stdout.splitlines():
        pat, _, typ = line.rpartition("=")
        assert typ == "f16", "keep type drifted from f16: %r" % line
        pats.append(re.compile(pat))
    assert pats, "the script printed no keep patterns"
    return pats


class TestSuiteRegistry(unittest.TestCase):
    def test_five_suites_sixteen_legs(self):
        names = [s for s, _ in vw.SUITES]
        self.assertEqual(names, ["q8gemm", "dory2", "neutrino2", "nanbeige", "drafter"])
        legs = vw.ALL_LEGS
        self.assertEqual(len(legs), 16)
        ids = [l.id for l in legs]
        self.assertEqual(len(ids), len(set(ids)), "leg ids must be unique")

    def test_every_leg_states_its_gate_and_tq(self):
        for leg in vw.ALL_LEGS:
            self.assertTrue(leg.gate.strip(), leg.id)
            self.assertTrue(re.search(r"#\d{3}", leg.tq), leg.id)
            self.assertTrue(callable(leg.run_fn), leg.id)
            self.assertTrue(leg.title.strip(), leg.id)

    def test_every_dep_has_a_satisfy_hint(self):
        deps = set()
        for leg in vw.ALL_LEGS:
            deps.update(leg.deps)
        for d in deps:
            self.assertIn(d, vw.SATISFY, "no SATISFY hint for dep %r" % d)

    def test_owed_when_deps_missing_and_hints_resolve(self):
        ctx = vw.Config(arcint="/nonexistent/arcint", tbo="", perplexity="",
                        dflash2_test="", dory2_ref="/nonexistent/r.gguf",
                        glimmer_q8="/nonexistent/g.gguf",
                        neutrino2="/nonexistent/n.gguf",
                        nanbeige_q8="/nonexistent/q.gguf",
                        nanbeige_ref="/nonexistent/b.gguf")
        deps = vw.Deps(ctx)
        for leg in vw.ALL_LEGS:
            missing = vw.leg_missing_deps(leg, deps, ctx)
            if not leg.deps:
                continue
            self.assertTrue(missing, "%s has deps but none missing?" % leg.id)
            # main() builds this exact line; it must not raise or print "?".
            hints = [vw.SATISFY.get(m.split("[")[0], "?") for m in missing]
            self.assertNotIn("?", hints, leg.id)


class TestParsers(unittest.TestCase):
    def test_slot_rates(self):
        text = ("x slot 0: prefill   123 tok in  4.56 s ( 27.0 t/s) | cache hit\n"
                "slot 0: decode    64 tok in  2.10 s ( 30.5 t/s)\n")
        rates = vw.parse_slot_rates(text)
        self.assertAlmostEqual(rates["prefill"]["tok_s"], 27.0)
        self.assertEqual(rates["prefill"]["tokens"], 123)
        self.assertAlmostEqual(rates["decode"]["tok_s"], 30.5)

    def test_mean_kld(self):
        text = ("====== KL divergence statistics ======\n"
                "Mean    KLD:   0.012345 ±  0.000123\n")
        self.assertAlmostEqual(vw.parse_mean_kld(text), 0.012345)
        self.assertIsNone(vw.parse_mean_kld("no kl here"))

    def test_case_counting_strips_ansi(self):
        text = "\x1b[1;32mOK\x1b[0m \x1b[1;31mFAIL\x1b[0m\n"
        self.assertEqual(vw.ok_case_count(text), 1)
        self.assertEqual(vw.fail_case_count(text), 1)
        self.assertEqual(vw.ok_case_count("nothing ran"), 0)

    def test_fmt_cmd_marks_unset(self):
        self.assertEqual(vw.fmt_cmd(["", "-o", "X"]), "<unset> -o X")


class TestQ82dVerdicts(unittest.TestCase):
    def test_cap_rule(self):
        # #446: one TAKEN a process; the big head's no-fit above the cap is the
        # cap working as designed; anything at or under the cap is a violation.
        taken = ("TAKEN src=opencl op=MUL_MAT type=q8_0 path=2d-int8 k=1024 m=512 n=2048 wg=8x1\n")
        over = ("DOWNGRADE op=MUL_MAT type=q8_0 k=3072 m=202048 cols=16+ path=tile reason=q8-2d-no-fit\n")
        t, viol, info = vw.q8_2d_verdicts(taken + over)
        self.assertEqual(t, 1)
        self.assertEqual(viol, [])
        self.assertEqual(len(info), 1)

        under = ("DOWNGRADE op=MUL_MAT type=q8_0 k=3072 m=4096 cols=16+ path=tile reason=q8-2d-no-fit\n")
        _, viol, _ = vw.q8_2d_verdicts(taken + under)
        self.assertEqual(len(viol), 1, "a q8_0 downgrade under the cap must fail")

        nb = "DOWNGRADE op=MUL_MAT type=q8_0 k=1024 m=64 cols=16+ path=tile reason=q8-2d-not-built\n"
        _, viol, _ = vw.q8_2d_verdicts(nb)
        self.assertEqual(len(viol), 1, "not-built means the lever was off")

    def test_no_taken_is_not_a_pass(self):
        t, _, _ = vw.q8_2d_verdicts("nothing about q8 here\n")
        self.assertEqual(t, 0)


class TestZeroDowngrade(unittest.TestCase):
    def test_clean(self):
        viol, seen = vw.zero_downgrade_violations({"downgrades": []}, set(), "no lines\n")
        self.assertEqual(viol, [])

    def test_new_key_fails_and_accepted_passes(self):
        props = {"downgrades": [{"key": "src=opencl op=MUL_MAT type=f32 k=128 cols=1-4 path=generic reason=no-fast-path", "count": 3}]}
        key = props["downgrades"][0]["key"]
        viol, seen = vw.zero_downgrade_violations(props, set(), "")
        self.assertEqual(len(viol), 1, "an unaccepted downgrade key must fail")
        viol, _ = vw.zero_downgrade_violations(props, {key}, "")
        self.assertEqual(viol, [], "an accepted key must not fail")

    def test_missing_field_fails(self):
        # An old binary must not read as a clean one (downgrade_check.py's rule).
        viol, _ = vw.zero_downgrade_violations({}, set(), "")
        self.assertEqual(len(viol), 1)

    def test_log_line_without_props_match_fails(self):
        line = "DOWNGRADE src=opencl op=MUL_MAT type=bf16 k=99 cols=16+ path=generic reason=no-fast-path\n"
        viol, _ = vw.zero_downgrade_violations({"downgrades": []}, set(), line)
        self.assertEqual(len(viol), 1, "a log DOWNGRADE line must not slip past an empty props")


class TestDryRun(unittest.TestCase):
    def _run(self, *extra):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "art"
            proc = subprocess.run(
                [sys.executable, str(HARNESS), "--dry-run", "--out", str(out)] + list(extra),
                capture_output=True, text=True, timeout=120)
            mpath = out / "manifest.json"
            hpath = out / "header.txt"
            manifest = json.loads(mpath.read_text()) if mpath.exists() else None
            header = hpath.read_text() if hpath.exists() else ""
        return proc, manifest, header

    def test_dry_run_exits_zero_and_writes_artifacts(self):
        proc, manifest, header = self._run()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIsNotNone(manifest)
        self.assertEqual(len(manifest["results"]), 16)
        self.assertIn("cards by PCI id", header)
        self.assertIn("seat:", header)

    def test_only_selector_and_card(self):
        proc, manifest, _ = self._run("--card", "B70", "--only", "dory2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual({r["suite"] for r in manifest["results"]}, {"dory2"})
        self.assertEqual(len(manifest["results"]), 6)

    def test_unknown_suite_is_a_usage_error(self):
        proc, _, _ = self._run("--only", "dory3")
        self.assertEqual(proc.returncode, 2)


class TestQuantizeHelper(unittest.TestCase):
    def test_keep_patterns_match_the_shipped_names(self):
        pats = run_quantize_print_flags()
        for name in DORY2_KEEP_NAMES:
            self.assertTrue(any(p.search(name) for p in pats),
                            "keep pattern missed %s" % name)
        for name in DORY2_QUANTIZED_NAMES:
            self.assertFalse(any(p.search(name) for p in pats),
                             "keep pattern over-matched %s" % name)
        for name in DORY2_UNQUANTIZED_NAMES:
            self.assertFalse(any(p.search(name) for p in pats),
                             "keep pattern over-matched %s" % name)

    def test_ftype_validation(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(b"GGUF")
            f.flush()
            for bad in ("q9_x", "Q8_0", "fp16"):
                proc = subprocess.run(
                    ["bash", str(QUANTIZE), "--input", f.name, "--ftype", bad,
                     "--print-flags"],
                    capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2, "ftype %r must be rejected" % bad)


class TestSystemdUnits(unittest.TestCase):
    def _parse(self, name):
        path = ROOT / "contrib" / "systemd" / name
        self.assertTrue(path.exists(), path)
        cp = configparser.ConfigParser(interpolation=None, strict=True)
        cp.read_string(path.read_text())
        return cp, path.read_text()

    def test_dory2_unit(self):
        cp, text = self._parse("arcint-dory2.service")
        for section in ("Unit", "Service", "Install"):
            self.assertIn(section, cp.sections())
        ex = cp["Service"]["ExecStart"]
        self.assertIn("/usr/bin/arcint", ex)
        self.assertIn("--gguf /models/gguf/dory2.0-4b/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf", ex)
        self.assertIn("--served-model-name dory2", ex)
        self.assertIn("--llama-dory-loops 4", ex)
        self.assertIn("--llama-dory-kv per_loop", ex)
        self.assertTrue(cp["Unit"]["Conflicts"].strip())
        self.assertEqual(cp["Install"]["WantedBy"], "default.target")
        self.assertIn("TBD", text, "measured numbers stay TBD until the window")

    def test_neutrino2_unit(self):
        cp, text = self._parse("arcint-neutrino2.service")
        for section in ("Unit", "Service", "Install"):
            self.assertIn(section, cp.sections())
        ex = cp["Service"]["ExecStart"]
        self.assertIn("/usr/bin/arcint", ex)
        self.assertIn("--gguf /models/gguf/neutrino2/Neutrino-2-FV51.gguf", ex)
        self.assertIn("--served-model-name neutrino2", ex)
        self.assertTrue(cp["Unit"]["Conflicts"].strip())
        self.assertEqual(cp["Install"]["WantedBy"], "default.target")
        self.assertIn("TBD", text)


class TestMarkerDiscipline(unittest.TestCase):
    def test_no_chat_template_marker_literals(self):
        files = [HARNESS, QUANTIZE,
                 ROOT / "contrib" / "systemd" / "arcint-dory2.service",
                 ROOT / "contrib" / "systemd" / "arcint-neutrino2.service",
                 ROOT / "docs" / "quant-dory2-audit.md",
                 ROOT / "docs" / "qfndev-retirement.md"]
        release = ROOT / "docs" / "release-2.0.0.md"
        if release.exists():
            files.append(release)
        for path in files:
            text = path.read_text(errors="replace")
            for marker in MARKERS:
                self.assertNotIn(marker, text,
                                 "%s contains the literal %r" % (path.name, marker))


if __name__ == "__main__":
    unittest.main()