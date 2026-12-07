#!/usr/bin/env python3
"""Unit tests for tools/kld_capture.py. Python 3 stdlib only, no venv, no
model, no card.

The cell that matters is the boundary refusal: a capture that cannot serve the
gate must be refused BY NAME, and the arithmetic of "cannot" has an off-by-one
in it that is worth pinning from both sides.
"""
import ast
import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kld_capture as kc  # noqa: E402


class Args:
    """A stand-in for argparse's namespace."""

    def __init__(self, **kw):
        self.reference_bin = "/nonexistent/llama-perplexity"
        self.reference_checkout = None
        self.model = "/nonexistent/model.gguf"
        self.corpus = "/nonexistent/corpus.txt"
        self.out = "/nonexistent/out.dat"
        self.n_ctx = 4096
        self.chunks = 2
        self.batch = 512
        self.threads = 8
        self.hash_model = False
        self.__dict__.update(kw)


class ThePriceFormula(unittest.TestCase):
    """How many rows of a T-token window the QSA price TOUCHES. Pinned to the
    two measured points, because reasoning about index arithmetic produced the
    wrong answer here once (`T - 1 - boundary`, which gives 0 and 28)."""

    MEASURED_ROWS = {2052: 1, 2080: 29}

    def test_the_formula_reproduces_both_measured_rows(self):
        for T, affected in self.MEASURED_ROWS.items():
            self.assertEqual(kc.rows_past_boundary(T), affected,
                             f"T={T}: the recorded measurement is "
                             f"{affected}/{T} rows")

    def test_the_boundary_is_not_the_budget(self):
        """2048 is the QSA budget; 2051 is the measured boundary."""
        self.assertEqual(kc.QSA_BOUNDARY_TOKENS, 2051)
        self.assertEqual(kc.rows_past_boundary(2048), 0)


class WhatACaptureContains(unittest.TestCase):
    """`llama-perplexity` records only the SECOND HALF of each window. These
    figures come from a real capture, not from the source alone."""

    # MEASURED: a `-c 4096 --chunks 2` capture of the shipped artifact.
    # File layout is "_logits_" + n_ctx + n_vocab + n_chunk + token ids, then
    # one row of 2*((n_vocab+1)//2)+4 uint16 per recorded token.
    CAPTURE_BYTES = 2_033_309_700
    CAPTURE_N_CTX = 4096
    CAPTURE_N_CHUNK = 2
    CAPTURE_N_VOCAB = 248_320

    def test_the_recorded_row_count_matches_the_measured_file_exactly(self):
        nv = 2 * ((self.CAPTURE_N_VOCAB + 1) // 2) + 4
        header = 8 + 4 + 4 + 4 + self.CAPTURE_N_CHUNK * self.CAPTURE_N_CTX * 4
        body = self.CAPTURE_BYTES - header
        self.assertEqual(body % (nv * 2), 0,
                         "the file does not divide into whole rows; the "
                         "layout assumed here is wrong")
        rows_in_file = body // (nv * 2)
        per_window = kc.recorded_rows(self.CAPTURE_N_CTX)[2]
        self.assertEqual(rows_in_file, self.CAPTURE_N_CHUNK * per_window,
                         f"the file holds {rows_in_file} rows; the model says "
                         f"{self.CAPTURE_N_CHUNK} x {per_window}")

    def test_the_recorded_range_is_the_second_half(self):
        first, last, count = kc.recorded_rows(4096)
        self.assertEqual((first, last, count), (2048, 4094, 2047))

    def test_the_capture_width_that_looks_fine_and_is_not(self):
        """THE DEFECT THIS MODEL EXISTS FOR. A 4096 window obviously crosses
        the boundary, so a check on the WINDOW passes it -- and the capture
        holds three usable rows below the boundary against 2044 above."""
        below, at_or_above = kc.rows_by_side(4096)
        self.assertEqual((below, at_or_above), (3, 2044))
        with self.assertRaises(kc.CaptureRefusal):
            kc.check_capture_serves_both_sides(4096, 256)

    def test_a_window_that_records_nothing_above_the_boundary(self):
        below, at_or_above = kc.rows_by_side(2048)
        self.assertEqual(at_or_above, 0)
        with self.assertRaises(kc.CaptureRefusal):
            kc.check_capture_serves_both_sides(2048, 1)

    def test_the_balanced_width_really_maximises_the_scarcer_side(self):
        best_n, best_rows = kc.balanced_n_ctx()
        self.assertEqual(min(kc.rows_by_side(best_n)), best_rows)
        for n in range(kc.QSA_BOUNDARY_TOKENS + 2, 2 * kc.QSA_BOUNDARY_TOKENS):
            self.assertLessEqual(min(kc.rows_by_side(n)), best_rows,
                                 f"n_ctx={n} beats the balanced width")

    def test_a_balanced_width_is_accepted_and_reports_both_sides(self):
        best_n, _ = kc.balanced_n_ctx()
        below, at_or_above = kc.check_capture_serves_both_sides(best_n, 256)
        self.assertGreaterEqual(below, 256)
        self.assertGreaterEqual(at_or_above, 256)

    def test_the_refusal_names_the_boundary_and_a_usable_width(self):
        with self.assertRaises(kc.CaptureRefusal) as caught:
            kc.check_capture_serves_both_sides(4096, 256)
        msg = str(caught.exception)
        self.assertIn(str(kc.QSA_BOUNDARY_TOKENS), msg)
        self.assertIn(str(kc.balanced_n_ctx()[0]), msg)
        self.assertIn("2.385560e-02", msg)
        self.assertIn("SECOND HALF", msg)


class Command(unittest.TestCase):
    def test_the_capture_flag_is_the_upstream_one(self):
        cmd = kc.build_command(Args())
        self.assertIn("--kl-divergence-base", cmd)
        self.assertEqual(cmd[cmd.index("--kl-divergence-base") + 1],
                         "/nonexistent/out.dat")

    def test_the_comparison_flag_is_never_issued(self):
        """The brief's line: build the capture, not the comparison. A bare
        `--kl-divergence` here would silently turn a capture run into a
        comparison against a file that does not exist."""
        self.assertNotIn("--kl-divergence", kc.build_command(Args()))

    def test_every_knob_reaches_the_command(self):
        cmd = kc.build_command(Args(n_ctx=2736, chunks=3, batch=256, threads=4))
        for flag, want in (("-c", "2736"), ("--chunks", "3"),
                           ("-b", "256"), ("-t", "4")):
            self.assertEqual(cmd[cmd.index(flag) + 1], want, flag)


class Manifest(unittest.TestCase):
    def test_the_manifest_hashes_the_capture_not_only_its_inputs(self):
        """A manifest that describes inputs and not the output cannot tell a
        complete capture from a truncated one."""
        with tempfile.TemporaryDirectory() as d:
            for name, body in (("bin", b"\x7fELF"), ("corpus", b"hello"),
                               ("out", b"logits")):
                with open(os.path.join(d, name), "wb") as fh:
                    fh.write(body)
            args = Args(reference_bin=os.path.join(d, "bin"),
                        corpus=os.path.join(d, "corpus"),
                        out=os.path.join(d, "out"))
            man = kc.manifest(args, (3, 2044), 0.0, 1.5, 0, "tail")
            self.assertEqual(man["capture"]["bytes"], len(b"logits"))
            self.assertEqual(len(man["capture"]["sha256"]), 64)
            self.assertEqual(len(man["corpus"]["sha256"]), 64)
            self.assertEqual(len(man["reference"]["binary_sha256"]), 64)
            self.assertIsNone(man["model"]["sha256"])   # --hash-model off
            self.assertEqual(man["qsa_boundary_tokens"], 2051)
            self.assertEqual(man["recorded_rows_below_boundary"], 3)
            self.assertEqual(man["recorded_rows_at_or_above_boundary"], 2044)
            self.assertEqual(man["recorded_rows_per_window"], 2047)
            json.dumps(man)                              # must be serialisable

    def test_a_missing_capture_file_is_recorded_as_absent_not_as_zero_hash(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("bin", "corpus"):
                with open(os.path.join(d, name), "wb") as fh:
                    fh.write(b"x")
            args = Args(reference_bin=os.path.join(d, "bin"),
                        corpus=os.path.join(d, "corpus"),
                        out=os.path.join(d, "never-written"))
            man = kc.manifest(args, (1, 1), 0.0, 0.1, 1, "boom")
            self.assertEqual(man["capture"]["bytes"], 0)
            self.assertIsNone(man["capture"]["sha256"])


class Cli(unittest.TestCase):
    BASE = ["--reference-bin", "b", "--model", "m", "--corpus", "c", "--out", "o"]

    def test_dry_run_refuses_a_width_whose_rows_land_on_one_side(self):
        with self.assertRaises(kc.CaptureRefusal):
            kc.main(self.BASE + ["--n-ctx", "2048", "--dry-run"])

    def test_dry_run_refuses_the_width_that_merely_crosses_the_boundary(self):
        """4096 is the width the first version of this tool accepted."""
        with self.assertRaises(kc.CaptureRefusal):
            kc.main(self.BASE + ["--n-ctx", "4096", "--dry-run"])

    def test_dry_run_accepts_the_balanced_width(self):
        best_n, _ = kc.balanced_n_ctx()
        self.assertEqual(
            kc.main(self.BASE + ["--n-ctx", str(best_n), "--dry-run"]), 0)

    def test_the_minimum_each_side_is_the_callers(self):
        """4096 is refused at the default and admitted at 3, because 3 is what
        it has below the boundary. The knob is not a way to pretend."""
        with self.assertRaises(kc.CaptureRefusal):
            kc.main(self.BASE + ["--n-ctx", "4096", "--dry-run"])
        self.assertEqual(
            kc.main(self.BASE + ["--n-ctx", "4096", "--min-rows-each-side",
                                 "3", "--dry-run"]), 0)

    def test_one_chunk_is_allowed_over_a_long_enough_corpus(self):
        """It was refused, on a rationale that belonged to the corpus."""
        best_n, _ = kc.balanced_n_ctx()
        with tempfile.TemporaryDirectory() as d:
            corpus = os.path.join(d, "corpus")
            with open(corpus, "wb") as fh:
                fh.write(b"x" * (8 * best_n))
            self.assertEqual(
                kc.main(["--reference-bin", "b", "--model", "m", "--corpus",
                         corpus, "--out", "o", "--n-ctx", str(best_n),
                         "--chunks", "1", "--dry-run"]), 0)

    def test_zero_chunks_is_refused(self):
        best_n, _ = kc.balanced_n_ctx()
        with self.assertRaises(kc.CaptureRefusal):
            kc.main(self.BASE + ["--n-ctx", str(best_n), "--chunks", "0",
                                 "--dry-run"])


class CorpusLength(unittest.TestCase):
    def test_a_corpus_that_cannot_reach_two_windows_is_refused(self):
        """A token is at least one byte, so this bound cannot be wrong."""
        with tempfile.TemporaryDirectory() as d:
            corpus = os.path.join(d, "corpus")
            with open(corpus, "wb") as fh:
                fh.write(b"x" * 100)
            with self.assertRaises(kc.CaptureRefusal) as caught:
                kc.check_corpus_long_enough(corpus, 2736)
            self.assertIn("5,472", str(caught.exception))

    def test_a_corpus_that_could_reach_it_is_not_refused(self):
        with tempfile.TemporaryDirectory() as d:
            corpus = os.path.join(d, "corpus")
            with open(corpus, "wb") as fh:
                fh.write(b"x" * 200_000)
            self.assertEqual(kc.check_corpus_long_enough(corpus, 2736), 200_000)

    def test_a_missing_corpus_is_the_runners_error_not_this_check(self):
        self.assertIsNone(
            kc.check_corpus_long_enough("/nonexistent/corpus", 2736))


# THE BASE ARM'S FIXED ENVIRONMENT, written out by hand. These literals are
# the contract; nothing here is derived from `kld_capture` or from its own
# constants.
BASE_ENV_BLOCK_LITERAL = (
    ("GGML_OPENCL_DEPTH_MIX", "0"),
    ("GGML_OPENCL_LOOP_CONTROL", "0"),
    ("GGML_OPENCL_FA_PORT", "0"),
)

BASE_ENV_ZERO_LITERAL = {
    "GGML_OPENCL_DEPTH_MIX": "0",
    "GGML_OPENCL_LOOP_CONTROL": "0",
    "GGML_OPENCL_FA_PORT": "0",
}

BASE_ENV_LINE_LITERAL = (
    "[kld-capture] base env (fixed, base arm only): GGML_OPENCL_DEPTH_MIX=0 "
    "GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0")

BASE_ENV_REFUSAL_ONE_LITERAL = (
    "base arm: GGML_OPENCL_FA_PORT='1' in the environment. The CPU base runs "
    "only with GGML_OPENCL_DEPTH_MIX=0 GGML_OPENCL_LOOP_CONTROL=0 "
    "GGML_OPENCL_FA_PORT=0 (each unset or the exact text 0): a base made with "
    "one of these switches on is not a base. Unset it or set it to 0.")

BASE_ENV_REFUSAL_TWO_LITERAL = (
    "base arm: GGML_OPENCL_DEPTH_MIX='nofold', GGML_OPENCL_FA_PORT='1' in "
    "the environment. The CPU base runs only with GGML_OPENCL_DEPTH_MIX=0 "
    "GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0 (each unset or the "
    "exact text 0): a base made with one of these switches on is not a base. "
    "Unset it or set it to 0.")

SWITCH_NAMES = ("GGML_OPENCL_DEPTH_MIX", "GGML_OPENCL_LOOP_CONTROL",
                "GGML_OPENCL_FA_PORT")

# WHAT A CPU-ONLY BINARY LISTS, and what a GPU-backend one names. The listing
# comes from the pin's `--list-devices`: a header and either `  (none)` or one
# `  NAME: DESC (...)` line per non-CPU device. The device names are the pin's
# own: GPUOpenCL, SYCLn, Vulkan<idx>, CUDA<idx>.
CPU_LISTING_LITERAL = ["Available devices:", "  (none)"]

CPU_PROBE_LINES = ["printf 'Available devices:\\n  (none)\\n'", "exit 0"]

GPU_LISTINGS = (
    ("OpenCL", ("GPUOpenCL: Fake accelerator (8192 MiB, 8000 MiB free)",)),
    ("SYCL", ("SYCL0: Fake accelerator (8192 MiB, 8000 MiB free)",)),
    ("Vulkan", ("Vulkan0: Fake accelerator (8192 MiB, 8000 MiB free)",)),
    ("CUDA", ("CUDA0: Fake accelerator (8192 MiB, 8000 MiB free)",)),
    ("two OpenCL devices",
     ("GPUOpenCL: Fake accelerator (8192 MiB, 8000 MiB free)",
      "GPUOpenCL1: Fake accelerator (8192 MiB, 8000 MiB free)")),
)

DEVICE_REFUSAL_TEMPLATE = (
    "base arm: {bin} lists a non-CPU device, so the base would not be "
    "CPU-only: {line}")

PROBE_FAILURE_TEMPLATE = (
    "base arm: {bin} --list-devices failed (rc {rc}); a CPU-only base cannot "
    "be proven")

DRY_RUN_PROBE_SKIP_LITERAL = "base arm: device probe skipped (--dry-run)"

BEST_N = kc.balanced_n_ctx()[0]


def _listing_probe_lines(devices):
    """The shell lines a fake prints for `--list-devices`: the header and one
    `  NAME: ...` line per device."""
    lines = ["printf 'Available devices:\\n'"]
    lines += ["printf '  " + device + "\\n'" for device in devices]
    lines += ["exit 0"]
    return lines


def _write_fake_binary(directory, probe_lines):
    """A stand-in for `llama-perplexity`. Given `--list-devices` it appends one
    line to the file named by `KLB_PROBE_COUNT` (when set) and prints the
    listing built from `probe_lines`; given a capture invocation it records its
    argv and environment and writes the capture file, whose path is the
    command's last argument."""
    path = os.path.join(directory, "fake-perplexity")
    script = ["#!/bin/sh",
              'for a in "$@"; do',
              '  if [ "$a" = "--list-devices" ]; then',
              '    if [ -n "$KLB_PROBE_COUNT" ]; then',
              "      printf 'probe\\n' >> \"$KLB_PROBE_COUNT\"",
              '    fi']
    script += ["    " + line for line in probe_lines]
    script += ["  fi", "done",
               'for a in "$@"; do last="$a"; done',
               '/usr/bin/env > "$last.child-env"',
               "printf '%s\\n' \"$@\" > \"$last.argv\"",
               "printf logits > \"$last\"", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(script))
    os.chmod(path, 0o755)
    return path


def _child_env(out):
    """The environment the fake child saw, as a dict, or None if it wrote
    none."""
    path = out + ".child-env"
    if not os.path.exists(path):
        return None
    env = {}
    with open(path) as fh:
        for line in fh.read().splitlines():
            if "=" in line:
                name, value = line.split("=", 1)
                env[name] = value
    return env


class BaseArmEnvironment(unittest.TestCase):
    """The block `main` hands the base arm's child, as a pure function of the
    caller's mapping: the three switches are forced to the exact text `0`, and
    any other text is REFUSED rather than overridden."""

    def test_the_block_is_the_three_switches_at_zero(self):
        block = getattr(kc, "BASE_ENV_BLOCK", None)
        self.assertEqual(block, BASE_ENV_BLOCK_LITERAL,
                         f"the block is {block!r}")

    def test_an_empty_environment_gets_the_block(self):
        self.assertEqual(kc.base_env({}), BASE_ENV_ZERO_LITERAL)

    def test_zero_is_accepted_and_stays_zero(self):
        problems = []
        for name in SWITCH_NAMES:
            try:
                got = kc.base_env({name: "0"})
            except Exception as exc:                       # a refusal is wrong
                problems.append(f"{name}='0' was refused: {exc}")
                continue
            if got != BASE_ENV_ZERO_LITERAL:
                problems.append(f"{name}='0' gave {got!r}")
        self.assertEqual(problems, [])

    def test_the_callers_other_variables_are_kept_and_its_mapping_is_not_modified(self):
        src = {"PATH": "/x", "GGML_OPENCL_PLATFORM": "0", "KLB_MARK": "m"}
        before = dict(src)
        expected = {
            "PATH": "/x",
            "GGML_OPENCL_PLATFORM": "0",
            "KLB_MARK": "m",
            "GGML_OPENCL_DEPTH_MIX": "0",
            "GGML_OPENCL_LOOP_CONTROL": "0",
            "GGML_OPENCL_FA_PORT": "0",
        }
        got, err = None, None
        try:
            got = kc.base_env(src)
        except Exception as exc:
            err = exc
        problems = []
        if err is not None:
            problems.append(f"the caller's mapping was refused: {err}")
        if got != expected:
            problems.append(f"the result is {got!r}, not {expected!r}")
        if src != before:
            problems.append(f"the caller's mapping changed: {src!r}")
        if got is src:
            problems.append("the result is the caller's own mapping")
        self.assertEqual(problems, [])

    def test_any_other_text_is_refused(self):
        values = ("1", "on", "nofold", "f32", "", " 0", "00", "off")
        problems = []
        for name in SWITCH_NAMES:
            for value in values:
                try:
                    kc.base_env({name: value})
                except kc.BaseEnvRefusal:
                    continue
                except Exception as exc:
                    problems.append(f"{name}={value!r}: raised "
                                    f"{type(exc).__name__}, not BaseEnvRefusal")
                else:
                    problems.append(f"{name}={value!r}: accepted")
        self.assertEqual(problems, [])

    def test_the_refusal_text_names_the_offenders_in_block_order(self):
        with self.assertRaises(kc.BaseEnvRefusal) as caught:
            kc.base_env({"GGML_OPENCL_FA_PORT": "1"})
        self.assertEqual(str(caught.exception), BASE_ENV_REFUSAL_ONE_LITERAL)
        with self.assertRaises(kc.BaseEnvRefusal) as caught:
            kc.base_env({"GGML_OPENCL_FA_PORT": "1",
                         "GGML_OPENCL_DEPTH_MIX": "nofold",
                         "GGML_OPENCL_LOOP_CONTROL": "0"})
        self.assertEqual(str(caught.exception), BASE_ENV_REFUSAL_TWO_LITERAL)

    def test_the_refusal_has_its_own_exit_code(self):
        problems = []
        code = getattr(kc, "BASE_ENV_REFUSAL_EXIT", None)
        if code != 3:
            problems.append(f"BASE_ENV_REFUSAL_EXIT is {code!r}")
        cls = getattr(kc, "BaseEnvRefusal", None)
        if cls is None:
            problems.append("BaseEnvRefusal is missing")
        elif not issubclass(cls, RuntimeError):
            problems.append("BaseEnvRefusal is not a RuntimeError")
        elif issubclass(cls, kc.CaptureRefusal):
            problems.append("BaseEnvRefusal is a CaptureRefusal")
        self.assertEqual(problems, [])

    def test_the_line_names_the_block(self):
        self.assertEqual(kc.base_env_line(), BASE_ENV_LINE_LITERAL)


class BaseArmLaunch(unittest.TestCase):
    """The launch itself: from `kld_capture.main` down to `subprocess.run`,
    with a real child process. The base arm is CPU-only, its three switches
    are fixed to 0 in the child, and the device proof is recorded."""

    def _fixture(self, directory, probe_lines):
        fake = _write_fake_binary(directory, probe_lines)
        corpus = os.path.join(directory, "corpus")
        with open(corpus, "wb") as fh:
            fh.write(b"x" * (8 * BEST_N))
        out = os.path.join(directory, "out.dat")
        argv = ["--reference-bin", fake, "--model", "m", "--corpus", corpus,
                "--out", out, "--n-ctx", str(BEST_N)]
        return {"fake": fake, "corpus": corpus, "out": out, "argv": argv}

    def test_the_child_gets_the_block_when_the_caller_set_nothing(self):
        problems = []
        for case in ({}, dict(BASE_ENV_ZERO_LITERAL)):
            with tempfile.TemporaryDirectory() as d:
                f = self._fixture(d, CPU_PROBE_LINES)
                captured = io.StringIO()
                rc, err, added = None, None, []
                try:
                    with mock.patch.dict(os.environ, case, clear=True):
                        with contextlib.redirect_stdout(captured):
                            rc = kc.main(f["argv"])
                        added = [n for n in SWITCH_NAMES
                                 if n not in case and n in os.environ]
                except Exception as exc:
                    err = exc
                label = "caller set nothing" if not case else "caller set 0"
                if err is not None:
                    problems.append(f"{label}: main raised "
                                    f"{type(err).__name__}: {err}")
                    continue
                if rc != 0:
                    problems.append(f"{label}: main returned {rc}")
                child = _child_env(f["out"])
                if child is None:
                    problems.append(f"{label}: the child wrote no environment")
                else:
                    for name in SWITCH_NAMES:
                        if child.get(name) != "0":
                            problems.append(f"{label}: the child's {name} is "
                                            f"{child.get(name)!r}")
                if added:
                    problems.append(f"{label}: os.environ gained {added}")
        self.assertEqual(problems, [])

    def test_the_child_keeps_the_callers_other_variables(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, CPU_PROBE_LINES)
            captured = io.StringIO()
            err = None
            try:
                with mock.patch.dict(os.environ, {"KLB_MARK": "m"},
                                     clear=True):
                    with contextlib.redirect_stdout(captured):
                        kc.main(f["argv"])
            except Exception as exc:
                err = exc
            if err is not None:
                problems.append(f"main raised {type(err).__name__}: {err}")
            child = _child_env(f["out"])
            if child is None:
                problems.append("the child wrote no environment")
            else:
                if child.get("KLB_MARK") != "m":
                    problems.append("the child's KLB_MARK is "
                                    f"{child.get('KLB_MARK')!r}")
                for name in SWITCH_NAMES:
                    if child.get(name) != "0":
                        problems.append(f"the child's {name} is "
                                        f"{child.get(name)!r}")
        self.assertEqual(problems, [])

    def test_a_switch_that_is_on_refuses_before_the_launch(self):
        problems = []
        for name in SWITCH_NAMES:
            with tempfile.TemporaryDirectory() as d:
                f = self._fixture(d, CPU_PROBE_LINES)
                captured = io.StringIO()
                rc, raised, err = None, False, None
                try:
                    with mock.patch.dict(os.environ, {name: "1"}, clear=True):
                        with contextlib.redirect_stdout(captured):
                            rc = kc.main(f["argv"])
                except kc.BaseEnvRefusal:
                    raised = True
                except Exception as exc:
                    err = exc
                if err is not None:
                    problems.append(f"{name}=1: main raised "
                                    f"{type(err).__name__}: {err}")
                    continue
                if not raised:
                    problems.append(f"{name}=1: no refusal, main returned {rc}")
                for suffix in ("", ".child-env", ".manifest.json"):
                    if os.path.exists(f["out"] + suffix):
                        problems.append(f"{name}=1: {f['out']}{suffix} written")
                if captured.getvalue() != "":
                    problems.append(f"{name}=1: stdout was "
                                    f"{captured.getvalue()!r}")
        self.assertEqual(problems, [])

    def test_dry_run_refuses_too(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, CPU_PROBE_LINES)
            captured = io.StringIO()
            raised, err = False, None
            try:
                with mock.patch.dict(os.environ,
                                     {"GGML_OPENCL_LOOP_CONTROL": "f32"},
                                     clear=True):
                    with contextlib.redirect_stdout(captured):
                        kc.main(f["argv"] + ["--dry-run"])
            except kc.BaseEnvRefusal:
                raised = True
            except Exception as exc:
                err = exc
            if err is not None:
                problems.append(f"main raised {type(err).__name__}: {err}")
            elif not raised:
                problems.append("--dry-run did not refuse")
            if captured.getvalue() != "":
                problems.append(f"stdout was {captured.getvalue()!r}")
        self.assertEqual(problems, [])

    def test_main_prints_the_line_once_directly_before_the_command(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, CPU_PROBE_LINES)
            captured = io.StringIO()
            rc = None
            with mock.patch.dict(os.environ, {}, clear=True):
                with contextlib.redirect_stdout(captured):
                    rc = kc.main(f["argv"] + ["--dry-run"])
            if rc != 0:
                problems.append(f"--dry-run returned {rc}")
            lines = captured.getvalue().splitlines()
            seen = lines.count(BASE_ENV_LINE_LITERAL)
            if seen != 1:
                problems.append(f"the base env line occurs {seen} times")
            expected = "[kld-capture] " + " ".join(kc.build_command(
                Args(reference_bin=f["fake"], model="m", corpus=f["corpus"],
                     out=f["out"], n_ctx=BEST_N, chunks=1)))
            if seen == 1:
                at = lines.index(BASE_ENV_LINE_LITERAL)
                if at + 1 >= len(lines) or lines[at + 1] != expected:
                    problems.append("the command does not follow the line")
        self.assertEqual(problems, [])

    def test_the_launch_passes_the_base_environment(self):
        tree = ast.parse(inspect.getsource(kc))
        problems = []

        def subprocess_calls(node):
            found = []
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    fn = child.func
                    if (isinstance(fn, ast.Attribute)
                            and isinstance(fn.value, ast.Name)
                            and fn.value.id == "subprocess"):
                        found.append(child)
            return found

        all_calls = subprocess_calls(tree)
        if len(all_calls) != 3:
            problems.append(f"{len(all_calls)} calls on `subprocess` in the module")

        enclosing = {}

        def walk(node, inside):
            if isinstance(node, ast.FunctionDef):
                inside = node.name
            if isinstance(node, ast.Call):
                enclosing[id(node)] = inside
            for child in ast.iter_child_nodes(node):
                walk(child, inside)

        walk(tree, None)

        forbidden = []
        for child in ast.walk(tree):
            if isinstance(child, ast.Call):
                fn = child.func
                if (isinstance(fn, ast.Attribute)
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id == "os"
                        and (fn.attr in ("system", "popen")
                             or fn.attr.startswith(("exec", "spawn",
                                                    "posix_spawn")))):
                    forbidden.append(fn.attr)
        if forbidden:
            problems.append(f"os process calls: {forbidden}")

        main_fn = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "main":
                main_fn = node
        if main_fn is None:
            problems.append("the module has no `main` function")
        else:
            main_calls = subprocess_calls(main_fn)
            if len(main_calls) != 1:
                problems.append(f"{len(main_calls)} subprocess calls in main")
            else:
                launch = main_calls[0]
                env_kw = [kw for kw in launch.keywords if kw.arg == "env"]
                if len(env_kw) != 1:
                    problems.append("the launch has no single `env` keyword")
                else:
                    value = env_kw[0].value
                    if not isinstance(value, ast.Name):
                        problems.append("the launch's `env` is not a plain name")
                    else:
                        name = value.id
                        assigns = [n for n in ast.walk(main_fn)
                                   if isinstance(n, ast.Assign)
                                   and any(isinstance(t, ast.Name)
                                           and t.id == name
                                           for t in n.targets)]
                        if len(assigns) != 1:
                            problems.append(f"{len(assigns)} assignments to "
                                            f"`{name}` in main")
                        else:
                            assignment = assigns[0]
                            call = assignment.value
                            if not (isinstance(call, ast.Call)
                                    and isinstance(call.func, ast.Name)
                                    and call.func.id == "base_env"):
                                problems.append(f"`{name}` is not base_env(...)")
                            else:
                                args = call.args
                                if (call.keywords or len(args) != 1
                                        or not isinstance(args[0], ast.Attribute)
                                        or not isinstance(args[0].value,
                                                          ast.Name)
                                        or args[0].value.id != "os"
                                        or args[0].attr != "environ"):
                                    problems.append(f"`{name}` is not "
                                                    "base_env(os.environ)")
                                if assignment.lineno >= launch.lineno:
                                    problems.append("the assignment is not "
                                                    "before the launch")

        others = [call for call in all_calls
                  if enclosing.get(id(call)) not in ("main", "git_head")]
        if len(others) != 1:
            problems.append(f"{len(others)} subprocess calls outside main and "
                            "git_head")
        if any(enclosing.get(id(call)) is None for call in others):
            problems.append("a probe call sits at module level")
        self.assertEqual(problems, [])

    def test_the_command_line_exits_three(self):
        module = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "kld_capture.py")
        problems = []
        cases = (
            ("env offender, dry-run", {"GGML_OPENCL_FA_PORT": "1"},
             CPU_PROBE_LINES, True),
            ("env clean, dry-run", {}, CPU_PROBE_LINES, True),
            ("switch at 0, dry-run", {"GGML_OPENCL_FA_PORT": "0"},
             CPU_PROBE_LINES, True),
            ("device listed", {}, _listing_probe_lines(GPU_LISTINGS[0][1]),
             False),
            ("probe failed", {}, ["exit 7"], False),
        )
        with tempfile.TemporaryDirectory() as root:
            for i, (label, caller_env, probe_lines, dry_run) in enumerate(cases):
                d = os.path.join(root, "case%d" % i)
                os.mkdir(d)
                f = self._fixture(d, probe_lines)
                argv = [sys.executable, "-I", "-B", module,
                        "--reference-bin", f["fake"], "--model", "m",
                        "--corpus", f["corpus"], "--out", f["out"],
                        "--n-ctx", str(BEST_N)]
                if dry_run:
                    argv.append("--dry-run")
                proc = subprocess.run(argv, capture_output=True, text=True,
                                      env=caller_env)
                if label == "env offender, dry-run":
                    want_rc = 3
                    want_err = ("REFUSED: " + BASE_ENV_REFUSAL_ONE_LITERAL
                                + "\n")
                elif label == "device listed":
                    want_rc = 3
                    want_err = ("REFUSED: " + DEVICE_REFUSAL_TEMPLATE.format(
                        bin=f["fake"], line=GPU_LISTINGS[0][1][0]) + "\n")
                elif label == "probe failed":
                    want_rc = 3
                    want_err = ("REFUSED: " + PROBE_FAILURE_TEMPLATE.format(
                        bin=f["fake"], rc=7) + "\n")
                else:
                    want_rc = 0
                    want_err = None
                if proc.returncode != want_rc:
                    problems.append(f"{label}: rc {proc.returncode}, "
                                    f"wanted {want_rc}")
                if want_rc == 3:
                    if proc.stderr != want_err:
                        problems.append(f"{label}: stderr {proc.stderr!r}")
                    if proc.stdout != "":
                        problems.append(f"{label}: stdout {proc.stdout!r}")
                    for suffix in ("", ".manifest.json", ".child-env"):
                        if os.path.exists(f["out"] + suffix):
                            problems.append(f"{label}: {f['out']}{suffix} written")
        self.assertEqual(problems, [])

    def test_the_manifest_records_the_block(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            bin_path = os.path.join(d, "bin")
            with open(bin_path, "wb") as fh:
                fh.write(b"\x7fELF")
            corpus = os.path.join(d, "corpus")
            with open(corpus, "wb") as fh:
                fh.write(b"hello")
            out = os.path.join(d, "out")
            with open(out, "wb") as fh:
                fh.write(b"logits")
            args = Args(reference_bin=bin_path, corpus=corpus, out=out)
            man = None
            try:
                man = kc.manifest(args, (3, 2044), 0.0, 1.5, 0, "tail",
                                  base_devices=CPU_LISTING_LITERAL)
            except Exception as exc:
                problems.append(f"manifest raised {type(exc).__name__}: {exc}")
            if man is not None:
                if man.get("base_env") != BASE_ENV_ZERO_LITERAL:
                    problems.append(f"base_env is {man.get('base_env')!r}")
                if man.get("base_devices") != CPU_LISTING_LITERAL:
                    problems.append(f"base_devices is {man.get('base_devices')!r}")
            count_path = os.path.join(d, "probe-count")
            fake = _write_fake_binary(d, CPU_PROBE_LINES)
            args_no = Args(reference_bin=fake, corpus=corpus, out=out)
            man_no = None
            with mock.patch.dict(os.environ, {"KLB_PROBE_COUNT": count_path},
                                 clear=True):
                try:
                    man_no = kc.manifest(args_no, (3, 2044), 0.0, 1.5, 0, "tail")
                except Exception as exc:
                    problems.append("manifest without the keyword raised "
                                    f"{type(exc).__name__}: {exc}")
            if man_no is not None and man_no.get("base_devices") is not None:
                problems.append("base_devices without the keyword is "
                                f"{man_no.get('base_devices')!r}")
            probes = 0
            if os.path.exists(count_path):
                with open(count_path) as fh:
                    probes = len(fh.read().splitlines())
            if probes:
                problems.append(f"{probes} probes in a manifest() call")
        self.assertEqual(problems, [])

    def test_the_doc_string_says_what_the_tool_cannot_know(self):
        doc = kc.__doc__ or ""
        problems = []
        for needle in (("THE BASE ARM'S FIXED ENVIRONMENT",) + SWITCH_NAMES
                       + ("base_env", "cannot know")):
            if needle not in doc:
                problems.append(f"the doc string does not contain {needle!r}")
        self.assertEqual(problems, [])

    def test_a_gpu_backend_binary_is_refused(self):
        problems = []
        for label, devices in GPU_LISTINGS:
            with tempfile.TemporaryDirectory() as d:
                f = self._fixture(d, _listing_probe_lines(devices))
                captured = io.StringIO()
                rc, raised, err = None, None, None
                try:
                    with mock.patch.dict(os.environ, {}, clear=True):
                        with contextlib.redirect_stdout(captured):
                            rc = kc.main(f["argv"])
                except kc.BaseEnvRefusal as exc:
                    raised = exc
                except Exception as exc:
                    err = exc
                if err is not None:
                    problems.append(f"{label}: main raised "
                                    f"{type(err).__name__}: {err}")
                    continue
                if raised is None:
                    problems.append(f"{label}: no refusal, main returned {rc}")
                else:
                    expected = DEVICE_REFUSAL_TEMPLATE.format(
                        bin=f["fake"], line=devices[0])
                    if str(raised) != expected:
                        problems.append(f"{label}: the refusal text is "
                                        f"{str(raised)!r}")
                    elif "\n" in str(raised):
                        problems.append(f"{label}: the refusal is not one line")
                for suffix in ("", ".child-env", ".manifest.json"):
                    if os.path.exists(f["out"] + suffix):
                        problems.append(f"{label}: {f['out']}{suffix} written")
                if captured.getvalue() != "":
                    problems.append(f"{label}: stdout was "
                                    f"{captured.getvalue()!r}")
        self.assertEqual(problems, [])

    def test_a_cpu_only_binary_passes(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, CPU_PROBE_LINES)
            captured = io.StringIO()
            rc, err = None, None
            try:
                with mock.patch.dict(os.environ, {}, clear=True):
                    with contextlib.redirect_stdout(captured):
                        rc = kc.main(f["argv"])
            except Exception as exc:
                err = exc
            if err is not None:
                problems.append(f"main raised {type(err).__name__}: {err}")
            if rc != 0:
                problems.append(f"main returned {rc}")
            if not os.path.exists(f["out"]):
                problems.append("the capture was not written")
            child = _child_env(f["out"])
            if child is None:
                problems.append("the child wrote no environment")
            else:
                for name in SWITCH_NAMES:
                    if child.get(name) != "0":
                        problems.append(f"the child's {name} is "
                                        f"{child.get(name)!r}")
            recorded = None
            argv_path = f["out"] + ".argv"
            if not os.path.exists(argv_path):
                problems.append("the child recorded no argv")
            else:
                with open(argv_path) as fh:
                    recorded = fh.read().splitlines()
            if recorded is None:
                pass
            elif "-ngl" not in recorded:
                problems.append("the child's argv has no -ngl")
            elif recorded[recorded.index("-ngl") + 1] != "0":
                problems.append("the child's -ngl is "
                                f"{recorded[recorded.index('-ngl') + 1]!r}")
            if recorded is not None and "--no-op-offload" not in recorded:
                problems.append("the child's argv has no --no-op-offload")
        self.assertEqual(problems, [])

    def test_the_manifest_records_the_device_listing(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, CPU_PROBE_LINES)
            captured = io.StringIO()
            count_path = os.path.join(d, "probe-count")
            rc = None
            with mock.patch.dict(os.environ, {"KLB_PROBE_COUNT": count_path},
                                 clear=True):
                with contextlib.redirect_stdout(captured):
                    rc = kc.main(f["argv"])
            if rc != 0:
                problems.append(f"main returned {rc}")
            probes = 0
            if os.path.exists(count_path):
                with open(count_path) as fh:
                    probes = len(fh.read().splitlines())
            if probes != 1:
                problems.append(f"{probes} probes for a full run")
            path = f["out"] + ".manifest.json"
            man = None
            if not os.path.exists(path):
                problems.append("the manifest was not written")
            else:
                try:
                    with open(path) as fh:
                        man = json.load(fh)
                except Exception as exc:
                    problems.append(f"the manifest does not parse: {exc}")
            if man is not None:
                if man.get("base_devices") != CPU_LISTING_LITERAL:
                    problems.append(f"base_devices is "
                                    f"{man.get('base_devices')!r}")
            if "Available devices:" in captured.getvalue():
                problems.append("the device listing went to stdout")
        self.assertEqual(problems, [])

    def test_the_command_pins_the_base_arm_to_the_cpu(self):
        problems = []
        cmd = kc.build_command(Args(n_ctx=BEST_N, chunks=1))
        if "-ngl" not in cmd:
            problems.append("the command has no -ngl")
        elif cmd[cmd.index("-ngl") + 1] != "0":
            problems.append(f"-ngl is {cmd[cmd.index('-ngl') + 1]!r}")
        if "--no-op-offload" not in cmd:
            problems.append("the command has no --no-op-offload")
        self.assertEqual(problems, [])

    def test_a_probe_that_cannot_prove_the_cpu_refuses(self):
        problems = []
        cases = []
        with tempfile.TemporaryDirectory() as root:
            d_rc = os.path.join(root, "rc")
            os.mkdir(d_rc)
            f_rc = self._fixture(d_rc, ["exit 7"])
            cases.append(("rc 7", f_rc,
                          PROBE_FAILURE_TEMPLATE.format(bin=f_rc["fake"],
                                                        rc=7)))
            d_absent = os.path.join(root, "absent")
            os.mkdir(d_absent)
            corpus = os.path.join(d_absent, "corpus")
            with open(corpus, "wb") as fh:
                fh.write(b"x" * (8 * BEST_N))
            missing = os.path.join(d_absent, "no-such-perplexity")
            out = os.path.join(d_absent, "out.dat")
            argv = ["--reference-bin", missing, "--model", "m", "--corpus",
                    corpus, "--out", out, "--n-ctx", str(BEST_N)]
            f_absent = {"fake": missing, "out": out, "argv": argv}
            cases.append(("not run", f_absent,
                          PROBE_FAILURE_TEMPLATE.format(bin=missing,
                                                        rc="not run")))
            d_junk = os.path.join(root, "junk")
            os.mkdir(d_junk)
            f_junk = self._fixture(
                d_junk, ["printf 'hello, not a device listing\\n'", "exit 0"])
            cases.append(("rc 0, no header", f_junk,
                          PROBE_FAILURE_TEMPLATE.format(bin=f_junk["fake"],
                                                        rc=0)))
            d_head = os.path.join(root, "header")
            os.mkdir(d_head)
            f_head = self._fixture(
                d_head, ["printf 'Available devices:\\n'", "exit 0"])
            cases.append(("rc 0, header only", f_head,
                          PROBE_FAILURE_TEMPLATE.format(bin=f_head["fake"],
                                                        rc=0)))
            for label, f, expected in cases:
                captured = io.StringIO()
                rc, raised, err = None, None, None
                try:
                    with mock.patch.dict(os.environ, {}, clear=True):
                        with contextlib.redirect_stdout(captured):
                            rc = kc.main(f["argv"])
                except kc.BaseEnvRefusal as exc:
                    raised = exc
                except Exception as exc:
                    err = exc
                if err is not None:
                    problems.append(f"{label}: main raised "
                                    f"{type(err).__name__}: {err}")
                    continue
                if raised is None:
                    problems.append(f"{label}: no refusal, main returned {rc}")
                elif str(raised) != expected:
                    problems.append(f"{label}: the refusal text is "
                                    f"{str(raised)!r}")
                for suffix in ("", ".child-env", ".manifest.json"):
                    if os.path.exists(f["out"] + suffix):
                        problems.append(f"{label}: {f['out']}{suffix} written")
                if captured.getvalue() != "":
                    problems.append(f"{label}: stdout was "
                                    f"{captured.getvalue()!r}")
        self.assertEqual(problems, [])

    def test_dry_run_skips_the_probe_and_says_so(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, _listing_probe_lines(GPU_LISTINGS[0][1]))
            captured = io.StringIO()
            rc, raised, err = None, None, None
            try:
                with mock.patch.dict(os.environ, {}, clear=True):
                    with contextlib.redirect_stdout(captured):
                        rc = kc.main(f["argv"] + ["--dry-run"])
            except kc.BaseEnvRefusal as exc:
                raised = exc
            except Exception as exc:
                err = exc
            if err is not None:
                problems.append(f"main raised {type(err).__name__}: {err}")
            elif raised is not None:
                problems.append(f"--dry-run probed and refused: {raised}")
            if rc != 0:
                problems.append(f"--dry-run returned {rc}")
            lines = captured.getvalue().splitlines()
            seen = [line for line in lines
                    if line in (DRY_RUN_PROBE_SKIP_LITERAL,
                                "[kld-capture] " + DRY_RUN_PROBE_SKIP_LITERAL)]
            if len(seen) != 1:
                problems.append(f"the probe-skipped line occurs {len(seen)} times")
            if os.path.exists(f["out"]):
                problems.append("the dry run wrote the capture")
        self.assertEqual(problems, [])

    def test_the_env_block_is_checked_before_the_probe(self):
        problems = []
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, _listing_probe_lines(GPU_LISTINGS[0][1]))
            captured = io.StringIO()
            rc, raised, err = None, None, None
            try:
                with mock.patch.dict(os.environ,
                                     {"GGML_OPENCL_FA_PORT": "1"}, clear=True):
                    with contextlib.redirect_stdout(captured):
                        rc = kc.main(f["argv"])
            except kc.BaseEnvRefusal as exc:
                raised = exc
            except Exception as exc:
                err = exc
            if err is not None:
                problems.append(f"main raised {type(err).__name__}: {err}")
            elif raised is not None:
                if str(raised) != BASE_ENV_REFUSAL_ONE_LITERAL:
                    problems.append(f"the printed refusal is {str(raised)!r}")
            else:
                problems.append(f"no refusal, main returned {rc}")
            if captured.getvalue() != "":
                problems.append(f"stdout was {captured.getvalue()!r}")
            for suffix in ("", ".child-env", ".manifest.json"):
                if os.path.exists(f["out"] + suffix):
                    problems.append(f"{f['out']}{suffix} was written")
        self.assertEqual(problems, [])

    def test_a_probe_that_times_out_refuses(self):
        problems = []
        constants = [name for name in dir(kc)
                     if "TIMEOUT" in name.upper()
                     and isinstance(getattr(kc, name, None), (int, float))]
        if not constants:
            problems.append("no timeout constant to shorten")
        elif len(constants) != 1:
            problems.append(f"{len(constants)} timeout constants: {constants}")
        elif getattr(kc, constants[0]) != 60:
            problems.append(f"the probe timeout is "
                            f"{getattr(kc, constants[0])!r}, not 60")
        with tempfile.TemporaryDirectory() as d:
            f = self._fixture(d, ["sleep 5", "exit 0"])
            captured = io.StringIO()
            rc, raised, err = None, None, None
            try:
                with mock.patch.dict(os.environ, {}, clear=True):
                    with contextlib.ExitStack() as stack:
                        for name in constants:
                            stack.enter_context(mock.patch.object(kc, name, 0.05))
                        with contextlib.redirect_stdout(captured):
                            rc = kc.main(f["argv"])
            except kc.BaseEnvRefusal as exc:
                raised = exc
            except Exception as exc:
                err = exc
            expected = PROBE_FAILURE_TEMPLATE.format(bin=f["fake"],
                                                     rc="timeout")
            if err is not None:
                problems.append(f"main raised {type(err).__name__}: {err}")
            elif raised is None:
                problems.append(f"no refusal, main returned {rc}")
            elif str(raised) != expected:
                problems.append(f"the refusal text is {str(raised)!r}")
            if captured.getvalue() != "":
                problems.append(f"stdout was {captured.getvalue()!r}")
            for suffix in ("", ".child-env", ".manifest.json"):
                if os.path.exists(f["out"] + suffix):
                    problems.append(f"{f['out']}{suffix} was written")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
