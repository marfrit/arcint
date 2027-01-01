"""Patch 0730 (TQ #493): the source cells of the SYCL Fusionator trace exporter.

The SYCL exporter is a card-side story - stamps, a probe and a catalogue only mean something on a
B60 - but its shape is text, and the shape is what can break silently: a queue without the
profiling property reads zero stamps, a marker submitted after the node it brackets measures the
wrong gap, a probe whose method text does not name the probe quotes an unmeasured number as
measured. So the cells below demand the shape of 0278's OpenCL adapter on this backend, adapted
to what ggml-sycl can observe:

  * the dpct queue creation asks for profiling when the trace knob is on, and nothing when it is
    off (test_queue_profiling_gated) - the property is the difference between a device row and a
    wall clock;
  * the node loop brackets itself with the writer's begin/end, submits one marker command group at
    the graph's begin, after each node's burst and at the graph's end, stamps the markers from
    their own profiling events and waits once at the end (test_marker_stamping) - 0701's
    per-node st->wait() drain is the defect these markers replace;
  * the device row is a probe of the card, and the probe's method texts name it
    (test_probe_and_device_row);
  * the fusion catalogue is declared from the pure header's table, once, through the writer's
    entry point (test_catalogue_declaration, test_include_and_header), and every name the node
    loop emits as fused_name_out has a table row (test_every_loop_fusion_is_declared);
  * a captured SYCL command graph would run the node loop once at recording and never again, so
    the capture is bypassed while the knob is on (test_graph_capture_gated).

What text cannot show is that the stamps are the device's on a card: that is the B60 row of
TQ #493 (a trace whose device_us sums to device time, validated by fusionator).

Run: LLAMA_SRC=<the applied llama tree> python3 -I -B tests/python/test_ftrace_sycl_sites.py
A tree that is not named is a failure, never a skip. Red until the exporter is written (0730).
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_ftrace_sites as TS  # noqa: E402

_llama_root = TS._llama_root
read = TS.read
strip_comments = TS.strip_comments

SYCL = "ggml/src/ggml-sycl/ggml-sycl.cpp"
SYCL_FUSIONS_H = "ggml/src/ggml-sycl/ggml-sycl-fusions.h"
HELPER = "ggml/src/ggml-sycl/dpct/helper.hpp"
FTRACE = "ggml/src/ggml-ftrace.cpp"

# one entry a line, four spaces and a brace: the form of the table in the pure header
ENTRY = re.compile(r'^    \{ "([^"]*)"')


class SyclSites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = _llama_root()
        cls.src = strip_comments(read(cls.root, SYCL))         # comments out, strings kept
        cls.body_src = "\n".join(cls.src)
        cls.helper = strip_comments(read(cls.root, HELPER))
        cls.fusions_h = (cls.root / SYCL_FUSIONS_H)

    def _body(self, start_needle):
        """A function as lines, from the line holding the needle to the next line that is '}'."""
        for i, line in enumerate(self.src):
            if start_needle in line:
                for e in range(i + 1, len(self.src)):
                    if self.src[e] == "}":
                        return i, self.src[i:e + 1]
                return i, self.src[i:]
        return None, None

    # ---------------------------------------------------------------- 1

    def test_include_and_header(self):
        problems = []
        inc = [i for i, l in enumerate(self.src) if '#include "ggml-sycl-fusions.h"' in l]
        if len(inc) != 1:
            problems.append('#include "ggml-sycl-fusions.h" occurs %d times, expected once' % len(inc))
        if not self.fusions_h.exists():
            self.assertEqual([SYCL_FUSIONS_H + " does not exist"], [])
            return
        lines = strip_comments(self.fusions_h.read_text(encoding="utf-8", errors="replace"))
        got = [m.group(1) for m in (ENTRY.match(l) for l in lines) if m]
        if len(got) != 27:
            problems.append("the table declares %d entries, expected 27" % len(got))
        text = "\n".join(lines)
        if "#define GGML_SYCL_FUSION_COUNT 27" not in text:
            problems.append("the header does not define GGML_SYCL_FUSION_COUNT 27")
        if text.count("ggml_sycl_fusion_table(") < 1 or text.count("ggml_sycl_fusion_state(") < 1:
            problems.append("the header does not carry the table accessor and the state rule")
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 1b

    def test_every_loop_fusion_is_declared(self):
        """The node loop's fused names are the table's names: a fusion the loop emits with
        `fused_name_out = "..."` that the table does not declare is a trace group the
        fusionator cannot resolve (0768's mm_f32_k16_sub_bias slipped in that way)."""
        problems = []
        if not self.fusions_h.exists():
            self.assertEqual([SYCL_FUSIONS_H + " does not exist"], [])
            return
        lines = strip_comments(self.fusions_h.read_text(encoding="utf-8", errors="replace"))
        table = {m.group(1) for m in (ENTRY.match(l) for l in lines) if m}
        emitted = set(re.findall(r'\*fused_name_out\s*=\s*"([^"]+)"', self.body_src))
        missing = sorted(emitted - table)
        if missing:
            problems.append("the loop emits fused_name_out %s, the table declares no row"
                            % ", ".join(missing))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 2

    def test_queue_profiling_gated(self):
        """Both dpct queue creators ask for profiling when the knob is on, and carry the property
        they carried before when it is off."""
        problems = []
        text = "\n".join(self.helper)
        n = text.count("ggml_ftrace_config_env()->enabled")
        if n != 2:
            problems.append("ggml_ftrace_config_env()->enabled occurs %d times in %s, expected once "
                            "per create_queue_impl overload" % (n, HELPER))
        p = text.count("sycl::property::queue::enable_profiling()")
        if p != 4:
            problems.append("enable_profiling() occurs %d times, expected 4 (two per overload: the "
                            "knob's branch and the DPCT_PROFILING_ENABLED path that was already there)" % p)
        if '#include "ggml-ftrace.h"' not in text:
            problems.append("%s does not include ggml-ftrace.h" % HELPER)
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 3

    def test_marker_stamping(self):
        """The node loop: begin/end around it, one marker per node's burst, the stamps read from
        the markers' own events, one wait at the end."""
        problems = []
        i, body = self._body("static void ggml_backend_sycl_graph_compute_impl(")
        if body is None:
            self.assertEqual(["ggml_backend_sycl_graph_compute_impl is not defined"], [])
            return
        text = "\n".join(body)
        if text.count("ggml_ftrace_graph_begin(") != 1:
            problems.append("ggml_ftrace_graph_begin( occurs %d times in the loop, expected once"
                            % text.count("ggml_ftrace_graph_begin("))
        if text.count("ggml_ftrace_graph_end(") != 2:
            # once on the stamped path, once on the fallback's: every path that began the graph ends it
            problems.append("ggml_ftrace_graph_end( occurs %d times in the loop, expected once per path "
                            "(stamped and fallback)" % text.count("ggml_ftrace_graph_end("))
        submits = text.count("st->submit(")
        if submits < 3:
            problems.append("st->submit( occurs %d times in the loop, expected at least 3 "
                            "(begin marker, a marker per node burst, end marker)" % submits)
        if text.count("command_start>()") != 1 or text.count("command_end>()") != 1:
            problems.append("the loop does not stamp its markers from command_start/command_end exactly "
                            "once each")
        # the defect this replaces is an UNCONDITIONAL per-node drain: every st->wait() in the loop
        # must sit inside a stamped-conditional branch (the fallback's drain guards itself with
        # !stamped, the stamped path's single wait sits under if (stamped))
        waits = [i for i, l in enumerate(body) if l.strip() == "st->wait();"]
        if not waits:
            problems.append("the loop has no st->wait(): the graph's end must wait for its own markers")
        for w in waits:
            guard = any("stamped" in body[j] for j in range(max(0, w - 4), w))
            if not guard:
                problems.append("an unguarded st->wait() at body line %d: the per-node drain is the "
                                "defect the markers replace" % w)
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 4

    def test_probe_and_device_row(self):
        problems = []
        text = self.body_src
        if text.count("ggml_sycl_ftrace_probe(") != 2:
            problems.append("ggml_sycl_ftrace_probe( occurs %d times, expected a definition and one "
                            "call from the init" % text.count("ggml_sycl_ftrace_probe("))
        m = text.count("ggml_sycl_ftrace_probe:")
        if m != 2:
            problems.append('the method text "ggml_sycl_ftrace_probe:" occurs %d times, expected once '
                            "for the bandwidth and once for the launch cost" % m)
        if text.count('ggml_ftrace_set_device("sycl"') != 1:
            problems.append('ggml_ftrace_set_device("sycl" occurs %d times, expected once'
                            % text.count('ggml_ftrace_set_device("sycl"'))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 5

    def test_catalogue_declaration(self):
        problems = []
        i, body = self._body("ggml_sycl_ftrace_declare_fusions(")
        if body is None:
            self.assertEqual(["ggml_sycl_ftrace_declare_fusions is not defined"], [])
            return
        text = "\n".join(body)
        for needle in ("GGML_SYCL_FUSION_COUNT", "ggml_sycl_fusion_table(", "ggml_sycl_fusion_state(",
                       "ggml_ftrace_add_fusion("):
            if needle not in text:
                problems.append("the declaration does not read %s" % needle)
        if self.body_src.count("ggml_ftrace_add_fusion(") != 1:
            problems.append("ggml_ftrace_add_fusion( occurs %d times in %s, expected once"
                            % (self.body_src.count("ggml_ftrace_add_fusion("), SYCL))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 6

    def test_graph_capture_gated(self):
        """A captured SYCL graph replays without the node loop: while the knob is on the capture
        is bypassed, so the recorded bracket is the one the device ran."""
        problems = []
        needle = "g_ggml_sycl_enable_graph && !ggml_ftrace_config_env()->enabled"
        n = self.body_src.count(needle)
        if n != 1:
            problems.append('"%s" occurs %d times, expected once in ggml_backend_sycl_graph_compute' % (needle, n))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- 7 (0731, TQ #527)

    def test_0731_real_markers_and_calibration(self):
        """0731 (TQ #527): no empty command-group markers remain in ggml-sycl.cpp, real-kernel
        marker ordering is verified at init, calibrated drain mode (GGML_SYCL_FTRACE_DRAIN) and
        header calibration/reconciliation metadata are wired."""
        problems = []
        if "[](sycl::handler &) {}" in self.body_src:
            problems.append("empty command-group marker '[](sycl::handler &) {}' still present in %s" % SYCL)
        if '#include "ggml-sycl-ftrace-calib.h"' not in self.body_src:
            problems.append('%s does not include ggml-sycl-ftrace-calib.h' % SYCL)
        if not (self.root / "ggml/src/ggml-sycl/ggml-sycl-ftrace-calib.h").exists():
            problems.append("ggml/src/ggml-sycl/ggml-sycl-ftrace-calib.h does not exist")
        for needle in (
            "GGML_SYCL_FTRACE_DRAIN",
            "ggml_sycl_ftrace_check_marker_order(",
            "ggml_sycl_ftrace_calibrate_drain(",
            "ggml_sycl_ftrace_account_hw(",
            '"sycl_ftrace_mode"',
            '"sycl_ftrace_marker_ordered"',
            '"sycl_ftrace_marker_floor_ns"',
            '"sycl_ftrace_marker_self_ns"',
            '"sycl_ftrace_drain_floor_ns"',
            '"sycl_ftrace_untraced_wall_ns"',
        ):
            if needle not in self.body_src:
                problems.append("%s missing 0731 symbol/key %s" % (SYCL, needle))
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)