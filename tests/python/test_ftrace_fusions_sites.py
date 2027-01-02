"""Patch 0284: T-C, the source cells of the trace's fusion catalogue.

The catalogue is a fact about the backend's own code: nineteen fusions, the gates of the node loop that decide
their state, and one declaration made before the header is written. A run cannot show any of that on a machine
with no OpenCL device, and a rule test of the pure header cannot show it either - the header holds the table, not
the wiring. So these are text checks beside them.

  * the table of the pure header is the loop's, name for name, in the loop's order (test_table_is_the_loop);
  * the declaration runs inside the graph bracket, after the knob's own early return and before the header is
    written, so a trace that is not running declares nothing (test_declared_before_the_header);
  * the declaration is one function that reads the table, the facts and the states once each (test_declaration);
  * the facts are read from the fields the gates read, not from a copy of them (test_facts_read_the_gates);
  * the pure header is included once (test_include);
  * the writer's entry point is declared once, defined once, called once (test_add_fusion_sites).

What text cannot show is that the states are right on a card: the card rows CF1-CF4 show that.

Run: LLAMA_SRC=<the applied llama tree> python3 -I -B tests/python/test_ftrace_fusions_sites.py
A tree that is not named is a failure, never a skip. Red until the catalogue is written (0286).
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# the neighbour module, imported as a module so its own cells are not added to this run: it carries the tree's
# finder, the comment scanner and the node loop's fusion names
import test_ftrace_sites as TS  # noqa: E402

OPENCL = TS.OPENCL
PROD_DIRS = TS.PROD_DIRS
PROD_EXT = TS.PROD_EXT
_llama_root = TS._llama_root
read = TS.read
strip_comments = TS.strip_comments

FUSIONS_H = "ggml/src/ggml-opencl/ggml-opencl-fusions.h"

# the fields and texts the node loop's gates read (the fact struct of the pure header, filled by the backend)
FACT_NEEDLES = (
    "backend_ctx->disable_fusion",
    "backend_ctx->fuse_ngpt",
    "backend_ctx->fuse_cpy_run",
    "backend_ctx->fuse_moe_bias_glu",
    "backend_ctx->fuse_moe_bias_combine",
    "backend_ctx->fuse_moe_combine",
    "backend_ctx->fuse_rms_add",
    "backend_ctx->fuse_qk_norm_rope",
    "backend_ctx->fuse_conv_add",
    "backend_ctx->fuse_mm_glu",
    "backend_ctx->fuse_0049",
    "backend_ctx->fuse_0050",
    'getenv("GGML_OPENCL_FUSE_SCALE_ACT")',
    'getenv("GGML_OPENCL_FUSE_TOPK_MOE")',
    "backend_ctx->kernel_ngpt_slerp",
    "backend_ctx->kernel_scale_act",
    "backend_ctx->kernel_cpy_f32_f32_run",
    "backend_ctx->kernel_topk_moe[4]",
    "backend_ctx->kernel_topk_moe_sigmoid[4]",
    "backend_ctx->kernel_rms_norm_mul_rope_multi",
    "backend_ctx->kernel_sigmoid_mul_f32",
    "backend_ctx->kernel_ssm_conv_add_f32_f32",
    "backend_ctx->kernel_ssm_conv_add_f32_f32_4",
    # 0292: the conv tail's two kernels (0283), the fact of the tail's two entries
    "backend_ctx->kernel_ssm_conv_tail_f32_f32",
    "backend_ctx->kernel_ssm_conv_tail_f32_f32_4",
    # 0598: the two opt-in HC decode kernels and their switches
    "backend_ctx->kernel_hc_post_rinv",
    "backend_ctx->kernel_mul_mv_q8_0_f32_hcpre_q8_1",
    'ggml_cl_fuse_env_opt_in("GGML_OPENCL_HC_POST_RINV")',
    'ggml_cl_fuse_env_opt_in("GGML_OPENCL_HC_PRE_Q8_1")',
    "backend_ctx->gpu_family",
    "GGML_OPENCL_USE_ADRENO_KERNELS",
)

# the declaration's own body: one pass over the table, the facts read once, one call a fusion
DECLARE_NEEDLES = ("static bool", "ggml_cl_fusion_facts_of(", "ggml_cl_fusion_table(",
                   "ggml_cl_fusion_state(", "ggml_ftrace_add_fusion(", "GGML_CL_FUSION_COUNT")

ADDED = "ggml_ftrace_add_fusion("

# one entry a line, four spaces and a brace: the form of the table in the pure header
ENTRY = re.compile(r'^    \{ "([^"]*)"')


class FusionsSites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = _llama_root()
        cls.src = strip_comments(read(cls.root, OPENCL))            # comments out, strings kept
        cls.body_src = "\n".join(cls.src)
        cls.ws = re.sub(r"\s+", "", cls.body_src)

    def _body(self, start_needle):
        """A function of the backend as lines, from its signature line to the next line that is exactly '}'."""
        for i, line in enumerate(self.src):
            if start_needle in line:
                for e in range(i + 1, len(self.src)):
                    if self.src[e] == "}":
                        return i, self.src[i:e + 1]
                return i, self.src[i:]
        return None, None

    # ---------------------------------------------------------------- C1

    def test_table_is_the_loop(self):
        problems = []
        path = self.root / FUSIONS_H
        if not path.exists():
            self.assertEqual([FUSIONS_H + " does not exist"], [])
            return
        lines = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        got = [m.group(1) for m in (ENTRY.match(l) for l in lines) if m]
        want = list(TS.Sites.FUSION_TABLE)
        if got != want:
            problems.append("the table declares %s, expected the node loop's %s in that order"
                            % (", ".join(got) or "nothing", ", ".join(want)))
        marked = [name for _, name in TS.Sites.FUSIONS]
        for name in got:
            if name not in marked:
                problems.append("the table declares %s, the loop has no fused marker for it" % name)
        for name in marked:
            if name not in got and name not in TS.Sites.FUSIONS_UNDECLARED:
                problems.append("the loop's fused marker %s has neither a table row nor a place in "
                                "FUSIONS_UNDECLARED" % name)
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- C2

    def test_declared_before_the_header(self):
        problems = []
        i, body = self._body("ggml_cl_ftrace_graph_begin (ggml_backend_opencl_context * ctx")
        if body is None:
            self.assertEqual(["ggml_cl_ftrace_graph_begin is not defined"], [])
            return
        calls = [k for k, l in enumerate(body) if "ggml_cl_ftrace_declare_fusions(ctx);" in l]
        rets = [k for k, l in enumerate(body) if l.strip() == "return;"]
        hdr = [k for k, l in enumerate(body) if "const bool rec = ggml_ftrace_graph_begin();" in l]
        if len(calls) != 1:
            problems.append("ggml_cl_ftrace_declare_fusions(ctx); in the graph bracket: %d occurrences, "
                            "expected one" % len(calls))
        if not rets:
            problems.append("the graph bracket has no early return; a declaration before the knob check "
                            "would declare fusions of a run that writes no trace")
        if not hdr:
            problems.append("const bool rec = ggml_ftrace_graph_begin(); is not in the graph bracket")
        if calls and rets and not (rets[0] < calls[0]):
            problems.append("the declaration (body line %d) is not after the first return; (body line %d)"
                            % (calls[0], rets[0]))
        if calls and hdr and not (calls[0] < hdr[0]):
            problems.append("the declaration (body line %d) is not before the header is written "
                            "(body line %d)" % (calls[0], hdr[0]))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- C3

    def test_declaration(self):
        problems = []
        sig = "static void ggml_cl_ftrace_declare_fusions("
        n = self.body_src.count(sig)
        if n != 1:
            problems.append("%s defined %d times, expected once" % (sig, n))
        _, body = self._body(sig)
        if body is None:
            problems.append("ggml_cl_ftrace_declare_fusions has no body")
            self.assertEqual(problems, [])
            return
        text = re.sub(r"\s+", "", "\n".join(body))
        for needle in DECLARE_NEEDLES:
            k = text.count(re.sub(r"\s+", "", needle))
            if k != 1:
                problems.append("the declaration's body: %s occurs %d times, expected once" % (needle, k))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- C4

    def test_facts_read_the_gates(self):
        problems = []
        sig = "static ggml_cl_fusion_facts ggml_cl_fusion_facts_of("
        n = self.body_src.count(sig)
        if n != 1:
            problems.append("%s defined %d times, expected once" % (sig, n))
        _, body = self._body(sig)
        if body is None:
            problems.append("ggml_cl_fusion_facts_of has no body")
            self.assertEqual(problems, [])
            return
        text = re.sub(r"\s+", "", "\n".join(body))
        missing = [needle for needle in FACT_NEEDLES if re.sub(r"\s+", "", needle) not in text]
        if missing:
            problems.append("the facts read misses: %s" % ", ".join(missing))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------------- C5

    def test_include(self):
        n = self.body_src.count('#include "ggml-opencl-fusions.h"')
        self.assertEqual([n], [1])

    # ---------------------------------------------------------------- C6

    def test_add_fusion_sites(self):
        problems = []
        # 0730 (TQ #493): the SYCL backend declares its own catalogue too - the call site moves
        # from "called once by the backend" to "called once by each of the two backends".
        want = {"ggml/include/ggml-ftrace.h": 1, "ggml/src/ggml-ftrace.cpp": 1,
                "ggml/src/ggml-opencl/ggml-opencl.cpp": 1, "ggml/src/ggml-sycl/ggml-sycl.cpp": 1}
        got = {}
        for p in self._prod_files():
            rel = str(p.relative_to(self.root))
            text = "\n".join(strip_comments(p.read_text(encoding="utf-8", errors="replace"),
                                            blank_strings=True))
            k = text.count(ADDED)
            if k:
                got[rel] = got.get(rel, 0) + k
        if got != want:
            problems.append("ggml_ftrace_add_fusion( sites %s, expected %s (declared once in the header, "
                            "defined once in the writer, called once by each backend)"
                            % (got, want))
        self.assertEqual(problems, [])

    def _prod_files(self):
        for d in PROD_DIRS:
            root = self.root / d
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in PROD_EXT:
                    yield p


if __name__ == "__main__":
    unittest.main(verbosity=2)
