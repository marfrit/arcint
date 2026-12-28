"""Patch 0276's source cell for the Fusionator trace adapter (0277-0279).

The trace's records say what a graph node cost on the device. That is only true if every device
launch a graph causes is attributed to the node that caused it: one launch the adapter misses and
the node's device time is short while the trace's unattributed total grows, and neither number
looks wrong on its own. So a text check runs beside the run checks:

  * every command queue of the OpenCL backend is created with the trace's property OR-ed in, so a
    node's timing can be read at all (test_queue_props);
  * the adapter is initialised once, after the switch that already exists, and its probe lives
    inside it (test_init_and_probe);
  * the single launch wrapper carries the attribution hook, and every clEnqueueNDRangeKernel
    outside it - plus every direct copy and fill - carries one of its own, at its own position: a hook
    counts for the site it follows and before the next site of the same function, so one hook can never
    stand for two enqueues (test_wrapper_attributes, test_every_direct_launch_attributed);
  * the graph entry point brackets its node loop with begin / node / skip / end, including the
    two skips it already has (test_graph_compute_hooks);
  * each of the fused arms declares its group at every one of its call sites, with the span the
    arm covers, and nowhere else (test_declared_fusions);
  * the four knob names are read in one file only, so a second reader cannot disagree with the
    parse rules (test_knob_names_only_in_ftrace);
  * llama's ubatch and the run facts are reported once each (test_llama_context_sites);
  * the phase setter sits at each of arcint's thirteen call sites of a phase-bearing decode
    (test_arcint_phase_sites).

What the text cannot show is that the numbers are right on a device: that the queue property
really yields stamps, that the probe measures the card it names, and that the attributed set of
launches equals the set the driver made. Those are the card rows C2 (device profile and device
time) and C3 (launch completeness, against the independent LD_PRELOAD counter), which run on a card host.

This file also carries the launch audit (--audit) that row C3's --outside-graph list is built
from: one line per device-command occurrence in the backend, with its enclosing function, its
queue and its class.

A source check, not a run: it demands the hooks by text, so a launch the trace's author classified
otherwise cannot hide - the hook has to be there or the line fails.
"""
import json
import os
import re
import sys
import unittest
from pathlib import Path

PROD_DIRS = ("src", "ggml/src", "ggml/include")
PROD_EXT = (".c", ".cpp", ".h", ".hpp")

OPENCL = "ggml/src/ggml-opencl/ggml-opencl.cpp"
CONTEXT = "src/llama-context.cpp"

ARC_ROOT = Path(__file__).resolve().parents[2]

ENQUEUE_RE = re.compile(r"clEnqueue[A-Za-z]+\(")
QUEUE_RE = re.compile(r"clCreateCommandQueue\(")
WRAPPER_DEF = "void enqueue_ndrange_kernel(cl_kernel kernel"

NON_FUNC_START = ("if", "for", "while", "switch", "return", "else", "case", "do")

# the commands that are not a kernel launch: listed with the class not-a-launch
NOT_A_LAUNCH = ("clEnqueueReadBuffer", "clEnqueueWriteBuffer", "clEnqueueMapBuffer",
                "clEnqueueUnmapMemObject", "clEnqueueMarkerWithWaitList",
                "clEnqueueBarrierWithWaitList")


# ------------------------------------------------------------------ tree

def _llama_root(extra=None):
    """The applied llama tree. LLAMA_SRC names it; this cell never skips: a recipe that
    cannot see the tree the patch applies to has failed, not skipped."""
    raw = os.environ.get("LLAMA_SRC") or (extra or "")
    if not raw:
        raise AssertionError("LLAMA_SRC is unset: the patched llama tree is not available")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / OPENCL).exists():
            return cand
    raise AssertionError("LLAMA_SRC names no llama tree with " + OPENCL)


def read(root, rel):
    return (root / rel).read_text(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ comment stripping

def strip_comments(text, blank_strings=False):
    """Lines with // comments (text from // to the end of the line, outside a string literal) and
    /* ... */ blocks removed; the line count of the file is preserved so line numbers stay valid.
    blank_strings also empties the body of every "..." / '...' literal, so a command named inside a
    log text is not counted as a call site; the hook checks, which quote what they look for, read
    the preserved form. Returns a list of strings, one per line of the input."""
    out = []
    in_block = False
    for line in text.split("\n"):
        res = []
        i = 0
        n = len(line)
        while i < n:
            if in_block:
                j = line.find("*/", i)
                if j < 0:
                    i = n
                else:
                    i = j + 2
                    in_block = False
                continue
            two = line[i:i + 2]
            if two == "/*":
                in_block = True
                i += 2
                continue
            if two == "//":
                break
            if line[i] in '"\'':
                quote = line[i]
                j = i + 1
                while j < n and line[j] != quote:
                    j += 2 if line[j] == "\\" else 1
                res.append(quote + ("" if blank_strings else line[i + 1:j]) + quote)
                i = j + 1
                continue
            res.append(line[i])
            i += 1
        out.append("".join(res))
    return out


# ------------------------------------------------------------------ function attribution

def func_starts(lines):
    """Every line index that starts a top-level definition: column 0, a letter or _ first, the line
    contains '(', and it does not start with a control keyword. Returns (starts, names) with names
    aligned to starts: the identifier directly before the first '('."""
    starts = []
    names = []
    for idx, line in enumerate(lines):
        if not line:
            continue
        c = line[0]
        if not (c.isalpha() or c == "_"):
            continue
        if "(" not in line:
            continue
        first = re.match(r"[A-Za-z_][A-Za-z0-9_]*", line)
        if first and first.group(0) in NON_FUNC_START:
            continue
        head = line[:line.index("(")]
        m = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", head)
        if not m:
            continue
        starts.append(idx)
        names.append(m[-1])
    return starts, names


def enclosing(starts, idx):
    """The definition line index that owns the given line."""
    lo, hi = 0, len(starts)
    while lo < hi:
        mid = (lo + hi) // 2
        if starts[mid] <= idx:
            lo = mid + 1
        else:
            hi = mid
    return starts[lo - 1] if lo else None


def func_body(lines, starts, s):
    """A function body as line indices: from its start line, while the brace depth measured after
    it has not come back to zero (the definition's own line to the line that closes it)."""
    i = s
    depth = 0
    seen = False
    while i < len(lines):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
        if seen and depth <= 0:
            return s, i
        i += 1
    return s, len(lines) - 1


def adreno_off_lines(lines):
    """The line indices that arcint's build leaves out: the taken branch of `#ifdef
    GGML_OPENCL_USE_ADRENO_KERNELS` (CMakeLists.txt forces the option OFF), found with a plain
    #if / #else / #endif stack. Upstream's Adreno-only paths enqueue commands of their own."""
    dead = set()
    stack = []   # (is the adreno ifdef, in its #else branch)
    for i, line in enumerate(lines):
        t = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b\s*(\S*)", t)
        if m:
            kw, arg = m.group(1), m.group(2)
            if kw in ("ifdef", "ifndef", "if"):
                stack.append((kw == "ifdef" and arg == "GGML_OPENCL_USE_ADRENO_KERNELS", False))
            elif kw in ("else", "elif") and stack:
                stack[-1] = (stack[-1][0], True)
            elif kw == "endif" and stack:
                stack.pop()
        if any(a and not e for a, e in stack):
            dead.add(i)
    return dead


def wrapper_bounds(lines):
    """The wrapper body: from the line holding WRAPPER_DEF to the first later line that is exactly
    four spaces and '}'. Returns (start, end) indices, with the definition line inside."""
    s = None
    for idx, line in enumerate(lines):
        if WRAPPER_DEF in line:
            s = idx
            break
    if s is None:
        return None, None
    for idx in range(s + 1, len(lines)):
        if lines[idx] == "    }":
            return s, idx
    return s, None


# ------------------------------------------------------------------ the audit

def audit_lines(root):
    """One line per occurrence: '<line>\t<function>\t<call>' plus the summary line."""
    lines = strip_comments(read(root, OPENCL), blank_strings=True)
    starts, names = func_starts(lines)
    at = {s: k for k, s in enumerate(starts)}
    ws, we = wrapper_bounds(lines)
    out = []
    n_enq = n_que = 0
    for idx, line in enumerate(lines):
        for m in ENQUEUE_RE.finditer(line):
            call = m.group(0)[:-1]
            if ws is not None and we is not None and ws <= idx <= we:
                fn, cls = "enqueue_ndrange_kernel", "wrapper"
            else:
                s = enclosing(starts, idx)
                fn = names[at[s]] if s is not None else "?"
                cls = "direct"
            out.append("%d\t%s\t%s" % (idx + 1, fn, call))
            n_enq += 1
        for m in QUEUE_RE.finditer(line):
            s = enclosing(starts, idx)
            out.append("%d\t%s\t%s" % (idx + 1, names[at[s]] if s is not None else "?",
                                       "clCreateCommandQueue"))
            n_que += 1
    w = 0
    for idx, line in enumerate(lines):
        if "enqueue_ndrange_kernel(" in line and WRAPPER_DEF not in line:
            w += 1
    out.append("audit: %d enqueues, %d queues, %d wrapper calls" % (n_enq, n_que, w))
    return out


# ------------------------------------------------------------------ the source checks

class Sites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = _llama_root()
        cls.raw = read(cls.root, OPENCL).split("\n")
        cls.lines = strip_comments(read(cls.root, OPENCL), blank_strings=True)
        cls.vis = strip_comments(read(cls.root, OPENCL))
        cls.starts, cls.names = func_starts(cls.lines)
        cls.ws, cls.we = wrapper_bounds(cls.lines)
        cls.oc = "\n".join(cls.lines)
        cls.ov = "\n".join(cls.vis)
        cls.ctx = strip_comments(read(cls.root, CONTEXT))

    # ---------------------------------------------------------- helpers

    def _fn(self, idx):
        """The name of the function that owns a line of the backend."""
        s = enclosing(self.starts, idx)
        if s is None:
            return "?"
        return dict(zip(self.starts, self.names))[s]

    def _body(self, name):
        """A function body of the backend as (first, last) line indices, by name."""
        for s, n in zip(self.starts, self.names):
            if n != name:
                continue
            # the body ends at the next line that is exactly '}': a top-level definition's close
            for e in range(s, len(self.lines)):
                if self.lines[e] == "}":
                    return s, e
            return s, len(self.lines) - 1
        return None, None

    def _all(self, rel, needle):
        """Every (line, index) of a product file holding a needle, comments stripped."""
        out = []
        for i, line in enumerate(strip_comments(read(self.root, rel))):
            if needle in line:
                out.append((i + 1, line))
        return out

    def _prod_files(self):
        for d in PROD_DIRS:
            root = self.root / d
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in PROD_EXT:
                    yield p

    # ---------------------------------------------------------- 1

    def test_queue_props(self):
        problems = []
        hits = [(i + 1, l) for i, l in enumerate(self.lines) if "clCreateCommandQueue(" in l]
        if len(hits) != 4:
            problems.append("clCreateCommandQueue( sites: %d, expected 4 (%s)"
                            % (len(hits), ", ".join(str(h[0]) for h in hits)))
        for ln, _ in hits:
            win = "\n".join(self.lines[max(0, ln - 9):ln])
            if "ggml_cl_ftrace_queue_props()" not in win:
                problems.append("queue created without ggml_cl_ftrace_queue_props(): line %d" % ln)
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 2

    def test_init_and_probe(self):
        problems = []
        inits = [i + 1 for i, l in enumerate(self.lines) if "ggml_cl_ftrace_init(" in l]
        if len(inits) != 1:
            problems.append("ggml_cl_ftrace_init( occurs %d times, expected once: %s"
                            % (len(inits), inits))
        marks = [i + 1 for i, l in enumerate(self.raw) if "// 0130u:" in l]
        if not marks:
            problems.append("no line contains the 0130u marker")
        elif len(inits) == 1:
            after = [m for m in marks if m <= inits[0] and inits[0] - m <= 40]
            if not after:
                problems.append("ggml_cl_ftrace_init at line %d is not within 40 lines after a "
                                "// 0130u: line (markers: %s)" % (inits[0], marks))
        probes = [i + 1 for i, l in enumerate(self.lines) if "ggml_cl_ftrace_probe(" in l]
        defs = [ln for ln in probes
                if re.search(r"^\s*(static\s+)?[A-Za-z_][A-Za-z0-9_:<>*\s&]*\bvoid\b.*ggml_cl_ftrace_probe\(",
                             self.lines[ln - 1]) and self.lines[ln - 1].lstrip()[0] != "/"]
        if len(defs) != 1:
            problems.append("ggml_cl_ftrace_probe definitions: %d, expected one (lines %s)"
                            % (len(defs), probes))
        for ln in probes:
            if ln in defs:
                continue
            if self._fn(ln - 1) != "ggml_cl_ftrace_init":
                problems.append("ggml_cl_ftrace_probe called outside ggml_cl_ftrace_init: line %d in %s"
                                % (ln, self._fn(ln - 1)))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 3

    def test_wrapper_attributes(self):
        problems = []
        if self.ws is None or self.we is None:
            problems.append("the launch wrapper %r was not found" % WRAPPER_DEF)
        else:
            body = "\n".join(self.lines[self.ws:self.we + 1])
            if "ggml_cl_ftrace_launch(" not in body:
                problems.append("the wrapper body (lines %d-%d) has no ggml_cl_ftrace_launch("
                                % (self.ws + 1, self.we + 1))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 4

    def test_every_direct_launch_attributed(self):
        # One hook per enqueue site, matched by position: a site is covered only by a hook that sits
        # after it and before the NEXT site of the same function, so a single hook can never stand for
        # two enqueues (the 20667/20668/20670 and 10392/10396 shapes). No window.
        KIND = {"clEnqueueNDRangeKernel(": "launch", "clEnqueueCopyBuffer(": "command",
                "clEnqueueFillBuffer(": "command"}
        HOOK = {"launch": "ggml_cl_ftrace_launch(", "command": "ggml_cl_ftrace_command("}
        sites = []
        off = adreno_off_lines(self.lines)
        for i, line in enumerate(self.lines):
            if self.ws is not None and self.we is not None and self.ws <= i <= self.we:
                continue
            if i in off:
                continue   # Adreno-only code, not in arcint's build
            if line.lstrip().startswith("#"):
                continue   # a #define whose body is one of the enqueue calls (0495): not a site
            for pat, kind in KIND.items():
                if pat in line:
                    sites.append((i, kind, pat.rstrip("(")))
                    break
        problems = []
        for n, (i, kind, cmd) in enumerate(sites):
            fn = self._fn(i)
            stop = len(self.lines)
            for j in range(n + 1, len(sites)):
                if self._fn(sites[j][0]) == fn:
                    stop = sites[j][0]
                    break
            want = HOOK[kind]
            hit = [k + 1 for k in range(i, stop)
                   if want in self.vis[k] and (kind == "launch" or '"%s"' % cmd in self.vis[k])]
            if not hit:
                problems.append("%s at line %d (in %s) has no %s before the next enqueue site of that "
                                "function (line %d)" % (cmd, i + 1, fn, want, stop))
            elif kind == "command" and not any('"cmd"' in self.vis[k - 1] or cmd in self.vis[k - 1]
                                              for k in hit):
                problems.append('%s at line %d (in %s): the hook does not name "%s"' % (cmd, i + 1, fn, cmd))
        for sp in sorted((self.root / "ggml/src/ggml-opencl").rglob("*")):
            if not sp.is_file() or sp.suffix not in PROD_EXT or sp.name in ("ggml-opencl.cpp", "ggml-opencl-arcwell.cpp"):
                continue
            for i, line in enumerate(strip_comments(sp.read_text(encoding="utf-8", errors="replace"))):
                if ENQUEUE_RE.search(line):
                    problems.append("clEnqueue outside ggml-opencl.cpp: %s:%d" % (sp.name, i + 1))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 5

    def test_graph_compute_hooks(self):
        problems = []
        s, e = self._body("ggml_backend_opencl_graph_compute")
        if s is None:
            self.assertEqual(["ggml_backend_opencl_graph_compute not found"], [])
            return
        body = self.vis[s:e + 1]
        loop = [i for i, l in enumerate(body) if l == "    for (int i = 0; i < cgraph->n_nodes; i++) {"]
        if len(loop) != 1:
            problems.append("the node loop line occurs %d times in the body (lines %d-%d)"
                            % (len(loop), s + 1, e + 1))
        begins = [i for i, l in enumerate(body) if "ggml_cl_ftrace_graph_begin(backend_ctx, cgraph)" in l]
        if len(begins) != 1:
            problems.append("ggml_cl_ftrace_graph_begin(backend_ctx, cgraph): %d occurrences, expected one"
                            % len(begins))
        if begins and loop and not (begins[0] < loop[0]):
            problems.append("ggml_cl_ftrace_graph_begin is not before the node loop")
        if loop:
            win = "\n".join(body[loop[0]:loop[0] + 4])
            if "ggml_cl_ftrace_node(backend_ctx, i);" not in win:
                problems.append("no ggml_cl_ftrace_node(backend_ctx, i); within the 3 lines after "
                                "the node loop line (body line %d)" % (s + loop[0] + 1))
        for reason in ("no-compute-flag", "gdn-prepass"):
            n = len([l for l in body if 'ggml_cl_ftrace_skip(backend_ctx, i, "%s")' % reason in l])
            if n != 1:
                problems.append('ggml_cl_ftrace_skip(backend_ctx, i, "%s"): %d occurrences, expected one'
                                % (reason, n))
        ends = [i for i, l in enumerate(body) if "ggml_cl_ftrace_graph_end(backend_ctx, cgraph)" in l]
        rets = [i for i, l in enumerate(body) if "return GGML_STATUS_SUCCESS;" in l]
        if len(ends) != 1:
            problems.append("ggml_cl_ftrace_graph_end(backend_ctx, cgraph): %d occurrences, expected one"
                            % len(ends))
        if ends and (not loop or not (loop[0] < ends[0])):
            problems.append("ggml_cl_ftrace_graph_end is not after the node loop")
        if ends and (not rets or not (ends[0] < rets[-1])):
            problems.append("ggml_cl_ftrace_graph_end is not before the last "
                            "return GGML_STATUS_SUCCESS (body line %d)" % (s + rets[-1] + 1 if rets else -1))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 6

    FUSIONS = [
        ("i + 6", "ngpt"),
        ("i + nf - 1", "scale_act"),
        ("run.last", "cpy_run"),
        ("i + 9", "topk_moe"),
        ("i + sig.nf - 1", "topk_moe_sigmoid"),
        ("i + 2", "norm_mul_add"),
        ("i + 2", "group_norm_mul_add"),
        ("i + 4", "moe_bias_glu"),
        ("i + 2 * (int)node->ne[1]", "moe_bias_combine"),
        ("i + 2 * (int)node->ne[1] - 1", "moe_combine"),
        ("i + 1", "mm_bias"),
        ("i + 2", "rms_norm_mul_add"),
        ("i + 2", "rms_norm_mul_rope"),
        ("i + 1", "rms_norm_mul"),
        ("j", "gdn_cpy"),
        ("i + 1", "sigmoid_mul"),
        ("plan.i_add", "ssm_conv_add"),
        ("tail.i_scale", "ssm_conv_add_scale"),
        ("tail.i_add2", "ssm_conv_add_scale_add"),
        ("i + 1", "ssm_conv_silu"),
        ("i + 1", "rms_norm_scale"),
        ("i + 2", "mul_mat_glu"),
        ("i + GGML_CL_MOE_ROUTE_OPS - 1", "moe_route_gptoss"),
        # the decode graph's launch fusions (0488-0517)
        ("i + 2", "moe_gu"),
        ("i + 3", "mv_scale_act"),
        ("i + 2", "mv_hc_pre"),
        ("i + 1", "mv_f16_pair"),
        ("i + 2", "mv_pair_glu"),
        ("i + 1", "mv_pair"),
        ("i + 3", "shexp_gate_add"),
        ("i + 4", "hc_post_norm"),
        ("i + 2", "hc_post_gate"),
        # the laminar decode and prefill fusions (0518-0571)
        ("i + 5", "r5a_fwht_gate"),
        ("i", "r5a_fwht_set_rows"),
        ("i + 4", "r5a_idx_pad"),
        ("i + 2 + 2 * n", "r5a_idx_pool"),
        ("i", "r5a_idx_q8"),
        ("i + 3", "r5a_norm_rope"),
        ("i + 2 * red_k", "moe_down_red"),
        ("i + 10", "router_topk"),
        ("r5g_sig + 1", "rms_norm_mul_sigmoid_mul"),
        ("r5g_cpy", "gdn_cpy1"),
        # 0528's GDN glue: one site, two names, the conv alone and the same chain with the q and k norms
        ("r5g_plan.last", "gdn_conv_norm"),
        ("r5g_plan.last", "gdn_conv"),
        ("i + 7", "shexp2"),
        ("i + 4", "hc_post_norm_row"),
        # 0598's two opt-in HC decode sites
        ("i + 4", "hc_post_rinv"),
        ("i + 2", "hc_pre_q8_1"),
    ]

    # mv_pair and mv_pair_glu have two call sites in the backend, each needing its own declaration;
    # 0598's two sites have exact-count cells of their own.
    FUSIONS_EXPECTED_COUNT = {"mv_pair_glu": 2, "mv_pair": 2, "hc_post_rinv": 1, "hc_pre_q8_1": 1}

    # The fusion table's own order (ggml-opencl-fusions.h). A table row is what the ftrace's
    # usefulness report names, so the table is the markers' names in the order the catalogue
    # appends them; a marker without a row has no usefulness record and is listed instead.
    FUSION_TABLE = [
        "ngpt", "scale_act", "cpy_run", "topk_moe", "topk_moe_sigmoid", "norm_mul_add",
        "group_norm_mul_add", "moe_bias_glu", "moe_bias_combine", "moe_combine", "mm_bias",
        "rms_norm_mul_add", "rms_norm_mul_rope", "rms_norm_mul", "gdn_cpy", "sigmoid_mul",
        "ssm_conv_add", "ssm_conv_add_scale", "ssm_conv_add_scale_add", "ssm_conv_silu",
        "rms_norm_scale", "mul_mat_glu", "moe_route_gptoss", "mv_scale_act", "hc_post_gate",
        "shexp_gate_add", "mv_hc_pre", "hc_post_norm",
        # the four rows appended after them (their switches and kernels in the catalogue's facts)
        "mv_pair", "mv_pair_glu", "moe_gu", "mv_f16_pair",
        # 0528's GDN glue, the one fusion of that patch that has its row
        "gdn_conv_norm",
        # 0598's two HC decode fusions, their rows at the end of the table
        "hc_post_rinv", "hc_pre_q8_1",
    ]
    # Fusions in the loop but not yet in the fusions header (the laminar fusions: added to the loop
    # by 0518-0571, header rows owed). gdn_conv is the same site's other name, the conv without the
    # q and k norms: its row is owed too.
    FUSIONS_UNDECLARED = (
        "r5a_fwht_gate", "r5a_fwht_set_rows", "r5a_idx_pad", "r5a_idx_pool", "r5a_idx_q8",
        "r5a_norm_rope", "moe_down_red", "router_topk", "rms_norm_mul_sigmoid_mul",
        "gdn_cpy1", "shexp2", "hc_post_norm_row",
        "gdn_conv",
    )

    def test_declared_fusions(self):
        problems = []
        flat = re.sub(r"\s+", "", self.ov)
        count = getattr(self, "FUSIONS_EXPECTED_COUNT", {})
        for last, name in self.FUSIONS:
            n = 0
            for ctx_name in ("backend_ctx", "ctx"):
                want = re.sub(r"\s+", "", 'ggml_cl_ftrace_fused(%s, i, %s, "%s");' % (ctx_name, last, name))
                n += flat.count(want)
            expected = count.get(name, 1)
            if n != expected:
                problems.append('fusion %s: %d occurrences, expected %d' % (name, n, expected))
        total = len(re.findall(r"ggml_cl_ftrace_fused\(", self.oc))
        fused_names = {name for _, name in self.FUSIONS}
        undeclared_only = sum(1 for u in self.FUSIONS_UNDECLARED if u not in fused_names)
        expected = sum(count.get(name, 1) for _, name in self.FUSIONS) + undeclared_only
        if total != expected:
            problems.append("ggml_cl_ftrace_fused( occurs %d times, expected %d (no other fusion "
                            "is declared)" % (total, expected))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 7

    def test_knob_names_only_in_ftrace(self):
        problems = []
        want = ['"GGML_OPENCL_FUSIONATOR_TRACE"', '"GGML_OPENCL_FUSIONATOR_STEPS"',
                '"GGML_OPENCL_FUSIONATOR_SKIP"', '"GGML_OPENCL_FUSIONATOR_FLAGS"',
                '"GGML_SYCL_FUSIONATOR_TRACE"', '"GGML_SYCL_FUSIONATOR_STEPS"',
                '"GGML_SYCL_FUSIONATOR_SKIP"', '"GGML_SYCL_FUSIONATOR_FLAGS"']
        for p in self._prod_files():
            rel = str(p.relative_to(self.root))
            text = "\n".join(strip_comments(p.read_text(encoding="utf-8", errors="replace")))
            for name in want:
                n = text.count(name)
                if n == 0:
                    continue
                if rel != "ggml/src/ggml-ftrace.cpp":
                    problems.append("%s reads the knob name %s (%d times)" % (rel, name, n))
                elif n != 1:
                    problems.append("%s reads %s %d times, expected once" % (rel, name, n))
        own = "\n".join(strip_comments(read(self.root, "ggml/src/ggml-ftrace.cpp"))) \
            if (self.root / "ggml/src/ggml-ftrace.cpp").exists() else ""
        for name in want:
            if own.count(name) != 1:
                problems.append("ggml/src/ggml-ftrace.cpp: %s occurs %d times, expected once" % (name, own.count(name)))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 8

    def test_llama_context_sites(self):
        problems = []
        call = "const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);"
        begins = [i for i, l in enumerate(self.ctx) if "ggml_ftrace_begin_ubatch(" in l]
        at = [i for i, l in enumerate(self.ctx) if call in l]
        if len(begins) != 1:
            problems.append("ggml_ftrace_begin_ubatch( occurs %d times, expected once" % len(begins))
        if len(at) != 1:
            problems.append("the graph_compute line occurs %d times, expected once" % len(at))
        if begins and at and not (0 <= at[0] - begins[0] <= 10):
            problems.append("ggml_ftrace_begin_ubatch at line %d is not within the 10 lines before "
                            "graph_compute at line %d" % (begins[0] + 1, at[0] + 1))
        mark = [i for i, l in enumerate(self.ctx) if '"%s: n_ubatch              = %u\\n"' in l]
        if len(mark) != 1:
            problems.append('the n_ubatch log line occurs %d times, expected once' % len(mark))
        for needle in ('ggml_ftrace_set_run_str("model"', 'ggml_ftrace_set_run_int("n_ctx"',
                       'ggml_ftrace_set_run_int("n_ubatch"', 'ggml_ftrace_set_run_str("kv_dtype"'):
            hits = [i for i, l in enumerate(self.ctx) if needle in l]
            if len(hits) != 1:
                problems.append("%s occurs %d times, expected once" % (needle, len(hits)))
            elif len(mark) == 1 and not (0 < hits[0] - mark[0] <= 30):
                problems.append("%s at line %d is not within the 30 lines after the n_ubatch log "
                                "line %d" % (needle, hits[0] + 1, mark[0] + 1))
        self.assertEqual(problems, [])

    # ---------------------------------------------------------- 9

    ARC_SITES = [
        ("src/exec/backend_llama.cpp", "if (!decode(prompt.data() + at, e - at, at))", 1,
         "GGML_FTRACE_PHASE_PREFILL"),
        ("src/exec/backend_llama.cpp", "if (!decode_locked(seq, &prompt.back(), 1, n_pre, true))", 1,
         "GGML_FTRACE_PHASE_DECODE"),
        ("src/exec/backend_llama.cpp", "if (!decode_locked(seq, &next, 1, have.size(), true))", 1,
         "GGML_FTRACE_PHASE_DECODE"),
        ("src/exec/backend_llama.cpp", "const bool ok = decode_locked(seq, &next, 1, have.size(), true);", 1,
         "GGML_FTRACE_PHASE_DECODE"),
        ("src/exec/backend_llama.cpp", "if (!dparts.empty()) spec_->draft_multi(dparts.data(), dparts.size());", 1,
         "dflash_ ? GGML_FTRACE_PHASE_OTHER : GGML_FTRACE_PHASE_MTP"),
        ("src/exec/backend_llama.cpp", "rc = spec_->decode_multi(parts.data(), parts.size());", 1,
         "dspark_ ? GGML_FTRACE_PHASE_DSPARK_VERIFY : GGML_FTRACE_PHASE_DECODE"),
        ("src/exec/backend_llama.cpp", "reqs[k]->rc = spec_->decode_multi(&parts[k], 1);", 1,
         "dspark_ ? GGML_FTRACE_PHASE_DSPARK_VERIFY : GGML_FTRACE_PHASE_DECODE"),
        ("src/exec/llama_spec.cpp", "const int rd = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);", 1,
         "GGML_FTRACE_PHASE_MTP"),
        ("src/exec/llama_spec.cpp", "if (llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_) != 0) {", 1,
         "GGML_FTRACE_PHASE_MTP"),
        ("src/exec/llama_dspark.cpp", "const int rc = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);", 2,
         "GGML_FTRACE_PHASE_OTHER"),
        ("src/exec/llama_dflash.cpp", "const int rc = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);", 2,
         "GGML_FTRACE_PHASE_OTHER"),
    ]

    def test_arcint_phase_sites(self):
        problems = []
        hdr = ARC_ROOT / "src/exec/ftrace_phase.h"
        if not hdr.exists():
            problems.append("src/exec/ftrace_phase.h does not exist")
        else:
            text = "\n".join(strip_comments(hdr.read_text(encoding="utf-8", errors="replace")))
            if "class FtracePhase" not in text:
                problems.append("ftrace_phase.h does not define class FtracePhase")
            n = text.count("ggml_ftrace_set_phase(")
            if n != 2:
                problems.append("ftrace_phase.h: ggml_ftrace_set_phase( occurs %d times, expected 2 "
                                "(constructor, destructor)" % n)
        seen = 0
        for p in sorted((ARC_ROOT / "src").rglob("*")):
            if not p.is_file() or p.suffix not in PROD_EXT:
                continue
            rel = str(p.relative_to(ARC_ROOT))
            text = "\n".join(strip_comments(p.read_text(encoding="utf-8", errors="replace")))
            c = text.count("ggml_ftrace_set_phase(")
            if c and rel != "src/exec/ftrace_phase.h":
                problems.append("%s sets the phase (%d times): only ftrace_phase.h may" % (rel, c))
            if rel != "src/exec/ftrace_phase.h":
                seen += c
        self.assertEqual(seen, 0)
        for rel, anchor, count, expr in self.ARC_SITES:
            lines = (ARC_ROOT / rel).read_text(encoding="utf-8", errors="replace").split("\n")
            hits = [i for i, l in enumerate(lines) if anchor in l]
            if len(hits) != count:
                problems.append("%s: %r occurs %d times, expected %d" % (rel, anchor, len(hits), count))
            for i in hits:
                back, found = 0, None
                for j in range(i - 1, -1, -1):
                    if not lines[j].strip():
                        continue
                    back += 1
                    if back > 3:
                        break
                    if "const FtracePhase " in lines[j]:
                        found = lines[j]
                        break
                if found is None:
                    problems.append("%s:%d: no const FtracePhase scope in the 3 non-blank lines before"
                                    % (rel, i + 1))
                elif re.sub(r"\s+", "", expr) not in re.sub(r"\s+", "", found):
                    problems.append("%s:%d: scope %r does not carry the phase expression %r"
                                    % (rel, i + 1, found.strip(), expr))
        proc = []
        for p in sorted((ARC_ROOT / "src/exec").rglob("*")):
            if p.is_file() and p.suffix in PROD_EXT:
                for i, l in enumerate(strip_comments(p.read_text(encoding="utf-8", errors="replace"))):
                    if "llama_process(ctx_dft_" in l:
                        proc.append((str(p.relative_to(ARC_ROOT)), i + 1))
        if len(proc) != 8:
            problems.append("llama_process(ctx_dft_ occurs %d times in src/exec, expected 8: %s"
                            % (len(proc), proc))
        for rel, ln in proc:
            lines = (ARC_ROOT / rel).read_text(encoding="utf-8", errors="replace").split("\n")
            scoped = any("const FtracePhase " in lines[j]
                         for j in range(max(0, ln - 4), ln) if lines[j].strip())
            if not scoped:
                problems.append("%s:%d: llama_process(ctx_dft_ is not scoped by a FtracePhase" % (rel, ln))
        for rel in ("src/exec/backend_llama.cpp", "src/exec/llama_spec.cpp",
                    "src/exec/llama_dspark.cpp", "src/exec/llama_dflash.cpp",
                    "src/exec/llama_eagle3_v2.cpp"):
            text = (ARC_ROOT / rel).read_text(encoding="utf-8", errors="replace")
            if '#include "exec/ftrace_phase.h"' not in text:
                problems.append('%s does not include "exec/ftrace_phase.h"' % rel)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    root = None
    args = sys.argv[1:]
    if "--audit" in args:
        rest = [a for a in args if a != "--audit"]
        if rest:
            root = Path(rest[0])
            if not (root / OPENCL).exists():
                root = root.parent if (root.parent / OPENCL).exists() else None
        if root is None:
            try:
                root = _llama_root()
            except AssertionError as e:
                print(str(e), file=sys.stderr)
                sys.exit(2)
        for line in audit_lines(root):
            print(line)
        sys.exit(0)

    unittest.main(verbosity=2)
