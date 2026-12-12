// 0293 (tests, red first): Inkling 2 Mini's dynamic-tap convolution as one op, GGML_OP_DYN_CONV, device-free.
//
// The K and V convolutions of the eight full-attention layers carry input-dependent taps (src/models/inkling2.cpp,
// convolve(), the `dynamic` branch): 16 sites a graph, each a chain of the conv, four window CONTs, four MULs, five
// ADDs and the SCALE, 14 launches a site that 0294 replaces by one op. The op reads the conv's input x (the CONCAT of
// the history and the transposed cur), the conv weight and the [n_conv*H, T*S] taps, and writes the SCALE's result
// (ggml.h, ggml_dyn_conv). This file holds what a CPU can check:
//
// T3-R  the pure rule ggml_dyn_conv_refuse, which the model and the OpenCL backend call (a PATH test of the rule).
//       The six served rows are built with the model's own constructors (the CONCAT of convolve(), the projection's
//       MUL_MAT) at every row count the served graph ran, and each asserts first that the built tensors have exactly
//       the shapes and strides the served trace recorded for those nodes (the Fusionator trace of 2026-12-01: the
//       B60, ub 1,024, dspark 3; the node ids are that trace's), then that the rule accepts them. Three more rows
//       are accepted by design (two streams, n_conv 3, a row step between the tap columns). Then one row a refusal
//       term in the rule's order (missing, type, dims, channels, taps, heads, tokens, layout of x, w, dyn), each
//       violating that term alone, so dropping the term (0294's GGML_DYN_CONV_RED arms 1-9) reds exactly its row.
// T3-W  the switch GGML_OPENCL_DYN_CONV through patch 0274's helper (a PATH test: the readers hand
//       ggml_dyn_conv_switch the text of ggml_inkling_switch_env, which is getenv plus ggml_inkling_switch_value):
//       the bool words in any letter case, unset off, any other text no value (unknown, then the unset value, off).
// T3-S  the model's, the OpenCL backend's and the kernel's text (TEXT only: it proves the code names the switch, the
//       capability, the rule, the refusals and the guarded store; not that a launch happens or a bit is right), and
//       that kernels/ssm_conv.cl is byte for byte the base's (the three card-proven conv programs keep their source).
// T3-P  controls, green at run A: the op is appended after LOOP_CONTROL, its name and symbol, the constructor.
//
// Not here: that the kernel is bit-exact (test-backend-ops' DYN_CONV_TWIN on the card, memcmp halves), the CPU
// reference against the CPU chain (the same twin on the CPU backend, NMSE <= 1e-12), that the model emits the op
// (test-llama-archs --dyn-conv-cell: a CPU layer keeps the chain; with an OpenCL device the graph carries the op),
// the ISA of the guarded store, and any speed.
//
// Run A (0293's stubs: the rule answers "stub", the switch reads every text as off, and no model, backend or kernel
// text exists): 71 checks, 51 failed - T3-R 19 of 19, T3-W 6 of 20 (the six on words), T3-S 26 of 28 (all but the
// absent getenv of the switch's name and the ssm_conv.cl hash), T3-P 0 of 4.
// No getenv and no setenv in this file. No device.
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

static int g_checks = 0;
static int g_bad    = 0;

// every check counts; a failure prints exactly one line
#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { std::printf("FAIL: dyn-conv %s\n", what); ++g_bad; } } while (0)

// ---------------------------------------------------------------- the served graph's nodes

// one dynamic-tap site of the served trace (layer 5's K site) at each row count the server ran: the conv's input x
// (a CONCAT) and the taps (the projection's MUL_MAT), ne and nb verbatim from the trace
struct trace_site {
    const char * phase;
    int          step;
    int64_t      T;
    const char * x_id;
    int64_t      x_ne[4];
    uint64_t     x_nb[4];
    const char * d_id;
    int64_t      d_ne[4];
    uint64_t     d_nb[4];
};

// the conv weight (blk.5.attn_k_conv.weight, f32) and the projection (blk.5.attn_k_conv_proj.weight, q8_0), the same
// at every row count
static const int64_t  k_w_ne[4] = { 4, 1024, 1, 1 };
static const uint64_t k_w_nb[4] = { 4, 16, 16384, 16384 };
static const int64_t  k_p_ne[4] = { 2304, 32, 1, 1 };
static const uint64_t k_p_nb[4] = { 34, 2448, 78336, 78336 };

static const trace_site k_sites[] = {
    { "prefill",        1, 1024, "n758", { 1027, 1024, 1, 1 }, { 4, 4108, 4206592, 4206592 },
                                 "n801", { 32, 1024, 1, 1 },   { 4, 128, 131072, 131072 } },
    { "prefill",        2,  524, "n758", { 527, 1024, 1, 1 },  { 4, 2108, 2158592, 2158592 },
                                 "n801", { 32, 524, 1, 1 },    { 4, 128, 67072, 67072 } },
    { "dspark-verify",  1,    4, "n778", { 7, 1024, 1, 1 },    { 4, 28, 28672, 28672 },
                                 "n821", { 32, 4, 1, 1 },      { 4, 128, 512, 512 } },
    { "dspark-verify", 18,    3, "n778", { 6, 1024, 1, 1 },    { 4, 24, 24576, 24576 },
                                 "n821", { 32, 3, 1, 1 },      { 4, 128, 384, 384 } },
    { "dspark-verify", 35,    2, "n778", { 5, 1024, 1, 1 },    { 4, 20, 20480, 20480 },
                                 "n821", { 32, 2, 1, 1 },      { 4, 128, 256, 256 } },
    { "dspark-verify", 19,    1, "n863", { 4, 1024, 1, 1 },    { 4, 16, 16384, 16384 },
                                 "n908", { 32, 1, 1, 1 },      { 4, 128, 128, 128 } },
};

static bool same_shape(const ggml_tensor * t, const int64_t ne[4], const uint64_t nb[4]) {
    for (int i = 0; i < 4; ++i) {
        if (t->ne[i] != ne[i] || (uint64_t) t->nb[i] != nb[i]) {
            return false;
        }
    }
    return true;
}

static ggml_context * new_ctx() {
    ggml_init_params p = { 256*ggml_tensor_overhead(), nullptr, true };
    return ggml_init(p);
}

struct site {
    ggml_tensor * x;
    ggml_tensor * w;
    ggml_tensor * dyn;
    ggml_tensor * proj;
};

// a site as convolve() builds it (inkling2.cpp:303-310, the taps of :519-522): the history's view in front of the
// transposed cur, concatenated; the conv weight a leaf; the taps the projection of the layer's K input. The
// history's own shape is not the trace's (the trace records the view); the CONCAT's result does not depend on it.
static site build_site(ggml_context * ctx, int64_t T, int64_t S, int64_t C, int64_t H, int64_t n_conv, int64_t n_embd) {
    site s;
    ggml_tensor * hist = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_conv - 1, 2*C, S);
    ggml_tensor * past = ggml_view_3d(ctx, hist, n_conv - 1, C, S, hist->nb[1], hist->nb[2], 0);
    ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T*S);
    s.x    = ggml_concat(ctx, past, ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, T, S)), 0);
    s.w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv, C);
    s.proj = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd, n_conv*H);
    ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T*S);
    s.dyn  = ggml_mul_mat(ctx, s.proj, act);
    return s;
}

// ---------------------------------------------------------------- T3-R: the rule

static void check_refuse(const char * name, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * dyn,
                         const char * want) {
    const char * got = ggml_dyn_conv_refuse(x, w, dyn);
    char what[320];
    std::snprintf(what, sizeof what, "T3-R %s: expected %s, got %s", name, want != nullptr ? want : "NULL",
                  got != nullptr ? got : "NULL");
    CHECK(want == nullptr ? got == nullptr : (got != nullptr && std::strcmp(got, want) == 0), what);
}

static void test_rule_served() {
    for (const trace_site & r : k_sites) {
        ggml_context * ctx = new_ctx();
        const site s = build_site(ctx, r.T, 1, 1024, 8, 4, 2304);
        const bool shapes = same_shape(s.x, r.x_ne, r.x_nb) && same_shape(s.w, k_w_ne, k_w_nb) &&
                            same_shape(s.dyn, r.d_ne, r.d_nb) && same_shape(s.proj, k_p_ne, k_p_nb) &&
                            s.x->type == GGML_TYPE_F32 && s.w->type == GGML_TYPE_F32 && s.dyn->type == GGML_TYPE_F32;
        const char * got = ggml_dyn_conv_refuse(s.x, s.w, s.dyn);
        char what[320];
        std::snprintf(what, sizeof what,
                      "T3-R served %s step %d T=%lld (%s, %s): expected the trace's shapes and strides and NULL, "
                      "got shapes %s and %s", r.phase, r.step, (long long) r.T, r.x_id, r.d_id,
                      shapes ? "equal" : "DIFFERENT", got != nullptr ? got : "NULL");
        CHECK(shapes && got == nullptr, what);
        ggml_free(ctx);
    }
}

static void test_rule_accepts() {
    ggml_context * ctx = new_ctx();
    {
        // two sequences of 4 rows: item C refuses `n-seqs`, the op takes them
        const site s = build_site(ctx, 4, 2, 1024, 8, 4, 2304);
        check_refuse("two-streams (T 4, S 2)", s.x, s.w, s.dyn, nullptr);
    }
    {
        // the rule takes any n_conv; the OpenCL kernel's 4 is its own supports_op's `n-conv`
        const site s = build_site(ctx, 4, 1, 1024, 8, 3, 2304);
        check_refuse("n-conv-3 (x [6, 1024], w [3, 1024], taps [24, 4])", s.x, s.w, s.dyn, nullptr);
    }
    {
        // tap columns at a row step of 40 floats: rows contiguous is all the rule asks of the taps
        const site s = build_site(ctx, 4, 1, 1024, 8, 4, 2304);
        ggml_tensor * big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 40, 4);
        ggml_tensor * dv  = ggml_view_2d(ctx, big, 32, 4, big->nb[1], 0);
        check_refuse("dyn-row-step (taps [32, 4] at a row step of 40 floats)", s.x, s.w, dv, nullptr);
    }
    ggml_free(ctx);
}

static void test_rule_refusals() {
    ggml_context * ctx = new_ctx();
    // the served verify site (T 4, C 1024, 8 heads, n_conv 4); every row changes one input and violates one term
    const site s = build_site(ctx, 4, 1, 1024, 8, 4, 2304);
    check_refuse("missing (no taps)", s.x, s.w, nullptr, "missing");
    check_refuse("type (an f16 conv weight)", s.x, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 1024), s.dyn, "type");
    check_refuse("dims (taps [32, 4, 2])", s.x, s.w, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 2), "shape");
    check_refuse("channels (a conv weight of 512 channels)", s.x, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 512), s.dyn,
                 "shape");
    check_refuse("taps (34 tap rows, not a multiple of n_conv)", s.x, s.w,
                 ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 34, 4), "shape");
    check_refuse("heads (12 tap rows: 3 heads do not divide 1024 channels)", s.x, s.w,
                 ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12, 4), "shape");
    check_refuse("tokens (3 tap columns for 4 rows)", s.x, s.w, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 3), "shape");
    {
        ggml_tensor * bigx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 12, 1024, 1);
        ggml_tensor * xv   = ggml_view_3d(ctx, bigx, 7, 1024, 1, bigx->nb[1], bigx->nb[2], 0);
        check_refuse("layout-x (x a strided view)", xv, s.w, s.dyn, "layout");
    }
    {
        ggml_tensor * bigw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1024);
        ggml_tensor * wv   = ggml_view_2d(ctx, bigw, 4, 1024, bigw->nb[1], 0);
        check_refuse("layout-w (w a strided view)", s.x, wv, s.dyn, "layout");
    }
    {
        ggml_tensor * dt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 32);
        check_refuse("layout-dyn (taps a transposed view: rows not contiguous)", s.x, s.w, ggml_transpose(ctx, dt),
                     "layout");
    }
    ggml_free(ctx);
}

// ---------------------------------------------------------------- T3-W: the switch

static void test_switch() {
    struct row {
        const char * text;
        bool         want;
        bool         want_unk;
    };
    // the bool words in any letter case; unset is off; every other text is no value of this switch (a mode word of
    // another switch included) and reads the unset value, off
    static const row k_rows[] = {
        { nullptr, false, false },
        { "1", true, false }, { "on", true, false }, { "true", true, false }, { "yes", true, false },
        { "ON", true, false }, { "Yes", true, false },
        { "0", false, false }, { "off", false, false }, { "false", false, false }, { "no", false, false },
        { "OFF", false, false },
        { "", false, true }, { "2", false, true }, { "tail", false, true }, { "nofold", false, true },
        { "all-layers", false, true }, { "f32", false, true }, { " 1", false, true },
    };
    for (const row & r : k_rows) {
        bool unknown = false;
        const char * canon = ggml_inkling_switch_value(GGML_INKLING_SWITCH_DYN_CONV, r.text, &unknown);
        const bool got = ggml_dyn_conv_switch(canon);
        char what[320];
        std::snprintf(what, sizeof what,
                      "T3-W DYN_CONV text=%s: expected %s unknown %s, got canonical %s %s unknown %s",
                      r.text != nullptr ? r.text : "(unset)", r.want ? "on" : "off", r.want_unk ? "true" : "false",
                      canon != nullptr ? canon : "(null)", got ? "on" : "off", unknown ? "true" : "false");
        CHECK(got == r.want && unknown == r.want_unk, what);
    }
    const char * name = ggml_inkling_switch_name(GGML_INKLING_SWITCH_DYN_CONV);
    char what[256];
    std::snprintf(what, sizeof what, "T3-W the sixth slot's name: expected GGML_OPENCL_DYN_CONV, got %s",
                  name != nullptr ? name : "(null)");
    CHECK(name != nullptr && std::strcmp(name, "GGML_OPENCL_DYN_CONV") == 0, what);
}

// ---------------------------------------------------------------- T3-S: the text

static bool read_file(const char * path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

static int count_sub(const std::string & src, const char * sub) {
    int n = 0;
    const size_t len = std::strlen(sub);
    for (size_t pos = src.find(sub); pos != std::string::npos; pos = src.find(sub, pos + len)) {
        ++n;
    }
    return n;
}

// one check: `sub` occurs exactly `want` times in the file (a file that cannot be read fails the check)
static void check_count(const char * tag, const char * file_name, bool ok, const std::string & text, const char * sub,
                        int want) {
    const int n = ok ? count_sub(text, sub) : -1;
    char what[512];
    if (!ok) {
        std::snprintf(what, sizeof what, "T3-S %s: %s cannot be read (expected %d of %s)", tag, file_name, want, sub);
    } else {
        std::snprintf(what, sizeof what, "T3-S %s: %s occurs %d times in %s, expected %d", tag, sub, n, file_name,
                      want);
    }
    CHECK(ok && n == want, what);
}

static uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

static void test_text(const char * inkling_path, const char * opencl_path, const char * cl_path, const char * ssm_path) {
    std::string ink, ocl, kcl, ssm;
    const bool ok_ink = read_file(inkling_path, ink);
    const bool ok_ocl = read_file(opencl_path, ocl);
    const bool ok_kcl = read_file(cl_path, kcl);
    const bool ok_ssm = read_file(ssm_path, ssm);

    // the model (src/models/inkling2.cpp, convolve()): the switch through the helper, the capability, the rule, the
    // op, and the one DOWNGRADE format (the reason in the key, once a key a process)
    check_count("G1", "inkling2.cpp", ok_ink, ink, "ggml_inkling_switch_env(GGML_INKLING_SWITCH_DYN_CONV)", 1);
    check_count("G2", "inkling2.cpp", ok_ink, ink, "GGML_DYN_CONV_CAPABILITY_PROC", 1);
    check_count("G3", "inkling2.cpp", ok_ink, ink, "ggml_dyn_conv_refuse(x, weight, dynamic)", 1);
    check_count("G4", "inkling2.cpp", ok_ink, ink, "ggml_dyn_conv(ctx0, x, weight, dynamic, ", 1);
    check_count("G5", "inkling2.cpp", ok_ink, ink, "\"DOWNGRADE src=llama op=DYN_CONV path=chain %s\\n\"", 1);

    // the OpenCL backend: supports_op and the compute dispatch, the capability, the switch's one reader, the six
    // refusals of supports_op, the build's test-option hook, the kernel
    check_count("O1", "ggml-opencl.cpp", ok_ocl, ocl, "case GGML_OP_DYN_CONV:", 2);
    check_count("O2", "ggml-opencl.cpp", ok_ocl, ocl, "strcmp(name, GGML_DYN_CONV_CAPABILITY_PROC) == 0", 1);
    check_count("O3", "ggml-opencl.cpp", ok_ocl, ocl,
                "ggml_dyn_conv_switch(ggml_inkling_switch_env(GGML_INKLING_SWITCH_DYN_CONV))", 1);
    check_count("O4", "ggml-opencl.cpp", ok_ocl, ocl, "getenv(\"GGML_OPENCL_DYN_CONV\")", 0);
    check_count("O5", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV path=cpu reason=switch-off\");", 1);
    check_count("O6", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV path=cpu reason=not-intel\");", 1);
    check_count("O7", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV path=cpu reason=%s\", why);", 1);
    check_count("O8", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV path=cpu reason=n-conv\");", 1);
    check_count("O9", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV path=cpu reason=dst-layout\");", 1);
    check_count("O10", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV path=cpu reason=not-built\");", 1);
    check_count("O11", "ggml-opencl.cpp", ok_ocl, ocl, "getenv(\"GGML_OPENCL_DYN_CONV_OPTS\")", 1);
    check_count("O12", "ggml-opencl.cpp", ok_ocl, ocl,
                "\"ggml_opencl: GGML_OPENCL_DYN_CONV_OPTS=%s: the dyn conv program is built with test options\\n\"", 1);
    check_count("O13", "ggml-opencl.cpp", ok_ocl, ocl, "\"kernel_dyn_conv_f32_4\"", 1);

    // the kernel (kernels/dyn_conv.cl, its own program): the n_conv 4 body, the four lag terms in lag order (each a
    // product and an add, every operand through the run-time opaque 0), the residual from x's newest column, the
    // scale's one mad with the run-time bias, and the build-break hook. A red arm of 0294 must not repeat a line.
    static const char * k_lines[6] = {
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.w * tp.s0) ^ opaque);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.z * tp.s1) ^ opaque);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.y * tp.s2) ^ opaque);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.x * tp.s3) ^ opaque);",
        "const float r = xs.w + as_float(as_uint(o) ^ opaque);",
        "d[0] = as_float(as_uint(r) ^ opaque) * scale + bias;",
    };
    check_count("K1", "dyn_conv.cl", ok_kcl, kcl, "kernel void kernel_dyn_conv_f32_4(", 1);
    for (int i = 0; i < 6; ++i) {
        char tag[8];
        std::snprintf(tag, sizeof tag, "K%d", i + 2);
        check_count(tag, "dyn_conv.cl", ok_kcl, kcl, k_lines[i], 1);
    }
    {
        bool ordered = ok_kcl;
        size_t prev = 0;
        for (int i = 0; i < 6 && ordered; ++i) {
            const size_t pos = kcl.find(k_lines[i]);
            ordered = pos != std::string::npos && (i == 0 || pos > prev);
            prev = pos;
        }
        CHECK(ordered, "T3-S K8: dyn_conv.cl does not carry the lag 0, 1, 2, 3 lines, the residual and the store "
                       "in this order");
    }
    check_count("K9", "dyn_conv.cl", ok_kcl, kcl, "defined(DYN_CONV_BREAK)", 1);

    // the card-proven conv programs (plain, item C, the tail) keep their source: kernels/ssm_conv.cl as at the base
    {
        const uint64_t h = ok_ssm ? fnv1a64(ssm) : 0;
        char what[256];
        std::snprintf(what, sizeof what,
                      "T3-S C1: ssm_conv.cl is %zu bytes, FNV-1a 64 %016llx; expected 8356 bytes, 26d348f52bf5aeb1",
                      ok_ssm ? ssm.size() : (size_t) 0, (unsigned long long) h);
        CHECK(ok_ssm && ssm.size() == 8356 && h == 0x26d348f52bf5aeb1ull, what);
    }
}

// ---------------------------------------------------------------- T3-P: controls

static void test_controls() {
    {
        char what[256];
        std::snprintf(what, sizeof what,
                      "T3-P P1: GGML_OP_DYN_CONV %d, GGML_OP_LOOP_CONTROL %d, GGML_OP_COUNT %d: expected the op "
                      "appended after LOOP_CONTROL (0362 appends CONV_STATE_STORE after it)", (int) GGML_OP_DYN_CONV,
                      (int) GGML_OP_LOOP_CONTROL, (int) GGML_OP_COUNT);
        // 74e7f44: upstream's GGML_OP_SLEEP and GGML_OP_SIGMOID_BACK keep their ids; 0467 appends QKV_FUSE after
        // them, so this op is not the enum's last
        CHECK(GGML_OP_DYN_CONV == GGML_OP_LOOP_CONTROL + 1 && GGML_OP_CONV_STATE_STORE == GGML_OP_DYN_CONV + 1 &&
              GGML_OP_SLEEP == GGML_OP_CONV_STATE_STORE + 1 &&
              GGML_OP_QKV_FUSE == GGML_OP_SIGMOID_BACK + 1 && GGML_OP_COUNT == 109, what);
    }
    {
        const char * n = ggml_op_name(GGML_OP_DYN_CONV);
        const char * s = ggml_op_symbol(GGML_OP_DYN_CONV);
        char what[256];
        std::snprintf(what, sizeof what, "T3-P P2: name %s, symbol %s: expected DYN_CONV, dyn_conv(x, w, dyn)",
                      n != nullptr ? n : "(null)", s != nullptr ? s : "(null)");
        CHECK(n != nullptr && s != nullptr && std::strcmp(n, "DYN_CONV") == 0 &&
              std::strcmp(s, "dyn_conv(x, w, dyn)") == 0, what);
    }
    ggml_context * ctx = new_ctx();
    for (int64_t S : { 1, 2 }) {
        const site st = build_site(ctx, 4, S, 1024, 8, 4, 2304);
        const float scale = 1.0f/3.0f;
        ggml_tensor * y = ggml_dyn_conv(ctx, st.x, st.w, st.dyn, scale);
        float p0 = 0.0f, p1 = 1.0f;
        int32_t p2 = 0;
        std::memcpy(&p0, (const char *) y->op_params + 0*sizeof(int32_t), sizeof p0);
        std::memcpy(&p1, (const char *) y->op_params + 1*sizeof(int32_t), sizeof p1);
        std::memcpy(&p2, (const char *) y->op_params + 2*sizeof(int32_t), sizeof p2);
        const bool ok = y->op == GGML_OP_DYN_CONV && y->type == GGML_TYPE_F32 && y->ne[0] == 1024 &&
                        y->ne[1] == 4*S && y->ne[2] == 1 && y->ne[3] == 1 && ggml_is_contiguous(y) &&
                        y->src[0] == st.x && y->src[1] == st.w && y->src[2] == st.dyn && y->src[3] == nullptr &&
                        std::memcmp(&p0, &scale, sizeof p0) == 0 && std::signbit(p1) == 0 && p1 == 0.0f && p2 == 8;
        char what[320];
        std::snprintf(what, sizeof what,
                      "T3-P P%d: ggml_dyn_conv at T 4, S %lld: expected op DYN_CONV, f32 [1024, %lld] contiguous, "
                      "src x, w, dyn, op_params 1/3, +0, 8; got op %s ne [%lld, %lld, %lld, %lld], params %g %g %d",
                      S == 1 ? 3 : 4, (long long) S, (long long) (4*S), ggml_op_name(y->op), (long long) y->ne[0],
                      (long long) y->ne[1], (long long) y->ne[2], (long long) y->ne[3], (double) p0, (double) p1,
                      (int) p2);
        CHECK(ok, what);
    }
    ggml_free(ctx);
}

int main() {
    test_rule_served();
    test_rule_accepts();
    test_rule_refusals();
    test_switch();
#if defined(GGML_DYN_CONV_INKLING_PATH) && defined(GGML_DYN_CONV_OPENCL_PATH) && defined(GGML_DYN_CONV_CL_PATH) && \
    defined(GGML_DYN_CONV_SSM_CL_PATH)
    test_text(GGML_DYN_CONV_INKLING_PATH, GGML_DYN_CONV_OPENCL_PATH, GGML_DYN_CONV_CL_PATH, GGML_DYN_CONV_SSM_CL_PATH);
#else
    CHECK(false, "T3-S: the four source paths are not defined (the CMake entry sets them)");
#endif
    test_controls();

    std::printf("dyn-conv rule: %d checks, %d failed\n", g_checks, g_bad);
    return g_bad != 0;
}
