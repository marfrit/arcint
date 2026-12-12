// 0295 (tests, red first): Inkling 2 Mini's short convolutions in the direct layout, device-free. Every conv site of
// the model (192 a served graph: 80 plain K/V sites, 16 dynamic-tap K/V sites, 88 post sites whose layer adds the
// stream after them, 8 block-start attention-post sites) becomes one GGML_OP_DYN_CONV in the direct layout (layout
// word 1): the op reads cur and the history's view where they lie instead of the CONCAT x = [history |
// transpose(cur)] that convolve() builds, and at a post site it also takes the layer's stream (the residual stream's
// ADD that follows the conv). The CONCAT then feeds only the conv state store, in a small form (0296). This file
// holds what a CPU can check:
//
// T4-R  the pure rule ggml_dyn_conv_direct_refuse, which the model and the OpenCL backend call (a PATH test of the
//       rule). The 24 served rows (the four site kinds at every row count the served graph ran) are built with the
//       model's own constructors (cur: the projection's MUL_MAT or the FFN's last ADD; the history: the reshaped
//       state rows and the channel view convolve() takes of them; the taps: the projection's MUL_MAT; the stream:
//       a SCALE), and each asserts first that the built tensors have exactly the shapes and strides the served
//       trace recorded for those nodes (the Fusionator trace of 2026-12-01: the B60, ub 1,024, dspark 3; the node
//       ids are that trace's), then that the rule accepts them. Six more rows are accepted by design (two streams,
//       n_conv 3, cur, the taps and the stream at a row step). Then one row a refusal term in the rule's order,
//       each violating that term alone, so dropping the term (0296's GGML_CONV_DIRECT_RED arms 1-16) reds exactly
//       its row.
// T4-W  the switch GGML_OPENCL_DYN_CONV and its mode word `direct` through patch 0274's helper (a PATH test: the
//       readers hand ggml_dyn_conv_mode and ggml_dyn_conv_switch the text of ggml_inkling_switch_env, which is getenv
//       plus ggml_inkling_switch_value): the bool words in any letter case (1: the dynamic-tap sites, item C3),
//       `direct` in any letter case (2: every site), unset off, any other text no value.
// T4-S  the model's, the OpenCL backend's and the kernel's text (TEXT only: it proves the code names the mode, the
//       rule, the stream's fallback, the small store source, the refusals and the guarded store; not that a launch
//       happens or a bit is right), and that the card-proven sources keep their bytes: kernels/ssm_conv.cl (item C
//       and the tail), kernels/dyn_conv.cl (item C3) and llama-graph.cpp's build_conv_state_store (the shared store,
//       which 0296 hands a smaller source and does not change).
// T4-P  controls, green at run A: no new op (DYN_CONV stays the last), the direct constructor at every site kind,
//       and the x layout's constructor writing layout word 0.
//
// Not here: that the kernels are bit-exact (test-backend-ops' CONV_DIRECT_TWIN on the card, memcmp halves), the CPU
// reference against the CPU chain (the same twin on the CPU backend, a 1e-12 bound), that the store's small source
// writes the state bytes the full CONCAT writes (test-llama-archs --conv-store-cell, a rule test on the CPU; the
// rollback cells with -b on the card), that the model emits the op (test-llama-archs --dyn-conv-cell: a CPU layer
// keeps the chain; with an OpenCL device the graph carries the op at every site), the ISA, and any speed.
//
// Run A (0295's stubs: the rule answers "stub", the mode reads every text as 0, and no model, backend or kernel text
// of the direct layout exists): 125 checks, 96 failed - T4-R 47 of 47, T4-W 9 of 26 (the six on words and the three
// spellings of direct), T4-S 40 of 46 (all but item C3's line format, the absent getenv of the switch, the count of
// the op's two case labels and the three byte pins), T4-P 0 of 6.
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
#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { std::printf("FAIL: conv-direct %s\n", what); ++g_bad; } } while (0)

// ---------------------------------------------------------------- the served graph's nodes

// the history: every conv's state of a layer in one row of n_embd_r = 3 x 6,656 floats (the K, V, attention-post and
// FFN-post channels, in that order), gathered for the ubatch's sequences and reshaped [3, 6656, S]; a site views its
// own channels at its offset
static const int64_t k_n_cols     = 3;
static const int64_t k_n_channels = 6656;

// the four site kinds of the served graph
enum site_kind { KIND_PLAIN = 0, KIND_TAPS = 1, KIND_STREAM = 2, KIND_BLOCK = 3 };
static const char * const k_kind_name[4] = { "plain K/V", "dynamic-tap K/V", "post with stream", "block-start post" };

// one site of the served trace at one row count: cur (the node the CONCAT transposes), the history's view, the taps
// (the projection's MUL_MAT) and the stream (the SCALE the layer adds), ne and nb verbatim from the trace
struct trace_site {
    const char * phase;
    int          step;
    int64_t      T;
    int          kind;
    const char * cur_id;
    int64_t      cur_ne[4];
    uint64_t     cur_nb[4];
    const char * past_id;
    const char * aux_id;    // the taps (KIND_TAPS) or the stream (KIND_STREAM), else "-"
};

static const trace_site k_sites[] = {
    { "prefill",        1, 1024, KIND_PLAIN,  "n12",  { 1024, 1024, 1, 1 }, { 4, 4096, 4194304, 4194304 }, "n7",   "-"    },
    { "prefill",        1, 1024, KIND_TAPS,   "n755", { 1024, 1024, 1, 1 }, { 4, 4096, 4194304, 4194304 }, "n744", "n801" },
    { "prefill",        1, 1024, KIND_STREAM, "n131", { 2304, 1024, 1, 1 }, { 4, 9216, 9437184, 9437184 }, "n132", "n92"  },
    { "prefill",        1, 1024, KIND_BLOCK,  "n73",  { 2304, 1024, 1, 1 }, { 4, 9216, 9437184, 9437184 }, "n69",  "-"    },
    { "prefill",        2,  524, KIND_PLAIN,  "n12",  { 1024, 524, 1, 1 },  { 4, 4096, 2146304, 2146304 }, "n7",   "-"    },
    { "prefill",        2,  524, KIND_TAPS,   "n755", { 1024, 524, 1, 1 },  { 4, 4096, 2146304, 2146304 }, "n744", "n801" },
    { "prefill",        2,  524, KIND_STREAM, "n131", { 2304, 524, 1, 1 },  { 4, 9216, 4829184, 4829184 }, "n132", "n92"  },
    { "prefill",        2,  524, KIND_BLOCK,  "n73",  { 2304, 524, 1, 1 },  { 4, 9216, 4829184, 4829184 }, "n69",  "-"    },
    { "dspark-verify",  1,    4, KIND_PLAIN,  "n12",  { 1024, 4, 1, 1 },    { 4, 4096, 16384, 16384 },     "n7",   "-"    },
    { "dspark-verify",  1,    4, KIND_TAPS,   "n775", { 1024, 4, 1, 1 },    { 4, 4096, 16384, 16384 },     "n764", "n821" },
    { "dspark-verify",  1,    4, KIND_STREAM, "n135", { 2304, 4, 1, 1 },    { 4, 9216, 36864, 36864 },     "n136", "n96"  },
    { "dspark-verify",  1,    4, KIND_BLOCK,  "n77",  { 2304, 4, 1, 1 },    { 4, 9216, 36864, 36864 },     "n73",  "-"    },
    { "dspark-verify", 18,    3, KIND_PLAIN,  "n12",  { 1024, 3, 1, 1 },    { 4, 4096, 12288, 12288 },     "n7",   "-"    },
    { "dspark-verify", 18,    3, KIND_TAPS,   "n775", { 1024, 3, 1, 1 },    { 4, 4096, 12288, 12288 },     "n764", "n821" },
    { "dspark-verify", 18,    3, KIND_STREAM, "n135", { 2304, 3, 1, 1 },    { 4, 9216, 27648, 27648 },     "n136", "n96"  },
    { "dspark-verify", 18,    3, KIND_BLOCK,  "n77",  { 2304, 3, 1, 1 },    { 4, 9216, 27648, 27648 },     "n73",  "-"    },
    { "dspark-verify", 35,    2, KIND_PLAIN,  "n12",  { 1024, 2, 1, 1 },    { 4, 4096, 8192, 8192 },       "n7",   "-"    },
    { "dspark-verify", 35,    2, KIND_TAPS,   "n775", { 1024, 2, 1, 1 },    { 4, 4096, 8192, 8192 },       "n764", "n821" },
    { "dspark-verify", 35,    2, KIND_STREAM, "n135", { 2304, 2, 1, 1 },    { 4, 9216, 18432, 18432 },     "n136", "n96"  },
    { "dspark-verify", 35,    2, KIND_BLOCK,  "n77",  { 2304, 2, 1, 1 },    { 4, 9216, 18432, 18432 },     "n73",  "-"    },
    { "dspark-verify", 19,    1, KIND_PLAIN,  "n12",  { 1024, 1, 1, 1 },    { 4, 4096, 4096, 4096 },       "n7",   "-"    },
    { "dspark-verify", 19,    1, KIND_TAPS,   "n860", { 1024, 1, 1, 1 },    { 4, 4096, 4096, 4096 },       "n848", "n908" },
    { "dspark-verify", 19,    1, KIND_STREAM, "n143", { 2304, 1, 1, 1 },    { 4, 9216, 9216, 9216 },       "n144", "n95"  },
    { "dspark-verify", 19,    1, KIND_BLOCK,  "n77",  { 2304, 1, 1, 1 },    { 4, 9216, 9216, 9216 },       "n73",  "-"    },
};

// the history's view at every site and row count: [3, C, 1, 1] / [4, 12, 79872, 79872]; the taps [32, T] /
// [4, 128, 128*T, 128*T]; the stream cur's own shape and strides; the conv weight [4, C] / [4, 16, 16*C, 16*C]
static const uint64_t k_past_nb[4] = { 4, 12, 79872, 79872 };

static bool same_shape(const ggml_tensor * t, const int64_t ne[4], const uint64_t nb[4]) {
    for (int i = 0; i < 4; ++i) {
        if (t->ne[i] != ne[i] || (uint64_t) t->nb[i] != nb[i]) {
            return false;
        }
    }
    return true;
}

static ggml_context * new_ctx() {
    ggml_init_params p = { 512*ggml_tensor_overhead(), nullptr, true };
    return ggml_init(p);
}

struct site {
    ggml_tensor * cur;
    ggml_tensor * past;
    ggml_tensor * w;
    ggml_tensor * dyn;      // null without taps
    ggml_tensor * stream;   // null without a stream
};

// a site as the model builds it (src/models/inkling2.cpp, build_layer() and convolve()): the history the gathered
// state rows reshaped [3, 6656, S] and viewed at the site's channel offset; cur the K/V projection's MUL_MAT, the
// attention output's MUL_MAT or the FFN's last ADD; the taps the projection of the layer's K input; the stream a SCALE
// (the earlier conv's result the layer adds back). n_embd 2304.
static site build_site(ggml_context * ctx, int kind, int64_t T, int64_t S, int64_t n_conv) {
    site s;
    const int64_t C      = kind == KIND_PLAIN || kind == KIND_TAPS ? 1024 : 2304;
    const int64_t offset = kind == KIND_PLAIN || kind == KIND_TAPS ? 0 : 2048;
    const int64_t cols   = n_conv - 1;
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols*k_n_channels, S);
    ggml_tensor * hist = ggml_reshape_3d(ctx, rows, cols, k_n_channels, S);
    s.past = ggml_view_3d(ctx, hist, cols, C, S, hist->nb[1], hist->nb[2], offset*hist->nb[1]);
    ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, T*S);
    if (kind == KIND_STREAM) {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T*S);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T*S);
        s.cur = ggml_add(ctx, a, b);
    } else {
        ggml_tensor * proj = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, kind == KIND_BLOCK ? 3072 : 2304, C);
        ggml_tensor * in   = kind == KIND_BLOCK ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, T*S) : act;
        s.cur = ggml_mul_mat(ctx, proj, in);
    }
    s.w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv, C);
    s.dyn = nullptr;
    if (kind == KIND_TAPS) {
        ggml_tensor * tproj = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 2304, n_conv*8);
        s.dyn = ggml_mul_mat(ctx, tproj, act);
    }
    s.stream = kind == KIND_STREAM ? ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T*S), 0.5f) : nullptr;
    return s;
}

// ---------------------------------------------------------------- T4-R: the rule

static void check_refuse(const char * name, const site & s, const char * want) {
    const char * got = ggml_dyn_conv_direct_refuse(s.cur, s.past, s.w, s.dyn, s.stream);
    char what[320];
    std::snprintf(what, sizeof what, "T4-R %s: expected %s, got %s", name, want != nullptr ? want : "NULL",
                  got != nullptr ? got : "NULL");
    CHECK(want == nullptr ? got == nullptr : (got != nullptr && std::strcmp(got, want) == 0), what);
}

static void test_rule_served() {
    for (const trace_site & r : k_sites) {
        ggml_context * ctx = new_ctx();
        const site s = build_site(ctx, r.kind, r.T, 1, 4);
        const int64_t C = r.cur_ne[0];
        const int64_t  past_ne[4] = { 3, C, 1, 1 };
        const int64_t  w_ne[4]    = { 4, C, 1, 1 };
        const uint64_t w_nb[4]    = { 4, 16, (uint64_t) (16*C), (uint64_t) (16*C) };
        const int64_t  d_ne[4]    = { 32, r.T, 1, 1 };
        const uint64_t d_nb[4]    = { 4, 128, (uint64_t) (128*r.T), (uint64_t) (128*r.T) };
        bool shapes = same_shape(s.cur, r.cur_ne, r.cur_nb) && same_shape(s.past, past_ne, k_past_nb) &&
                      same_shape(s.w, w_ne, w_nb) && s.cur->type == GGML_TYPE_F32 && s.past->type == GGML_TYPE_F32;
        shapes = shapes && (r.kind == KIND_TAPS ? s.dyn != nullptr && same_shape(s.dyn, d_ne, d_nb) : s.dyn == nullptr);
        shapes = shapes && (r.kind == KIND_STREAM ? s.stream != nullptr && same_shape(s.stream, r.cur_ne, r.cur_nb)
                                                  : s.stream == nullptr);
        const char * got = ggml_dyn_conv_direct_refuse(s.cur, s.past, s.w, s.dyn, s.stream);
        char what[400];
        std::snprintf(what, sizeof what,
                      "T4-R served %s step %d T=%lld %s (cur %s, history %s, %s %s): expected the trace's shapes and "
                      "strides and NULL, got shapes %s and %s", r.phase, r.step, (long long) r.T, k_kind_name[r.kind],
                      r.cur_id, r.past_id, r.kind == KIND_TAPS ? "taps" : r.kind == KIND_STREAM ? "stream" : "no aux",
                      r.aux_id, shapes ? "equal" : "DIFFERENT", got != nullptr ? got : "NULL");
        CHECK(shapes && got == nullptr, what);
        ggml_free(ctx);
    }
}

static void test_rule_accepts() {
    ggml_context * ctx = new_ctx();
    {
        // two sequences of 4 rows each: item C refuses `n-seqs`, the op takes them (all three kinds)
        check_refuse("two-streams plain (T 4, S 2)", build_site(ctx, KIND_PLAIN, 4, 2, 4), nullptr);
        check_refuse("two-streams taps (T 4, S 2)", build_site(ctx, KIND_TAPS, 4, 2, 4), nullptr);
        check_refuse("two-streams stream (T 4, S 2)", build_site(ctx, KIND_STREAM, 4, 2, 4), nullptr);
    }
    {
        // the rule takes any n_conv from 2; the OpenCL kernels' 4 is their own supports_op's `n-conv`
        check_refuse("n-conv-3 (history [2, 1024], w [3, 1024])", build_site(ctx, KIND_PLAIN, 4, 1, 3), nullptr);
    }
    {
        // cur, the taps and the stream at a row step: rows contiguous is all the rule asks of them
        site s = build_site(ctx, KIND_TAPS, 4, 1, 4);
        ggml_tensor * bigc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1100, 4);
        s.cur = ggml_view_2d(ctx, bigc, 1024, 4, bigc->nb[1], 0);
        ggml_tensor * bigd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 40, 4);
        s.dyn = ggml_view_2d(ctx, bigd, 32, 4, bigd->nb[1], 0);
        check_refuse("row-steps taps (cur [1024, 4] of 1100, taps [32, 4] of 40)", s, nullptr);
        site t = build_site(ctx, KIND_STREAM, 4, 1, 4);
        ggml_tensor * bigs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2400, 4);
        t.stream = ggml_view_2d(ctx, bigs, 2304, 4, bigs->nb[1], 0);
        check_refuse("row-steps stream (stream [2304, 4] of 2400)", t, nullptr);
    }
    ggml_free(ctx);
}

static void test_rule_refusals() {
    ggml_context * ctx = new_ctx();
    // the served verify sites (T 4): a plain one, a dynamic-tap one, a stream one; every row changes one input and
    // violates one term
    const site p = build_site(ctx, KIND_PLAIN, 4, 1, 4);
    const site d = build_site(ctx, KIND_TAPS, 4, 1, 4);
    const site q = build_site(ctx, KIND_STREAM, 4, 1, 4);
    {
        site s = p; s.past = nullptr;
        check_refuse("missing (no history)", s, "missing");
    }
    {
        site s = p; s.cur = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1024, 4);
        check_refuse("type (an i32 cur: 4-byte elements, so no other term sees it)", s, "type");
    }
    {
        site s = p; s.cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 4, 2);
        check_refuse("dims (cur [1024, 4, 2])", s, "shape");
    }
    {
        site s = p; s.w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 512);
        check_refuse("channels (a conv weight of 512 channels)", s, "shape");
    }
    {
        site s = p; s.past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 1024, 1);
        check_refuse("history (2 history columns for n_conv 4)", s, "shape");
    }
    {
        site s = p; s.past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 1024, 3);
        check_refuse("tokens (4 tokens over 3 sequences)", s, "shape");
    }
    {
        site s = d; s.dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 34, 4);
        check_refuse("taps (34 tap rows, not a multiple of n_conv)", s, "shape");
    }
    {
        site s = d; s.dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12, 4);
        check_refuse("heads (12 tap rows: 3 heads do not divide 1024 channels)", s, "shape");
    }
    {
        site s = d; s.dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 3);
        check_refuse("tap-tokens (3 tap columns for 4 tokens)", s, "shape");
    }
    {
        site s = p; s.cur = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1024));
        check_refuse("layout-cur (cur a transposed view: rows not contiguous)", s, "layout");
    }
    {
        site s = p; s.past = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 3));
        check_refuse("layout-history (the history a transposed view)", s, "layout");
    }
    {
        ggml_tensor * bigw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1024);
        site s = p; s.w = ggml_view_2d(ctx, bigw, 4, 1024, bigw->nb[1], 0);
        check_refuse("layout-w (w a strided view)", s, "layout");
    }
    {
        site s = d; s.dyn = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 32));
        check_refuse("layout-taps (the taps a transposed view)", s, "layout");
    }
    {
        site s = d; s.stream = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 4);
        check_refuse("stream-taps (a stream at a dynamic-tap site)", s, "stream");
    }
    {
        site s = q; s.stream = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2304, 4);
        check_refuse("stream-type (an i32 stream: 4-byte elements, so no other term sees it)", s, "stream");
    }
    {
        site s = q; s.stream = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, 3);
        check_refuse("stream-shape (a stream of 3 tokens for 4)", s, "stream");
    }
    {
        site s = q; s.stream = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2304));
        check_refuse("stream-layout (the stream a transposed view)", s, "stream");
    }
    ggml_free(ctx);
}

// ---------------------------------------------------------------- T4-W: the switch and its mode word

static void test_switch() {
    struct row {
        const char * text;
        int          want;
        bool         want_unk;
    };
    // the bool words in any letter case (1: item C3, the dynamic-tap sites); `direct` in any letter case (2: every
    // site in the direct layout); unset is off; every other text is no value (a mode word of another switch
    // included) and reads the unset value, off
    static const row k_rows[] = {
        { nullptr, 0, false },
        { "1", 1, false }, { "on", 1, false }, { "true", 1, false }, { "yes", 1, false },
        { "ON", 1, false }, { "Yes", 1, false },
        { "0", 0, false }, { "off", 0, false }, { "false", 0, false }, { "no", 0, false },
        { "OFF", 0, false },
        { "direct", 2, false }, { "DIRECT", 2, false }, { "Direct", 2, false },
        { "", 0, true }, { "2", 0, true }, { "tail", 0, true }, { "nofold", 0, true },
        { "all-layers", 0, true }, { "f32", 0, true }, { " 1", 0, true }, { "directs", 0, true },
        { "direct ", 0, true }, { "direct-all", 0, true },
    };
    for (const row & r : k_rows) {
        bool unknown = false;
        const char * canon = ggml_inkling_switch_value(GGML_INKLING_SWITCH_DYN_CONV, r.text, &unknown);
        const int  mode = ggml_dyn_conv_mode(canon);
        const bool on   = ggml_dyn_conv_switch(canon);
        char what[320];
        std::snprintf(what, sizeof what,
                      "T4-W DYN_CONV text=%s: expected mode %d %s unknown %s, got canonical %s mode %d %s unknown %s",
                      r.text != nullptr ? r.text : "(unset)", r.want, r.want != 0 ? "on" : "off",
                      r.want_unk ? "true" : "false", canon != nullptr ? canon : "(null)", mode, on ? "on" : "off",
                      unknown ? "true" : "false");
        CHECK(mode == r.want && on == (r.want != 0) && unknown == r.want_unk, what);
    }
    const char * name = ggml_inkling_switch_name(GGML_INKLING_SWITCH_DYN_CONV);
    char what[256];
    std::snprintf(what, sizeof what, "T4-W the sixth slot's name: expected GGML_OPENCL_DYN_CONV, got %s",
                  name != nullptr ? name : "(null)");
    CHECK(name != nullptr && std::strcmp(name, "GGML_OPENCL_DYN_CONV") == 0, what);
}

// ---------------------------------------------------------------- T4-S: the text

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
        std::snprintf(what, sizeof what, "T4-S %s: %s cannot be read (expected %d of %s)", tag, file_name, want, sub);
    } else {
        std::snprintf(what, sizeof what, "T4-S %s: %s occurs %d times in %s, expected %d", tag, sub, n, file_name,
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

// one check: a text (a whole file, or a function's text) keeps its bytes
static void check_bytes(const char * tag, const char * what_text, bool ok, const std::string & text, size_t want_size,
                        uint64_t want_hash) {
    const uint64_t h = ok ? fnv1a64(text) : 0;
    char what[320];
    std::snprintf(what, sizeof what, "T4-S %s: %s is %zu bytes, FNV-1a 64 %016llx; expected %zu bytes, %016llx", tag,
                  what_text, ok ? text.size() : (size_t) 0, (unsigned long long) h, want_size,
                  (unsigned long long) want_hash);
    CHECK(ok && text.size() == want_size && h == want_hash, what);
}

// build_conv_state_store's text: from its definition's first line to the first line that is a lone closing brace
static bool store_function(const std::string & graph, std::string & out) {
    const size_t beg = graph.find("void llm_graph_context::build_conv_state_store(");
    if (beg == std::string::npos) {
        return false;
    }
    const size_t end = graph.find("\n}\n", beg);
    if (end == std::string::npos) {
        return false;
    }
    out = graph.substr(beg, end + 3 - beg);
    return true;
}

static void test_text(const char * inkling_path, const char * opencl_path, const char * cl_path, const char * ssm_path,
                      const char * dyn_path, const char * graph_path) {
    std::string ink, ocl, kcl, ssm, dyn, graph, store;
    const bool ok_ink   = read_file(inkling_path, ink);
    const bool ok_ocl   = read_file(opencl_path, ocl);
    const bool ok_kcl   = read_file(cl_path, kcl);
    const bool ok_ssm   = read_file(ssm_path, ssm);
    const bool ok_dyn   = read_file(dyn_path, dyn);
    const bool ok_graph = read_file(graph_path, graph);
    const bool ok_store = ok_graph && store_function(graph, store);

    // the model (src/models/inkling2.cpp): the switch read once as a mode, the direct rule asked with the stream and
    // once more without it, the op, the store from the small source, the two DOWNGRADE formats of the direct layout,
    // the helper that tells build_layer whether the op took the stream (its definition and its two readers)
    check_count("G1", "inkling2.cpp", ok_ink, ink, "ggml_dyn_conv_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_DYN_CONV))", 1);
    check_count("G2", "inkling2.cpp", ok_ink, ink, "ggml_dyn_conv_direct_refuse(cur, past, weight, dynamic, stream)", 2);
    check_count("G3", "inkling2.cpp", ok_ink, ink, "ggml_dyn_conv_direct(ctx0, cur, past, weight, dynamic, stream, ", 1);
    check_count("G4", "inkling2.cpp", ok_ink, ink, "llm_graph_conv_store_src(ctx0, past, cur, n_seq_tokens, n_seqs, cparams.n_rs_seq)", 1);
    check_count("G5", "inkling2.cpp", ok_ink, ink, "\"DOWNGRADE src=llama op=DYN_CONV_DIRECT %s\\n\"", 1);
    check_count("G6", "inkling2.cpp", ok_ink, ink, "inkling2_dyn_conv_direct_refused(\"path=add reason=stream\");", 1);
    check_count("G7", "inkling2.cpp", ok_ink, ink, "inkling2_dyn_conv_direct_refused(std::string(\"path=concat reason=\") + why);", 1);
    check_count("G8", "inkling2.cpp", ok_ink, ink, "inkling2_conv_took_stream(", 3);
    check_count("G9", "inkling2.cpp", ok_ink, ink, "\"DOWNGRADE src=llama op=DYN_CONV path=chain %s\\n\"", 1);

    // the OpenCL backend: the mode's one reader, the direct layout's six refusals of supports_op, the rule's call,
    // the build's test-option hook and its WARN, the three kernels, the dispatch on the layout word
    check_count("O1", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_dyn_conv_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_DYN_CONV))", 1);
    check_count("O2", "ggml-opencl.cpp", ok_ocl, ocl, "getenv(\"GGML_OPENCL_DYN_CONV\")", 0);
    check_count("O3", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV_DIRECT path=cpu reason=switch-off\");", 1);
    check_count("O4", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV_DIRECT path=cpu reason=not-intel\");", 1);
    check_count("O5", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV_DIRECT path=cpu reason=%s\", why);", 1);
    check_count("O6", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV_DIRECT path=cpu reason=n-conv\");", 1);
    check_count("O7", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV_DIRECT path=cpu reason=dst-layout\");", 1);
    check_count("O8", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=DYN_CONV_DIRECT path=cpu reason=not-built\");", 1);
    check_count("O9", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_dyn_conv_direct_refuse(op->src[0], op->src[3], op->src[1], op->src[2], op->src[4])", 1);
    check_count("O10", "ggml-opencl.cpp", ok_ocl, ocl, "getenv(\"GGML_OPENCL_CONV_DIRECT_OPTS\")", 1);
    check_count("O11", "ggml-opencl.cpp", ok_ocl, ocl,
                "\"ggml_opencl: GGML_OPENCL_CONV_DIRECT_OPTS=%s: the conv direct program is built with test options\\n\"", 1);
    check_count("O12", "ggml-opencl.cpp", ok_ocl, ocl, "\"kernel_conv_direct_f32_4\"", 1);
    check_count("O13", "ggml-opencl.cpp", ok_ocl, ocl, "\"kernel_conv_direct_taps_f32_4\"", 1);
    check_count("O14", "ggml-opencl.cpp", ok_ocl, ocl, "\"kernel_conv_direct_stream_f32_4\"", 1);
    check_count("O15", "ggml-opencl.cpp", ok_ocl, ocl, "GGML_DYN_CONV_LAYOUT_DIRECT", 2);
    check_count("O16", "ggml-opencl.cpp", ok_ocl, ocl, "case GGML_OP_DYN_CONV:", 2);

    // the kernels (kernels/conv_direct.cl, their own program): the input read where it lies, the conv's sum as the
    // plain conv kernel forms it, the four lag terms in lag order (dyn_conv.cl's lines), the residual, the scale's
    // one mad with the run-time bias, the stream's one add, every operand through the run-time opaque 0, the three
    // kernels and the build-break hook. A red arm of 0296 must not repeat a line.
    static const char * k_lines[9] = {
        "float sumf = as_float(opaque);",
        "sumf += dot(xs, c[0]);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.w * tp.s0) ^ opaque);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.z * tp.s1) ^ opaque);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.y * tp.s2) ^ opaque);",
        "o = as_float(as_uint(o) ^ opaque) + as_float(as_uint(xs.x * tp.s3) ^ opaque);",
        "const float r = xs.w + as_float(as_uint(o) ^ opaque);",
        "float y = as_float(as_uint(r) ^ opaque) * scale + bias;",
        "y = as_float(as_uint(y) ^ opaque) + sv;",
    };
    check_count("K1", "conv_direct.cl", ok_kcl, kcl,
                "return t + i >= 3 ? *(global const float *) (cur + (t + i - 3)*nb01) : *(global const float *) (past + (t + i)*sizeof(float));", 1);
    for (int i = 0; i < 9; ++i) {
        char tag[8];
        std::snprintf(tag, sizeof tag, "K%d", i + 2);
        check_count(tag, "conv_direct.cl", ok_kcl, kcl, k_lines[i], 1);
    }
    {
        bool ordered = ok_kcl;
        size_t prev = 0;
        for (int i = 0; i < 9 && ordered; ++i) {
            const size_t pos = kcl.find(k_lines[i]);
            ordered = pos != std::string::npos && (i == 0 || pos > prev);
            prev = pos;
        }
        CHECK(ordered, "T4-S K11: conv_direct.cl does not carry the sum, the lag 0, 1, 2, 3 lines, the residual, the "
                       "scale and the stream in this order");
    }
    check_count("K12", "conv_direct.cl", ok_kcl, kcl, "kernel void kernel_conv_direct_f32_4(", 1);
    check_count("K13", "conv_direct.cl", ok_kcl, kcl, "kernel void kernel_conv_direct_taps_f32_4(", 1);
    check_count("K14", "conv_direct.cl", ok_kcl, kcl, "kernel void kernel_conv_direct_stream_f32_4(", 1);
    check_count("K15", "conv_direct.cl", ok_kcl, kcl, "conv_direct(CONV_DIRECT_PASS, 0, 0);", 1);
    check_count("K16", "conv_direct.cl", ok_kcl, kcl, "conv_direct(CONV_DIRECT_PASS, 1, 0);", 1);
    check_count("K17", "conv_direct.cl", ok_kcl, kcl, "conv_direct(CONV_DIRECT_PASS, 0, 1);", 1);
    check_count("K18", "conv_direct.cl", ok_kcl, kcl, "defined(CONV_DIRECT_BREAK)", 1);

    // the card-proven sources keep their bytes: the conv programs (plain, item C, the tail), item C3's program, and
    // the shared conv state store, which 0296 hands a smaller source without changing
    check_bytes("C1", "ssm_conv.cl", ok_ssm, ssm, 8356, 0x26d348f52bf5aeb1ull);
    check_bytes("C2", "dyn_conv.cl", ok_dyn, dyn, 4484, 0x8365148eb37718a7ull);
    check_bytes("C3", "llama-graph.cpp's build_conv_state_store", ok_store, store, 3176, 0x6d45d7af4e3137aaull);
}

// ---------------------------------------------------------------- T4-P: controls

static void test_controls() {
    {
        char what[256];
        std::snprintf(what, sizeof what,
                      "T4-P P1: GGML_OP_DYN_CONV %d, GGML_OP_COUNT %d: expected DYN_CONV to keep its id 104 (0362 "
                      "appends CONV_STATE_STORE after it: 109 ops)", (int) GGML_OP_DYN_CONV, (int) GGML_OP_COUNT);
        // 74e7f44: upstream's GGML_OP_SLEEP and GGML_OP_SIGMOID_BACK keep their ids; 0467 appends QKV_FUSE after them
        CHECK(GGML_OP_DYN_CONV == 104 && GGML_OP_CONV_STATE_STORE == GGML_OP_DYN_CONV + 1 &&
              GGML_OP_SLEEP == GGML_OP_CONV_STATE_STORE + 1 && GGML_OP_COUNT == 109, what);
    }
    ggml_context * ctx = new_ctx();
    struct kind_row {
        int     kind;
        int64_t S;
        int32_t H;
        float   scale;
    };
    // the four kinds at T 4, the plain one with two sequences too; the scale the chain's 1/sqrt((taps ? 2 : 1)*4 + 1)
    const kind_row k_rows[4] = {
        { KIND_PLAIN, 1, 0, 1.0f/sqrtf(5.0f) }, { KIND_TAPS, 1, 8, 1.0f/3.0f }, { KIND_STREAM, 1, 0, 1.0f/sqrtf(5.0f) },
        { KIND_PLAIN, 2, 0, 1.0f/sqrtf(5.0f) },
    };
    for (int i = 0; i < 4; ++i) {
        const kind_row & k = k_rows[i];
        const site st = build_site(ctx, k.kind, 4, k.S, 4);
        ggml_tensor * y = ggml_dyn_conv_direct(ctx, st.cur, st.past, st.w, st.dyn, st.stream, k.scale);
        float p0 = 0.0f, p1 = 1.0f;
        int32_t p2 = -1, p3 = -1;
        std::memcpy(&p0, (const char *) y->op_params + 0*sizeof(int32_t), sizeof p0);
        std::memcpy(&p1, (const char *) y->op_params + 1*sizeof(int32_t), sizeof p1);
        std::memcpy(&p2, (const char *) y->op_params + 2*sizeof(int32_t), sizeof p2);
        std::memcpy(&p3, (const char *) y->op_params + 3*sizeof(int32_t), sizeof p3);
        const int64_t C = st.cur->ne[0];
        const bool ok = y->op == GGML_OP_DYN_CONV && y->type == GGML_TYPE_F32 && y->ne[0] == C &&
                        y->ne[1] == 4*k.S && y->ne[2] == 1 && y->ne[3] == 1 && ggml_is_contiguous(y) &&
                        y->src[0] == st.cur && y->src[1] == st.w && y->src[2] == st.dyn && y->src[3] == st.past &&
                        y->src[4] == st.stream && y->src[5] == nullptr &&
                        std::memcmp(&p0, &k.scale, sizeof p0) == 0 && std::signbit(p1) == 0 && p1 == 0.0f &&
                        p2 == k.H && p3 == GGML_DYN_CONV_LAYOUT_DIRECT;
        char what[400];
        std::snprintf(what, sizeof what,
                      "T4-P P%d: ggml_dyn_conv_direct %s at T 4, S %lld: expected op DYN_CONV, f32 [%lld, %lld] "
                      "contiguous, src cur, w, taps, history, stream, op_params scale, +0, %d, layout 1; got op %s ne "
                      "[%lld, %lld, %lld, %lld], params %g %g %d %d", i + 2, k_kind_name[k.kind], (long long) k.S,
                      (long long) C, (long long) (4*k.S), (int) k.H, ggml_op_name(y->op), (long long) y->ne[0],
                      (long long) y->ne[1], (long long) y->ne[2], (long long) y->ne[3], (double) p0, (double) p1,
                      (int) p2, (int) p3);
        CHECK(ok, what);
    }
    {
        // item C3's constructor keeps the x layout: word 3 reads 0
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 7, 1024, 1);
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1024);
        ggml_tensor * dyn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 4);
        ggml_tensor * y   = ggml_dyn_conv(ctx, x, w, dyn, 1.0f/3.0f);
        int32_t p3 = -1;
        std::memcpy(&p3, (const char *) y->op_params + 3*sizeof(int32_t), sizeof p3);
        char what[256];
        std::snprintf(what, sizeof what, "T4-P P6: ggml_dyn_conv (item C3) writes layout word %d, expected %d (x)",
                      (int) p3, GGML_DYN_CONV_LAYOUT_X);
        CHECK(p3 == GGML_DYN_CONV_LAYOUT_X && y->src[3] == nullptr, what);
    }
    ggml_free(ctx);
}

int main() {
    test_rule_served();
    test_rule_accepts();
    test_rule_refusals();
    test_switch();
#if defined(GGML_CONV_DIRECT_INKLING_PATH) && defined(GGML_CONV_DIRECT_OPENCL_PATH) && \
    defined(GGML_CONV_DIRECT_CL_PATH) && defined(GGML_CONV_DIRECT_SSM_CL_PATH) && \
    defined(GGML_CONV_DIRECT_DYN_CL_PATH) && defined(GGML_CONV_DIRECT_GRAPH_PATH)
    test_text(GGML_CONV_DIRECT_INKLING_PATH, GGML_CONV_DIRECT_OPENCL_PATH, GGML_CONV_DIRECT_CL_PATH,
              GGML_CONV_DIRECT_SSM_CL_PATH, GGML_CONV_DIRECT_DYN_CL_PATH, GGML_CONV_DIRECT_GRAPH_PATH);
#else
    CHECK(false, "T4-S: the six source paths are not defined (the CMake entry sets them)");
#endif
    test_controls();

    std::printf("conv-direct rule: %d checks, %d failed\n", g_checks, g_bad);
    return g_bad != 0;
}
