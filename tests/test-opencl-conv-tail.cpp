// 0282: device-free tests for the conv tail behind item C's fused {SSM_CONV, [RESHAPE], ADD}: the switch's mode
// word (T2-W), the tail rule on product-built graphs (T2-G) and the dispatch's and the kernel's text (T2-S). No
// GPU, no OpenCL runtime: the CPU never runs the OpenCL dispatch, so T2-W and T2-G test the rule a dispatch would
// call and T2-S reads the dispatch's text. That the tail is reached and the fused store is bit-exact is the card
// case (0283's SSM_CONV_TAIL_TWIN in test-backend-ops, with its TAKEN line); nothing here proves a launch or a bit.
//
// The rule is the brief's: behind a C match (GGML_CL_CONV_ADD_FUSE), nodes[i_add+1] a SCALE of the ADD (the
// four-node form) and, if nodes[i_add+2] is an ADD of that SCALE and a same-shape contiguous f32 stream (either
// operand order), the five-node form. Longest first; a refused stage returns the shorter form and names the stage
// and the rule that refused it. The switch is the existing GGML_OPENCL_FUSE_CONV_ADD read through patch 0274's one
// text rule as a fifth slot, GGML_INKLING_SWITCH_FUSE_CONV_ADD, with the mode word `tail`: the off words are off,
// an on word is item C exactly as card-proven (1), `tail` is item C plus the tail (2), and since 0288 unset and any
// other text (no value, after 0274's one WARN) are the tail too (2). The switch's reader in the dispatch hands
// ggml_cl_conv_add_wanted the helper's canonical text; the C test's T-S5 pins that call site.
//
// T2-W: the switch table through the two functions the dispatch's reader calls (a PATH test: the reader is
// `ggml_cl_conv_add_wanted(ggml_inkling_switch_env(GGML_INKLING_SWITCH_FUSE_CONV_ADD))`, and
// ggml_inkling_switch_env is getenv plus ggml_inkling_switch_value). Every text of the table is one check on the
// canonical text, the unknown flag and the wanted mode together; one control row pins that the mode 1 is item C
// exactly and never the tail. Run A (0282's stubs): exactly the three `tail` rows fail, because the mode table
// row is 0283's; the control row is green (the stub reads "1" as 1, the tail as 0, so it tells them apart).
// Mutations (0283's run C): dropping the mode table row
// (INKLING_SWPARSE_RED=57) reds the same three; ggml_cl_conv_add_wanted returning 1 for `tail`
// (GGML_CL_CONV_ADD_RED=21) reds the same three.
// 0288 (the default): unset and every text that is no value expect 2. Run A of 0288 (the product before its
// change, where they read 0): exactly those seven rows fail; the on-word rows and the control row stay green.
// Mutations (0288's run C): ggml_cl_conv_add_wanted reading unset as 0 (GGML_CL_CONV_ADD_RED=23) reds the same
// seven; reading "1" as 2 (GGML_CL_CONV_ADD_RED=24) reds the five on-word rows and the control row.
//
// T2-G: the tail rule on product-built graphs. No export shows the tail's node order, so these graphs are derived
// from src/models/inkling2.cpp:303-336 and :659/:697, not from an export; the shapes are the served trace's.
// `i` is the conv's node index; every check compares all six fields of ggml_cl_conv_tail_plan at once, pointers by
// identity, strings by strcmp. Each check's condition also asserts the node order the case assumes, so a builder
// that does not give that order fails instead of being silently read. Run A: all 32 fail (0282's stub), because
// ggml_cl_conv_tail_match answers { -1, -1, -1, null, "stub", "stub" }. The mutations (0283's run C, an exact edit):
// dropping one term of the rule reds exactly the variants that term owns, numbered in the brief.
// The scale stage's `type`, `shape` and `layout` are defensive: ggml_scale makes a fresh contiguous f32 tensor of
// its source's shape, so no product-built graph reaches them; no case for them here, by the brief.
// Round 1 adds the attention-post site: the four-node form with the SCALE's result read twice (8 sites of the
// served trace). DESIGN 1.8.6-C2's dispatch passes `out = nodes[tail.i_scale]` to the fused launch, so the fused
// store writes exactly the buffer the second consumer reads and the tail is taken; the rule has no
// `scale-shared` refusal, and the `uses` term of the add2 stage does not apply where there is no add2. The case
// pins that decision: expected form SCALE, silent, with the SCALE's use count 2 asserted in the same condition.
//
// T2-S: the dispatch's and the kernel's text only, from GGML_OPENCL_SRC_PATH and GGML_OPENCL_CONV_CL_PATH: the
// rule is called once, the two DOWNGRADE format strings and the two TAKEN format strings occur once, the name's
// getenv is gone from the dispatch, the two ftrace lines sit between the pattern's can_fuse and the conv+silu
// precedent, the tail program's build options and kernel names occur once, and the kernel file carries the two
// stage expressions twice each. A source check proves the code names the rule; it does not prove the launch.
// Run A: all 7 fail. Mutation (0283's run C): the two tail ggml_cl_ftrace_fused lines deleted -> T2-S5 fails and
// the python cell of the declared fusions fails.
// 0288 adds T2-S8: `backend_ctx->fuse_conv_add == 2` occurs exactly twice in the dispatch (the tail program's build
// and the tail's resolve), so an on word, mode 1, never builds or takes the tail now that unset is the tail. Green
// at 0288's run A (a control); 0288's run C turns it red by an exact edit of those two conditions.
#include "ggml-opencl-conv-add.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

static int g_checks = 0;
static int g_bad    = 0;

// every check counts; a failure prints exactly one line
#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { std::printf("FAIL: conv-tail %s\n", what); ++g_bad; } } while (0)

// ---------------------------------------------------------------- T2-W: the switch

static void test_switch_words() {
    struct sw {
        const char * text;
        int          want;
        bool         want_unk;
    };
    // the brief's table: every on word is 1, every off word 0, `tail` in any case is 2, unset is 2 (0288), and any
    // other text is no value (NULL, unknown) and 2 (0288: the unset value)
    static const sw k_cases[] = {
        { nullptr, 2, false },
        { "1", 1, false }, { "on", 1, false }, { "ON", 1, false }, { "true", 1, false }, { "Yes", 1, false },
        { "0", 0, false }, { "off", 0, false }, { "False", 0, false }, { "no", 0, false },
        { "tail", 2, false }, { "TAIL", 2, false }, { "Tail", 2, false },
        { "", 2, true }, { "2", 2, true }, { "11", 2, true }, { "tails", 2, true }, { "nofold", 2, true },
        { "f32", 2, true },
    };
    for (const sw & c : k_cases) {
        bool unknown = false;
        const char * canon = ggml_inkling_switch_value(GGML_INKLING_SWITCH_FUSE_CONV_ADD, c.text, &unknown);
        const int got = ggml_cl_conv_add_wanted(canon);
        char what[320];
        std::snprintf(what, sizeof what,
                      "T2-W FUSE_CONV_ADD text=%s: expected wanted %d unknown %s, got canonical %s wanted %d unknown %s",
                      c.text != nullptr ? c.text : "(unset)", c.want, c.want_unk ? "true" : "false",
                      canon != nullptr ? canon : "(null)", got, unknown ? "true" : "false");
        CHECK(got == c.want && unknown == c.want_unk, what);
    }
}

static void test_switch_other() {
    // `tail` is this switch's own mode word and no value of the other four
    static const enum ggml_inkling_switch k_other[] = {
        GGML_INKLING_SWITCH_DEPTH_MIX, GGML_INKLING_SWITCH_LOOP_CONTROL,
        GGML_INKLING_SWITCH_FA_PORT, GGML_INKLING_SWITCH_FA_PORT_SPLIT,
    };
    for (const enum ggml_inkling_switch sw : k_other) {
        bool unknown = false;
        const char * canon = ggml_inkling_switch_value(sw, "tail", &unknown);
        char what[256];
        std::snprintf(what, sizeof what, "T2-W %s text=tail: expected canonical (null) unknown true, got %s unknown %s",
                      ggml_inkling_switch_name(sw), canon != nullptr ? canon : "(null)", unknown ? "true" : "false");
        CHECK(canon == nullptr && unknown, what);
    }
    // a control, green at run A: the fifth slot's name is the variable the dispatch reads
    const char * name = ggml_inkling_switch_name(GGML_INKLING_SWITCH_FUSE_CONV_ADD);
    char what[256];
    std::snprintf(what, sizeof what, "T2-W the fifth slot's name: expected GGML_OPENCL_FUSE_CONV_ADD, got %s",
                  name != nullptr ? name : "(null)");
    CHECK(std::strcmp(name, "GGML_OPENCL_FUSE_CONV_ADD") == 0, what);
    // a control row, green at run A: the mode 1 is item C exactly and never the tail; the tail path is mode 2
    // and only `tail` is 2 (the table above). The stub reads "1" as 1 and the tail as 0, so it tells them apart.
    {
        bool unknown = false;
        const int w1 = ggml_cl_conv_add_wanted(
            ggml_inkling_switch_value(GGML_INKLING_SWITCH_FUSE_CONV_ADD, "1", &unknown));
        char what[256];
        std::snprintf(what, sizeof what,
                      "T2-W control mode 1: expected wanted 1 (item C exactly, never the tail), got %d", w1);
        CHECK(w1 == 1 && !unknown, what);
    }
}

// ---------------------------------------------------------------- T2-G: the tail rule

// one product-built graph: the leaves, the conv, the reshape of it, the ADD of cur and the reshape, the SCALE
// behind the ADD, and the tail the case puts behind the SCALE
struct tail_chain {
    ggml_context * ctx      = nullptr;
    ggml_cgraph  * gf       = nullptr;
    ggml_tensor  * cur      = nullptr;
    ggml_tensor  * past     = nullptr;
    ggml_tensor  * w        = nullptr;
    ggml_tensor  * x        = nullptr;
    ggml_tensor  * conv     = nullptr;
    ggml_tensor  * reshaped = nullptr;
    ggml_tensor  * a        = nullptr;   // the ADD of cur and the reshape
    ggml_tensor  * res      = nullptr;   // the SCALE of a
    ggml_tensor  * st       = nullptr;   // the second ADD's stream, form 5
    int            i_conv   = -1;
};

static ggml_context * new_ctx() {
    ggml_init_params p = {
        /* .mem_size   = */ ggml_tensor_overhead() * 256 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_init(p);
}

static int find_node(const ggml_cgraph * gf, const ggml_tensor * t) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

// the leaves and the conv chain of convolve (src/models/inkling2.cpp:303-335, reshaped per :315 and the no-tap
// path): cur [C, T*S], the past view [n_conv-1, C, S] taken as a leaf, w [n_conv, C], the concat of past and the
// transposed 3-D reshape of cur, the ssm_conv, its 2-D reshape, the add of cur and the reshape, the scale
// 1/sqrt(n_conv + 1)
static void build_base(tail_chain & c, int64_t C, int64_t T, int64_t S, int64_t n_conv) {
    c.ctx      = new_ctx();
    c.cur      = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T * S);
    c.past     = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, n_conv - 1, C, S);   // :307's view, taken as a leaf
    c.w        = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, n_conv, C);
    c.x        = ggml_concat(c.ctx, c.past, ggml_transpose(c.ctx, ggml_reshape_3d(c.ctx, c.cur, C, T, S)), 0);
    c.conv     = ggml_ssm_conv(c.ctx, c.x, c.w);
    c.reshaped = ggml_reshape_2d(c.ctx, c.conv, C, T * S);
    c.a        = ggml_add(c.ctx, c.cur, c.reshaped);
    c.res      = ggml_scale(c.ctx, c.a, 1.0f / sqrtf((float) n_conv + 1.0f));
}

// the graph whose output is `out`, and the conv's index in it
static void finish(tail_chain & c, ggml_tensor * out) {
    c.gf     = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, out);
    c.i_conv = find_node(c.gf, c.conv);
}

struct expect_tail {
    int                form;
    int                i_scale;    // relative to the conv's index
    int                i_add2;     // relative to the conv's index
    const ggml_tensor * stream;    // identity
    const char *       stage;
    const char *       reason;
    enum ggml_op       node3;      // the op the graph must have at nodes[i+3]
    enum ggml_op       node4;      // the op it must have at nodes[i+4]; GGML_OP_NONE: not used
    bool               base_refuse;// C's match must refuse (a two-stream graph)
    int                scale_uses = 0; // the SCALE's use count to assert too; 0: not asserted
};

static bool text_eq(const char * a, const char * b) {
    if (a == nullptr || b == nullptr) {
        return a == b;
    }
    return std::strcmp(a, b) == 0;
}

static bool plan_eq(const ggml_cl_conv_tail_plan & p, const expect_tail & e, int i) {
    return p.form == e.form && p.i_scale == (e.i_scale < 0 ? -1 : i + e.i_scale) &&
           p.i_add2 == (e.i_add2 < 0 ? -1 : i + e.i_add2) && p.stream == e.stream &&
           text_eq(p.stage, e.stage) && text_eq(p.reason, e.reason);
}

static void describe(const ggml_cl_conv_tail_plan & p, char * buf, size_t n) {
    std::snprintf(buf, n, "form=%d i_scale=%d i_add2=%d stream=%s stage=%s reason=%s",
                  p.form, p.i_scale, p.i_add2,
                  p.stream != nullptr ? "<ptr>" : "null",
                  p.stage != nullptr ? p.stage : "null",
                  p.reason != nullptr ? p.reason : "null");
}

// ONE check a graph: the node order the case assumes and all six fields of the plan at once
static void check_tail(const char * label, tail_chain & c, const expect_tail & e) {
    char what[640];
    const int i = c.i_conv;
    bool ok = i >= 0 && c.gf->n_nodes > i + 3 && c.gf->nodes[i + 3]->op == e.node3;
    if (ok && e.node4 != GGML_OP_NONE) {
        ok = c.gf->n_nodes > i + 4 && c.gf->nodes[i + 4]->op == e.node4;
    }
    const bool order = ok;
    ggml_cl_conv_add_plan base = { GGML_CL_CONV_ADD_NONE, -1, -1, nullptr, nullptr };
    ggml_cl_conv_tail_plan p   = { -1, -1, -1, nullptr, nullptr, nullptr };
    if (ok) {
        base = ggml_cl_conv_add_match(c.gf, i);
        p    = ggml_cl_conv_tail_match(c.gf, &base);
        ok   = base.verdict == (e.base_refuse ? GGML_CL_CONV_ADD_REFUSE : GGML_CL_CONV_ADD_FUSE);
        if (ok && e.scale_uses > 0) {
            ok = ggml_node_get_use_count(c.gf, i + 3) == e.scale_uses;   // the case's premise
        }
        ok = ok && plan_eq(p, e, i);
    }
    char got[256], want[256];
    describe(p, got, sizeof got);
    std::snprintf(want, sizeof want, "form=%d i_scale=%d i_add2=%d stream=%s stage=%s reason=%s",
                  e.form, e.i_scale < 0 ? -1 : i + e.i_scale, e.i_add2 < 0 ? -1 : i + e.i_add2,
                  e.stream != nullptr ? "<ptr>" : "null",
                  e.stage != nullptr ? e.stage : "null", e.reason != nullptr ? e.reason : "null");
    std::snprintf(what, sizeof what, "%s: expected %s base=%s%s, got %s base=%s%s", label, want,
                  e.base_refuse ? "REFUSE" : "FUSE", e.scale_uses > 0 ? " scale-uses asserted" : "", got,
                  base.verdict == GGML_CL_CONV_ADD_REFUSE ? "REFUSE" :
                  base.verdict == GGML_CL_CONV_ADD_FUSE ? "FUSE" : "NONE",
                  order ? "" : " (the graph does not have the node order the case assumes)");
    CHECK(ok, what);
}

// the four-node form: a RESHAPE of the SCALE's result, then the norm, exactly the trace's K/V site (the
// reshape to [128, C/128, T], here T*S columns, which is the same at S = 1). No node of the tail between the
// SCALE and this reshape, so the SCALE is the last node of the fused form.
static ggml_tensor * form4_out(tail_chain & c, int64_t C, int64_t T, int64_t S) {
    return ggml_rms_norm(c.ctx, ggml_reshape_3d(c.ctx, c.res, 128, C / 128, T * S), 1e-6f);
}

static void test_tail_production() {
    // the trace's shapes at one stream: C in {1024, 2304}, T in {1, 4, 524, 1024}, taps 4
    for (int64_t C : {1024, 2304}) {
        for (int64_t T : {1, 4, 524, 1024}) {
            {
                tail_chain c;
                build_base(c, C, T, 1, 4);
                finish(c, form4_out(c, C, T, 1));
                const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, nullptr, nullptr,
                                        GGML_OP_SCALE, GGML_OP_NONE, false };
                char label[128];
                std::snprintf(label, sizeof label, "T2-G form 4 C=%d T=%d S=1 (the norm behind the reshape)", (int) C, (int) T);
                check_tail(label, c, e);
                ggml_free(c.ctx);
            }
            {
                tail_chain c;
                build_base(c, C, T, 1, 4);
                c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
                finish(c, ggml_add(c.ctx, c.st, c.res));
                const expect_tail e = { GGML_CL_CONV_TAIL_SCALE_ADD, 3, 4, c.st, nullptr, nullptr,
                                        GGML_OP_SCALE, GGML_OP_ADD, false };
                char label[128];
                std::snprintf(label, sizeof label, "T2-G form 5 C=%d T=%d S=1 (the stream added to the scale)", (int) C, (int) T);
                check_tail(label, c, e);
                ggml_free(c.ctx);
            }
        }
    }
}

static void test_tail_two_streams() {
    // two streams: C's match refuses `n-seqs` and the tail rule returns NONE; the chain serves
    {
        tail_chain c;
        build_base(c, 1024, 4, 2, 4);
        finish(c, form4_out(c, 1024, 4, 2));
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, nullptr, nullptr,
                                GGML_OP_SCALE, GGML_OP_NONE, true };
        check_tail("T2-G two streams C=1024 T=4 S=2 (form 4)", c, e);
        ggml_free(c.ctx);
    }
    {
        tail_chain c;
        build_base(c, 2304, 4, 2, 4);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 2304, 4 * 2);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, nullptr, nullptr,
                                GGML_OP_SCALE, GGML_OP_ADD, true };
        check_tail("T2-G two streams C=2304 T=4 S=2 (form 5)", c, e);
        ggml_free(c.ctx);
    }
}

static void test_tail_variants() {
    const int64_t C = 2304, T = 1024, S = 1, n_conv = 4;

    // 1. swap: the ADD2 reads the SCALE first and the stream second
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.res, c.st));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE_ADD, 3, 4, c.st, nullptr, nullptr,
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G swap C=2304 T=1024 S=1 (add(res, st))", c, e);
        ggml_free(c.ctx);
    }
    // 2. no-scale: the ADD2 reads the ADD's result, no SCALE behind it
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.st, c.a));
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, nullptr, nullptr,
                                GGML_OP_ADD, GGML_OP_NONE, false };
        check_tail("T2-G no-scale C=2304 T=1024 S=1 (add(st, a))", c, e);
        ggml_free(c.ctx);
    }
    // 3. add-uses: the ADD's result read twice (the scale and a square)
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        ggml_build_forward_expand(c.gf, ggml_sqr(c.ctx, c.a));
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, "SSM_CONV_ADD_SCALE", "uses",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G add-uses C=2304 T=1024 S=1 (the ADD read beside the scale)", c, e);
        ggml_free(c.ctx);
    }
    // 4. add-output: the ADD's result is a graph output the caller keeps
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        ggml_set_output(c.a);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, "SSM_CONV_ADD_SCALE", "uses",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G add-output C=2304 T=1024 S=1 (the ADD marked output)", c, e);
        ggml_free(c.ctx);
    }
    // 5. act: a UNARY reads the SCALE's result where the ADD2 would sit
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        finish(c, ggml_silu(c.ctx, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, "SSM_CONV_ADD_SCALE", "act",
                                GGML_OP_SCALE, GGML_OP_UNARY, false };
        check_tail("T2-G act C=2304 T=1024 S=1 (silu behind the scale)", c, e);
        ggml_free(c.ctx);
    }
    // 6. scale-compute: the SCALE's COMPUTE flag cleared
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        c.gf->nodes[c.i_conv + 3]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        const expect_tail e = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, nullptr, nullptr,
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G scale-compute C=2304 T=1024 S=1 (the SCALE not computed)", c, e);
        ggml_free(c.ctx);
    }
    // 7. scale-uses: the SCALE's result read twice (the ADD2 and a square)
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        ggml_build_forward_expand(c.gf, ggml_sqr(c.ctx, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, "SSM_CONV_ADD_SCALE_ADD", "uses",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G scale-uses C=2304 T=1024 S=1 (the SCALE read beside the ADD2)", c, e);
        ggml_free(c.ctx);
    }
    // 8. scale-output: the SCALE's result is a graph output the caller keeps
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        ggml_set_output(c.res);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, "SSM_CONV_ADD_SCALE_ADD", "uses",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G scale-output C=2304 T=1024 S=1 (the SCALE marked output)", c, e);
        ggml_free(c.ctx);
    }
    // 9. stream-shape: a 1-D stream (a broadcast bias, not a stream)
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        ggml_tensor * b = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, C);
        finish(c, ggml_add(c.ctx, c.res, b));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, "SSM_CONV_ADD_SCALE_ADD", "shape",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G stream-shape C=2304 T=1024 S=1 (a [C] stream)", c, e);
        ggml_free(c.ctx);
    }
    // 10. stream-layout: a strided 2-D view as the stream
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        ggml_tensor * big = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C + 64, T);
        ggml_tensor * sv  = ggml_view_2d(c.ctx, big, C, T, big->nb[1], 0);
        finish(c, ggml_add(c.ctx, sv, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, "SSM_CONV_ADD_SCALE_ADD", "layout",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G stream-layout C=2304 T=1024 S=1 (a strided stream view)", c, e);
        ggml_free(c.ctx);
    }
    // 11. stream-type: an F16 stream
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        ggml_tensor * st16 = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F16, C, T);
        finish(c, ggml_add(c.ctx, st16, c.res));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, "SSM_CONV_ADD_SCALE_ADD", "type",
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G stream-type C=2304 T=1024 S=1 (an F16 stream)", c, e);
        ggml_free(c.ctx);
    }
    // 12. add2-compute: the ADD2's COMPUTE flag cleared
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.st, c.res));
        c.gf->nodes[c.i_conv + 4]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, nullptr, nullptr,
                                GGML_OP_SCALE, GGML_OP_ADD, false };
        check_tail("T2-G add2-compute C=2304 T=1024 S=1 (the ADD2 not computed)", c, e);
        ggml_free(c.ctx);
    }
    // 13. add2-not-adjacent: a SQR of the stream lands between the SCALE and the ADD2
    {
        tail_chain c;
        build_base(c, C, T, S, n_conv);
        c.st = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, C, T);
        finish(c, ggml_add(c.ctx, c.res, ggml_sqr(c.ctx, c.st)));
        const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, nullptr, nullptr,
                                GGML_OP_SCALE, GGML_OP_SQR, false };
        check_tail("T2-G add2-not-adjacent C=2304 T=1024 S=1 (a square between)", c, e);
        ggml_free(c.ctx);
    }
}

// the attention-post site: the four-node form with the SCALE's result read twice
static void test_tail_scale_shared() {
    // 8 sites of the served trace read the SCALE's result twice (the reshape into the depth mix and a second
    // consumer). DESIGN 1.8.6-C2's dispatch passes `out = nodes[tail.i_scale]` to the fused launch, so the fused
    // store writes exactly the buffer the second consumer reads and the tail is taken; the rule's `uses` term
    // belongs to the add2 stage, which does not exist here. The case pins that: form SCALE, silent, with the
    // SCALE's use count 2 asserted in the same condition.
    tail_chain c;
    build_base(c, 2304, 1024, 1, 4);
    finish(c, form4_out(c, 2304, 1024, 1));
    ggml_build_forward_expand(c.gf, ggml_sqr(c.ctx, c.res));
    const expect_tail e = { GGML_CL_CONV_TAIL_SCALE, 3, -1, nullptr, nullptr, nullptr,
                            GGML_OP_SCALE, GGML_OP_RESHAPE, false, 2 };
    check_tail("T2-G scale-shared C=2304 T=1024 S=1 (the SCALE's result read twice, form 4)", c, e);
    ggml_free(c.ctx);
}

// ---------------------------------------------------------------- T2-S: the dispatch's and the kernel's text

static int count_sub(const std::string & src, const char * sub) {
    const std::string s(sub);
    int n = 0;
    for (size_t p = src.find(s); p != std::string::npos; p = src.find(s, p + s.size())) {
        n++;
    }
    return n;
}

static void test_dispatch_text(const char * opencl_src, const char * conv_cl) {
    std::ifstream fo(opencl_src);
    std::string cpp((std::istreambuf_iterator<char>(fo)), std::istreambuf_iterator<char>());
    std::ifstream fc(conv_cl);
    std::string cl((std::istreambuf_iterator<char>(fc)), std::istreambuf_iterator<char>());

    {
        const int n = count_sub(cpp, "ggml_cl_conv_tail_match(");
        char what[256];
        std::snprintf(what, sizeof what, "T2-S1: ggml_cl_conv_tail_match( occurs %d times, expected one", n);
        CHECK(n == 1, what);
    }
    {
        const int n1 = count_sub(cpp, "ggml_cl_downgrade(\"op=SSM_CONV_ADD_SCALE path=conv-add reason=%s\"");
        const int n2 = count_sub(cpp, "ggml_cl_downgrade(\"op=SSM_CONV_ADD_SCALE_ADD path=conv-add-scale reason=%s\"");
        char what[320];
        std::snprintf(what, sizeof what,
                      "T2-S2: the two DOWNGRADE format strings occur %d and %d times, expected one each", n1, n2);
        CHECK(n1 == 1 && n2 == 1, what);
    }
    {
        const int n1 = count_sub(cpp, "\"TAKEN src=opencl op=SSM_CONV_ADD_SCALE path=fused inplace=%s\\n\"");
        const int n2 = count_sub(cpp, "\"TAKEN src=opencl op=SSM_CONV_ADD_SCALE_ADD path=fused inplace=%s\\n\"");
        char what[320];
        std::snprintf(what, sizeof what,
                      "T2-S3: the two TAKEN format strings occur %d and %d times, expected one each", n1, n2);
        CHECK(n1 == 1 && n2 == 1, what);
    }
    {
        const int n = count_sub(cpp, "getenv(\"GGML_OPENCL_FUSE_CONV_ADD\")");
        char what[256];
        std::snprintf(what, sizeof what,
                      "T2-S4: getenv(\"GGML_OPENCL_FUSE_CONV_ADD\") occurs %d times in the dispatch, expected none "
                      "(the name lives in ggml.c's helper)", n);
        CHECK(n == 0, what);
    }
    {
        const size_t a = cpp.find("ggml_opencl_can_fuse(backend_ctx, cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD })");
        const size_t b = cpp.find("// ssm_conv + silu, as llama.cpp CUDA fuses it");
        bool ok = a != std::string::npos && b != std::string::npos && b > a;
        if (ok) {
            const std::string seg = cpp.substr(a, b - a);
            ok = seg.find("ggml_cl_ftrace_fused(backend_ctx, i, tail.i_add2, \"ssm_conv_add_scale_add\");") != std::string::npos &&
                 seg.find("ggml_cl_ftrace_fused(backend_ctx, i, tail.i_scale, \"ssm_conv_add_scale\");") != std::string::npos;
        }
        CHECK(ok, "T2-S5: between the pattern's can_fuse and the conv+silu precedent, the two tail ftrace lines "
                  "declare ssm_conv_add_scale_add and ssm_conv_add_scale");
    }
    {
        const int n1 = count_sub(cpp, "\" -DSSM_CONV_ADD=1 -DSSM_CONV_TAIL=1\"");
        const int n2 = count_sub(cpp, "\"kernel_ssm_conv_tail_f32_f32\"");
        const int n3 = count_sub(cpp, "\"kernel_ssm_conv_tail_f32_f32_4\"");
        char what[320];
        std::snprintf(what, sizeof what,
                      "T2-S6: the tail build option and kernel names occur %d, %d and %d times, expected one each",
                      n1, n2, n3);
        CHECK(n1 == 1 && n2 == 1 && n3 == 1, what);
    }
    {
        const int n1 = count_sub(cl, "as_float(as_uint(t) ^ opaque) * scale + bias");
        const int n2 = count_sub(cl, "as_float(as_uint(u) ^ opaque) + sv");
        char what[320];
        std::snprintf(what, sizeof what,
                      "T2-S7: the kernel file carries the scale stage %d times and the second ADD %d times, "
                      "expected twice each (one a kernel body)", n1, n2);
        CHECK(n1 == 2 && n2 == 2, what);
    }
    {
        // 0288: the tail is mode 2 only; mode 1 (an on word) is item C alone, never the tail
        const int n = count_sub(cpp, "backend_ctx->fuse_conv_add == 2");
        char what[320];
        std::snprintf(what, sizeof what,
                      "T2-S8: backend_ctx->fuse_conv_add == 2 occurs %d times, expected two (the tail program's "
                      "build and the dispatch's tail resolve)", n);
        CHECK(n == 2, what);
    }
}

int main() {
    test_switch_words();
    test_switch_other();
    test_tail_production();
    test_tail_two_streams();
    test_tail_variants();
    test_tail_scale_shared();
#ifdef GGML_OPENCL_SRC_PATH
#ifdef GGML_OPENCL_CONV_CL_PATH
    test_dispatch_text(GGML_OPENCL_SRC_PATH, GGML_OPENCL_CONV_CL_PATH);
#else
    CHECK(false, "T2-S: GGML_OPENCL_CONV_CL_PATH is not defined (the CMake entry sets it to ssm_conv.cl)");
#endif
#else
    CHECK(false, "T2-S: GGML_OPENCL_SRC_PATH is not defined (the CMake entry sets it to ggml-opencl.cpp)");
#endif

    std::printf("conv-tail rule: %d checks, %d failed\n", g_checks, g_bad);
    return g_bad != 0;
}
