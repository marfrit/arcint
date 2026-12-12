// 0284: T-O, the OpenCL backend's declared fusions (the trace's fusion_catalogue) and the state of each in a
// run. A rule test of the pure header, device-free: it includes ggml-opencl-fusions.h and the standard library
// only, reads no environment and names no device.
//
// The table group is the catalogue the writer must be handed: 19 entries, one a fusion of the node loop, in the
// loop's order, each with the chains its groups carry and the switch that owns it. The f0 group is the state of
// every one of them in the production Intel build with no switch set - the run the card traces of the op-map
// review came from, where one opt-in fusion (GGML_OPENCL_FUSE_CONV_ADD) sat off and left no mark in the trace.
// The state group is the rule, one row a fact changed: a fusion's own switch is read before its kernel, so a
// switched-off fusion says off and not downgraded; a missing kernel, device family or build says downgraded,
// with the reason in the DOWNGRADE key grammar. The others check of a row is relative: a fact the row does not
// name changes nothing else.
//
// Red by design at the stub (0284): the table is empty and every state is ON, so 165 of the 235 checks fail -
// the table's 57, f0's 6, the state rows' 100 and the range's 2. The rows whose expectation is ON with no reason
// (S2, S11, S23, S29) pass, and the others checks pass: they compare two calls of the same stub.
//
// The summary line is "opencl fusions rules: 235 checks, 165 failed" at the stub. The checks are the rule: an
// implementation changes until they pass, a check does not.
//
// 0292 (the conv tail in the catalogue): since 0283 the node loop has 21 fusions - ssm_conv_add_scale and
// ssm_conv_add_scale_add after ssm_conv_add - and GGML_OPENCL_FUSE_CONV_ADD is a mode (0 off, 1 item C alone, 2
// item C and the tail), unset 2 since 0288. So the table has 21 entries; F0 is the mode 2 with both conv programs
// built (19 on); S2 and S3 are the mode 1, S32 the mode 0, S33-S35 the mode 2 with a conv program not built. With
// 0292's rule the summary line is "opencl fusions rules: 285 checks, 0 failed"; with 0291's rule under 0292's
// contract it is "285 checks, 57 failed".
//
// The dense mm-bias arm adds the 22nd entry: mm_bias after moe_combine, the MUL_MAT -> ADD of a per-row bias
// folded into the matvec's store, switch GGML_OPENCL_FUSE_MM_BIAS (default on). S36 is the switch off, S37 a
// missing kernel of the trio.
// The routing tops (bias add over the router logits, the biased tensor's reshape, argsort, gather, softmax
// over k) are the table's 23rd entry, last; S38/S39 its two states.
#include "ggml-opencl-fusions.h"

#include <cstdio>
#include <cstring>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL: opencl fusions "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// NULL-safe text equality: two nulls are the same, a null and a text are not
static bool same(const char * a, const char * b) {
    if (a == nullptr || b == nullptr) {
        return a == b;
    }

    return std::strcmp(a, b) == 0;
}

// ---------------------------------------------------------------------------------------------
// the expected catalogue: the node loop's 23 fusions in loop order, one entry a line. 0286 wrote 19 of
// them into ggml-opencl-fusions.h, 0292 the conv tail's two and the conv entries' switch texts, the dense
// mm-bias arm mm_bias after moe_combine, and the routing tops' arm the last entry.

struct expect {
    const char * name;
    const char * chains;
    const char * sw;
};

static const expect k_expect[GGML_CL_FUSION_COUNT] = {
    { "ngpt", "[[\"RMS_NORM\",\"SCALE\",\"SUB\",\"MUL\",\"ADD\",\"RMS_NORM\",\"SCALE\"]]", "GGML_OPENCL_FUSE_NGPT (default on; 0 turns it off)" },
    { "scale_act", "[[\"SCALE\",\"SILU\"],[\"SCALE\",\"SIGMOID\",\"SCALE\"],[\"SCALE\",\"SIGMOID\"]]", "GGML_OPENCL_FUSE_SCALE_ACT (default on; 0 turns it off)" },
    { "cpy_run", "[[{\"op\":\"CPY\",\"repeat\":true}]]", "GGML_OPENCL_FUSE_CPY_RUN (default on; 0 turns it off)" },
    { "topk_moe", "[[\"SOFT_MAX\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"CLAMP\",\"DIV\"]]", "GGML_OPENCL_FUSE_TOPK_MOE (default on; 0 turns it off)" },
    { "topk_moe_sigmoid", "[[\"SIGMOID\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"CLAMP\",\"DIV\"],[\"SIGMOID\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"SCALE\",\"DIV\"],[\"SIGMOID\",\"ADD\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"CLAMP\",\"DIV\"],[\"SIGMOID\",\"ADD\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"SCALE\",\"DIV\"]]", "GGML_OPENCL_FUSE_TOPK_MOE (default on; 0 turns it off)" },
    { "norm_mul_add", "[[\"NORM\",\"MUL\",\"ADD\"]]", "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" },
    { "group_norm_mul_add", "[[\"GROUP_NORM\",\"MUL\",\"ADD\"]]", "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" },
    { "moe_bias_glu", "[[\"MUL_MAT_ID\",\"ADD_ID\",\"MUL_MAT_ID\",\"ADD_ID\",\"SWIGLU_OAI\"]]", "GGML_OPENCL_FUSE_MOE_BIAS_GLU (default on; 0 turns it off)" },
    { "moe_bias_combine", "[[\"ADD_ID\",\"MUL\",{\"op\":\"ADD\",\"repeat\":true}]]", "GGML_OPENCL_FUSE_MOE_BIAS_COMBINE and GGML_OPENCL_FUSE_MOE_COMBINE (default on; 0 in either turns it off)" },
    { "moe_combine", "[[\"MUL\",{\"op\":\"ADD\",\"repeat\":true}]]", "GGML_OPENCL_FUSE_MOE_COMBINE (default on; 0 turns it off)" },
    { "mm_bias", "[[\"MUL_MAT\",\"ADD\"]]", "GGML_OPENCL_FUSE_MM_BIAS (default on; 0 turns it off)" },
    { "rms_norm_mul_add", "[[\"RMS_NORM\",\"MUL\",\"ADD\"]]", "GGML_OPENCL_FUSE_RMS_ADD (default on; 0 turns it off)" },
    { "rms_norm_mul_rope", "[[\"RMS_NORM\",\"MUL\",\"ROPE\"]]", "GGML_OPENCL_FUSE_QK_NORM_ROPE (default off; 1 turns it on)" },
    { "rms_norm_mul", "[[\"RMS_NORM\",\"MUL\"]]", "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" },
    { "gdn_cpy", "[[\"GATED_DELTA_NET\",\"CPY\"]]", "GGML_OPENCL_FUSE_0050 bit 1 (default 3: on)" },
    { "sigmoid_mul", "[[\"SIGMOID\",\"MUL\"]]", "GGML_OPENCL_FUSE_0049 bit 4 (default 7: on)" },
    { "ssm_conv_add", "[[\"SSM_CONV\",\"ADD\"]]", "GGML_OPENCL_FUSE_CONV_ADD (default tail: on; 1, on, true, yes: on, item C alone; 0, off, false, no: off)" },
    { "ssm_conv_add_scale", "[[\"SSM_CONV\",\"ADD\",\"SCALE\"]]", "GGML_OPENCL_FUSE_CONV_ADD (default tail: on; 1, on, true, yes: off, item C alone; 0, off, false, no: off)" },
    { "ssm_conv_add_scale_add", "[[\"SSM_CONV\",\"ADD\",\"SCALE\",\"ADD\"]]", "GGML_OPENCL_FUSE_CONV_ADD (default tail: on; 1, on, true, yes: off, item C alone; 0, off, false, no: off)" },
    { "ssm_conv_silu", "[[\"SSM_CONV\",\"SILU\"]]", "GGML_OPENCL_FUSE_0049 bit 2 (default 7: on)" },
    { "rms_norm_scale", "[[\"RMS_NORM\",\"SCALE\"]]", "GGML_OPENCL_FUSE_0049 bit 1 (default 7: on)" },
    { "mul_mat_glu", "[[\"MUL_MAT\",\"MUL_MAT\",\"REGLU\"],[\"MUL_MAT\",\"MUL_MAT\",\"GEGLU\"],[\"MUL_MAT\",\"MUL_MAT\",\"SWIGLU\"],[\"MUL_MAT\",\"MUL_MAT\",\"GEGLU_ERF\"],[\"MUL_MAT\",\"MUL_MAT\",\"GEGLU_QUICK\"],[\"MUL_MAT\",\"MUL_MAT\",\"SWIGLU_CLAMP\"],[\"MUL_MAT\",\"MUL_MAT\",\"SITU\"]]", "GGML_OPENCL_FUSE_MM_GLU (default on; 0 turns it off; Adreno builds only)" },
    { "moe_route_gptoss", "[[\"ADD\",\"RESHAPE\",\"ARGSORT\",\"VIEW\",\"GET_ROWS\",\"RESHAPE\",\"SOFT_MAX\",\"RESHAPE\"]]", "GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS (default on; 0 turns it off)" },
};

// the id a name has in this table: the checks name a fusion, never a number
static int id_of(const char * name) {
    for (int id = 0; id < GGML_CL_FUSION_COUNT; id++) {
        if (std::strcmp(k_expect[id].name, name) == 0) {
            return id;
        }
    }

    return -1;
}

// group table: one CHECK a field
static void test_table(void) {
    const ggml_cl_fusion_desc * t = ggml_cl_fusion_table();

    for (int id = 0; id < GGML_CL_FUSION_COUNT; id++) {
        CHECK(same(t[id].name,   k_expect[id].name),   "table %d name",   id);
        CHECK(same(t[id].chains, k_expect[id].chains), "table %d chains", id);
        CHECK(same(t[id].sw,     k_expect[id].sw),     "table %d sw",     id);
    }
}

// ---------------------------------------------------------------------------------------------
// the facts of the production Intel build with no switch set, and the state of every fusion under them

static ggml_cl_fusion_facts f0(void) {
    ggml_cl_fusion_facts f = {};

    f.disable_fusion       = false;
    f.adreno_build         = false;
    f.family_ok            = true;
    f.fuse_ngpt            = true;
    f.fuse_cpy_run         = true;
    f.fuse_moe_bias_glu    = true;
    f.fuse_moe_bias_combine = true;
    f.fuse_moe_combine     = true;
    f.fuse_moe_route_gptoss = true;
    f.fuse_rms_add         = true;
    f.fuse_mm_bias         = true;
    f.fuse_qk_norm_rope    = false;   // opt-in
    f.fuse_conv_add        = 2;       // the mode: unset is the tail (0288)
    f.fuse_mm_glu          = true;
    f.fuse_0049            = 7;
    f.fuse_0050            = 3;
    f.env_scale_act        = nullptr;
    f.env_topk_moe         = nullptr;
    f.k_ngpt_slerp         = true;
    f.k_scale_act          = true;
    f.k_cpy_run            = true;
    f.k_topk_moe           = true;
    f.k_topk_moe_sigmoid   = true;
    f.k_rms_norm_mul_rope  = true;
    f.k_sigmoid_mul        = true;
    f.k_ssm_conv_add       = true;
    f.k_ssm_conv_tail      = true;
    f.k_mm_bias            = true;
    f.k_moe_route          = true;

    return f;
}

struct want {
    int          state;
    const char * reason;
};

static want f0_want(int id) {
    const char * name = k_expect[id].name;

    if (std::strcmp(name, "rms_norm_mul_rope") == 0) {
        return { GGML_FTRACE_FUSION_OFF, "opt-in: GGML_OPENCL_FUSE_QK_NORM_ROPE=1 turns it on" };
    }
    if (std::strcmp(name, "mul_mat_glu") == 0) {
        return { GGML_FTRACE_FUSION_DOWNGRADED, "path=fallback reason=not-built what=mul_mat_glu" };
    }

    return { GGML_FTRACE_FUSION_ON, nullptr };
}

// group f0: one CHECK a quantity
static void test_f0(void) {
    ggml_cl_fusion_facts f = f0();

    for (int id = 0; id < GGML_CL_FUSION_COUNT; id++) {
        ggml_cl_fusion_verdict v = ggml_cl_fusion_state(id, &f);
        want                   w = f0_want(id);

        CHECK(v.state == w.state,               "f0 %s state",  k_expect[id].name);
        CHECK(same(v.reason, w.reason),         "f0 %s reason", k_expect[id].name);
    }
}

// ---------------------------------------------------------------------------------------------
// group state: F0 with one fact (or two) changed

struct named {
    const char * name;
    int          state;
    const char * reason;
};

static bool is_named(const named * e, int n, int id) {
    for (int k = 0; k < n; k++) {
        if (id_of(e[k].name) == id) {
            return true;
        }
    }

    return false;
}

// The named fusions' (state, reason), one CHECK a quantity; then, unless the row names every fusion, one
// CHECK that a fusion the row does not name is unchanged against F0 - a relative check, so a fact cannot
// quietly move another fusion's state.
static void expect_state(const char * rid, const ggml_cl_fusion_facts & f, const named * e, int n, int others) {
    for (int k = 0; k < n; k++) {
        ggml_cl_fusion_verdict v = ggml_cl_fusion_state(id_of(e[k].name), &f);

        CHECK(v.state == e[k].state,       "state %s %s state",  rid, e[k].name);
        CHECK(same(v.reason, e[k].reason), "state %s %s reason", rid, e[k].name);
    }

    if (!others) {
        return;
    }

    ggml_cl_fusion_facts base = f0();
    bool                 moved = false;

    for (int id = 0; id < GGML_CL_FUSION_COUNT; id++) {
        if (is_named(e, n, id)) {
            continue;
        }

        ggml_cl_fusion_verdict a = ggml_cl_fusion_state(id, &f);
        ggml_cl_fusion_verdict b = ggml_cl_fusion_state(id, &base);

        if (a.state != b.state || !same(a.reason, b.reason)) {
            moved = true;
        }
    }

    CHECK(!moved, "state %s others", rid);
}

#define OFF(name, why) { name, GGML_FTRACE_FUSION_OFF, why }
#define ON(name)       { name, GGML_FTRACE_FUSION_ON, nullptr }
#define DOWN(name, why) { name, GGML_FTRACE_FUSION_DOWNGRADED, why }

static void test_state(void) {
    // S1: GGML_OPENCL_DISABLE_FUSION set: every fusion off, all of them named by the row
    {
        ggml_cl_fusion_facts f = f0();

        f.disable_fusion = true;

        for (int id = 0; id < GGML_CL_FUSION_COUNT; id++) {
            ggml_cl_fusion_verdict v = ggml_cl_fusion_state(id, &f);

            CHECK(v.state == GGML_FTRACE_FUSION_OFF, "state S1 %s state", k_expect[id].name);
            CHECK(same(v.reason, "GGML_OPENCL_DISABLE_FUSION is set"), "state S1 %s reason", k_expect[id].name);
        }
    }

    // S2: the mode 1 (an on word): item C alone; the tail's program is not built in this mode
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_conv_add   = 1;
        f.k_ssm_conv_tail = false;

        static const named e[] = {
            ON("ssm_conv_add"),
            OFF("ssm_conv_add_scale", "GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active"),
            OFF("ssm_conv_add_scale_add", "GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active"),
        };

        expect_state("S2", f, e, 3, 1);
    }

    // S3: the mode 1, one of the two conv-add kernels not built: item C by 0262's key, the tail still off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_conv_add   = 1;
        f.k_ssm_conv_add  = false;
        f.k_ssm_conv_tail = false;

        static const named e[] = {
            DOWN("ssm_conv_add", "op=SSM_CONV_ADD path=chain reason=not-built"),
            OFF("ssm_conv_add_scale", "GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active"),
            OFF("ssm_conv_add_scale_add", "GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active"),
        };

        expect_state("S3", f, e, 3, 1);
    }

    // S4: the nGPT switch off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_ngpt = false;

        static const named e[] = { OFF("ngpt", "switched off by GGML_OPENCL_FUSE_NGPT") };

        expect_state("S4", f, e, 1, 1);
    }

    // S5: its kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_ngpt_slerp = false;

        static const named e[] = { DOWN("ngpt", "path=fallback reason=not-built what=ngpt_slerp") };

        expect_state("S5", f, e, 1, 1);
    }

    // S6: a device family the kernel's sub-group sizes do not serve
    {
        ggml_cl_fusion_facts f = f0();

        f.family_ok = false;

        static const named e[] = { DOWN("ngpt", "path=fallback reason=device what=ngpt") };

        expect_state("S6", f, e, 1, 1);
    }

    // S7: the kernel read before the device family
    {
        ggml_cl_fusion_facts f = f0();

        f.k_ngpt_slerp = false;
        f.family_ok    = false;

        static const named e[] = { DOWN("ngpt", "path=fallback reason=not-built what=ngpt_slerp") };

        expect_state("S7", f, e, 1, 1);
    }

    // S8: the switch read before the kernel
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_ngpt    = false;
        f.k_ngpt_slerp = false;

        static const named e[] = { OFF("ngpt", "switched off by GGML_OPENCL_FUSE_NGPT") };

        expect_state("S8", f, e, 1, 1);
    }

    // S9: the matcher's own env text, 0
    {
        ggml_cl_fusion_facts f = f0();

        f.env_scale_act = "0";

        static const named e[] = { OFF("scale_act", "switched off by GGML_OPENCL_FUSE_SCALE_ACT") };

        expect_state("S9", f, e, 1, 1);
    }

    // S10: the text is read with atoi, as the matcher does: not a number is 0
    {
        ggml_cl_fusion_facts f = f0();

        f.env_scale_act = "abc";

        static const named e[] = { OFF("scale_act", "switched off by GGML_OPENCL_FUSE_SCALE_ACT") };

        expect_state("S10", f, e, 1, 1);
    }

    // S11: the text gives the fusion
    {
        ggml_cl_fusion_facts f = f0();

        f.env_scale_act = "1";

        static const named e[] = { ON("scale_act") };

        expect_state("S11", f, e, 1, 1);
    }

    // S12: its kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_scale_act = false;

        static const named e[] = { DOWN("scale_act", "path=fallback reason=not-built what=scale_act") };

        expect_state("S12", f, e, 1, 1);
    }

    // S13: the copy-run switch off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_cpy_run = false;

        static const named e[] = { OFF("cpy_run", "switched off by GGML_OPENCL_FUSE_CPY_RUN") };

        expect_state("S13", f, e, 1, 1);
    }

    // S14: its kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_cpy_run = false;

        static const named e[] = { DOWN("cpy_run", "path=fallback reason=not-built what=cpy_run") };

        expect_state("S14", f, e, 1, 1);
    }

    // S15: one env text owns the softmax and the sigmoid routing fusion
    {
        ggml_cl_fusion_facts f = f0();

        f.env_topk_moe = "0";

        static const named e[] = {
            OFF("topk_moe", "switched off by GGML_OPENCL_FUSE_TOPK_MOE"),
            OFF("topk_moe_sigmoid", "switched off by GGML_OPENCL_FUSE_TOPK_MOE"),
        };

        expect_state("S15", f, e, 2, 1);
    }

    // S16: the softmax kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_topk_moe = false;

        static const named e[] = { DOWN("topk_moe", "path=fallback reason=not-built what=topk_moe") };

        expect_state("S16", f, e, 1, 1);
    }

    // S17: the sigmoid kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_topk_moe_sigmoid = false;

        static const named e[] = { DOWN("topk_moe_sigmoid", "path=fallback reason=not-built what=topk_moe_sigmoid") };

        expect_state("S17", f, e, 1, 1);
    }

    // S18: the MoE epilogue switch off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_moe_bias_glu = false;

        static const named e[] = { OFF("moe_bias_glu", "switched off by GGML_OPENCL_FUSE_MOE_BIAS_GLU") };

        expect_state("S18", f, e, 1, 1);
    }

    // S19: the combine switch owns the bias combine too, which reads it after its own
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_moe_combine = false;

        static const named e[] = {
            OFF("moe_bias_combine", "switched off by GGML_OPENCL_FUSE_MOE_COMBINE"),
            OFF("moe_combine", "switched off by GGML_OPENCL_FUSE_MOE_COMBINE"),
        };

        expect_state("S19", f, e, 2, 1);
    }

    // S20: its own switch off, the combine's on
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_moe_bias_combine = false;

        static const named e[] = { OFF("moe_bias_combine", "switched off by GGML_OPENCL_FUSE_MOE_BIAS_COMBINE") };

        expect_state("S20", f, e, 1, 1);
    }

    // S21: both, each named by its own switch
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_moe_bias_combine = false;
        f.fuse_moe_combine      = false;

        static const named e[] = {
            OFF("moe_bias_combine", "switched off by GGML_OPENCL_FUSE_MOE_BIAS_COMBINE"),
            OFF("moe_combine", "switched off by GGML_OPENCL_FUSE_MOE_COMBINE"),
        };

        expect_state("S21", f, e, 2, 1);
    }

    // S22: the rms_norm + mul + add switch off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_rms_add = false;

        static const named e[] = { OFF("rms_norm_mul_add", "switched off by GGML_OPENCL_FUSE_RMS_ADD") };

        expect_state("S22", f, e, 1, 1);
    }

    // S23: the q/k opt-in given
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_qk_norm_rope = true;

        static const named e[] = { ON("rms_norm_mul_rope") };

        expect_state("S23", f, e, 1, 1);
    }

    // S24: opted in, its kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_qk_norm_rope   = true;
        f.k_rms_norm_mul_rope = false;

        static const named e[] = { DOWN("rms_norm_mul_rope", "path=fallback reason=not-built what=rms_norm_mul_rope") };

        expect_state("S24", f, e, 1, 1);
    }

    // S25: the GDN mask without bit 1
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_0050 = 2;

        static const named e[] = { OFF("gdn_cpy", "GGML_OPENCL_FUSE_0050 bit 1 clear") };

        expect_state("S25", f, e, 1, 1);
    }

    // S26: the 0049 mask without bit 4
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_0049 = 3;

        static const named e[] = { OFF("sigmoid_mul", "GGML_OPENCL_FUSE_0049 bit 4 clear") };

        expect_state("S26", f, e, 1, 1);
    }

    // S27: the 0049 mask empty: its three fusions, each by its own bit
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_0049 = 0;

        static const named e[] = {
            OFF("sigmoid_mul", "GGML_OPENCL_FUSE_0049 bit 4 clear"),
            OFF("ssm_conv_silu", "GGML_OPENCL_FUSE_0049 bit 2 clear"),
            OFF("rms_norm_scale", "GGML_OPENCL_FUSE_0049 bit 1 clear"),
        };

        expect_state("S27", f, e, 3, 1);
    }

    // S28: the sigmoid-mul kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_sigmoid_mul = false;

        static const named e[] = { DOWN("sigmoid_mul", "path=fallback reason=not-built what=sigmoid_mul") };

        expect_state("S28", f, e, 1, 1);
    }

    // S29: an Adreno build carries the FFN GLU fusion
    {
        ggml_cl_fusion_facts f = f0();

        f.adreno_build = true;

        static const named e[] = { ON("mul_mat_glu") };

        expect_state("S29", f, e, 1, 1);
    }

    // S30: an Adreno build with the switch off: off, not downgraded
    {
        ggml_cl_fusion_facts f = f0();

        f.adreno_build = true;
        f.fuse_mm_glu  = false;

        static const named e[] = { OFF("mul_mat_glu", "switched off by GGML_OPENCL_FUSE_MM_GLU") };

        expect_state("S30", f, e, 1, 1);
    }

    // S31: the switch read before the build: a non-Adreno build with the switch off says off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_mm_glu = false;

        static const named e[] = { OFF("mul_mat_glu", "switched off by GGML_OPENCL_FUSE_MM_GLU") };

        expect_state("S31", f, e, 1, 1);
    }

    // S32: the mode 0 (an off word): no conv program is built; the switch is read before the kernels
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_conv_add   = 0;
        f.k_ssm_conv_add  = false;
        f.k_ssm_conv_tail = false;

        static const named e[] = {
            OFF("ssm_conv_add", "switched off by GGML_OPENCL_FUSE_CONV_ADD=0"),
            OFF("ssm_conv_add_scale", "switched off by GGML_OPENCL_FUSE_CONV_ADD=0"),
            OFF("ssm_conv_add_scale_add", "switched off by GGML_OPENCL_FUSE_CONV_ADD=0"),
        };

        expect_state("S32", f, e, 3, 1);
    }

    // S33: the mode 2, the tail's program not built: item C's form runs, the tail's two by 0283's key
    {
        ggml_cl_fusion_facts f = f0();

        f.k_ssm_conv_tail = false;

        static const named e[] = {
            ON("ssm_conv_add"),
            DOWN("ssm_conv_add_scale", "op=SSM_CONV_ADD_SCALE path=conv-add reason=not-built"),
            DOWN("ssm_conv_add_scale_add", "op=SSM_CONV_ADD_SCALE path=conv-add reason=not-built"),
        };

        expect_state("S33", f, e, 3, 1);
    }

    // S34: the mode 2, neither conv program built: all three by 0262's key, which the backend prints
    {
        ggml_cl_fusion_facts f = f0();

        f.k_ssm_conv_add  = false;
        f.k_ssm_conv_tail = false;

        static const named e[] = {
            DOWN("ssm_conv_add", "op=SSM_CONV_ADD path=chain reason=not-built"),
            DOWN("ssm_conv_add_scale", "op=SSM_CONV_ADD path=chain reason=not-built"),
            DOWN("ssm_conv_add_scale_add", "op=SSM_CONV_ADD path=chain reason=not-built"),
        };

        expect_state("S34", f, e, 3, 1);
    }

    // S35: the mode 2, item C's program not built and the tail's built: item C's kernels are read first (the
    // dispatch reaches the tail only through item C's gate)
    {
        ggml_cl_fusion_facts f = f0();

        f.k_ssm_conv_add = false;

        static const named e[] = {
            DOWN("ssm_conv_add", "op=SSM_CONV_ADD path=chain reason=not-built"),
            DOWN("ssm_conv_add_scale", "op=SSM_CONV_ADD path=chain reason=not-built"),
            DOWN("ssm_conv_add_scale_add", "op=SSM_CONV_ADD path=chain reason=not-built"),
        };

        expect_state("S35", f, e, 3, 1);
    }

    // S36: the mm_bias switch off: only that entry moves
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_mm_bias = false;

        static const named e[] = {
            OFF("mm_bias", "switched off by GGML_OPENCL_FUSE_MM_BIAS"),
        };

        expect_state("S36", f, e, 1, 1);
    }

    // S37: the mm_bias switch on and a kernel of the trio not built: the arm falls back, the ADD node stays
    {
        ggml_cl_fusion_facts f = f0();

        f.k_mm_bias = false;

        static const named e[] = {
            DOWN("mm_bias", "path=fallback reason=not-built what=mm_bias"),
        };

        expect_state("S37", f, e, 1, 1);
    }

    // S38: the routing tops' switch off
    {
        ggml_cl_fusion_facts f = f0();

        f.fuse_moe_route_gptoss = false;

        static const named e[] = { OFF("moe_route_gptoss", "switched off by GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS") };

        expect_state("S38", f, e, 1, 1);
    }

    // S39: its kernel not built
    {
        ggml_cl_fusion_facts f = f0();

        f.k_moe_route = false;

        static const named e[] = { DOWN("moe_route_gptoss", "path=fallback reason=not-built what=moe_route_gptoss") };

        expect_state("S39", f, e, 1, 1);
    }
}

// group range: an id outside the table is none of the states (the backend never asks one)
static void test_range(void) {
    ggml_cl_fusion_facts f = f0();

    CHECK(ggml_cl_fusion_state(GGML_CL_FUSION_COUNT, &f).state == -1, "range high state");
    CHECK(ggml_cl_fusion_state(-1, &f).state == -1,                   "range low state");
}

int main(void) {
    test_table();
    test_f0();
    test_state();
    test_range();

    std::printf("opencl fusions rules: %d checks, %d failed\n", g_checks, g_failed);

    return g_failed ? 1 : 0;
}
