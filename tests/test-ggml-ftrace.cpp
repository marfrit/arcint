// 0276: the Fusionator trace's rules, and the driver the path tests run through the product functions.
//
// Mode 1 (no argument) is a rule test: the four knob texts, the phase names, the phase setter and the
// ubatch counter, as the header states them. Mode 2 (--sequence) is a driver, not a judge: it makes a real
// ggml graph, calls the writer's entry points in the order the OpenCL adapter and the export tool call them,
// keeps its results and prints them, and writes nothing itself. The path tests
// (tests/python/test_ftrace_writer_run.py) hold the expected trace and read the file.
//
// Red by design at 0276: ggml-ftrace.cpp is a stub, so 72 of the 133 checks fail and every --sequence
// return is 0. The implementation (0277-0279) turns them green; changing a check here is a question to the
// coordinator, not a fix.
//
// The summary line is "ggml ftrace rules: 133 checks, 72 failed" at the stub.
// No getenv and no setenv in this file: the env belongs to the caller of --sequence. No device.

#include "ggml.h"
#include "ggml-ftrace.h"

#include <cstdio>
#include <cstring>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL: ftrace "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// how a text is named in a FAIL line
static const char * shown(const char * v) {
    return v == nullptr ? "(unset)" : (v[0] == '\0' ? "(empty)" : v);
}

// ---------------------------------------------------------------------------------------------
// group config: ggml_ftrace_config_parse(trace, steps, skip, flags). Pure: eight checks a row,
// the path and the flags text compared as pointers to the inputs, so the parse cannot copy a text
// into a buffer of its own and no row can pass on a string that merely looks alike.

static void cfg_row(const char * id,
                    const char * trace, const char * steps, const char * skip, const char * flags,
                    int enabled, const char * path, int n_steps, int n_skip, const char * out_flags,
                    int empty_trace, int bad_steps, int bad_skip) {
    struct ggml_ftrace_config c = ggml_ftrace_config_parse(trace, steps, skip, flags);

    CHECK(c.enabled == (bool) enabled, "config %s enabled (%d expected, %s given)", id, enabled, shown(trace));
    CHECK(c.path == path,             "config %s path (%s expected, %s given)", id, shown(path), shown(trace));
    CHECK(c.steps == n_steps,         "config %s steps (%d)", id, n_steps);
    CHECK(c.skip == n_skip,           "config %s skip (%d)", id, n_skip);
    CHECK(c.flags == out_flags,       "config %s flags (%s expected, %s given)", id, shown(out_flags), shown(flags));
    CHECK(c.empty_trace == (bool) empty_trace, "config %s empty_trace (%d)", id, empty_trace);
    CHECK(c.bad_steps == (bool) bad_steps,     "config %s bad_steps (%d)", id, bad_steps);
    CHECK(c.bad_skip == (bool) bad_skip,       "config %s bad_skip (%d)", id, bad_skip);
}

static void test_config(void) {
    static const char * T = "/x/t.jsonl";

    //      id   trace          steps        skip         flags        en path  steps skip flags empty badS badK
    cfg_row("C1", NULL,        NULL,        NULL,        NULL,        0, NULL,   2,    0,    NULL, 0,   0,   0);
    cfg_row("C2", "",          NULL,        NULL,        NULL,        0, NULL,   2,    0,    NULL, 1,   0,   0);
    cfg_row("C3", T,           NULL,        NULL,        NULL,        1, T,      2,    0,    NULL, 0,   0,   0);
    cfg_row("C4", T,           "5",         "1",         "cell a",    1, T,      5,    1,    "cell a", 0, 0, 0);
    cfg_row("C5", T,           "0",         "0",         NULL,        1, T,      2,    0,    NULL, 0,   1,   0);
    cfg_row("C6", T,           "-3",        "-1",        NULL,        1, T,      2,    0,    NULL, 0,   1,   1);
    cfg_row("C7", T,           "abc",       "x",         NULL,        1, T,      2,    0,    NULL, 0,   1,   1);
    cfg_row("C8", T,           " 4",        "1 ",        NULL,        1, T,      2,    0,    NULL, 0,   1,   1);
    cfg_row("C9", T,           "1000000",   "1000000",   "",          1, T,      1000000, 1000000, "", 0, 0, 0);
    cfg_row("C10", T,          "1000001",   "1000001",   NULL,        1, T,      2,    0,    NULL, 0,   1,   1);
    cfg_row("C11", T,          "",          "",          NULL,        1, T,      2,    0,    NULL, 0,   1,   1);
    cfg_row("C12", T,          "+3",        "007",       NULL,        1, T,      2,    7,    NULL, 0,   1,   0);
    // an unset trace disables the write but does not skip the parse: the pure function reads all four texts
    cfg_row("C13", NULL,       "bogus",     "bogus",     "f",         0, NULL,   2,    0,    "f",  0,   1,   1);
}

// ---------------------------------------------------------------------------------------------
// group phase: ggml_ftrace_phase_name(phase, rows). AUTO maps the row count: more than one row is
// a prefill, one row a decode, no row and a negative count neither of the two. A value outside the
// enum is other, and so are the two ends of the enum that are not phases.

static void test_phase(void) {
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_AUTO, 2), "prefill") == 0, "phase P1 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_AUTO, 512), "prefill") == 0, "phase P2 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_AUTO, 1), "decode") == 0, "phase P3 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_AUTO, 0), "other") == 0, "phase P4 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_AUTO, -1), "other") == 0, "phase P5 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_PREFILL, 1), "prefill") == 0, "phase P6 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_DECODE, 7), "decode") == 0, "phase P7 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_MTP, 1), "mtp") == 0, "phase P8 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_MTP, 4), "mtp") == 0, "phase P9 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_DSPARK_VERIFY, 4), "dspark-verify") == 0, "phase P10 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_OTHER, 1), "other") == 0, "phase P11 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name((enum ggml_ftrace_phase) 99, 1), "other") == 0, "phase P12 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name(GGML_FTRACE_PHASE_COUNT, 1), "other") == 0, "phase P13 name");
    CHECK(std::strcmp(ggml_ftrace_phase_name((enum ggml_ftrace_phase) -1, 1), "other") == 0, "phase P14 name");
}

// ---------------------------------------------------------------------------------------------
// group setter: the phase is process-wide and a value the enum does not have is stored as other, so
// a producer's mistake cannot name a phase the analyzer has never seen.

static void test_setter(void) {
    CHECK(ggml_ftrace_get_phase() == GGML_FTRACE_PHASE_AUTO, "setter S1 initial");

    ggml_ftrace_set_phase(GGML_FTRACE_PHASE_PREFILL);
    CHECK(ggml_ftrace_get_phase() == GGML_FTRACE_PHASE_PREFILL, "setter S2 prefill");

    ggml_ftrace_set_phase(GGML_FTRACE_PHASE_DSPARK_VERIFY);
    CHECK(ggml_ftrace_get_phase() == GGML_FTRACE_PHASE_DSPARK_VERIFY, "setter S3 dspark-verify");

    ggml_ftrace_set_phase(GGML_FTRACE_PHASE_COUNT);
    CHECK(ggml_ftrace_get_phase() == GGML_FTRACE_PHASE_OTHER, "setter S4 out of range");

    ggml_ftrace_set_phase((enum ggml_ftrace_phase) -1);
    CHECK(ggml_ftrace_get_phase() == GGML_FTRACE_PHASE_OTHER, "setter S5 negative");

    ggml_ftrace_set_phase(GGML_FTRACE_PHASE_AUTO);
    CHECK(ggml_ftrace_get_phase() == GGML_FTRACE_PHASE_AUTO, "setter S6 back to auto");
}

// ---------------------------------------------------------------------------------------------
// group ubatch: every llama ubatch raises the generation, and the generation is what separates one
// step from the next when a phase's graphs are counted.

static void test_ubatch(void) {
    int64_t rows = 12345, pos0 = 12345;

    // U1: before the first ubatch
    uint64_t g = ggml_ftrace_get_ubatch(&rows, &pos0);
    CHECK(g == 0, "ubatch U1 generation");
    CHECK(rows == 0, "ubatch U1 rows");
    CHECK(pos0 == -1, "ubatch U1 pos0");

    ggml_ftrace_begin_ubatch(5, 0);
    g = ggml_ftrace_get_ubatch(&rows, &pos0);
    CHECK(g == 1, "ubatch U2 generation");
    CHECK(rows == 5, "ubatch U2 rows");
    CHECK(pos0 == 0, "ubatch U2 pos0");

    ggml_ftrace_begin_ubatch(1, 5);
    g = ggml_ftrace_get_ubatch(&rows, &pos0);
    CHECK(g == 2, "ubatch U3 generation");
    CHECK(rows == 1, "ubatch U3 rows");
    CHECK(pos0 == 5, "ubatch U3 pos0");
}

// ---------------------------------------------------------------------------------------------
// mode 2: the driver. The graph is seven nodes, one of them empty; the calls are the ones the export
// tool and the OpenCL adapter make, in the order that produces two prefill steps with a split, one
// prefill step beyond the window and a decode step of its own.

static struct ggml_cgraph * make_graph(struct ggml_context * ctx) {
    struct ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * c  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);

    ggml_set_name(a, "a");
    ggml_set_name(w, "w");
    ggml_set_name(c, "c");
    ggml_set_input(a);

    struct ggml_tensor * sum    = ggml_add(ctx, a, w);
    struct ggml_tensor * flat   = ggml_reshape_1d(ctx, sum, 32);
    struct ggml_tensor * scaled = ggml_scale(ctx, flat, 0.5f);
    struct ggml_tensor * half   = ggml_view_1d(ctx, scaled, 16, 64);
    struct ggml_tensor * act    = ggml_silu(ctx, half);
    struct ggml_tensor * out    = ggml_cpy(ctx, act, c);
    struct ggml_tensor * empty  = ggml_view_1d(ctx, sum, 0, 0);

    ggml_set_name(sum, "sum");
    ggml_set_name(flat, "flat");
    ggml_set_name(scaled, "scaled");
    ggml_set_name(half, "half");
    ggml_set_name(act, "act");
    ggml_set_name(out, "out");
    ggml_set_name(empty, "empty");

    struct ggml_cgraph * g = ggml_new_graph(ctx);

    ggml_build_forward_expand(g, out);
    ggml_build_forward_expand(g, empty);

    return g;
}

static int run_sequence(void) {
    ggml_ftrace_set_run_str("model", "tiny test graph");
    ggml_ftrace_set_run_int("n_ctx", 256);
    ggml_ftrace_set_run_int("n_ctx", 999);            // the first value for a key stays
    ggml_ftrace_set_run_str("kv_dtype", "f16:f16");

    struct ggml_init_params params = {
        /*.mem_size   =*/ (size_t) 16 * 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx = ggml_init(params);

    if (!ctx) {
        std::printf("ggml ftrace sequence: ggml_init failed\n");
        return 1;
    }

    struct ggml_cgraph * g = make_graph(ctx);

    for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
        struct ggml_tensor * node = ggml_graph_node(g, i);

        std::printf("ggml ftrace sequence: node %d %s %s\n", i, node->name, ggml_op_desc(node));
    }

    ggml_ftrace_begin_ubatch(4, 100);
    int r1 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;
    ggml_ftrace_begin_ubatch(4, 104);
    int r2 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;
    int r3 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;   // no new ubatch: a split
    ggml_ftrace_begin_ubatch(4, 108);
    int r4 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;
    ggml_ftrace_begin_ubatch(4, 112);
    int r5 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;
    ggml_ftrace_begin_ubatch(1, 116);
    int r6 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DECODE) ? 1 : 0;
    ggml_ftrace_begin_ubatch(1, 117);
    int r7 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DECODE) ? 1 : 0;

    ggml_ftrace_close();

    std::printf("ggml ftrace sequence: enabled=%d returns %d %d %d %d %d %d %d\n",
                ggml_ftrace_config_env()->enabled, r1, r2, r3, r4, r5, r6, r7);
    std::printf("ggml ftrace sequence: version %s %s\n", ggml_version(), ggml_commit());

    ggml_free(ctx);

    return 0;
}

// --sequence-phases: the rows of the ubatch say nothing about the phase, so this driver pairs them deliberately
// wrong to be read apart: a prefill chunk and a dspark verify over more than one row, a decode and an mtp draft
// of one row each, two graphs per phase. Under STEPS 2 SKIP 1 the rule is one graph of every phase recorded, at
// that phase's own step 1, so eight returns of 0 1 0 1 0 1 0 1 and four phases in the file.
static int run_phases(void) {
    struct ggml_init_params params = {
        /*.mem_size   =*/ (size_t) 16 * 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx = ggml_init(params);

    if (!ctx) {
        std::printf("ggml ftrace phases: ggml_init failed\n");
        return 1;
    }

    struct ggml_cgraph * g = make_graph(ctx);
    int                r[8];

    ggml_ftrace_begin_ubatch(4, 200);
    r[0] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;
    ggml_ftrace_begin_ubatch(4, 201);
    r[1] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;
    ggml_ftrace_begin_ubatch(1, 202);
    r[2] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DECODE) ? 1 : 0;
    ggml_ftrace_begin_ubatch(1, 203);
    r[3] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DECODE) ? 1 : 0;
    ggml_ftrace_begin_ubatch(1, 204);
    r[4] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_MTP) ? 1 : 0;
    ggml_ftrace_begin_ubatch(1, 205);
    r[5] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_MTP) ? 1 : 0;
    ggml_ftrace_begin_ubatch(4, 206);
    r[6] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DSPARK_VERIFY) ? 1 : 0;
    ggml_ftrace_begin_ubatch(4, 207);
    r[7] = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DSPARK_VERIFY) ? 1 : 0;

    ggml_ftrace_close();

    std::printf("ggml ftrace phases: enabled=%d returns %d %d %d %d %d %d %d %d\n",
                ggml_ftrace_config_env()->enabled, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);

    ggml_free(ctx);

    return 0;
}

// --sequence-fusions: the writer's path for the fusion catalogue (0284). A driver, not a judge: the twelve
// declarations a backend's pass makes, the two bad ones a nameless entry and an empty name, the two bad chains,
// the bad state, the downgraded entry without a reason, the NULL call, and the one declaration that comes after
// the header is written - all of them in ONE run, because the writer's rejection of a call is a fact about the
// state it is in, and each call on its own would pass for the wrong reason. It writes nothing itself; the path
// tests (tests/python/test_ftrace_fusions_run.py) hold the expected file and the expected warnings.
static int run_fusions(void) {
    struct ggml_init_params params = {
        /*.mem_size   =*/ (size_t) 16 * 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    struct ggml_context * ctx = ggml_init(params);

    if (!ctx) {
        std::printf("ggml ftrace fusions: ggml_init failed\n");
        return 1;
    }

    ggml_ftrace_set_run_str("model", "tiny test graph");
    ggml_ftrace_set_run_int("n_ctx", 256);
    ggml_ftrace_set_run_str("kv_dtype", "f16:f16");

    static const struct ggml_ftrace_fusion f_a = { "rms_norm_mul", "[[\"RMS_NORM\",\"MUL\"]]",
                                                   GGML_FTRACE_FUSION_ON, NULL,
                                                   "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" };
    static const struct ggml_ftrace_fusion f_b = { "ssm_conv_add", "[[\"SSM_CONV\",\"ADD\"]]",
                                                   GGML_FTRACE_FUSION_OFF,
                                                   "opt-in: GGML_OPENCL_FUSE_CONV_ADD=1 turns it on",
                                                   "GGML_OPENCL_FUSE_CONV_ADD (default off; 1 turns it on)" };
    static const struct ggml_ftrace_fusion f_c = { "ngpt",
                                                   "[[\"RMS_NORM\",\"SCALE\",\"SUB\",\"MUL\",\"ADD\",\"RMS_NORM\",\"SCALE\"]]",
                                                   GGML_FTRACE_FUSION_DOWNGRADED,
                                                   "path=fallback reason=not-built what=ngpt_slerp", NULL };
    static const struct ggml_ftrace_fusion f_d = { NULL, "[[\"ADD\"]]", GGML_FTRACE_FUSION_ON, NULL, NULL };
    static const struct ggml_ftrace_fusion f_e = { "", "[[\"ADD\"]]", GGML_FTRACE_FUSION_ON, NULL, NULL };
    static const struct ggml_ftrace_fusion f_f = { "rms_norm_mul", "[[\"RMS_NORM\",\"MUL\"]]", GGML_FTRACE_FUSION_ON, NULL, NULL };
    static const struct ggml_ftrace_fusion f_g = { "no_chains", NULL, GGML_FTRACE_FUSION_ON, NULL, NULL };
    static const struct ggml_ftrace_fusion f_h = { "empty_chains", "", GGML_FTRACE_FUSION_ON, NULL, NULL };
    static const struct ggml_ftrace_fusion f_i = { "bad_state", "[[\"ADD\"]]", (enum ggml_ftrace_fusion_state) 7, NULL, NULL };
    static const struct ggml_ftrace_fusion f_j = { "no_reason", "[[\"ADD\"]]", GGML_FTRACE_FUSION_DOWNGRADED, NULL, NULL };
    static const struct ggml_ftrace_fusion f_k = { "empty_reason", "[[\"ADD\"]]", GGML_FTRACE_FUSION_DOWNGRADED, "", NULL };
    static const struct ggml_ftrace_fusion f_m = { "late", "[[\"ADD\"]]", GGML_FTRACE_FUSION_ON, NULL, NULL };

    ggml_ftrace_add_fusion(&f_a);
    ggml_ftrace_add_fusion(&f_b);
    ggml_ftrace_add_fusion(&f_c);
    ggml_ftrace_add_fusion(&f_d);
    ggml_ftrace_add_fusion(&f_e);
    ggml_ftrace_add_fusion(&f_f);
    ggml_ftrace_add_fusion(&f_g);
    ggml_ftrace_add_fusion(&f_h);
    ggml_ftrace_add_fusion(&f_i);
    ggml_ftrace_add_fusion(&f_j);
    ggml_ftrace_add_fusion(&f_k);
    ggml_ftrace_add_fusion(NULL);

    struct ggml_cgraph * g = make_graph(ctx);

    ggml_ftrace_begin_ubatch(4, 100);
    int r1 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_PREFILL) ? 1 : 0;

    ggml_ftrace_add_fusion(&f_m);        // after the header: the writer must refuse it

    ggml_ftrace_begin_ubatch(1, 104);
    int r2 = ggml_ftrace_structure_graph(g, GGML_FTRACE_PHASE_DECODE) ? 1 : 0;

    ggml_ftrace_close();

    std::printf("ggml ftrace fusions: enabled=%d returns %d %d\n", ggml_ftrace_config_env()->enabled, r1, r2);
    std::printf("ggml ftrace fusions: version %s %s\n", ggml_version(), ggml_commit());

    ggml_free(ctx);

    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--sequence") == 0) {
        return run_sequence();
    }

    if (argc > 1 && std::strcmp(argv[1], "--sequence-phases") == 0) {
        return run_phases();
    }

    if (argc > 1 && std::strcmp(argv[1], "--sequence-fusions") == 0) {
        return run_fusions();
    }

    test_config();
    test_phase();
    test_setter();
    test_ubatch();

    std::printf("ggml ftrace rules: %d checks, %d failed\n", g_checks, g_failed);

    return g_failed ? 1 : 0;
}
