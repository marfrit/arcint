// The MUL_MAT_ID arm choice (ggml-opencl-mul-mat-id.h), fed GPT-OSS 20B's ffn_down_exps node.
//
// GPT-OSS 20B's routed experts are Q5_0 (32 experts, 4 used, [2880, 2880, 32] per weight). A
// decode asks for one token, a prefill for 256. Q5_0 reaches the flat arm: the decode batch runs
// the flat matvec on the SoA planes (qs, qh, d), the prompt batch the int8 tile.
//
// The activation is [2880, 1, n_tok]: llama-graph reshapes cur to [n_embd, 1, n_tokens] before the
// experts' MUL_MAT_ID, and ggml_mul_mat_id puts the ids' token axis on the activation's ne[2].
// A node laid out with the tokens on ne[1] is not this model's node and does not exercise the
// prompt tile's `ne12 == n_tok` gate.
//
// T-R feeds the route predicate those shapes, T-S the real strides. T-L reads what a launch that
// no SoA arm took reports, one line a weight type, and its expectations are the code's own routes:
// q4_0, q5_0 and mxfp4 have no arm above the flat kernels, so a launch there is a take; q8_0 has
// two (the SoA q8_1 matvec below 16 tokens, the int8 prompt tile above), so a q8_0 launch that
// reaches the flat kernels is a downgrade. T-L also holds the code's side of that: the three arms
// stand above the flat section and the kq arm's type index holds none of the three types.
// T-K, T-C and T-P read the sources: the decode kernel exists and carries qh, the kernel list
// and the dispatch know it, and the int8 tile has its q5_0 variant.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-mul-mat-id.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

#ifndef MM_ID_OPENCL_SRC_PATH
#error "MM_ID_OPENCL_SRC_PATH is not defined"
#endif
#ifndef MM_ID_KERNELS_PATH
#error "MM_ID_KERNELS_PATH is not defined"
#endif

static std::string read_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool has(const std::string & hay, const char * needle) {
    return hay.find(needle) != std::string::npos;
}

// ggml_is_contiguous_m_n over all four dimensions, for a tensor whose strides were laid out in
// the usual order (ggml.c: next_nb starts at the type size and grows by each dimension's count)
static int contig(const int64_t * ne, const size_t * nb, size_t ts, int64_t blck) {
    size_t next_nb = ts;
    if (ne[0] != blck && nb[0] != next_nb) {
        return 0;
    }
    next_nb *= (size_t) (ne[0] / blck);
    for (int i = 1; i < 4; ++i) {
        if (ne[i] != 1 && nb[i] != next_nb) {
            return 0;
        }
        next_nb *= (size_t) ne[i];
    }
    return 1;
}

// one MUL_MAT_ID node: the routed expert weight, the activation, the ids, the destination
struct mm_id_node {
    int64_t ne0[4], ne1[4], ne2[4], ned[4];
    size_t  nb0[4], nb1[4], nb2[4], nbd[4];
    struct ggml_cl_mm_id_args a;

    // ne00 columns in, ne01 rows out, ne02 experts, n_used ids per token, n_tok tokens
    mm_id_node(enum ggml_type t0, int64_t ne00, int64_t ne01, int64_t ne02, int64_t n_used, int64_t n_tok) {
        const size_t  ts0  = ggml_type_size(t0);
        const int64_t blck = ggml_blck_size(t0);
        ne0[0] = ne00; ne0[1] = ne01; ne0[2] = ne02; ne0[3] = 1;
        nb0[0] = ts0;
        nb0[1] = nb0[0] * (size_t) (ne00 / blck);
        nb0[2] = nb0[1] * (size_t) ne01;
        nb0[3] = nb0[2] * (size_t) ne02;

        ne1[0] = ne00; ne1[1] = 1; ne1[2] = n_tok; ne1[3] = 1;
        nb1[0] = sizeof(float);
        nb1[1] = nb1[0] * (size_t) ne00;
        nb1[2] = nb1[1] * (size_t) ne1[1];
        nb1[3] = nb1[2] * (size_t) ne1[2];

        ne2[0] = n_used; ne2[1] = n_tok; ne2[2] = 1; ne2[3] = 1;
        nb2[0] = sizeof(int32_t);
        nb2[1] = nb2[0] * (size_t) n_used;
        nb2[2] = nb2[1] * (size_t) n_tok;
        nb2[3] = nb2[2];

        ned[0] = ne01; ned[1] = n_used; ned[2] = n_tok; ned[3] = 1;
        nbd[0] = sizeof(float);
        nbd[1] = nbd[0] * (size_t) ne01;
        nbd[2] = nbd[1] * (size_t) n_used;
        nbd[3] = nbd[2] * (size_t) n_tok;

        std::memset(&a, 0, sizeof(a));
        a.ts0    = t0;
        a.ts1    = GGML_TYPE_F32;
        a.ts2    = GGML_TYPE_I32;
        a.tsdst  = GGML_TYPE_F32;
        a.ne0    = ne0; a.nb0  = nb0;
        a.ne1    = ne1; a.nb1  = nb1;
        a.ne2    = ne2;
        a.ne_d   = ned; a.nb_d = nbd;
        a.type_size0 = ts0;
        a.nblk0      = ne00 * ne01 / blck;
        a.contig0    = contig(ne0, nb0, ts0, blck);
        a.contig1    = contig(ne1, nb1, sizeof(float), 1);
        a.kq_index   = -1;
    }
};

static const char * route_name(enum ggml_cl_mm_id_route r) {
    switch (r) {
        case GGML_CL_MM_ID_ROUTE_NONE:   return "none";
        case GGML_CL_MM_ID_ROUTE_FLOAT:  return "float";
        case GGML_CL_MM_ID_ROUTE_FLAT:   return "flat";
        case GGML_CL_MM_ID_ROUTE_KQ:     return "kq";
        case GGML_CL_MM_ID_ROUTE_ADRENO: return "adreno";
    }
    return "?";
}

//------------------------------------------------------------------------------
// T-R: the route for the model's node
//------------------------------------------------------------------------------
static void test_route(void) {
    const int64_t experts = 32, used = 4;

    {
        mm_id_node n(GGML_TYPE_Q5_0, 2880, 2880, experts, used, 1);
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_FLAT, "T-R decode: q5_0 experts, 1 token: route %s, want flat", route_name(r));
    }
    {
        mm_id_node n(GGML_TYPE_Q5_0, 2880, 2880, experts, used, 256);
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_FLAT, "T-R prefill: q5_0 experts, 256 tokens: route %s, want flat", route_name(r));
    }
    {
        // the Adreno MoE kernels keep Q5_0 where they are built
        mm_id_node n(GGML_TYPE_Q5_0, 2880, 2880, experts, used, 256);
        n.a.adreno_build = 1;
        n.a.adreno_moe   = 1;
        n.a.prec_bf16_or_f32 = 1;
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_NONE, "T-R adreno: q5_0 on the Adreno MoE arm: route %s, want none", route_name(r));
    }
    {
        // a strided activation is not the flat kernels' input
        mm_id_node n(GGML_TYPE_Q5_0, 2880, 2880, experts, used, 256);
        n.nb1[2] += sizeof(float);
        n.a.contig1 = contig(n.ne1, n.nb1, sizeof(float), 1);
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_NONE, "T-R strided: q5_0 with a strided activation: route %s, want none", route_name(r));
    }
    {
        // the real strides: the tokens sit on the activation's ne[2], so the prompt tile's
        // `ne12 == n_tok` gate reads the model's token axis and the route stays flat
        mm_id_node n(GGML_TYPE_Q5_0, 2880, 2880, experts, used, 256);
        CHECK(n.ne1[1] == 1 && n.ne1[2] == 256, "T-S: the node's activation is [%lld, %lld, %lld], not [2880, 1, 256]",
              (long long) n.ne1[0], (long long) n.ne1[1], (long long) n.ne1[2]);
        CHECK(n.nb1[1] == n.nb1[2], "T-S: a one-row activation's dims 1 and 2 do not share a stride");
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_FLAT, "T-S: q5_0 on the model's strides: route %s, want flat", route_name(r));
    }
    {
        // the quantizations that already have general support keep it
        const enum ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 };
        for (enum ggml_type t : types) {
            mm_id_node n(t, 2880, 2880, experts, used, 256);
            const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
            CHECK(r == GGML_CL_MM_ID_ROUTE_FLAT, "T-R regression: %s experts: route %s, want flat", ggml_type_name(t), route_name(r));
        }
    }
    {
        // no general support for the k-quants off Adreno
        mm_id_node n(GGML_TYPE_Q6_K, 2880, 2880, experts, used, 1);
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_NONE, "T-R q6_k: route %s, want none", route_name(r));
    }
    {
        // an f32 weight is the float arm, unchanged
        mm_id_node n(GGML_TYPE_F32, 2880, 2880, experts, used, 1);
        const enum ggml_cl_mm_id_route r = ggml_cl_mm_id_route(&n.a);
        CHECK(r == GGML_CL_MM_ID_ROUTE_FLOAT, "T-R f32: route %s, want float", route_name(r));
    }
}

//------------------------------------------------------------------------------
// T-L: what a launch no SoA arm took reports
//------------------------------------------------------------------------------
static void test_flat_report(void) {
    // the flat group's slots, and the type's own route beside them: the three without an arm
    // above take their per-type kernels, q8_0 has two arms above and they are its route
    const enum ggml_type flat[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 };
    const enum ggml_cl_mm_id_report want[] = {
        GGML_CL_MM_ID_REPORT_FLAT,          // q4_0: no kq index, no q8_1 arm
        GGML_CL_MM_ID_REPORT_FLAT,          // q5_0: the same
        GGML_CL_MM_ID_REPORT_DOWNGRADE,     // q8_0: the SoA q8_1 matvec or the int8 prompt tile was wanted
        GGML_CL_MM_ID_REPORT_FLAT,          // mxfp4: no kq index, no q8_1 arm
    };
    for (int i = 0; i < 4; ++i) {
        CHECK(ggml_cl_mm_id_flat_index(flat[i]) == i, "T-L: %s is not the flat group's slot %d", ggml_type_name(flat[i]), i);
        CHECK(ggml_cl_mm_id_report(flat[i], 1) == want[i],
              "T-L: %s on an Intel device reports %d, want %d", ggml_type_name(flat[i]),
              (int) ggml_cl_mm_id_report(flat[i], 1), (int) want[i]);
        CHECK(ggml_cl_mm_id_flat_owns_route(flat[i]) == (want[i] == GGML_CL_MM_ID_REPORT_FLAT),
              "T-L: %s's own-route answer does not match its report", ggml_type_name(flat[i]));
    }

    // the evidence in the dispatch itself: the arms a flat-group type reaches stand above the
    // flat section, and the kq arm's type index is what leaves q4_0, q5_0 and mxfp4 without one
    {
        const std::string src = read_text(MM_ID_OPENCL_SRC_PATH);
        const size_t p_report = src.find("ggml_cl_mm_id_report(src0->type");
        const char * arms[] = { "ggml_cl_mul_mat_id_kq(backend_ctx", "ggml_cl_mul_mat_id_q8_0(backend_ctx",
                                "ggml_cl_mul_mat_id_q8_0_prompt(backend_ctx" };
        CHECK(p_report != std::string::npos, "T-L: the dispatch does not ask the predicate what to report");
        for (const char * a : arms) {
            const size_t at = src.find(a);
            CHECK(at != std::string::npos, "T-L: the dispatch does not call %s", a);
            CHECK(at != std::string::npos && p_report != std::string::npos && at < p_report,
                  "T-L: %s does not stand above the flat section (arm %zu, report %zu)", a, at, p_report);
        }
        const size_t kq_types = src.find("static int ggml_cl_kq_type_index(ggml_type t) {");
        CHECK(kq_types != std::string::npos, "T-L: the kq arm's type index is not in the dispatch");
        const std::string kq_body = src.substr(kq_types, 2048);
        for (const char * own : { "GGML_TYPE_Q4_0", "GGML_TYPE_Q5_0", "GGML_TYPE_MXFP4" }) {
            CHECK(kq_body.find(own) == std::string::npos,
                  "T-L: %s has an index in the kq arm, so the flat kernels are not its route", own);
        }
    }
    {
        // q5_0 experts of a decode step and of a 256-token prefill are the same line
        mm_id_node n(GGML_TYPE_Q5_0, 2880, 2880, 32, 4, 1);
        CHECK(ggml_cl_mm_id_report(n.a.ts0, 1) == GGML_CL_MM_ID_REPORT_FLAT,
              "T-L decode: q5_0 reports %d, want the flat group (1)", (int) ggml_cl_mm_id_report(n.a.ts0, 1));
    }
    {
        // the Adreno-only group off Adreno has a shape gate, not the flat kernels' one
        const enum ggml_type other[] = { GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K };
        for (enum ggml_type t : other) {
            CHECK(ggml_cl_mm_id_flat_index(t) == -1, "T-L: %s reads as a flat group type", ggml_type_name(t));
            CHECK(ggml_cl_mm_id_report(t, 1) == GGML_CL_MM_ID_REPORT_DOWNGRADE,
                  "T-L: %s reports %d, want a downgrade (2)", ggml_type_name(t), (int) ggml_cl_mm_id_report(t, 1));
        }
    }
    {
        // off Intel the SoA arms are the last word: the dispatch prints nothing
        CHECK(ggml_cl_mm_id_report(GGML_TYPE_Q5_0, 0) == GGML_CL_MM_ID_REPORT_NONE, "T-L: q5_0 reports a line off Intel");
    }

    // the wiring: the report decides the line, and the take's line comes first
    const std::string src = read_text(MM_ID_OPENCL_SRC_PATH);
    CHECK(has(src, "ggml_cl_mm_id_report(src0->type"), "T-L: the dispatch does not ask the predicate what to report");
    const size_t p_taken = src.find("TAKEN src=opencl op=MUL_MAT_ID type=%s path=flat k=%d");
    const size_t p_gen   = src.find("op=MUL_MAT_ID type=%s k=%d path=generic reason=no-fast-path");
    CHECK(p_taken != std::string::npos, "T-L: the dispatch has no TAKEN line for the flat group");
    CHECK(p_gen != std::string::npos && p_taken != std::string::npos && p_taken < p_gen,
          "T-L: the take's line does not stand before the generic line (taken %zu, generic %zu)", p_taken, p_gen);
}

//------------------------------------------------------------------------------
// T-K / T-C / T-P: the sources
//------------------------------------------------------------------------------
static void test_sources(void) {
    const std::string src     = read_text(MM_ID_OPENCL_SRC_PATH);
    const std::string cmake   = read_text(std::string(MM_ID_KERNELS_PATH) + "/../CMakeLists.txt");
    const std::string mv      = read_text(std::string(MM_ID_KERNELS_PATH) + "/mul_mv_id_q5_0_f32_8x_flat.cl");
    const std::string tile    = read_text(std::string(MM_ID_KERNELS_PATH) + "/mul_mm_kq_i8.cl");

    CHECK(!src.empty(), "T-C: %s is empty", MM_ID_OPENCL_SRC_PATH);
    CHECK(has(src, "ggml_cl_mm_id_route(&a)"), "T-C: supports_op MUL_MAT_ID does not call the route predicate");
    CHECK(has(cmake, "mul_mv_id_q5_0_f32_8x_flat"), "T-C: the kernel list does not carry mul_mv_id_q5_0_f32_8x_flat");
    CHECK(has(src, "kernel_mul_mv_id_q5_0_f32_8x_flat"), "T-C: the dispatch has no kernel_mul_mv_id_q5_0_f32_8x_flat");
    CHECK(has(src, "kernel_mul_mm_id_q5_0_i8"), "T-P: the tile program has no kernel_mul_mm_id_q5_0_i8");
    CHECK(has(src, "ggml_cl_mul_mat_id_q5_0_prompt"), "T-P: no host entry routes q5_0 to the int8 tile");

    CHECK(!mv.empty(), "T-K: mul_mv_id_q5_0_f32_8x_flat.cl is missing");
    CHECK(has(mv, "kernel void kernel_mul_mv_id_q5_0_f32_8x_flat("), "T-K: the decode kernel is not named kernel_mul_mv_id_q5_0_f32_8x_flat");
    CHECK(has(mv, "qh") && has(mv, "- 16"), "T-K: the decode kernel does not unpack qh and the -16 bias");

    CHECK(has(tile, "kernel_mul_mm_id_q5_0_i8"), "T-P: the int8 tile has no q5_0 variant");
    CHECK(has(tile, "kernel_mul_mm_id_q8_0_i8"), "T-P: the int8 tile lost its q8_0 variant");
}

int main(void) {
    test_route();
    test_flat_report();
    test_sources();

    std::printf("%d checks, %d failed\n", g_ok + g_bad, g_bad);
    return g_bad == 0 ? 0 : 1;
}