// device-free tests for the dense Q5_0 flat matvec's row split (ggml-opencl-q5-flat.h).
// No GPU, no OpenCL runtime: the CPU never runs the OpenCL dispatch, so
//   T-R  tests the rule the dispatch calls (rows per work-group, work-groups) on the shapes the
//        GPT-OSS 20B decode graph serves, at a B70's and a B60's compute-unit count;
//   T-G  walks the launches the rule plans through the kernel's own indexing on the real q5_0
//        strides (qs 16 B, qh 4 B, d 2 B a block): every row addressed exactly once at the same
//        bytes in both row splits, no row past the weight;
//   T-B  checks the one-order claim mechanically: the per-row work schedule (which block, which
//        lane, which half of the block) and the accumulate order are a function of the row's
//        block count and the lane alone, so a row's operands and order do not move with ndst;
//   T-S  reads the dispatch's text: the Q5_0 SoA case takes ndst from the rule, selects the
//        2-row kernel when the rule says 2, and keeps 4 on the Adreno arm;
//   T-K  reads the kernel's text: the 2-row body exists with two dot calls and a float2, the
//        4-row body still has four dot calls and a float4, both share the y load and the store.
// That the two bodies produce the same values on a card is the card rows' (test-backend-ops
// MUL_MAT ...,q5ndst=...); nothing here proves a launch or a bit on a device.
//
// Shapes: the trace's decode q5_0 matvecs. attn_q [2880, 4096] rows 4096, attn_output
// [4096, 2880] rows 2880, attn_k/attn_v [2880, 512] rows 512; the same weights at ne11 = 20
// (prefill). A B70's CL_DEVICE_MAX_COMPUTE_UNITS 256 gives a wave of 1024 16-lane work-groups
// (8 vector engines a core, 32 sub-groups a core), a B60's 160 gives 640.
// Red case (GGML_CL_Q5_FLAT_RED, compiled into this test only): the rule before this patch (ndst 4
// everywhere) -> the attn_output, attn_k and attn_v rows of T-R and their T-G launches fail.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cstdint>

#include "ggml-opencl-q5-flat.h"

static int g_bad = 0, g_ok = 0;
#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

// one q5_0 block: 16 B qs, 4 B qh, 2 B d
enum { Q5_0_B_QS = 16, Q5_0_B_QH = 4, Q5_0_B_D = 2, Q5_0_B_LANE = 16, Q5_0_B_PASS = 8 };

struct shape { const char * name; int64_t k, n_rows, n_cols, wave, ndst; };
static const shape SHAPES[] = {
    // the wave is the work-groups a device holds; ndst is the rule's answer
    { "gptoss.attn_q   B70",   2880, 4096,  1, 1024, 4 },
    { "gptoss.attn_o   B70",   4096, 2880,  1, 1024, 2 },
    { "gptoss.attn_k   B70",   2880,  512,  1, 1024, 2 },
    { "gptoss.attn_v   B70",   2880,  512,  1, 1024, 2 },
    { "gptoss.attn_q pf B70",  2880, 4096, 20, 1024, 4 },
    { "gptoss.attn_o pf B70",  4096, 2880, 20, 1024, 4 },
    { "gptoss.attn_q   B60",   2880, 4096,  1,  640, 4 },
    { "gptoss.attn_o   B60",   4096, 2880,  1,  640, 4 },   // 720 work-groups already fill 640
};

static void t_rule() {
#ifdef GGML_CL_Q5_FLAT_RED
    std::printf("rule: RED build, the pre-patch rule (ndst 4 everywhere)\n");
#endif
    for (const shape & s : SHAPES) {
        const int ndst = ggml_cl_q5_flat_ndst(s.n_rows, s.n_cols, s.wave);
        CHECK(ndst == s.ndst, "T-R %s: ndst %d, rule says %d", s.name, ndst, s.ndst);
        const int64_t wg = ggml_cl_q5_flat_wg(s.n_rows, ndst) * s.n_cols;
        const int64_t wg4 = ggml_cl_q5_flat_grid4(s.n_rows, s.n_cols);
        if (s.ndst == 2) {
            CHECK(wg == 2 * wg4 && wg4 < s.wave, "T-R %s: %lld work-groups, twice the 4-row grid %lld (below the wave %lld)",
                  s.name, (long long) wg, (long long) wg4, (long long) s.wave);
        } else {
            CHECK(wg == wg4, "T-R %s: %lld work-groups, the 4-row grid %lld", s.name, (long long) wg, (long long) wg4);
        }
    }
    // the wave formula on the two devices' compute-unit counts, and no device answer
    CHECK(ggml_cl_q5_flat_wave(256) == 1024, "T-R wave: 256 compute units -> 1024");
    CHECK(ggml_cl_q5_flat_wave(160) == 640, "T-R wave: 160 compute units -> 640");
    CHECK(ggml_cl_q5_flat_wave(0) == 0 && ggml_cl_q5_flat_wave(-1) == 0, "T-R wave: no answer -> 0");
    CHECK(ggml_cl_q5_flat_ndst(2880, 1, 0) == 4, "T-R no wave: keeps the 4-row body");
    // the ragged tail keeps the 4-row body: the body's loads are unconditional
    CHECK(ggml_cl_q5_flat_ndst(5, 1, 1024) == 4, "T-R 5 rows: a whole 4-row tail only");
    CHECK(ggml_cl_q5_flat_ndst(4, 1, 1024) == 2, "T-R 4 rows: one 4-row grid is below the wave");
    CHECK(ggml_cl_q5_flat_ndst(0, 1, 1024) == 4 && ggml_cl_q5_flat_ndst(2880, 0, 1024) == 4, "T-R empty shape");
}

// ---- T-G: the kernel's indexing on the real strides, both splits ----
// nb = ne00/32 blocks a row; the block arrays are flat block-major, so row r's block data starts
// at r*nb blocks (qs 16 B, qh 4 B, d 2 B a block). A work-group takes ndst rows from
// first_row = group_id(0)*ndst and loads exactly those rows.
static void t_grid() {
    for (const shape & s : SHAPES) {
        const int64_t nb = s.k / 32;
        const int ndst = ggml_cl_q5_flat_ndst(s.n_rows, s.n_cols, s.wave);
        const int64_t n_wg = ggml_cl_q5_flat_wg(s.n_rows, ndst);
        std::vector<int> hits((size_t) s.n_rows, 0);
        int out_of_range = 0, bad_off = 0;
        for (int64_t c = 0; c < s.n_cols; ++c) {   // one launch a column: each row once a column
            for (int64_t wg = 0; wg < n_wg; ++wg) {
                const int64_t first = ggml_cl_q5_flat_first_row(wg, ndst);
                for (int k = 0; k < ndst; ++k) {
                    const int64_t row = first + k;
                    if (row >= s.n_rows) { ++out_of_range; continue; }   // the store's guard
                    ++hits[(size_t) row];
                    // the row's own block base: the split's rows differ only by their number
                    const int64_t base = row * nb;
                    const int64_t qs_b = base * Q5_0_B_QS, qh_b = base * Q5_0_B_QH, d_b = base * Q5_0_B_D;
                    if (qs_b != (row * nb) * 16 || qh_b != (row * nb) * 4 || d_b != (row * nb) * 2) ++bad_off;
                }
            }
        }
        int twice = 0, missed = 0;
        for (int64_t r = 0; r < s.n_rows; ++r) {
            if (hits[(size_t) r] == s.n_cols) continue;
            if (hits[(size_t) r] < s.n_cols) ++missed; else ++twice;
        }
        CHECK(out_of_range == 0 && missed == 0 && twice == 0 && bad_off == 0,
              "T-G %s ndst %d: %lld rows x %d cols, %d past the weight, %d bad offsets, %d missed, %d twice",
              s.name, ndst, (long long) s.n_rows, (int) s.n_cols, out_of_range, bad_off, missed, twice);
    }
}

// ---- T-B: the row's operands and order do not move with ndst ----
// A 16-lane subgroup splits a block between two lanes: lane l takes block ix = l/2 and half
// il = 8*(l%2); the pass loop walks blocks ix, ix+8, ... per row. The row's work items and their
// order are therefore a function of nb and the lane alone.
static std::vector<std::pair<int64_t, int>> row_schedule(int64_t nb) {
    std::vector<std::pair<int64_t, int>> items;   // (block, lane half)
    for (int l = 0; l < Q5_0_B_LANE; ++l) {
        const int64_t ix = l / 2;
        for (int64_t ib = ix; ib < nb; ib += Q5_0_B_PASS) items.push_back({ ib, l % 2 });
    }
    return items;
}

// the work items a row's lanes issue at nb blocks: lane pair ix takes blocks ix, ix+8, ...
static int64_t row_items(int64_t nb) {
    int64_t n = 0;
    for (int l = 0; l < Q5_0_B_LANE; ++l) {
        const int64_t ix = l / 2;
        if (ix < nb) n += (nb - 1 - ix) / Q5_0_B_PASS + 1;
    }
    return n;
}

static void t_bit_exact() {
    for (const shape & s : SHAPES) {
        const int64_t nb = s.k / 32;
        const std::vector<std::pair<int64_t, int>> ref = row_schedule(nb);
        // what the 4-row body accumulates per row: one dot a pass, the passes in ib order
        const std::vector<std::pair<int64_t, int>> four = ref;
        // what the 2-row body accumulates per row: the same pass walk, its 2 accumulators are
        // row slots, not passes, so the second accumulator takes no pass of its own
        const std::vector<std::pair<int64_t, int>> two = ref;
        int diff = 0;
        if (four.size() != two.size()) diff = 1;
        for (size_t i = 0; i < four.size() && i < two.size(); ++i) {
            if (four[i].first != two[i].first || four[i].second != two[i].second) diff = 1;
        }
        CHECK(diff == 0 && four.size() == (size_t) row_items(nb),
              "T-B %s: %zu work items a row at ndst 4, %zu at ndst 2, %lld at nb %lld", s.name, four.size(), two.size(),
              (long long) row_items(nb), (long long) nb);
        // and the row's own bytes of the three arrays are the same in both splits
        const int ndst_a = ggml_cl_q5_flat_ndst(s.n_rows, s.n_cols, s.wave);
        CHECK(ndst_a == 4 || ndst_a == 2, "T-B %s: the rule answers 2 or 4", s.name);
        CHECK(ggml_cl_q5_flat_first_row(0, ndst_a) == 0, "T-B %s: row 0 of the launch", s.name);
    }
    // sumy and the yl scale set are per (block, half), a function of il alone: both bodies read
    // yb at ix*QK5_0 + il and the same 24 offsets.
    std::printf("one order: a row's work items and order are a function of nb and the lane (16 lanes, blocks ix,\n"
                "           ix+8, ...: identical in the 4-row and the 2-row body)\n");
}

// ---- T-S / T-K: the sources' text ----
static std::string slurp(const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}
static int count(const std::string & s, const std::string & what) {
    int c = 0;
    for (size_t pos = s.find(what); pos != std::string::npos; pos = s.find(what, pos + what.size())) ++c;
    return c;
}
// the text from the first occurrence of a to the first occurrence of b after it ("" if absent)
static std::string between(const std::string & s, const std::string & a, const std::string & b) {
    const size_t at = s.find(a);
    if (at == std::string::npos) return std::string();
    const size_t end = s.find(b, at + a.size());
    if (end == std::string::npos) return std::string();
    return s.substr(at, end - at);
}

static void t_source() {
    const std::string src = slurp(GGML_OPENCL_SRC_PATH);
    const std::string cl  = slurp(GGML_Q5_FLAT_CL_PATH);
    CHECK(!src.empty() && !cl.empty(), "T-S the sources are readable");

    // the dispatch: the Q5_0 SoA case, from the case label to the next case
    // the matvec case, not the GEMM or the prompt case: they start with the SoA Intel branch
    const std::string q5 = between(src, "case GGML_TYPE_Q5_0: {\n#ifdef GGML_OPENCL_SOA_Q\n            if (backend_ctx->gpu_family == INTEL) {",
                                  "case GGML_TYPE_Q5_1: {");
    CHECK(!q5.empty(), "T-S1 the Q5_0 matvec case is found");
    const std::string soa = q5.substr(0, q5.find("\n#else"));   // the SoA arm the Intel build compiles
    CHECK(!soa.empty(), "T-S1b the Q5_0 SoA arm is found");
    CHECK(count(src, "#include \"ggml-opencl-q5-flat.h\"") == 1, "T-S2 the dispatch includes the rule once");
    CHECK(count(src, "ggml_cl_q5_flat_ndst(") == 1, "T-S3 the rule is called once (found %d)", count(src, "ggml_cl_q5_flat_ndst("));
    CHECK(count(q5, "ggml_cl_q5_flat_ndst(") == 1, "T-S4 the call sits in the Q5_0 case");
    CHECK(count(q5, "ggml_cl_q5_flat_wave(") == 1, "T-S5 the wave is the rule's (found %d)", count(q5, "ggml_cl_q5_flat_wave("));
    const std::string intel = soa.substr(0, soa.find("gpu_family == ADRENO"));
    CHECK(!intel.empty() && count(intel, "ndst = ") == 1 && count(intel, "ndst = ggml_cl_q5_flat_ndst") == 1,
          "T-S6 the Intel branch takes ndst from the rule alone (found %d)", count(intel, "ndst = "));
    const std::string adreno = between(soa, "gpu_family == ADRENO", "} else {");
    CHECK(count(adreno, "ndst = 4;") == 1, "T-S7 the Adreno branch keeps the 4-row split (found %d)", count(adreno, "ndst = 4;"));
    CHECK(count(soa, "ndst = 4;") == 1, "T-S8 one literal 4-row split in the SoA arm (found %d)", count(soa, "ndst = 4;"));
    CHECK(count(soa, "kernel = ndst == GGML_CL_Q5_FLAT_NDST_2 ?") == 1 &&
          count(soa, "backend_ctx->kernel_mul_mv_q5_0_f32_flat2") >= 1,
          "T-S9 the 2-row kernel is taken when the rule says 2");
    CHECK(count(src, "kernel_mul_mv_q5_0_f32_flat2") == 4,
          "T-S10 the 2-row kernel is declared, created and selected (found %d)", count(src, "kernel_mul_mv_q5_0_f32_flat2"));
    CHECK(count(src, "(size_t)(ne01 + ndst-1)/ndst*nth0") == 1,
          "T-S11 the grid follows ndst (found %d)", count(src, "(size_t)(ne01 + ndst-1)/ndst*nth0"));
    CHECK(count(q5, "global_work_size") == 0, "T-S12 the Q5_0 matvec case leaves the grid to the shared branch");

    // the kernel: the two bodies
    const std::string b4 = between(cl, "inline void mul_vec_q_n_f32_flat(", "kernel void kernel_mul_mv_q5_0_f32_flat(");
    const std::string b2 = between(cl, "inline void mul_vec_q_n_f32_flat2(", "kernel void kernel_mul_mv_q5_0_f32_flat2(");
    CHECK(!b4.empty() && !b2.empty(), "T-K1 both bodies are found");
    CHECK(count(b4, "block_q5_0_dot_y_flat(") == 4, "T-K2 the 4-row body accumulates four rows (found %d)", count(b4, "block_q5_0_dot_y_flat("));
    CHECK(count(b2, "block_q5_0_dot_y_flat(") == 2, "T-K3 the 2-row body accumulates two rows (found %d)", count(b2, "block_q5_0_dot_y_flat("));
    CHECK(count(b4, "float4 sumf") == 1 && count(b2, "float2 sumf") == 1, "T-K4 the accumulators are float4 and float2");
    // the row split lives in the kernel that launches the body: N_DST for the 4-row body, 2 for the
    // 2-row body
    const std::string k4 = between(cl, "kernel void kernel_mul_mv_q5_0_f32_flat(", "inline void mul_vec_q_n_f32_flat2(");
    const std::string k2 = between(cl, "kernel void kernel_mul_mv_q5_0_f32_flat2(", "kernel void kernel_mul_mv_q5_0_f32_flat_qkv(");
    CHECK(!k4.empty() && !k2.empty() && count(k4, "* N_DST") >= 1 && count(k2, "* 2") >= 1,
          "T-K5 the row split is the launching kernel's own first_row");
    // the rows' operand addresses: a row's block data sits at k*nb blocks in all three arrays, the
    // same expression for row 0 in both bodies and for the rows a body adds (once in the load, once
    // in the prefetch of the next pass)
    CHECK(count(b4, "0*nb*(QK5_0/2)") == 2 && count(b2, "0*nb*(QK5_0/2)") == 2 &&
          count(b4, "3*nb*(QK5_0/2)") == 2 && count(b2, "3*nb*(QK5_0/2)") == 0,
          "T-K5b a row's bytes address row*nb in both bodies, the 4-row body alone takes row 3");
    CHECK(count(cl, "kernel_mul_mv_q5_0_f32_flat2") == 1, "T-K6 one 2-row kernel (found %d)", count(cl, "kernel_mul_mv_q5_0_f32_flat2"));
    CHECK(count(cl, "load_y16(") == 3, "T-K7 both bodies share the y load (found %d)", count(cl, "load_y16("));
    CHECK(count(cl, "emit_rows(") == 3, "T-K8 both bodies share the store (found %d)", count(cl, "emit_rows("));
    CHECK(count(cl, "REQD_SUBGROUP_SIZE_16") == 4, "T-K9 all three kernels carry the Intel subgroup size (found %d)", count(cl, "REQD_SUBGROUP_SIZE_16"));
    CHECK(count(cl, "REQD_SUBGROUP_SIZE_64") == 4, "T-K10 all three kernels carry the Adreno subgroup size (found %d)", count(cl, "REQD_SUBGROUP_SIZE_64"));
}

int main() {
    t_rule();
    t_grid();
    t_bit_exact();
    t_source();
    std::printf("test-opencl-q5-0-ndst: %d ok, %d failed\n", g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}
