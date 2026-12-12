// 0441: device-free tests for the F32 product of K = 16 on kernel_mul_mm_f32_f32_k16 (ggml-opencl-f32-k16.h).
// No GPU, no OpenCL runtime: the CPU never runs the OpenCL dispatch, so
//   T-R  tests the rule the dispatch calls (does the K = 16 kernel take the product) on Inkling 2's relative-position
//        table at the token counts a step has, and on the rule's edges, against an independent statement of it;
//   T-E  runs the launch the rule plans (rows and column groups) through a C++ transcription of the kernel's indexing
//        (kernels/mul_mm_f32_f32_k16.cl: kernel_mul_mm_f32_f32_k16, a lane a row, 8 columns a work-item, a column's 16
//        values a subgroup block read) on integer data whose sums are exact in float, against the exact product: every output written, every value right;
//   T-B  the rounding claim at the transcriptions: on random floats the K = 16 kernel's outputs are bit-identical to
//        a transcription of ggml's tiled GEMM (kernel_mul_mm_f32_f32_l4_lm: 64 x 64 tiles, 128 lanes of 4 x 8
//        outputs, local-memory staging, one BK = 16 block), mad taken as a fused multiply-add in both;
//   T-S  reads the dispatch's and the kernel's text: the rule and the launch are called once, the arm sits where the
//        tiled GEMM is launched for an F32 src0 and before its DOWNGRADE call, the kernel is a program of its own (Intel
//        with a required subgroup size only, a failed build leaves the tiled GEMM), and both kernels keep the k
//        order the rounding claim rests on.
// That the kernel computes these values on a card is the card rows' (test-backend-ops MUL_MAT ...,f32k16=...);
// nothing here proves a launch or a bit on a device.
//
// Shapes: Inkling 2 Mini (the GGUF header: relative_length 16, relative_extent 1,024, the SWA window 1,024, 24 heads):
// src0 = the padded bias table [16, 1,025], src1 = Rcur [16, 24, tokens] flattened to [16, 24 x tokens]; 1, 4 (a verify
// step at three drafts) and 1,024 tokens (a prompt batch). Edges: 256 rows (taken), 255 (not), 17 columns (a
// remainder of one), K = 8 (the tiny-K arm's), 32 and 64 (not), a 3-D src0 or src1, a non-contiguous src0, src1 off
// the 16-byte alignment.
// Red cases (GGML_CL_F32_K16_RED, compiled into this test only): 1 the rule before 0441 -> the Inkling rows of T-R and
// T-E fail; 2 the launch covers whole groups of 8 columns -> T-E fails on 17 columns (one unwritten); 3 the row bound
// dropped -> T-R fails on 255 rows. Run against the sources before 0441, T-S fails.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cstdint>

#include "ggml-opencl-f32-k16.h"

static int g_bad = 0, g_ok = 0;
#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

struct prod {
    const char * name;
    ggml_cl_f32_k16_shape s;
    bool want;      // the independent statement of the rule, written per row
};

// a 2-D contiguous product K x rows times K x cols, aligned
static ggml_cl_f32_k16_shape mk(int64_t k, int64_t m, int64_t n) {
    return ggml_cl_f32_k16_shape{ k, m, 1, 1, k, n, 1, 1, m, n, 1, 1, true, true, true, 0, 0 };
}

static std::vector<prod> products() {
    std::vector<prod> p;
    // Inkling 2 Mini's relative-position table at 1, 4 and 1,024 tokens: 24, 96 and 24,576 columns, 1,025 rows
    p.push_back({ "inkling.rel_table.t1",    mk(16, 1025, 24),    true });
    p.push_back({ "inkling.rel_table.t4",    mk(16, 1025, 96),    true });
    p.push_back({ "inkling.rel_table.t1024", mk(16, 1025, 24576), true });
    p.push_back({ "edge.rows256",            mk(16, 256, 17),     true });
    p.push_back({ "edge.cols17",             mk(16, 1025, 17),    true });
    p.push_back({ "edge.rows255",            mk(16, 255, 96),     false });
    p.push_back({ "edge.k8",                 mk(8, 1025, 96),     false });
    p.push_back({ "edge.k32",                mk(32, 1025, 96),    false });
    p.push_back({ "edge.k64",                mk(64, 1025, 96),    false });
    { ggml_cl_f32_k16_shape s = mk(16, 1025, 24); s.ne12 = 4; s.nd2 = 4;  p.push_back({ "edge.src1_3d", s, false }); }
    { ggml_cl_f32_k16_shape s = mk(16, 1025, 24); s.ne02 = 4; s.ne12 = 4; s.nd2 = 4; p.push_back({ "edge.src0_3d", s, false }); }
    { ggml_cl_f32_k16_shape s = mk(16, 1025, 96); s.cont0 = false;        p.push_back({ "edge.src0_strided", s, false }); }
    { ggml_cl_f32_k16_shape s = mk(16, 1025, 96); s.off1 = 4;             p.push_back({ "edge.src1_offset4", s, false }); }
    { ggml_cl_f32_k16_shape s = mk(16, 1025, 96); s.nd0 = 1024;           p.push_back({ "edge.dst_rows", s, false }); }
    return p;
}

// ---- T-R: the route ----
static void t_route() {
    for (const prod & p : products()) {
        const bool got = ggml_cl_f32_k16_take(p.s);
        CHECK(got == p.want, "T-R %s: %s, want %s", p.name, got ? "taken" : "not taken", p.want ? "taken" : "not taken");
        if (got) {
            const size_t rows = ggml_cl_f32_k16_rows_global(p.s.ne01), groups = ggml_cl_f32_k16_col_groups(p.s.ne11);
            CHECK(rows % 64 == 0 && rows >= (size_t) p.s.ne01 && rows < (size_t) p.s.ne01 + 64,
                  "T-R %s: %zu row lanes for %lld rows", p.name, rows, (long long) p.s.ne01);
            CHECK(groups * 8 >= (size_t) p.s.ne11 && groups * 8 < (size_t) p.s.ne11 + 8,
                  "T-R %s: %zu column groups for %lld columns", p.name, groups, (long long) p.s.ne11);
        }
    }
}

// ---- the kernels' transcriptions (mad as a fused multiply-add) ----
// kernel_mul_mm_f32_f32_k16: work-item (r, g) for r < rows_global, g < col_groups; r >= ne01 returns; columns
// c = 8g .. min(8g + 8, ne11) - 1, column c the block of 16 values at 16c (a full group's 128 values one block read of
// 8, a remainder's a block read a column: the same addresses, no value past column ne11 - 1 read);
// s = mad(a[r][k], b[c][k], s) for k = 0..15 from 0; dst[c * stride_d + r] = s.
static void emu_k16(const std::vector<float> & a, const std::vector<float> & b, std::vector<float> & d,
                    int64_t M, int64_t N, size_t rows, size_t groups) {
    for (size_t g = 0; g < groups; ++g) {
        for (size_t r = 0; r < rows; ++r) {
            if ((int64_t) r >= M) continue;
            const int64_t c0 = (int64_t) g * 8, c1 = c0 + 8 < N ? c0 + 8 : N;
            for (int64_t c = c0; c < c1; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) s = std::fma(a[r * 16 + k], b[(size_t) c * 16 + k], s);
                d[(size_t) c * M + r] = s;
            }
        }
    }
}

// kernel_mul_mm_f32_f32_l4_lm at K = 16 as the generic dispatch launches it: work-groups (ir, ic) over
// CEIL(M / 64) x CEIL(N / 64), 128 lanes, lane tid computes rows ir*64 + (tid % 16)*4 + 0..3 and columns
// ic*64 + (tid / 16)*8 + 0..7; buf_a / buf_b hold the tile's 16 k values (zero past the edges); for i = 0..15
// sums[cc*4 + cr] = mad(buf_a[i][row], buf_b[i][col], sums[...]); then the in-range outputs are stored.
static void emu_tiled(const std::vector<float> & a, const std::vector<float> & b, std::vector<float> & d, int64_t M, int64_t N) {
    const int64_t BM = 64, BN = 64, BK = 16, TM = 4, TN = 8;
    for (int64_t ir = 0; ir < (M + BM - 1) / BM; ++ir) {
        for (int64_t ic = 0; ic < (N + BN - 1) / BN; ++ic) {
            std::vector<float> buf_a((size_t) (BM * BK)), buf_b((size_t) (BN * BK));
            for (int64_t l = 0; l < BM; ++l)
                for (int64_t k = 0; k < BK; ++k)
                    buf_a[(size_t) (k * BM + l)] = ir * BM + l < M ? a[(size_t) ((ir * BM + l) * 16 + k)] : 0.0f;
            for (int64_t l = 0; l < BN; ++l)
                for (int64_t k = 0; k < BK; ++k)
                    buf_b[(size_t) (k * BN + l)] = ic * BN + l < N ? b[(size_t) ((ic * BN + l) * 16 + k)] : 0.0f;
            for (int tid = 0; tid < 128; ++tid) {
                const int th_r = tid % (int) (BM / TM), th_c = tid / (int) (BM / TM);
                float sums[TM * TN] = {};
                for (int64_t i = 0; i < BK; ++i)
                    for (int cc = 0; cc < TN; ++cc)
                        for (int cr = 0; cr < TM; ++cr)
                            sums[cc * TM + cr] = std::fma(buf_a[(size_t) (i * BM + th_r * TM + cr)], buf_b[(size_t) (i * BN + th_c * TN + cc)], sums[cc * TM + cr]);
                const int64_t dr = ir * BM + th_r * TM, dc = ic * BN + th_c * TN;
                for (int cc = 0; cc < TN; ++cc)
                    for (int cr = 0; cr < TM; ++cr)
                        if (dr + cr < M && dc + cc < N) d[(size_t) ((dc + cc) * M + dr + cr)] = sums[cc * TM + cr];
            }
        }
    }
}

static uint32_t g_seed = 20261209u;
static uint32_t rnd32() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed; }
static int rnd(int lo, int hi) { return lo + (int) ((rnd32() >> 8) % (uint32_t) (hi - lo + 1)); }

// ---- T-E: the planned launch through the kernel's indexing ----
static void t_emulate() {
    for (const prod & p : products()) {
        if (!p.want) continue;                       // the K = 16 kernel's products only
        const ggml_cl_f32_k16_shape & s = p.s;
        if (s.ne11 > 4096) continue;                 // the prompt batch's 24,576 columns: T-R covers its launch
        CHECK(ggml_cl_f32_k16_take(s), "T-E %s: not on the K = 16 kernel (the tiled GEMM's)", p.name);
        if (!ggml_cl_f32_k16_take(s)) continue;
        std::vector<float> a((size_t) (s.ne01 * 16)), b((size_t) (s.ne11 * 16)), d((size_t) (s.ne01 * s.ne11), NAN);
        for (float & v : a) v = (float) rnd(-64, 64);
        for (float & v : b) v = (float) rnd(-64, 64);
        emu_k16(a, b, d, s.ne01, s.ne11, ggml_cl_f32_k16_rows_global(s.ne01), ggml_cl_f32_k16_col_groups(s.ne11));
        int64_t wrong = 0, unwritten = 0, first_c = -1;
        for (int64_t c = 0; c < s.ne11; ++c)
            for (int64_t r = 0; r < s.ne01; ++r) {
                int64_t ref = 0;
                for (int k = 0; k < 16; ++k) ref += (int64_t) a[(size_t) (r * 16 + k)] * (int64_t) b[(size_t) (c * 16 + k)];
                const float got = d[(size_t) (c * s.ne01 + r)];
                if (std::isnan(got)) { ++unwritten; if (first_c < 0) first_c = c; }
                else if ((double) got != (double) ref) { ++wrong; if (first_c < 0) first_c = c; }
            }
        CHECK(wrong == 0 && unwritten == 0, "T-E %s: %lld wrong, %lld unwritten, first bad column %lld",
              p.name, (long long) wrong, (long long) unwritten, (long long) first_c);
    }
}

// ---- T-B: the K = 16 kernel against the tiled GEMM, bitwise, on random floats ----
static void t_bits() {
    const int64_t shapes[][2] = { { 1025, 96 }, { 1025, 24 }, { 256, 17 } };
    for (const auto & sh : shapes) {
        const int64_t M = sh[0], N = sh[1];
        std::vector<float> a((size_t) (M * 16)), b((size_t) (N * 16));
        for (float & v : a) v = (float) ((int32_t) rnd32()) / 1.0e9f;
        for (float & v : b) v = (float) ((int32_t) rnd32()) / 3.0e8f;
        std::vector<float> dk((size_t) (M * N), NAN), dt((size_t) (M * N), NAN);
        ggml_cl_f32_k16_shape s = mk(16, M, N);
        if (!ggml_cl_f32_k16_take(s)) {
            CHECK(false, "T-B %lld x %lld: not on the K = 16 kernel", (long long) M, (long long) N);
            continue;
        }
        emu_k16(a, b, dk, M, N, ggml_cl_f32_k16_rows_global(M), ggml_cl_f32_k16_col_groups(N));
        emu_tiled(a, b, dt, M, N);
        int64_t diff = 0, inexact = 0;
        for (size_t i = 0; i < dk.size(); ++i) {
            diff += std::memcmp(&dk[i], &dt[i], sizeof(float)) != 0;
            const int64_t r = (int64_t) (i % (size_t) M), c = (int64_t) (i / (size_t) M);
            double ref = 0.0;
            for (int k = 0; k < 16; ++k) ref += (double) a[(size_t) (r * 16 + k)] * (double) b[(size_t) (c * 16 + k)];
            inexact += std::fabs((double) dk[i] - ref) > 1e-5 * (1.0 + std::fabs(ref));
        }
        CHECK(diff == 0, "T-B %lld x %lld: the K = 16 kernel differs from the tiled GEMM in %lld outputs",
              (long long) M, (long long) N, (long long) diff);
        CHECK(inexact == 0, "T-B %lld x %lld: %lld outputs off the double-precision product", (long long) M, (long long) N, (long long) inexact);
    }
}

// ---- T-S: the dispatch's and the kernel's text ----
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
// a function's text from its signature to the first closing brace at column 0
static std::string body(const std::string & src, const std::string & sig) {
    const size_t a = src.find(sig);
    if (a == std::string::npos) return std::string();
    const size_t b = src.find("\n}\n", a);
    return src.substr(a, b == std::string::npos ? std::string::npos : b - a + 3);
}

static void t_source() {
    const std::string src = slurp(GGML_OPENCL_SRC_PATH);
    const std::string cl  = slurp(GGML_OPENCL_MM_F32_CL_PATH);
    const std::string clk = slurp(GGML_OPENCL_F32_K16_CL_PATH);
    CHECK(!src.empty() && !cl.empty() && !clk.empty(), "T-S the sources are readable");
    const std::string arm = body(src, "static bool ggml_cl_mul_mat_f32_k16(");
    const std::string kn  = body(clk, "kernel void kernel_mul_mm_f32_f32_k16(");
    const std::string kt  = body(cl, "kernel void kernel_mul_mm_f32_f32_l4_lm(");
    CHECK(!arm.empty() && !kn.empty() && !kt.empty(), "T-S the arm, the K = 16 kernel and the tiled kernel are found");
    CHECK(count(src, "#include \"ggml-opencl-f32-k16.h\"") == 1, "T-S1 the dispatch includes the rule once");
    CHECK(count(src, "ggml_cl_f32_k16_take(") == 1 && count(arm, "ggml_cl_f32_k16_take(shape)") == 1,
          "T-S2 the arm calls the rule once (file %d)", count(src, "ggml_cl_f32_k16_take("));
    CHECK(count(arm, "{ ggml_cl_f32_k16_rows_global(ne01), ggml_cl_f32_k16_col_groups(ne11) }") == 1 &&
          count(src, "ggml_cl_f32_k16_col_groups(") == 1,
          "T-S3 the launch takes the rule's rows and column groups once");
    // the call sits in the generic F32 case, right before the tiled GEMM's DOWNGRADE call and launch
    const std::string call = "if (ggml_cl_mul_mat_f32_k16(backend, src0, src1, dst)) {\n                    return;\n                }\n"
                             "                ggml_cl_downgrade_gemm(backend_ctx, src0, src1);\n"
                             "                kernel = backend_ctx->kernel_mul_mm_f32_f32_l4_lm;";
    CHECK(count(src, "ggml_cl_mul_mat_f32_k16(backend, src0, src1, dst)") == 1 && count(src, call) == 1,
          "T-S4 the arm is called once, ahead of the tiled GEMM's DOWNGRADE call and launch for an F32 src0");
    // its own program: the block from its guard to its file's embed, build and kernel, the tiled GEMM's program without it
    const size_t at = src.find("#include \"mul_mm_f32_f32_k16.cl.h\"");
    const size_t a5 = at == std::string::npos ? at : src.rfind("if (backend_ctx->gpu_family == INTEL && backend_ctx->has_intel_reqd_sg) {", at);
    const size_t b5 = at == std::string::npos ? at : src.find("\n    }\n", at);
    const std::string blk = a5 == std::string::npos || b5 == std::string::npos || at - a5 > 400 ? std::string() : src.substr(a5, b5 - a5);
    CHECK(count(blk, "build_program_from_source_optional(backend_ctx, kernel_src.c_str(), compile_opts)") == 1 &&
          count(blk, "clCreateKernel(prog, \"kernel_mul_mm_f32_f32_k16\", &err)") == 1 && count(blk, "CL_CHECK((") == 0 &&
          count(src, "\"kernel_mul_mm_f32_f32_k16\"") == 1 && count(cl, "kernel_mul_mm_f32_f32_k16") == 0,
          "T-S5 the kernel is a program of its own: Intel with a required subgroup size only, a failed build or kernel "
          "leaves the tiled GEMM, the tiled GEMM's program does not carry it");
    CHECK(count(arm, "getenv(\"GGML_OPENCL_F32_K16\")") == 1 && count(arm, "backend_ctx->gpu_family != INTEL") == 1,
          "T-S6 the arm has its switch and is Intel's only");
    // the K = 16 kernel's 16 mads in k order from 0, and the tiled kernel's one-block K loop and mad
    std::string mads;
    for (int q = 0; q < 4; ++q)
        for (int e = 0; e < 4; ++e) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "s = mad(a%d.s%d, B(%d), s);", q, e, 4 * q + e);
            mads += buf;
        }
    std::string kn_flat;
    for (char ch : kn) if (ch != ' ' && ch != '\n') kn_flat += ch;
    std::string mads_flat;
    for (char ch : mads) if (ch != ' ') mads_flat += ch;
    CHECK(count(kn_flat, "floats=0.0f;" + mads_flat) == 1 && count(kn, "mad(") == 16 &&
          count(kn, "#define B(k) sub_group_broadcast(bc, k)") == 1,
          "T-S7 the K = 16 kernel sums mad(a_k, b_k, s) for k = 0..15 from zero, nothing else; b_k is lane k's value of the column's block read");
    // a column's 16 values are 16 lanes' worth of one block read: the subgroup is required 16 wide, a group of 8 full
    // columns is one read of 8 rows, a remainder's columns are read one by one, and only a row below ne01 is stored
    CHECK(count(clk, "__attribute__((intel_reqd_sub_group_size(16)))\nkernel void kernel_mul_mm_f32_f32_k16(") == 1 &&
          count(kn, "if (n == 8) {") == 1 && count(kn, "intel_sub_group_block_read8(b)") == 1 &&
          count(kn, "bv[i] = as_float(intel_sub_group_block_read(b + i * 16));") == 1 && count(kn, "if (r < ne01) {") == 1,
          "T-S9 the column reads: 16 lanes, 8 full columns a read, a remainder a column a read, no store past the rows");
    CHECK(count(cl, "#define BK 16") == 1 && count(kt, "sums[sums_idx] = mad(cache_a[cr], cache_b[cc], sums[sums_idx]);") == 1 &&
          count(kt, "sums[i] = 0.0f;") == 1,
          "T-S8 the tiled GEMM still sums mad(a, b, s) over one 16-deep block from zero (the bits T-B compares with)");
}

int main() {
    t_route();
    t_emulate();
    t_bits();
    t_source();
    std::printf("test-opencl-f32-k16: %d checks passed, %d failed\n", g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}
