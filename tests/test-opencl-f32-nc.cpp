// 0401: device-free tests for the F32 skinny path's GEMV over 9 to 15 columns (ggml-opencl-f32-nc.h).
// No GPU, no OpenCL runtime: the CPU never runs the OpenCL dispatch, so
//   T-R  tests the rule the skinny arm calls (does kernel_gemv_f32_f32_mc take the product) over 1-17 columns on
//        the served F32 weights' shapes and the rule's edges, against an independent statement of it;
//   T-E  runs the launch the rule plans (its work-group count) through a C++ transcription of the kernel's indexing
//        (kernels/mul_mm_f32_f32_l4_lm.cl: kernel_gemv_f32_f32_mc, an output a 64-lane work-group, the lanes' K
//        walk in float4 steps and the 64-wide local tree) on integer data whose sums are exact in float, against
//        the exact product: every output written, every value right;
//   T-B  the transcription's column independence: the first 8 columns of a 15-column launch on random floats are
//        bit-identical to an 8-column launch's (the claim the patch's rounding note makes, at the transcription);
//   T-S  reads the dispatch's and the kernel's text: the rule and the launch size are called once, the old column
//        gate is gone, and the kernel has no column bound and no column registers.
// That the kernel computes these values on a card is the card rows' (test-backend-ops MUL_MAT ...,f32nc=...);
// nothing here proves a launch or a bit on a device.
//
// Shapes: Qwen3.8-Flash-Next's MTP-head router (F32 2,560 -> 512, the GGUF header; the
// `type=f32 k=2560 cols=5-15 path=generic` key), Qwen4-35B-A3B's router (F32 2,048 -> 256, 41 layers and the MTP
// layer; at 9-15 columns the split-K tiled GEMM, unchanged), the new arm's edges (257 and 1,024 rows), one row past
// it (1,025: the generic GEMM, unchanged) and a K off the 64 bound.
// Red cases (GGML_CL_F32_NC_RED, compiled into this test only): 1 the rule before 0401 -> the 9-15 rows of T-R and
// T-E fail on 257-1,024 rows; 2 the launch covers 8 columns -> the same rows fail (T-R on the work-group count,
// T-E on columns 8 on unwritten); 3 the split-K arm's rows captured -> the 9-15 rows of T-R fail on Qwen4's router.
// A kernel given a column bound fails T-S8.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cstdint>

#include "ggml-opencl-f32-nc.h"

static int g_bad = 0, g_ok = 0;
#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

struct shape { const char * name; int64_t k, m; };
static const shape SHAPES[] = {
    { "flashnext.mtp.ffn_gate_inp", 2560,  512 },
    { "qwen4.ffn_gate_inp",         2048,  256 },
    { "edge.rows257",               2560,  257 },
    { "edge.rows1024",              2304, 1024 },
    { "edge.rows1025",              2304, 1025 },
    { "edge.k2576",                 2576,  512 },
};

// the skinny arm's GEMV rule, written out from the header's comment (an independent statement of it):
// K a multiple of 64, at most 1,024 rows; 1-8 columns at any row count; 9-15 columns above 256 rows
static bool want_gemv(int64_t k, int64_t m, int64_t n) {
    if (k % 64 != 0 || m < 1 || m > 1024) return false;
    if (n >= 1 && n <= 8) return true;
    if (n >= 9 && n <= 15) return m > 256;
    return false;
}

// ---- T-R: the route over 1..17 columns ----
static void t_route() {
    for (const shape & s : SHAPES) {
        for (int64_t n = 1; n <= 17; ++n) {
            const bool got = ggml_cl_f32_gemv_take(s.k, s.m, n);
            const bool want = want_gemv(s.k, s.m, n);
            CHECK(got == want, "T-R %s n=%lld: GEMV %s, want %s", s.name, (long long) n, got ? "taken" : "not taken",
                  want ? "taken" : "not taken");
            if (got) {
                CHECK(ggml_cl_f32_gemv_groups(s.m, n) == (size_t) (s.m * n), "T-R %s n=%lld: %zu work-groups, want %lld",
                      s.name, (long long) n, ggml_cl_f32_gemv_groups(s.m, n), (long long) (s.m * n));
            }
        }
    }
}

// ---- T-E: the planned launch through the kernel's indexing ----
// kernel_gemv_f32_f32_mc: work-group `out` (the launch's second axis) is output (m, n) = (out % M, out / M); its 64
// lanes walk K in float4 steps (lane, lane + 64, ...), each step `acc += w.s0*x.s0 + w.s1*x.s1 + w.s2*x.s2 +
// w.s3*x.s3`, then red[64] is summed by halving (32, 16, ..., 1); lane 0 writes dst[n * M + m].
static void emu_gemv(const std::vector<float> & w, const std::vector<float> & x, std::vector<float> & d,
                     int64_t K, int64_t M, size_t groups) {
    const int64_t k4 = K / 4;
    for (size_t out = 0; out < groups; ++out) {
        const int64_t m = (int64_t) (out % (size_t) M), n = (int64_t) (out / (size_t) M);
        const float * wr = &w[(size_t) (m * K)];
        const float * xc = &x[(size_t) (n * K)];
        float red[64];
        for (int lane = 0; lane < 64; ++lane) {
            float acc = 0.0f;
            for (int64_t k = lane; k < k4; k += 64) {
                const float * a = wr + 4 * k, * b = xc + 4 * k;
                acc += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
            }
            red[lane] = acc;
        }
        for (int s = 32; s > 0; s >>= 1)
            for (int lane = 0; lane < s; ++lane) red[lane] += red[lane + s];
        d[(size_t) (n * M + m)] = red[0];
    }
}

static uint32_t g_seed = 20261206u;
static int rnd(int lo, int hi) { g_seed = g_seed * 1664525u + 1013904223u; return lo + (int) ((g_seed >> 8) % (uint32_t) (hi - lo + 1)); }

static void t_emulate() {
    for (const shape & s : SHAPES) {
        for (int64_t n = 9; n <= 15; ++n) {
            if (!want_gemv(s.k, s.m, n)) continue;   // the GEMV's products only
            CHECK(ggml_cl_f32_gemv_take(s.k, s.m, n), "T-E %s n=%lld: not on the GEMV (the generic tiled GEMM's)", s.name, (long long) n);
            if (!ggml_cl_f32_gemv_take(s.k, s.m, n)) continue;
            std::vector<float> w((size_t) (s.m * s.k)), x((size_t) (n * s.k)), d((size_t) (n * s.m), NAN);
            for (float & v : w) v = (float) rnd(-2, 2);
            for (float & v : x) v = (float) rnd(-3, 3);
            emu_gemv(w, x, d, s.k, s.m, ggml_cl_f32_gemv_groups(s.m, n));
            int64_t wrong = 0, unwritten = 0, first_c = -1;
            for (int64_t c = 0; c < n; ++c)
                for (int64_t r = 0; r < s.m; ++r) {
                    double ref = 0.0;
                    for (int64_t kk = 0; kk < s.k; ++kk) ref += (double) w[(size_t) (r * s.k + kk)] * x[(size_t) (c * s.k + kk)];
                    const float got = d[(size_t) (c * s.m + r)];
                    if (std::isnan(got)) { ++unwritten; if (first_c < 0) first_c = c; }
                    else if ((double) got != ref) { ++wrong; if (first_c < 0) first_c = c; }
                }
            CHECK(wrong == 0 && unwritten == 0, "T-E %s n=%lld: %lld wrong, %lld unwritten, first bad column %lld",
                  s.name, (long long) n, (long long) wrong, (long long) unwritten, (long long) first_c);
        }
    }
}

// ---- T-B: a column of a 15-column launch against the same column of an 8-column launch, bitwise ----
static void t_bits() {
    const int64_t K = 2560, M = 512;
    std::vector<float> w((size_t) (M * K)), x((size_t) (15 * K));
    for (float & v : w) v = (float) rnd(-100000, 100000) / 77777.0f;
    for (float & v : x) v = (float) rnd(-100000, 100000) / 33333.0f;
    std::vector<float> d15((size_t) (15 * M), NAN), d8((size_t) (8 * M), NAN);
    emu_gemv(w, x, d15, K, M, (size_t) (M * 15));
    emu_gemv(w, x, d8,  K, M, (size_t) (M * 8));
    int64_t diff = 0;
    for (size_t i = 0; i < d8.size(); ++i) diff += std::memcmp(&d8[i], &d15[i], sizeof(float)) != 0;
    CHECK(diff == 0, "T-B columns 0-7 of a 15-column launch differ from an 8-column launch in %lld outputs", (long long) diff);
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
    CHECK(!src.empty() && !cl.empty(), "T-S the sources are readable");
    const std::string sk = body(src, "static bool ggml_cl_mul_mat_f32_skinny(");
    const std::string kn = body(cl, "kernel void kernel_gemv_f32_f32_mc(");
    CHECK(!sk.empty() && !kn.empty(), "T-S the skinny arm and the kernel are found");
    CHECK(count(src, "#include \"ggml-opencl-f32-nc.h\"") == 1, "T-S1 the dispatch includes the rule once");
    CHECK(count(src, "ggml_cl_f32_gemv_take(") == 1 && count(sk, "ggml_cl_f32_gemv_take(ne00, ne01, ne11)") == 1,
          "T-S2 the skinny arm calls the rule once (file %d)", count(src, "ggml_cl_f32_gemv_take("));
    CHECK(count(src, "ggml_cl_f32_gemv_groups(") == 1 && count(sk, "{ 64, ggml_cl_f32_gemv_groups(ne01, ne11), 1 }") == 1,
          "T-S3 the GEMV's launch takes the rule's work-group count once (file %d)", count(src, "ggml_cl_f32_gemv_groups("));
    CHECK(count(sk, "(ne11 <= 8 ? ne01 > 1024 : !gemm && ne01 > 256)") == 0, "T-S4 the old row-and-column gate is gone");
    CHECK(count(sk, "if (ne11 <= 8) {") == 0 && count(sk, "if (gemv) {") == 1, "T-S5 the GEMV block is the rule's, not 8 columns'");
    CHECK(count(sk, "const bool gemm  = !gemv && w_on && ne11 > 8") == 1, "T-S6 the opt-in wide GEMM takes only what the GEMV declines");
    // the kernel: an output a work-group, no column held in registers, no column bound in its body
    CHECK(count(kn, "uint n = out / (uint)ne01;") == 1 && count(kn, "dst[(ulong)n * (uint)stride_d + m] = red[0];") == 1 &&
          count(kn, "local float red[64];") == 1, "T-S7 kernel_gemv_f32_f32_mc is an output a work-group");
    CHECK(count(kn, "< ne11") == 0 && count(kn, "<= ne11") == 0 && count(kn, "(uint)ne11") == 0 && count(kn, "float acc[") == 0,
          "T-S8 kernel_gemv_f32_f32_mc has no column bound and no column registers");
}

int main() {
    t_route();
    t_emulate();
    t_bits();
    t_source();
    std::printf("test-opencl-f32-nc: %d ok, %d failed\n", g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}
