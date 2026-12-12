// 0400: device-free tests for the few-column F16 / BF16 matvec's route over 9 to 15 columns
// (ggml-opencl-f16-nc.h). No GPU, no OpenCL runtime: the CPU never runs the OpenCL dispatch, so
//   T-R  tests the rule the dispatch calls (which kernel, how many launches, which columns each) on the
//        served products' shapes;
//   T-E  runs the launches the rule plans through a C++ transcription of the two kernels' indexing
//        (kernels/mul_mv_iq_q8_1.cl: kernel_mul_mv_f16_f32_nc and kernel_mul_mv_f16_f32_ksplit, their 8-column
//        registers and ksplit's local part[16][8] included) with the rule's own offsets, on integer data whose
//        sums are exact in float, against the exact product: every column written, every value right;
//   T-S  reads the dispatch's and the kernels' text: the rule is called once, the launch loop takes the rule's
//        offsets, the old 8-column gate is gone, and the kernels still hold 8 columns.
// That the kernels compute these values on a card is the card rows' (test-backend-ops MUL_MAT ...,f16nc=...);
// nothing here proves a launch or a bit on a device.
//
// Shapes: Qwen4-35B-A3B's BF16 weights (the GGUF header: indexer k_proj 2048 -> 128 and q_proj 2048 -> 512 in the
// QSA layers and the MTP layer, ple_key 2048 -> 8192, ple_value 2048 -> 2048), the Inkling drafter's injection K/V
// 2304 -> 1024 (BF16, the first report of the downgrade) and one square 4096 x 4096.
// Red cases (GGML_CL_F16_NC_RED, compiled into this test only): 1 the rule before 0400 -> the 9-15 rows of T-R and
// T-E fail; 2 one launch for all columns -> the same; 3 the second launch's src1 offset at column 0 -> the 9-15
// rows of T-E fail, T-R stays green.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cstdint>

#include "ggml-opencl-f16-nc.h"

static int g_bad = 0, g_ok = 0;
#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

struct shape { const char * name; int64_t k, m; };
static const shape SHAPES[] = {
    { "qwen4.indexer.k_proj", 2048,  128 },
    { "qwen4.indexer.q_proj", 2048,  512 },
    { "qwen4.ple_key",        2048, 8192 },
    { "qwen4.ple_value",      2048, 2048 },
    { "inkling.inject_kv",    2304, 1024 },
    { "square",               4096, 4096 },
};

// the dispatch's ksplit term, written out from the rule's comment (an independent statement of it)
static int want_kernel(int64_t k, int64_t m, int64_t n) {
    const bool ks = k >= 1024 && (m <= 64 || (m <= 1024 && n >= 2));
    if (n < (ks ? 1 : 2) || n > 15 || k % 8 != 0) return GGML_CL_F16_NC_NONE;
    return ks ? GGML_CL_F16_NC_KSPLIT : GGML_CL_F16_NC_NC;
}

// ---- T-R: the route over 1..17 columns ----
static void t_route() {
    for (const shape & s : SHAPES) {
        for (int64_t n = 1; n <= 17; ++n) {
            const ggml_cl_f16_nc_plan_t p = ggml_cl_f16_nc_plan(true, true, s.k, s.m, n);
            const int wk = want_kernel(s.k, s.m, n);
            int wl = 0, wc0[2] = { 0, 0 }, wnc[2] = { 0, 0 };
            if (wk != GGML_CL_F16_NC_NONE) {
                wl = n <= 8 ? 1 : 2;
                wnc[0] = n <= 8 ? (int) n : 8;
                if (wl == 2) { wc0[1] = 8; wnc[1] = (int) n - 8; }
            }
            const bool same = p.kernel == wk && p.n_launch == wl && p.c0[0] == wc0[0] && p.nc[0] == wnc[0] &&
                              (wl < 2 || (p.c0[1] == wc0[1] && p.nc[1] == wnc[1]));
            CHECK(same, "T-R %s n=%lld: got kernel %d launches %d {%d+%d, %d+%d}, want kernel %d launches %d {%d+%d, %d+%d}",
                  s.name, (long long) n, p.kernel, p.n_launch, p.c0[0], p.nc[0], p.c0[1], p.nc[1],
                  wk, wl, wc0[0], wnc[0], wc0[1], wnc[1]);
            for (int i = 0; i < p.n_launch; ++i) {
                CHECK(p.nc[i] >= 1 && p.nc[i] <= GGML_CL_F16_NC_LAUNCH_COLS, "T-R %s n=%lld: launch %d has %d columns (a launch holds 1-8)",
                      s.name, (long long) n, i, p.nc[i]);
            }
        }
    }
    // the kernels not built: nothing taken
    CHECK(ggml_cl_f16_nc_plan(false, true, 2048, 512, 12).kernel == GGML_CL_F16_NC_NONE, "T-R no nc kernel: taken");
    // K not a multiple of 8: nothing taken
    CHECK(ggml_cl_f16_nc_plan(true, true, 2052, 512, 12).kernel == GGML_CL_F16_NC_NONE, "T-R K %% 8 != 0: taken");
    // without the ksplit kernel the nc kernel takes the few-row shapes from 2 columns
    CHECK(ggml_cl_f16_nc_plan(true, false, 2048, 128, 12).kernel == GGML_CL_F16_NC_NC, "T-R no ksplit kernel: not nc");
}

// ---- T-E: the planned launches through the kernels' indexing ----
// byte-addressed buffers as the kernels see them; weights are f16 on the device, here small integers (exact in
// half and in float), so a sum is exact and any lost, doubled or misplaced term shows
struct bufs {
    std::vector<float> w;     // [m][k]
    std::vector<float> x;     // src1: [n][k] at a row stride of ld1 floats
    std::vector<float> d;     // dst:  [n][m] at a row stride of ldd floats
    int64_t k, m, n, ld1, ldd;
};

// kernel_mul_mv_f16_f32_nc: 4 rows a sub-group of 16 lanes, lanes over K in 8-value steps, 8 columns in registers
static void emu_nc(bufs & b, uint64_t offb, uint64_t offd, int ncols) {
    const int ne00 = (int) b.k, ne01 = (int) b.m;
    for (int first_row = 0; first_row < ne01; first_row += 4) {
        float acc_l[16][4][8];
        std::memset(acc_l, 0, sizeof(acc_l));
        for (int lane = 0; lane < 16; ++lane) {
            for (int k = lane * 8; k < ne00; k += 16 * 8) {
                float x[8][8];
                for (int c = 0; c < 8; ++c)
                    for (int j = 0; j < 8; ++j)
                        x[c][j] = c < ncols ? b.x[offb / 4 + (uint64_t) c * b.ld1 + k + j] : 0.f;
                for (int r = 0; r < 4; ++r) {
                    if (first_row + r >= ne01) break;
                    const float * w = &b.w[(uint64_t)(first_row + r) * ne00 + k];
                    for (int c = 0; c < 8; ++c) {
                        float lo = 0.f, hi = 0.f;
                        for (int j = 0; j < 4; ++j) { lo += w[j] * x[c][j]; hi += w[4 + j] * x[c][4 + j]; }
                        acc_l[lane][r][c] += lo + hi;
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 8; ++c) {
                float t = 0.f;
                for (int lane = 0; lane < 16; ++lane) t += acc_l[lane][r][c];
                if (c < ncols && first_row + r < ne01) b.d[offd / 4 + (uint64_t) c * b.ldd + first_row + r] = t;
            }
    }
}

// kernel_mul_mv_f16_f32_ksplit: a 256-wide work-group a row, 8 columns in registers, partials in local part[16][8]
// (read as the kernel reads it: part[i][lid] for lid < ncols, a flat 128-float array; past it is a fault here)
static bool emu_ksplit(bufs & b, uint64_t offb, uint64_t offd, int ncols) {
    const int ne00 = (int) b.k, ne01 = (int) b.m;
    bool in_bounds = true;
    for (int row = 0; row < ne01; ++row) {
        float part[16 * 8];
        float acc_l[256][8];
        std::memset(acc_l, 0, sizeof(acc_l));
        for (int lid = 0; lid < 256; ++lid) {
            const float * w0 = &b.w[(uint64_t) row * ne00];
            for (int k = lid * 8; k < ne00; k += 256 * 8) {
                for (int c = 0; c < 8; ++c) {
                    if (c < ncols) {
                        float lo = 0.f, hi = 0.f;
                        const float * x = &b.x[offb / 4 + (uint64_t) c * b.ld1 + k];
                        for (int j = 0; j < 4; ++j) { lo += w0[k + j] * x[j]; hi += w0[k + 4 + j] * x[4 + j]; }
                        acc_l[lid][c] += lo + hi;
                    }
                }
            }
        }
        for (int sg = 0; sg < 16; ++sg)
            for (int c = 0; c < 8; ++c) {
                float t = 0.f;
                for (int l = 0; l < 16; ++l) t += acc_l[sg * 16 + l][c];
                part[sg * 8 + c] = t;
            }
        for (int lid = 0; lid < ncols; ++lid) {
            float t = 0.f;
            for (int i = 0; i < 16; ++i) {
                const int idx = i * 8 + lid;
                if (idx >= 16 * 8) { in_bounds = false; t = NAN; break; }
                t += part[idx];
            }
            b.d[offd / 4 + (uint64_t) lid * b.ldd + row] = t;
        }
    }
    return in_bounds;
}

static void t_emulate() {
    uint32_t seed = 20261206u;
    auto rnd = [&](int lo, int hi) { seed = seed * 1664525u + 1013904223u; return lo + (int) ((seed >> 8) % (uint32_t)(hi - lo + 1)); };
    for (const shape & s : SHAPES) {
        // the big shapes at the ends of the range, the others at every column count
        std::vector<int64_t> ns;
        if (s.m * s.k > 8 * 1024 * 1024) ns = { 9, 15 }; else ns = { 9, 10, 11, 12, 13, 14, 15 };
        for (int64_t n : ns) {
            bufs b;
            b.k = s.k; b.m = s.m; b.n = n; b.ld1 = s.k + 8; b.ldd = s.m + 4;   // padded strides: a column offset must use them
            b.w.resize((size_t)(s.m * s.k));
            b.x.resize((size_t)(n * b.ld1 + 64));
            b.d.assign((size_t)(n * b.ldd + 64), NAN);
            for (float & v : b.w) v = (float) rnd(-2, 2);
            for (float & v : b.x) v = (float) rnd(-3, 3);
            const uint64_t offb = 64 * 4, offd = 32 * 4;   // the views' own offsets, in bytes (inside the padding)
            const ggml_cl_f16_nc_plan_t p = ggml_cl_f16_nc_plan(true, true, s.k, s.m, n);
            CHECK(p.kernel != GGML_CL_F16_NC_NONE, "T-E %s n=%lld: no few-column launch (the tiled GEMM's)", s.name, (long long) n);
            if (p.kernel == GGML_CL_F16_NC_NONE) continue;
            bool in_bounds = true;
            for (int i = 0; i < p.n_launch; ++i) {
                uint64_t ob, od;
                ggml_cl_f16_nc_offsets(p, i, offb, (uint64_t) b.ld1 * 4, offd, (uint64_t) b.ldd * 4, &ob, &od);
                if (p.kernel == GGML_CL_F16_NC_KSPLIT) in_bounds &= emu_ksplit(b, ob, od, p.nc[i]);
                else emu_nc(b, ob, od, p.nc[i]);
            }
            CHECK(in_bounds, "T-E %s n=%lld: ksplit read its local partials past part[16][8]", s.name, (long long) n);
            int64_t wrong = 0, unwritten = 0, first_c = -1;
            for (int64_t c = 0; c < n; ++c)
                for (int64_t r = 0; r < s.m; ++r) {
                    double ref = 0.0;
                    for (int64_t kk = 0; kk < s.k; ++kk) ref += (double) b.w[(size_t)(r * s.k + kk)] * b.x[(size_t)(offb / 4 + c * b.ld1 + kk)];
                    const float got = b.d[(size_t)(offd / 4 + c * b.ldd + r)];
                    if (std::isnan(got)) { ++unwritten; if (first_c < 0) first_c = c; }
                    else if ((double) got != ref) { ++wrong; if (first_c < 0) first_c = c; }
                }
            CHECK(wrong == 0 && unwritten == 0, "T-E %s n=%lld (%s, %d launches): %lld wrong, %lld unwritten, first bad column %lld",
                  s.name, (long long) n, p.kernel == GGML_CL_F16_NC_KSPLIT ? "ksplit" : "nc", p.n_launch,
                  (long long) wrong, (long long) unwritten, (long long) first_c);
        }
    }
}

// ---- T-S: the dispatch's and the kernels' text ----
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

static void t_source() {
    const std::string src = slurp(GGML_OPENCL_SRC_PATH);
    const std::string cl  = slurp(GGML_OPENCL_MV_CL_PATH);
    CHECK(!src.empty() && !cl.empty(), "T-S the sources are readable");
    CHECK(count(src, "#include \"ggml-opencl-f16-nc.h\"") == 1, "T-S1 the dispatch includes the rule once");
    CHECK(count(src, "ggml_cl_f16_nc_plan(") == 1, "T-S2 the dispatch calls the rule once (found %d)", count(src, "ggml_cl_f16_nc_plan("));
    CHECK(count(src, "ggml_cl_f16_nc_offsets(") == 1, "T-S3 the launch loop takes the rule's offsets once (found %d)", count(src, "ggml_cl_f16_nc_offsets("));
    CHECK(count(src, "src1->ne[1] <= 8 && src0->ne[0] % 8 == 0") == 0, "T-S4 the 8-column gate is gone from the dispatch");
    CHECK(count(src, "const bool f16_ksplit = backend_ctx->kernel_mul_mv_f16_f32_ksplit != nullptr && src0->ne[0] >= 1024") == 0,
          "T-S5 the ksplit term lives in the rule only");
    // the 8-column limit the rule's GGML_CL_F16_NC_LAUNCH_COLS names
    CHECK(count(cl, "float acc[4][8];") == 1 && count(cl, "local float part[16][8];") == 1 && count(cl, "float acc[8];") >= 1,
          "T-S6 the nc and ksplit kernels hold 8 columns (acc[4][8], acc[8], part[16][8])");
}

int main() {
    t_route();
    t_emulate();
    t_source();
    std::printf("test-opencl-f16-nc: %d ok, %d failed\n", g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}
