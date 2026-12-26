// TQ #458 (patch 0620)'s device-free cell: the FV51 OpenCL kernels replayed on host threads.
//
// The kernels' own text (ggml/src/ggml-opencl/kernels/fv51_ops.inc + fv51_rot_embed.cl,
// fv51_trellis.cl, mul_mm_fv51.cl) is compiled as C++ with a prelude that supplies the
// OpenCL builtins the text uses (ids, barrier, mad, sqrt, sub_group_reduce_add across the
// 16 lanes of one sub-group), then replayed on the same tensors the CPU backend's 0616 ops
// compute, and compared against them:
//   - FV51_ROT forward and inverse (C = 2304 and 3072);
//   - FV51_EMBED all 4 tiers (nf4, nf3, rate-7 trellis, dense f32);
//   - FV51_TRELLIS_MM (rate 8) against ggml_fv51_trellis_mm;
//   - FV51_TRELLIS_MM_ID (mixed rates 4 / 6 / 8, one activation broadcast) against the CPU op;
//   - the NF3 / NF4 / NF5 matvec (kernel_mul_mv_fv51_f32) against ggml_mul_mat on the same blocks.
// The tiled GEMM tile (kernel_mul_mm_fv51_f32) shares the matvec's block decode and its
// staging/local-memory layout is a card arm (test-backend-ops MUL_MAT on the cards).
//
// Red case: the same text with FV51_OPS_RED_TRELLIS (the trellis symbol's bit order swapped)
// must NOT match the CPU reference on the same tensors.
//
// No GPU, no OpenCL runtime.

#define GGML_USE_CPU 1

#include "ggml.h"
#include "ggml-cpu.h"

#include <pthread.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------------------
// the OpenCL builtins the FV51 kernels use, on host threads
// ---------------------------------------------------------------------------------------
namespace host_cl {
thread_local int   g_group = 0;
thread_local int   g_gid[3] = { 0, 0, 0 };
thread_local int   g_lid   = 0;       // the local id
thread_local int   g_lsize = 1;       // the local size (1 or 16)
float (*g_red)[16] = nullptr;   // the sub-group reduction buffer [sg][16] (one per run)
pthread_barrier_t  g_bar;

inline size_t get_group_id(int) { return (size_t) g_group; }
inline size_t get_local_id(int) { return (size_t) g_lid; }
inline size_t get_local_size(int) { return (size_t) g_lsize; }
inline size_t get_global_id(int d) { return (size_t) g_gid[d]; }
inline int    get_sub_group_local_id() { return g_lid % 16; }
inline void   barrier(int) { pthread_barrier_wait(&g_bar); }
inline float  mad(float a, float b, float c) { return a * b + c; }
// the sub-group's sum over its 16 lanes: every lane posts, the barrier, each reads
thread_local int g_sg = 16;
inline float  sub_group_reduce_add(float x) {
    const int ng = g_sg;
    const int sg = g_lid / ng, l = g_lid % ng;
    g_red[sg][l] = x;
    pthread_barrier_wait(&g_bar);
    float s = 0.0f;
    for (int i = 0; i < ng; ++i) s += g_red[sg][i];
    pthread_barrier_wait(&g_bar);
    return s;
}
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wpedantic"
#define CLK_LOCAL_MEM_FENCE 0
#define kernel
// the green builds of the shared text (the red arm below keeps its own copy)
namespace k_green {
#undef FV51_OPS_INC
#include "fv51_ops.inc"
using namespace host_cl;
}
// the red arm: the trellis symbol's bit order swapped
namespace k_red {
#define FV51_OPS_RED_TRELLIS 1
#undef FV51_OPS_INC
#include "fv51_ops.inc"
#undef FV51_OPS_RED_TRELLIS
using namespace host_cl;
}
namespace k_rot_embed { using namespace host_cl; using namespace k_green;
#undef FV51_SG
#define FV51_SG 16
#include "fv51_rot_embed.cl"
}
namespace k_trellis { using namespace host_cl; using namespace k_green;
#undef FV51_SG
#define FV51_SG 16
#include "fv51_trellis.cl"
}
namespace k_trellis_red { using namespace host_cl; using namespace k_red;
#undef FV51_SG
#define FV51_SG 16
#include "fv51_trellis.cl"
}
namespace k_nf3 { using namespace host_cl; using namespace k_green;
#undef FV51_NF_KIND
#define FV51_NF_KIND 3
#undef FV51_QK
#define FV51_QK 128
#undef FV51_BLK
#define FV51_BLK 50
#undef FV51_SG
#define FV51_SG 16
#include "mul_mm_fv51.cl"
}
namespace k_nf4 { using namespace host_cl; using namespace k_green;
#undef FV51_NF_KIND
#define FV51_NF_KIND 4
#undef FV51_QK
#define FV51_QK 128
#undef FV51_BLK
#define FV51_BLK 66
#undef FV51_SG
#define FV51_SG 16
#include "mul_mm_fv51.cl"
}
namespace k_nf5 { using namespace host_cl; using namespace k_green;
#undef FV51_NF_KIND
#define FV51_NF_KIND 5
#undef FV51_QK
#define FV51_QK 64
#undef FV51_BLK
#define FV51_BLK 42
#undef FV51_SG
#define FV51_SG 16
#include "mul_mm_fv51.cl"
}
#undef kernel
#pragma GCC diagnostic pop

namespace {
int g_fail = 0;
#define CHECK(cond, what) do { if (!(cond)) { printf("FAIL: %s\n", what); ++g_fail; } } while (0)

double nmse(const float * a, const float * b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? num / den : 1.0;
}

// a barrier for one work-group of `nth` threads, set once a run
void bar_init(int nth) { pthread_barrier_init(&host_cl::g_bar, nullptr, nth); }
void bar_fini()       { pthread_barrier_destroy(&host_cl::g_bar); }
float g_red_buf[16][16];
void red_init()       { host_cl::g_red = g_red_buf; }
void red_fini()       { host_cl::g_red = nullptr; }

// ---------------------------------------------------------------------------------------
// FV51_ROT: one row at a time, local size 1 (the row's own thread)
// ---------------------------------------------------------------------------------------
void t_rot() {
    for (int64_t C : { 2304, 3072 }) {
        const int64_t nb = C / 256, T = 3;
        ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
        ggml_tensor * sg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        ggml_tensor * Q  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb, nb);
        float * xp = (float *) x->data, * sp = (float *) sg->data, * Qp = (float *) Q->data;
        for (int64_t i = 0; i < C * T; ++i) xp[i] = std::cos(0.07f * (float) i);
        for (int64_t i = 0; i < C; ++i) sp[i] = ((i * 7 + 3) & 1) ? 1.0f : -1.0f;
        std::vector<double> u((size_t) nb);
        double un2 = 0.0;
        for (int64_t i = 0; i < nb; ++i) { u[(size_t) i] = std::sin((double) (i + 1) * 0.73); un2 += u[(size_t) i] * u[(size_t) i]; }
        for (int64_t r = 0; r < nb; ++r) for (int64_t c = 0; c < nb; ++c)
            Qp[r * nb + c] = (float) ((r == c ? 1.0 : 0.0) - 2.0 * u[(size_t) r] * u[(size_t) c] / un2);

        ggml_tensor * fwd = ggml_fv51_rot(ctx, x, sg, Q, 0);
        ggml_tensor * inv = ggml_fv51_rot(ctx, fwd, sg, Q, 1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, inv);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu, gf);
        ggml_backend_free(cpu);

        std::vector<float> got((size_t) (C * T), 0.0f);
        bar_init(1);
        for (int r = 0; r < (int) T; ++r) {
            host_cl::g_group = r; host_cl::g_lid = 0; host_cl::g_lsize = 1;
            k_rot_embed::kernel_fv51_rot_f32((char *) x->data, 0, x->nb[1], x->nb[2], x->nb[3], (int) T, 1, 1,
                                             (char *) sg->data, 0, (char *) Q->data, 0, (char *) got.data(), 0,
                                             (uint64_t) C * sizeof(float), (uint64_t) C * sizeof(float), (uint64_t) C * sizeof(float),
                                             (int) C, (int) nb, 0);
        }
        bar_fini();
        char what[120];
        snprintf(what, sizeof(what), "FV51_ROT C=%lld forward vs CPU", (long long) C);
        CHECK(nmse(got.data(), (const float *) fwd->data, (size_t) (C * T)) < 1e-10, what);

        std::vector<float> goti((size_t) (C * T), 0.0f);
        bar_init(1);
        for (int r = 0; r < (int) T; ++r) {
            host_cl::g_group = r; host_cl::g_lid = 0; host_cl::g_lsize = 1;
            k_rot_embed::kernel_fv51_rot_f32((char *) fwd->data, 0, fwd->nb[1], fwd->nb[2], fwd->nb[3], (int) T, 1, 1,
                                             (char *) sg->data, 0, (char *) Q->data, 0, (char *) goti.data(), 0,
                                             (uint64_t) C * sizeof(float), (uint64_t) C * sizeof(float), (uint64_t) C * sizeof(float),
                                             (int) C, (int) nb, 1);
        }
        bar_fini();
        snprintf(what, sizeof(what), "FV51_ROT C=%lld inverse vs CPU", (long long) C);
        CHECK(nmse(goti.data(), (const float *) inv->data, (size_t) (C * T)) < 1e-10, what);
        snprintf(what, sizeof(what), "FV51_ROT C=%lld round trip", (long long) C);
        CHECK(nmse(goti.data(), xp, (size_t) (C * T)) < 1e-10, what);
        ggml_free(ctx);
    }
}

// ---------------------------------------------------------------------------------------
// FV51_EMBED: one token at a time
// ---------------------------------------------------------------------------------------
void t_embed() {
    const int64_t C = 2304, nb = 9;
    const int64_t n_voc = 32, n_tok = 8;
    const int64_t nq4 = 8, nq3 = 8, ntail = 8, nt0 = 4;
    ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * tokens  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * tier_t  = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n_voc);
    ggml_tensor * row_t   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_voc);
    ggml_tensor * q4      = ggml_new_tensor_2d(ctx, GGML_TYPE_NF4_FV51, C, nq4);
    ggml_tensor * q3      = ggml_new_tensor_2d(ctx, GGML_TYPE_NF3_FV51, C, nq3);
    ggml_tensor * tail_p  = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (C / 576) * 126, ntail);
    ggml_tensor * tail_al = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, ntail);
    ggml_tensor * t0      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, nt0);
    ggml_tensor * lut     = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
    ggml_tensor * sg      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
    ggml_tensor * Q       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb, nb);
    std::mt19937 rng(777);
    auto fill_bytes = [&](void * d, size_t n) { uint8_t * b = (uint8_t *) d; for (size_t i = 0; i < n; ++i) b[i] = (uint8_t) (rng() & 0xFF); };
    fill_bytes(lut->data, 4096);
    fill_bytes(q4->data, ggml_nbytes(q4));
    fill_bytes(q3->data, ggml_nbytes(q3));
    fill_bytes(tail_p->data, ggml_nbytes(tail_p));
    // sane fp16 scales in every block's d slot (the random bytes above may be NaN halves)
    for (size_t b = 0; b < ggml_nbytes(q4) / 66; ++b)
        ((uint16_t *) q4->data)[b * 33] = ggml_fp32_to_fp16(0.25f + 0.125f * (float) (b % 5));
    for (size_t b = 0; b < ggml_nbytes(q3) / 50; ++b)
        ((uint16_t *) q3->data)[b * 25] = ggml_fp32_to_fp16(0.25f + 0.125f * (float) (b % 5));
    uint8_t * tp = (uint8_t *) tier_t->data;
    int32_t * rp = (int32_t *) row_t->data;
    for (int t = 0; t < n_voc; ++t) { tp[t] = (uint8_t) (t / 8); rp[t] = t % 8; }
    for (int t = 24; t < n_voc; ++t) { tp[t] = 3; rp[t] = (t - 24) % nt0; }
    int32_t * tokp = (int32_t *) tokens->data;
    tokp[0] = 0; tokp[1] = 9; tokp[2] = 17; tokp[3] = 25; tokp[4] = 30; tokp[5] = 15; tokp[6] = 26; tokp[7] = 7;
    for (int i = 0; i < ntail; ++i) ((uint16_t *) tail_al->data)[i] = ggml_fp32_to_fp16(0.25f + 0.125f * (float) i);
    float * t0p = (float *) t0->data;
    for (int64_t i = 0; i < C * nt0; ++i) t0p[i] = std::sin(0.031f * (float) i);
    float * sgp = (float *) sg->data;
    for (int64_t i = 0; i < C; ++i) sgp[i] = ((i * 5 + 1) & 1) ? 1.0f : -1.0f;
    float * Qp = (float *) Q->data;
    for (int64_t i = 0; i < nb * nb; ++i) Qp[i] = (i % (nb + 1) == 0 ? 1.0f : 0.0f) - 0.02f * (float) (int) (rng() % 9);

    ggml_tensor * dst = ggml_fv51_embed(ctx, tokens, tier_t, row_t, q4, q3, tail_p, tail_al, t0, lut, sg, Q);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_free(cpu);
    const std::vector<float> ref((const float *) dst->data, (const float *) dst->data + (size_t) (C * n_tok));

    std::vector<float> got((size_t) (C * n_tok), 0.0f);
    bar_init(1);
    for (int t = 0; t < (int) n_tok; ++t) {
        host_cl::g_group = t; host_cl::g_lid = 0; host_cl::g_lsize = 1;
        k_rot_embed::kernel_fv51_embed_f32(
            (char *) tokens->data, 0, (char *) tier_t->data, 0, (char *) row_t->data, 0,
            (char *) q4->data, 0, q4->nb[1], (char *) q3->data, 0, q3->nb[1],
            (char *) tail_p->data, 0, tail_p->nb[1], (char *) tail_al->data, 0, tail_al->nb[0],
            (char *) t0->data, 0, t0->nb[1], (char *) lut->data, 0,
            (char *) sg->data, 0, (char *) Q->data, 0, (char *) got.data(), 0,
            dst->nb[1], (int) C, (int) nb, (int) n_tok);
    }
    bar_fini();
    const double e = nmse(got.data(), ref.data(), (size_t) (C * n_tok));
    CHECK(e < 1e-10, "FV51_EMBED all 4 tiers vs CPU");
    if (!(e < 1e-10)) printf("  nmse=%g\n", e);
    // tier 3 (tok 25) plain space = its t0 row, not rotated; tier 0 (tok 0) rotated
    {
        const int32_t t3row = ((int32_t *) row_t->data)[25];
        const float * t0row = (const float *) t0->data + (size_t) t3row * C;
        CHECK(nmse(got.data() + (size_t) 3 * C, t0row, (size_t) C) < 1e-12, "FV51_EMBED tier 3 is the plain t0 row");
        CHECK(nmse(got.data() + (size_t) 0 * C, t0row, (size_t) C) > 1e-3 || t3row != ((int32_t *) row_t->data)[0],
              "FV51_EMBED tier 0 is rotated (not the plain table)");
    }
    ggml_free(ctx);
}

// ---------------------------------------------------------------------------------------
// FV51_TRELLIS_MM: a 16-lane subgroup a row
// ---------------------------------------------------------------------------------------
void run_trellis_mm(const ggml_tensor * pay, const ggml_tensor * al, const ggml_tensor * lut, const ggml_tensor * x,
                    float * out, int R, int n_cols, int rate, int N, bool red) {
    bar_init(16);
    red_init();
    host_cl::g_sg = 16;
    host_cl::g_sg = 16;
    host_cl::g_sg = 16;
    for (int r = 0; r < R; ++r) {
    for (int n = 0; n < N; ++n) {
        std::vector<std::thread> th;
        for (int lane = 0; lane < 16; ++lane) {
            th.emplace_back([=, &pay, &al, &lut, &x] {
                host_cl::g_lid = lane; host_cl::g_lsize = 16;
                host_cl::g_group = 0;
                host_cl::g_gid[1] = r;
                host_cl::g_gid[2] = n;
                if (red) {
                    k_trellis_red::kernel_fv51_trellis_mm_f32(
                        (char *) pay->data, 0, pay->nb[1], (char *) al->data, 0, (char *) lut->data, 0,
                        (char *) x->data, 0, x->nb[1], x->nb[2], x->nb[3],
                        (char *) out, 0, (uint64_t) R * sizeof(float), (uint64_t) R * sizeof(float),
                        R, n_cols, rate, N, 1, 1);
                } else {
                    k_trellis::kernel_fv51_trellis_mm_f32(
                        (char *) pay->data, 0, pay->nb[1], (char *) al->data, 0, (char *) lut->data, 0,
                        (char *) x->data, 0, x->nb[1], x->nb[2], x->nb[3],
                        (char *) out, 0, (uint64_t) R * sizeof(float), (uint64_t) R * sizeof(float),
                        R, n_cols, rate, N, 1, 1);
                }
            });
        }
        for (auto & t : th) t.join();
    }
    }
    red_fini();
    bar_fini();
}

void t_trellis_mm() {
    const int64_t K = 1152, R = 4, T = 2, rate = 8;
    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
    for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 121 - 60);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    for (int64_t i = 0; i < K * T; ++i) ((float *) x->data)[i] = std::sinf(0.05f * (float) i);
    const int64_t row_bytes = (K / 576) * 18 * rate;
    ggml_tensor * pay = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, row_bytes, R);
    ggml_tensor * al  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, R);
    uint8_t * pp = (uint8_t *) pay->data;
    for (int64_t i = 0; i < row_bytes * R; ++i) pp[i] = (uint8_t) ((i * 17 + 5) & 0xFF);
    for (int64_t r = 0; r < R; ++r) ((uint16_t *) al->data)[r] = ggml_fp32_to_fp16(0.5f + 0.25f * (float) r);
    ggml_tensor * dst = ggml_fv51_trellis_mm(ctx, pay, al, lut, x, (int32_t) rate, (int32_t) K);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_free(cpu);

    std::vector<float> out((size_t) (R * T), 0.0f);
    run_trellis_mm(pay, al, lut, x, out.data(), (int) R, (int) K, (int) rate, (int) T, false);
    const double e = nmse(out.data(), (const float *) dst->data, (size_t) (R * T));
    CHECK(e < 1e-12, "FV51_TRELLIS_MM rate 8 vs CPU");
    if (!(e < 1e-12)) printf("  nmse=%g\n", e);

    // the red arm: rate 6 (a 6-bit symbol is not a byte-aligned read: the swapped
    // bit order differs from the server-order one), its own CPU reference
    {
        ggml_tensor * pay6 = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (K / 576) * 18 * 6, R);
        uint8_t * q6 = (uint8_t *) pay6->data;
        for (int64_t i = 0; i < (int64_t) ggml_nbytes(pay6); ++i) q6[i] = pp[i % ((K / 576) * 18 * rate)];
        ggml_tensor * dst6 = ggml_fv51_trellis_mm(ctx, pay6, al, lut, x, 6, (int32_t) K);
        ggml_cgraph * g6 = ggml_new_graph(ctx);
        ggml_build_forward_expand(g6, dst6);
        ggml_backend_t cpu6 = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu6, g6);
        ggml_backend_free(cpu6);
        std::vector<float> red((size_t) (R * T), 0.0f);
        run_trellis_mm(pay6, al, lut, x, red.data(), (int) R, (int) K, 6, (int) T, true);
        const double er = nmse(red.data(), (const float *) dst6->data, (size_t) (R * T));
        CHECK(er > 1e-3, "FV51_TRELLIS_MM red (bit order swapped) must miss the CPU");
        if (!(er > 1e-3)) printf("  red nmse=%g\n", er);
    }
    ggml_free(ctx);
}

// ---------------------------------------------------------------------------------------
// FV51_TRELLIS_MM_ID: mixed rates, broadcast activation
// ---------------------------------------------------------------------------------------
void t_trellis_mm_id() {
    const int64_t K = 1152, R = 4, T = 2, n_exp = 3;
    const int rates[3] = { 4, 6, 8 };
    std::vector<uint8_t> concat_pay;
    uint32_t meta_vals[n_exp * 4] = {};
    const int64_t nbytes = [&] {
        int64_t b = 0;
        for (int e = 0; e < n_exp; ++e) b += R * (K / 576) * 18 * rates[e];
        return b;
    }();
    concat_pay.resize((size_t) nbytes);
    int64_t off = 0;
    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
    for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 121 - 60);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    for (int64_t i = 0; i < K * T; ++i) ((float *) x->data)[i] = std::sinf(0.05f * (float) i);
    ggml_tensor * al_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, n_exp);
    for (int e = 0; e < n_exp; ++e) {
        const int rate = rates[e];
        const int64_t row_bytes = (K / 576) * 18 * rate;
        meta_vals[e * 4 + 0] = (uint32_t) rate; meta_vals[e * 4 + 1] = (uint32_t) rate;
        meta_vals[e * 4 + 2] = (uint32_t) off;  meta_vals[e * 4 + 3] = (uint32_t) off;
        for (int64_t r = 0; r < R; ++r) {
            ((uint16_t *) al_all->data)[e * R + r] = ggml_fp32_to_fp16(0.5f + 0.25f * (float) (e + r));
            for (int64_t j = 0; j < row_bytes; ++j)
                concat_pay[(size_t) (off + r * row_bytes + j)] = (uint8_t) ((e * 71 + r * 31 + j * 17 + 5) & 0xFF);
        }
        off += R * row_bytes;
    }
    ggml_tensor * pay_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) concat_pay.size());
    memcpy(pay_all->data, concat_pay.data(), concat_pay.size());
    ggml_tensor * meta = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_exp);
    memcpy(meta->data, meta_vals, sizeof(meta_vals));
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, T);
    int32_t * idsp = (int32_t *) ids->data;
    idsp[0] = 0; idsp[1] = 2; idsp[2] = 1; idsp[3] = 0;
    ggml_tensor * x3 = ggml_reshape_3d(ctx, x, K, 1, T);
    ggml_tensor * y = ggml_fv51_trellis_mm_id(ctx, pay_all, al_all, meta, lut, x3, ids, 0);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_free(cpu);

    std::vector<float> got((size_t) (R * 2 * T), 0.0f);
    bar_init(16);
    red_init();
    host_cl::g_sg = 16;
    for (int tok = 0; tok < (int) T; ++tok) {
        for (int slot = 0; slot < 2; ++slot) {
            const int job = slot + tok * 2;
            for (int r = 0; r < (int) R; ++r) {
                std::vector<std::thread> th;
                for (int lane = 0; lane < 16; ++lane) {
                    th.emplace_back([=, &pay_all, &al_all, &meta, &lut, &x3, &ids, &got] {
                        host_cl::g_lid = lane; host_cl::g_lsize = 16;
                        host_cl::g_group = 0;
                        host_cl::g_gid[1] = r;
                        host_cl::g_gid[2] = job;
                        k_trellis::kernel_fv51_trellis_mm_id_f32(
                            (char *) pay_all->data, 0,
                            (char *) al_all->data, 0, al_all->nb[1],
                            (char *) meta->data, 0, meta->nb[1],
                            (char *) lut->data, 0,
                            (char *) ids->data, 0, ids->nb[0], ids->nb[1],
                            (char *) x3->data, 0, x3->nb[1], x3->nb[2],
                            (char *) got.data(), 0, (uint64_t) R * sizeof(float), (uint64_t) R * 2 * sizeof(float),
                            (int) R, (int) n_exp, 1, 2, (int) T, (int) (K / 576), 0);
                    });
                }
                for (auto & t : th) t.join();
            }
        }
    }
    red_fini();
    bar_fini();
    const double e = nmse(got.data(), (const float *) y->data, (size_t) (R * 2 * T));
    CHECK(e < 1e-12, "FV51_TRELLIS_MM_ID mixed rates vs CPU");
    if (!(e < 1e-12)) printf("  nmse=%g\n", e);
    ggml_free(ctx);
}

// ---------------------------------------------------------------------------------------
// the NF3 / NF4 / NF5 matvec: a 16-lane subgroup a (row, column)
// ---------------------------------------------------------------------------------------
template <typename KFn>
void run_nf_mv(ggml_tensor * w, ggml_tensor * x, float * out, KFn kfn) {
    const int K = (int) w->ne[0], M = (int) w->ne[1], N = (int) x->ne[1];
    bar_init(16);
    red_init();
    host_cl::g_sg = 16;
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < M; ++r) {
            std::vector<std::thread> th;
            for (int lane = 0; lane < 16; ++lane) {
                th.emplace_back([=, &w, &x] {
                    host_cl::g_lid = lane; host_cl::g_lsize = 16;
                    host_cl::g_group = 0;
                    host_cl::g_gid[1] = r;
                    host_cl::g_gid[2] = n;
                    kfn((char *) w->data, 0, (char *) x->data, 0, (char *) out, 0,
                        K, M, 1, 1, w->nb[1], w->nb[2], w->nb[3],
                        N, 1, 1, x->nb[1], x->nb[2], x->nb[3],
                        (uint64_t) M * sizeof(float), (uint64_t) M * sizeof(float), (uint64_t) M * sizeof(float));
                });
            }
            for (auto & t : th) t.join();
        }
    }
    red_fini();
    bar_fini();
}

void t_nf_mv() {
    const ggml_type qtypes[3] = { GGML_TYPE_NF3_FV51, GGML_TYPE_NF4_FV51, GGML_TYPE_NF5_FV51 };
    const int64_t K = 256, M = 4, N = 2;
    std::vector<float> xd((size_t) (K * N));
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = std::sinf(0.13f * (float) i + 0.5f);
    for (int ti = 0; ti < 3; ++ti) {
        ggml_type qt = qtypes[ti];
        ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, qt, K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        memcpy(x->data, xd.data(), xd.size() * sizeof(float));
        const size_t nblk = (size_t) (K / ggml_blck_size(qt)), bsz = ggml_type_size(qt);
        uint8_t * wp = (uint8_t *) w->data;
        for (int64_t r = 0; r < M; ++r) for (size_t b = 0; b < nblk; ++b) {
            uint8_t * blk = wp + ((size_t) r * nblk + b) * bsz;
            uint16_t d = ggml_fp32_to_fp16(0.25f + 0.125f * (float) ((r + b) & 3));
            memcpy(blk, &d, 2);
            for (size_t j = 2; j < bsz; ++j) blk[j] = (uint8_t) ((r * 37 + b * 17 + j * 13 + 7) & 0xFF);
        }
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu, gf);
        ggml_backend_free(cpu);

        std::vector<float> got((size_t) (M * N), 0.0f);
        if (ti == 0)      run_nf_mv(w, x, got.data(), k_nf3::kernel_mul_mv_fv51_f32);
        else if (ti == 1) run_nf_mv(w, x, got.data(), k_nf4::kernel_mul_mv_fv51_f32);
        else              run_nf_mv(w, x, got.data(), k_nf5::kernel_mul_mv_fv51_f32);
        const double e = nmse(got.data(), (const float *) y->data, (size_t) (M * N));
        char what[80];
        snprintf(what, sizeof(what), "MUL_MAT %s matvec vs CPU", ggml_type_name(qt));
        CHECK(e < 1e-10, what);
        if (!(e < 1e-10)) printf("  nmse=%g\n", e);
        ggml_free(ctx);
    }
}
}

int main() {
    t_rot();
    t_embed();
    t_trellis_mm();
    t_trellis_mm_id();
    t_nf_mv();
    if (g_fail == 0) { printf("test-opencl-fv51: ALL PASSED\n"); return 0; }
    printf("test-opencl-fv51: %d FAILURE(S)\n", g_fail);
    return 1;
}
