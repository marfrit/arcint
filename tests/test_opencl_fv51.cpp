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
thread_local int   g_group_id[3] = { 0, 0, 0 };
thread_local int   g_gid[3]   = { 0, 0, 0 };
thread_local int   g_lid      = 0;
thread_local int   g_lid1     = 0;
thread_local int   g_lsize    = 1;
thread_local int   g_lsize1   = 1;
float (*g_red)[16] = nullptr;   // the sub-group reduction buffer [sg][16] (one per run)
pthread_barrier_t  g_bar;
pthread_barrier_t  g_sg_bar[8];
bool               g_use_sg_bar = false;

inline size_t get_group_id(int d) { return (size_t) (g_use_sg_bar ? g_group_id[d] : g_group); }
inline size_t get_local_id(int d) { return (size_t) (d == 1 ? g_lid1 : g_lid); }
inline size_t get_local_size(int d) { return (size_t) (d == 1 ? g_lsize1 : g_lsize); }
inline size_t get_global_id(int d) { return (size_t) g_gid[d]; }
inline int    get_sub_group_local_id() { return g_lid % 16; }
inline void   barrier(int) { pthread_barrier_wait(&g_bar); }
inline void   sub_group_barrier(int) { pthread_barrier_wait(g_use_sg_bar ? &g_sg_bar[g_lid1] : &g_bar); }
inline float  mad(float a, float b, float c) { return a * b + c; }
// the sub-group's sum over its 16 lanes: every lane posts, the barrier, each reads
thread_local int g_sg = 16;
inline float  sub_group_shuffle_xor(float x, int mask) {
    const int ng = g_sg;
    const int sg = g_use_sg_bar ? g_lid1 : (g_lid / ng);
    const int l  = g_lid % ng;
    g_red[sg][l] = x;
    pthread_barrier_wait(g_use_sg_bar ? &g_sg_bar[sg] : &g_bar);
    const float v = g_red[sg][l ^ mask];
    pthread_barrier_wait(g_use_sg_bar ? &g_sg_bar[sg] : &g_bar);
    return v;
}
inline float  sub_group_reduce_add(float x) {
    const int ng = g_sg;
    const int sg = g_use_sg_bar ? g_lid1 : (g_lid / ng);
    const int l  = g_lid % ng;
    g_red[sg][l] = x;
    pthread_barrier_wait(g_use_sg_bar ? &g_sg_bar[sg] : &g_bar);
    float s = 0.0f;
    for (int i = 0; i < ng; ++i) s += g_red[sg][i];
    pthread_barrier_wait(g_use_sg_bar ? &g_sg_bar[sg] : &g_bar);
    return s;
}

inline size_t get_group_id_3(int d) { return (size_t) g_group_id[d]; }
inline int    get_sub_group_id()    { return g_lid1; }

struct int4 { int x, y, z, w; };
struct ushort2 { uint16_t s0, s1; };
struct float4 { float s0, s1, s2, s3; };
struct short8 {
    int16_t s0, s1, s2, s3, s4, s5, s6, s7;
    short8() = default;
    short8(int16_t v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
    short8(int16_t a0, int16_t a1, int16_t a2, int16_t a3, int16_t a4, int16_t a5, int16_t a6, int16_t a7)
        : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};
struct ushort8 {
    uint16_t s0, s1, s2, s3, s4, s5, s6, s7;
};
struct int8 {
    int32_t s0, s1, s2, s3, s4, s5, s6, s7;
    int8() = default;
    int8(int32_t v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
    int8(int32_t a0, int32_t a1, int32_t a2, int32_t a3, int32_t a4, int32_t a5, int32_t a6, int32_t a7)
        : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
};
struct float8 {
    float s0, s1, s2, s3, s4, s5, s6, s7;
    float8() = default;
    float8(float v) : s0(v), s1(v), s2(v), s3(v), s4(v), s5(v), s6(v), s7(v) {}
    float8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7)
        : s0(a0), s1(a1), s2(a2), s3(a3), s4(a4), s5(a5), s6(a6), s7(a7) {}
    float8 operator*(const float8 & o) const {
        return float8(s0*o.s0, s1*o.s1, s2*o.s2, s3*o.s3, s4*o.s4, s5*o.s5, s6*o.s6, s7*o.s7);
    }
    float8 & operator+=(const float8 & o) {
        s0+=o.s0; s1+=o.s1; s2+=o.s2; s3+=o.s3; s4+=o.s4; s5+=o.s5; s6+=o.s6; s7+=o.s7;
        return *this;
    }
    float8 & operator*=(float v) {
        s0*=v; s1*=v; s2*=v; s3*=v; s4*=v; s5*=v; s6*=v; s7*=v;
        return *this;
    }
};
struct uchar16 {
    uint8_t v[16];
    uchar16() = default;
    uchar16(uint8_t x) { for (int i = 0; i < 16; ++i) v[i] = x; }
};
struct half {
    uint16_t bits;
    half() : bits(0) {}
    explicit half(float f) : bits(ggml_fp32_to_fp16(f)) {}
};
inline uint16_t as_ushort(half h) { return h.bits; }
inline int16_t  as_short(uint16_t u) { int16_t r; std::memcpy(&r, &u, 2); return r; }
inline int32_t  as_int(uint32_t u)   { int32_t r; std::memcpy(&r, &u, 4); return r; }
inline short8   as_short8(ushort8 u) { short8 r; std::memcpy(&r, &u, sizeof(r)); return r; }
inline float8   convert_float8(int8 v) {
    return float8((float)v.s0, (float)v.s1, (float)v.s2, (float)v.s3,
                  (float)v.s4, (float)v.s5, (float)v.s6, (float)v.s7);
}
inline uchar16 vload16(size_t o, const uint8_t * ptr) {
    uchar16 r; std::memcpy(r.v, ptr + o * 16, 16); return r;
}
inline void vstore16(uchar16 v, size_t o, uint8_t * ptr) {
    std::memcpy(ptr + o * 16, v.v, 16);
}
inline ushort2 vload2(size_t o, const uint16_t * ptr) {
    const uint16_t * q = ptr + o * 2;
    return ushort2{ q[0], q[1] };
}
inline float4 vload4(size_t o, const float * ptr) {
    const float * q = ptr + o * 4;
    return float4{ q[0], q[1], q[2], q[3] };
}
inline float8 vload8(size_t o, const float * ptr) {
    const float * q = ptr + o * 8;
    return float8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
}
inline ushort8 intel_sub_group_block_read_us8(const uint16_t * ptr) {
    const int l = g_lid % 16;
    ushort8 r;
    r.s0 = ptr[0 * 16 + l]; r.s1 = ptr[1 * 16 + l]; r.s2 = ptr[2 * 16 + l]; r.s3 = ptr[3 * 16 + l];
    r.s4 = ptr[4 * 16 + l]; r.s5 = ptr[5 * 16 + l]; r.s6 = ptr[6 * 16 + l]; r.s7 = ptr[7 * 16 + l];
    return r;
}

short8 g_dpas_a[8][16];
inline int8 intel_sub_group_i8_i8_matrix_mad_k32(short8 a, int8 b, int8 c) {
    const int sg = g_lid1;
    const int l  = g_lid % 16;
    g_dpas_a[sg][l] = a;
    pthread_barrier_wait(&g_sg_bar[sg]);
    int8_t bw[32];
    const int32_t bp[8] = { b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7 };
    std::memcpy(bw, bp, 32);
    int32_t acc[8] = { c.s0, c.s1, c.s2, c.s3, c.s4, c.s5, c.s6, c.s7 };
    for (int lane = 0; lane < 16; ++lane) {
        const int16_t ap[8] = { g_dpas_a[sg][lane].s0, g_dpas_a[sg][lane].s1,
                                g_dpas_a[sg][lane].s2, g_dpas_a[sg][lane].s3,
                                g_dpas_a[sg][lane].s4, g_dpas_a[sg][lane].s5,
                                g_dpas_a[sg][lane].s6, g_dpas_a[sg][lane].s7 };
        for (int m = 0; m < 8; ++m) {
            int8_t ab[2];
            std::memcpy(ab, &ap[m], 2);
            acc[m] += (int32_t) ab[0] * (int32_t) bw[lane * 2 + 0]
                    + (int32_t) ab[1] * (int32_t) bw[lane * 2 + 1];
        }
    }
    pthread_barrier_wait(&g_sg_bar[sg]);
    return int8(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
}

inline float8 intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 c) {
    const int sg = g_lid1;
    const int l  = g_lid % 16;
    g_dpas_a[sg][l] = a;
    pthread_barrier_wait(&g_sg_bar[sg]);
    uint16_t bw[16];
    const int32_t bp[8] = { b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7 };
    std::memcpy(bw, bp, 32);
    float acc[8] = { c.s0, c.s1, c.s2, c.s3, c.s4, c.s5, c.s6, c.s7 };
    for (int lane = 0; lane < 16; ++lane) {
        const int16_t ap[8] = { g_dpas_a[sg][lane].s0, g_dpas_a[sg][lane].s1,
                                g_dpas_a[sg][lane].s2, g_dpas_a[sg][lane].s3,
                                g_dpas_a[sg][lane].s4, g_dpas_a[sg][lane].s5,
                                g_dpas_a[sg][lane].s6, g_dpas_a[sg][lane].s7 };
        const float bvf = ggml_fp16_to_fp32(bw[lane]);
        for (int m = 0; m < 8; ++m) {
            uint16_t ah;
            std::memcpy(&ah, &ap[m], 2);
            acc[m] += ggml_fp16_to_fp32(ah) * bvf;
        }
    }
    pthread_barrier_wait(&g_sg_bar[sg]);
    return float8(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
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
#define FV51_ROT_HOST_REPLAY 1
#undef FV51_SG
#define FV51_SG 16
#include "fv51_rot_embed.cl"
#undef FV51_ROT_HOST_REPLAY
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
namespace k_trellis_i8 { using namespace host_cl; using namespace k_green;
#define FV51_I8_HOST_REPLAY 1
#undef SG
#define SG 16
#include "fv51_trellis_i8.cl"
#undef FV51_I8_HOST_REPLAY
}
#define FV51_MV_HOST_REPLAY 1
#define FV51_HAS_DPAS 1
namespace k_nf3 { using namespace host_cl; using namespace k_green;
#undef FV51_NF_KIND
#define FV51_NF_KIND 3
#undef FV51_QK
#define FV51_QK 128
#undef FV51_BLK
#define FV51_BLK 50
#undef FV51_SG
#define FV51_SG 16
#undef FV51_BUILD_DPAS
#include "mul_mm_fv51.cl"
#define FV51_BUILD_DPAS 1
#include "mul_mm_fv51.cl"
#undef FV51_BUILD_DPAS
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
#undef FV51_BUILD_DPAS
#include "mul_mm_fv51.cl"
#define FV51_BUILD_DPAS 1
#include "mul_mm_fv51.cl"
#undef FV51_BUILD_DPAS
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
#undef FV51_BUILD_DPAS
#include "mul_mm_fv51.cl"
#define FV51_BUILD_DPAS 1
#include "mul_mm_fv51.cl"
#undef FV51_BUILD_DPAS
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
std::vector<uint32_t> build_cb65k_host(const ggml_tensor * lut, bool red) {
    std::vector<uint32_t> cb(65536, 0);
    for (int i = 0; i < 65536; ++i) {
        host_cl::g_gid[0] = i;
        if (red) k_trellis_red::kernel_fv51_build_cb65k((const char *) lut->data, 0, cb.data());
        else     k_trellis::kernel_fv51_build_cb65k((const char *) lut->data, 0, cb.data());
    }
    return cb;
}

void quantize_i8_host(const float * x, int n_cols, int K, std::vector<int8_t> & xq, std::vector<float> & xd) {
    const int n32 = K / 32;
    xq.resize((size_t) n_cols * K);
    xd.resize((size_t) n_cols * n32);
    for (int c = 0; c < n_cols; ++c) {
        for (int b = 0; b < n32; ++b) {
            const float * xp = x + (size_t) c * K + (size_t) b * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(xp[k]));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            xd[(size_t) c * n32 + b] = d;
            for (int k = 0; k < 32; ++k) {
                int q = (int) std::lrintf(xp[k] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                xq[(size_t) c * K + (size_t) b * 32 + k] = (int8_t) q;
            }
        }
    }
}

void run_trellis_mm(const ggml_tensor * pay, const ggml_tensor * al, const ggml_tensor * lut, const ggml_tensor * x,
                    float * out, int R, int n_cols, int rate, int N, bool red) {
    std::vector<uint32_t> cb65k = build_cb65k_host(lut, red);
    const int n_blk = (N + 7) / 8;
    const int wg_rows = 8;
    bar_init(16 * wg_rows);
    for (int s = 0; s < wg_rows; ++s) pthread_barrier_init(&host_cl::g_sg_bar[s], nullptr, 16);
    host_cl::g_use_sg_bar = true;
    red_init();
    host_cl::g_sg = 16;
    for (int rb = 0; rb < R; rb += wg_rows) {
    for (int zb = 0; zb < n_blk; ++zb) {
        std::vector<std::thread> th;
        for (int ly = 0; ly < wg_rows; ++ly) {
            for (int lane = 0; lane < 16; ++lane) {
                th.emplace_back([=, &pay, &al, &cb65k, &x] {
                    host_cl::g_lid = lane; host_cl::g_lsize = 16;
                    host_cl::g_lid1 = ly;  host_cl::g_lsize1 = wg_rows;
                    host_cl::g_group = 0;
                    host_cl::g_gid[1] = rb + ly;
                    host_cl::g_gid[2] = zb;
                    if (red) {
                        k_trellis_red::kernel_fv51_trellis_mm_f32(
                            (char *) pay->data, 0, pay->nb[1], (char *) al->data, 0, cb65k.data(),
                            (char *) x->data, 0, x->nb[1], x->nb[2], x->nb[3],
                            (char *) out, 0, (uint64_t) R * sizeof(float), (uint64_t) R * sizeof(float),
                            R, n_cols, rate, N, 1, 1);
                    } else {
                        k_trellis::kernel_fv51_trellis_mm_f32(
                            (char *) pay->data, 0, pay->nb[1], (char *) al->data, 0, cb65k.data(),
                            (char *) x->data, 0, x->nb[1], x->nb[2], x->nb[3],
                            (char *) out, 0, (uint64_t) R * sizeof(float), (uint64_t) R * sizeof(float),
                            R, n_cols, rate, N, 1, 1);
                    }
                });
            }
        }
        for (auto & t : th) t.join();
    }
    }
    red_fini();
    host_cl::g_use_sg_bar = false;
    for (int s = 0; s < wg_rows; ++s) pthread_barrier_destroy(&host_cl::g_sg_bar[s]);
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

    std::vector<uint32_t> cb65k = build_cb65k_host(lut, false);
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
                    th.emplace_back([=, &pay_all, &al_all, &meta, &cb65k, &x3, &ids, &got] {
                        host_cl::g_lid = lane; host_cl::g_lsize = 16;
                        host_cl::g_lid1 = 0; host_cl::g_lsize1 = 1;
                        host_cl::g_group = 0;
                        host_cl::g_gid[1] = r;
                        host_cl::g_gid[2] = job;
                        k_trellis::kernel_fv51_trellis_mm_id_f32(
                            (char *) pay_all->data, 0,
                            (char *) al_all->data, 0, al_all->nb[1],
                            (char *) meta->data, 0, meta->nb[1],
                            cb65k.data(),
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
    const int wg_rows = 8;
    const int n_blk_c = (N + 7) / 8;
    bar_init(16 * wg_rows);
    for (int s = 0; s < wg_rows; ++s) pthread_barrier_init(&host_cl::g_sg_bar[s], nullptr, 16);
    host_cl::g_use_sg_bar = true;
    red_init();
    host_cl::g_sg = 16;
    for (int zb = 0; zb < n_blk_c; ++zb) {
        for (int rb = 0; rb < M; rb += wg_rows) {
            std::vector<std::thread> th;
            for (int ly = 0; ly < wg_rows; ++ly) {
                for (int lane = 0; lane < 16; ++lane) {
                    th.emplace_back([=, &w, &x] {
                        host_cl::g_lid = lane; host_cl::g_lsize = 16;
                        host_cl::g_lid1 = ly;  host_cl::g_lsize1 = wg_rows;
                        host_cl::g_gid[1] = rb + ly;
                        host_cl::g_gid[2] = zb;
                        kfn((char *) w->data, 0, (char *) x->data, 0, (char *) out, 0,
                            K, M, 1, 1, w->nb[1], w->nb[2], w->nb[3],
                            N, 1, 1, x->nb[1], x->nb[2], x->nb[3],
                            (uint64_t) M * sizeof(float), (uint64_t) M * sizeof(float), (uint64_t) M * sizeof(float));
                    });
                }
            }
            for (auto & t : th) t.join();
        }
    }
    red_fini();
    host_cl::g_use_sg_bar = false;
    for (int s = 0; s < wg_rows; ++s) pthread_barrier_destroy(&host_cl::g_sg_bar[s]);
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

void t_trellis_mm_batched() {
    // 0623: BM=8 tiling spanning multiple chunks (N=10 = 8+2) across all rates 4..8, non-multiple R=10
    const int64_t K = 1152, R = 10, T = 10;
    for (int rate = 4; rate <= 8; ++rate) {
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
        for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 121 - 60);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        for (int64_t i = 0; i < K * T; ++i) ((float *) x->data)[i] = std::sinf(0.03f * (float) i + 0.1f * (float) rate);
        const int64_t row_bytes = (K / 576) * 18 * rate;
        ggml_tensor * pay = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, row_bytes, R);
        ggml_tensor * al  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, R);
        uint8_t * pp = (uint8_t *) pay->data;
        for (int64_t i = 0; i < row_bytes * R; ++i) pp[i] = (uint8_t) ((i * 19 + rate * 7 + 3) & 0xFF);
        for (int64_t r = 0; r < R; ++r) ((uint16_t *) al->data)[r] = ggml_fp32_to_fp16(0.4f + 0.15f * (float) r);
        ggml_tensor * dst = ggml_fv51_trellis_mm(ctx, pay, al, lut, x, (int32_t) rate, (int32_t) K);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu, gf);
        ggml_backend_free(cpu);

        std::vector<float> out((size_t) (R * T), 0.0f);
        run_trellis_mm(pay, al, lut, x, out.data(), (int) R, (int) K, rate, (int) T, false);
        const double e = nmse(out.data(), (const float *) dst->data, (size_t) (R * T));
        char msg[80];
        snprintf(msg, sizeof(msg), "FV51_TRELLIS_MM BM=8 N=10 R=10 rate %d vs CPU", rate);
        CHECK(e < 1e-11, msg);
        if (!(e < 1e-11)) printf("  rate=%d nmse=%g\n", rate, e);
        ggml_free(ctx);
    }
}

void t_trellis_mm_id_batched() {
    // 0623: route-packed multi-token BM=8 MoE trellis across all 5 rates (4..8),
    // T=10 tokens, n_used=3 slots, expert 0 hit 10 times (multi-chunk 8+2!),
    // testing both ne11=1 (broadcast) and ne11=n_used (per-slot) + sentinel ex=-1.
    const int64_t K = 1152, R = 10, T = 10, n_used = 3, n_exp = 5;
    const int rates[5] = { 4, 5, 6, 7, 8 };
    for (int per_slot = 0; per_slot <= 1; ++per_slot) {
        std::vector<uint8_t> concat_pay;
        uint32_t meta_vals[n_exp * 4] = {};
        int64_t off = 0;
        for (int e = 0; e < n_exp; ++e) off += R * (K / 576) * 18 * rates[e];
        concat_pay.resize((size_t) off);
        off = 0;
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
        for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 121 - 60);
        const int64_t ne11 = per_slot ? n_used : 1;
        ggml_tensor * x3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, T);
        for (int64_t i = 0; i < K * ne11 * T; ++i) ((float *) x3->data)[i] = std::cosf(0.04f * (float) i + 0.3f * per_slot);
        ggml_tensor * al_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, n_exp);
        for (int e = 0; e < n_exp; ++e) {
            const int rate = rates[e];
            const int64_t row_bytes = (K / 576) * 18 * rate;
            meta_vals[e * 4 + 0] = (uint32_t) rate; meta_vals[e * 4 + 1] = (uint32_t) rate;
            meta_vals[e * 4 + 2] = (uint32_t) off;  meta_vals[e * 4 + 3] = (uint32_t) off;
            for (int64_t r = 0; r < R; ++r) {
                ((uint16_t *) al_all->data)[e * R + r] = ggml_fp32_to_fp16(0.3f + 0.1f * (float) (e + r));
                for (int64_t j = 0; j < row_bytes; ++j)
                    concat_pay[(size_t) (off + r * row_bytes + j)] = (uint8_t) ((e * 73 + r * 29 + j * 13 + 7) & 0xFF);
            }
            off += R * row_bytes;
        }
        ggml_tensor * pay_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) concat_pay.size());
        memcpy(pay_all->data, concat_pay.data(), concat_pay.size());
        ggml_tensor * meta = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_exp);
        memcpy(meta->data, meta_vals, sizeof(meta_vals));
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
        int32_t * idsp = (int32_t *) ids->data;
        for (int tok = 0; tok < T; ++tok) {
            idsp[tok * n_used + 0] = 0;                    // hit 10 times -> splits into 8 + 2 chunks
            idsp[tok * n_used + 1] = (tok % 4) + 1;        // hits rates 5, 6, 7, 8
            idsp[tok * n_used + 2] = (tok + 2) % 5;
        }
        ggml_tensor * y = ggml_fv51_trellis_mm_id(ctx, pay_all, al_all, meta, lut, x3, ids, per_slot);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu, gf);
        ggml_backend_free(cpu);

        const size_t n_pairs = (size_t) (n_used * T);
        const size_t max_chunks = std::min(n_pairs, (size_t) (n_exp + 1) + n_pairs / 8);
        std::vector<int32_t> pairs(n_pairs, 0);
        std::vector<int32_t> chunks(max_chunks * 3, 0);
        int32_t nchunks = 0;
        // Run route_pack (64 threads)
        bar_init(64);
        {
            std::vector<std::thread> th;
            for (int tid = 0; tid < 64; ++tid) {
                th.emplace_back([=, &ids, &pairs, &chunks, &nchunks] {
                    host_cl::g_lid = tid; host_cl::g_lsize = 64;
                    host_cl::g_lid1 = 0;  host_cl::g_lsize1 = 1;
                    k_trellis::kernel_fv51_route_pack(
                        (char *) ids->data, 0, ids->nb[0], ids->nb[1],
                        pairs.data(), chunks.data(), &nchunks,
                        (int) n_exp, (int) n_used, (int) T);
                });
            }
            for (auto & t : th) t.join();
        }
        bar_fini();
        CHECK(nchunks > 0 && (size_t) nchunks <= max_chunks, "route_pack nchunks within tight bound");

        // Run batched trellis_mm_id (8 rows/WG, over all max_chunks including trailing >nchunks exit)
        std::vector<uint32_t> cb65k = build_cb65k_host(lut, false);
        std::vector<float> got((size_t) (R * n_used * T), 123.0f);
        const int wg_rows = 8;
        bar_init(16 * wg_rows);
        for (int s = 0; s < wg_rows; ++s) pthread_barrier_init(&host_cl::g_sg_bar[s], nullptr, 16);
        host_cl::g_use_sg_bar = true;
        red_init();
        host_cl::g_sg = 16;
        for (int rb = 0; rb < (int) R; rb += wg_rows) {
            for (size_t ch = 0; ch < max_chunks; ++ch) {
                std::vector<std::thread> th;
                for (int ly = 0; ly < wg_rows; ++ly) {
                    for (int lane = 0; lane < 16; ++lane) {
                        th.emplace_back([=, &pay_all, &al_all, &meta, &cb65k, &pairs, &chunks, &nchunks, &x3, &got] {
                            host_cl::g_lid = lane; host_cl::g_lsize = 16;
                            host_cl::g_lid1 = ly;  host_cl::g_lsize1 = wg_rows;
                            host_cl::g_gid[1] = rb + ly;
                            host_cl::g_gid[2] = (int) ch;
                            k_trellis::kernel_fv51_trellis_mm_id_batched_f32(
                                (char *) pay_all->data, 0,
                                (char *) al_all->data, 0, al_all->nb[1],
                                (char *) meta->data, 0, meta->nb[1],
                                cb65k.data(),
                                pairs.data(), chunks.data(), &nchunks,
                                (char *) x3->data, 0, x3->nb[1], x3->nb[2],
                                (char *) got.data(), 0, (uint64_t) R * sizeof(float), (uint64_t) (R * n_used) * sizeof(float),
                                (int) R, (int) ne11, (int) (K / 576), per_slot);
                        });
                    }
                }
                for (auto & t : th) t.join();
            }
        }
        red_fini();
        host_cl::g_use_sg_bar = false;
        for (int s = 0; s < wg_rows; ++s) pthread_barrier_destroy(&host_cl::g_sg_bar[s]);
        bar_fini();

        const double e = nmse(got.data(), (const float *) y->data, (size_t) (R * n_used * T));
        char msg[96];
        snprintf(msg, sizeof(msg), "FV51_TRELLIS_MM_ID route-packed BM=8 per_slot=%d vs CPU", per_slot);
        CHECK(e < 1e-11, msg);
        if (!(e < 1e-11)) printf("  per_slot=%d nmse=%g\n", per_slot, e);
        ggml_free(ctx);
    }
}

void t_trellis_i8_and_repack() {
    // 0624: Test SG16 XMX INT8 DPAS (mv_id_i8 M=1, mm_id_i8 M=10, mm_i8 dense N=10)
    // across all 5 rates (4..8), verifying BOTH unrepacked (0) and SG16 repacked (1)
    // match CPU within Q8_0 tolerance (<2e-4 NMSE) AND are bit-identical to each other!
    const int64_t K = 1152, R = 32, ntr = K / 576;
    const int rates[5] = { 4, 5, 6, 7, 8 };

    // A) Dense fixed-rate mm_i8 across all 5 rates, N=10
    for (int rate : rates) {
        const int64_t N = 10;
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
        for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 121 - 60);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        for (int64_t i = 0; i < K * N; ++i) ((float *) x->data)[i] = std::sinf(0.03f * (float) i + 0.1f * (float) rate);
        const int64_t row_bytes = ntr * 18 * rate;
        ggml_tensor * pay = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, row_bytes, R);
        ggml_tensor * al  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, R);
        uint8_t * pp = (uint8_t *) pay->data;
        for (int64_t i = 0; i < row_bytes * R; ++i) pp[i] = (uint8_t) ((i * 19 + rate * 7 + 3) & 0xFF);
        for (int64_t r = 0; r < R; ++r) ((uint16_t *) al->data)[r] = ggml_fp32_to_fp16(0.4f + 0.1f * (float) (r & 7));
        ggml_tensor * dst = ggml_fv51_trellis_mm(ctx, pay, al, lut, x, (int32_t) rate, (int32_t) K);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu, gf);
        ggml_backend_free(cpu);

        std::vector<uint32_t> cb65k = build_cb65k_host(lut, false);
        std::vector<int8_t> xq; std::vector<float> xd;
        quantize_i8_host((const float *) x->data, (int) N, (int) K, xq, xd);

        // Repack dense to SG16
        std::vector<uint8_t> pay_sg((size_t) (R * row_bytes), 0);
        for (int rb = 0; rb < R / 16; ++rb) {
            for (int lane = 0; lane < 16; ++lane) {
                host_cl::g_lid = lane; host_cl::g_gid[1] = rb;
                k_trellis::kernel_fv51_repack_sg16_dense(
                    (const char *) pay->data, 0, pay->nb[1], (char *) pay_sg.data(), (int) R, (int) ntr, rate);
            }
        }

        std::vector<float> out_raw((size_t) (R * N), 0.0f), out_sg((size_t) (R * N), 0.0f);
        for (int rep = 0; rep <= 1; ++rep) {
            std::vector<float> & out = rep ? out_sg : out_raw;
            const char * pbuf = rep ? (const char *) pay_sg.data() : (const char *) pay->data;
            const int n_sgs = 8;
            bar_init(16 * n_sgs);
            for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
            host_cl::g_use_sg_bar = true;
            for (int gx = 0; gx < (int) ((N + 31) / 32); ++gx) {
                for (int gy = 0; gy < (int) ((R + 127) / 128); ++gy) {
                    std::vector<std::thread> th;
                    for (int sg = 0; sg < n_sgs; ++sg) {
                        for (int lane = 0; lane < 16; ++lane) {
                            th.emplace_back([=, &al, &cb65k, &xq, &xd, &out] {
                                host_cl::g_lid = lane; host_cl::g_lid1 = sg;
                                host_cl::g_group_id[0] = gx; host_cl::g_group_id[1] = gy; host_cl::g_group_id[2] = 0;
                                k_trellis_i8::kernel_fv51_trellis_mm_i8(
                                    pbuf, 0, pay->nb[1], (const char *) al->data, 0,
                                    cb65k.data(), (const char *) xq.data(), xd.data(),
                                    (char *) out.data(), 0, (uint64_t) R * sizeof(float),
                                    (int) R, (int) ntr, rate, (int) N, rep);
                            });
                        }
                    }
                    for (auto & t : th) t.join();
                }
            }
            host_cl::g_use_sg_bar = false;
            for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
            bar_fini();
        }
        const double e_raw = nmse(out_raw.data(), (const float *) dst->data, (size_t) (R * N));
        float max_diff_rep = 0.0f;
        for (size_t i = 0; i < out_raw.size(); ++i) max_diff_rep = std::max(max_diff_rep, std::fabs(out_raw[i] - out_sg[i]));
        char msg[96];
        snprintf(msg, sizeof(msg), "FV51_TRELLIS_MM_I8 DPAS rate %d vs CPU (nmse=%.2g)", rate, e_raw);
        CHECK(e_raw < 2e-4, msg);
        snprintf(msg, sizeof(msg), "FV51_TRELLIS_MM_I8 rate %d SG16-repack bit-exact vs raw", rate);
        CHECK(max_diff_rep == 0.0f, msg);
        ggml_free(ctx);
    }

    // B) MoE mv_id_i8 (M=1) and mm_id_i8 (M=10), broadcast & per-slot, raw vs SG16 repack
    const int64_t n_exp = 5, n_used = 3;
    for (int per_slot = 0; per_slot <= 1; ++per_slot) {
        for (int64_t T : { (int64_t) 1, (int64_t) 10 }) {
            std::vector<uint8_t> concat_pay;
            uint32_t meta_vals[n_exp * 4] = {};
            int64_t off = 0;
            for (int e = 0; e < n_exp; ++e) off += R * ntr * 18 * rates[e];
            concat_pay.resize((size_t) off);
            off = 0;
            ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
            for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 121 - 60);
            const int64_t ne11 = per_slot ? n_used : 1;
            ggml_tensor * x3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, T);
            for (int64_t i = 0; i < K * ne11 * T; ++i) ((float *) x3->data)[i] = std::cosf(0.04f * (float) i + 0.3f * per_slot);
            ggml_tensor * al_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, n_exp);
            for (int e = 0; e < n_exp; ++e) {
                const int rate = rates[e];
                const int64_t row_bytes = ntr * 18 * rate;
                meta_vals[e * 4 + 0] = (uint32_t) rate; meta_vals[e * 4 + 1] = (uint32_t) rate;
                meta_vals[e * 4 + 2] = (uint32_t) off;  meta_vals[e * 4 + 3] = (uint32_t) off;
                for (int64_t r = 0; r < R; ++r) {
                    ((uint16_t *) al_all->data)[e * R + r] = ggml_fp32_to_fp16(0.3f + 0.05f * (float) (e + (r & 7)));
                    for (int64_t j = 0; j < row_bytes; ++j)
                        concat_pay[(size_t) (off + r * row_bytes + j)] = (uint8_t) ((e * 73 + r * 29 + j * 13 + 7) & 0xFF);
                }
                off += R * row_bytes;
            }
            ggml_tensor * pay_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) concat_pay.size());
            memcpy(pay_all->data, concat_pay.data(), concat_pay.size());
            ggml_tensor * meta = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_exp);
            memcpy(meta->data, meta_vals, sizeof(meta_vals));
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
            int32_t * idsp = (int32_t *) ids->data;
            for (int tok = 0; tok < T; ++tok) {
                idsp[tok * n_used + 0] = 0;
                idsp[tok * n_used + 1] = (tok % 4) + 1;
                idsp[tok * n_used + 2] = (tok + 2) % 5;
            }
            ggml_tensor * y = ggml_fv51_trellis_mm_id(ctx, pay_all, al_all, meta, lut, x3, ids, per_slot);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_t cpu = ggml_backend_cpu_init();
            ggml_backend_graph_compute(cpu, gf);
            ggml_backend_free(cpu);

            std::vector<uint32_t> cb65k = build_cb65k_host(lut, false);
            std::vector<int8_t> xq; std::vector<float> xd;
            quantize_i8_host((const float *) x3->data, (int) (ne11 * T), (int) K, xq, xd);

            std::vector<uint8_t> pay_sg(concat_pay.size(), 0);
            for (int e = 0; e < n_exp; ++e) {
                for (int rb = 0; rb < R / 16; ++rb) {
                    for (int lane = 0; lane < 16; ++lane) {
                        host_cl::g_lid = lane; host_cl::g_gid[1] = rb; host_cl::g_gid[2] = e;
                        k_trellis::kernel_fv51_repack_sg16_moe(
                            (const char *) pay_all->data, 0, (const char *) meta->data, 0, meta->nb[1],
                            (char *) pay_sg.data(), (int) R, (int) n_exp, (int) ntr, per_slot);
                    }
                }
            }

            std::vector<float> out_raw((size_t) (R * n_used * T), 0.0f), out_sg((size_t) (R * n_used * T), 0.0f);
            for (int rep = 0; rep <= 1; ++rep) {
                std::vector<float> & out = rep ? out_sg : out_raw;
                const char * pbuf = rep ? (const char *) pay_sg.data() : (const char *) pay_all->data;
                if (T == 1) {
                    const int n_sgs = 4;
                    bar_init(16 * n_sgs);
                    for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
                    host_cl::g_use_sg_bar = true;
                    for (int used = 0; used < n_used; ++used) {
                        for (int gy = 0; gy < (int) ((R + 63) / 64); ++gy) {
                            std::vector<std::thread> th;
                            for (int sg = 0; sg < n_sgs; ++sg) {
                                for (int lane = 0; lane < 16; ++lane) {
                                    th.emplace_back([=, &al_all, &meta, &cb65k, &ids, &xq, &xd, &out] {
                                        host_cl::g_lid = lane; host_cl::g_lid1 = sg;
                                        host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = gy; host_cl::g_group_id[2] = used;
                                        host_cl::g_gid[2] = used;
                                        k_trellis_i8::kernel_fv51_trellis_mv_id_i8(
                                            pbuf, 0, (const char *) al_all->data, 0, al_all->nb[1],
                                            (const char *) meta->data, 0, meta->nb[1],
                                            cb65k.data(), (const char *) ids->data, 0, ids->nb[0],
                                            (const char *) xq.data(), xd.data(),
                                            (char *) out.data(), 0, (uint64_t) R * sizeof(float),
                                            (int) R, (int) n_exp, (int) ne11, (int) n_used, (int) ntr, per_slot, rep);
                                    });
                                }
                            }
                            for (auto & t : th) t.join();
                        }
                    }
                    host_cl::g_use_sg_bar = false;
                    for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
                    bar_fini();
                } else {
                    // Build moe_route_tiles on host (tile=32, matching kernel_moe_route_tiles)
                    std::vector<int> pairs;
                    std::vector<host_cl::int4> tiles;
                    for (int e = 0; e < n_exp; ++e) {
                        int start = (int) pairs.size();
                        for (int tok = 0; tok < T; ++tok)
                            for (int u = 0; u < n_used; ++u)
                                if (idsp[tok * n_used + u] == e) pairs.push_back(tok * (int) n_used + u);
                        int cnt = (int) pairs.size() - start;
                        while (cnt > 0) {
                            int take = std::min(cnt, 32);
                            tiles.push_back({ e, start, take, 0 });
                            start += take; cnt -= take;
                        }
                    }
                    int n_tiles = (int) tiles.size();
                    const int n_sgs = 8;
                    bar_init(16 * n_sgs);
                    for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
                    host_cl::g_use_sg_bar = true;
                    for (int ti = 0; ti < n_tiles; ++ti) {
                        for (int gy = 0; gy < (int) ((R + 127) / 128); ++gy) {
                            std::vector<std::thread> th;
                            for (int sg = 0; sg < n_sgs; ++sg) {
                                for (int lane = 0; lane < 16; ++lane) {
                                    th.emplace_back([=, &al_all, &meta, &cb65k, &xq, &xd, &pairs, &tiles, &out] {
                                        host_cl::g_lid = lane; host_cl::g_lid1 = sg;
                                        host_cl::g_group_id[0] = ti; host_cl::g_group_id[1] = gy; host_cl::g_group_id[2] = 0;
                                        k_trellis_i8::kernel_fv51_trellis_mm_id_i8(
                                            pbuf, 0, (const char *) al_all->data, 0, al_all->nb[1],
                                            (const char *) meta->data, 0, meta->nb[1],
                                            cb65k.data(), (const char *) xq.data(), xd.data(),
                                            pairs.data(), tiles.data(), &n_tiles,
                                            (int) n_used, (int) ne11,
                                            (char *) out.data(), 0, (uint64_t) R * sizeof(float), (uint64_t) (R * n_used) * sizeof(float),
                                            (int) R, (int) ntr, per_slot, rep);
                                    });
                                }
                            }
                            for (auto & t : th) t.join();
                        }
                    }
                    host_cl::g_use_sg_bar = false;
                    for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
                    bar_fini();
                }
            }
            const double e_raw = nmse(out_raw.data(), (const float *) y->data, (size_t) (R * n_used * T));
            float max_diff_rep = 0.0f;
            for (size_t i = 0; i < out_raw.size(); ++i) max_diff_rep = std::max(max_diff_rep, std::fabs(out_raw[i] - out_sg[i]));
            char msg[112];
            snprintf(msg, sizeof(msg), "FV51_TRELLIS_MM_ID_I8 T=%lld per_slot=%d vs CPU (nmse=%.2g)", (long long) T, per_slot, e_raw);
            CHECK(e_raw < 2e-4, msg);
            snprintf(msg, sizeof(msg), "FV51_TRELLIS_MM_ID_I8 T=%lld per_slot=%d SG16-repack bit-exact", (long long) T, per_slot);
            CHECK(max_diff_rep == 0.0f, msg);
            ggml_free(ctx);
        }
    }
}

void t_nf_mm_dpas_and_bm8() {
    // 0624: Test BM=8 NF3/NF4/NF5 matvec (N=5 EAGLE-3 verify & N=10 multi-chunk)
    // AND SG16 FP16 XMX DPAS kernel_mul_mm_fv51_f32 (M=70, N=35 non-multiples) vs CPU!
    const ggml_type qtypes[3] = { GGML_TYPE_NF3_FV51, GGML_TYPE_NF4_FV51, GGML_TYPE_NF5_FV51 };
    const int64_t K = 256, M = 70, N = 35;
    std::vector<float> xd((size_t) (K * N));
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = std::sinf(0.11f * (float) i + 0.3f);
    for (int ti = 0; ti < 3; ++ti) {
        ggml_type qt = qtypes[ti];
        ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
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

        // BM=8 matvec on N=10 slice
        ggml_tensor * x10 = ggml_view_2d(ctx, x, K, 10, x->nb[1], 0);
        std::vector<float> got_mv((size_t) (M * 10), 0.0f);
        if (ti == 0)      run_nf_mv(w, x10, got_mv.data(), k_nf3::kernel_mul_mv_fv51_f32);
        else if (ti == 1) run_nf_mv(w, x10, got_mv.data(), k_nf4::kernel_mul_mv_fv51_f32);
        else              run_nf_mv(w, x10, got_mv.data(), k_nf5::kernel_mul_mv_fv51_f32);
        const double e_mv = nmse(got_mv.data(), (const float *) y->data, (size_t) (M * 10));
        char msg[96];
        snprintf(msg, sizeof(msg), "MUL_MAT %s BM=8 matvec N=10 M=70 vs CPU", ggml_type_name(qt));
        CHECK(e_mv < 1e-10, msg);

        // SG16 FP16 XMX DPAS GEMM on M=70, N=35
        std::vector<float> got_mm((size_t) (M * N), 0.0f);
        const int n_sgs = 4;
        bar_init(16 * n_sgs);
        for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
        host_cl::g_use_sg_bar = true;
        for (int gx = 0; gx < (int) ((N + 31) / 32); ++gx) {
            for (int gy = 0; gy < (int) ((M + 63) / 64); ++gy) {
                std::vector<std::thread> th;
                for (int sg = 0; sg < n_sgs; ++sg) {
                    for (int lane = 0; lane < 16; ++lane) {
                        th.emplace_back([=, &w, &x, &got_mm] {
                            host_cl::g_lid = lane; host_cl::g_lid1 = sg;
                            host_cl::g_group_id[0] = gx; host_cl::g_group_id[1] = gy; host_cl::g_group_id[2] = 0;
                            auto run_k = [&](auto fn) {
                                fn((char *) w->data, 0, (char *) x->data, 0, (char *) got_mm.data(), 0,
                                   (int) K, (int) M, 1, 1, w->nb[1], w->nb[2], w->nb[3],
                                   (int) N, 1, 1, x->nb[1], x->nb[2], x->nb[3],
                                   (uint64_t) M * sizeof(float), (uint64_t) M * sizeof(float), (uint64_t) M * sizeof(float));
                            };
                            if (ti == 0)      run_k(k_nf3::kernel_mul_mm_fv51_f32);
                            else if (ti == 1) run_k(k_nf4::kernel_mul_mm_fv51_f32);
                            else              run_k(k_nf5::kernel_mul_mm_fv51_f32);
                        });
                    }
                }
                for (auto & t : th) t.join();
            }
        }
        host_cl::g_use_sg_bar = false;
        for (int sg = 0; sg < n_sgs; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
        bar_fini();
        const double e_mm = nmse(got_mm.data(), (const float *) y->data, (size_t) (M * N));
        snprintf(msg, sizeof(msg), "MUL_MAT %s SG16 FP16 DPAS GEMM M=70 N=35 vs CPU (nmse=%.2g)", ggml_type_name(qt), e_mm);
        CHECK(e_mm < 1e-5, msg);
        ggml_free(ctx);
    }
}

void t_loop_control_f16() {
    // 0624: Verify LOOP_CONTROL accepts F16 weights, computes exact reach bytes, and matches unfused chain!
    const int64_t d = 256, nt = 5, rank = 64;
    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * cur    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    ggml_tensor * msg    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    ggml_tensor * down   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2 * d, rank);
    ggml_tensor * gain   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rank, d);
    ggml_tensor * forget = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rank, d);
    ggml_tensor * w_f32  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, d);
    CHECK(ggml_loop_control_refuse(cur, msg, down, gain, forget) == nullptr, "LOOP_CONTROL accepts all-F16 weights");
    CHECK(ggml_loop_control_refuse(cur, msg, down, w_f32, forget) != nullptr, "LOOP_CONTROL refuses mixed F16/F32 weights");

    for (int64_t i = 0; i < d * nt; ++i) {
        ((float *) cur->data)[i] = 0.5f * std::sinf(0.07f * (float) i);
        ((float *) msg->data)[i] = 0.8f * std::cosf(0.05f * (float) i);
    }
    for (int64_t i = 0; i < 2 * d * rank; ++i) ((uint16_t *) down->data)[i] = ggml_fp32_to_fp16(0.05f * std::sinf(0.11f * (float) i));
    for (int64_t i = 0; i < rank * d; ++i) {
        ((uint16_t *) gain->data)[i]   = ggml_fp32_to_fp16(0.1f * std::cosf(0.13f * (float) i));
        ((uint16_t *) forget->data)[i] = ggml_fp32_to_fp16(0.1f * std::sinf(0.17f * (float) i));
    }
    ggml_tensor * op = ggml_loop_control(ctx, cur, msg, down, gain, forget, 1e-6f);
    ggml_loop_control_plan plan{};
    ggml_loop_control_plan_make(op, 20, &plan);
    CHECK(plan.reach_down == ggml_nbytes(down) && plan.reach_gain == ggml_nbytes(gain) && plan.reach_forget == ggml_nbytes(forget),
          "LOOP_CONTROL F16 plan reach matches tensor nbytes");

    // Unfused reference chain on same F16 weights
    ggml_tensor * gcat = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, d, 1, nt), ggml_reshape_3d(ctx, msg, d, 1, nt), 1);
    gcat = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gcat, 1e-6f), 2 * d, nt);
    ggml_tensor * g = ggml_mul_mat(ctx, down, gcat);
    ggml_tensor * gn = ggml_tanh(ctx, ggml_mul_mat(ctx, gain, g));
    ggml_tensor * fg = ggml_tanh(ctx, ggml_mul_mat(ctx, forget, g));
    ggml_tensor * ch = ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, fg, cur)), ggml_mul(ctx, gn, msg));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);
    ggml_build_forward_expand(gf, ch);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_free(cpu);

    const double e = nmse((const float *) op->data, (const float *) ch->data, (size_t) (d * nt));
    CHECK(e < 1e-6, "LOOP_CONTROL F16 CPU op vs unfused F16 chain");
    if (!(e < 1e-6)) printf("  loop_control f16 nmse=%g\n", e);
    ggml_free(ctx);
}


void t_rot_sg16() {
    // 0625: Coalesced zero-SLM multi-WG SG16 rotation (hsz=128, 256, 1024) forward & inverse vs reference
    const struct { int nb; int hsz; int ne1; int ne2; } cases[] = {
        { 9, 128, 8, 2 },
        { 9, 256, 3, 1 },
        { 3, 1024, 2, 1 },
    };
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const auto & tc : cases) {
        const int C = tc.nb * tc.hsz;
        const int nrows = tc.ne1 * tc.ne2;
        std::vector<float> x(C * nrows), sg(C), Q(tc.nb * tc.nb);
        for (float & v : x) v = dist(rng);
        for (float & v : sg) v = dist(rng) >= 0.0f ? 1.0f : -1.0f;
        for (float & v : Q) v = dist(rng) * 0.4f;
        for (int inv = 0; inv <= 1; ++inv) {
            std::vector<float> ref(C * nrows, 0.0f), got(C * nrows, 0.0f);
            // Reference kernel_fv51_rot_f32 (single-thread replay; uses FV51_LOCAL)
            bar_init(1);
            host_cl::g_use_sg_bar = false;
            for (int r = 0; r < nrows; ++r) {
                host_cl::g_group = r; host_cl::g_lid = 0; host_cl::g_lsize = 1;
                k_rot_embed::kernel_fv51_rot_f32(
                    (const char *) x.data(), 0, (size_t) C * 4, (size_t) C * tc.ne1 * 4, 0, tc.ne1, tc.ne2, 1,
                    (const char *) sg.data(), 0, (const char *) Q.data(), 0,
                    (char *) ref.data(), 0, (size_t) C * 4, (size_t) C * tc.ne1 * 4, 0, C, tc.nb, inv);
            }
            bar_fini();

            // Fast SG16 kernel (multi-WG 2D launch)
            const int n_sgs = (tc.hsz == 1024) ? 4 : 1;
            const int nth = n_sgs * 16;
            float red[4][16] = {};
            host_cl::g_red = red;
            bar_init(nth);
            for (int sg_i = 0; sg_i < n_sgs; ++sg_i) pthread_barrier_init(&host_cl::g_sg_bar[sg_i], nullptr, 16);
            host_cl::g_use_sg_bar = true;
            for (int r = 0; r < nrows; ++r) {
                for (int blk = 0; blk < tc.nb; ++blk) {
                    std::vector<std::thread> th;
                    for (int sg_i = 0; sg_i < n_sgs; ++sg_i) {
                        for (int l = 0; l < 16; ++l) {
                            th.emplace_back([&, r, blk, sg_i, l]() {
                                host_cl::g_group_id[0] = blk; host_cl::g_group_id[1] = r; host_cl::g_group_id[2] = 0;
                                host_cl::g_lid = l; host_cl::g_lid1 = sg_i;
                                host_cl::g_lsize = 16; host_cl::g_lsize1 = n_sgs;
                                host_cl::g_sg = 16;
                                if (tc.hsz == 1024) {
                                    k_rot_embed::kernel_fv51_rot_f32_sg16_1024(
                                        (const char *) x.data(), 0, (size_t) C * 4, (size_t) C * tc.ne1 * 4, 0, tc.ne1, tc.ne2, 1,
                                        (const char *) sg.data(), 0, (const char *) Q.data(), 0,
                                        (char *) got.data(), 0, (size_t) C * 4, (size_t) C * tc.ne1 * 4, 0, C, tc.nb, inv);
                                } else {
                                    k_rot_embed::kernel_fv51_rot_f32_sg16(
                                        (const char *) x.data(), 0, (size_t) C * 4, (size_t) C * tc.ne1 * 4, 0, tc.ne1, tc.ne2, 1,
                                        (const char *) sg.data(), 0, (const char *) Q.data(), 0,
                                        (char *) got.data(), 0, (size_t) C * 4, (size_t) C * tc.ne1 * 4, 0, C, tc.nb, inv);
                                }
                            });
                        }
                    }
                    for (auto & t : th) t.join();
                }
            }
            host_cl::g_use_sg_bar = false;
            for (int sg_i = 0; sg_i < n_sgs; ++sg_i) pthread_barrier_destroy(&host_cl::g_sg_bar[sg_i]);
            bar_fini();

            float max_abs = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
            char msg[160];
            snprintf(msg, sizeof(msg), "FV51_ROT SG16 hsz=%d nb=%d inv=%d vs ref (max_abs=%.2g)", tc.hsz, tc.nb, inv, max_abs);
            CHECK(max_abs < 1e-4f, msg);
        }
    }
}

static void quant_i8_host(const float * x, int n_cols, int K, std::vector<int8_t> & xq, std::vector<float> & xd) {
    const int n32 = K / 32;
    xq.resize((size_t) n_cols * K);
    xd.resize((size_t) n_cols * n32);
    for (int c = 0; c < n_cols; ++c) {
        for (int k32 = 0; k32 < n32; ++k32) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[c * K + k32 * 32 + j]));
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            xd[c * n32 + k32] = d;
            for (int j = 0; j < 32; ++j) {
                int q = (int) std::lrintf(x[c * K + k32 * 32 + j] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                xq[c * K + k32 * 32 + j] = (int8_t) q;
            }
        }
    }
}

void t_nf_i8_dpas_all() {
    // 0625: Repack NF3/4/5 -> SG16 INT8 + M=1, M=1 K-split, M=5 K-split, M=35 DPAS GEMM + raw M=1 SLM
    const ggml_type types[3] = { GGML_TYPE_NF3_FV51, GGML_TYPE_NF4_FV51, GGML_TYPE_NF5_FV51 };
    const int qks[3] = { 128, 128, 64 };
    const int blks[3] = { 50, 66, 42 };
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int ti = 0; ti < 3; ++ti) {
        const int K = 512, M = 64, N = 5;
        const int n_blk = K / qks[ti], n32 = K / 32, nb_r = (M + 15) / 16;
        ggml_init_params p = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, types[ti], K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        // Fill valid NF blocks
        for (int r = 0; r < M; ++r) {
            uint8_t * rp = (uint8_t *) w->data + (size_t) r * w->nb[1];
            for (int b = 0; b < n_blk; ++b) {
                uint8_t * bp = rp + b * blks[ti];
                const uint16_t dh = ggml_fp32_to_fp16(0.25f + 0.5f * std::fabs(dist(rng)));
                bp[0] = (uint8_t) (dh & 0xFF); bp[1] = (uint8_t) (dh >> 8);
                for (int j = 2; j < blks[ti]; ++j) bp[j] = (uint8_t) (rng() & 0xFF);
            }
        }
        for (int i = 0; i < K * N; ++i) ((float *) x->data)[i] = dist(rng);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_graph_compute(cpu, gf);
        ggml_backend_free(cpu);

        std::vector<int8_t> xq; std::vector<float> xd;
        quant_i8_host((const float *) x->data, N, K, xq, xd);

        // 1. Repack NF -> SG16 INT8
        std::vector<uint16_t> dst_d((size_t) nb_r * n_blk * 16, 0);
        std::vector<int32_t>  dst_q((size_t) nb_r * n32 * 128, 0);
        bar_init(16);
        pthread_barrier_init(&host_cl::g_sg_bar[0], nullptr, 16);
        host_cl::g_use_sg_bar = true;
        for (int blk = 0; blk < n_blk; ++blk) {
            for (int rb = 0; rb < nb_r; ++rb) {
                std::vector<std::thread> th;
                for (int l = 0; l < 16; ++l) {
                    th.emplace_back([&, blk, rb, l]() {
                        host_cl::g_gid[0] = l; host_cl::g_gid[1] = rb; host_cl::g_gid[2] = blk;
                        host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = blk;
                        host_cl::g_lid = l; host_cl::g_lid1 = 0; host_cl::g_lsize = 16; host_cl::g_lsize1 = 1; host_cl::g_sg = 16;
                        if (ti == 0) k_nf3::kernel_fv51_repack_sg16_nf_i8((const char *) w->data, 0, w->nb[1], dst_d.data(), dst_q.data(), M, n_blk);
                        else if (ti == 1) k_nf4::kernel_fv51_repack_sg16_nf_i8((const char *) w->data, 0, w->nb[1], dst_d.data(), dst_q.data(), M, n_blk);
                        else k_nf5::kernel_fv51_repack_sg16_nf_i8((const char *) w->data, 0, w->nb[1], dst_d.data(), dst_q.data(), M, n_blk);
                    });
                }
                for (auto & t : th) t.join();
            }
        }
        pthread_barrier_destroy(&host_cl::g_sg_bar[0]);
        bar_fini();

        // 2. Test M=1 ks=4 (kernel_mul_mv_fv51_i8_m1_ks_f32)
        std::vector<float> got_m1(M, 0.0f);
        const int ks = 4;
        bar_init(16 * ks);
        for (int sg = 0; sg < ks; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
        for (int rb = 0; rb < nb_r; ++rb) {
            std::vector<std::thread> th;
            for (int sg = 0; sg < ks; ++sg) {
                for (int l = 0; l < 16; ++l) {
                    th.emplace_back([&, rb, sg, l]() {
                        host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = 0;
                        host_cl::g_gid[2] = 0;
                        host_cl::g_lid = l; host_cl::g_lid1 = sg; host_cl::g_lsize = 16; host_cl::g_lsize1 = ks; host_cl::g_sg = 16;
                        if (ti == 0) k_nf3::kernel_mul_mv_fv51_i8_m1_ks_f32(dst_d.data(), dst_q.data(), (const char *) xq.data(), xd.data(), (char *) got_m1.data(), 0, K, M, 1, 1, 0, 0);
                        else if (ti == 1) k_nf4::kernel_mul_mv_fv51_i8_m1_ks_f32(dst_d.data(), dst_q.data(), (const char *) xq.data(), xd.data(), (char *) got_m1.data(), 0, K, M, 1, 1, 0, 0);
                        else k_nf5::kernel_mul_mv_fv51_i8_m1_ks_f32(dst_d.data(), dst_q.data(), (const char *) xq.data(), xd.data(), (char *) got_m1.data(), 0, K, M, 1, 1, 0, 0);
                    });
                }
            }
            for (auto & t : th) t.join();
        }
        // 3. Test M=5 ks=4 (kernel_mul_mm_fv51_i8_m8_ks_f32)
        std::vector<float> got_m5(M * N, 0.0f);
        for (int rb = 0; rb < nb_r; ++rb) {
            std::vector<std::thread> th;
            for (int sg = 0; sg < ks; ++sg) {
                for (int l = 0; l < 16; ++l) {
                    th.emplace_back([&, rb, sg, l]() {
                        host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = 0;
                        host_cl::g_gid[2] = 0;
                        host_cl::g_lid = l; host_cl::g_lid1 = sg; host_cl::g_lsize = 16; host_cl::g_lsize1 = ks; host_cl::g_sg = 16;
                        if (ti == 0) k_nf3::kernel_mul_mm_fv51_i8_m8_ks_f32(dst_d.data(), dst_q.data(), (const char *) xq.data(), xd.data(), (char *) got_m5.data(), 0, K, M, N, 1, 1, (size_t) M * 4, 0, 0);
                        else if (ti == 1) k_nf4::kernel_mul_mm_fv51_i8_m8_ks_f32(dst_d.data(), dst_q.data(), (const char *) xq.data(), xd.data(), (char *) got_m5.data(), 0, K, M, N, 1, 1, (size_t) M * 4, 0, 0);
                        else k_nf5::kernel_mul_mm_fv51_i8_m8_ks_f32(dst_d.data(), dst_q.data(), (const char *) xq.data(), xd.data(), (char *) got_m5.data(), 0, K, M, N, 1, 1, (size_t) M * 4, 0, 0);
                    });
                }
            }
            for (auto & t : th) t.join();
        }
        host_cl::g_use_sg_bar = false;
        for (int sg = 0; sg < ks; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
        bar_fini();

        const double e1 = nmse(got_m1.data(), (const float *) y->data, M);
        const double e5 = nmse(got_m5.data(), (const float *) y->data, M * N);
        char msg[160];
        snprintf(msg, sizeof(msg), "NF%d SG16 INT8 DPAS M=1 ks=4 (nmse=%.2g) & M=5 ks=4 (nmse=%.2g)", ti + 3, e1, e5);
        CHECK(e1 < 1e-4 && e5 < 1e-4, msg);
        ggml_free(ctx);
    }
}

void t_moe_and_lm_i8_cache() {
    // 0625: Exact SG16 INT8 MoE full-decode cache (mv_ks, m8_ks) & dense LM Tier 3 cache (lm_i8_m8)
    const int R = 32, ntr = 2, K = ntr * 576, n_expert = 4, n_used = 2, n_tok = 5, rate = 6;
    const int nb_r = (R + 15) / 16, n32 = ntr * 18;
    std::mt19937 rng(9901);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    ggml_init_params p = { 32 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    // Codebook LUT (4 x 1024 entries, int8)
    ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
    for (int i = 0; i < 4096; ++i) ((int8_t *) lut->data)[i] = (int8_t) ((i * 29 + 11) % 73 - 36);
    std::vector<uint32_t> cb65k(65536);
    // Populate cb65k via kernel_fv51_build_cb65k
    {
        bar_init(1);
        host_cl::g_use_sg_bar = false;
        for (int idx = 0; idx < 65536; ++idx) {
            host_cl::g_gid[0] = idx;
            k_trellis::kernel_fv51_build_cb65k((const char *) lut->data, 0, cb65k.data());
        }
        bar_fini();
    }

    // Build MoE payload + meta + alpha + ids + x
    const int tile_bytes = 18 * rate;
    const size_t ex_bytes = (size_t) R * ntr * tile_bytes;
    ggml_tensor * pay   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (ex_bytes * n_expert));
    ggml_tensor * alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, n_expert);
    ggml_tensor * meta  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_expert);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
    for (size_t i = 0; i < ex_bytes * n_expert; ++i) ((uint8_t *) pay->data)[i] = (uint8_t) (rng() & 0xFF);
    for (int i = 0; i < R * n_expert; ++i) ((uint16_t *) alpha->data)[i] = ggml_fp32_to_fp16(0.5f + 0.3f * dist(rng));
    for (int e = 0; e < n_expert; ++e) {
        int32_t * me = (int32_t *) meta->data + e * 4;
        me[0] = rate; me[1] = rate; me[2] = (int32_t) (e * ex_bytes); me[3] = (int32_t) (e * ex_bytes);
    }
    for (int t = 0; t < n_tok; ++t) {
        ((int32_t *) ids->data)[t * n_used + 0] = (t) % n_expert;
        ((int32_t *) ids->data)[t * n_used + 1] = (t + 2) % n_expert;
    }
    for (int i = 0; i < K * n_tok; ++i) ((float *) x->data)[i] = dist(rng);

    ggml_tensor * y_ref = ggml_fv51_trellis_mm_id(ctx, pay, alpha, meta, lut, x, ids, 0);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y_ref);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_graph_compute(cpu, gf);
    ggml_backend_free(cpu);

    std::vector<int8_t> xq; std::vector<float> xd;
    quant_i8_host((const float *) x->data, n_tok, K, xq, xd);

    // 1. Repack MoE -> exact SG16 INT8 cache
    std::vector<int32_t> moe_q((size_t) n_expert * nb_r * n32 * 128, 0);
    bar_init(16);
    pthread_barrier_init(&host_cl::g_sg_bar[0], nullptr, 16);
    host_cl::g_use_sg_bar = true;
    for (int z = 0; z < n_expert * ntr; ++z) {
        for (int rb = 0; rb < nb_r; ++rb) {
            std::vector<std::thread> th;
            for (int l = 0; l < 16; ++l) {
                th.emplace_back([&, z, rb, l]() {
                    host_cl::g_gid[0] = l; host_cl::g_gid[1] = rb; host_cl::g_gid[2] = z;
                    host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = z;
                    host_cl::g_lid = l; host_cl::g_lid1 = 0; host_cl::g_lsize = 16; host_cl::g_lsize1 = 1; host_cl::g_sg = 16;
                    k_trellis_i8::kernel_fv51_repack_moe_i8_full(
                        (const char *) pay->data, 0, (const char *) meta->data, 0, meta->nb[1],
                        cb65k.data(), moe_q.data(), R, n_expert, ntr, 0);
                });
            }
            for (auto & t : th) t.join();
        }
    }
    pthread_barrier_destroy(&host_cl::g_sg_bar[0]);
    bar_fini();

    // 2. Test M=1 kernel_fv51_moe_i8_mv_ks vs CPU ref
    std::vector<float> got_m1(R * n_used, 0.0f);
    const int ks = 2;
    bar_init(16 * ks);
    for (int sg = 0; sg < ks; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
    for (int u = 0; u < n_used; ++u) {
        for (int rb = 0; rb < nb_r; ++rb) {
            std::vector<std::thread> th;
            for (int sg = 0; sg < ks; ++sg) {
                for (int l = 0; l < 16; ++l) {
                    th.emplace_back([&, u, rb, sg, l]() {
                        host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = u;
                        host_cl::g_gid[2] = u;
                        host_cl::g_lid = l; host_cl::g_lid1 = sg; host_cl::g_lsize = 16; host_cl::g_lsize1 = ks; host_cl::g_sg = 16;
                        k_trellis_i8::kernel_fv51_moe_i8_mv_ks(
                            moe_q.data(), (const char *) alpha->data, 0, alpha->nb[1],
                            (const char *) ids->data, 0, ids->nb[0],
                            (const char *) xq.data(), xd.data(),
                            (char *) got_m1.data(), 0, (size_t) R * 4, R, n_expert, 1, n_used, ntr);
                    });
                }
            }
            for (auto & t : th) t.join();
        }
    }
    // 3. Build host route tiles for M=5 and test kernel_fv51_moe_i8_m8_ks & kernel_fv51_trellis_m8_id_i8_ks
    std::vector<int32_t> pairs;
    std::vector<host_cl::int4> tiles;
    for (int ex = 0; ex < n_expert; ++ex) {
        int start = (int) pairs.size();
        for (int t = 0; t < n_tok; ++t) {
            for (int u = 0; u < n_used; ++u) {
                if (((int32_t *) ids->data)[t * n_used + u] == ex) pairs.push_back(t * n_used + u);
            }
        }
        int cnt = (int) pairs.size() - start;
        if (cnt > 0) tiles.push_back({ ex, start, cnt, 0 });
    }
    int n_tiles = (int) tiles.size();
    std::vector<float> got_moe_m5(R * n_used * n_tok, 0.0f), got_tr_m5(R * n_used * n_tok, 0.0f);
    for (int ti = 0; ti < n_tiles; ++ti) {
        for (int rb = 0; rb < nb_r; ++rb) {
            std::vector<std::thread> th;
            for (int sg = 0; sg < ks; ++sg) {
                for (int l = 0; l < 16; ++l) {
                    th.emplace_back([&, ti, rb, sg, l]() {
                        host_cl::g_group_id[0] = ti; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = 0;
                        host_cl::g_lid = l; host_cl::g_lid1 = sg; host_cl::g_lsize = 16; host_cl::g_lsize1 = ks; host_cl::g_sg = 16;
                        k_trellis_i8::kernel_fv51_moe_i8_m8_ks(
                            moe_q.data(), (const char *) alpha->data, 0, alpha->nb[1],
                            (const char *) xq.data(), xd.data(),
                            pairs.data(), tiles.data(), &n_tiles, n_used, 1,
                            (char *) got_moe_m5.data(), 0, (size_t) R * 4, (size_t) R * n_used * 4, R, ntr);
                        k_trellis_i8::kernel_fv51_trellis_m8_id_i8_ks(
                            (const char *) pay->data, 0, (const char *) alpha->data, 0, alpha->nb[1],
                            (const char *) meta->data, 0, meta->nb[1], cb65k.data(),
                            (const char *) xq.data(), xd.data(),
                            pairs.data(), tiles.data(), &n_tiles, n_used, 1,
                            (char *) got_tr_m5.data(), 0, (size_t) R * 4, (size_t) R * n_used * 4, R, ntr, 0, 0);
                    });
                }
            }
            for (auto & t : th) t.join();
        }
    }
    host_cl::g_use_sg_bar = false;
    for (int sg = 0; sg < ks; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
    bar_fini();

    const double em1  = nmse(got_m1.data(), (const float *) y_ref->data, R * n_used);
    const double em5  = nmse(got_moe_m5.data(), (const float *) y_ref->data, R * n_used * n_tok);
    const double etr5 = nmse(got_tr_m5.data(), (const float *) y_ref->data, R * n_used * n_tok);
    float max_moe_vs_tr = 0.0f;
    for (size_t i = 0; i < got_moe_m5.size(); ++i) max_moe_vs_tr = std::max(max_moe_vs_tr, std::fabs(got_moe_m5[i] - got_tr_m5[i]));
    char msg[200];
    snprintf(msg, sizeof(msg), "MoE SG16 INT8 cache mv_ks(%.2g) m8_ks(%.2g) trellis_m8(%.2g) exact_diff=%.2g", em1, em5, etr5, max_moe_vs_tr);
    CHECK(em1 < 1e-4 && em5 < 1e-4 && etr5 < 1e-4 && max_moe_vs_tr < 1e-5f, msg);

    // 4. Dense LM Tier 3 repack + kernel_fv51_trellis_lm_i8_m8 (N=1 & N=5)
    ggml_tensor * pay_d = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) (ntr * tile_bytes), R);
    std::memcpy(pay_d->data, pay->data, ex_bytes);
    ggml_tensor * al_d  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, R);
    std::memcpy(al_d->data, alpha->data, R * 2);
    ggml_tensor * x_2d  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
    std::memcpy(x_2d->data, x->data, (size_t) K * n_tok * 4);
    ggml_tensor * y_lm  = ggml_fv51_trellis_mm(ctx, pay_d, al_d, lut, x_2d, rate, K);
    ggml_cgraph * gf2   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf2, y_lm);
    ggml_backend_t cpu2 = ggml_backend_cpu_init();
    ggml_backend_graph_compute(cpu2, gf2);
    ggml_backend_free(cpu2);

    std::vector<int32_t> lm_q((size_t) nb_r * n32 * 128, 0);
    bar_init(16);
    pthread_barrier_init(&host_cl::g_sg_bar[0], nullptr, 16);
    host_cl::g_use_sg_bar = true;
    for (int tile = 0; tile < ntr; ++tile) {
        for (int rb = 0; rb < nb_r; ++rb) {
            std::vector<std::thread> th;
            for (int l = 0; l < 16; ++l) {
                th.emplace_back([&, tile, rb, l]() {
                    host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = rb; host_cl::g_group_id[2] = tile;
                    host_cl::g_lid = l; host_cl::g_lid1 = 0; host_cl::g_lsize = 16; host_cl::g_lsize1 = 1; host_cl::g_sg = 16;
                    k_trellis_i8::kernel_fv51_repack_trellis_dense_i8(
                        (const char *) pay_d->data, 0, pay_d->nb[1], cb65k.data(), lm_q.data(), R, ntr, rate);
                });
            }
            for (auto & t : th) t.join();
        }
    }
    pthread_barrier_destroy(&host_cl::g_sg_bar[0]);
    bar_fini();

    std::vector<float> got_lm1(R, 0.0f), got_lm5(R * n_tok, 0.0f);
    bar_init(64);
    for (int sg = 0; sg < 4; ++sg) pthread_barrier_init(&host_cl::g_sg_bar[sg], nullptr, 16);
    for (int gb = 0; gb < (R + 63) / 64; ++gb) {
        std::vector<std::thread> th;
        for (int sg = 0; sg < 4; ++sg) {
            for (int l = 0; l < 16; ++l) {
                th.emplace_back([&, gb, sg, l]() {
                    host_cl::g_group_id[0] = 0; host_cl::g_group_id[1] = gb; host_cl::g_group_id[2] = 0;
                    host_cl::g_lid = l; host_cl::g_lid1 = sg; host_cl::g_lsize = 16; host_cl::g_lsize1 = 4; host_cl::g_sg = 16;
                    k_trellis_i8::kernel_fv51_trellis_lm_i8_m8(lm_q.data(), (const char *) al_d->data, 0, (const char *) xq.data(), xd.data(), (char *) got_lm1.data(), 0, (size_t) R * 4, R, ntr, 1);
                    k_trellis_i8::kernel_fv51_trellis_lm_i8_m8(lm_q.data(), (const char *) al_d->data, 0, (const char *) xq.data(), xd.data(), (char *) got_lm5.data(), 0, (size_t) R * 4, R, ntr, n_tok);
                });
            }
        }
        for (auto & t : th) t.join();
    }
    host_cl::g_use_sg_bar = false;
    for (int sg = 0; sg < 4; ++sg) pthread_barrier_destroy(&host_cl::g_sg_bar[sg]);
    bar_fini();

    const double elm1 = nmse(got_lm1.data(), (const float *) y_lm->data, R);
    const double elm5 = nmse(got_lm5.data(), (const float *) y_lm->data, R * n_tok);
    snprintf(msg, sizeof(msg), "LM Tier 3 SG16 INT8 cache N=1(%.2g) & N=5(%.2g)", elm1, elm5);
    CHECK(elm1 < 1e-4 && elm5 < 1e-4, msg);
    ggml_free(ctx);
}

}

int main() {
    t_rot();
    t_embed();
    t_trellis_mm();
    t_trellis_mm_batched();
    t_trellis_mm_id();
    t_trellis_mm_id_batched();
    t_nf_mv();
    t_trellis_i8_and_repack();
    t_nf_mm_dpas_and_bm8();
    t_loop_control_f16();
    t_rot_sg16();
    t_nf_i8_dpas_all();
    t_moe_and_lm_i8_cache();
    if (g_fail == 0) { printf("test-opencl-fv51: ALL PASSED\n"); return 0; }
    printf("test-opencl-fv51: %d FAILURE(S)\n", g_fail);
    return 1;
}
