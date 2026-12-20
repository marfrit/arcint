// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// Reference unrolled 1-token Q4_K expert matvec specialization, modelled on
// inferzero's ARC_MOE_T1_AHEAD (moe_t1_ahead_q4k on Xe2HPG: -20% on Q4_K
// gate/up on Arc Pro B70 UD-Q4_K_XL, bit-for-bit identical).
//
// What changes vs. mv_q45_K in mul_mv_kq_q8_1.cl (patch 0000-01):
//   - Compile Q4_K ONLY (never Q5_K — inferzero measured +5% regression on
//     Q5_K down on B70) with a fixed superblock count `-DKQ_ID_Q4K_NB=8`
//     (matching Qwen4-35B-A3B's K = 2048 = 8 * 256).
//   - `#pragma unroll` over the superblock loop so IGC issues weight loads
//     across steps ahead of the first dot_acc_sat_4x8packed_us_int.
//   - Identical operations and accumulation order as mv_q45_K -> bit-identical.
//
// Integration notes (on a tree with apply-series.sh applied at pin 74e7f44):
//   - Add as an optional build variant of mul_mv_kq_q8_1.cl with
//     `-DN_DST=<ndst> -DN_SIMDGROUP=4 -DNCOLS=1 -DQSG=16 -DKQ_ID_Q4K_NB=8`.
//   - Gate behind `GGML_OPENCL_KQ_ID_Q4K_UNROLL=1` (default 0 until proven on
//     B70 with `_CHECK=1` byte-identity and interleaved ms/tok A/B).
//   - Dispatch in ggml_cl_mul_mat_id_kq() only when:
//       ti == 0 (GGML_TYPE_Q4_K) && ne00 == KQ_ID_Q4K_NB * 256 &&
//       !gemm && n_tok == 1 && !kq_rl_on (or apply the same unroll to
//       kernel_mul_mv_id_kq_rl / kernel_mul_mv_id_gu_kq_rl in patch 0525).
//   - Also audit arcint's Q5_K kernels with `GGML_OPENCL_KINFO=1` + `ocloc`:
//     inferzero saw a 10x B70 gap (7.26 ms -> 0.71 ms) when Q5_K decode_w8
//     loops stayed rolled (17 branches, 124 indirect GRF accesses).

#ifdef Q4K_T1_UNROLL_DRAFT_REFERENCE

#ifndef KQ_ID_Q4K_NB
#define KQ_ID_Q4K_NB 8
#endif

static inline void mv_q4_K_unrolled(
        global const uchar * q, global const uchar * sp,
        global const half * dp, global const half * dmp,
        ulong blk0, int first_row, int ne01,
        global const char * xq, global const float * xd, global const float * xs,
        global float * out, ulong res) {
    const int lane = get_sub_group_local_id();
    const int p = lane & 7, j = p >> 1, h = p & 1;
    global const char  * xq2 = xq + res;
    global const float * xd2 = xd + res / 32;
    const int n32 = KQ_ID_Q4K_NB * 8;

    float acc[N_DST][1];
    #pragma unroll
    for (int r = 0; r < N_DST; ++r) {
        acc[r][0] = 0.f;
    }

    // Fixed compile-time trip count: 4 iterations per lane for K = 2048.
    // Unrolling exposes independent global loads across steps to IGC.
    #pragma unroll
    for (int step = 0; step < KQ_ID_Q4K_NB / 2; ++step) {
        const int ib = step * 2 + (lane >> 3);
        const int b32lo = ib * 8 + 2 * j, b32hi = b32lo + 1;
        const uint4 xl  = vload4(0, (global const uint *) (xq  + b32lo * 32 + 16 * h));
        const uint4 xh  = vload4(0, (global const uint *) (xq  + b32hi * 32 + 16 * h));
        const uint4 xl2 = vload4(0, (global const uint *) (xq2 + b32lo * 32 + 16 * h));
        const uint4 xh2 = vload4(0, (global const uint *) (xq2 + b32hi * 32 + 16 * h));
        const float dl  = xd[b32lo],  dh  = xd[b32hi];
        const float dl2 = xd2[b32lo], dh2 = xd2[b32hi];
        const float sl  = xs[b32lo],  sh  = xs[b32hi];

        #pragma unroll
        for (int r = 0; r < N_DST; ++r) {
            if (first_row + r >= ne01) break;
            const ulong b = blk0 + (ulong) r * KQ_ID_Q4K_NB + (ulong) ib;
            const uint4 qw = vload4(0, (global const uint *) (q + b * 128 + j * 32 + 16 * h));
            const uint4 wl = qw & 0x0F0F0F0Fu;
            const uint4 wh = (qw >> 4) & 0x0F0F0F0Fu;

            float sc0, m0, sc1, m1;
            scale_min_pair(sp + b * 12, j, &sc0, &m0, &sc1, &m1);
            const float d  = vload_half(0, dp + b);
            const float dm = vload_half(0, dmp + b);

            const int il  = dot4_us(wl, xl),  ih  = dot4_us(wh, xh);
            const int il2 = dot4_us(wl, xl2), ih2 = dot4_us(wh, xh2);
            acc[r][0] += d * (sc0 * (dl * (float) il + dl2 * (float) il2) +
                              sc1 * (dh * (float) ih + dh2 * (float) ih2))
                       - dm * 0.5f * (m0 * sl + m1 * sh);
        }
    }
    reduce_store(acc, out, 0, first_row, ne01);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mv_id_q4_K_q8_1_nb8(
        global const uchar * q, global const uchar * s,
        global const half * d, global const half * dm,
        global const char * xq, global const float * xd, global const float * xs,
        global const char * ids, ulong offi, ulong nbi1, int n_used, int ne11,
        global char * dst, ulong offd, ulong nb1, ulong nb2, int ne00, int ne01, ulong res) {
    ID_PROLOGUE
    mv_q4_K_unrolled(q, s, d, dm, blk0, first_row, ne01, cxq, cxd,
                     xs + (ulong) col * (ne00 / 32), out, res);
}

#endif // Q4K_T1_UNROLL_DRAFT_REFERENCE
