// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// Wide (512-column band) SG16 int8 XMX DPAS MUL_MAT_ID kernel for IQ3_S
// experts (Qwen3.8-Flash-Next's default quant).
//
// Modelled directly on kernel_mul_mm_id_iq4_nl_i8_wide (patch 0190,
// mul_mm_kq_i8_wide.cl) and kernel_mul_mm_id_iq3_s_i8 (patch 0000-09,
// mul_mm_kq_i8.cl). One work-group covers a (route tile, 512-column band)
// instead of a 128-column band, so the tile's staged activations are filled
// once per 512 output rows instead of 4x as often.
//
// Integration notes (on a tree with apply-series.sh applied at pin 74e7f44):
//   - Append inside `#if SG == 16` in ggml/src/ggml-opencl/kernels/mul_mm_kq_i8_wide.cl.
//   - Create `backend_ctx->kernel_mul_mm_id_iq3_s_i8_wide` alongside
//     `kernel_mul_mm_id_iq4_nl_i8_wide` in load_cl_kernels() (patch 0191).
//   - Extend `i8w_kernel` selection in ggml_cl_mul_mat_id_kq():
//       ti == 10 ? backend_ctx->kernel_mul_mm_id_iq3_s_i8_wide : ...
//   - Gate with `GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_FMT=iq3_s
//     GGML_OPENCL_KQ_MM_ID_I8_WIDE=1` (and test 64-pair tiles with _XT=64).
//   - Note: check bounds via ggml_cl_kq_plane_bounds for IQ3_S (110 B/superblock)
//     and confirm 0 spills on B70 with GGML_OPENCL_KINFO=1.

#ifdef SG16_IQ3S_WIDE_DRAFT_REFERENCE

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_id_iq3_s_i8_wide(
        global const uchar * q, ulong offq, global const half * dp,
        global const char * xq, global const float * xd,
        global const int * pairs, global const int4 * tiles, global const int * n_tiles,
        int n_used, int ne11,
        global char * dst, ulong offd, ulong nb1, ulong nb2,
        int ne00, int ne01) {
    (void) dp;   // IQ3_S stores its f16 d inside each 110-byte superblock plane
    I8W_COLS
    const int nbr = ne00 / 256;
    const ulong nblk = (ulong) ne01 * (ulong) nbr;
    const ulong rr0 = act0 ? (ulong) r0 : 0;
    const ulong rr1 = act1 ? (ulong) r1 : 0;
    global const uchar * B = q + offq + (ulong) te.x * nblk * 110;

    I8W_STAGE
        const kq_u32 zero = 0u;
        kq_u32 w0[8] = { zero, zero, zero, zero, zero, zero, zero, zero };
        kq_u32 w1[8] = { zero, zero, zero, zero, zero, zero, zero, zero };
        float ws0 = 0.f, ws1 = 0.f;
        const int sb = kq_i8_iq3s_sb(kb), p = kq_i8_iq3s_p(kb);

        if (act0) {
            const ulong bi = rr0 * (ulong) nbr + (ulong) sb;
            const uchar d0 = B[bi * 2], d1 = B[bi * 2 + 1];
            const float d  = (float) as_half((ushort) ((uint) d0 | ((uint) d1 << 8)));
            const int sc   = kq_i8_iq3s_sc(B[nblk * 106 + bi * 4 + (p >> 1)], p);
            ws0 = d * (float) (1 + 2 * sc);
            const uint2 qw = vload2(bi * 8 + p, (global const uint *) (B + nblk * 2));
            const kq_u32 s0 = ((global const uint *) (B + nblk * 74))[bi * 8 + p];
            const kq_u32 qh = B[nblk * 66 + bi * 8 + p];
            kq_i8_decode_iq3s(qw.s0, qw.s1, s0, qh, iq3s_grid, w0);
        }
        if (act1) {
            const ulong bi = rr1 * (ulong) nbr + (ulong) sb;
            const uchar d0 = B[bi * 2], d1 = B[bi * 2 + 1];
            const float d  = (float) as_half((ushort) ((uint) d0 | ((uint) d1 << 8)));
            const int sc   = kq_i8_iq3s_sc(B[nblk * 106 + bi * 4 + (p >> 1)], p);
            ws1 = d * (float) (1 + 2 * sc);
            const uint2 qw = vload2(bi * 8 + p, (global const uint *) (B + nblk * 2));
            const kq_u32 s0 = ((global const uint *) (B + nblk * 74))[bi * 8 + p];
            const kq_u32 qh = B[nblk * 66 + bi * 8 + p];
            kq_i8_decode_iq3s(qw.s0, qw.s1, s0, qh, iq3s_grid, w1);
        }

        const int8 bq0 = (int8) (as_int(w0[0]), as_int(w0[1]), as_int(w0[2]), as_int(w0[3]),
                                 as_int(w0[4]), as_int(w0[5]), as_int(w0[6]), as_int(w0[7]));
        const int8 bq1 = (int8) (as_int(w1[0]), as_int(w1[1]), as_int(w1[2]), as_int(w1[3]),
                                 as_int(w1[4]), as_int(w1[5]), as_int(w1[6]), as_int(w1[7]));
        I8W_DPAS(ws0, bq0, ws1, bq1)
    I8W_STORE
}

#endif // SG16_IQ3S_WIDE_DRAFT_REFERENCE
