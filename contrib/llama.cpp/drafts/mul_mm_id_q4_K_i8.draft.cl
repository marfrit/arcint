// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// Reference OpenCL kernels for closing the lossless Qwen4-35B-A3B UD-Q4_K_XL
// prefill gap on Arc Pro B70 (SG16, Xe2) without requantizing weights:
//
//   1. kernel_kq_mm_id_quant_i8_xs:
//      Extends kernel_kq_mm_id_quant_i8 (mul_mm_kq_i8.cl, patch 0000-09) to
//      emit the exact per-32 activation float sum `xsum` alongside `xq` and
//      `xd`, so Q4_K's `-dmin * m * xsum` term is exact.
//
//   2. kernel_mul_mm_id_q4_K_i8:
//      Exact SG16 int8 XMX DPAS MUL_MAT_ID kernel for Q4_K SoA planes
//      (q, s, d, dm). Because Q4_K codes are unsigned 4-bit values in [0, 15],
//      they fit verbatim in signed int8 [0, 15] — zero weight requantization.
//      Uses intel_sub_group_i8_i8_matrix_mad_k32 (same as Q8_0 in patch 0167)
//      and keeps the -dmin * m * xsum term exact.
//
// Integration notes (on a tree with apply-series.sh applied at pin 74e7f44):
//   - Append to ggml/src/ggml-opencl/kernels/mul_mm_kq_i8.cl inside #if SG == 16.
//   - Add `cl_kernel kernel_mul_mm_id_q4_K_i8 = nullptr;` and
//     `cl_kernel kernel_kq_mm_id_quant_i8_xs = nullptr;` to
//     ggml_backend_opencl_context.
//   - Extend kq_i8_fmt_allowed / i8_kernel dispatch in ggml_cl_mul_mat_id_kq()
//     to accept ti == 0 (GGML_TYPE_Q4_K) when ne00 % 256 == 0 && ne01 % 16 == 0
//     and GGML_OPENCL_KQ_MM_ID_I8_FMT includes "q4_k".
//   - Note: SoA Q4_K planes have q (128 B/superblock), s (12 B/superblock),
//     d (half/superblock), dm (half/superblock). Pass prealloc_kq2_xs (already
//     declared in 0000-01) for `xsum` (size >= ne11 * ne12 * (ne00 / 32) * 4).
//   - Gate: test-backend-ops -b GPUOpenCL -o MUL_MAT_ID -p type_a=q4_K,
//     plus full-prompt KL <= 0.03 nats vs. kernel_mul_mm_id_kq_f16 (0000-09),
//     and register/spill check via GGML_OPENCL_KINFO=1.

#ifdef SG16_Q4K_DRAFT_REFERENCE

// Same helpers as mul_mv_kq_q8_1.cl (0000-01)
static inline uint kq_i8_kbyte(uint3 w, int k) {
    const uint v = k < 4 ? w.s0 : (k < 8 ? w.s1 : w.s2);
    return (v >> (8 * (k & 3))) & 0xFFu;
}

static inline void kq_i8_scale_min_pair(global const uchar * s, int j,
                                        float * sc0, float * m0,
                                        float * sc1, float * m1) {
    const uint3 w = vload3(0, (global const uint *) s);
    const int k0 = 2 * j, k1 = 2 * j + 1;
    if (j < 2) {
        *sc0 = (float) (kq_i8_kbyte(w, k0) & 63u);
        *m0  = (float) (kq_i8_kbyte(w, k0 + 4) & 63u);
        *sc1 = (float) (kq_i8_kbyte(w, k1) & 63u);
        *m1  = (float) (kq_i8_kbyte(w, k1 + 4) & 63u);
    } else {
        *sc0 = (float) ((kq_i8_kbyte(w, k0 + 4) & 0xFu) | ((kq_i8_kbyte(w, k0 - 4) >> 6) << 4));
        *m0  = (float) ((kq_i8_kbyte(w, k0 + 4) >> 4)   | ((kq_i8_kbyte(w, k0) >> 6) << 4));
        *sc1 = (float) ((kq_i8_kbyte(w, k1 + 4) & 0xFu) | ((kq_i8_kbyte(w, k1 - 4) >> 6) << 4));
        *m1  = (float) ((kq_i8_kbyte(w, k1 + 4) >> 4)   | ((kq_i8_kbyte(w, k1) >> 6) << 4));
    }
}

// Activation quantizer matching kernel_kq_mm_id_quant_i8 (0000-09) plus exact
// per-32 float sum `xsum` for Q4_K's -dmin * m * xsum term.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_kq_mm_id_quant_i8_xs(
        global const float * x, ulong offx, ulong nb1,
        global char * xq, global float * xd, global float * xsum,
        int ne00, int ne11, int ne12) {
    const int n32 = ne00 / 32;
    const int kb  = (int) get_global_id(0);
    const int col = (int) get_global_id(1);
    if (kb >= n32 || col >= ne11 * ne12) {
        return;
    }
    const int tok = col % ne11;
    const int ch  = col / ne11;
    global const float * src = (global const float *) ((global const char *) x + offx +
                               (ulong) ch * nb1 * (ulong) ne11 + (ulong) tok * nb1) + kb * 32;
    float xv[32];
    float sum = 0.f;
    _Pragma("unroll")
    for (int i = 0; i < 32; ++i) {
        xv[i] = src[i];
        sum += xv[i];
    }
    kq_s8 q[32];
    float sc;
    kq_i8_quant32(xv, q, &sc);
    global char * dst = xq + (ulong) col * ne00 + (ulong) kb * 32;
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) {
        ((global uint *) dst)[j] =
            (uint) (uchar) q[4 * j] |
            ((uint) (uchar) q[4 * j + 1] << 8) |
            ((uint) (uchar) q[4 * j + 2] << 16) |
            ((uint) (uchar) q[4 * j + 3] << 24);
    }
    xd[(ulong) col * n32 + kb]   = sc;
    xsum[(ulong) col * n32 + kb] = sum;
}

// Exact Q4_K MUL_MAT_ID on SG16 int8 XMX DPAS.
// One work-group per (route tile, I8XTHR output rows), same grid as
// kernel_mul_mm_id_q8_0_i8 (patch 0167).
//
// `q`, `s`, `d`, `dm` are the flat SoA planes for Q4_K (ne00 % 256 == 0).
// Note: for each 256-weight superblock (k0 .. k0+255), all 8 sub-blocks of
// activation (xa), scales (xs), and float sums (xm) are staged into SLM once.
// Then each lane accumulates the 4 (lo, hi) sub-block pairs using exact 4-bit
// unsigned codes [0, 15] as signed int8 [0, 15] in DPAS.
//
// Note on -dmin * m * xsum:
//   For every pair slot in the tile, xsum is accumulated per sub-block outside
//   the DPAS instruction:
//     acc[g] += convert_float8(tf) * (float8)(d * sc) * xd_vec
//             - (float8)(dm * m) * xm_vec;
//   Alternatively, hoisting `const float8 m_acc` over K is also possible if
//   register pressure allows; here it is accumulated directly per superblock
//   to keep the live set minimal and match I8_STORE directly.
//
//   VERIFY on B70: check byte layout of Q4_K q plane in ggml-opencl's
//   kernel_convert_block_q4_K (128 B/superblock: jb=0..3, each 32 B holds
//   lo nibble = sub-block 2*jb, hi nibble = sub-block 2*jb+1, matching
//   mul_mv_kq_q8_1.cl's mv_q45_K).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_id_q4_K_i8(
        global const uchar * q,  ulong offq,
        global const uchar * s,  ulong offs,
        global const half  * dp, ulong offd_p,
        global const half  * dmp, ulong offdm,
        global const char  * xq, global const float * xd, global const float * xsum,
        global const int   * pairs, global const int4 * tiles, global const int * n_tiles,
        int n_used, int ne11,
        global char * dst, ulong offd, ulong nb1, ulong nb2,
        int ne00, int ne01) {
    I8_COLS
    const int nsb = ne00 / 256;
    const int n32 = ne00 / 32;
    const ulong rr = active ? (ulong) r : 0;
    const ulong wrow0 = (ulong) te.x * (ulong) ne01;

    local uchar xa[I8XT * 256];
    local float xs[I8XT * 8];
    local float xm[I8XT * 8];

    for (int k0 = 0; k0 < ne00; k0 += 256) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int u = get_local_linear_id(); u < I8XT * 16; u += I8XTHR) {
            const int row = u >> 4, unit = u & 15;
            const int j = unit >> 1, hpart = unit & 1;
            uchar16 v = (uchar16) (0);
            if (te.y + row < te.y + te.z) {
                v = vload16(0, (global const uchar *) (xq +
                    (ulong) kq_i8_col(pairs[te.y + row], n_used, ne11) * (ulong) ne00 +
                    (ulong) k0 + (ulong) j * 32 + (ulong) hpart * 16));
            }
            vstore16(v, 0, xa + (j * I8XT + row) * 32 + hpart * 16);
        }
        for (int u = get_local_linear_id(); u < I8XT * 8; u += I8XTHR) {
            const int j = u / I8XT, row = u % I8XT;
            if (te.y + row < te.y + te.z) {
                const ulong cidx = (ulong) kq_i8_col(pairs[te.y + row], n_used, ne11) * (ulong) n32 +
                                   (ulong) (k0 / 32) + (ulong) j;
                xs[j * I8XT + row] = xd[cidx];
                xm[j * I8XT + row] = xsum[cidx];
            } else {
                xs[j * I8XT + row] = 0.f;
                xm[j * I8XT + row] = 0.f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (active) {
            const ulong sblk = (wrow0 + rr) * (ulong) nsb + (ulong) (k0 / 256);
            const float d    = (float) ((global const half *) ((global const char *) dp  + offd_p))[sblk];
            const float dm   = (float) ((global const half *) ((global const char *) dmp + offdm))[sblk];
            global const uchar * sp = s + offs + sblk * 12;
            global const uchar * qp = q + offq + sblk * 128;

            _Pragma("unroll")
            for (int jb = 0; jb < 4; ++jb) {
                float sc0, m0, sc1, m1;
                kq_i8_scale_min_pair(sp, jb, &sc0, &m0, &sc1, &m1);
                const float ws0 = d * sc0, wm0 = dm * m0;
                const float ws1 = d * sc1, wm1 = dm * m1;

                const uint4 qa = vload4(0, (global const uint *) (qp + jb * 32));
                const uint4 qb = vload4(0, (global const uint *) (qp + jb * 32 + 16));
                // Unsigned 4-bit codes [0, 15] fit verbatim in signed int8 [0, 15].
                const int8 bq_lo = (int8) (
                    as_int(qa.s0 & 0x0F0F0F0Fu), as_int(qa.s1 & 0x0F0F0F0Fu),
                    as_int(qa.s2 & 0x0F0F0F0Fu), as_int(qa.s3 & 0x0F0F0F0Fu),
                    as_int(qb.s0 & 0x0F0F0F0Fu), as_int(qb.s1 & 0x0F0F0F0Fu),
                    as_int(qb.s2 & 0x0F0F0F0Fu), as_int(qb.s3 & 0x0F0F0F0Fu));
                const int8 bq_hi = (int8) (
                    as_int((qa.s0 >> 4) & 0x0F0F0F0Fu), as_int((qa.s1 >> 4) & 0x0F0F0F0Fu),
                    as_int((qa.s2 >> 4) & 0x0F0F0F0Fu), as_int((qa.s3 >> 4) & 0x0F0F0F0Fu),
                    as_int((qb.s0 >> 4) & 0x0F0F0F0Fu), as_int((qb.s1 >> 4) & 0x0F0F0F0Fu),
                    as_int((qb.s2 >> 4) & 0x0F0F0F0Fu), as_int((qb.s3 >> 4) & 0x0F0F0F0Fu));

                const int jlo = 2 * jb;
                const int jhi = jlo + 1;
                _Pragma("unroll")
                for (int g = 0; g < I8XT / 8; ++g) {
                    const short8 av_lo = as_short8(intel_sub_group_block_read_us8(
                        (local const ushort *) (xa + (jlo * I8XT + g * 8) * 32)));
                    const short8 av_hi = as_short8(intel_sub_group_block_read_us8(
                        (local const ushort *) (xa + (jhi * I8XT + g * 8) * 32)));
                    const int8 tf_lo = intel_sub_group_i8_i8_matrix_mad_k32(av_lo, bq_lo, (int8) (0));
                    const int8 tf_hi = intel_sub_group_i8_i8_matrix_mad_k32(av_hi, bq_hi, (int8) (0));
                    acc[g] += convert_float8(tf_lo) * (float8) (ws0) * vload8(0, xs + jlo * I8XT + g * 8)
                            - (float8) (wm0) * vload8(0, xm + jlo * I8XT + g * 8);
                    acc[g] += convert_float8(tf_hi) * (float8) (ws1) * vload8(0, xs + jhi * I8XT + g * 8)
                            - (float8) (wm1) * vload8(0, xm + jhi * I8XT + g * 8);
                }
            }
        }
    }
    I8_STORE
}

#endif // SG16_Q4K_DRAFT_REFERENCE
