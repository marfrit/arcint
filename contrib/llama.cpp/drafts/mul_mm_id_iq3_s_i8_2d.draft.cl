// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// 2D-block int8 XMX DPAS MUL_MAT_ID kernel for IQ3_S experts (Qwen3.8-Flash-Next
// default quant), extending patch 0266 (mul_mm_id_i8_2d.cl, which currently
// supports only IQ4_NL and Q8_0).
//
// Modelled directly on 0266's ID2D_PROLOGUE / ID2D_AREAD / ID2D_HALF_{FULL,PART,NONE}
// route-packed activation pipeline (GGML_OPENCL_KQ_MM_ID_I8_2D=1):
//   - Route-packed activations `xq` (`[n_pairs, K]`, int8) and block-major scales
//     `xd` (`[n32, tp]`, f32) are read once per route tile with 2D block reads.
//   - IQ3_S stores 110 bytes per 256-weight superblock plane (SoA inside each
//     expert): d[2] (f16), qs[64], qh[8], signs[32], scales[4] (0000-09 / 0190).
//   - Because IQ3_S decodes 8 sub-blocks of 32 weights per 256-weight superblock
//     through `iq3s_grid[512]` into signed int8 `w[8]`, each sub-group holds 16
//     expert rows and feeds `intel_sub_group_i8_i8_matrix_mad_k32` directly.
//
// 128-GRF vs 256-GRF MoE tile sweep checklist (B70):
//   1. Compile `mul_mm_id_i8_2d.cl` with both `-cl-intel-128-GRF-per-thread`
//      and `-cl-intel-256-GRF-per-thread` via `ocloc` (bmg-g31).
//   2. Check `tools/audit_q5k_isa.py --pattern iq3_s --strict <dump_dir>` for
//      0 spills, 0 `_1_` retry dumps, and minimal indirect GRF usage.
//   3. Sweep on B70 with:
//        GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_FMT=iq3_s
//        GGML_OPENCL_KQ_MM_ID_I8_2D=1  (compare ID2D_PAIR=0 vs ID2D_PAIR=1)
//      against `mul_mm_id_iq3_s_i8_wide.draft.cl` (_WIDE=1, _XT=32/64).
//   4. Gate with `test-backend-ops -b GPUOpenCL -o MUL_MAT_ID -p type_a=iq3_s`
//      and verify decode KL <= 0.03 nats (0266 parity bar).

#ifdef SG16_IQ3S_ID2D_DRAFT_REFERENCE

// Integration notes for 0266 (mul_mm_id_i8_2d.cl & kq_i8_ops.inc):
//   - Extend `kq_id2d_refusal` / `type_ok` to accept `GGML_TYPE_IQ3_S`.
//   - Verify K % 256 == 0 for IQ3_S (IQ3_S superblock is 256; unlike IQ4_NL/Q8_0
//     whose K % 32 == 0 passes served down projections).
//   - Dispatch `kernel_mul_mm_id_iq3_s_i8_2d` with the same `ID2D_ARGS` tail
//     plus `q` (planar IQ3_S expert tensor) and `offq`.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_id_iq3_s_i8_2d(
        global const uchar * q, ulong offq,
        ID2D_ARGS) {
    ID2D_PROLOGUE
    const int nbr  = ne00 / 256;
    const ulong nblk = (ulong) ne01 * (ulong) nbr;
    global const uchar * B = q + offq + (ulong) te.x * nblk * 110;
    const int row_l = min(r0 + lane, ne01 - 1);

    // Preload block 0 packed activations for active route tile(s) (ID2D_A0_*).
    ushort acur[ID2D_HT][32];
    ID2D_INIT_A0

    for (int kb = 0; kb < n32; ++kb) {
        const int kbn = min(kb + 1, n32 - 1);
        const int sb  = kb >> 3;           // 256-weight superblock index
        const int p   = kb & 7;            // 32-weight sub-block inside superblock
        const ulong bi = (ulong) row_l * (ulong) nbr + (ulong) sb;

        // Decode this lane's 32 weights (16 rows x K=32) for sub-block (sb, p).
        const uchar d0 = B[bi * 2], d1 = B[bi * 2 + 1];
        const float d  = (float) as_half((ushort) ((uint) d0 | ((uint) d1 << 8)));
        const int sc   = kq_i8_iq3s_sc(B[nblk * 106 + bi * 4 + (p >> 1)], p);
        const float ws = d * (float) (1 + 2 * sc);
        const uint2 qw = vload2(bi * 8 + p, (global const uint *) (B + nblk * 2));
        const kq_u32 s0 = ((global const uint *) (B + nblk * 74))[bi * 8 + p];
        const kq_u32 qh = B[nblk * 66 + bi * 8 + p];

        kq_u32 w[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        kq_i8_decode_iq3s(qw.s0, qw.s1, s0, qh, iq3s_grid, w);
        const int8 bq = (int8) (as_int(w[0]), as_int(w[1]), as_int(w[2]), as_int(w[3]),
                                as_int(w[4]), as_int(w[5]), as_int(w[6]), as_int(w[7]));

        global const float * xp = xd + (ulong) kb * tp + first;
        // Uses 0266's branchless per-tile macros (FULL / PART / NONE) so the
        // inner K loop runs without per-group predicates on full tiles.
        ID2D_STEP_TILES(kbn, bq, ws)
    }

    // Store accumulated [16 rows x ng*8 pairs] via route output offsets oo[].
    ID2D_STORE
}

#endif // SG16_IQ3S_ID2D_DRAFT_REFERENCE
