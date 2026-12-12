// ggml-opencl-f32-k16.h - 0441: an F32 product of K = 16 on its own kernel, the rule and the launch, pure (CPU-testable).
//
// Inkling 2's relative-position table (models/inkling2.cpp: ggml_mul_mat(ggml_pad(attn_rel_bias, 0, 1, 0, 0), Rcur))
// is an F32 product of K = 16 (the relative length) over 1,025 rows (the 1,024-bin extent and the pad bin) with the
// heads times the tokens as columns (24 a token: 96 at a 4-row verify step, 24,576 at a 1,024-token prompt batch; the
// 3-D Rcur's columns lie back to back, so ggml_cl_mul_mat flattens it). src0 is an activation (the pad of the bias
// table), so it has no f16 copy; the skinny F32 arm wants K a multiple of 64 and the tiny-K arm K <= 8, so the product
// fell to ggml's tiled GEMM, kernel_mul_mm_f32_f32_l4_lm: a 64 x 64 output tile a work-group, staged through local
// memory for its one 16-deep K block (`DOWNGRADE op=MUL_MAT type=f32 k=16 cols=16+ path=generic reason=no-fast-path`,
// 48 launches a verify step on the 24-layer model with its 3-pass loop over 12 layers).
//
// From 0441 kernel_mul_mm_f32_f32_k16 (kernels/mul_mm_f32_f32_k16.cl, Intel only, its own program: where it does not
// build the tiled GEMM stays) takes it: a lane a row, 16 lanes a subgroup, the row's 16 values held in registers,
// GGML_CL_F32_K16_COLS columns a work-item, a column's 16 values one row of a subgroup block read. The rule: F32 x F32 -> F32, K = 16 exactly, at least GGML_CL_F32_K16_MIN_ROWS rows (64-lane
// work-groups of rows), src0 2-D and contiguous (a matrix shared by the columns), src1 and dst 2-D and contiguous,
// dst [rows, columns], src0 and src1 at 16-byte offsets (float4 reads). The dispatch calls it where ggml's tiled
// GEMM is launched for an F32 src0, after every other arm: each product it takes was on that GEMM, and no arm loses one.
//
// Rounding: an output is s = mad(a_k, b_k, s) for k = 0..15 from s = 0, which is the tiled GEMM's operation and order
// at K = 16 (one BK block: sums = mad(cache_a, cache_b, sums) for i = 0..15). Both programs are built with the same
// options. So by the kernels' code the bits are the tiled GEMM's; that is checked on a transcription of
// both (tests/test-opencl-f32-k16.cpp), not on a card. Weights and sums stay F32: no conversion.
//
// GGML_CL_F32_K16_RED is a test-only mutation hook, undefined in every product build:
//   1: the rule before 0441 (never taken);
//   2: the launch covers whole groups of GGML_CL_F32_K16_COLS columns only (a remainder of 1-7 columns is left
//      unwritten; every access in bounds);
//   3: the row bound dropped (1 to 255 rows taken).
#pragma once

#include <cstddef>
#include <cstdint>

#define GGML_CL_F32_K16_K        16     // K: the tiled GEMM's one BK block
#define GGML_CL_F32_K16_MIN_ROWS 256    // fewer rows keep the tiled GEMM
#define GGML_CL_F32_K16_COLS     8      // columns a work-item
#define GGML_CL_F32_K16_WG       64     // rows a work-group, a lane a row
#define GGML_CL_F32_K16_MAX      (INT32_MAX / 64)   // rows and columns: the kernel's int arguments and float4 indices

// A product's view for the rule: the extents of src0 (ne0*), src1 (ne1*) and dst (nd*), whether each is contiguous,
// and the byte offsets of src0 and src1 in their buffers.
struct ggml_cl_f32_k16_shape {
    int64_t  ne00, ne01, ne02, ne03;
    int64_t  ne10, ne11, ne12, ne13;
    int64_t  nd0, nd1, nd2, nd3;
    bool     cont0, cont1, contd;
    uint64_t off0, off1;
};

// Whether kernel_mul_mm_f32_f32_k16 takes the product (the type and the vendor stay at the call site).
static inline bool ggml_cl_f32_k16_take(const ggml_cl_f32_k16_shape & s) {
#if defined(GGML_CL_F32_K16_RED) && GGML_CL_F32_K16_RED == 1
    (void) s;
    return false;                                       // the red case: the rule before 0441
#else
#if defined(GGML_CL_F32_K16_RED) && GGML_CL_F32_K16_RED == 3
    const int64_t min_rows = 1;                         // the red case: the row bound dropped
#else
    const int64_t min_rows = GGML_CL_F32_K16_MIN_ROWS;
#endif
    return s.ne00 == GGML_CL_F32_K16_K && s.ne10 == GGML_CL_F32_K16_K &&
           s.ne01 >= min_rows && s.ne01 <= GGML_CL_F32_K16_MAX &&
           s.ne11 >= 1 && s.ne11 <= GGML_CL_F32_K16_MAX &&
           s.ne02 == 1 && s.ne03 == 1 && s.ne12 == 1 && s.ne13 == 1 &&
           s.nd0 == s.ne01 && s.nd1 == s.ne11 && s.nd2 == 1 && s.nd3 == 1 &&
           s.cont0 && s.cont1 && s.contd &&
           s.off0 % 16 == 0 && s.off1 % 16 == 0;
#endif
}

// The launch: the first axis a lane a row in 64-lane work-groups, the second a work-item a group of columns.
static inline size_t ggml_cl_f32_k16_rows_global(int64_t ne01) {
    return (size_t) ((ne01 + GGML_CL_F32_K16_WG - 1) / GGML_CL_F32_K16_WG) * GGML_CL_F32_K16_WG;
}
static inline size_t ggml_cl_f32_k16_col_groups(int64_t ne11) {
#if defined(GGML_CL_F32_K16_RED) && GGML_CL_F32_K16_RED == 2
    return (size_t) (ne11 / GGML_CL_F32_K16_COLS);      // the red case: the remainder's columns not covered
#else
    return (size_t) ((ne11 + GGML_CL_F32_K16_COLS - 1) / GGML_CL_F32_K16_COLS);
#endif
}
