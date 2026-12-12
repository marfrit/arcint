// ggml-opencl-f32-nc.h - 0401: the F32 skinny path's GEMV route over 1-15 columns and its launch, pure (CPU-testable).
//
// ggml_cl_mul_mat_f32_skinny (ggml-opencl.cpp) serves F32 weights times a few columns on Intel. Up to 8 columns
// kernel_gemv_f32_f32_mc (kernels/mul_mm_f32_f32_l4_lm.cl) takes up to 1,024 rows: one 64-lane work-group an output
// (row, column), the K walk split over the lanes and summed by a local tree. From 9 columns the arm had only the
// split-K tiled GEMM, up to 256 rows; 257 or more rows at 9-15 columns fell through to ggml's tiled GEMM
// (kernel_mul_mm_f32_f32_l4_lm unsplit: a 64 x 64 tile a work-group over the whole K, the
// `op=MUL_MAT type=f32 ... cols=5-15 path=generic reason=no-fast-path` downgrade). The served product there is
// Qwen3.8-Flash-Next's MTP-head router (F32 2,560 -> 512; routers are kept F32 by name, no f16 copy). Now 9-15
// columns at 257 to 1,024 rows take the same GEMV in one launch: the kernel holds no columns in registers (its grid
// is rows x columns, an output a work-group), so no column split is needed. Up to 256 rows keep the split-K tiled
// GEMM (Qwen4-35B-A3B's router, F32 2,048 -> 256, unchanged), and 16 or more columns are unchanged.
//
// Rounding: an output's sum (the lanes' K walk and the 64-wide local tree) does not read the column count, so by
// the kernel's code a column of a 9-15 column product sums in the same order as that column in a 2-8 column product
// of the same weight (and in a 1-column product from 512 rows; below 512 rows a 1-column product with K >= 1024
// takes the split-K GEMV, another order). Checked on a transcription of the kernel, not on a card. Against the tiled
// GEMM it took before, its sum order changes. Weights and sums stay F32: no conversion.
// Cost: the weight row is read once a column (as at 2-8 columns), where the tiled GEMM read it once a tile.
//
// GGML_CL_F32_NC_RED is a test-only mutation hook, undefined in every product build:
//   1: the rule before 0401 (9-15 columns never on the GEMV);
//   2: the launch covers at most 8 columns (columns 8 on left unwritten; every access in bounds, card-safe);
//   3: 9-15 columns take the GEMV from one row (the split-K arm's 1-256 rows captured).
#pragma once

#include <cstddef>
#include <cstdint>

#define GGML_CL_F32_GEMV_MAX_ROWS     1024   // the GEMV's row bound, 1 to 15 columns
#define GGML_CL_F32_GEMV_MAX_COLS     15     // 16 and more columns are the tiled GEMM's
#define GGML_CL_F32_GEMV_FEW_COLS     8      // up to here the GEMV takes any row count to its bound
#define GGML_CL_F32_SPLITK_MAX_ROWS   256    // 9-15 columns up to here stay on the split-K tiled GEMM

// Whether the skinny arm's GEMV takes the product: ne00 = K, ne01 = output rows, ne11 = src1 columns. The type,
// 2-D, contiguity and alignment terms stay at the call site; K a multiple of 64 is the arm's own bound.
static inline bool ggml_cl_f32_gemv_take(int64_t ne00, int64_t ne01, int64_t ne11) {
    if (ne11 < 1 || ne01 < 1 || ne01 > GGML_CL_F32_GEMV_MAX_ROWS || ne00 % 64 != 0) {
        return false;
    }
    if (ne11 <= GGML_CL_F32_GEMV_FEW_COLS) {
        return true;
    }
#if defined(GGML_CL_F32_NC_RED) && GGML_CL_F32_NC_RED == 1
    return false;                                     // the red case: the rule before 0401
#elif defined(GGML_CL_F32_NC_RED) && GGML_CL_F32_NC_RED == 3
    return ne11 <= GGML_CL_F32_GEMV_MAX_COLS;         // the red case: the split-K arm's rows captured
#else
    return ne11 <= GGML_CL_F32_GEMV_MAX_COLS && ne01 > GGML_CL_F32_SPLITK_MAX_ROWS;
#endif
}

// The GEMV's work-groups on the launch's second axis: one an output (row, column), rows fastest.
static inline size_t ggml_cl_f32_gemv_groups(int64_t ne01, int64_t ne11) {
#if defined(GGML_CL_F32_NC_RED) && GGML_CL_F32_NC_RED == 2
    return (size_t) ne01 * (size_t) (ne11 < GGML_CL_F32_GEMV_FEW_COLS ? ne11 : GGML_CL_F32_GEMV_FEW_COLS);   // the red case
#else
    return (size_t) ne01 * (size_t) ne11;
#endif
}
