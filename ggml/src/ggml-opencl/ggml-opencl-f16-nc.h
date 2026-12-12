// ggml-opencl-f16-nc.h - 0400: the few-column F16 / BF16 matvec's route and launches, pure (CPU-testable).
//
// kernel_mul_mv_f16_f32_nc and kernel_mul_mv_f16_f32_ksplit (kernels/mul_mv_iq_q8_1.cl) hold 8 columns in
// registers (acc[4][8] and acc[8], ksplit's partial sums in local part[16][8]): a launch takes 1 to 8 columns.
// Before 0400 a product of 9 to 15 columns had no F16 kernel and took ggml's tiled GEMM
// (kernel_mul_mm_f16_f32_l4_lm, the `cols=5-15 path=generic reason=no-fast-path` downgrade); BF16 weights are held
// as f16 on the device, so they took it too. Now such a product runs the same kernel twice: columns 0-7, then
// columns 8 to the end, each launch's src1 and dst offset by its first column. From 16 columns the XMX tile
// (kernel_mul_mm_f16w_f16) is the path, as before; this rule never takes 16 or more.
//
// Rounding: in either kernel a column has its own accumulator, and the walk over K and the reductions over lanes,
// sub-groups and (ksplit) the local partials do not depend on the launch's column count. A column of a 9-15 column
// product is therefore bit-identical to the same column in an 8-column launch; against the tiled GEMM it took
// before, its sum order changes (the same order the 2-8 column products already have).
//
// GGML_CL_F16_NC_RED is a test-only mutation hook, undefined in every product build:
//   1: the rule before 0400 (at most 8 columns, 9-15 left to the tiled GEMM);
//   2: one launch for up to 15 columns (the kernels compute 8 of them);
//   3: the second launch's src1 offset left at column 0.
#pragma once

#include <cstdint>

enum { GGML_CL_F16_NC_NONE = 0, GGML_CL_F16_NC_NC = 1, GGML_CL_F16_NC_KSPLIT = 2 };

#define GGML_CL_F16_NC_LAUNCH_COLS 8    // the columns one launch of either kernel holds
#define GGML_CL_F16_NC_MAX_COLS    15   // 16 and more are the XMX tile's

struct ggml_cl_f16_nc_plan_t {
    int kernel;       // GGML_CL_F16_NC_NONE, _NC or _KSPLIT
    int n_launch;     // 0 for NONE, else 1 or 2
    int c0[2];        // each launch's first src1 column
    int nc[2];        // each launch's column count, 1 to 8
};

// The column and row terms of the dispatch's rule. has_nc / has_ksplit: the two kernels were built; ne00 = K,
// ne01 = output rows, ne11 = src1 columns. The type, 2-D, contiguity and stride terms stay at the call site.
// ksplit: few rows and a long K take a work-group a row (a router, a hyper-connection inject); at one column only
// up to 64 rows, above that the one-row kernel is the faster one.
static inline ggml_cl_f16_nc_plan_t ggml_cl_f16_nc_plan(bool has_nc, bool has_ksplit, int64_t ne00, int64_t ne01,
                                                        int64_t ne11) {
    ggml_cl_f16_nc_plan_t p = { GGML_CL_F16_NC_NONE, 0, { 0, 0 }, { 0, 0 } };
    const bool ksplit = has_ksplit && ne00 >= 1024 && (ne01 <= 64 || (ne01 <= 1024 && ne11 >= 2));
#if defined(GGML_CL_F16_NC_RED) && GGML_CL_F16_NC_RED == 1
    const int64_t max_cols = GGML_CL_F16_NC_LAUNCH_COLS;   // the red case: the rule before 0400
#else
    const int64_t max_cols = GGML_CL_F16_NC_MAX_COLS;
#endif
    if (!has_nc || ne11 < (ksplit ? 1 : 2) || ne11 > max_cols || ne00 % 8 != 0) {
        return p;
    }
    p.kernel = ksplit ? GGML_CL_F16_NC_KSPLIT : GGML_CL_F16_NC_NC;
#if defined(GGML_CL_F16_NC_RED) && GGML_CL_F16_NC_RED == 2
    p.n_launch = 1;   // the red case: every column in one launch
    p.nc[0]    = (int) ne11;
#else
    for (int64_t c = 0; c < ne11; c += GGML_CL_F16_NC_LAUNCH_COLS) {
        p.c0[p.n_launch] = (int) c;
        p.nc[p.n_launch] = (int) (ne11 - c < GGML_CL_F16_NC_LAUNCH_COLS ? ne11 - c : GGML_CL_F16_NC_LAUNCH_COLS);
        ++p.n_launch;
    }
#endif
    return p;
}

// Launch i's byte offsets into src1 and dst: its first column times the column strides.
static inline void ggml_cl_f16_nc_offsets(const ggml_cl_f16_nc_plan_t & p, int i, uint64_t offb, uint64_t nb11,
                                          uint64_t offd, uint64_t nb1, uint64_t * offb_i, uint64_t * offd_i) {
#if defined(GGML_CL_F16_NC_RED) && GGML_CL_F16_NC_RED == 3
    *offb_i = offb;   // the red case: every launch reads src1 from column 0
#else
    *offb_i = offb + (uint64_t) p.c0[i] * nb11;
#endif
    *offd_i = offd + (uint64_t) p.c0[i] * nb1;
}
