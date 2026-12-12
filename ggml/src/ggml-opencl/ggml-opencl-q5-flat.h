// ggml-opencl-q5-flat.h - the dense Q5_0 flat matvec's rows per work-group (ndst) as one pure
// rule, so a CPU test can feed it a graph node's real shape and a device's compute-unit count.
// No cl_ call, no backend state.
//
// The Intel body (kernels/mul_mv_q5_0_f32_flat.cl) holds ndst accumulators, so one 16-lane
// work-group takes a slice of ndst rows: the rows are independent, the slice is overlap-free,
// and each row's reduction order depends only on ne00 and the lane, never on ndst. Any ndst is
// therefore the same order and one answer. 4 rows a work-group is the wider body: at o_proj it gives 720
// work-groups where a B70 holds a wave of 1024, and the trace prices that launch at 21.34 us
// against 19.42 us for attn_q's 1024 work-groups at the same bytes. 2 rows a work-group doubles
// the work-group count for a shape that leaves the wave unfilled; the same shape with a filled
// wave (attn_q: 1024 work-groups) or a large column grid (ne11 > 1, prefill) keeps 4.
//
// The 4-row body also issues its 4 rows' loads unconditionally (the row guard is in the store
// alone), so a matrix whose row count is not a whole multiple of 4 keeps the 4-row body, whose
// last loads pass the last row there, as before; the split serves whole multiples only.
#ifndef GGML_OPENCL_Q5_FLAT_H
#define GGML_OPENCL_Q5_FLAT_H

#include <stdint.h>

enum {
    GGML_CL_Q5_FLAT_NDST_4 = 4,   // the wide body, the rows a work-group handles without a split
    GGML_CL_Q5_FLAT_NDST_2 = 2,   // the split body, twice the work-groups at half the rows each
};

// CL_DEVICE_MAX_COMPUTE_UNITS -> the 16-lane work-groups a wave holds. Xe2's compute units are
// its vector engines, 8 a core, each 4 threads at 256 GRF, so a core holds 32 sub-groups and a
// 16-lane work-group is one sub-group (as the FA wave comment in ggml-opencl.cpp states).
static inline int ggml_cl_q5_flat_wave(int n_cu) {
    if (n_cu <= 0) {
        return 0;   // no answer from the device: no wave to fill
    }
    return (n_cu / 8) * 32;
}

// the work-groups along the rows at 4 rows per work-group, times the columns (one per launch)
static inline int64_t ggml_cl_q5_flat_wg(int64_t n_rows, int ndst) {
    return n_rows <= 0 ? 0 : (n_rows + ndst - 1) / ndst;
}

static inline int64_t ggml_cl_q5_flat_grid4(int64_t n_rows, int64_t n_cols) {
    return n_cols <= 0 ? 0 : ggml_cl_q5_flat_wg(n_rows, GGML_CL_Q5_FLAT_NDST_4) * n_cols;
}

// the first row a work-group takes, and the store's row guard (first_row + k < n_rows)
static inline int64_t ggml_cl_q5_flat_first_row(int64_t wg, int ndst) {
    return wg * ndst;
}

static inline int ggml_cl_q5_flat_ndst(int64_t n_rows, int64_t n_cols, int wave) {
#ifdef GGML_CL_Q5_FLAT_RED
    (void) n_rows; (void) n_cols; (void) wave;   // the pre-patch dispatch: every shape at 4 rows a work-group
    return GGML_CL_Q5_FLAT_NDST_4;
#endif
    if (n_rows <= 0 || n_cols <= 0 || wave <= 0) {
        return GGML_CL_Q5_FLAT_NDST_4;
    }
    if (n_rows % GGML_CL_Q5_FLAT_NDST_4 != 0) {
        return GGML_CL_Q5_FLAT_NDST_4;   // the body loads 4 rows; a ragged tail would read past the weights
    }
    if (ggml_cl_q5_flat_grid4(n_rows, n_cols) < (int64_t) wave) {
        return GGML_CL_Q5_FLAT_NDST_2;   // the row grid leaves the wave unfilled: split the rows
    }
    return GGML_CL_Q5_FLAT_NDST_4;
}

#endif // GGML_OPENCL_Q5_FLAT_H
