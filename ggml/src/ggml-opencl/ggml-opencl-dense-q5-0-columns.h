// ggml-opencl-dense-q5-0-columns.h - the dense Q5_0 MUL_MAT's column answer as one pure
// function (no cl_ call, no backend state), so a CPU test can feed it a graph node's real facts.
//
// A dense Q5_0 product [K, M] x [K, cols] has two device arms on the Intel (SoA) path, and they
// differ in how often the weight is read:
//   - the flat matvec (mul_mv_q5_0_f32_flat.cl) walks one column per r1: it reads each weight
//     block once per column, so its weight traffic is cols x the weight's bytes.
//   - the tiled GEMM (mul_mm_q5_0_f32_l4_lm.cl) computes a 64 x 64 tile: it reads each weight
//     block once per 64-column tile, whatever the column count, and both its store guards
//     (dr + cr < ne01, dc + cc < ne11) mask a short tile, so a column count below 64 is correct
//     there, only partially used.
// One column is the matvec's own case (a decode step). From two columns the tile reads the
// weight once where the matvec reads it per column; the matvec keeps a multi-column product
// where the tile is not built (it then pays a weight pass a column) or where the card's floor
// rules it out.
//
// The K guard is the tile's own: it steps K in blocks of 32 (BK in the kernel), a Q5_0 block.
// The contiguity guard is the dispatch's: both arms address rows by their number.
//
// The floor is a fact of the build (tile_min_cols), not of the shape, and it is measured: the
// default is 32. A floor of 2 hands the tile every column from two up, and measured at 4 columns
// with the batch-4 product the per-column matvec is the faster arm there - 147.0 t/s at the
// floor of 32, 85.8 t/s at the floor of 2 (one run each, the fusion off). So 16 to 31 columns
// keep the per-column matvec and 32 is the tile's first column count. The caller reads the floor
// once and passes it in, so the answer stays pure.
#ifndef GGML_OPENCL_DENSE_Q5_0_COLUMNS_H
#define GGML_OPENCL_DENSE_Q5_0_COLUMNS_H

#include <stdint.h>

#include "ggml.h"

// the column floor the tiled GEMM asks for when the caller has no floor of its own
#define GGML_CL_DENSE_Q5_0_TILE_MIN_DEFAULT 32

enum ggml_cl_dense_q5_0_columns_route {
    GGML_CL_DENSE_Q5_0_COLS_NONE = 0,   // not this product
    GGML_CL_DENSE_Q5_0_COLS_ONE,        // one column: the flat matvec, one weight pass
    GGML_CL_DENSE_Q5_0_COLS_TILE,       // the 64-column tile: one weight pass per tile
    GGML_CL_DENSE_Q5_0_COLS_PER_COL,    // no tile: the flat matvec, a weight pass a column
};

struct ggml_cl_dense_q5_0_columns_args {
    enum ggml_type t_weight;   // the MUL_MAT's weight type (src0)
    int64_t n_k;               // ne00: the depth the two arms step in 32-value blocks
    int64_t n_rows;            // ne01: the output rows
    int64_t n_cols;            // ne11: the columns of src1 (one is a decode step)
    int contig_w;              // the weight is contiguous
    int contig_a;              // the activation is contiguous
    int flat_built;            // kernel_mul_mv_q5_0_f32_flat is on this device
    int tile_built;            // kernel_mul_mm_q5_0_f32_l4_lm is on this device
    int tile_min_cols;         // the tile's column floor on this build
};

// the floor a caller's raw value means: below 2 there is no floor, so the default applies
static inline int ggml_cl_dense_q5_0_tile_min_cols(int raw) {
    return raw >= 2 ? raw : GGML_CL_DENSE_Q5_0_TILE_MIN_DEFAULT;
}

static inline enum ggml_cl_dense_q5_0_columns_route ggml_cl_dense_q5_0_columns_route(
        const struct ggml_cl_dense_q5_0_columns_args * a) {
    if (a->t_weight != GGML_TYPE_Q5_0) {
        return GGML_CL_DENSE_Q5_0_COLS_NONE;
    }
    if (a->n_k <= 0 || a->n_k % 32 != 0) {
        return GGML_CL_DENSE_Q5_0_COLS_NONE;
    }
    if (a->n_rows < 1 || a->n_cols < 1) {
        return GGML_CL_DENSE_Q5_0_COLS_NONE;
    }
    if (!a->contig_w || !a->contig_a) {
        return GGML_CL_DENSE_Q5_0_COLS_NONE;
    }
    if (a->n_cols == 1) {
        return a->flat_built ? GGML_CL_DENSE_Q5_0_COLS_ONE : GGML_CL_DENSE_Q5_0_COLS_NONE;
    }
    if (a->tile_built && a->n_cols >= ggml_cl_dense_q5_0_tile_min_cols(a->tile_min_cols)) {
        return GGML_CL_DENSE_Q5_0_COLS_TILE;
    }
    return a->flat_built ? GGML_CL_DENSE_Q5_0_COLS_PER_COL : GGML_CL_DENSE_Q5_0_COLS_NONE;
}

#endif // GGML_OPENCL_DENSE_Q5_0_COLUMNS_H