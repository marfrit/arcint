// ggml-opencl-get-rows-route.h - the GET_ROWS type answer as one pure function (no cl_ call, no
// backend state), so a CPU test can feed it a graph node's real types and strides.
//
// ggml_get_rows builds an F32 destination over an I32 id tensor (an I32 table keeps I32), so the
// answer is the table's type plus, for the low-bit layouts, the shape and this build's kernels:
//   i32:        an I32 table needs an I32 destination as well;
//   f32, f16:   always;
//   bf16:       the f16 kernel reads it - this backend converts a bf16 tensor once on upload and
//               holds it as f16 in the device buffer (ggml_type_size(BF16) is the f16 width) - so an
//               F32 destination and dim 0 one element wide is all the kernel needs;
//   q8_0:       the get_rows kernels, which load at the first buffer allocation;
//   q3_k, q2_k: those kernels, a table in planes, no view, a contiguous table, F32 destination;
//   q4_0:       not in a SOA_Q build, which flattens the blocks;
// anything else stays on the CPU (supports_op logs its downgrade line).
// The caller fills the facts only it can know: contiguity, the planar layout and the kernels the
// program built.
#ifndef GGML_OPENCL_GET_ROWS_ROUTE_H
#define GGML_OPENCL_GET_ROWS_ROUTE_H

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

enum ggml_cl_get_rows_kind {
    GGML_CL_GET_ROWS_NO = 0,
    GGML_CL_GET_ROWS_YES,
};

struct ggml_cl_get_rows_args {
    enum ggml_type t_src0, t_ids, t_dst;       // the table, the ids, the node's own type
    const int64_t * ne0;                       // the table's four dimensions
    const size_t  * nb0;                       // the table's four byte strides
    size_t type_size0;                         // ggml_type_size(t_src0): one element of dim 0
    int contig0;                               // ggml_is_contiguous(table)
    int no_view0;                              // table->view_src == NULL
    size_t view_offs0;                         // table->view_offs
    int planar0;                               // ggml_cl_lb_planar(table): a low-bit table in planes
    int soa_q;                                 // GGML_OPENCL_SOA_Q is compiled in
    int has_q8_0, has_q3_k, has_q2_k;          // the get_rows kernels the program built
};

static inline enum ggml_cl_get_rows_kind ggml_cl_get_rows_route(const struct ggml_cl_get_rows_args * a) {
    switch (a->t_src0) {
        case GGML_TYPE_I32:
            return a->t_dst == GGML_TYPE_I32 ? GGML_CL_GET_ROWS_YES : GGML_CL_GET_ROWS_NO;
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
            return GGML_CL_GET_ROWS_YES;
        case GGML_TYPE_BF16:
            // the device holds a bf16 tensor as f16 (the upload converts it), so the f16 kernel reads
            // it: an F32 destination, I32 ids and dim 0 one element wide are all it takes
            return (a->t_ids == GGML_TYPE_I32 && a->t_dst == GGML_TYPE_F32 &&
                    (a->ne0[0] == 1 || a->nb0[0] == a->type_size0))
                       ? GGML_CL_GET_ROWS_YES
                       : GGML_CL_GET_ROWS_NO;
        case GGML_TYPE_Q8_0:
            return a->has_q8_0 ? GGML_CL_GET_ROWS_YES : GGML_CL_GET_ROWS_NO;
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
            return ((a->t_src0 == GGML_TYPE_Q3_K ? a->has_q3_k : a->has_q2_k) && a->planar0 && a->no_view0 &&
                    a->view_offs0 == 0 && a->contig0 && a->t_ids == GGML_TYPE_I32 && a->t_dst == GGML_TYPE_F32)
                       ? GGML_CL_GET_ROWS_YES
                       : GGML_CL_GET_ROWS_NO;
        case GGML_TYPE_Q4_0:
            return a->soa_q ? GGML_CL_GET_ROWS_NO : GGML_CL_GET_ROWS_YES;
        default:
            return GGML_CL_GET_ROWS_NO;
    }
}

#endif // GGML_OPENCL_GET_ROWS_ROUTE_H