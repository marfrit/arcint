// ggml-opencl-cpy-route.h - the copy dispatch's kernel choice as one pure function (no cl_ call,
// no backend state), so a CPU test can feed it a graph node's real shapes and strides.
//
// ggml_cl_cpy tries four optional kernels before the type-paired generic ones, in this order:
//   flat:  a contiguous f32 -> f32 copy of equal element counts over the whole device;
//   rows:  the same shape with rows contiguous on both sides, the source's and the
//          destination's dim-0 stride a float and the rows at least 256 long;
//   t01:   a (0,1)-swapped f32 copy whose strides ggml_cl_cpy_t01_eligible accepts;
//   pack:  f32 -> f32 with a row shorter than 32 elements, one workgroup spreading a row.
// Anything else runs the generic per-row kernel: a strided destination view, a source and a
// destination whose dimensions differ, a short row, or a type pair the switch below names.
// GGML_OPENCL_CPY_FLAT=0 drops flat and rows; GGML_OPENCL_CPY_TRANSPOSE=1 enables t01.
#ifndef GGML_OPENCL_CPY_ROUTE_H
#define GGML_OPENCL_CPY_ROUTE_H

#include <stddef.h>
#include <stdint.h>

#include "ggml-opencl-cpy-t01.h"

enum ggml_cl_cpy_route_kind {
    GGML_CL_CPY_ROUTE_FLAT,
    GGML_CL_CPY_ROUTE_ROWS,
    GGML_CL_CPY_ROUTE_T01,
    GGML_CL_CPY_ROUTE_PACK,
    GGML_CL_CPY_ROUTE_GENERIC,
};

struct ggml_cl_cpy_route_args {
    int ts0, ts1;              // the source's and the destination's tensor type
    const int64_t * ne0;       // the source's four dimensions
    const size_t  * nb0;       // the source's four byte strides
    uint64_t nelem0;           // the source's element count
    const int64_t * ne1;       // the destination's four dimensions
    const size_t  * nb1;       // the destination's four byte strides
    uint64_t nelem1;           // the destination's element count
    int flat_on;               // GGML_OPENCL_CPY_FLAT is not "0"
    int t01_on;                // GGML_OPENCL_CPY_TRANSPOSE is not 0
    int has_flat, has_rows, has_pack, has_t01;   // the optional kernels the program built
};

// ggml_is_contiguous for an f32 tensor: nb[0] == 4 (unless ne[0] == 1) and each following stride
// the previous stride times that dimension's count, an unused dimension (ne == 1) exempt
static inline int ggml_cl_cpy_contig_f32(const int64_t * ne, const size_t * nb) {
    size_t next_nb = sizeof(float);
    if (ne[0] != 1 && nb[0] != next_nb) {
        return 0;
    }
    next_nb *= (size_t) ne[0];
    for (int i = 1; i < 4; ++i) {
        if (ne[i] != 1 && nb[i] != next_nb) {
            return 0;
        }
        next_nb *= (size_t) ne[i];
    }
    return 1;
}

static inline enum ggml_cl_cpy_route_kind ggml_cl_cpy_route(const struct ggml_cl_cpy_route_args * a) {
    if (a->flat_on && a->has_flat && a->ts0 == 0 && a->ts1 == 0 &&
        ggml_cl_cpy_contig_f32(a->ne0, a->nb0) && ggml_cl_cpy_contig_f32(a->ne1, a->nb1) &&
        a->nelem0 == a->nelem1) {
        return GGML_CL_CPY_ROUTE_FLAT;
    }
    if (a->flat_on && a->has_rows && a->ts0 == 0 && a->ts1 == 0 &&
        a->ne0[0] == a->ne1[0] && a->ne0[1] == a->ne1[1] && a->ne0[2] == a->ne1[2] && a->ne0[3] == a->ne1[3] &&
        a->nb0[0] == sizeof(float) && a->nb1[0] == sizeof(float) && a->ne0[0] >= 256) {
        return GGML_CL_CPY_ROUTE_ROWS;
    }
    if (a->t01_on && a->has_t01 &&
        ggml_cl_cpy_t01_eligible(a->ts0, a->ts1, a->ne0, a->nb0, a->ne1, a->nb1)) {
        return GGML_CL_CPY_ROUTE_T01;
    }
    if (a->ts0 == 0 && a->ts1 == 0 && a->ne0[0] < 32 && a->has_pack) {
        return GGML_CL_CPY_ROUTE_PACK;
    }
    return GGML_CL_CPY_ROUTE_GENERIC;
}

#endif // GGML_OPENCL_CPY_ROUTE_H
