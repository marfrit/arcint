// ggml-opencl-mul-mat-id.h - the MUL_MAT_ID dispatch decision as one pure function (no cl_ call,
// no device state), so a CPU test can feed it a graph node's real shapes and strides.
//
// supports_op for MUL_MAT_ID picks the arm that ggml_cl_mul_mat_id then runs:
//   float:  f32/f16/bf16 expert weights, a f32 activation, i32 ids, a f32 destination, all
//           row-contiguous, the counts inside the kernels' int arithmetic;
//   flat:   the per-type flat kernels, a contiguous weight and a contiguous f32 activation
//           (the matvec for a few tokens, the int8 tile for many): q4_0, q5_0, q8_0, mxfp4.
//           Three of the four have no arm above (the kq arm's type index covers the K-quants,
//           the IQ types, Q3_K and Q2_0; the q8_1 arms cover Q8_0 only), so for q4_0, q5_0 and
//           mxfp4 the per-type kernels ARE the fast route. Q8_0 has two of its own: the SoA
//           q8_1 matvec below 16 tokens and the int8 prompt tile above, which is why a q8_0
//           launch that reaches the flat kernels is a decline of that route, not a take;
//   kq:     the SoA k-quant arm, when its kernels are built and the k unit divides ne0;
//   adreno: the Adreno MoE kernels for q4_1/q5_0/q5_1/q4_k/q5_k/q6_k, Adreno builds only.
// Anything else stays on the CPU. Q4_1, Q5_1 and the q*_k group have no general support: they are
// Adreno only, and a build without the Adreno kernels never takes them.
// The caller fills the facts it alone can know (contiguity, the kq type index, the device's arm),
// so this stays a pure decision over the node.
#ifndef GGML_OPENCL_MUL_MAT_ID_H
#define GGML_OPENCL_MUL_MAT_ID_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

enum ggml_cl_mm_id_route {
    GGML_CL_MM_ID_ROUTE_NONE = 0,
    GGML_CL_MM_ID_ROUTE_FLOAT,
    GGML_CL_MM_ID_ROUTE_FLAT,
    GGML_CL_MM_ID_ROUTE_KQ,
    GGML_CL_MM_ID_ROUTE_ADRENO,
};

// what a launch that no SoA arm took reports (the dispatch asks once a launch, prints once a
// process a weight type for a take)
enum ggml_cl_mm_id_report {
    GGML_CL_MM_ID_REPORT_NONE = 0,       // no Intel device: nothing runs past the SoA arms
    GGML_CL_MM_ID_REPORT_FLAT,           // the type owns no arm above: the flat kernels are its route
    GGML_CL_MM_ID_REPORT_DOWNGRADE,      // the type's own arm was wanted and did not take it
};

struct ggml_cl_mm_id_args {
    enum ggml_type ts0, ts1, ts2, tsdst;       // weights, activation, ids, destination
    const int64_t * ne0;                       // weights, four dimensions
    const size_t  * nb0;
    const int64_t * ne1;                       // activation
    const size_t  * nb1;
    const int64_t * ne2;                       // ids
    const int64_t * ne_d;                      // destination
    const size_t  * nb_d;
    size_t type_size0;                         // ggml_type_size(ts0)
    int64_t nblk0;                             // ne0[0] * ne0[1] / ggml_blck_size(ts0)
    int contig0, contig1;                      // ggml_is_contiguous(weights), (activation)
    size_t view_offs0;                         // weights' view_offs
    int kq_index;                              // ggml_cl_kq_type_index(ts0), -1 when not a kq type
    int kq_k_unit;
    int kq_q8_1;                               // kq_q8_1_enabled(backend_ctx)
    int kq_built;                              // ggml_cl_kq_kernels_built(backend_ctx, kq_index, false, true)
    int adreno_build;                          // GGML_OPENCL_USE_ADRENO_KERNELS is compiled in
    int soa_q_build;                           // GGML_OPENCL_SOA_Q is compiled in
    int adreno_moe;                            // use_adreno_moe_kernels(backend_ctx, weights)
    int prec_bf16_or_f32;                      // ggml_prec_get_src(op, 1) is GGML_PREC_BF16 or GGML_PREC_F32
    int kq_downgrade;                          // out: why the kq arm said no, 0 none, 1 shape, 2 kernels
};

static inline int ggml_cl_mm_id_type_in(enum ggml_type ts, const enum ggml_type * types, int n) {
    for (int i = 0; i < n; ++i) {
        if (ts == types[i]) {
            return 1;
        }
    }
    return 0;
}

// the flat group: the types the general section has a per-type kernel for, the slot a type holds
// in the group, -1 for every other type
static inline int ggml_cl_mm_id_flat_index(enum ggml_type ts0) {
    const enum ggml_type flat_types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4 };
    for (int i = 0; i < 4; ++i) {
        if (ts0 == flat_types[i]) {
            return i;
        }
    }
    return -1;
}

// whether the flat kernels are the type's own fast route, i.e. the type has no arm above them.
// Q8_0 is in the flat group and is not here: its MUL_MAT_ID route is the SoA q8_1 matvec (below
// 16 tokens) and the int8 prompt tile (above), so a q8_0 launch that reaches the flat kernels
// came past two arms that said no.
static inline int ggml_cl_mm_id_flat_owns_route(enum ggml_type ts0) {
    if (ts0 == GGML_TYPE_Q8_0) {
        return 0;
    }
    return ggml_cl_mm_id_flat_index(ts0) >= 0;
}

// the line a MUL_MAT_ID launch gets when none of the SoA arms took it: its type's own fast
// kernels (a take) or a real downgrade. The device arm decides whether anything prints.
static inline enum ggml_cl_mm_id_report ggml_cl_mm_id_report(enum ggml_type ts0, int intel) {
    if (!intel) {
        return GGML_CL_MM_ID_REPORT_NONE;
    }
    return ggml_cl_mm_id_flat_owns_route(ts0) ? GGML_CL_MM_ID_REPORT_FLAT : GGML_CL_MM_ID_REPORT_DOWNGRADE;
}

// not const: the kq arm reports why it said no, for supports_op's downgrade line
static inline enum ggml_cl_mm_id_route ggml_cl_mm_id_route(struct ggml_cl_mm_id_args * a) {
    if (a->ts0 == GGML_TYPE_F32 || a->ts0 == GGML_TYPE_F16 || a->ts0 == GGML_TYPE_BF16) {
        const int ok = a->ts1 == GGML_TYPE_F32 && a->ts2 == GGML_TYPE_I32 && a->tsdst == GGML_TYPE_F32 &&
                       a->nb0[0] == a->type_size0 && a->nb1[0] == sizeof(float) && a->nb_d[0] == sizeof(float) &&
                       a->ne0[0] <= INT_MAX - 256 && a->ne_d[0] <= INT_MAX - 64 && a->ne1[1] <= INT_MAX &&
                       a->ne_d[1] <= INT_MAX && a->ne_d[2] <= INT_MAX - 64;
        return ok ? GGML_CL_MM_ID_ROUTE_FLOAT : GGML_CL_MM_ID_ROUTE_NONE;
    }
    if (a->adreno_build && a->prec_bf16_or_f32 && a->adreno_moe) {
        return GGML_CL_MM_ID_ROUTE_NONE;
    }
    if (ggml_cl_mm_id_flat_index(a->ts0) >= 0) {
        if (a->ts1 == GGML_TYPE_F32) {
            return (a->contig0 && a->contig1) ? GGML_CL_MM_ID_ROUTE_FLAT : GGML_CL_MM_ID_ROUTE_NONE;
        }
    }
    if (a->soa_q_build) {
        if (a->kq_index >= 6 && a->kq_index != 8 && a->nblk0 % 2 != 0) {
            return GGML_CL_MM_ID_ROUTE_NONE;
        }
        if (a->kq_index >= 0 && a->kq_q8_1) {
            const int id_ok = a->ts1 == GGML_TYPE_F32 && a->ne0[0] % a->kq_k_unit == 0 && a->view_offs0 == 0 &&
                              a->contig0 && a->contig1 && a->kq_built;
            a->kq_downgrade = id_ok ? 0 : (a->kq_built ? 1 : 2);
            return id_ok ? GGML_CL_MM_ID_ROUTE_KQ : GGML_CL_MM_ID_ROUTE_NONE;
        }
    }
    const enum ggml_type adreno_only_types[] = { GGML_TYPE_Q4_1, GGML_TYPE_Q5_1,
                                                 GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K };
    if (ggml_cl_mm_id_type_in(a->ts0, adreno_only_types, 5)) {
        if (a->adreno_build && a->ts1 == GGML_TYPE_F32 && a->adreno_moe && a->contig0 && a->contig1) {
            return GGML_CL_MM_ID_ROUTE_ADRENO;
        }
        return GGML_CL_MM_ID_ROUTE_NONE;
    }
    return GGML_CL_MM_ID_ROUTE_NONE;
}

#endif // GGML_OPENCL_MUL_MAT_ID_H