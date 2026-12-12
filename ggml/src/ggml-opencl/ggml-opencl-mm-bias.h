// ggml-opencl-mm-bias.h - the dense MUL_MAT + ADD bias epilogue's shape answer as one pure
// function (no cl_ call, no backend state), so a CPU test can feed it a graph node's real facts.
//
// Every dense line matvec in a GPT-OSS 20B decode graph is followed by ADD(mm, bias) with a
// bias of the result's shape: a per-row add the matvec kernel can fold into its store, one f32
// add of the same two values at the same place, so the fused result is bit-exact. The pattern is
// {MUL_MAT, ADD}, the ADD's single operand the matmul, and it carries the facts the dispatcher
// reads off the two nodes: f32 result and f32 bias, a weight type whose matvec kernel takes the
// bias today (Q5_0 flat, Q8_0 flat, Q8_0 split-K + F32 split-K GEMV, both summed by
// kernel_sum_slices_f32), a matvec (ne[1] == 1), contiguous operands with no view offsets (the
// store addresses the row by its number in the output), the matmul consumed only by this ADD, no
// bytes shared between the destination and the bias or the matvec's own operands, the bias's buffer
// offset f32-aligned, and no SRC0_IS_HADAMARD hint (the fused dispatch would take the FWHT arm for the
// hint, not a kernel that folds the bias).
//
// This arm is disjoint from the MoE arms: a MUL_MAT_ID's epilogue is ADD_ID, not ADD, and the
// moe_bias_glu, moe_bias_combine and moe_combine patterns start at MUL_MAT_ID, ADD_ID or MUL
// nodes, never at a MUL_MAT. mul_mat_glu starts at a MUL_MAT but its second node is a MUL_MAT,
// not an ADD. Only one graph position matches two arms, and it is named below.
//
// One graph position does match the routing tops: the GPT-OSS router is a dense matvec and its bias
// add is the ADD that span leads. Both arms see that ADD, and the window of this one opens one node
// earlier (the MUL_MAT), so graph order alone would give the ADD to this arm and the span's seven
// skipped nodes would never run at one token. The lead is the span's: the rule refuses an ADD the
// span leads, and the caller answers that fact by asking the span's own predicate. With the span
// off or its facts broken the ADD comes back here and is folded like any dense bias add.
//
// The store writes the destination, so the destination must share no bytes with what the launch
// reads: the bias (checked first) and the matvec's own weight and activation.
//
// The answer's fixed part: only the weight types whose matvec kernel folds a bias today (the
// flat Q5_0 and Q8_0 matvecs and the F32 split-K GEMV, the latter through its slice sum); an f32
// result with an f32 bias of the result's own shape (a per-row add, not a broadcast); a one-column
// product; contiguous operands at zero view offsets (the store addresses each row by its number);
// a matmul this ADD alone consumes, a destination the bias and the matvec's own weight and activation
// do not share, and an f32-aligned bias offset. A hadamard-hinted matmul is refused: the fused
// dispatch would take the FWHT arm, which knows nothing of the pending bias, and a second
// bias-carrying launch is what the fallback does.
#ifndef GGML_OPENCL_MM_BIAS_H
#define GGML_OPENCL_MM_BIAS_H

#include <stdint.h>

#include "ggml.h"

enum ggml_cl_mm_bias_route {
    GGML_CL_MM_BIAS_NO = 0,
    GGML_CL_MM_BIAS_YES,
};

struct ggml_cl_mm_bias_args {
    enum ggml_type t_mm;          // the MUL_MAT result type (mm->type == add->type)
    enum ggml_type t_bias;        // the bias (add->src[1]->type)
    enum ggml_type t_weight;      // the MUL_MAT's weight (mm->src[0]->type)
    int64_t n_rows;               // mm->ne[0]: the output rows the matvec writes
    int64_t n_cols;               // mm->ne[1]: 1 is a matvec
    int64_t bias_rows;            // bias->ne[0]
    int64_t bias_cols;            // bias->ne[1]
    int bias_same_shape;          // ggml_are_same_shape(bias, mm): a per-row add, not a broadcast
    int contig_bias, contig_mm, contig_add;
    int view_offs;                // nonzero: any of the three carries a view offset
    int single_consumer;          // the matmul feeds no other node
    int hinted_hadamard;          // the matmul carries GGML_HINT_SRC0_IS_HADAMARD
    int aliased_add;              // the bias shares the destination's buffer
    int aliased_input;            // the destination shares bytes with the matvec's weight or activation
    int add_leads_route;          // the ADD is the lead of the routing tops' span (that arm owns it)
    int bias_aligned;             // the bias buffer offset is a multiple of sizeof(float)
    int n_dst;                    // the rows the kernel's store handles per step (flat matvec: 4)
};

static inline enum ggml_cl_mm_bias_route ggml_cl_mm_bias_route(const struct ggml_cl_mm_bias_args * a) {
    // the routing span skips seven nodes off the same ADD: it wins over one folded bias add
    if (a->add_leads_route) {
        return GGML_CL_MM_BIAS_NO;
    }
    if (a->hinted_hadamard || !a->single_consumer || a->aliased_add || a->aliased_input || a->view_offs) {
        return GGML_CL_MM_BIAS_NO;
    }
    if (a->t_mm != GGML_TYPE_F32 || a->t_bias != GGML_TYPE_F32) {
        return GGML_CL_MM_BIAS_NO;
    }
    if (a->t_weight != GGML_TYPE_Q5_0 && a->t_weight != GGML_TYPE_Q8_0 && a->t_weight != GGML_TYPE_F32) {
        return GGML_CL_MM_BIAS_NO;
    }
    if (a->n_cols != 1 || a->n_rows < 1 || a->n_dst < 1) {
        return GGML_CL_MM_BIAS_NO;
    }
    if (!a->bias_same_shape || a->bias_rows != a->n_rows || a->bias_cols != 1) {
        return GGML_CL_MM_BIAS_NO;
    }
    if (!a->contig_bias || !a->contig_mm || !a->contig_add || !a->bias_aligned) {
        return GGML_CL_MM_BIAS_NO;
    }
    return GGML_CL_MM_BIAS_YES;
}

#endif // GGML_OPENCL_MM_BIAS_H
