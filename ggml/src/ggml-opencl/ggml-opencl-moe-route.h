// ggml-opencl-moe-route.h - the GPT-OSS routing tops' shape answer as one pure function (no cl_ call, no
// backend state), so a CPU test can feed it a graph node's real facts.
//
// The pattern {ADD(the router bias over its logits), RESHAPE(the biased logits a one-element row),
// ARGSORT(DESC), VIEW(k), GET_ROWS(the k biased logits), RESHAPE(k x tokens), SOFT_MAX(over the k),
// RESHAPE(1, k, tokens)} collapses into one kernel: per token it adds the bias over n_expert, takes the top
// k with ggml's own order, gathers those k biased logits, and softmaxes over them in fp32, writing the ids
// (i32) and the weights (f32). Sorted first and softmaxed over the k: the sibling SOFT_MAX over all
// experts, then ARGSORT, then the renormalization (ggml_opencl_can_fuse_topk_moe and its sigmoid form) is
// a different form and never matches this one. The sort and the gather read the same biased tensor: a
// router whose gather reads the unbiased logits is another shape and is refused by the wiring.
//
// The rest is the answer's fixed part: f32 router tensors (probs, bias, the add, the gathered weights) and
// i32 ids; scale 1 and bias 0 on the softmax, which is what lets the kernel reuse the unfused softmax's
// own expression; a DESC sort (an ASC sort would give other ids); the ids view at offset 0; dim-0 strides
// of one element; a contiguous probs table, a contiguous bias and a contiguous weights output; the weights
// as [1, k, tokens] and the ids as [k, tokens]; and the caps the launch and the arithmetic hold: n_expert
// at most 256 (the bitonic lanes, a power of two up to 256), k at most 32 and a multiple of 4 (the unfused
// softmax's 4-wide blocks), tokens at most 65535 (the NDRange's second dimension).
//
// The lead ADD is also a dense matvec's bias add, so the shape answer alone would leave two arms on it and
// the earlier window (the MUL_MAT of ggml-opencl-mm-bias.h) would take it. The dense arm refuses an ADD
// this span leads, so the ownership is one rule: the span keeps its lead while its own answer is yes.
// The caller fills the facts only it can know from the graph nodes: the ops in order, the strides, the
// shapes and the softmax's own parameters.
#ifndef GGML_OPENCL_MOE_ROUTE_H
#define GGML_OPENCL_MOE_ROUTE_H

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

enum ggml_cl_moe_route_kind {
    GGML_CL_MOE_ROUTE_NO = 0,
    GGML_CL_MOE_ROUTE_YES,
};

// the span's nodes in graph order: the ADD is the lead the node loop reaches, then the six that follow
#define GGML_CL_MOE_ROUTE_OPS 8

// the caps the launch and the arithmetic hold: the bitonic lanes (a power of two up to this), the softmax's
// 4-wide blocks, and the NDRange's second dimension
#define GGML_CL_MOE_ROUTE_MAX_EXPERT 256
#define GGML_CL_MOE_ROUTE_MAX_TOKENS 65535

struct ggml_cl_moe_route_args {
    enum ggml_op ops[GGML_CL_MOE_ROUTE_OPS];    // in graph order, ops[0] the ADD, ops[1] its reshape
    float        sm_scale, sm_bias;             // the SOFT_MAX node's op_params[0], [1]
    int          sm_has_src1, sm_has_src2;      // a mask or a max-bias operand
    enum ggml_type t_probs, t_bias, t_add, t_ids, t_sm, t_w;
    int64_t      n_expert;                      // the ADD's ne[0]
    int64_t      n_tokens;                      // the ADD's ne[1]
    int64_t      k;                             // the ids VIEW's ne[0]
    int64_t      w_ne0, w_ne1, w_ne2;           // the weights: 1, k, n_tokens
    int64_t      ids_ne1;                       // the ids: ..., n_tokens
    int          sort_desc;                     // ARGSORT's op_params[0] == GGML_SORT_ORDER_DESC
    size_t       ids_view_offs;                 // the ids VIEW's view_offs
    int          nb0_elem_probs, nb0_elem_bias, nb0_elem_ids, nb0_elem_w;   // dim 0 is one element
    int          contig_probs, contig_bias, contig_w;
};

static inline enum ggml_cl_moe_route_kind ggml_cl_moe_route(const struct ggml_cl_moe_route_args * a) {
    static const enum ggml_op want[GGML_CL_MOE_ROUTE_OPS] = {
        GGML_OP_ADD, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,
    };
    for (int i = 0; i < GGML_CL_MOE_ROUTE_OPS; ++i) {
        if (a->ops[i] != want[i]) {
            return GGML_CL_MOE_ROUTE_NO;
        }
    }
    // sorted first (DESC) and softmaxed over the k: the sibling form softmaxes over all experts first
    if (!a->sort_desc || a->ids_view_offs != 0) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (a->sm_has_src1 || a->sm_has_src2 || a->sm_scale != 1.0f || a->sm_bias != 0.0f) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (a->t_probs != GGML_TYPE_F32 || a->t_bias != GGML_TYPE_F32 || a->t_add != GGML_TYPE_F32 ||
        a->t_sm != GGML_TYPE_F32 || a->t_w != GGML_TYPE_F32 || a->t_ids != GGML_TYPE_I32) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (!a->nb0_elem_probs || !a->nb0_elem_bias || !a->nb0_elem_ids || !a->nb0_elem_w) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (!a->contig_probs || !a->contig_bias || !a->contig_w) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (a->n_expert <= 0 || a->n_expert > GGML_CL_MOE_ROUTE_MAX_EXPERT) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (a->n_tokens <= 0 || a->n_tokens > GGML_CL_MOE_ROUTE_MAX_TOKENS) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    // the softmax over the k runs the unfused kernel's 4-wide blocks: a k off that width takes the other
    // softmax kernel, whose lane plan this kernel does not copy
    if (a->k < 4 || a->k > 32 || a->k % 4 != 0) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    if (a->w_ne0 != 1 || a->w_ne1 != a->k || a->w_ne2 != a->n_tokens || a->ids_ne1 != a->n_tokens) {
        return GGML_CL_MOE_ROUTE_NO;
    }
    return GGML_CL_MOE_ROUTE_YES;
}

#endif // GGML_OPENCL_MOE_ROUTE_H
