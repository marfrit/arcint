// ggml-opencl-conv-add.h - 0260 / 0262: the {SSM_CONV, [RESHAPE], ADD} fusion's match and refusal, pure (CPU-testable).
#pragma once
#include <string.h>

#include "ggml.h"
#include "ggml-impl.h"

enum { GGML_CL_CONV_ADD_NONE = 0, GGML_CL_CONV_ADD_FUSE = 1, GGML_CL_CONV_ADD_REFUSE = 2 };
struct ggml_cl_conv_add_plan {
    int verdict;                    // one of the three above
    int i_view;                     // the RESHAPE's node index, -1 without one
    int i_add;                      // the ADD's node index, -1 for NONE
    const ggml_tensor * residual;   // the ADD's other operand, null for NONE
    const char * reason;            // the refusal's rule name, null unless REFUSE
};

// The switch's rule (0283, 0288): the reader hands in the canonical text of patch 0274's helper for
// GGML_OPENCL_FUSE_CONV_ADD. "1" (any on word) is item C exactly (1); "tail" is item C plus the tail (2);
// NULL (unset, or no value after the helper's WARN) is the tail too (2, the default since 0288); "0" (any off
// word) is off (0). A raw text other than those is off; the reader never hands one.
static inline int ggml_cl_conv_add_wanted(const char * env) {
    if (env == nullptr) {
#if defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 23
        return 0;   // the red case: unset read as off, the default before 0288
#else
        return 2;
#endif
    }
    if (strcmp(env, "1") == 0) {
#if defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 24
        return 2;   // the red case: an on word read as the tail
#else
        return 1;
#endif
    }
#if defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 21
    return strcmp(env, "tail") == 0 ? 1 : 0;   // the red case: the tail read as item C
#else
    return strcmp(env, "tail") == 0 ? 2 : 0;
#endif
}

// The shapes a fused store can serve. Null means accepted; otherwise the first rule that refused.
// GGML_CL_CONV_ADD_RED is a test-only mutation hook: it is undefined in every product build, so
// each #if below compiles the product rule.
static inline const char * ggml_cl_conv_add_shape_refuse(const ggml_tensor * conv, const ggml_tensor * add,
                                                         const ggml_tensor * residual) {
    // every tensor the fused store reads and writes is f32
    if (conv->type != GGML_TYPE_F32 || conv->src[0]->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32) {
        return "type";
    }
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 2)
    // single stream only, by design: a conv over more than one stream carries its streams in ne[2],
    // while the ADD's result is the flattened 2-D one with ne[1] = tokens x streams; the clauses below
    // refuse that shape too, and this one names the multi-stream case on its own
    if (conv->ne[2] != 1 || conv->ne[3] != 1) {
        return "n-seqs";
    }
#endif
    // the residual has the ADD's shape and the ADD the conv's result's: a broadcast bias is not a residual
    if (!ggml_are_same_shape(residual, add) || add->ne[0] != conv->ne[0] || add->ne[1] != conv->ne[1] ||
        add->ne[2] != 1 || add->ne[3] != 1) {
        return "residual-shape";
    }
    // the fused store walks the residual, the ADD's result and the conv's result (the reshape in
    // between is a view of it) element by element, so all three must be contiguous.
    // The conv term is defensive only: ggml_ssm_conv returns a fresh contiguous tensor and no product
    // constructor gives the node another stride, so no product-built graph can turn it red.
    // The add term has no one-term mutation of its own: an in-place ADD's stride is its first source's,
    // so an ADD off a contiguous residual can never be non-contiguous.
    if (
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 1)
        !ggml_is_contiguous(residual) ||
#endif
        !ggml_is_contiguous(add) || !ggml_is_contiguous(conv)) {
        return "layout";
    }
    return nullptr;
}

// 0442: the most nodes the rule reads through between the RESHAPE and the ADD that reads it. Inkling 2's
// dynamic-tap site builds its first tap's term there (src/models/inkling2.cpp convolve: VIEW of x, TRANSPOSE,
// CONT, RESHAPE, the taps' RESHAPE, VIEW, MUL, RESHAPE: eight nodes).
#define GGML_CL_CONV_ADD_LIFT_MAX 12

// 0442: an op the dispatch may run ahead of the conv, each node as its own launch, the same launch the node
// loop gives it. The views cost nothing; CONT and MUL lead no fusion of the node loop at the shapes a tap
// term has (the dispatch checks the MoE combine's MUL itself). Any other op between the RESHAPE and the ADD
// keeps the chain, `not-adjacent` as before.
static inline bool ggml_cl_conv_add_liftable(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
        case GGML_OP_CONT:
        case GGML_OP_MUL:
            return true;
        default:
            return false;
    }
}

static inline bool ggml_cl_conv_add_reads(const ggml_tensor * t, const ggml_tensor * src) {
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (t->src[s] == src) {
            return true;
        }
    }
    return false;
}

// The chain a fused launch serves: the conv's result, optionally a RESHAPE of it (a view, no kernel),
// then an ADD of that result and a residual of the same shape. The SCALE behind the ADD is not part of
// it and keeps its own kernel and its own rounding.
// 0442: behind a RESHAPE, the ADD may sit up to GGML_CL_CONV_ADD_LIFT_MAX nodes later when every node in
// between is liftable and none of them reads the RESHAPE (the ADD is its first reader). The dispatch runs
// those nodes ahead of the conv, in their order, and the fused launch after them: the nodes in between
// are (i_view, i_add). Nothing in between reads the conv's result (step 5: one use each), and the conv
// reads nothing they write (its sources precede it), so the order changes no value.
static inline ggml_cl_conv_add_plan ggml_cl_conv_add_match(const ggml_cgraph * cgraph, int i) {
    const ggml_cl_conv_add_plan none = { GGML_CL_CONV_ADD_NONE, -1, -1, nullptr, nullptr };
    const ggml_tensor * conv = cgraph->nodes[i];
    if (conv->op != GGML_OP_SSM_CONV || (conv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {       // step 1
        return none;
    }
    int j = i + 1, i_view = -1;                                                                 // step 2
    const ggml_tensor * link = conv;
    // a RESHAPE of the conv is a view no kernel runs, so it is read through; a VIEW is not accepted
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == conv) {
        i_view = j;
        link   = cgraph->nodes[j];
        j++;
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 30)
        // 0442: read through the liftable nodes up to the RESHAPE's first reader
        // (GGML_CL_CONV_ADD_RED 30, a test-only hook, is the rule before 0442: the ADD right behind the RESHAPE)
        while (j < cgraph->n_nodes && j - i_view <= GGML_CL_CONV_ADD_LIFT_MAX &&
               !ggml_cl_conv_add_reads(cgraph->nodes[j], link) && ggml_cl_conv_add_liftable(cgraph->nodes[j])) {
            j++;
        }
#endif
    }
    // the ADD must be the next node (0442: the next one behind the liftable ones) and read the conv's
    // result or the reshape of it
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_ADD ||                          // step 3
        (cgraph->nodes[j]->src[0] != link && cgraph->nodes[j]->src[1] != link)) {
        if (i_view >= 0) {
            return { GGML_CL_CONV_ADD_REFUSE, i_view, -1, nullptr, "not-adjacent" };
        }
        return none;
    }
    const ggml_tensor * add      = cgraph->nodes[j];                                            // step 4
    // the ADD's other operand is the residual; either operand order is accepted
    const ggml_tensor * residual = add->src[0] == link ? add->src[1] : add->src[0];
    // the conv's result (and its reshape) must be read only by this chain, and neither may be a
    // graph output the caller wants to keep
    if (ggml_node_get_use_count(cgraph, i) != 1 ||                                              // step 5
        (i_view >= 0 && ggml_node_get_use_count(cgraph, i_view) != 1) ||
        (conv->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (i_view >= 0 && (cgraph->nodes[i_view]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0)) {
        return { GGML_CL_CONV_ADD_REFUSE, i_view, j, residual, "uses" };
    }
    const char * why = ggml_cl_conv_add_shape_refuse(conv, add, residual);                      // step 6
    if (why != nullptr) {
        return { GGML_CL_CONV_ADD_REFUSE, i_view, j, residual, why };
    }
    return { GGML_CL_CONV_ADD_FUSE, i_view, j, residual, nullptr };                             // step 7
}

// 0442: why the nodes between the RESHAPE and the ADD may not run ahead of the conv, or null. Pure: the backend hands
// in the two things it alone knows, its buffers' overlap and, with the MoE combine switched on, whether that fusion
// takes a MUL (null when it is off).
//   "alias"  a lifted node's launch writes over the conv's history or weight, which the fused launch reads after it.
//            The graph allocator may do that: those nodes follow the conv, so at their place in the graph a source the
//            conv was the last to read is free memory. No other memory is at stake: the conv (and its RESHAPE, which
//            launches nothing) is all a lifted node is moved ahead of.
//   "lift"   a MUL the MoE combine would take keeps that fusion in the node loop.
// GGML_CL_CONV_ADD_RED 31, a test-only hook, accepts everything.
typedef bool (*ggml_cl_conv_add_overlap_fn)(const ggml_tensor * x, const ggml_tensor * y);
typedef bool (*ggml_cl_conv_add_takes_fn)(const ggml_cgraph * cgraph, int i_mul);
static inline const char * ggml_cl_conv_add_lift_refuse(const ggml_cgraph * cgraph, int i_conv,
                                                        const ggml_cl_conv_add_plan & plan,
                                                        ggml_cl_conv_add_overlap_fn overlap,
                                                        ggml_cl_conv_add_takes_fn combine_takes) {
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 31)
    const ggml_tensor * conv = cgraph->nodes[i_conv];
    for (int k = plan.i_view + 1; plan.i_view >= 0 && k < plan.i_add; ++k) {
        const ggml_tensor * h = cgraph->nodes[k];
        // a node without a launch of its own writes nothing
        if (ggml_is_empty(h) || (h->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (h->op != GGML_OP_CONT && h->op != GGML_OP_MUL)) {
            continue;
        }
        if (overlap(h, conv->src[0]) || overlap(h, conv->src[1])) {
            return "alias";
        }
        if (h->op == GGML_OP_MUL && combine_takes != nullptr && combine_takes(cgraph, k)) {
            return "lift";
        }
    }
#else
    (void) cgraph; (void) i_conv; (void) plan; (void) overlap; (void) combine_takes;
#endif
    return nullptr;
}

// 0282 (stub) / 0283: the tail behind a fused {SSM_CONV, [RESHAPE], ADD}: the SCALE of the ADD's result (the
// four-node form) and the ADD of a same-shape stream to the SCALE's result (the five-node form), pure (CPU-testable).
enum { GGML_CL_CONV_TAIL_NONE = 0, GGML_CL_CONV_TAIL_SCALE = 1, GGML_CL_CONV_TAIL_SCALE_ADD = 2 };
struct ggml_cl_conv_tail_plan {
    int form;                       // NONE (C's form), SCALE (four nodes), SCALE_ADD (five nodes)
    int i_scale;                    // the SCALE's node index, -1 for NONE
    int i_add2;                     // the second ADD's node index, -1 unless SCALE_ADD
    const ggml_tensor * stream;     // the second ADD's other operand, null unless SCALE_ADD
    const char * stage;             // the refused stage's op name, null when nothing was refused
    const char * reason;            // the refusal's rule name, null when nothing was refused
};
// The tail rule (0283), first hit wins; `add` is the ADD C fuses. A refused stage returns the next shorter form and
// names the stage and the rule. The scale stage's type, shape and layout terms are defensive: ggml_scale makes a
// fresh contiguous f32 tensor of its source's shape, so no product-built graph reaches them. GGML_CL_CONV_ADD_RED
// 11-22 are test-only mutation hooks, undefined in every product build.
static inline ggml_cl_conv_tail_plan ggml_cl_conv_tail_match(const ggml_cgraph * cgraph,
                                                             const ggml_cl_conv_add_plan * base) {
    const ggml_cl_conv_tail_plan none = { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, nullptr, nullptr };
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 22)
    if (base->verdict != GGML_CL_CONV_ADD_FUSE) {                                               // step 0
        return none;
    }
#endif
    if (base->i_add < 0) {   // no ADD at all (C's NONE); a fused plan always has one
        return none;
    }
    const ggml_tensor * add = cgraph->nodes[base->i_add];
    const int k = base->i_add + 1;                                                              // step 1
    if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_SCALE || cgraph->nodes[k]->src[0] != add
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 14)
        || (cgraph->nodes[k]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0
#endif
        ) {
        return none;   // no tail behind this ADD: C's form, no line
    }
    const ggml_tensor * scale = cgraph->nodes[k];
    const char * why = nullptr;                                                                 // step 2
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 11)
    if (ggml_node_get_use_count(cgraph, base->i_add) != 1) {
        why = "uses";
    }
#endif
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 12)
    if (why == nullptr && (add->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        why = "uses";
    }
#endif
    if (why == nullptr && scale->type != GGML_TYPE_F32) {
        why = "type";
    }
    if (why == nullptr && !ggml_are_same_shape(scale, add)) {
        why = "shape";
    }
    if (why == nullptr && !ggml_is_contiguous(scale)) {
        why = "layout";
    }
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 13)
    // a unary right behind the SCALE is the scale + activation fusion's place, whose rounding is not this one
    if (why == nullptr && k + 1 < cgraph->n_nodes && cgraph->nodes[k + 1]->op == GGML_OP_UNARY &&
        cgraph->nodes[k + 1]->src[0] == scale) {
        why = "act";
    }
#endif
    if (why != nullptr) {
        return { GGML_CL_CONV_TAIL_NONE, -1, -1, nullptr, "SSM_CONV_ADD_SCALE", why };
    }
    const int m = k + 1;                                                                        // step 3
    if (m >= cgraph->n_nodes || cgraph->nodes[m]->op != GGML_OP_ADD ||
        (cgraph->nodes[m]->src[0] != scale && cgraph->nodes[m]->src[1] != scale)
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 20)
        || (cgraph->nodes[m]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0
#endif
        ) {
        // the four-node form; a SCALE read twice is taken: the fused store writes the SCALE's own buffer
        return { GGML_CL_CONV_TAIL_SCALE, k, -1, nullptr, nullptr, nullptr };
    }
    const ggml_tensor * add2   = cgraph->nodes[m];
    const ggml_tensor * stream = add2->src[0] == scale ? add2->src[1] : add2->src[0];          // step 4
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 15)                              // step 5
    if (ggml_node_get_use_count(cgraph, k) != 1) {
        why = "uses";
    }
#endif
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 16)
    if (why == nullptr && (scale->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        why = "uses";
    }
#endif
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 19)
    if (why == nullptr && (add2->type != GGML_TYPE_F32 || stream->type != GGML_TYPE_F32)) {
        why = "type";
    }
#endif
    if (why == nullptr && (
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 17)
            !ggml_are_same_shape(stream, add2) ||
#endif
            !ggml_are_same_shape(add2, scale))) {
        why = "shape";
    }
    if (why == nullptr && (
#if !(defined(GGML_CL_CONV_ADD_RED) && GGML_CL_CONV_ADD_RED == 18)
            !ggml_is_contiguous(stream) ||
#endif
            !ggml_is_contiguous(add2))) {
        why = "layout";
    }
    if (why != nullptr) {
        return { GGML_CL_CONV_TAIL_SCALE, k, -1, nullptr, "SSM_CONV_ADD_SCALE_ADD", why };
    }
    return { GGML_CL_CONV_TAIL_SCALE_ADD, k, m, stream, nullptr, nullptr };                    // step 6
}
