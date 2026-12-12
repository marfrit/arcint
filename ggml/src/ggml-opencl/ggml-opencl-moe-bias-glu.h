// ggml-opencl-moe-bias-glu.h - the gpt-oss MoE bias+activation fusion's shape answer as one pure
// function (no cl_ call, no backend state), so a CPU test can feed it a graph node's real facts.
//
// The pattern {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up), ADD_ID(up_bias),
// GLU(swiglu_oai)} collapses its epilogue into one kernel: both add_ids are in-place
// read-modify-writes of a tensor the GLU reads again, so three full passes over the same
// [n_ff, n_expert_used, n_tokens] f32 tensor become one. The two matmuls keep their own
// dispatches, at any token count including a one-token decode graph.
// The exception is mxfp4 experts at one token: an mxfp4 decode arm folding the matmul with the
// epilogue does not exist in this tree, and one that lands must keep precedence, so the mxfp4
// refusal at ne[2] == 1 stays here.
// The rest is the answer's fixed part: swiglu_oai and not swapped (the kernel hard-codes the
// gate/up roles), f32 intermediates and biases, i32 ids, a single add_id batch, contiguous
// operands (the kernel addresses the destination by expert slot and token, not by the GLU's
// flat row walk). The caller fills the facts only it can know from the graph nodes.
#ifndef GGML_OPENCL_MOE_BIAS_GLU_H
#define GGML_OPENCL_MOE_BIAS_GLU_H

#include <stdint.h>

#include "ggml.h"

enum ggml_cl_moe_bias_glu_route {
    GGML_CL_MOE_BIAS_GLU_NO = 0,
    GGML_CL_MOE_BIAS_GLU_YES,
};

struct ggml_cl_moe_bias_glu_args {
    enum ggml_glu_op glu_op;                   // ggml_get_glu_op(glu)
    int glu_swapped;                           // ggml_get_op_params_i32(glu, 1)
    enum ggml_type t_glu, t_gad, t_uad;        // the GLU, and the two add_id intermediates
    enum ggml_type t_gbias, t_ubias, t_ids;    // the two biases, the shared ids
    enum ggml_type t_experts;                  // the matmuls' weights (gmm->src[0]->type)
    int64_t ne2_act;                           // gmm->src[1]->ne[2]: tokens on the activation
    int64_t ne3_glu;                           // glu->ne[3]: the add_id batch
    int contig_glu, contig_gmm, contig_umm;    // ggml_is_contiguous of each
};

static inline enum ggml_cl_moe_bias_glu_route ggml_cl_moe_bias_glu_route(const struct ggml_cl_moe_bias_glu_args * a) {
    if (a->glu_op != GGML_GLU_OP_SWIGLU_OAI || a->glu_swapped) {
        return GGML_CL_MOE_BIAS_GLU_NO;
    }
    if (a->t_glu != GGML_TYPE_F32 || a->t_gad != GGML_TYPE_F32 || a->t_uad != GGML_TYPE_F32) {
        return GGML_CL_MOE_BIAS_GLU_NO;
    }
    if (a->t_gbias != GGML_TYPE_F32 || a->t_ubias != GGML_TYPE_F32 || a->t_ids != GGML_TYPE_I32) {
        return GGML_CL_MOE_BIAS_GLU_NO;
    }
    if (a->ne3_glu != 1) {
        return GGML_CL_MOE_BIAS_GLU_NO;
    }
    if (!a->contig_glu || !a->contig_gmm || !a->contig_umm) {
        return GGML_CL_MOE_BIAS_GLU_NO;
    }
    // at one token an mxfp4 decode arm folding the matmul with the epilogue would win, but
    // no such arm exists in this tree: the epilogue-only fusion fires for the other types
    if (a->ne2_act == 1 && a->t_experts == GGML_TYPE_MXFP4) {
        return GGML_CL_MOE_BIAS_GLU_NO;
    }
    return GGML_CL_MOE_BIAS_GLU_YES;
}

#endif // GGML_OPENCL_MOE_BIAS_GLU_H
