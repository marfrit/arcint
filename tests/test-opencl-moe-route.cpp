// Device-free tests for the GPT-OSS routing tops' shape answer (ggml-opencl-moe-route.h).
//
// The pattern {ADD (the selection bias over the router logits), ARGSORT (DESC), VIEW (the k ids),
// GET_ROWS (the k logits), RESHAPE (k x tokens), SOFT_MAX (over the k), RESHAPE (1, k, tokens)} is one
// decode layer's routing chain of GPT-OSS 20B: 4.9 us the argsort, 1.7 us the gather, 1.5 us the softmax,
// 0.83 us the bias add, and two more dispatches for the reshapes that launch nothing. The fusion runs the
// seven nodes as one kernel that writes the ids and the weights.
//
// T-N builds the node-real chain as build_moe_ffn builds it (K 2880, 32 experts, top-4) for one decode
// token and for a 20-token prefill, expands it and pins the graph's order (the router's MUL_MAT, the
// (the ADD, the biased tensor's reshape and its six followers), the fused answer at both token
// counts, and the refusals beside it (an ASC sort, a k above the caps or off the 4-wide blocks, an f16
// probs tensor, an ids view with a row offset, an extra node in the span, a softmax with a scale other
// than 1 or a bias other than 0, a token count above the NDRange's second dimension).
// T-I is the tie rule: the kernel copies argsort.cl's bitonic network, whose comparisons are strict, so
// equal values never swap; the cell computes the ids with a copy of that network and pins a two-way tie
// at the top and a four-way tie at the cut, and the kernel's own comparison text.
// T-A reads the dispatcher: the predicate asks the pure rule, the graph loop runs the arm before the MoE
// epilogue arms and reports the fusion under its name, and the sibling routing form is untouched.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-moe-route.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// the node-real chain
//------------------------------------------------------------------------------

// GPT-OSS 20B's router: hidden 2880, 32 experts, top-4
struct route_shape {
    int64_t n_embd   = 2880;
    int64_t n_expert = 32;
    int64_t k        = 4;
};

struct route_chain {
    ggml_tensor * probs  = nullptr;   // the router's MUL_MAT: [n_expert, n_tokens]
    ggml_tensor * bias   = nullptr;   // exp_probs_b: [n_expert, 1]
    ggml_tensor * add    = nullptr;   // the biased selection logits: [n_expert, n_tokens]
    ggml_tensor * sort   = nullptr;   // ARGSORT over the biased logits: [n_expert, n_tokens] i32
    ggml_tensor * view   = nullptr;   // the k ids: [k, n_tokens]
    ggml_tensor * rows   = nullptr;   // the gathered k logits: [1, k, n_tokens]
    ggml_tensor * krows  = nullptr;   // the k rows: [k, n_tokens]
    ggml_tensor * soft   = nullptr;   // the softmax over the k: [k, n_tokens]
    ggml_tensor * merge  = nullptr;   // the closing reshape: [1, k, n_tokens]
};

// the chain in build_moe_ffn's own order of calls for the gating form without a separate selection bias
// (GPT-OSS): the router, the bias add (the router's own bias), argsort_top_k on the biased logits, the
// reshape of the BIASED tensor to a one-element row (the graph's gather reads that one), the gather, the
// reshape to the k rows, the softmax over them and the reshape back. Measured on a decode layer: the
// gather's table is a reshape of the ADD's output, not of the router's matmul.
static route_chain chain_of(ggml_context * ctx, int64_t n_tokens, const route_shape & s = route_shape()) {
    route_chain c;
    ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_embd, n_tokens);
    ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_embd, s.n_expert);
    c.probs = ggml_mul_mat(ctx, gate, cur);
    c.bias  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_expert, 1);
    c.add   = ggml_add(ctx, c.probs, c.bias);
    c.view  = ggml_argsort_top_k(ctx, c.add, (int) s.k);
    c.sort  = c.view->src[0];
    ggml_tensor * table = ggml_reshape_3d(ctx, c.add, 1, s.n_expert, n_tokens);
    c.rows  = ggml_get_rows(ctx, table, c.view);
    c.krows = ggml_reshape_2d(ctx, c.rows, s.k, n_tokens);
    c.soft  = ggml_soft_max(ctx, c.krows);
    c.merge = ggml_reshape_3d(ctx, c.soft, 1, s.k, n_tokens);
    return c;
}

// the facts the dispatcher reads off the chain
static struct ggml_cl_moe_route_args args_of(const route_chain & c) {
    struct ggml_cl_moe_route_args a;
    std::memset(&a, 0, sizeof a);
    static const enum ggml_op ops[GGML_CL_MOE_ROUTE_OPS] = {
        GGML_OP_ADD, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,
    };
    std::memcpy(a.ops, ops, sizeof a.ops);
    std::memcpy(&a.sm_scale, (const float *) c.soft->op_params + 0, sizeof(float));
    std::memcpy(&a.sm_bias,  (const float *) c.soft->op_params + 1, sizeof(float));
    a.sm_has_src1    = c.soft->src[1] != nullptr ? 1 : 0;
    a.sm_has_src2    = c.soft->src[2] != nullptr ? 1 : 0;
    a.t_probs        = c.probs->type;
    a.t_bias         = c.bias->type;
    a.t_add          = c.add->type;
    a.t_ids          = c.view->type;
    a.t_sm           = c.soft->type;
    a.t_w            = c.merge->type;
    a.n_expert       = c.add->ne[0];
    a.n_tokens       = c.add->ne[1];
    a.k              = c.view->ne[0];
    a.w_ne0          = c.merge->ne[0];
    a.w_ne1          = c.merge->ne[1];
    a.w_ne2          = c.merge->ne[2];
    a.ids_ne1        = c.view->ne[1];
    a.sort_desc      = ((const int32_t *) c.sort->op_params)[0] == GGML_SORT_ORDER_DESC ? 1 : 0;
    a.ids_view_offs  = c.view->view_offs;
    a.nb0_elem_probs = c.probs->nb[0] == sizeof(float) ? 1 : 0;
    a.nb0_elem_bias  = c.bias->nb[0] == sizeof(float) ? 1 : 0;
    a.nb0_elem_ids   = c.view->nb[0] == sizeof(int32_t) ? 1 : 0;
    a.nb0_elem_w     = c.soft->nb[0] == sizeof(float) ? 1 : 0;
    a.contig_probs   = ggml_is_contiguous(c.probs) ? 1 : 0;
    a.contig_bias    = ggml_is_contiguous(c.bias) ? 1 : 0;
    a.contig_w       = ggml_is_contiguous(c.soft) ? 1 : 0;
    return a;
}

static enum ggml_cl_moe_route_kind route_of(const route_chain & c) {
    const struct ggml_cl_moe_route_args a = args_of(c);
    return ggml_cl_moe_route(&a);
}

// the span's lead in the graph's node list: the ADD over the router's logits; the biased tensor's reshape
// follows the ADD, because the graph's gather reads that one
static int lead_index(const ggml_cgraph * gf, const ggml_tensor * add) {
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf)); i++) {
        if (ggml_graph_node(const_cast<ggml_cgraph *>(gf), i) == add) {
            return i;
        }
    }
    return -1;
}

static void t_node_real(void) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    // the chain's own shapes: the router logits, the biased copy, the k ids, the gathered k logits and the
    // weights the combine reads
    {
        const route_chain c = chain_of(ctx, 1);
        CHECK(c.probs->ne[0] == 32 && c.probs->ne[1] == 1, "a decode router tensor is [32, 1]");
        CHECK(c.bias->ne[0] == 32 && c.bias->ne[1] == 1 && c.bias->ne[2] == 1, "the selection bias is [32, 1]");
        CHECK(c.add->ne[0] == 32 && c.add->ne[1] == 1, "the biased logits are [32, 1]");
        CHECK(c.sort->op == GGML_OP_ARGSORT && c.sort->type == GGML_TYPE_I32, "the sort is an i32 argsort");
        CHECK(c.view->op == GGML_OP_VIEW && c.view->ne[0] == 4 && c.view->view_offs == 0, "the ids view is [4, 1] at offset 0");
        CHECK(c.rows->ne[0] == 1 && c.rows->ne[1] == 4 && c.rows->ne[2] == 1, "the gathered logits are [1, 4, 1]");
        CHECK(c.krows->ne[0] == 4 && c.krows->ne[1] == 1, "the softmax's input rows are [4, 1]");
        CHECK(c.merge->ne[0] == 1 && c.merge->ne[1] == 4 && c.merge->ne[2] == 1, "the weights are [1, 4, 1]");
        CHECK(args_of(c).sm_scale == 1.0f && args_of(c).sm_bias == 0.0f, "the softmax's scale is 1 and its bias 0");
    }

    // the graph's order, as a decode layer of GPT-OSS builds it: the router, the ADD lead, the biased
    // tensor's reshape, the sort, the ids view, the gather, the k rows, the softmax, the closing reshape
    {
        const route_chain c = chain_of(ctx, 1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c.merge);
        CHECK(ggml_graph_n_nodes(gf) == 9, "the chain is nine nodes (MUL_MAT, ADD, RESHAPE, ARGSORT, VIEW, GET_ROWS, RESHAPE, SOFT_MAX, RESHAPE)");
        const int lead = lead_index(gf, c.add);
        CHECK(lead == 1, "the ADD is the graph's second node, right after the router matmul");
        if (lead >= 0) {
            const ggml_tensor * table = ggml_graph_node(gf, lead + 1);
            CHECK(table != nullptr && table->op == GGML_OP_RESHAPE && table->src[0] == c.add,
                  "the biased tensor's reshape sits right after the ADD");
            CHECK(ggml_graph_node(gf, lead + 0) == c.add,     "the lead is the ADD");
            CHECK(ggml_graph_node(gf, lead + 1) == table,     "then the biased tensor's RESHAPE");
            CHECK(ggml_graph_node(gf, lead + 2) == c.sort,    "then ARGSORT");
            CHECK(ggml_graph_node(gf, lead + 3) == c.view,    "then VIEW");
            CHECK(ggml_graph_node(gf, lead + 4) == c.rows,    "then GET_ROWS");
            CHECK(ggml_graph_node(gf, lead + 5) == c.krows,   "then RESHAPE");
            CHECK(ggml_graph_node(gf, lead + 6) == c.soft,    "then SOFT_MAX");
            CHECK(ggml_graph_node(gf, lead + 7) == c.merge,   "then RESHAPE");
            CHECK(lead + GGML_CL_MOE_ROUTE_OPS - 1 < ggml_graph_n_nodes(gf), "the span fits the graph");
        }
    }

    // decode and prefill: fused at both token counts
    {
        const route_chain dec = chain_of(ctx, 1);
        CHECK(route_of(dec) == GGML_CL_MOE_ROUTE_YES, "a one-token decode chain must be fused");
        const route_chain pre = chain_of(ctx, 20);
        CHECK(pre.add->ne[1] == 20 && pre.view->ne[1] == 20, "a 20-token chain carries 20 tokens");
        CHECK(route_of(pre) == GGML_CL_MOE_ROUTE_YES, "a 20-token chain must be fused");
    }

    // the refusals beside it, each on the decode chain (values only the graph can supply)
    {
        const route_chain c = chain_of(ctx, 1);
        const struct ggml_cl_moe_route_args good = args_of(c);
        CHECK(ggml_cl_moe_route(&good) == GGML_CL_MOE_ROUTE_YES, "the decode chain as built is fused");

        struct ggml_cl_moe_route_args a = good;
        a.sort_desc = 0;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an ASC sort must stay refused");

        a = good;
        a.ids_view_offs = 4;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an ids view with a row offset must stay refused");

        a = good;
        a.t_probs = GGML_TYPE_F16;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an f16 probs tensor must stay refused");
        a = good;
        a.t_ids = GGML_TYPE_I64;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "i64 ids must stay refused");
        a = good;
        a.t_w = GGML_TYPE_F16;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "f16 weights must stay refused");

        a = good;
        a.sm_scale = 0.5f;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a softmax scale other than 1 must stay refused");
        a = good;
        a.sm_bias = 1.0f;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a softmax bias other than 0 must stay refused");
        a = good;
        a.sm_has_src1 = 1;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a softmax with a mask must stay refused");

        a = good;
        a.ops[2] = GGML_OP_ADD;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an extra ADD between the ops must stay refused");
        a = good;
        a.ops[4] = GGML_OP_SOFT_MAX;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an extra SOFT_MAX in the span must stay refused");

        a = good;
        a.w_ne1 = 8;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a weights tensor off the k columns must stay refused");

        a = good;
        a.k = 40;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a k above the cap must stay refused");
        a = good;
        a.k = 6;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a k off the 4-wide blocks must stay refused");
        a = good;
        a.k = 2;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a k below the blocks must stay refused");
        a = good;
        a.n_expert = 257;
        a.n_tokens = 1;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an expert count above the bitonic cap must stay refused");

        a = good;
        a.n_tokens = GGML_CL_MOE_ROUTE_MAX_TOKENS + 1;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a token count above the NDRange's dimension must stay refused");
        a = good;
        a.n_tokens = GGML_CL_MOE_ROUTE_MAX_TOKENS;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "an inconsistent weights token count must stay refused");

        a = good;
        a.nb0_elem_probs = 0;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a transposed probs table must stay refused");
        a = good;
        a.contig_probs = 0;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a non-contiguous probs table must stay refused");
        a = good;
        a.contig_bias = 0;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a non-contiguous bias must stay refused");
        a = good;
        a.contig_w = 0;
        CHECK(ggml_cl_moe_route(&a) == GGML_CL_MOE_ROUTE_NO, "a non-contiguous weights output must stay refused");
    }

    ggml_free(ctx);
}

//------------------------------------------------------------------------------
// T-I: the tie rule
//------------------------------------------------------------------------------

// argsort.cl's bitonic network over the padded lanes, DESC: strict comparisons, so two equal values never
// swap; the padded lanes carry indices >= n and the network's own conditions push them to the end. The
// kernel copies this network, so these ids are the ids both the fused and the unfused arm give.
static std::vector<int> bitonic_ids_desc(const std::vector<float> & x) {
    const int ne00 = (int) x.size();
    int pad = 1;
    while (pad < ne00) {
        pad *= 2;
    }
    std::vector<int> idx((size_t) pad);
    for (int i = 0; i < pad; i++) {
        idx[(size_t) i] = i;
    }
    for (int kb = 2; kb <= pad; kb *= 2) {
        for (int j = kb / 2; j > 0; j /= 2) {
            for (int col = 0; col < pad; col++) {
                const int ixj = col ^ j;
                if (ixj > col) {
                    const bool swap = (col & kb) == 0
                        ? (idx[(size_t) col] >= ne00 ||
                           (idx[(size_t) ixj] < ne00 && x[(size_t) idx[(size_t) col]] < x[(size_t) idx[(size_t) ixj]]))
                        : (idx[(size_t) ixj] >= ne00 ||
                           (idx[(size_t) col] < ne00 && x[(size_t) idx[(size_t) col]] > x[(size_t) idx[(size_t) ixj]]));
                    if (swap) {
                        std::swap(idx[(size_t) col], idx[(size_t) ixj]);
                    }
                }
            }
        }
    }
    return idx;
}

static void t_tie(void) {
    // distinct values: the ids are the descending ranks
    {
        std::vector<float> x((size_t) 32);
        for (int i = 0; i < 32; i++) {
            x[(size_t) i] = (float) i;
        }
        const std::vector<int> ids = bitonic_ids_desc(x);
        CHECK(ids[0] == 31 && ids[1] == 30 && ids[2] == 29 && ids[3] == 28, "distinct values: the ids are the descending ranks");
    }

    // two equal values at the top: both go in, in ascending index order, and the next ones follow
    {
        std::vector<float> x((size_t) 32, 0.0f);
        x[3] = 5.0f;
        x[7] = 5.0f;
        x[1] = 4.0f;
        x[11] = 3.0f;
        const std::vector<int> ids = bitonic_ids_desc(x);
        CHECK(ids[0] == 3 && ids[1] == 7 && ids[2] == 1 && ids[3] == 11,
              "a two-way tie at the top: the ids are 3, 7, 1, 11 (equal values never swap)");
        CHECK(ids[4] == 4 && ids[5] == 5 && ids[6] == 6 && ids[7] == 2,
              "the zeros after the tie keep the network's order");
    }

    // four equal values at the cut: all four ids, ascending
    {
        std::vector<float> x((size_t) 32, 0.0f);
        x[0] = 6.0f;
        x[2] = 6.0f;
        x[15] = 6.0f;
        x[30] = 6.0f;
        const std::vector<int> ids = bitonic_ids_desc(x);
        CHECK(ids[0] == 0 && ids[1] == 2 && ids[2] == 15 && ids[3] == 30,
              "a four-way tie at the cut: the ids are 0, 2, 15, 30");
    }
}

// the kernel's own text: the copied comparisons and the copied softmax arithmetic
static std::string read_text(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::printf("FAIL: cannot read %s\n", path);
        ++g_bad;
        return std::string();
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void t_kernel_text(void) {
    const std::string src = read_text(MOE_ROUTE_KERNEL_PATH);
    if (src.empty()) {
        return;
    }
    CHECK(src.find("kernel void kernel_moe_route_gptoss(") != std::string::npos,
          "the kernel kernel_moe_route_gptoss exists");
    CHECK(src.find("(col & kb) == 0") != std::string::npos, "the bitonic network's ascending halves are copied");
    CHECK(src.find("s_val[s_idx[col]] < s_val[s_idx[ixj]]") != std::string::npos,
          "DESC's ascending-half comparison is copied (s_val[a] < s_val[b])");
    CHECK(src.find("s_val[s_idx[col]] > s_val[s_idx[ixj]]") != std::string::npos,
          "DESC's descending-half comparison is copied (s_val[a] > s_val[b])");
    CHECK(src.find("s_idx[col] >= n_expert") != std::string::npos,
          "the padding rule (an index >= the expert count) is copied");
    CHECK(src.find("exp((lv*scale + 0.0f) - max)") != std::string::npos,
          "the softmax's exp is the unfused kernel's expression");
    CHECK(src.find("sub_group_reduce_max(lmax)") != std::string::npos &&
          src.find("sub_group_reduce_add(lsum)") != std::string::npos,
          "the softmax's max and sum are the unfused kernel's reductions");
}

//------------------------------------------------------------------------------
// T-A: the dispatcher's wiring
//------------------------------------------------------------------------------

static void t_audit(void) {
    const std::string src = read_text(MOE_ROUTE_OPENCL_SRC_PATH);
    if (src.empty()) {
        return;
    }

    // the predicate asks the pure rule
    const size_t sig = src.find("static bool ggml_opencl_can_fuse_moe_route_gptoss(");
    CHECK(sig != std::string::npos, "the predicate ggml_opencl_can_fuse_moe_route_gptoss exists");
    if (sig == std::string::npos) {
        return;
    }
    const size_t body_end = src.find("\nstatic ", sig + 64);
    const std::string body = src.substr(sig, body_end == std::string::npos ? 8192 : body_end - sig);
    CHECK(body.find("ggml_cl_moe_route(&a)") != std::string::npos,
          "the predicate asks ggml_cl_moe_route for the shape part");
    CHECK(body.find("ggml_can_fuse_subgraph(cgraph, i, GGML_CL_MOE_ROUTE_OPS, ops, outs, 2)") != std::string::npos,
          "the predicate asks ggml_can_fuse_subgraph over the eight ops with the ids and the weights as outputs");
    CHECK(body.find("table->src[0] != add") != std::string::npos,
          "the predicate pins the gather's table as the reshape of the biased tensor");
    CHECK(body.find("rows->src[0] != table") != std::string::npos,
          "the predicate pins the gather's table operand");
    CHECK(body.find("rows->src[1] != view") != std::string::npos,
          "the predicate pins the gather's ids as the view");

    // the arm: one launch under its name, the seven nodes skipped, and run before the MoE epilogue arms
    const size_t arm = src.find("ggml_opencl_can_fuse_moe_route_gptoss(backend_ctx, cgraph, i)");
    CHECK(arm != std::string::npos, "the graph loop asks the predicate");
    const size_t glu_arm = src.find("ggml_opencl_can_fuse_moe_bias_glu(cgraph, i)");
    CHECK(glu_arm != std::string::npos, "the MoE epilogue arm is still in the loop");
    CHECK(arm != std::string::npos && glu_arm != std::string::npos && arm < glu_arm,
          "the routing arm runs before the MoE epilogue arms");
    CHECK(src.find("ggml_cl_ftrace_fused(backend_ctx, i, i + GGML_CL_MOE_ROUTE_OPS - 1, \"moe_route_gptoss\")") != std::string::npos,
          "the graph loop reports the fusion as moe_route_gptoss over the seven nodes");
    CHECK(src.find("GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS") != std::string::npos,
          "the environment switch keeps its name");
    CHECK(src.find("static void ggml_cl_moe_route_gptoss_fused(") != std::string::npos,
          "the host entry ggml_cl_moe_route_gptoss_fused exists");
    CHECK(src.find("\"kernel_moe_route_gptoss\"") != std::string::npos,
          "the host creates the kernel under its name");

    // the sibling routing form stays what it is
    CHECK(src.find("static bool ggml_opencl_can_fuse_topk_moe(") != std::string::npos,
          "the softmax-first routing form's predicate is untouched");
    CHECK(src.find("static void ggml_cl_topk_moe_fused(") != std::string::npos,
          "the softmax-first routing form's host entry is untouched");
}

int main(void) {
    t_node_real();
    t_tie();
    t_kernel_text();
    t_audit();

    if (g_bad == 0) {
        std::printf("OK: %d checks\n", g_ok);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_bad, g_ok + g_bad);
    return 1;
}
