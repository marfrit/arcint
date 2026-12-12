// Device-free tests for the one node window two arms meet on: the router's bias add.
//
// The GPT-OSS router is a dense matvec and its bias add leads the routing tops' span. The routing arm
// (ggml-opencl-moe-route.h) opens its window on that ADD; the dense matvec's bias arm
// (ggml-opencl-mm-bias.h) opens its window one node earlier, on the MUL_MAT that ADD consumes. Both
// answers are yes at one token, so graph order alone hands the ADD to the dense arm and the span's
// seven skipped nodes never run. The span keeps its lead: the dense rule refuses an ADD the span leads,
// and the caller answers that fact by asking the span's own predicate.
//
// T-N builds the router as build_moe_ffn does (2880 wide, 32 experts, top 4) and pins the conflict: the
// span's answer and the dense arm's answer are both yes with the fact unset, one token only (a prefill
// column count is not a matvec), and the dense answer turns no when the span leads.
// T-O pins the ownership to the span's answer: a span the shape rule refuses (a k off the 4-wide blocks,
// an ASC sort) gives the ADD back to the dense arm, and the yield is the lead's and not the line's (a
// 4096-row Q5_0 line is fused with the fact unset and refused with it set).
// T-A pins the alias rule: the store writes the destination, so the destination must share no bytes with
// the bias (as before) and with the matvec's own weight and activation.
// T-W reads the dispatcher: the dense predicate takes the backend context, asks the span's predicate for
// the ADD it would swallow, and the alias helper is asked for both matmul operands.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-mm-bias.h"
#include "ggml-opencl-moe-route.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// the router's chain, as build_moe_ffn builds it
//------------------------------------------------------------------------------

struct router_chain {
    ggml_tensor * x     = nullptr;   // the router's input: [n_embd, n_tokens]
    ggml_tensor * w     = nullptr;   // the router's weight: [n_embd, n_expert]
    ggml_tensor * probs = nullptr;   // the MUL_MAT: [n_expert, n_tokens]
    ggml_tensor * bias  = nullptr;   // the bias over the logits: [n_expert, 1]
    ggml_tensor * add   = nullptr;   // the biased logits, the span's lead
    ggml_tensor * sort  = nullptr;   // ARGSORT over the biased logits
    ggml_tensor * view  = nullptr;   // the k ids
    ggml_tensor * rows  = nullptr;   // the gathered k logits
    ggml_tensor * krows  = nullptr;  // the k rows
    ggml_tensor * soft  = nullptr;   // the softmax over the k
    ggml_tensor * merge = nullptr;   // the closing reshape
};

// GPT-OSS 20B's router: hidden 2880, 32 experts, top-4
static router_chain router_of(ggml_context * ctx, int64_t n_tokens) {
    router_chain c;
    c.x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2880, n_tokens);
    c.w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2880, 32);
    c.probs = ggml_mul_mat(ctx, c.w, c.x);
    c.bias  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 1);
    c.add   = ggml_add(ctx, c.probs, c.bias);
    c.view  = ggml_argsort_top_k(ctx, c.add, 4);
    c.sort  = c.view->src[0];
    c.rows  = ggml_get_rows(ctx, ggml_reshape_3d(ctx, c.add, 1, 32, n_tokens), c.view);
    c.krows = ggml_reshape_2d(ctx, c.rows, 4, n_tokens);
    c.soft  = ggml_soft_max(ctx, c.krows);
    c.merge = ggml_reshape_3d(ctx, c.soft, 1, 4, n_tokens);
    return c;
}

// the facts the routing arm's predicate reads off the chain
static struct ggml_cl_moe_route_args route_args_of(const router_chain & c) {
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

// the facts the dense arm's predicate reads off the same graph position, with the pair it would swallow
static struct ggml_cl_mm_bias_args dense_args_of(const router_chain & c) {
    struct ggml_cl_mm_bias_args a;
    std::memset(&a, 0, sizeof a);
    a.t_mm     = c.probs->type;
    a.t_bias   = c.bias->type;
    a.t_weight = c.w->type;
    a.n_rows   = c.probs->ne[0];
    a.n_cols   = c.probs->ne[1];
    a.bias_rows = c.bias->ne[0];
    a.bias_cols = c.bias->ne[1];
    a.bias_same_shape = ggml_are_same_shape(c.bias, c.probs) ? 1 : 0;
    a.contig_bias = ggml_is_contiguous(c.bias) ? 1 : 0;
    a.contig_mm   = ggml_is_contiguous(c.probs) ? 1 : 0;
    a.contig_add  = ggml_is_contiguous(c.add) ? 1 : 0;
    a.view_offs   = (c.probs->view_offs || c.bias->view_offs || c.add->view_offs) ? 1 : 0;
    a.single_consumer = 1;   // the pair's own subgraph check kept the matvec's uses inside it
    int32_t hint_p1;
    std::memcpy(&hint_p1, c.probs->op_params + 4, sizeof hint_p1);
    a.hinted_hadamard = hint_p1 == GGML_HINT_SRC0_IS_HADAMARD ? 1 : 0;
    a.aliased_add   = 0;
    a.aliased_input = 0;
    a.add_leads_route = 0;   // the fact the caller answers with the span's own predicate
    a.bias_aligned  = 1;
    a.n_dst         = c.w->type == GGML_TYPE_F32 ? 1 : 4;
    return a;
}

static void t_node_real(void) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    const router_chain r = router_of(ctx, 1);
    CHECK(r.probs->ne[0] == 32 && r.probs->ne[1] == 1, "the router's matvec result is [32, 1]");
    CHECK(r.add->op == GGML_OP_ADD && r.add->src[0] == r.probs && r.add->src[1] == r.bias,
          "the span's lead is the ADD of the matvec and the bias");

    // both arms answer yes on the same ADD: the conflict graph order used to settle
    {
        const struct ggml_cl_moe_route_args ra = route_args_of(r);
        CHECK(ggml_cl_moe_route(&ra) == GGML_CL_MOE_ROUTE_YES, "the routing span must claim its lead");

        struct ggml_cl_mm_bias_args da = dense_args_of(r);
        CHECK(ggml_cl_mm_bias_route(&da) == GGML_CL_MM_BIAS_YES,
              "the dense arm's shape answer alone fuses the router's pair (the conflict)");

        da.add_leads_route = 1;
        CHECK(ggml_cl_mm_bias_route(&da) == GGML_CL_MM_BIAS_NO,
              "the dense arm must yield the ADD the routing span leads");
    }

    // one token only: a prefill column count is not a matvec, so the span owns the ADD there anyway
    {
        const router_chain p = router_of(ctx, 8);
        const struct ggml_cl_moe_route_args ra = route_args_of(p);
        CHECK(ggml_cl_moe_route(&ra) == GGML_CL_MOE_ROUTE_YES, "the span claims a prefill lead too");
        struct ggml_cl_mm_bias_args da = dense_args_of(p);
        CHECK(ggml_cl_mm_bias_route(&da) == GGML_CL_MM_BIAS_NO,
              "an eight-column router is no matvec: the dense arm stays out without the fact");
        da.add_leads_route = 1;
        CHECK(ggml_cl_mm_bias_route(&da) == GGML_CL_MM_BIAS_NO, "and yields the lead as well");
    }

    ggml_free(ctx);
}

//------------------------------------------------------------------------------
// T-O: the ownership is the span's own answer
//------------------------------------------------------------------------------

static void t_ownership(void) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    const router_chain r = router_of(ctx, 1);

    // a span the shape rule refuses leaves the ADD to the dense arm: the bias add is folded instead
    {
        struct ggml_cl_mm_bias_args da = dense_args_of(r);

        struct ggml_cl_moe_route_args bad_k = route_args_of(r);
        CHECK(bad_k.k == 4, "the chain sorts for the top four");
        bad_k.k = 6;   // off the unfused softmax's 4-wide blocks
        CHECK(ggml_cl_moe_route(&bad_k) == GGML_CL_MOE_ROUTE_NO, "a k off the 4-wide blocks must refuse the span");
        CHECK(ggml_cl_mm_bias_route(&da) == GGML_CL_MM_BIAS_YES,
              "a refused span gives its ADD back: the dense arm folds it");

        struct ggml_cl_moe_route_args asc = route_args_of(r);
        asc.sort_desc = 0;
        CHECK(ggml_cl_moe_route(&asc) == GGML_CL_MOE_ROUTE_NO, "an ASC sort must refuse the span");
    }

    // the yield belongs to the lead, not to the line: a plain dense matvec is fused as before
    {
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2880, 1);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, 2880, 4096);
        ggml_tensor * m = ggml_mul_mat(ctx, w, x);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
        ggml_tensor * o = ggml_add(ctx, m, b);

        struct ggml_cl_mm_bias_args a;
        std::memset(&a, 0, sizeof a);
        a.t_mm = m->type; a.t_bias = b->type; a.t_weight = w->type;
        a.n_rows = m->ne[0]; a.n_cols = m->ne[1];
        a.bias_rows = b->ne[0]; a.bias_cols = b->ne[1];
        a.bias_same_shape = ggml_are_same_shape(b, m) ? 1 : 0;
        a.contig_bias = 1; a.contig_mm = 1; a.contig_add = ggml_is_contiguous(o) ? 1 : 0;
        a.single_consumer = 1; a.bias_aligned = 1; a.n_dst = 4;

        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_YES, "a dense line's bias add stays fused");
        a.add_leads_route = 1;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "the lead's fact refuses whichever line it rides");
    }

    ggml_free(ctx);
}

//------------------------------------------------------------------------------
// T-A: the alias rule
//------------------------------------------------------------------------------

static void t_alias(void) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    const struct ggml_cl_mm_bias_args good = dense_args_of(router_of(ctx, 1));
    CHECK(ggml_cl_mm_bias_route(&good) == GGML_CL_MM_BIAS_YES, "the pair as built is fused");

    struct ggml_cl_mm_bias_args a = good;
    a.aliased_input = 1;   // the destination shares bytes with the weight or the activation
    CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO,
          "a destination over the matvec's own operand must stay refused");

    a = good;
    a.aliased_add = 1;
    CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a destination over the bias must stay refused");

    a = good;
    a.aliased_add = 1;
    a.aliased_input = 1;
    CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "both alias facts together refuse as well");

    ggml_free(ctx);
}

//------------------------------------------------------------------------------
// T-W: the dispatcher's wiring
//------------------------------------------------------------------------------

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

static void t_audit(void) {
    const std::string src = read_text(MOE_ARM_ORDER_OPENCL_SRC_PATH);
    if (src.empty()) {
        return;
    }

    // the dense predicate holds the context and asks the span for the ADD it would swallow
    CHECK(src.find("static bool ggml_opencl_can_fuse_mm_bias(const struct ggml_backend_opencl_context * backend_ctx,") !=
              std::string::npos,
          "the dense predicate takes the backend context");
    CHECK(src.find("ggml_opencl_can_fuse_moe_route_gptoss(backend_ctx, cgraph, node_idx + 1)") != std::string::npos,
          "the dense predicate asks the span's predicate for the following ADD");
    CHECK(src.find("a.add_leads_route = ") != std::string::npos, "and fills the span-lead fact");
    CHECK(src.find("ggml_opencl_can_fuse_mm_bias(backend_ctx, cgraph, i)") != std::string::npos,
          "the graph loop hands the context on");

    // the alias rule covers the bias and both operands of the matvec
    CHECK(src.find("ggml_cl_mm_bias_overlap(add, bias)") != std::string::npos,
          "the alias helper is asked for the bias");
    CHECK(src.find("ggml_cl_mm_bias_overlap(add, mm->src[0])") != std::string::npos,
          "and for the matvec's weight");
    CHECK(src.find("ggml_cl_mm_bias_overlap(add, mm->src[1])") != std::string::npos,
          "and for the matvec's activation");

    // the span's own window is untouched
    CHECK(src.find("ggml_opencl_can_fuse_moe_route_gptoss(backend_ctx, cgraph, i)") != std::string::npos,
          "the span's arm still runs on the ADD itself");
    CHECK(src.find("ggml_cl_ftrace_fused(backend_ctx, i, i + 1, \"mm_bias\")") != std::string::npos,
          "the dense arm keeps its name in the trace");
}

int main(void) {
    t_node_real();
    t_ownership();
    t_alias();
    t_audit();

    if (g_bad == 0) {
        std::printf("OK: %d checks\n", g_ok);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_bad, g_ok + g_bad);
    return 1;
}