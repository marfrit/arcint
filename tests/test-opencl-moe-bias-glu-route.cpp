// Device-free tests for the moe_bias_glu shape answer (ggml-opencl-moe-bias-glu.h).
//
// The pattern {MUL_MAT_ID(gate), ADD_ID(gate_bias), MUL_MAT_ID(up), ADD_ID(up_bias), GLU(swiglu_oai)}
// is the gpt-oss MoE epilogue. supports_op keeps the node, and the graph loop collapses the epilogue
// into kernel_add_id_add_id_swiglu_oai, leaving the two matmuls as their own dispatches. On a decode
// graph the pattern runs as 96 ADD_ID + 48 SWIGLU_OAI nodes, 0.36 ms of an 8.42 ms step.
//
// T-N builds the node-real chain of GPT-OSS 20B (K 2880, n_ff 2880, 32 experts, top-4) for one decode
// token and for a 20-token prefill, and pins the answers the fusion's shape rule carries: fused at
// both token counts for Q5_0/Q8_0 experts, refused for mxfp4 experts at one token (no fused mxfp4
// decode arm exists in this tree), and the existing refusals beside it (a swapped GLU, an f16
// intermediate, an f16 bias, an f32 id tensor, a second add_id batch, a non-contiguous operand).
// T-A reads the dispatcher: the predicate asks the pure rule and the fusion's name, switch and host
// entry stay as they are.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-moe-bias-glu.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// the node-real chain
//------------------------------------------------------------------------------

// GPT-OSS 20B's routed experts: K 2880, n_out 2880, 32 experts, top-4
struct moe_shape {
    int64_t n_embd   = 2880;
    int64_t n_ff     = 2880;
    int64_t n_expert = 32;
    int64_t n_used   = 4;
};

struct chain {
    ggml_tensor * gmm = nullptr;   // MUL_MAT_ID(gate)
    ggml_tensor * gad = nullptr;   // ADD_ID(gate_bias)
    ggml_tensor * umm = nullptr;   // MUL_MAT_ID(up)
    ggml_tensor * uad = nullptr;   // ADD_ID(up_bias)
    ggml_tensor * glu = nullptr;   // GLU(swiglu_oai)
};

// the graph's own nodes for n_tokens tokens: experts [K, n_ff, n_expert], activation
// [K, top-4, n_tokens], ids [top-4, n_tokens], per-expert bias [n_ff, n_expert]
static chain chain_of(ggml_context * ctx, enum ggml_type expert_type, int64_t n_tokens, const moe_shape & s = moe_shape()) {
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, expert_type, s.n_embd, s.n_ff, s.n_expert);
    ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.n_embd, s.n_used, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, n_tokens);
    ggml_tensor * gb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_ff, s.n_expert);
    ggml_tensor * ub  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n_ff, s.n_expert);

    chain c;
    c.gmm = ggml_mul_mat_id(ctx, as, act, ids);
    c.gad = ggml_add_id(ctx, c.gmm, gb, ids);
    c.umm = ggml_mul_mat_id(ctx, as, act, ids);
    c.uad = ggml_add_id(ctx, c.umm, ub, ids);
    c.glu = ggml_swiglu_oai(ctx, c.gad, c.uad, 1.702f, 7.0f);
    return c;
}

// the facts the dispatcher reads off the chain
static struct ggml_cl_moe_bias_glu_args args_of(const chain & c) {
    struct ggml_cl_moe_bias_glu_args a;
    std::memset(&a, 0, sizeof a);
    a.glu_op      = ggml_get_glu_op(c.glu);
    a.glu_swapped = c.glu->op_params[1];
    a.t_glu       = c.glu->type;
    a.t_gad       = c.gad->type;
    a.t_uad       = c.uad->type;
    a.t_gbias     = c.gad->src[1]->type;
    a.t_ubias     = c.uad->src[1]->type;
    a.t_ids       = c.gad->src[2]->type;
    a.t_experts   = c.gmm->src[0]->type;
    a.ne2_act     = c.gmm->src[1]->ne[2];
    a.ne3_glu     = c.glu->ne[3];
    a.contig_glu  = ggml_is_contiguous(c.glu) ? 1 : 0;
    a.contig_gmm  = ggml_is_contiguous(c.gmm) ? 1 : 0;
    a.contig_umm  = ggml_is_contiguous(c.umm) ? 1 : 0;
    return a;
}

static enum ggml_cl_moe_bias_glu_route route_of(const chain & c) {
    const struct ggml_cl_moe_bias_glu_args a = args_of(c);
    return ggml_cl_moe_bias_glu_route(&a);
}

static void t_node_real(void) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    // the chain's own shapes at both token counts
    {
        const chain dec = chain_of(ctx, GGML_TYPE_Q5_0, 1);
        CHECK(dec.gmm->ne[0] == 2880 && dec.gmm->ne[1] == 4 && dec.gmm->ne[2] == 1 && dec.gmm->ne[3] == 1,
              "a decode gate matmul is [2880, 4, 1]");
        CHECK(dec.glu->ne[0] == 2880 && dec.glu->ne[3] == 1, "a decode GLU is [2880, 4, 1]");
        CHECK(args_of(dec).ne2_act == 1, "a decode chain's activation carries one token");

        const chain pre = chain_of(ctx, GGML_TYPE_Q5_0, 20);
        CHECK(pre.gmm->ne[2] == 20 && args_of(pre).ne2_act == 20, "a 20-token prefill chain's activation carries 20 tokens");
    }

    // decode: the epilogue is fused at one token for the flat expert types we ship
    {
        const chain q5 = chain_of(ctx, GGML_TYPE_Q5_0, 1);
        CHECK(route_of(q5) == GGML_CL_MOE_BIAS_GLU_YES, "decode with Q5_0 experts must be fused");
        const chain q8 = chain_of(ctx, GGML_TYPE_Q8_0, 1);
        CHECK(route_of(q8) == GGML_CL_MOE_BIAS_GLU_YES, "decode with Q8_0 experts must be fused");

        // and mxfp4 stays refused there: no fused mxfp4 decode arm exists to take precedence
        const chain mx = chain_of(ctx, GGML_TYPE_MXFP4, 1);
        CHECK(route_of(mx) == GGML_CL_MOE_BIAS_GLU_NO, "decode with MXFP4 experts must stay refused");
    }

    // prefill: both expert types fuse, mxfp4 included (the vendor GEMM folds only the epilogue)
    {
        const chain q5 = chain_of(ctx, GGML_TYPE_Q5_0, 20);
        CHECK(route_of(q5) == GGML_CL_MOE_BIAS_GLU_YES, "prefill with Q5_0 experts must be fused");
        const chain mx = chain_of(ctx, GGML_TYPE_MXFP4, 20);
        CHECK(route_of(mx) == GGML_CL_MOE_BIAS_GLU_YES, "prefill with MXFP4 experts must be fused");
    }

    // the refusals beside it, each on the decode chain (values only the graph can supply)
    {
        const chain c = chain_of(ctx, GGML_TYPE_Q5_0, 1);
        const struct ggml_cl_moe_bias_glu_args good = args_of(c);
        CHECK(ggml_cl_moe_bias_glu_route(&good) == GGML_CL_MOE_BIAS_GLU_YES, "the decode chain as built is fused");

        struct ggml_cl_moe_bias_glu_args a = good;
        a.glu_swapped = 1;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a swapped GLU must stay refused");

        a = good;
        a.glu_op = GGML_GLU_OP_SWIGLU;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a GLU other than swiglu_oai must stay refused");

        a = good;
        a.t_gad = GGML_TYPE_F16;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "an f16 gate intermediate must stay refused");
        a = good;
        a.t_glu = GGML_TYPE_F16;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "an f16 GLU must stay refused");

        a = good;
        a.t_gbias = GGML_TYPE_F16;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "an f16 gate bias must stay refused");
        a = good;
        a.t_ubias = GGML_TYPE_BF16;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a bf16 up bias must stay refused");

        a = good;
        a.t_ids = GGML_TYPE_F32;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "an f32 id tensor must stay refused");

        a = good;
        a.ne3_glu = 2;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a second add_id batch must stay refused");

        a = good;
        a.contig_glu = 0;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a non-contiguous GLU must stay refused");
        a = good;
        a.contig_gmm = 0;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a non-contiguous gate matmul must stay refused");
        a = good;
        a.contig_umm = 0;
        CHECK(ggml_cl_moe_bias_glu_route(&a) == GGML_CL_MOE_BIAS_GLU_NO, "a non-contiguous up matmul must stay refused");
    }

    ggml_free(ctx);
}

//------------------------------------------------------------------------------
// T-A: the dispatcher's wiring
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
    const std::string src = read_text(MOE_BIAS_GLU_OPENCL_SRC_PATH);
    if (src.empty()) {
        return;
    }

    // the predicate asks the pure rule
    const size_t sig = src.find("static bool ggml_opencl_can_fuse_moe_bias_glu(");
    CHECK(sig != std::string::npos, "the predicate ggml_opencl_can_fuse_moe_bias_glu exists");
    if (sig == std::string::npos) {
        return;
    }
    const size_t body_end = src.find("\nstatic ", sig + 32);
    const std::string body = src.substr(sig, body_end == std::string::npos ? 8192 : body_end - sig);
    CHECK(body.find("ggml_cl_moe_bias_glu_route") != std::string::npos,
          "the predicate asks ggml_cl_moe_bias_glu_route for the shape part");

    // the predicate's comment says what is true: both token counts fuse, the mxfp4 arm absent
    const size_t doc = src.rfind("// Detect the gpt-oss MoE bias+activation epilogue", sig);
    CHECK(doc != std::string::npos, "the predicate's doc comment exists");
    if (doc != std::string::npos) {
        const std::string comment = src.substr(doc, sig - doc);
        CHECK(comment.find("Prefill only") == std::string::npos,
              "the predicate's comment no longer says prefill only");
        CHECK(comment.find("PREFILL path") == std::string::npos,
              "the predicate's comment no longer says the fusion is prefill path only");
    }

    // the fusion's name, switch and host entry stay as they are
    CHECK(src.find("ggml_cl_ftrace_fused(backend_ctx, i, i + 4, \"moe_bias_glu\")") != std::string::npos,
          "the graph loop still reports the fusion as moe_bias_glu");
    CHECK(src.find("GGML_OPENCL_FUSE_MOE_BIAS_GLU") != std::string::npos,
          "the environment switch keeps its name");
    CHECK(src.find("static void ggml_cl_moe_bias_glu_fused(") != std::string::npos,
          "the host entry ggml_cl_moe_bias_glu_fused exists");
    CHECK(src.find("ggml_opencl_can_fuse_moe_bias_glu(cgraph, i)") != std::string::npos,
          "the graph loop still asks the predicate");
}

int main(void) {
    t_node_real();
    t_audit();

    if (g_bad == 0) {
        std::printf("OK: %d checks\n", g_ok);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_bad, g_ok + g_bad);
    return 1;
}
