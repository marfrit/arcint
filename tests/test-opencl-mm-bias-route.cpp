// Device-free tests for the dense MUL_MAT + ADD bias epilogue's shape answer
// (ggml-opencl-mm-bias.h).
//
// Every dense line matvec of a GPT-OSS 20B decode graph is followed by ADD(mm, bias) with the
// result's shape: 240 such ADD nodes over 2 decode steps, 115.15 us of device time a step. The
// matvec kernels can fold that add into their store, one f32 add of the same two values at the
// same place, bit-exact, and the graph drops the pass and its launch.
//
// T-N builds the node-real chains of the measured shapes (4096 rows K 2880 for q, 512 rows K 2880
// for k/v, 2880 rows K 4096 for o_proj, 32 rows K 2880 for the router, plus a Q8_0 line) and pins
// the answers: fused for the weight types whose matvec kernels take the bias, refused for a batch
// (ne[1] != 1) and for an unsupported weight type; the remaining refusals ride on the fact struct
// (a scalar or differently shaped bias, an f16 result or bias, a second consumer, a view offset,
// a non-contiguous operand, a hadamard hint, an aliased destination, a misaligned bias, an empty
// store). T-A reads the dispatcher: the predicate asks the pure rule, and the fusion's name,
// switch and host entry stay as they are.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-mm-bias.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// the node-real chain
//------------------------------------------------------------------------------

struct chain {
    ggml_tensor * w    = nullptr;   // MUL_MAT src[0]: weight [K, N]
    ggml_tensor * x    = nullptr;   // MUL_MAT src[1]: activation [K, 1]
    ggml_tensor * mm   = nullptr;   // MUL_MAT result [N, 1]
    ggml_tensor * bias = nullptr;   // ADD src[1]: bias [N, 1]
    ggml_tensor * add  = nullptr;   // ADD(mm, bias)
};

// a dense line matvec and its bias add, the shape the graph carries: rows N, depth K, one column
static chain chain_of(ggml_context * ctx, enum ggml_type wtype, int64_t N, int64_t K, int64_t cols = 1) {
    chain c;
    c.w    = ggml_new_tensor_2d(ctx, wtype, K, N);
    c.x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, cols);
    c.mm   = ggml_mul_mat(ctx, c.w, c.x);
    c.bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, cols);
    c.add  = ggml_add(ctx, c.mm, c.bias);
    return c;
}

// the facts the dispatcher reads off the pair; consumers are the nodes that source the matmul
static struct ggml_cl_mm_bias_args args_of(const chain & c,
                                           const std::vector<const ggml_tensor *> & consumers = {}) {
    struct ggml_cl_mm_bias_args a;
    std::memset(&a, 0, sizeof a);
    a.t_mm     = c.mm->type;
    a.t_bias   = c.bias->type;
    a.t_weight = c.w->type;
    a.n_rows   = c.mm->ne[0];
    a.n_cols   = c.mm->ne[1];
    a.bias_rows = c.bias->ne[0];
    a.bias_cols = c.bias->ne[1];
    a.bias_same_shape = ggml_are_same_shape(c.bias, c.mm) ? 1 : 0;
    a.contig_bias = ggml_is_contiguous(c.bias) ? 1 : 0;
    a.contig_mm   = ggml_is_contiguous(c.mm) ? 1 : 0;
    a.contig_add  = ggml_is_contiguous(c.add) ? 1 : 0;
    a.view_offs   = (c.mm->view_offs || c.bias->view_offs || c.add->view_offs) ? 1 : 0;
    int uses = 0;
    for (const ggml_tensor * n : consumers) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == c.mm) ++uses;
        }
    }
    if (consumers.empty()) {
        uses = 1;   // the dispatcher's ggml_can_fuse_subgraph has already matched the pair as ADD's only source
    }
    a.single_consumer = uses == 1 ? 1 : 0;
    int32_t hint_p1;
    std::memcpy(&hint_p1, c.mm->op_params + 4, sizeof hint_p1);   // op param 1, as the dispatcher reads it
    a.hinted_hadamard = hint_p1 == GGML_HINT_SRC0_IS_HADAMARD ? 1 : 0;
    a.aliased_add  = 0;   // node-real tensors never share storage; the refusals ride on the facts
    a.bias_aligned = 1;
    a.n_dst        = c.w->type == GGML_TYPE_F32 ? 1 : 4;   // the flat matvec's store handles 4 rows a step
    return a;
}

static enum ggml_cl_mm_bias_route route_of(const chain & c,
                                           const std::vector<const ggml_tensor *> & consumers = {}) {
    const struct ggml_cl_mm_bias_args a = args_of(c, consumers);
    return ggml_cl_mm_bias_route(&a);
}

static void t_node_real(void) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    // the chain's own shapes: a decode matvec is one column, the bias matches it
    {
        const chain q = chain_of(ctx, GGML_TYPE_Q5_0, 4096, 2880);
        CHECK(q.mm->ne[0] == 4096 && q.mm->ne[1] == 1 && q.mm->ne[2] == 1 && q.mm->ne[3] == 1,
              "a decode matvec result is [4096, 1]");
        CHECK(q.add->op == GGML_OP_ADD && q.add->src[0] == q.mm && q.add->src[1] == q.bias,
              "the bias add sources the matmul and the bias");
        CHECK(q.mm->type == GGML_TYPE_F32 && q.bias->type == GGML_TYPE_F32,
              "the result and the bias of a f32 matvec are f32");
    }

    // the answers the shape rule gives; the router's pair is also the routing span's lead, which the
    // dispatcher settles there (test-opencl-moe-arm-order)
    {
        const chain q = chain_of(ctx, GGML_TYPE_Q5_0, 4096, 2880);     // q_proj, the flat Q5_0 matvec
        CHECK(route_of(q) == GGML_CL_MM_BIAS_YES, "the 4096-row Q5_0 line must be fused");
        const chain kv = chain_of(ctx, GGML_TYPE_Q5_0, 512, 2880);     // k/v_proj
        CHECK(route_of(kv) == GGML_CL_MM_BIAS_YES, "the 512-row Q5_0 line must be fused");
        const chain o = chain_of(ctx, GGML_TYPE_Q5_0, 2880, 4096);     // o_proj
        CHECK(route_of(o) == GGML_CL_MM_BIAS_YES, "the 2880-row K-4096 Q5_0 line must be fused");
        const chain r = chain_of(ctx, GGML_TYPE_F32, 32, 2880);        // the router, split-K GEMV + slice sum
        CHECK(route_of(r) == GGML_CL_MM_BIAS_YES, "the 32-row F32 router line's shape answer is fused");
        const chain l = chain_of(ctx, GGML_TYPE_Q8_0, 4096, 2880);     // a Q8_0 line (flat or split-K + sum)
        CHECK(route_of(l) == GGML_CL_MM_BIAS_YES, "the Q8_0 line must be fused");
    }

    // node-real refusals: a batch is not a matvec, an unfused weight type keeps its own ADD
    {
        const chain b = chain_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, /*cols*/ 2);
        CHECK(route_of(b) == GGML_CL_MM_BIAS_NO, "a two-column product must stay refused");
        const chain w = chain_of(ctx, GGML_TYPE_Q4_0, 4096, 2880);
        CHECK(route_of(w) == GGML_CL_MM_BIAS_NO, "a Q4_0 weight must stay refused (no bias arm in its kernel)");
    }

    // the refusals beside them, each on the 4096-row fact set (values only the graph can supply)
    {
        const chain c = chain_of(ctx, GGML_TYPE_Q5_0, 4096, 2880);
        const struct ggml_cl_mm_bias_args good = args_of(c);
        CHECK(ggml_cl_mm_bias_route(&good) == GGML_CL_MM_BIAS_YES, "the chain as built is fused");

        struct ggml_cl_mm_bias_args a = good;
        a.bias_rows = 1; a.bias_cols = 1; a.bias_same_shape = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a scalar bias must stay refused");

        a = good;
        a.bias_rows = 4096; a.bias_cols = 2; a.bias_same_shape = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a bias broadcast over rows must stay refused");

        a = good;
        a.t_bias = GGML_TYPE_F16;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "an f16 bias must stay refused");
        a = good;
        a.t_bias = GGML_TYPE_BF16;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a bf16 bias must stay refused");

        a = good;
        a.t_mm = GGML_TYPE_F16;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "an f16 matvec result must stay refused");

        a = good;
        a.single_consumer = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a matmul with a second consumer must stay refused");

        a = good;
        a.view_offs = 1;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a view offset must stay refused");

        a = good;
        a.contig_bias = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a non-contiguous bias must stay refused");
        a = good;
        a.contig_add = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a non-contiguous destination must stay refused");
        a = good;
        a.contig_mm = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a non-contiguous matmul result must stay refused");

        a = good;
        a.hinted_hadamard = 1;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a hadamard-hinted matmul must stay refused");

        a = good;
        a.aliased_add = 1;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "an aliased destination must stay refused");

        a = good;
        a.bias_aligned = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a bias offset that is not f32-aligned must stay refused");

        a = good;
        a.n_dst = 0;
        CHECK(ggml_cl_mm_bias_route(&a) == GGML_CL_MM_BIAS_NO, "a store that writes no rows must stay refused");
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
    const std::string src = read_text(MM_BIAS_OPENCL_SRC_PATH);
    if (src.empty()) {
        return;
    }

    // the predicate asks the pure rule
    const size_t sig = src.find("static bool ggml_opencl_can_fuse_mm_bias(");
    CHECK(sig != std::string::npos, "the predicate ggml_opencl_can_fuse_mm_bias exists");
    if (sig == std::string::npos) {
        return;
    }
    const size_t body_end = src.find("\nstatic ", sig + 32);
    const std::string body = src.substr(sig, body_end == std::string::npos ? 8192 : body_end - sig);
    CHECK(body.find("ggml_cl_mm_bias_route") != std::string::npos,
          "the predicate asks ggml_cl_mm_bias_route for the shape part");
    CHECK(body.find("MUL_MAT_ID") == std::string::npos && body.find("ADD_ID") == std::string::npos,
          "the predicate stays disjoint from the MoE arms");

    // the fusion's name, switch and host entry
    CHECK(src.find("ggml_cl_ftrace_fused(backend_ctx, i, i + 1, \"mm_bias\")") != std::string::npos,
          "the graph loop reports the fusion as mm_bias");
    CHECK(src.find("GGML_OPENCL_FUSE_MM_BIAS") != std::string::npos,
          "the environment switch keeps its name");
    CHECK(src.find("static void ggml_cl_mm_bias_fused(") != std::string::npos,
          "the host entry ggml_cl_mm_bias_fused exists");
    CHECK(src.find("ggml_opencl_can_fuse_mm_bias(backend_ctx, cgraph, i)") != std::string::npos,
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
