// Device-free tests for the GET_ROWS type answer (ggml-opencl-get-rows-route.h).
//
// ggml_get_rows builds an F32 destination over an I32 id tensor, and supports_op decides from the
// table's type whether this backend takes the node or the CPU does. The dspark drafter's gguf stores
// markov_w1 as bf16, and the scheduler logged DOWNGRADE op=GET_ROWS type=bf16 buft=CPU
// reason=device-declines: the bf16 answer was the switch's default.
//
// T-N feeds the route function real ggml nodes - the shapes the op suite runs (a 256-column table of 8
// rows, 5 rows drawn in a 3 x 2 batch, and the same table as a row-offset view) - and pins the answers
// the types carry today, the new bf16 answer, and the refusals beside it (a bf16 table with an F16 or
// I32 destination, dim 0 not one element wide).
// T-A reads the dispatcher: supports_op's GET_ROWS case asks this function, and the bf16 table takes
// the f16 kernel (the device holds a bf16 tensor as f16, the upload converts it) instead of the
// dispatch's "not implemented" assert.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-get-rows-route.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// the node-real route queries
//------------------------------------------------------------------------------

// the facts only the dispatcher can know: this build defines GGML_OPENCL_SOA_Q, the planar layout
// and the kernels are the backend's, and the answers below name them explicitly
struct route_facts {
    int soa_q   = 1;   // GGML_OPENCL_SOA_Q is compiled in
    int has_q8_0 = 0;
    int has_q3_k = 0;
    int has_q2_k = 0;
    int planar0  = 0;  // ggml_cl_lb_planar(table)
};

static struct ggml_cl_get_rows_args args_of(const ggml_tensor * node, const route_facts & f) {
    struct ggml_cl_get_rows_args a;
    std::memset(&a, 0, sizeof a);
    const ggml_tensor * table = node->src[0];
    a.t_src0     = table->type;
    a.t_ids      = node->src[1]->type;
    a.t_dst      = node->type;
    a.ne0        = table->ne;
    a.nb0        = table->nb;
    a.type_size0 = ggml_type_size(table->type);
    a.contig0    = ggml_is_contiguous(table) ? 1 : 0;
    a.no_view0   = table->view_src == nullptr ? 1 : 0;
    a.view_offs0 = table->view_offs;
    a.planar0    = f.planar0;
    a.soa_q      = f.soa_q;
    a.has_q8_0   = f.has_q8_0;
    a.has_q3_k   = f.has_q3_k;
    a.has_q2_k   = f.has_q2_k;
    return a;
}

static enum ggml_cl_get_rows_kind route_of(const ggml_tensor * node, const route_facts & f = route_facts()) {
    const struct ggml_cl_get_rows_args a = args_of(node, f);
    return ggml_cl_get_rows_route(&a);
}

// the op suite's embedding case: a 256-column table of 8 rows, 5 drawn rows, a 3 x 2 batch
static ggml_tensor * rows_node(ggml_context * ctx, enum ggml_type type) {
    ggml_tensor * table = ggml_new_tensor_4d(ctx, type, 256, 8, 3, 2);
    ggml_tensor * ids   = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 5, 3, 2);
    return ggml_get_rows(ctx, table, ids);
}

// the same table as a row-offset view (three extra rows above), the op suite's vs0 shape
static ggml_tensor * rows_node_view(ggml_context * ctx, enum ggml_type type) {
    ggml_tensor * padded = ggml_new_tensor_4d(ctx, type, 256, 8 + 3, 3, 2);
    ggml_tensor * table  = ggml_view_4d(ctx, padded, 256, 8, 3, 2,
                                        padded->nb[1], padded->nb[2], padded->nb[3],
                                        3 * padded->nb[1]);
    ggml_tensor * ids    = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 5, 3, 2);
    return ggml_get_rows(ctx, table, ids);
}

static void t_node_real(void) {
    ggml_init_params params = { 8u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    // the types that answer yes today keep their answer
    CHECK(route_of(rows_node(ctx, GGML_TYPE_F32)) == GGML_CL_GET_ROWS_YES, "F32 table must be taken");
    CHECK(route_of(rows_node(ctx, GGML_TYPE_F16)) == GGML_CL_GET_ROWS_YES, "F16 table must be taken");
    CHECK(route_of(rows_node(ctx, GGML_TYPE_F16)) == route_of(rows_node_view(ctx, GGML_TYPE_F16)),
          "F16 keeps its answer for a row-offset view");

    // an I32 table needs an I32 destination (ggml_get_rows keeps I32 only there)
    {
        ggml_tensor * node = rows_node(ctx, GGML_TYPE_I32);
        CHECK(route_of(node) == GGML_CL_GET_ROWS_YES, "I32 table into an I32 destination must be taken");
        struct ggml_cl_get_rows_args a = args_of(node, route_facts());
        a.t_dst = GGML_TYPE_F32;
        CHECK(ggml_cl_get_rows_route(&a) == GGML_CL_GET_ROWS_NO, "I32 table into an F32 destination must stay refused");
    }

    // q8_0 waits for its kernels
    {
        route_facts f;
        CHECK(route_of(rows_node(ctx, GGML_TYPE_Q8_0), f) == GGML_CL_GET_ROWS_NO, "q8_0 before its kernels are built must be refused");
        f.has_q8_0 = 1;
        CHECK(route_of(rows_node(ctx, GGML_TYPE_Q8_0), f) == GGML_CL_GET_ROWS_YES, "q8_0 with its kernels built must be taken");
    }

    // q3_k / q2_k: planes, no view, contiguous, the kernels
    for (enum ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_Q2_K }) {
        route_facts f;
        f.planar0 = 1;
        if (type == GGML_TYPE_Q3_K) {
            f.has_q3_k = 1;
        } else {
            f.has_q2_k = 1;
        }
        const char * name = ggml_type_name(type);
        CHECK(route_of(rows_node(ctx, type), f) == GGML_CL_GET_ROWS_YES, "%s in planes, contiguous, built: must be taken", name);
        CHECK(route_of(rows_node_view(ctx, type), f) == GGML_CL_GET_ROWS_NO, "%s through a view must stay refused", name);
        route_facts g = f;
        g.planar0 = 0;
        CHECK(route_of(rows_node(ctx, type), g) == GGML_CL_GET_ROWS_NO, "%s off the planes must stay refused", name);
        route_facts h = f;
        h.has_q3_k = 0;
        h.has_q2_k = 0;
        CHECK(route_of(rows_node(ctx, type), h) == GGML_CL_GET_ROWS_NO, "%s without its kernels must stay refused", name);
    }

    // q4_0 lives behind the SOA_Q build rule, and an unlisted type stays on the CPU
    {
        CHECK(route_of(rows_node(ctx, GGML_TYPE_Q4_0)) == GGML_CL_GET_ROWS_NO, "q4_0 in a SOA_Q build must stay on the CPU");
        route_facts f;
        f.soa_q = 0;
        CHECK(route_of(rows_node(ctx, GGML_TYPE_Q4_0), f) == GGML_CL_GET_ROWS_YES, "q4_0 outside a SOA_Q build must be taken");
        CHECK(route_of(rows_node(ctx, GGML_TYPE_Q5_0)) == GGML_CL_GET_ROWS_NO, "q5_0 has no get_rows kernel: must stay refused");
    }

    // the bf16 table the dspark drafter stores as markov_w1
    CHECK(route_of(rows_node(ctx, GGML_TYPE_BF16)) == GGML_CL_GET_ROWS_YES, "BF16 table into an F32 destination must be taken");
    CHECK(route_of(rows_node_view(ctx, GGML_TYPE_BF16)) == GGML_CL_GET_ROWS_YES, "BF16 row-offset view must be taken too");
    {
        ggml_tensor * node = rows_node(ctx, GGML_TYPE_BF16);
        CHECK(ggml_is_contiguous(node->src[1]) && node->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_I32,
              "ggml_get_rows builds the bf16 case's ids I32 and its destination F32");

        // the refusals beside it: a destination the f16 kernel does not write, dim 0 off an element
        struct ggml_cl_get_rows_args a = args_of(node, route_facts());
        a.t_dst = GGML_TYPE_F16;
        CHECK(ggml_cl_get_rows_route(&a) == GGML_CL_GET_ROWS_NO, "BF16 table into an F16 destination must stay refused");
        a.t_dst = GGML_TYPE_I32;
        CHECK(ggml_cl_get_rows_route(&a) == GGML_CL_GET_ROWS_NO, "BF16 table into an I32 destination must stay refused");
        a = args_of(node, route_facts());
        size_t nb[4];   // a table whose dim 0 is not one element wide (a transposed table)
        std::memcpy(nb, a.nb0, sizeof nb);
        nb[0] = 4;
        a.nb0 = nb;
        CHECK(ggml_cl_get_rows_route(&a) == GGML_CL_GET_ROWS_NO, "BF16 table with nb0 != 2 must stay refused");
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
    const std::string src = read_text(GET_ROWS_ROUTE_OPENCL_SRC_PATH);
    if (src.empty()) {
        return;
    }

    // supports_op's GET_ROWS case asks the route function
    const size_t gr = src.find("case GGML_OP_GET_ROWS:");
    CHECK(gr != std::string::npos, "supports_op has a GET_ROWS case");
    if (gr == std::string::npos) {
        return;
    }
    const size_t set_rows = src.find("case GGML_OP_SET_ROWS:", gr);
    CHECK(set_rows != std::string::npos, "the SET_ROWS case follows it");
    const std::string case_text = src.substr(gr, set_rows == std::string::npos ? 4096 : set_rows - gr);
    CHECK(case_text.find("ggml_cl_get_rows_route") != std::string::npos,
          "supports_op's GET_ROWS case asks ggml_cl_get_rows_route");

    // the bf16 table takes the f16 kernel, in the dispatch's own switch
    const size_t dispatch = src.find("static void ggml_cl_get_rows(");
    CHECK(dispatch != std::string::npos, "the dispatch ggml_cl_get_rows exists");
    if (dispatch == std::string::npos) {
        return;
    }
    const size_t end = src.find("\nstatic ", dispatch + 32);
    const std::string fn = src.substr(dispatch, end == std::string::npos ? 8192 : end - dispatch);
    const size_t bf16 = fn.find("case GGML_TYPE_BF16:");
    CHECK(bf16 != std::string::npos, "the dispatch's kernel switch names BF16");
    if (bf16 != std::string::npos) {
        const std::string arm = fn.substr(bf16, 220);
        CHECK(arm.find("kernel_get_rows_f16") != std::string::npos,
              "the BF16 arm takes kernel_get_rows_f16 (the device holds a bf16 tensor as f16)");
    }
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