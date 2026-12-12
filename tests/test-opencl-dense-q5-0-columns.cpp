// Device-free tests for the dense Q5_0 MUL_MAT's column answer
// (ggml-opencl-dense-q5-0-columns.h).
//
// A dense Q5_0 product at K = 2880 (attn_q) and K = 4096 (attn_output) is the one line of a
// GPT-OSS 20B decode-verify graph where the multi-column product had no device arm of its own:
// below 32 columns the tiled GEMM broke out and the flat matvec ran the product a column at a
// time (a weight pass a column), from 32 columns the tile ran it. The tile reads each weight once
// per 64-column tile whatever the column count and masks a short tile, so from two columns it is
// the arm that reads the weight once.
//
// T-N builds the node-real shapes (a Q5_0 weight [K, N] and an f32 activation [K, cols]) and feeds
// them the floor the dispatcher carries today, so the cells state today's routing: one column the
// flat matvec, the per-column matvec below the floor of 32 columns, and the tile from 32 up at
// both depths. The refusals ride beside
// them (a build without the tile keeps the per-column matvec, a build without either arm refuses,
// a weight that is not Q5_0, a depth that is not a whole number of 32-value blocks, a
// non-contiguous operand, an empty product), and the floor's own values are pinned (a raw value
// below 2 means the default, and the default is 32). T-A reads the
// dispatcher: the Q5_0 GEMM case asks the pure rule for the tile, the floor keeps its switch, and
// the flat matvec keeps its own case.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-dense-q5-0-columns.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static int g_ok  = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// the node-real product
//------------------------------------------------------------------------------

struct product {
    ggml_tensor * w  = nullptr;   // MUL_MAT src[0]: weight [K, N]
    ggml_tensor * x  = nullptr;   // MUL_MAT src[1]: activation [K, cols]
    ggml_tensor * mm = nullptr;   // MUL_MAT result [N, cols]
};

static product product_of(ggml_context * ctx, enum ggml_type wtype, int64_t N, int64_t K, int64_t cols) {
    product p;
    p.w  = ggml_new_tensor_2d(ctx, wtype, K, N);
    p.x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, cols);
    p.mm = ggml_mul_mat(ctx, p.w, p.x);
    return p;
}

// the facts the dispatcher reads off the product; the build facts are the two kernels and the floor
static struct ggml_cl_dense_q5_0_columns_args args_of(const product & p, int flat_built = 1,
                                                      int tile_built = 1, int tile_min_cols = 0) {
    struct ggml_cl_dense_q5_0_columns_args a;
    std::memset(&a, 0, sizeof a);
    a.t_weight      = p.w->type;
    a.n_k           = p.w->ne[0];
    a.n_rows        = p.mm->ne[0];
    a.n_cols        = p.mm->ne[1];
    a.contig_w      = ggml_is_contiguous(p.w) ? 1 : 0;
    a.contig_a      = ggml_is_contiguous(p.x) ? 1 : 0;
    a.flat_built    = flat_built;
    a.tile_built    = tile_built;
    a.tile_min_cols = tile_min_cols;
    return a;
}

static enum ggml_cl_dense_q5_0_columns_route route_of(const product & p, int flat_built = 1,
                                                      int tile_built = 1, int tile_min_cols = 0) {
    const struct ggml_cl_dense_q5_0_columns_args a = args_of(p, flat_built, tile_built, tile_min_cols);
    return ggml_cl_dense_q5_0_columns_route(&a);
}

//------------------------------------------------------------------------------
// the dispatcher's own facts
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

// the body of the first `case <name>: {` after `from`, up to the next case label
static std::string case_body(const std::string & src, size_t from, const char * name) {
    const std::string label = std::string("case ") + name + ": {";
    const size_t at = src.find(label, from);
    if (at == std::string::npos) {
        return std::string();
    }
    const size_t next = src.find("case GGML_TYPE_", at + label.size());
    return src.substr(at, next == std::string::npos ? 8192 : next - at);
}

// the tiled GEMM's Q5_0 case: the column floor it refuses below, and whether it asks the rule
// instead of carrying a literal (then the header's default floor is the build's floor)
struct dispatch_facts {
    std::string src;
    int  floor     = -1;
    int  asks_rule = 0;
    bool known     = false;
};

static struct dispatch_facts read_dispatch_facts(void) {
    struct dispatch_facts d;
    d.src = read_text(DENSE_Q5_0_COLUMNS_OPENCL_SRC_PATH);
    if (d.src.empty()) {
        return d;
    }
    const size_t gemm_at = d.src.find("// GEMM using local memory");
    if (gemm_at == std::string::npos) {
        return d;
    }
    const std::string body = case_body(d.src, gemm_at, "GGML_TYPE_Q5_0");
    if (body.empty()) {
        return d;
    }
    d.known = true;
    if (body.find("ggml_cl_dense_q5_0_columns_route") != std::string::npos) {
        d.asks_rule = 1;
        d.floor     = 0;   // the rule's own floor, the header's default
        return d;
    }
    const size_t at = body.find("ne11 < ");
    if (at != std::string::npos) {
        d.floor = std::atoi(body.c_str() + at + 7);
    }
    return d;
}

static void t_node_real(const struct dispatch_facts & d) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::printf("FAIL: ggml_init\n");
        ++g_bad;
        return;
    }

    // the shape the graph carries: a Q5_0 weight [K, N], an f32 activation [K, cols]
    {
        const product q = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, 1);
        CHECK(q.w->ne[0] == 2880 && q.w->ne[1] == 4096, "attn_q's weight is [2880, 4096]");
        CHECK(q.mm->ne[0] == 4096 && q.mm->ne[1] == 1, "a decode matvec result is [4096, 1]");
    }

    // the measured depths, one column: the flat matvec, one weight pass
    {
        const product q = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, 1);
        CHECK(route_of(q, 1, 1, d.floor) == GGML_CL_DENSE_Q5_0_COLS_ONE, "K 2880, one column: the flat matvec");
        const product o = product_of(ctx, GGML_TYPE_Q5_0, 2880, 4096, 1);
        CHECK(route_of(o, 1, 1, d.floor) == GGML_CL_DENSE_Q5_0_COLS_ONE, "K 4096, one column: the flat matvec");
    }

    // below the floor: 2 to 31 columns keep the per-column matvec, the measured arm there
    {
        const int64_t few[] = { 2, 3, 4, 5, 8, 15, 16, 17, 24, 31 };
        for (int64_t cols : few) {
            const product q = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, cols);
            const product o = product_of(ctx, GGML_TYPE_Q5_0, 2880, 4096, cols);
            CHECK(route_of(q, 1, 1, d.floor) == GGML_CL_DENSE_Q5_0_COLS_PER_COL,
                  "K 2880, %d columns: below the floor of 32 the flat matvec runs it", (int) cols);
            CHECK(route_of(o, 1, 1, d.floor) == GGML_CL_DENSE_Q5_0_COLS_PER_COL,
                  "K 4096, %d columns: below the floor of 32 the flat matvec runs it", (int) cols);
        }
    }

    // the tile's own band, from its floor up and the prefill above it
    {
        const int64_t tile[] = { 32, 33, 64, 128, 256, 512 };
        for (int64_t cols : tile) {
            const product q = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, cols);
            CHECK(route_of(q, 1, 1, d.floor) == GGML_CL_DENSE_Q5_0_COLS_TILE, "%d columns: the tile keeps the product", (int) cols);
        }
    }

    // the refusals beside them, each on the 4096-row fact set; the base product sits at the
    // default floor's first tiled column count, and 8 columns at that floor is the measured
    // counter-case (the per-column matvec is the faster arm there)
    {
        const product eight = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, 8);
        const struct ggml_cl_dense_q5_0_columns_args at_eight = args_of(eight);
        CHECK(ggml_cl_dense_q5_0_columns_route(&at_eight) == GGML_CL_DENSE_Q5_0_COLS_PER_COL,
              "8 columns as built stays the per-column matvec");

        const product q = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, 32);
        const struct ggml_cl_dense_q5_0_columns_args good = args_of(q);
        CHECK(ggml_cl_dense_q5_0_columns_route(&good) == GGML_CL_DENSE_Q5_0_COLS_TILE, "the product as built takes the tile");

        struct ggml_cl_dense_q5_0_columns_args a = good;
        a.tile_built = 0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_PER_COL,
              "a build without the tile keeps the per-column matvec");
        a.flat_built = 0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a build without either arm must refuse");

        a = good;
        a.tile_built = 0;
        a.n_cols = 1;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_ONE,
              "one column is the flat matvec, tile or no tile");

        a = good;
        a.flat_built = 0;
        a.n_cols = 1;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "one column without the flat matvec must refuse");

        a = good;
        a.t_weight = GGML_TYPE_Q5_1;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a Q5_1 weight is another arm's product");
        a.t_weight = GGML_TYPE_Q4_0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a Q4_0 weight is another arm's product");

        a = good;
        a.n_k = 2890;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a depth that is not whole 32-value blocks is no Q5_0 product");

        a = good;
        a.contig_w = 0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a non-contiguous weight must stay refused");
        a = good;
        a.contig_a = 0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a non-contiguous activation must stay refused");

        a = good;
        a.n_cols = 0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a product with no columns must stay refused");
        a = good;
        a.n_rows = 0;
        CHECK(ggml_cl_dense_q5_0_columns_route(&a) == GGML_CL_DENSE_Q5_0_COLS_NONE,
              "a product with no rows must stay refused");
    }

    // the floor: a raw value below 2 means the default, and the default is 32
    {
        CHECK(ggml_cl_dense_q5_0_tile_min_cols(0) == 32, "no floor set means 32 columns");
        CHECK(ggml_cl_dense_q5_0_tile_min_cols(1) == 32, "a raw value of 1 means the default floor of 32");
        CHECK(ggml_cl_dense_q5_0_tile_min_cols(2) == 2, "a floor of 2 stays 2");
        CHECK(ggml_cl_dense_q5_0_tile_min_cols(16) == 16, "a floor of 16 stays 16");
        CHECK(ggml_cl_dense_q5_0_tile_min_cols(32) == 32, "a floor of 32 stays 32");

        const product band = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, 16);
        CHECK(route_of(band, 1, 1, 32) == GGML_CL_DENSE_Q5_0_COLS_PER_COL,
              "the default floor of 32 hands 16 columns to the per-column matvec");
        CHECK(route_of(band, 1, 1, 16) == GGML_CL_DENSE_Q5_0_COLS_TILE,
              "a floor of 16 hands 16 columns to the tile");
        const product above = product_of(ctx, GGML_TYPE_Q5_0, 4096, 2880, 32);
        CHECK(route_of(above, 1, 1, 32) == GGML_CL_DENSE_Q5_0_COLS_TILE,
              "32 columns take the tile at any floor");
    }

    ggml_free(ctx);
}

//------------------------------------------------------------------------------
// T-A: the dispatcher's wiring
//------------------------------------------------------------------------------

static void t_audit(const struct dispatch_facts & d) {
    if (!d.known) {
        std::printf("FAIL: the tiled GEMM's Q5_0 case was not found\n");
        ++g_bad;
        return;
    }
    const std::string & src = d.src;

    // the header is the dispatcher's own include
    CHECK(src.find("#include \"ggml-opencl-dense-q5-0-columns.h\"") != std::string::npos,
          "the dispatcher includes the column rule");

    // the floor: one place, one switch, the default from the header
    const size_t floor_at = src.find("static int ggml_cl_dense_q5_0_tile_min_cols()");
    CHECK(floor_at != std::string::npos, "the host entry ggml_cl_dense_q5_0_tile_min_cols exists");
    if (floor_at != std::string::npos) {
        const std::string body = src.substr(floor_at, 400);
        CHECK(body.find("GGML_OPENCL_Q5_0_TILE_MIN") != std::string::npos,
              "the floor keeps its environment switch");
        CHECK(body.find("ggml_cl_dense_q5_0_tile_min_cols(") != std::string::npos,
              "the host entry asks the header for the default");
    }

    // the tiled GEMM's Q5_0 case asks the pure rule; it no longer carries a column literal
    const size_t gemm_at = src.find("// GEMM using local memory");
    CHECK(gemm_at != std::string::npos, "the tiled GEMM section exists");
    if (gemm_at != std::string::npos) {
        const std::string body = case_body(src, gemm_at, "GGML_TYPE_Q5_0");
        CHECK(!body.empty(), "the tiled GEMM has a Q5_0 case");
        CHECK(body.find("ggml_cl_dense_q5_0_columns_route") != std::string::npos,
              "the Q5_0 GEMM case asks the column rule");
        CHECK(body.find("GGML_CL_DENSE_Q5_0_COLS_TILE") != std::string::npos,
              "the Q5_0 GEMM case runs only for the tile's answer");
        CHECK(body.find("ne11 < 32") == std::string::npos,
              "the Q5_0 GEMM case carries no 32-column literal");
        CHECK(body.find("kernel_mul_mm_q5_0_f32_l4_lm") != std::string::npos,
              "the Q5_0 GEMM case keeps the tiled kernel");
    }

    // the flat matvec keeps its own case, one column
    const size_t mv_at = src.find("// use custom matrix x vector kernel");
    CHECK(mv_at != std::string::npos, "the matvec switch exists");
    if (mv_at != std::string::npos) {
        const std::string body = case_body(src, mv_at, "GGML_TYPE_Q5_0");
        CHECK(!body.empty(), "the flat matvec has a Q5_0 case");
        CHECK(body.find("kernel_mul_mv_q5_0_f32_flat") != std::string::npos,
              "the flat matvec's Q5_0 case keeps its kernel");
    }
}

int main(void) {
    const struct dispatch_facts d = read_dispatch_facts();
    if (d.known) {
        std::printf("the dispatcher's floor: %d columns%s\n",
                    d.floor >= 2 ? d.floor : GGML_CL_DENSE_Q5_0_TILE_MIN_DEFAULT,
                    d.asks_rule ? " (the case asks the rule)" : " (the case carries a literal)");
    }
    t_node_real(d);
    t_audit(d);

    if (g_bad == 0) {
        std::printf("OK: %d checks\n", g_ok);
        return 0;
    }
    std::printf("FAILED: %d of %d checks\n", g_bad, g_ok + g_bad);
    return 1;
}