// Device-free test for the dense q5_0 flat matvec's pass pipeline: the planes of a work
// item's next pass (qs, qh, d of all four rows) are loaded one pass ahead of the dots that
// consume them, and the dots themselves still carry the same arithmetic in the same order.
//
// The kernel walks the k axis in passes (mul_mv_q5_0_f32_flat.cl, one ib step a pass, four
// rows a pass). A pass used to read its own planes at the top of the pass and then compute
// the dots, so the four reads were cold at the point of use. Now a pass loads the planes of
// the pass after it and computes the dots over the planes loaded by the pass before it.
//
// Nothing here runs a kernel. T-P is a text audit of the shipped source:
//   - the three plane reads live in one loader and nowhere else, so a read cannot drift
//     back into the dot and the pipeline stays a move of the loads only;
//   - the dot takes a loaded pass by value, so it has no pointer to read a plane from;
//   - the loop body loads the pass at ib + N_SIMDWIDTH/2 before it calls the four dots,
//     then rotates the loaded sets; the first pass is loaded before the loop under an
//     ix < nb guard, and the lookahead index is clamped to the last pass, so no work item
//     reads past its plane;
//   - the dot's arithmetic, the qh unpack and the row reduction are pinned line by line in
//     order, so a change of the accumulator order or of the reduction tree fails here.
//
// No GPU, no OpenCL runtime.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_ok = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

static std::string slurp(const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// comments out of the text, so prose cannot satisfy or trip a check
static std::string strip_comments(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ) {
        if (in.compare(i, 2, "//") == 0) {
            const size_t nl = in.find('\n', i);
            i = nl == std::string::npos ? in.size() : nl;
        } else if (in.compare(i, 2, "/*") == 0) {
            const size_t end = in.find("*/", i + 2);
            i = end == std::string::npos ? in.size() : end + 2;
        } else {
            out.push_back(in[i++]);
        }
    }
    return out;
}

// the body of the definition whose head is 'head' (e.g. "inline void f("), from the brace
// that opens it to the brace that closes it
static std::string body_of(const std::string & text, const char * head) {
    const size_t p = text.find(head);
    if (p == std::string::npos) return std::string();
    const size_t open = text.find('{', p);
    if (open == std::string::npos) return std::string();
    int depth = 1;
    for (size_t i = open + 1; i < text.size(); ++i) {
        if (text[i] == '{') ++depth;
        else if (text[i] == '}' && --depth == 0) return text.substr(open + 1, i - open - 1);
    }
    return std::string();
}

// the parameter list of the definition whose head is 'head'
static std::string params_of(const std::string & text, const char * head) {
    const size_t p = text.find(head);
    if (p == std::string::npos) return std::string();
    const size_t open = text.find('(', p);
    if (open == std::string::npos) return std::string();
    int depth = 1;
    for (size_t i = open + 1; i < text.size(); ++i) {
        if (text[i] == '(') ++depth;
        else if (text[i] == ')' && --depth == 0) return text.substr(open + 1, i - open - 1);
    }
    return std::string();
}

static int count_of(const std::string & text, const char * needle) {
    int n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
    return n;
}

// the statements of 'needles' appear in 'text' in the given order
static bool in_order(const std::string & text, const std::vector<std::string> & needles, std::string * why) {
    size_t at = 0;
    for (const std::string & n : needles) {
        const size_t p = text.find(n, at);
        if (p == std::string::npos) {
            if (why) *why = n;
            return false;
        }
        at = p + n.size();
    }
    return true;
}

static const std::vector<std::string> k_acc_lines = {
    "acc.s0 += yl.s0 * (c.qs.s0 & 0x000F);",
    "acc.s0 += yl.s1 * (c.qs.s0 & 0x0F00);",
    "acc.s0 += yl.s8 * (c.qs.s0 & 0x00F0);",
    "acc.s3 += yl.s9 * (c.qs.s0 & 0xF000);",
    "acc.s0 += yl.s2 * (c.qs.s1 & 0x000F);",
    "acc.s1 += yl.s3 * (c.qs.s1 & 0x0F00);",
    "acc.s2 += yl.sa * (c.qs.s1 & 0x00F0);",
    "acc.s3 += yl.sb * (c.qs.s1 & 0xF000);",
    "acc.s0 += yl.s4 * (c.qs.s2 & 0x000F);",
    "acc.s1 += yl.s5 * (c.qs.s2 & 0x0F00);",
    "acc.s2 += yl.sc * (c.qs.s2 & 0x00F0);",
    "acc.s3 += yl.sd * (c.qs.s2 & 0xF000);",
    "acc.s0 += yl.s6 * (c.qs.s3 & 0x000F);",
    "acc.s1 += yl.s7 * (c.qs.s3 & 0x0F00);",
    "acc.s2 += yl.se * (c.qs.s3 & 0x00F0);",
    "acc.s3 += yl.sf * (c.qs.s3 & 0xF000);",
};

static const std::vector<std::string> k_qh_lines = {
    "uint qh_val = c.qh;",
    "uchar qh_lo = (uchar)((qh_val >> il) & 0xFF);",
    "uchar qh_hi = (uchar)((qh_val >> (il + 16)) & 0xFF);",
    "float qh_sum = 0.0f;",
    "qh_sum += yb[0]  * (float)((qh_lo >> 0) & 1);",
    "qh_sum += yb[1]  * (float)((qh_lo >> 1) & 1);",
    "qh_sum += yb[2]  * (float)((qh_lo >> 2) & 1);",
    "qh_sum += yb[3]  * (float)((qh_lo >> 3) & 1);",
    "qh_sum += yb[4]  * (float)((qh_lo >> 4) & 1);",
    "qh_sum += yb[5]  * (float)((qh_lo >> 5) & 1);",
    "qh_sum += yb[6]  * (float)((qh_lo >> 6) & 1);",
    "qh_sum += yb[7]  * (float)((qh_lo >> 7) & 1);",
    "qh_sum += yb[16] * (float)((qh_hi >> 0) & 1);",
    "qh_sum += yb[17] * (float)((qh_hi >> 1) & 1);",
    "qh_sum += yb[18] * (float)((qh_hi >> 2) & 1);",
    "qh_sum += yb[19] * (float)((qh_hi >> 3) & 1);",
    "qh_sum += yb[20] * (float)((qh_hi >> 4) & 1);",
    "qh_sum += yb[21] * (float)((qh_hi >> 5) & 1);",
    "qh_sum += yb[22] * (float)((qh_hi >> 6) & 1);",
    "qh_sum += yb[23] * (float)((qh_hi >> 7) & 1);",
};

int main() {
    const std::string raw = slurp(Q5_0_PREFETCH_KERNEL_PATH);
    if (raw.empty()) {
        std::printf("FAIL: cannot read %s\n", Q5_0_PREFETCH_KERNEL_PATH);
        return 1;
    }
    const std::string src = strip_comments(raw);

    // ---- T-P1: the plane reads live in the loader and nowhere else ----
    const std::string load_body = body_of(src, "inline void block_q5_0_load_pass(");
    const std::string load_params = params_of(src, "inline void block_q5_0_load_pass(");
    CHECK(!load_body.empty(), "no block_q5_0_load_pass definition");
    CHECK(count_of(src, "block_q5_0_load_pass(") == 13,
          "block_q5_0_load_pass: %d sites, expected the definition, eight loads of the 4-row body and four of the 2-row body",
          count_of(src, "block_q5_0_load_pass("));
    CHECK(count_of(load_body, "p->qs") == 1, "the loader does not read the qs words once");
    CHECK(count_of(load_body, "p->qh") == 1, "the loader does not read qh once");
    CHECK(count_of(load_body, "p->d") == 1, "the loader does not read d once");
    CHECK(load_body.find("(global const ushort4 *)(x + il)") != std::string::npos,
          "the loader does not read the four qs words as one aligned 64-bit load");
    CHECK(count_of(src, "*qh_ptr") == 1, "qh is dereferenced %d times, expected the loader alone", count_of(src, "*qh_ptr"));
    CHECK(count_of(src, "*dh") == 1, "d is dereferenced %d times, expected the loader alone", count_of(src, "*dh"));
    CHECK(count_of(src, "qs[0]") == 0 && count_of(src, "qs[1]") == 0 &&
          count_of(src, "qs[2]") == 0 && count_of(src, "qs[3]") == 0,
          "a qs word is still read through an index, the dot reads the loaded pass instead");
    CHECK(load_params.find("global const uchar * x") != std::string::npos &&
          load_params.find("global const uint  * qh_ptr") != std::string::npos &&
          load_params.find("global const half  * dh") != std::string::npos &&
          load_params.find("block_q5_0_pass * p") != std::string::npos,
          "the loader's parameters are not the three plane pointers and the pass to fill");

    // ---- T-P2: the dot takes a loaded pass, so it cannot read a plane itself ----
    const std::string dot_body = body_of(src, "inline float block_q5_0_dot_y_flat(");
    const std::string dot_params = params_of(src, "inline float block_q5_0_dot_y_flat(");
    CHECK(!dot_body.empty(), "no block_q5_0_dot_y_flat definition");
    CHECK(count_of(src, "block_q5_0_dot_y_flat(") == 7,
          "block_q5_0_dot_y_flat: %d sites, expected the definition, four dots of the 4-row body and two of the 2-row body",
          count_of(src, "block_q5_0_dot_y_flat("));
    CHECK(count_of(dot_params, "block_q5_0_pass c") == 1,
          "the dot's parameters do not take one loaded pass by value");
    CHECK(dot_params.find("global const uchar") == std::string::npos &&
          dot_params.find("global const uint") == std::string::npos &&
          dot_params.find("global const half") == std::string::npos,
          "the dot still takes a plane pointer, a read could drift back into it");
    CHECK(dot_body.find("(float)c.d") != std::string::npos,
          "the dot does not convert the loaded half scale to float in place");

    // ---- T-P3: the arithmetic's order: the same lines, in the same order ----
    {
        std::string why;
        CHECK(in_order(dot_body, k_acc_lines, &why), "the accumulator lines changed order or text at: %s", why.c_str());
        CHECK(in_order(dot_body, k_qh_lines, &why), "the qh unpack changed order or text at: %s", why.c_str());
    }
    {
        std::string why;
        const std::vector<std::string> tail = {
            "return d * (acc.s0 + acc.s1 + acc.s2 + acc.s3 + 16.0f * qh_sum - 16.0f * sumy);",
        };
        CHECK(in_order(dot_body, tail, &why), "the dot's result expression changed: %s", why.c_str());
    }
    {
        std::string why;
        const std::vector<std::string> rows = {
            "sumf.s0 += block_q5_0_dot_y_flat(p0, sumy, yl, il, yb);",
            "sumf.s1 += block_q5_0_dot_y_flat(p1, sumy, yl, il, yb);",
            "sumf.s2 += block_q5_0_dot_y_flat(p2, sumy, yl, il, yb);",
            "sumf.s3 += block_q5_0_dot_y_flat(p3, sumy, yl, il, yb);",
        };
        CHECK(in_order(src, rows, &why), "the four row dots changed order or take other planes: %s", why.c_str());
    }
    {
        std::string why;
        const std::vector<std::string> red = {
            "sub_group_reduce_add(sumf.s0), sub_group_reduce_add(sumf.s1),",
            "sub_group_reduce_add(sumf.s2), sub_group_reduce_add(sumf.s3)",
        };
        CHECK(in_order(src, red, &why), "the row reduction tree changed: %s", why.c_str());
    }

    // ---- T-P4: the lookahead: next pass's planes first, dots over this pass's, then rotate ----
    const std::string loop_body = body_of(src, "for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2)");
    CHECK(!loop_body.empty(), "no pass loop");
    CHECK(loop_body.find("int ib_next = ib + N_SIMDWIDTH/2;") != std::string::npos,
          "the loop does not step one pass ahead of its dots");
    CHECK(loop_body.find("ib_next = ib_next < nb ? ib_next : nb - 1;") != std::string::npos,
          "the lookahead index is not clamped to the last pass, the last pass would read past its plane");
    CHECK(count_of(loop_body, "block_q5_0_load_pass(") == 4,
          "the loop loads %d plane sets, expected the four rows of one pass",
          count_of(loop_body, "block_q5_0_load_pass("));
    CHECK(count_of(loop_body, "block_q5_0_dot_y_flat(") == 4,
          "the loop calls %d dots, expected four", count_of(loop_body, "block_q5_0_dot_y_flat("));
    {
        std::string why;
        const std::vector<std::string> order = {
            "int ib_next = ib + N_SIMDWIDTH/2;",
            "block_q5_0_load_pass(",
            "float sumy = 0.0f;",
            "load_y16(yb, &sumy, &yl);",
            "block_q5_0_dot_y_flat(",
            "p0 = n0;",
            "p1 = n1;",
            "p2 = n2;",
            "p3 = n3;",
            "yb += QK5_0 * (N_SIMDWIDTH/2);",
        };
        CHECK(in_order(loop_body, order, &why),
              "the loop's order is not load next, dot this, rotate at: %s", why.c_str());
    }
    CHECK(loop_body.find("&n0") != std::string::npos && loop_body.find("&n3") != std::string::npos,
          "the loop does not load into the next pass's set");
    CHECK(loop_body.find("&p0") == std::string::npos,
          "the loop loads into the set its own dots read, the lookahead is gone");

    // the first pass is loaded before the loop, guarded, so a work item past the last pass
    // reads nothing
    {
        const size_t loop_at = src.find("for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2)");
        const size_t decl_at = src.find("block_q5_0_pass p0, p1, p2, p3;");
        CHECK(decl_at != std::string::npos && decl_at < loop_at, "the pass sets are not declared before the loop");
        const std::string prologue = decl_at == std::string::npos ? std::string()
                                                                 : src.substr(decl_at, loop_at - decl_at);
        std::string why;
        const std::vector<std::string> order = {
            "if (ix < nb) {",
            "block_q5_0_load_pass(",
            "&p0);",
            "&p1);",
            "&p2);",
            "&p3);",
        };
        CHECK(in_order(prologue, order, &why), "the first pass is not loaded before the loop at: %s", why.c_str());
        CHECK(count_of(prologue, "block_q5_0_load_pass(") == 4,
              "the prologue loads %d plane sets, expected the four rows of the first pass",
              count_of(prologue, "block_q5_0_load_pass("));
        CHECK(count_of(prologue, "ib_next") == 0, "the prologue loads the lookahead pass");
    }

    // ---- T-P5: the planes stay in registers ----
    CHECK(src.find("__local") == std::string::npos && src.find(" local ") == std::string::npos,
          "the kernel declares local memory");
    CHECK(count_of(src, "block_q5_0_pass p0, p1, p2, p3;") == 1 &&
          count_of(src, "block_q5_0_pass n0, n1, n2, n3;") == 1,
          "the two pass sets are not the four named rows each (an array would spill to local memory)");

    // ---- T-P6: the y side is untouched: this pass's y, in the same order ----
    const std::string y_body = body_of(src, "inline void load_y16(");
    CHECK(count_of(y_body, "s += yb[") == 16 && y_body.find("*sumy = s;") != std::string::npos, "the y sum changed");
    CHECK(y_body.find("yl->s0 = yb[0];") != std::string::npos &&
          y_body.find("yl->s1 = yb[1]/256.f;") != std::string::npos &&
          y_body.find("yl->s8 = yb[16]/16.f;") != std::string::npos &&
          y_body.find("yl->s9 = yb[17]/4096.f;") != std::string::npos,
          "the y lanes' scaling changed");

    // ---- T-P7: the entry point is still the one the backend launches ----
    CHECK(src.find("kernel void kernel_mul_mv_q5_0_f32_flat(") != std::string::npos,
          "the kernel entry name changed");
    CHECK(count_of(src, "mul_vec_q_n_f32_flat(") == 3,
          "the matvec body is not called once by its entry and once by the merged q/k/v entry");

    if (g_bad == 0) {
        std::printf("q5_0 flat matvec pass prefetch: %d checks OK device-free\n", g_ok);
        return 0;
    }
    std::printf("q5_0 flat matvec pass prefetch: %d of %d checks failed\n", g_bad, g_ok + g_bad);
    return 1;
}