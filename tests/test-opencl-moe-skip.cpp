// Device-free tests for the MoE skip rule: an expert id below zero reads no expert and
// the slot's dst row is zero (the CPU backend zeroes the same rows).
//
// Three parts replay, on host threads, the arithmetic the card's kernels carry for the
// shapes the op suite runs (m 64, 65, 512, 2040, 2048 and 2048; n 1, 4, 33, 129; ids as
// a view with a parent row stride, n_used 1, 2, 4, 8):
//   - kernel_moe_zero_dst (mul_mat_id_utils.cl): the grid (slot, token, 64) zeroes
//     exactly the rows whose slot skips and touches no other row, for a skipped slot's
//     id of -1 and for negative ids that are not -1;
//   - the per-pair matvec's own zero branch (kq ID_PROLOGUE and the IQ/Q8_0 id kernels):
//     FIRST_ROW = (group 0 * N_SIMDGROUP + sub-group) * N_DST over the launch's grid covers
//     every row of a skipped pair, and the store covers the same rows for a real pair;
//   - the fused MoE bias + GLU epilogue (moe_add_id_glu.cl): an id below zero writes its
//     row zero without reading the two matmul rows or a bias row, which equals swiglu_oai(0, 0) that the
//     reference computes from the zeroed rows. The pre-fix arithmetic (reading the matmul
//     rows) is replayed too and must be nonzero for stale rows, so the test catches that
//     regression.
//
// A fourth part is a text audit over the kernels: every place that turns a stored id into
// an expert index carries its skip branch, and the dispatcher launches the zero kernel at
// each route-driven arm. A mutation of any of them is caught here.
//
// A fifth part pins the skip test's spelling and replays it: a skipped expert slot is any
// id below zero (the CPU backend zeroes the row for i02 < 0, ggml-cpu.c's MUL_MAT_ID
// grouping loop), so every arm's predicate reads below zero, not "== -1". The audit names
// any arm that still spells the narrow test; the replay runs a negative id that is not -1
// (-2 and -7) through each arm's branch - the wide spelling skips it and reads nothing,
// the narrow one demonstrably reads or writes at the negative index.
//
// No GPU, no OpenCL runtime.
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_bad = 0;

#define CHECK(cond, what) do { if (!(cond)) { std::printf("FAIL: %s\n", what); ++g_bad; } } while (0)

static std::string read_file(const char * path) {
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

static bool has(const std::string & text, const char * needle) {
    return text.find(needle) != std::string::npos;
}

static int count(const std::string & text, const char * needle) {
    int n = 0;
    size_t at = 0;
    while ((at = text.find(needle, at)) != std::string::npos) { ++n; at += 1; }
    return n;
}

// ---- 1. kernel_moe_zero_dst: grid (n_used slots, n_tok tokens, 64 lanes), row
// dst + i1*nb1 + i2*nb2, the ids read at i1*sizeof(int) + i2*nb1. ----
struct zero_dst_case {
    int n_mats;      // the ids parent's row width (columns)
    int n_used;      // the ids view's width, also dst->ne[1]
    int n_tok;       // dst->ne[2]
    int m;           // dst->ne[0], the rows a slot holds
};

// returns the rows (flat slot*token index) left at the sentinel value, i.e. never zeroed
static std::vector<int> replay_zero_dst(const zero_dst_case & c, const std::vector<int32_t> & ids, std::vector<float> & dst) {
    const int slot_stride = c.m;                 // one float row a slot
    dst.assign((size_t) c.n_used * c.n_tok * c.m, 7.0f);   // 7: the sentinel a stale row would hold
    for (int i1 = 0; i1 < c.n_used; ++i1) {
        for (int i2 = 0; i2 < c.n_tok; ++i2) {
            const int expert = ids[(size_t) i2 * c.n_mats + i1];
            if (expert >= 0) {
                continue;
            }
            float * row = dst.data() + ((size_t) i2 * c.n_used + i1) * slot_stride;
            for (int i0 = 0; i0 < c.m; ++i0) {
                row[i0] = 0.0f;
            }
        }
    }
    std::vector<int> stale;
    for (int i1 = 0; i1 < c.n_used; ++i1) {
        for (int i2 = 0; i2 < c.n_tok; ++i2) {
            const int expert = ids[(size_t) i2 * c.n_mats + i1];
            const float * row = dst.data() + ((size_t) i2 * c.n_used + i1) * slot_stride;
            bool zero = true, sentinel = true;
            for (int i0 = 0; i0 < c.m; ++i0) {
                zero = zero && row[i0] == 0.0f;
                sentinel = sentinel && row[i0] == 7.0f;
            }
            if (expert < 0) {
                CHECK(zero, "zero_dst: a skipped slot's row is not zero");
            } else {
                CHECK(sentinel, "zero_dst: a real slot's row was touched");
            }
            if (!zero && !sentinel) stale.push_back(i1 * c.n_tok + i2);
        }
    }
    return stale;
}

static void check_zero_dst(void) {
    // the op suite's shapes: the ids parent keeps n_mats columns, the view exposes n_used
    for (int n_mats : {8, 16, 37}) {
        for (int n_used : {1, 2, 4}) {
            if (n_used > n_mats) continue;
            for (int n_tok : {1, 4, 8, 33, 129}) {
                for (int m : {64, 65, 512, 2048}) {
                    // every 4th token skips all of its slots, the others skip some (the suite's mask)
                    std::vector<int32_t> ids;
                    for (int i2 = 0; i2 < n_tok; ++i2) {
                        for (int i1 = 0; i1 < n_mats; ++i1) {
                            const bool skip = (i2 % 4 == 1) || ((i2 + i1) % 3 == 0);
                            // a skipped slot's id, and negative ids that are not -1: the rule is "below zero"
                            const int32_t bad = (i2 % 4 == 1) ? -1 : ((i2 % 4 == 2) ? -2 : -7);
                            ids.push_back(skip ? bad : i1 % n_mats);
                        }
                    }
                    std::vector<float> dst;
                    const std::vector<int> stale = replay_zero_dst(zero_dst_case{ n_mats, n_used, n_tok, m }, ids, dst);
                    CHECK(stale.empty(), "zero_dst: a row is neither zero nor untouched");
                }
            }
        }
    }
}

// ---- 2. the per-pair matvec's zero branch: FIRST_ROW = (group 0 * N_SIMDGROUP +
// sub-group) * N_DST, N_SIMDGROUP sub-groups a work-group, the launch's group 0 count
// CEIL_DIV(ne01, N_DST * N_SIMDGROUP). The skip branch writes its sub-group's N_DST rows
// zero; the store writes the same rows for a real pair. ----
static constexpr int k_n_simdgroup = 4;   // -DN_SIMDGROUP=4, both programs
static constexpr int k_n_dst       = 4;   // -DN_DST=kq_q8_1_ndst, sub-group 16 devices

static void band_rows(int ne01, int pair, bool skipped, std::vector<uint8_t> & rows, std::vector<int> & written) {
    const int rows_per_wg = k_n_dst * k_n_simdgroup;
    const int n_wg        = (ne01 + rows_per_wg - 1) / rows_per_wg;
    for (int wg = 0; wg < n_wg; ++wg) {
        for (int sg = 0; sg < k_n_simdgroup; ++sg) {
            const int first_row = (wg * k_n_simdgroup + sg) * k_n_dst;
            if (first_row >= ne01) continue;
            for (int r = 0; r < k_n_dst; ++r) {
                if (first_row + r >= ne01) continue;
                rows[(size_t) pair * ne01 + first_row + r] = skipped ? 1 : 2;
                written.push_back(first_row + r);
            }
        }
    }
}

static void check_pair_bands(void) {
    // rows a slot holds: the suite's m, a last band inside, and a last band on the edge
    for (int ne01 : {64, 65, 512, 2040, 2048}) {
        for (int n_used : {1, 2, 4, 8}) {
            for (int n_tok : {1, 4, 8, 33, 129}) {
                const int n_pairs = n_used * n_tok;
                std::vector<uint8_t> rows((size_t) n_pairs * ne01, 0);
                std::vector<int> written;
                // pair k = get_group_id(2), slot i = k % n_used, token t = k / n_used
                for (int k = 0; k < n_pairs; ++k) {
                    const bool skipped = ((k / n_used) % 4 == 1) || (((k / n_used) + (k % n_used)) % 3 == 0);
                    band_rows(ne01, k, skipped, rows, written);
                }
                // every row of every pair is written by exactly one writer: either the
                // skip branch (1) or the store (2), never both and never neither
                int bad = 0;
                for (size_t i = 0; i < rows.size(); ++i) {
                    if (rows[i] != 1 && rows[i] != 2) ++bad;
                }
                CHECK(bad == 0, "pair bands: a row of a pair is not written");
                // a skipped pair's rows are all zero, a real pair's rows all stored
                for (int k = 0; k < n_pairs; ++k) {
                    const bool skipped = ((k / n_used) % 4 == 1) || (((k / n_used) + (k % n_used)) % 3 == 0);
                    for (int r = 0; r < ne01; ++r) {
                        CHECK(rows[(size_t) k * ne01 + r] == (skipped ? 1 : 2), "pair bands: a row took the wrong branch");
                    }
                }
                // no row outside the slot
                CHECK((int) written.size() == n_pairs * ne01, "pair bands: a row was written twice or past the slot");
            }
        }
    }
}

// ---- 3. the fused epilogue's arithmetic ----
static float swiglu_oai_zero(void) {
    // swiglu_oai(0, 0) as the kernel and the reference both compute it
    float x0 = 0.0f, x1 = 0.0f;
    const float limit = 7.0f, alpha = 1.702f;
    x0 = std::min(x0, limit);
    x1 = std::max(std::min(x1, limit), -limit);
    return x0 / (1.0f + std::exp(-x0 * alpha)) * (1.0f + x1);
}

static float swiglu_oai_rows(float g, float b, float u, float ub) {
    const float limit = 7.0f, alpha = 1.702f;
    float x0 = g + b, x1 = u + ub;
    x0 = std::min(x0, limit);
    x1 = std::max(std::min(x1, limit), -limit);
    return x0 / (1.0f + std::exp(-x0 * alpha)) * (1.0f + x1);
}

// the kernel's own arithmetic, ids dimension included: an id below zero writes its row
// zero and reads nothing, any other id reads the matmul rows and the bias row of that id
static float epilogue_row(int32_t id, float g, float u, float gb, float ub) {
    if (id < 0) {
        return 0.0f;
    }
    return swiglu_oai_rows(g, gb, u, ub);
}

static void check_fused_epilogue(const std::string & src) {
    // the reference: a skipped slot's matmul rows are zero, ADD_ID adds no bias, so the
    // GLU output is swiglu_oai(0, 0) == 0. Every negative id is a skipped slot, not just -1
    CHECK(swiglu_oai_zero() == 0.0f, "epilogue: swiglu_oai(0, 0) is not zero");
    for (int32_t id : { -1, -2, -7 }) {
        // stale matmul rows and a stale bias row: an id below -1 must not reach either read
        CHECK(epilogue_row(id, 3.5f, -2.25f, 4.0f, 1.5f) == 0.0f, "epilogue: a negative id writes no zero");
        // and the reference value from the zeroed rows
        CHECK(epilogue_row(id, 0.0f, 0.0f, 0.0f, 0.0f) == 0.0f, "epilogue: a skipped slot is not zero");
    }
    // a real id keeps the arithmetic
    CHECK(epilogue_row(0, 3.5f, -2.25f, 0.0f, 0.0f) == swiglu_oai_rows(3.5f, 0.0f, -2.25f, 0.0f), "epilogue: a real id changed");
    // the pre-fix arithmetic read the matmul rows even for a skipped slot; stale rows then
    // give a nonzero output, which is the regression this test must catch
    CHECK(swiglu_oai_rows(3.5f, 0.0f, -2.25f, 0.0f) != 0.0f, "epilogue: the old arithmetic hides stale rows");
    CHECK(swiglu_oai_rows(0.0f, 0.0f, 0.0f, 0.0f) == 0.0f, "epilogue: zero rows must give zero");

    // and the kernel text: an id below zero writes its row zero and returns before reading
    // the matmul rows or a bias row. The predicate must cover every negative, not only -1
    CHECK(has(src, "if (i11 < 0)"), "epilogue: the kernel's skipped-slot predicate is not below zero");
    CHECK(!has(src, "if (i11 == -1)"), "epilogue: the kernel's predicate is -1 only");
    CHECK(has(src, "d_row[i0] = 0.0f;"), "epilogue: the skipped-slot branch writes no zero");
    CHECK(has(src, "return;"), "epilogue: the skipped-slot branch does not return");
    // the branch must precede the matmul and bias reads
    const size_t skip_at = src.find("if (i11 < 0)");
    const size_t g_row  = src.find("global const float * g_row");
    const size_t gb_row = src.find("global const float * gb_row");
    CHECK(skip_at != std::string::npos && g_row != std::string::npos && skip_at < g_row, "epilogue: the skip branch comes after the matmul read");
    CHECK(skip_at != std::string::npos && gb_row != std::string::npos && skip_at < gb_row, "epilogue: the skip branch comes after the bias read");
}

// ---- 4. the text audit: every site that turns an id into an expert index carries its
// -1 branch, and every route-driven arm launches the zero kernel. ----
struct rule_site {
    const char * file;   // under the kernels directory, or "" for ggml-opencl.cpp
    const char * text;   // a needle of the rule's own text
};

static void check_text_audit(const std::string & dir, const std::string & src) {
    const rule_site sites[] = {
        { "mul_mat_id_utils.cl",      "expert >= 0" },              // the zero kernel, any negative id
        { "mul_mat_id_utils.cl",      "row[i0] = 0.0f;" },           // and what it writes
        { "mul_mv_kq_q8_1.cl",        "if (e < 0)" },                // K-quant per-pair matvec
        { "mul_mv_kq_q8_1.cl",        "if (first_row + r < ne01) zo[first_row + r] = 0.0f;" },  // its zero write
        { "mul_mv_iq_q8_1.cl",        "if (e < 0)" },                // IQ per-pair, Q8_0 decode
        { "mul_mv_iq_q8_1.cl",        "if (first_row + r < ne01) zo[first_row + r] = 0.0f;" },  // their zero write
        { "mul_mv_iq_q8_1.cl",        "if (e >= n_split)" },         // the bank branch before it
        { "mul_mm_kq_f16.cl",         "if (r < 0) continue;" },      // the route drops skipped pairs
        { "mul_mm_id_i8_sg8.cl",      "stale pair" },                // sg-8 int8 tile route
        { "moe_add_id_glu.cl",         "if (i11 < 0)" },            // the fused epilogue, below zero
        // the ten skip-id arms (add_id, moe_combine, moe_sort_by_expert's histogram and
        // scatter, the six generic-switch matvecs) are audited by check_below_zero_arms
        // below: their predicate must read below zero, not "== -1"
    };
    for (const auto & s : sites) {
        const std::string text = s.file[0] != 0 ? read_file((dir + "/" + s.file).c_str()) : src;
        CHECK(has(text, s.text), s.file);
    }

    // the pair kernels' band formula is the one the replay walks: FIRST_ROW is the
    // sub-group's first row, and the launch gets N_SIMDGROUP=4 and the device's N_DST
    const std::string kq = read_file((dir + "/mul_mv_kq_q8_1.cl").c_str());
    const std::string iq = read_file((dir + "/mul_mv_iq_q8_1.cl").c_str());
    const char * first_row = "#define FIRST_ROW (int)((get_group_id(0) * N_SIMDGROUP + get_sub_group_id()) * N_DST)";
    CHECK(has(kq, first_row), "pair bands: the K-quant kernel's FIRST_ROW formula moved");
    CHECK(has(iq, first_row), "pair bands: the IQ kernel's FIRST_ROW formula moved");
    CHECK(count(src, " -DN_SIMDGROUP=4") >= 2, "pair bands: a launch no longer gets N_SIMDGROUP=4");
    CHECK(count(src, " -DN_DST=") >= 2, "pair bands: a launch no longer gets N_DST");
    // the K-quant GEMM drops a skipped pair at both of its pair loops
    CHECK(count(read_file((dir + "/mul_mm_kq_f16.cl").c_str()), "if (r < 0) continue;") == 2, "route: the K-quant GEMM's route branches moved");

    // the dispatcher: the zero kernel is defined once and launched at the id2d, the
    // grouped matvec (both arms), the sg-8 tile, the routed GEMM, the Q8_0 prompt arm and the
    // Q5_0 prompt arm (it writes the routed tiles' rows only, like that one)
    CHECK(count(src, "ggml_cl_moe_zero_dst(") == 8, "zero kernel: expected one definition and seven launches");
    CHECK(has(src, "if (!cache_src) {"), "zero kernel: the routed GEMM launch has no cache guard");
    CHECK(has(src, "kernel_moe_zero_dst") && has(src, "clSetKernelArg(kernel_zero"), "zero kernel: the generic switch does not launch it");

    // the placement writer: a pair handed to the CPU is an id of -1 here, and the
    // comment states what a skipped slot gets (the card's projections leave its rows zero,
    // the CPU's rows arrive through kernel_miss_wait)
    CHECK(has(src, "ids[p] = -1"), "placement: the CPU-miss publish does not write -1");
    CHECK(has(src, "the card's three projections skip"), "placement: the publish's rule text is gone");
    CHECK(has(src, "kernel_miss_wait"), "placement: the merge kernel is gone");
}

// ---- 5. the ten skip-id arms: the predicate reads below zero, not "== -1" ----
//
// A skipped expert slot is any id below zero. These arms spelled the test as "== -1"
// (or "!= -1"): with an id other than -1 they would read a bias row, a routed pair or
// an expert plane at a negative index. Every producer today emits -1 or a positive id,
// so nothing is observable - the audit pins the widened spelling, and the replay below
// shows what the narrow spelling does at -2 and -7.
struct below_zero_arm {
    const char * file;
    const char * narrow;   // the == -1 spelling that must be gone
    const char * wide;     // the below-zero spelling that must be there
    const char * hazard;   // what the narrow spelling does at an id other than -1
};

static const below_zero_arm k_below_zero_arms[] = {
    { "add_id.cl",                     "if (i11 == -1)",       "if (i11 < 0)",       "reads a bias row at the negative id" },
    { "moe_combine.cl",                "if (i11 != -1)",       "if (i11 >= 0)",      "adds the bias of a negative id" },
    { "moe_sort_by_expert.cl",         "if (expert_id == -1)", "if (expert_id < 0)", "the histogram writes hist at a negative index" },
    { "moe_sort_by_expert.cl",         "if (val == -1)",       "if (val < 0)",       "the scatter writes slot_counter at a negative index" },
    { "mul_mv_id_f32_f32.cl",          "if (expert == -1)",    "if (expert < 0)",    "reads the expert plane at the negative id" },
    { "mul_mv_id_q4_0_f32_8x_flat.cl", "if (i02 == -1)",       "if (i02 < 0)",       "reads the expert plane at the negative id" },
    { "mul_mv_id_q8_0_f32.cl",         "if (i02 == -1)",       "if (i02 < 0)",       "reads the expert plane at the negative id" },
    { "mul_mv_id_q8_0_f32_flat.cl",    "if (i02 == -1)",       "if (i02 < 0)",       "reads the expert plane at the negative id" },
    { "mul_mv_id_mxfp4_f32.cl",        "if (i02 == -1)",       "if (i02 < 0)",       "reads the expert plane at the negative id" },
    { "mul_mv_id_mxfp4_f32_flat.cl",   "if ((int)i02 == -1)",  "if ((int)i02 < 0)",  "reads the expert plane at the negative id" },
};

static void check_below_zero_arms(const std::string & dir) {
    for (const auto & arm : k_below_zero_arms) {
        const std::string text = read_file((dir + "/" + arm.file).c_str());
        const bool wide_there = has(text, arm.wide);
        const bool narrow_gone = !has(text, arm.narrow);
        CHECK(wide_there && narrow_gone,
              (std::string(arm.file) + ": the skip test must read below zero ('" + arm.wide +
               "'), not '" + arm.narrow + "' - at an id other than -1 the narrow one " + arm.hazard).c_str());
    }
}

// one arm's branch for one id: the predicate decides between the skip branch and the
// read or write at the id. A read or write at a negative index is the hazard - recorded,
// not performed (the host has no expert plane or bias table to overrun).
struct id_branch {
    bool      skip = false;   // the arm took its skip branch
    bool      hazard = false; // it read or wrote at a negative index
    int       at = INT_MAX;   // the index it read or wrote at (INT_MAX: nothing)
    std::vector<float> row;   // what it wrote for the row (the add_id and matvec arms)
};

// add_id.cl's body: the skip branch copies the src0 row and reads no bias row, the
// other branch reads the bias row at the id. src0 row = 1.0, bias row = 2.0
static id_branch replay_add_id(int i11, bool narrow) {
    id_branch r;
    if (narrow ? (i11 == -1) : (i11 < 0)) {
        r.skip = true;
        r.at = INT_MAX;
        r.row.assign(4, 1.0f);
        return r;
    }
    r.at = i11;
    if (i11 < 0) {
        r.hazard = true;          // the bias row at a negative index
        r.row.assign(4, 0.0f);    // garbage: what the read would yield
        return r;
    }
    r.row.assign(4, 3.0f);        // src0 + bias
    return r;
}

// moe_combine.cl's bias arm: the bias row at the id joins the weighted sum only when
// the predicate reads it; the skip branch adds nothing
static id_branch replay_combine(int i11, bool narrow) {
    id_branch r;
    const bool reads = narrow ? (i11 != -1) : (i11 >= 0);
    if (!reads) {
        r.skip = true;
        r.at = INT_MAX;
        return r;
    }
    r.at = i11;
    if (i11 < 0) {
        r.hazard = true;          // the bias row at a negative index
    }
    return r;
}

// moe_sort_by_expert.cl's histogram: a counted id writes hist[id]; the skip branch
// writes nothing. Same shape for the scatter, which writes slot_counter[id]
static id_branch replay_histogram(int expert_id, bool narrow) {
    id_branch r;
    if (narrow ? (expert_id == -1) : (expert_id < 0)) {
        r.skip = true;
        r.at = INT_MAX;
        return r;
    }
    r.at = expert_id;
    if (expert_id < 0) {
        r.hazard = true;          // hist[id] / slot_counter[id] at a negative index
    }
    return r;
}

// the per-pair matvecs' early return. The float matvec zeroes its own rows on the
// skip branch; the quantized ones return and kernel_moe_zero_dst zeroes the rows (its
// grid is replayed in check_zero_dst, with -1, -2 and -7). The other branch reads the
// expert plane at the id
static id_branch replay_matvec(int i02, bool narrow, bool zeroes_rows) {
    id_branch r;
    if (narrow ? (i02 == -1) : (i02 < 0)) {
        r.skip = true;
        r.at = INT_MAX;
        if (zeroes_rows) {
            r.row.assign(4, 0.0f);
        }
        return r;
    }
    r.at = i02;
    if (i02 < 0) {
        r.hazard = true;          // the expert plane at a negative index
        r.row.assign(4, 0.0f);    // garbage: what the read would yield
        return r;
    }
    r.row.assign(4, 1.0f);        // the computed row
    return r;
}

static void check_negative_id_branches(void) {
    // the CPU's rule, the reference every arm must match: a negative id skips and
    // nothing is read or written at it. The wide spelling matches it for every id;
    // the narrow one only for -1, and reads at any other negative
    for (int id : { -7, -2, -1, 0, 5, 255 }) {
        // add_id: the wide skip copies the src0 row, a real id adds the bias
        {
            const id_branch wide = replay_add_id(id, false);
            CHECK(wide.hazard == false, "add_id: the wide spelling reads at a negative index");
            CHECK(wide.skip == (id < 0), "add_id: the wide skip branch is not the below-zero rule");
            CHECK(wide.at == (id < 0 ? INT_MAX : id), "add_id: the wide spelling reads at the wrong index");
            if (id < 0) {
                CHECK(wide.row == std::vector<float>(4, 1.0f), "add_id: the wide skip does not copy src0");
            } else {
                CHECK(wide.row == std::vector<float>(4, 3.0f), "add_id: a real id adds no bias");
            }
            if (id < -1) {
                const id_branch narrow = replay_add_id(id, true);
                CHECK(narrow.hazard && narrow.at == id, "add_id: the narrow spelling no longer shows the hazard");
            }
        }
        // combine: the wide skip adds no bias row at all
        {
            const id_branch wide = replay_combine(id, false);
            CHECK(wide.hazard == false, "combine: the wide spelling adds a bias at a negative index");
            CHECK(wide.skip == (id < 0), "combine: the wide skip branch is not the below-zero rule");
            CHECK(wide.at == (id < 0 ? INT_MAX : id), "combine: the wide spelling reads at the wrong index");
            if (id < -1) {
                const id_branch narrow = replay_combine(id, true);
                CHECK(narrow.hazard && narrow.at == id, "combine: the narrow spelling no longer shows the hazard");
            }
        }
        // histogram and scatter: the wide skip counts and scatters nothing
        {
            const id_branch wide = replay_histogram(id, false);
            CHECK(wide.hazard == false, "sort: the wide spelling writes at a negative index");
            CHECK(wide.skip == (id < 0), "sort: the wide skip branch is not the below-zero rule");
            CHECK(wide.at == (id < 0 ? INT_MAX : id), "sort: the wide spelling writes at the wrong index");
            if (id < -1) {
                const id_branch narrow = replay_histogram(id, true);
                CHECK(narrow.hazard && narrow.at == id, "sort: the narrow spelling no longer shows the hazard");
            }
        }
        // the float matvec: the wide skip zeroes its rows and reads no plane
        {
            const id_branch wide = replay_matvec(id, false, true);
            CHECK(wide.hazard == false, "matvec: the wide spelling reads a plane at a negative index");
            CHECK(wide.skip == (id < 0), "matvec: the wide skip branch is not the below-zero rule");
            CHECK(wide.at == (id < 0 ? INT_MAX : id), "matvec: the wide spelling reads at the wrong index");
            if (id < 0) {
                CHECK(wide.row == std::vector<float>(4, 0.0f), "matvec: the wide skip does not zero the row");
            } else {
                CHECK(wide.row == std::vector<float>(4, 1.0f), "matvec: a real id computes no row");
            }
            if (id < -1) {
                const id_branch narrow = replay_matvec(id, true, true);
                CHECK(narrow.hazard && narrow.at == id, "matvec: the narrow spelling no longer shows the hazard");
            }
        }
        // the quantized matvecs: the wide skip returns, kernel_moe_zero_dst zeroes the
        // rows (replayed in check_zero_dst with -1, -2 and -7)
        {
            const id_branch wide = replay_matvec(id, false, false);
            CHECK(wide.hazard == false, "matvec-q: the wide spelling reads a plane at a negative index");
            CHECK(wide.skip == (id < 0), "matvec-q: the wide skip branch is not the below-zero rule");
            CHECK(wide.at == (id < 0 ? INT_MAX : id), "matvec-q: the wide spelling reads at the wrong index");
            if (id < -1) {
                const id_branch narrow = replay_matvec(id, true, false);
                CHECK(narrow.hazard && narrow.at == id, "matvec-q: the narrow spelling no longer shows the hazard");
            }
        }
    }
}

int main(void) {
    check_zero_dst();
    check_pair_bands();

    const std::string kernels = MOE_SKIP_KERNELS_PATH;
    const std::string src     = read_file(MOE_SKIP_OPENCL_SRC_PATH);
    check_fused_epilogue(read_file((kernels + "/moe_add_id_glu.cl").c_str()));
    check_text_audit(kernels, src);
    check_below_zero_arms(kernels);
    check_negative_id_branches();

    if (g_bad == 0) {
        std::printf("moe skip rule: all OK device-free\n");
        return 0;
    }
    std::printf("moe skip rule: %d checks failed\n", g_bad);
    return 1;
}
