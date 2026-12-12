// 0362: Inkling 2 Mini's conv state store as one op, GGML_OP_CONV_STATE_STORE (C5), device-free.
// At a verify or decode step (a ubatch of T < n_rs_seq + n_cols tokens a sequence) every conv site of a layer writes
// its rollback windows with its own CONCAT, slot-order chain (ARANGE, SCALE, CPY) and SET_ROWS
// (llama-graph.cpp, build_conv_state_store): 5 launches a site, 960 a served graph. The op writes the windows of the
// layer's four sites (mode 1) or of one site (mode site) from the history and the sites' inputs where they lie, 32-bit
// words copied. This file holds what a CPU can check without a model:
//
// T6-R  the pure rule ggml_conv_state_store_refuse, which the model and the OpenCL backend call (a PATH test of the
//       rule). The served rows are built with the shapes and strides the served graph's export recorded (the state
//       row of 3 x 6,656 floats, 79,872 bytes a cell; the history [3, 6656, S] / [4, 12, 79872]; the K and V inputs
//       [1024, T] / [4, 4096], the attention-post and FFN-post inputs [2304, T] / [4, 9216]) and each asserts first
//       that the built tensors have exactly those, then that the rule accepts them. More rows are accepted by design
//       (two sequences, n_rs_seq 0, two cells a plane, an input at a row step, an odd split of two and three
//       sources). Then one row a refusal term in the rule's order, each violating that term alone, so dropping the
//       term (the GGML_CONV_STORE_RED arms 5-14) reds exactly its row.
// T6-W  the switch GGML_OPENCL_CONV_STORE and its mode word `site` through patch 0274's helper (a PATH test: the
//       readers hand ggml_conv_store_mode the text of ggml_inkling_switch_env, which is getenv plus
//       ggml_inkling_switch_value): the bool words in any letter case (1: one op a layer), `site` in any letter case
//       (2: one op a site), unset off, any other text no value.
// T6-S  the model's, the OpenCL backend's and the kernel's text (TEXT only: it proves the code names the switch, the
//       capability, the boundary, the rule, the refusals and the fallback, not that a launch happens or a bit is
//       right), and that the shared store functions and the card-proven kernels keep their bytes:
//       build_conv_state_store and llm_graph_conv_store_src (0296's text), ssm_conv.cl, dyn_conv.cl, conv_direct.cl,
//       set_rows.cl and cpy.cl.
// T6-P  controls, green at run A: the op after DYN_CONV and before the upstream tail (109 ops), its name and symbol,
//       the constructor in
//       the layer form and the site form.
//
// Not here: the state bytes the op writes against the ones build_conv_state_store writes from the same inputs
// (test-llama-archs --conv-store-bytes-cell, the model's real path), the grouping (--conv-store-group-cell), the
// rollback (--rs-rollback), the kernel's bits (test-backend-ops' CONV_STORE_TWIN on the card, memcmp against a
// SET_ROWS-built store), the ISA, and any speed.
//
// Run A (the tree without the rule, the mode and the implementation: the rule answers "stub", the mode reads every
// text as 0, and no model, backend or kernel text of the op exists): 99 checks, 69 failed - T6-R 28 of 28, T6-W 9 of
// 26 (the six on words and the three spellings of site), T6-S 31 of 41 (all but the two absent getenvs of the switch,
// convolve()'s two store calls and its one small source, and six of the seven byte pins), T6-P 1 of 4.
// No getenv and no setenv in this file. No device.
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_bad    = 0;

// every check counts; a failure prints exactly one line
#define CHECK(cond, what) do { ++g_checks; if (!(cond)) { std::printf("FAIL: conv-store %s\n", what); ++g_bad; } } while (0)

// ---------------------------------------------------------------- the served graph's tensors

// a layer's state row: the K, V, attention-post and FFN-post sites' conv histories, 3 columns a channel
static const int64_t k_n_cols = 3;
static const int64_t k_C_all  = 6656;
static const int64_t k_C[4]   = { 1024, 1024, 2304, 2304 };
static const int64_t k_off[4] = { 0, 1024, 2048, 4352 };
static const char * const k_site_name[4] = { "K", "V", "attention-post", "FFN-post" };

static ggml_context * new_ctx() {
    ggml_init_params params = { 16*1024*1024, nullptr, true };
    return ggml_init(params);
}

// the recurrent state of a layer as llama_memory_recurrent allocates it: [n_embd_r, cells x planes], plane k of cell
// i in row k*cells + i
static ggml_tensor * new_state(ggml_context * ctx, int64_t cells, int64_t K) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_n_cols*k_C_all, cells*K);
}

// build_conv_state_store's slot view of the channels [off, off + C) of the cells head .. head + S - 1:
// [n_cols, K, C, S], a plane's step cells rows, a channel's n_cols floats, a cell's one row
static ggml_tensor * slots_view(ggml_context * ctx, ggml_tensor * s, int64_t cells, int64_t K, int64_t off, int64_t C,
                                int64_t S, int64_t head) {
    const size_t row = s->nb[1];
    return ggml_view_4d(ctx, s, k_n_cols, K, C, S, (size_t) cells*row, ggml_row_size(s->type, k_n_cols), row,
                        (size_t) head*row + (size_t) off*k_n_cols*ggml_element_size(s));
}

// the history as build_layer() takes it: the gathered rows of the ubatch's sequences, reshaped [3, 6656, S]
static ggml_tensor * new_history(ggml_context * ctx, int64_t S) {
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_n_cols*k_C_all, S);
    return ggml_reshape_3d(ctx, rows, k_n_cols, k_C_all, S);
}

// a site's view of the history, as convolve() takes it
static ggml_tensor * past_view(ggml_context * ctx, ggml_tensor * history, int64_t off, int64_t C) {
    return ggml_view_3d(ctx, history, k_n_cols, C, history->ne[2], history->nb[1], history->nb[2],
                        (size_t) off*history->nb[1]);
}

static bool same(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2, int64_t n3, uint64_t b0, uint64_t b1,
                 uint64_t b2, uint64_t b3) {
    return t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == n3 && t->nb[0] == b0 && t->nb[1] == b1 &&
           t->nb[2] == b2 && t->nb[3] == b3;
}

// ---------------------------------------------------------------- T6-R: the rule

struct store_args {
    ggml_tensor *              slots = nullptr;
    ggml_tensor *              past  = nullptr;
    std::vector<ggml_tensor *> srcs;
    int                        kw    = 0;
};

static const char * refuse(const store_args & a) {
    return ggml_conv_state_store_refuse(a.slots, a.past, a.srcs.empty() ? nullptr : a.srcs.data(),
                                        (int) a.srcs.size(), a.kw);
}

// the layer form of the served graph at T tokens and S sequences: the whole row, the four inputs
static store_args layer_form(ggml_context * ctx, int64_t T, int64_t S, int64_t K, int64_t cells) {
    store_args a;
    ggml_tensor * s = new_state(ctx, cells, K);
    a.slots = slots_view(ctx, s, cells, K, 0, k_C_all, S, 0);
    a.past  = new_history(ctx, S);
    for (int i = 0; i < 4; ++i) {
        a.srcs.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_C[i], T*S));
    }
    a.kw = (int) (T < K ? T : K);
    return a;
}

static void check_accept(const char * row, const store_args & a) {
    const char * why = refuse(a);
    char what[320];
    std::snprintf(what, sizeof what, "T6-R %s: expected accepted, got %s", row, why != nullptr ? why : "accepted");
    CHECK(why == nullptr, what);
}

static void test_rule_served() {
    ggml_context * ctx = new_ctx();
    // the verify steps of 4, 3, 2 and 1 rows the server ran (dspark 3: n_rs_seq 3, K 4) and the last row count below
    // the boundary n_rs_seq + n_cols = 6
    for (int64_t T = 1; T <= 5; ++T) {
        const store_args a = layer_form(ctx, T, 1, 4, 1);
        bool shapes = same(a.slots, 3, 4, 6656, 1, 4, 79872, 12, 79872) && same(a.past, 3, 6656, 1, 1, 4, 12, 79872, 79872);
        for (int i = 0; i < 4; ++i) {
            const uint64_t row = (uint64_t) k_C[i]*4;
            shapes = shapes && same(a.srcs[i], k_C[i], T, 1, 1, 4, row, row*T, row*T);
        }
        const char * why = shapes ? refuse(a) : "not the served shapes";
        char what[320];
        std::snprintf(what, sizeof what, "T6-R served layer form T %lld: expected the served shapes and strides and "
                      "accepted, got %s", (long long) T, why != nullptr ? why : "accepted");
        CHECK(why == nullptr, what);
    }
    // mode site at T 4: each site its channel views of the state row and of the history
    for (int i = 0; i < 4; ++i) {
        store_args a;
        ggml_tensor * s = new_state(ctx, 1, 4);
        ggml_tensor * h = new_history(ctx, 1);
        a.slots = slots_view(ctx, s, 1, 4, k_off[i], k_C[i], 1, 0);
        a.past  = past_view(ctx, h, k_off[i], k_C[i]);
        a.srcs.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_C[i], 4));
        a.kw = 4;
        const uint64_t row = (uint64_t) k_C[i]*4;
        const bool shapes = same(a.slots, 3, 4, k_C[i], 1, 4, 79872, 12, 79872) &&
                            same(a.past, 3, k_C[i], 1, 1, 4, 12, 79872, 79872) &&
                            same(a.srcs[0], k_C[i], 4, 1, 1, 4, row, row*4, row*4);
        const char * why = shapes ? refuse(a) : "not the served shapes";
        char what[320];
        std::snprintf(what, sizeof what, "T6-R served site form, the %s site at T 4: expected the served shapes and "
                      "strides and accepted, got %s", k_site_name[i], why != nullptr ? why : "accepted");
        CHECK(why == nullptr, what);
    }
    ggml_free(ctx);
}

static void test_rule_accepts() {
    ggml_context * ctx = new_ctx();
    check_accept("two sequences (T 4, S 2, two cells)", layer_form(ctx, 4, 2, 4, 2));
    check_accept("n_rs_seq 0 (K 1, kw 1) at T 1", layer_form(ctx, 1, 1, 1, 1));
    check_accept("n_rs_seq 0 (K 1, kw 1) at T 2", layer_form(ctx, 2, 1, 1, 1));
    check_accept("n_rs_seq 7 (K 8) at T 9", layer_form(ctx, 9, 1, 8, 1));
    check_accept("two cells a plane, the second cell (T 4)", [&] {
        store_args a = layer_form(ctx, 4, 1, 4, 2);
        a.slots = slots_view(ctx, a.slots->view_src, 2, 4, 0, k_C_all, 1, 1);
        return a;
    }());
    check_accept("an input at a row step (the K input a view of a wider row)", [&] {
        store_args a = layer_form(ctx, 4, 1, 4, 1);
        ggml_tensor * wide = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1100, 4);
        a.srcs[0] = ggml_view_2d(ctx, wide, 1024, 4, wide->nb[1], 0);
        return a;
    }());
    check_accept("an odd split of two sources (96 + 160 channels, T 3)", [&] {
        store_args a;
        ggml_tensor * s = new_state(ctx, 1, 4);
        ggml_tensor * h = new_history(ctx, 1);
        a.slots = slots_view(ctx, s, 1, 4, 0, 256, 1, 0);
        a.past  = past_view(ctx, h, 0, 256);
        a.srcs  = { ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 96, 3), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 3) };
        a.kw    = 3;
        return a;
    }());
    check_accept("an odd split of three sources (64 + 32 + 160 channels, T 5, S 2)", [&] {
        store_args a;
        ggml_tensor * s = new_state(ctx, 2, 4);
        ggml_tensor * h = new_history(ctx, 2);
        a.slots = slots_view(ctx, s, 2, 4, 0, 256, 2, 0);
        a.past  = past_view(ctx, h, 0, 256);
        a.srcs  = { ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 10), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 10),
                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 160, 10) };
        a.kw    = 4;
        return a;
    }());
    ggml_free(ctx);
}

static void check_refuse(const char * row, const store_args & a, const char * want) {
    const char * why = refuse(a);
    char what[320];
    std::snprintf(what, sizeof what, "T6-R refusal %s: expected %s, got %s", row, want, why != nullptr ? why : "accepted");
    CHECK(why != nullptr && std::strcmp(why, want) == 0, what);
}

// one row a term, in the rule's order, each on the served layer form at T 4 and each violating that term alone
static void test_rule_refusals() {
    ggml_context * ctx = new_ctx();
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1); a.past = nullptr;
        check_refuse("missing (no history)", a, "missing");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1); a.srcs[2] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2304, 4);
        check_refuse("type (an i32 attention-post input: 4-byte elements, so no other term sees it)", a, "type");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1);
        a.srcs = { a.srcs[0], a.srcs[1], a.srcs[2], ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 4),
                   ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 4) };
        check_refuse("n_src (five sources, 1024 + 1024 + 2304 + 1152 + 1152 channels)", a, "shape");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1);
        ggml_tensor * s = new_state(ctx, 1, 4);
        a.slots = ggml_view_4d(ctx, s, 2, 4, k_C_all, 1, s->nb[1], 2*sizeof(float), s->nb[1], 0);
        check_refuse("n_cols (slots of 2 columns for a history of 3)", a, "shape");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1); a.srcs[3] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        check_refuse("channels (the inputs sum to 6400 for 6656)", a, "shape");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 2);
        a.slots = slots_view(ctx, a.slots->view_src, 2, 4, 0, k_C_all, 2, 0);
        check_refuse("seqs (slots of two cells for a history of one sequence)", a, "shape");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1); a.srcs[3] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, 3);
        check_refuse("tokens (the FFN-post input of 3 tokens for 4)", a, "shape");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1); a.kw = 5;
        check_refuse("kw (5 windows at T 4, K 4)", a, "shape");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1);
        ggml_tensor * wide = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, k_C_all, 1);
        a.past = ggml_view_3d(ctx, wide, 3, k_C_all, 1, wide->nb[1], wide->nb[2], 0);
        check_refuse("layout of the history (a channel step of 4 floats)", a, "layout");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1);
        a.srcs[1] = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1024));
        check_refuse("layout of an input (the V input a transposed view)", a, "layout");
    }
    {
        store_args a = layer_form(ctx, 4, 1, 4, 1);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4*k_C_all, 4);
        a.slots = ggml_view_4d(ctx, s, 3, 4, k_C_all, 1, s->nb[1], 4*sizeof(float), s->nb[1], 0);
        check_refuse("layout of the slots (a channel step of 4 floats)", a, "layout");
    }
    ggml_free(ctx);
}

// ---------------------------------------------------------------- T6-W: the switch and its mode word

static void test_switch() {
    struct row {
        const char * text;
        int          want;
        bool         want_unk;
    };
    // the bool words in any letter case (1: one op a layer); `site` in any letter case (2: one op a site); unset is
    // off; every other text is no value (a mode word of another switch included) and reads the unset value, off
    static const row k_rows[] = {
        { nullptr, 0, false },
        { "1", 1, false }, { "on", 1, false }, { "true", 1, false }, { "yes", 1, false },
        { "ON", 1, false }, { "Yes", 1, false },
        { "0", 0, false }, { "off", 0, false }, { "false", 0, false }, { "no", 0, false },
        { "OFF", 0, false },
        { "site", 2, false }, { "SITE", 2, false }, { "Site", 2, false },
        { "", 0, true }, { "2", 0, true }, { "direct", 0, true }, { "tail", 0, true },
        { "layer", 0, true }, { " 1", 0, true }, { "sites", 0, true }, { "site ", 0, true },
        { "site-all", 0, true }, { "nofold", 0, true },
    };
    for (const row & r : k_rows) {
        bool unknown = false;
        const char * canon = ggml_inkling_switch_value(GGML_INKLING_SWITCH_CONV_STORE, r.text, &unknown);
        const int mode = ggml_conv_store_mode(canon);
        char what[320];
        std::snprintf(what, sizeof what,
                      "T6-W CONV_STORE text=%s: expected mode %d unknown %s, got canonical %s mode %d unknown %s",
                      r.text != nullptr ? r.text : "(unset)", r.want, r.want_unk ? "true" : "false",
                      canon != nullptr ? canon : "(null)", mode, unknown ? "true" : "false");
        CHECK(mode == r.want && unknown == r.want_unk, what);
    }
    const char * name = ggml_inkling_switch_name(GGML_INKLING_SWITCH_CONV_STORE);
    char what[256];
    std::snprintf(what, sizeof what, "T6-W the seventh slot's name: expected GGML_OPENCL_CONV_STORE, got %s",
                  name != nullptr ? name : "(null)");
    CHECK(name != nullptr && std::strcmp(name, "GGML_OPENCL_CONV_STORE") == 0, what);
}

// ---------------------------------------------------------------- T6-S: the text

static bool read_file(const char * path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

static int count_sub(const std::string & src, const char * sub) {
    int n = 0;
    const size_t len = std::strlen(sub);
    for (size_t pos = src.find(sub); pos != std::string::npos; pos = src.find(sub, pos + len)) {
        ++n;
    }
    return n;
}

// one check: `sub` occurs exactly `want` times in the file (a file that cannot be read fails the check)
static void check_count(const char * tag, const char * file_name, bool ok, const std::string & text, const char * sub,
                        int want) {
    const int n = ok ? count_sub(text, sub) : -1;
    char what[512];
    if (!ok) {
        std::snprintf(what, sizeof what, "T6-S %s: %s cannot be read (expected %d of %s)", tag, file_name, want, sub);
    } else {
        std::snprintf(what, sizeof what, "T6-S %s: %s occurs %d times in %s, expected %d", tag, sub, n, file_name,
                      want);
    }
    CHECK(ok && n == want, what);
}

static uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

// one check: a text (a whole file, or a function's text) keeps its bytes
static void check_bytes(const char * tag, const char * what_text, bool ok, const std::string & text, size_t want_size,
                        uint64_t want_hash) {
    const uint64_t h = ok ? fnv1a64(text) : 0;
    char what[320];
    std::snprintf(what, sizeof what, "T6-S %s: %s is %zu bytes, FNV-1a 64 %016llx; expected %zu bytes, %016llx", tag,
                  what_text, ok ? text.size() : (size_t) 0, (unsigned long long) h, want_size,
                  (unsigned long long) want_hash);
    CHECK(ok && text.size() == want_size && h == want_hash, what);
}

// a function's text: from the first line that starts with `head` to the first line that is a lone closing brace
static bool function_text(const std::string & src, const char * head, std::string & out) {
    const size_t beg = src.find(head);
    if (beg == std::string::npos) {
        return false;
    }
    const size_t end = src.find("\n}\n", beg);
    if (end == std::string::npos) {
        return false;
    }
    out = src.substr(beg, end + 3 - beg);
    return true;
}

static void test_text(const char * inkling_path, const char * opencl_path, const char * cl_path, const char * graph_path,
                      const char * ssm_path, const char * dyn_path, const char * direct_path, const char * set_rows_path,
                      const char * cpy_path) {
    std::string ink, ocl, kcl, graph, ssm, dyn, direct, set_rows, cpy, store, src;
    const bool ok_ink    = read_file(inkling_path, ink);
    const bool ok_ocl    = read_file(opencl_path, ocl);
    const bool ok_kcl    = read_file(cl_path, kcl);
    const bool ok_graph  = read_file(graph_path, graph);
    const bool ok_ssm    = read_file(ssm_path, ssm);
    const bool ok_dyn    = read_file(dyn_path, dyn);
    const bool ok_direct = read_file(direct_path, direct);
    const bool ok_rows   = read_file(set_rows_path, set_rows);
    const bool ok_cpy    = read_file(cpy_path, cpy);
    const bool ok_store  = ok_graph && function_text(graph, "void llm_graph_context::build_conv_state_store(", store);
    const bool ok_src    = ok_graph && function_text(graph, "ggml_tensor * llm_graph_conv_store_src(", src);

    // the model (src/models/inkling2.cpp): the switch read once as a mode, the capability, the boundary, the two
    // sites' records in place of the store, the op in both forms after the rule, the fallback store, the two
    // DOWNGRADE keys; and convolve()'s own store calls and the direct layout's small source as 0296 left them
    check_count("G1", "inkling2.cpp", ok_ink, ink, "ggml_conv_store_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_CONV_STORE))", 1);
    check_count("G2", "inkling2.cpp", ok_ink, ink, "getenv(\"GGML_OPENCL_CONV_STORE\")", 0);
    check_count("G3", "inkling2.cpp", ok_ink, ink, "ggml_backend_reg_get_proc_address(reg, GGML_CONV_STORE_CAPABILITY_PROC)", 1);
    check_count("G4", "inkling2.cpp", ok_ink, ink, "const bool chunk = n_seq_tokens >= (int64_t) n_rs_seq + n_cols;", 1);
    check_count("G5", "inkling2.cpp", ok_ink, ink, "\"DOWNGRADE src=llama op=CONV_STORE path=set-rows %s\\n\"", 1);
    check_count("G6", "inkling2.cpp", ok_ink, ink,
                "inkling2_conv_store_refused(std::string(\"reason=layer-backend device=\") + (dev ? ggml_backend_dev_name(dev) : \"none\"));", 1);
    check_count("G7", "inkling2.cpp", ok_ink, ink, "inkling2_conv_store_refused(std::string(\"reason=\") + why);", 1);
    check_count("G8", "inkling2.cpp", ok_ink, ink, "conv_store_sites.push_back({ cur, past, ", 2);
    check_count("G9", "inkling2.cpp", ok_ink, ink, "ggml_conv_state_store_refuse(", 2);
    check_count("G10", "inkling2.cpp", ok_ink, ink, "ggml_conv_state_store(ctx0, ", 2);
    check_count("G11", "inkling2.cpp", ok_ink, ink, "build_conv_state_store(recr, state, src, n_cols, site.offs);", 1);
    check_count("G12", "inkling2.cpp", ok_ink, ink, "offset*(n_conv - 1)*ggml_element_size(state));", 2);
    check_count("G13", "inkling2.cpp", ok_ink, ink, "llm_graph_conv_store_src(ctx0, past, cur, n_seq_tokens, n_seqs, cparams.n_rs_seq)", 1);

    // the OpenCL backend: the mode's one reader, the four refusals of supports_op and the rule's call, the build's
    // test-option hook and its WARN, the kernel, the two case labels (supports_op, the dispatch), the capability
    // declared only once the program built, the build when a device starts with the switch on
    check_count("O1", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_conv_store_mode(ggml_inkling_switch_env(GGML_INKLING_SWITCH_CONV_STORE))", 1);
    check_count("O2", "ggml-opencl.cpp", ok_ocl, ocl, "getenv(\"GGML_OPENCL_CONV_STORE\")", 0);
    check_count("O3", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=CONV_STATE_STORE path=none reason=switch-off\");", 1);
    check_count("O4", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=CONV_STATE_STORE path=none reason=not-intel\");", 1);
    check_count("O5", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=CONV_STATE_STORE path=none reason=%s\", why);", 1);
    check_count("O6", "ggml-opencl.cpp", ok_ocl, ocl, "ggml_cl_downgrade(\"op=CONV_STATE_STORE path=none reason=not-built\");", 1);
    check_count("O7", "ggml-opencl.cpp", ok_ocl, ocl,
                "ggml_conv_state_store_refuse(op->src[0], op->src[1], op->src + 2, ggml_get_op_params_i32(op, 0), ggml_get_op_params_i32(op, 1))", 1);
    check_count("O8", "ggml-opencl.cpp", ok_ocl, ocl, "getenv(\"GGML_OPENCL_CONV_STORE_OPTS\")", 1);
    check_count("O9", "ggml-opencl.cpp", ok_ocl, ocl,
                "\"ggml_opencl: GGML_OPENCL_CONV_STORE_OPTS=%s: the conv store program is built with test options\\n\"", 1);
    check_count("O10", "ggml-opencl.cpp", ok_ocl, ocl, "\"kernel_conv_state_store_f32\"", 1);
    check_count("O11", "ggml-opencl.cpp", ok_ocl, ocl, "case GGML_OP_CONV_STATE_STORE:", 2);
    check_count("O12", "ggml-opencl.cpp", ok_ocl, ocl, "strcmp(name, GGML_CONV_STORE_CAPABILITY_PROC) == 0", 1);
    check_count("O13", "ggml-opencl.cpp", ok_ocl, ocl, "g_cl_conv_store_state.load() == 1", 1);
    check_count("O14", "ggml-opencl.cpp", ok_ocl, ocl, "if (ggml_cl_conv_store_mode() != 0) {", 1);

    // the kernel (kernels/conv_store.cl, its own program): no floating-point operand at all (32-bit words only), the
    // history's word, the four sources' words chosen by the channel, the one store, the build-break hook
    check_count("K1", "conv_store.cl", ok_kcl, kcl, "kernel void kernel_conv_state_store_f32(", 1);
    check_count("K2", "conv_store.cl", ok_kcl, kcl, "float", 0);
    check_count("K3", "conv_store.cl", ok_kcl, kcl, "from = (global const uint *) (past + off_p + x*sizeof(uint) + c*nb_p1 + s*nb_p2);", 1);
    check_count("K4", "conv_store.cl", ok_kcl, kcl, "from = (global const uint *) (s3 + off3 + (c - c3)*sizeof(uint) + t*nb31);", 1);
    check_count("K5", "conv_store.cl", ok_kcl, kcl, "from = (global const uint *) (s0 + off0 + c*sizeof(uint) + t*nb01);", 1);
    check_count("K6", "conv_store.cl", ok_kcl, kcl, "*(global uint *) (dst + offd + j*sizeof(uint) + kd*nbd1 + c*nbd2 + s*nbd3) = v;", 1);
    check_count("K7", "conv_store.cl", ok_kcl, kcl, "defined(CONV_STORE_BREAK)", 1);

    // the shared store functions keep 0296's text (C5 does not call them on its path), and the card-proven kernels
    // keep their bytes
    check_bytes("C1", "llama-graph.cpp's build_conv_state_store", ok_store, store, 3176, 0x6d45d7af4e3137aaull);
    check_bytes("C2", "llama-graph.cpp's llm_graph_conv_store_src", ok_src, src, 752, 0x9fc71afbb06ee607ull);
    check_bytes("C3", "ssm_conv.cl", ok_ssm, ssm, 8356, 0x26d348f52bf5aeb1ull);
    check_bytes("C4", "dyn_conv.cl", ok_dyn, dyn, 4484, 0x8365148eb37718a7ull);
    check_bytes("C5", "conv_direct.cl", ok_direct, direct, 7149, 0xbcf151a9c57d1da9ull);
    check_bytes("C6", "set_rows.cl", ok_rows, set_rows, 23516, 0xb12a6c07745faf9eull);
    check_bytes("C7", "cpy.cl", ok_cpy, cpy, 19729, 0x5810a5df71a60928ull);
}

// ---------------------------------------------------------------- T6-P: controls

static void test_controls() {
    {
        char what[256];
        std::snprintf(what, sizeof what, "T6-P P1: GGML_OP_CONV_STATE_STORE %d, GGML_OP_DYN_CONV %d, GGML_OP_COUNT %d: "
                      "expected the op after DYN_CONV, upstream's SLEEP after it, 109 ops", (int) GGML_OP_CONV_STATE_STORE,
                      (int) GGML_OP_DYN_CONV, (int) GGML_OP_COUNT);
        CHECK(GGML_OP_CONV_STATE_STORE == GGML_OP_DYN_CONV + 1 && GGML_OP_SLEEP == GGML_OP_CONV_STATE_STORE + 1 &&
              GGML_OP_QKV_FUSE == GGML_OP_SIGMOID_BACK + 1 && GGML_OP_COUNT == 109, what);
    }
    {
        const char * n = ggml_op_name(GGML_OP_CONV_STATE_STORE);
        const char * s = ggml_op_symbol(GGML_OP_CONV_STATE_STORE);
        char what[256];
        std::snprintf(what, sizeof what, "T6-P P2: name %s, symbol %s: expected CONV_STATE_STORE, "
                      "conv_state_store(slots, past, srcs)", n != nullptr ? n : "(null)", s != nullptr ? s : "(null)");
        CHECK(n != nullptr && s != nullptr && std::strcmp(n, "CONV_STATE_STORE") == 0 &&
              std::strcmp(s, "conv_state_store(slots, past, srcs)") == 0, what);
    }
    ggml_context * ctx = new_ctx();
    struct form_row {
        const char * name;
        int64_t      T, S, K;
        int          site;   // -1: the layer form
    };
    const form_row k_rows[2] = { { "the layer form at T 4", 4, 1, 4, -1 }, { "the site form (V) at T 2, S 2", 2, 2, 4, 1 } };
    for (int r = 0; r < 2; ++r) {
        const form_row & f = k_rows[r];
        ggml_tensor * s = new_state(ctx, f.S, f.K);
        ggml_tensor * h = new_history(ctx, f.S);
        const int64_t off = f.site < 0 ? 0 : k_off[f.site];
        const int64_t C   = f.site < 0 ? k_C_all : k_C[f.site];
        ggml_tensor * slots = slots_view(ctx, s, f.S, f.K, off, C, f.S, 0);
        ggml_tensor * past  = f.site < 0 ? h : past_view(ctx, h, off, C);
        std::vector<ggml_tensor *> srcs;
        for (int i = 0; i < 4; ++i) {
            if (f.site < 0 || f.site == i) {
                srcs.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k_C[i], f.T*f.S));
            }
        }
        const int kw = (int) (f.T < f.K ? f.T : f.K);
        ggml_tensor * y = ggml_conv_state_store(ctx, slots, past, srcs.data(), (int) srcs.size(), kw);
        int32_t p[3] = { -1, -1, -1 };
        std::memcpy(p, y->op_params, sizeof p);
        bool ok = y->op == GGML_OP_CONV_STATE_STORE && y->type == GGML_TYPE_F32 && y->view_src == s &&
                  y->view_offs == slots->view_offs && y->src[0] == slots && y->src[1] == past &&
                  p[0] == (int32_t) srcs.size() && p[1] == kw && p[2] == f.T;
        for (int d = 0; d < 4; ++d) {
            ok = ok && y->ne[d] == slots->ne[d] && y->nb[d] == slots->nb[d];
        }
        for (size_t i = 0; i < 4; ++i) {
            ok = ok && y->src[2 + i] == (i < srcs.size() ? srcs[i] : nullptr);
        }
        ok = ok && y->src[6] == nullptr;
        char what[400];
        std::snprintf(what, sizeof what, "T6-P P%d: ggml_conv_state_store, %s: expected op CONV_STATE_STORE, f32, a "
                      "view of the state at the slots' offset with their shape and strides, src slots, history, the %zu "
                      "inputs, op_params %zu, %d, %lld; got op %s, params %d %d %d", r + 3, f.name, srcs.size(),
                      srcs.size(), kw, (long long) f.T, ggml_op_name(y->op), (int) p[0], (int) p[1], (int) p[2]);
        CHECK(ok, what);
    }
    ggml_free(ctx);
}

int main() {
    test_rule_served();
    test_rule_accepts();
    test_rule_refusals();
    test_switch();
#if defined(GGML_CONV_STORE_INKLING_PATH) && defined(GGML_CONV_STORE_OPENCL_PATH) && defined(GGML_CONV_STORE_CL_PATH) && \
    defined(GGML_CONV_STORE_GRAPH_PATH) && defined(GGML_CONV_STORE_SSM_CL_PATH) && defined(GGML_CONV_STORE_DYN_CL_PATH) && \
    defined(GGML_CONV_STORE_DIRECT_CL_PATH) && defined(GGML_CONV_STORE_SET_ROWS_CL_PATH) && defined(GGML_CONV_STORE_CPY_CL_PATH)
    test_text(GGML_CONV_STORE_INKLING_PATH, GGML_CONV_STORE_OPENCL_PATH, GGML_CONV_STORE_CL_PATH, GGML_CONV_STORE_GRAPH_PATH,
              GGML_CONV_STORE_SSM_CL_PATH, GGML_CONV_STORE_DYN_CL_PATH, GGML_CONV_STORE_DIRECT_CL_PATH,
              GGML_CONV_STORE_SET_ROWS_CL_PATH, GGML_CONV_STORE_CPY_CL_PATH);
#else
    CHECK(false, "T6-S: the nine source paths are not defined (the CMake entry sets them)");
#endif
    test_controls();

    std::printf("conv-store rule: %d checks, %d failed\n", g_checks, g_bad);
    return g_bad != 0;
}
