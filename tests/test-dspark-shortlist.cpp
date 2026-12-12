// 0241: the DSpark shortlist's pick against the full chain's, the ops as src/models/dflash.cpp composes them
// (build_dspark_markov_head, the use_short branch), on the CPU backend (default) or the first GPU (argv[1] = "gpu").
//   full:  argmax_V( softcap(base + w2 . m + b) )                                    (ggml's rule: the last maximum)
//   short: idx = top_k_ordered(base, K); the same over the K gathered candidates; argmax over them; idx[argmax]
// Cases (each prints PASS / FAIL; exit 0 when all pass):
//   kv     K = V on random rows: the same id as the full chain, every row
//   k256   K = 256 on rows built so the full chain's argmax lies in the base top-256: the same id
//   tie    K = V, a row with an exact tie at the maximum between two ids the top-k does not return in index
//          order: the pick must be the higher id (as the full chain's ARGMAX)
//   cut    K = 256, base ties exactly at rank 256 / 257: top_k_ordered takes the higher id, the same set every run
//   det    the K = 256 indices of one row, 20 runs: identical
//   probe  0243 (llama-dspark-probe.h, as dflash.cpp's probe uses it): K = 256 on rows built so the full chain's
//          argmax lies OUTSIDE the base top-256 (a low base value, a large correction): the probe's pick must be the
//          full chain's id, not the shortlist's, and must read "not inside"; in every other case the probe's pick
//          is the full chain's too
//   full    0236 (llama-dspark-ids.h, as dflash.cpp's use_ids branch builds it): the full chain's ids [steps, n_blocks]
//          equal the host's pick on the same logits (the full path's columns, dspark_pick's rule: the last maximum)
//   ftie    0236: an exact tie at the maximum picks the HIGHEST id, in the graph and in the host's rule (red 11)
//   foov    0236: an out-of-vocabulary id is refused exactly as dspark_ids_take refuses it, and the graph's ids are
//          always inside [0, V)
//   ml3    0246: the use_short branch as dflash.cpp composes it for 3 blocks a block row (every step gathering its
//          own fold rows and bias values from its flattened ids view): the graph must hold no ggml_cont copy of the
//          [R, K, 3] fold view or of the [K, 3] bias view, one int ids copy a step, and the drafted ids equal to
//          the single-lane composition's (the kv/k256 ops) on the same rows
//   ml1    the same graph for 1 block: every step view is already contiguous, the graph must hold no step copy at all
// DSPARK_SHORTLIST_RED=1: the red pick: the candidates in descending id order (the ordered top-k reversed: an order
// that is not the ids') and the position from ARGMAX taken as it is: the last maximum is then the LOWER tied id, so the
// tie case must fail, deterministically.
// LLAMA_DSPARK_PROBE_RED=1: the red probe (the pick over the K candidates only, the shortlist's): the probe case must
// fail, deterministically (it reads "inside" and the shortlist's id).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-impl.h"   // 0246: the structural walk of the built graph (the test-alloc.cpp include)

#include "../src/llama-dspark-ids.h"
#include "../src/llama-dspark-probe.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const int   R = 256;
static int         V = 200058;   // the row width of the current case (Inkling 2's vocabulary, or 1,000 for K = V)
static const float CAP = 30.0f;
static int g_fail = 0;
static bool g_red = false;

struct Run {
    ggml_backend_t be;
    std::vector<int32_t> full, shortl, idx_row0, probe, idx_all;
};

// one graph: n_rows independent rows (base [V, n], fold w2 [R, V], bias [V], markov m [R, n])
static void run(ggml_backend_t be, int K, const std::vector<float> & base, const std::vector<float> & w2,
                const std::vector<float> & b, const std::vector<float> & m, int n, Run & out) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * tb = ggml_new_tensor_2d(cw, GGML_TYPE_F32, V, n);
    ggml_tensor * tw = ggml_new_tensor_2d(cw, GGML_TYPE_F32, R, V);
    ggml_tensor * tbias = ggml_new_tensor_1d(cw, GGML_TYPE_F32, V);
    ggml_tensor * tm = ggml_new_tensor_2d(cw, GGML_TYPE_F32, R, n);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_tensor_set(tb, base.data(), 0, ggml_nbytes(tb));
    ggml_backend_tensor_set(tw, w2.data(), 0, ggml_nbytes(tw));
    ggml_backend_tensor_set(tbias, b.data(), 0, ggml_nbytes(tbias));
    ggml_backend_tensor_set(tm, m.data(), 0, ggml_nbytes(tm));

    ggml_context * cx = ggml_init(ip);
    // full
    ggml_tensor * bias_f = ggml_add(cx, ggml_mul_mat(cx, tw, tm), tbias);
    ggml_tensor * col = ggml_add(cx, tb, bias_f);   // dflash's order: base + (w.m + b)
    col = ggml_scale(cx, ggml_tanh(cx, ggml_scale(cx, col, 1.0f / CAP)), CAP);
    ggml_tensor * full = ggml_argmax(cx, col);
    // short (as dflash.cpp's use_short branch, one block a row: n_blocks = n rows)
    ggml_tensor * idx = ggml_top_k_ordered(cx, tb, K);                                           // [K, n]
    ggml_tensor * rev = nullptr;
    if (g_red) {   // the red: the candidates in DESCENDING id order (not index order), the position taken as is
        rev = ggml_new_tensor_2d(cx, GGML_TYPE_I32, K, n);
        ggml_set_input(rev);
        idx = ggml_reshape_2d(cx, ggml_get_rows(cx, ggml_reshape_3d(cx, idx, 1, K, n), rev), K, n);
    }
    ggml_tensor * idx_flat = ggml_reshape_1d(cx, idx, (int64_t) K * n);
    ggml_tensor * bk = ggml_reshape_2d(cx, ggml_get_rows(cx, ggml_reshape_3d(cx, tb, 1, V, n), idx), K, n);
    ggml_tensor * fk = ggml_reshape_3d(cx, ggml_get_rows(cx, tw, idx_flat), R, K, n);           // [R, K, n]
    ggml_tensor * ck = ggml_reshape_2d(cx, ggml_get_rows(cx, ggml_reshape_2d(cx, tbias, 1, V), idx_flat), K, n);
    ggml_tensor * corr = ggml_reshape_2d(cx, ggml_mul_mat(cx, fk, ggml_reshape_3d(cx, tm, R, 1, n)), K, n);
    ggml_tensor * colk = ggml_add(cx, bk, ggml_add(cx, corr, ck));   // dflash's order: base + (w.m + b)
    colk = ggml_scale(cx, ggml_tanh(cx, ggml_scale(cx, colk, 1.0f / CAP)), CAP);
    ggml_tensor * am = ggml_argmax(cx, colk);
    ggml_tensor * tok = ggml_reshape_1d(cx, ggml_get_rows(cx, ggml_reshape_3d(cx, idx, 1, K, n), ggml_reshape_2d(cx, am, 1, n)), n);
    // 0243: the probe as dflash.cpp builds it: the full step from the same correction, beside the shortlist's pick
    ggml_tensor * probe = dspark_probe_full_pick(cx, tb, bias_f, CAP, tok);
    ggml_set_output(full); ggml_set_output(tok); ggml_set_output(idx); ggml_set_output(probe);
    ggml_cgraph * gf = ggml_new_graph_custom(cx, 256, false);
    ggml_build_forward_expand(gf, full);
    ggml_build_forward_expand(gf, probe);
    ggml_build_forward_expand(gf, tok);
    ggml_build_forward_expand(gf, idx);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    bool alloc_ok = ggml_gallocr_alloc_graph(ga, gf);
    if (alloc_ok && rev != nullptr) {
        std::vector<int32_t> r(K * (size_t) n);
        for (int j = 0; j < n; ++j) for (int c = 0; c < K; ++c) r[(size_t) j * K + c] = K - 1 - c;
        ggml_backend_tensor_set(rev, r.data(), 0, ggml_nbytes(rev));
    }
    if (!alloc_ok || ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        printf("SHORTLIST FAIL: the graph did not run\n"); g_fail = 1; return;
    }
    out.full.resize(n); out.shortl.resize(n); out.idx_row0.resize(K); out.probe.resize(n); out.idx_all.resize((size_t) K * n);
    ggml_backend_tensor_get(probe, out.probe.data(), 0, sizeof(int32_t) * n);
    ggml_backend_tensor_get(idx, out.idx_all.data(), 0, sizeof(int32_t) * (size_t) K * n);
    ggml_backend_tensor_get(full, out.full.data(), 0, sizeof(int32_t) * n);
    ggml_backend_tensor_get(tok, out.shortl.data(), 0, sizeof(int32_t) * n);
    ggml_backend_tensor_get(idx, out.idx_row0.data(), 0, sizeof(int32_t) * K);
    ggml_gallocr_free(ga); ggml_free(cx); ggml_backend_buffer_free(buf); ggml_free(cw);
}

static void check(const char * name, bool ok, const std::string & why) {
    printf("SHORTLIST %-6s %s%s%s\n", name, ok ? "PASS" : "FAIL", why.empty() ? "" : ": ", why.c_str());
    if (!ok) g_fail = 1;
}

// 0236: the same line for the full chain's ids, so a FAIL names its case beside the shortlist's
static void check_ids(const char * name, bool ok, const std::string & why) {
    printf("DSPARKIDS %-6s %s%s%s\n", name, ok ? "PASS" : "FAIL", why.empty() ? "" : ": ", why.c_str());
    if (!ok) g_fail = 1;
}

// the host's pick of one row, arcint src/exec/dspark_ring.h's dspark_pick inner rule: the HIGHEST id among equal
// maxima (>=, the last maximum; red 11 takes the first)
static int host_pick_row(const float * row, size_t vocab) {
    size_t best = 0;
    for (size_t v = 1; v < vocab; ++v) {
        if (row[v] >= row[best]) best = v;
    }
    return static_cast<int>(best);
}

// arcint src/exec/dspark_ring.h's dspark_ids_take: the first min(n, n_take), none when any id is outside [0, vocab)
// (the graph's ids path only refuses through this host rule: an out-of-vocabulary id is never drafted)
static std::vector<int> host_take(const std::vector<int32_t> & ids, int n, int n_take, int vocab) {
    std::vector<int> out;
    if (n <= 0 || n_take <= 0) return out;
    const int m = std::min(n, n_take);
    for (int i = 0; i < m; ++i) {
        if (ids[(size_t) i] < 0 || ids[(size_t) i] >= vocab) return {};
        out.push_back(ids[(size_t) i]);
    }
    return out;
}

// 0236: one graph, the ids path and the logits path on the same base/bias (base/bias [V, block_drafts * n_blocks],
// position-major as dflash's strided views read them): ids [steps, n_blocks] I32 out of dspark_ids_step, the columns
// [V, steps * n_blocks] the logits path builds (the host rule's input)
struct Full {
    std::vector<int32_t> ids;   // [steps, n_blocks]: ggml's ne0 is steps, so element (s, b) is at b*steps + s
    std::vector<float>   cols;  // the full path's columns [V, steps * n_blocks]
};

static bool run_full(ggml_backend_t be, int V, int n_blocks, int i_beg, int n_steps, const std::vector<float> & base,
                     const std::vector<float> & bias, Full & out, std::string & err) {
    const int    block_drafts = i_beg + n_steps;
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * tb = ggml_new_tensor_2d(cw, GGML_TYPE_F32, V, block_drafts * n_blocks);
    ggml_tensor * tq = ggml_new_tensor_2d(cw, GGML_TYPE_F32, V, block_drafts * n_blocks);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_tensor_set(tb, base.data(), 0, ggml_nbytes(tb));
    ggml_backend_tensor_set(tq, bias.data(), 0, ggml_nbytes(tq));
    const size_t stride = (size_t) block_drafts * tb->nb[1];

    ggml_context * cx = ggml_init(ip);
    ggml_tensor * ids = nullptr, * cat = nullptr;
    for (int i = i_beg; i < block_drafts; ++i) {
        ggml_tensor * base_i = ggml_view_2d(cx, tb, V, n_blocks, stride, (size_t) i * tb->nb[1]);
        ggml_tensor * bias_i = ggml_view_2d(cx, tq, V, n_blocks, stride, (size_t) i * tq->nb[1]);
        // 0236: the ids path's step, then its row for the block's concat (dflash's use_ids branch)
        ggml_tensor * am   = dspark_ids_step(cx, base_i, bias_i, CAP);
        ggml_tensor * step = ggml_reshape_2d(cx, am, 1, n_blocks);
        ids = ids ? ggml_concat(cx, ids, step, 0) : step;
        // the logits path's column as the full path builds it: base_i + bias_i, softcapped
        ggml_tensor * col = ggml_add(cx, base_i, bias_i);
        col = ggml_scale(cx, ggml_tanh(cx, ggml_scale(cx, col, 1.0f / CAP)), CAP);
        cat = cat ? ggml_concat(cx, cat, col, 1) : col;
    }
    ggml_set_output(ids);
    ggml_set_output(cat);
    ggml_cgraph * gf = ggml_new_graph_custom(cx, 256, false);
    ggml_build_forward_expand(gf, ids);
    ggml_build_forward_expand(gf, cat);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    const bool alloc_ok = ggml_gallocr_alloc_graph(ga, gf);
    const bool ran = alloc_ok && ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    if (!ran) err = "the graph did not run";
    if (ran) {
        out.ids.resize((size_t) n_steps * n_blocks);
        out.cols.resize((size_t) V * n_steps * n_blocks);
        ggml_backend_tensor_get(ids, out.ids.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_get(cat, out.cols.data(), 0, ggml_nbytes(cat));
    }
    ggml_gallocr_free(ga); ggml_free(cx); ggml_backend_buffer_free(buf); ggml_free(cw);
    return ran;
}

// 0246: the shortlist graph as src/models/dflash.cpp's use_short branch composes it for nb blocks a block row: bd
// rows a block (the anchor's row 0, the drafted rows i_beg..bd-1), the top-k ids and the base values gathered once
// for every row of every block, and each step gathering its OWN fold rows and bias values from its flattened ids
// view (a GET_ROWS output is contiguous, so no step's float tensor needs a copy; the ids view keeps the one int
// copy contig() makes for it - the flatten and the tok gather's reshape both assert a contiguous source). Before
// the patch this composition gathered the fold rows and the biases once for all steps and sliced every step's
// strided view out of those gathers: for nb > 1 contig() copied each (a ggml_cont of [R, K, nb] floats a step, the
// bias copy [K, nb]) - walk_step_copies holds that red on the graph. The markov state is fixed per row (the rnn
// gate is not part of this case) and the bias weight is always present (the second gather the patch moves).
// ids_out is the graph's ids_all, [steps, nb]: ggml's ne0 is the concat axis, so element (s, b) sits at
// b*steps + s, as in run_full above.
struct StepCopies {
    int fold = 0, bias = 0, ids = 0, base = 0;   // CONT nodes over the step's fold / bias / ids / base_k view
    std::string first_fold;                      // the first fold copy found: node index, name, ops and shapes
};

// walk a RESHAPE chain down to the node a view was sliced from
static const ggml_tensor * deref_reshapes(const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE) t = t->src[0];
    return t;
}

static void walk_step_copies(ggml_cgraph * gf, int64_t K, int64_t nb, StepCopies & sc) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * c = gf->nodes[i];
        if (c->op != GGML_OP_CONT || !c->src[0] || c->src[0]->op != GGML_OP_VIEW || !c->src[0]->src[0]) continue;
        const ggml_tensor * v = c->src[0];                 // the step's strided view
        const ggml_tensor * g = deref_reshapes(v->src[0]); // what that view slices (TOP_K ids, or a GET_ROWS gather)
        if (c->ne[0] == R && c->ne[1] == K && c->ne[2] == nb) {
            ++sc.fold;
            if (sc.first_fold.empty()) {
                char buf[256];
                snprintf(buf, sizeof buf, "node %d \"%s\": %s of %s [%lld, %lld, %lld] over %s [%lld, %lld, %lld]",
                         i, c->name, ggml_op_name(c->op), ggml_op_name(v->op),
                         (long long) v->ne[0], (long long) v->ne[1], (long long) v->ne[2],
                         ggml_op_name(g ? g->op : GGML_OP_NONE), g ? (long long) g->ne[0] : 0,
                         g ? (long long) g->ne[1] : 0, g ? (long long) g->ne[2] : 0);
                sc.first_fold = buf;
            }
        } else if (c->type == GGML_TYPE_I32 && c->ne[0] == K && c->ne[1] == nb) {
            ++sc.ids;                                      // the [K, rows] TOP_K ids view
        } else if (c->ne[0] == K && c->ne[1] == nb && g && g->op == GGML_OP_GET_ROWS &&
                   g->src[0] && deref_reshapes(g->src[0])->ne[1] == 1) {
            ++sc.bias;                                     // the gather over the [1, V] bias weight
        } else if (c->ne[0] == K && c->ne[1] == nb && g && g->op == GGML_OP_GET_ROWS) {
            ++sc.base;                                     // the gather over the base rows
        }
    }
}

static bool run_blocks(ggml_backend_t be, int K, int i_beg, int n_steps, int nb,
                       const std::vector<float> & base, const std::vector<float> & w2,
                       const std::vector<float> & b, const std::vector<float> & m,
                       std::vector<int32_t> & ids_out, StepCopies & sc, std::string & err) {
    const int     bd   = i_beg + n_steps;
    const int64_t rows = (int64_t) bd * nb;
    ggml_init_params ip = { 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * tb = ggml_new_tensor_2d(cw, GGML_TYPE_F32, V, rows);
    ggml_tensor * tw = ggml_new_tensor_2d(cw, GGML_TYPE_F32, R, V);
    ggml_tensor * tbias = ggml_new_tensor_1d(cw, GGML_TYPE_F32, V);
    ggml_tensor * tm = ggml_new_tensor_2d(cw, GGML_TYPE_F32, R, rows);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_tensor_set(tb, base.data(), 0, ggml_nbytes(tb));
    ggml_backend_tensor_set(tw, w2.data(), 0, ggml_nbytes(tw));
    ggml_backend_tensor_set(tbias, b.data(), 0, ggml_nbytes(tbias));
    ggml_backend_tensor_set(tm, m.data(), 0, ggml_nbytes(tm));

    ggml_context * cx = ggml_init(ip);
    const auto contig = [&](ggml_tensor * t) { return ggml_is_contiguous(t) ? t : ggml_cont(cx, t); };   // dflash's contig
    ggml_tensor * idx = ggml_top_k_ordered(cx, tb, K);                                                    // I32 [K, rows]
    ggml_tensor * base_k = ggml_get_rows(cx, ggml_reshape_3d(cx, tb, 1, V, rows), idx);                    // [1, K, rows]
    base_k = ggml_reshape_2d(cx, base_k, K, rows);
    ggml_tensor * bias_w = ggml_reshape_2d(cx, tbias, 1, V);                                                               // [1, V]
    ggml_tensor * ids_all = nullptr;
    for (int i = i_beg; i < bd; ++i) {
        // the step as dflash.cpp composes it (markov fixed per row here, no probe, no chain past the drafts)
        ggml_tensor * markov = ggml_view_2d(cx, tm, R, nb, (size_t) bd * tm->nb[1], (size_t) i * tm->nb[1]);            // [R, nb]
        ggml_tensor * idx_i  = contig(ggml_view_2d(cx, idx, K, nb, (size_t) bd * idx->nb[1], (size_t) i * idx->nb[1])); // [K, nb]
        ggml_tensor * idx_flat_i = ggml_reshape_1d(cx, idx_i, (int64_t) K * nb);                                           // [K*nb]
        ggml_tensor * fold_i = ggml_reshape_3d(cx, ggml_get_rows(cx, tw, idx_flat_i), R, K, nb);                         // [R, K, nb]
        ggml_tensor * corr   = ggml_mul_mat(cx, fold_i, ggml_reshape_3d(cx, contig(markov), R, 1, nb));
        corr = ggml_reshape_2d(cx, corr, K, nb);
        corr = ggml_add(cx, corr, ggml_reshape_2d(cx, ggml_get_rows(cx, bias_w, idx_flat_i), K, nb));
        ggml_tensor * col_k = ggml_add(cx, contig(ggml_view_2d(cx, base_k, K, nb, (size_t) bd * base_k->nb[1], (size_t) i * base_k->nb[1])), corr);
        col_k = ggml_scale(cx, ggml_tanh(cx, ggml_scale(cx, col_k, 1.0f / CAP)), CAP);
        ggml_tensor * am  = ggml_argmax(cx, col_k);                                                                                                  // [nb]
        ggml_tensor * tok = ggml_get_rows(cx, ggml_reshape_3d(cx, idx_i, 1, K, nb), ggml_reshape_2d(cx, am, 1, nb));                                 // [1, 1, nb]
        tok     = ggml_reshape_2d(cx, tok, 1, nb);
        ids_all = ids_all ? ggml_concat(cx, ids_all, tok, 0) : tok;                                                                                   // [steps, nb]
    }
    ggml_set_output(ids_all);
    ggml_cgraph * gf = ggml_new_graph_custom(cx, 512, false);
    ggml_build_forward_expand(gf, ids_all);
    walk_step_copies(gf, K, nb, sc);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    const bool alloc_ok = ggml_gallocr_alloc_graph(ga, gf);
    const bool ran = alloc_ok && ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    if (!ran) {
        err = "the graph did not run";
    } else {
        ids_out.resize((size_t) n_steps * nb);
        ggml_backend_tensor_get(ids_all, ids_out.data(), 0, ggml_nbytes(ids_all));
    }
    ggml_gallocr_free(ga); ggml_free(cx); ggml_backend_buffer_free(buf); ggml_free(cw);
    return ran;
}

// 0243: the probe's pick is the full chain's, row for row
static std::string probe_vs_full(const Run & r) {
    std::string why;
    for (size_t i = 0; i < r.full.size(); ++i)
        if (r.probe[i] != r.full[i]) why += " row " + std::to_string(i) + ": probe " + std::to_string(r.probe[i]) + " full " + std::to_string(r.full[i]);
    return why;
}

int main(int argc, char ** argv) {
    g_red = getenv("DSPARK_SHORTLIST_RED") && atoi(getenv("DSPARK_SHORTLIST_RED")) == 1;
    ggml_backend_t be = nullptr;
    if (argc > 1 && std::string(argv[1]) == "gpu") {
        ggml_backend_dev_t d = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!d) { printf("SKIP: no OpenCL device (no GPU device for the gpu mode)\n"); return 77; }
        be = ggml_backend_dev_init(d, nullptr);
    } else {
        be = ggml_backend_cpu_init();
    }
    const char * pr = getenv("LLAMA_DSPARK_PROBE_RED");
    printf("SHORTLIST backend %s%s%s\n", ggml_backend_name(be), g_red ? " -- RED: the stock top-k, the position taken as is" : "",
           pr && atoi(pr) == 1 ? " -- PROBE RED: the probe's pick over the K candidates only" : "");
    std::mt19937 rng(241);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int n = 4;
    std::vector<float> w2((size_t) R * V), b(V), m((size_t) R * n), base((size_t) V * n);
    for (auto & v : w2) v = nd(rng) * 0.05f;
    for (auto & v : b) v = nd(rng) * 0.1f;
    for (auto & v : m) v = std::tanh(nd(rng));
    for (auto & v : base) v = nd(rng) * 3.0f;
    Run r;
    // kv: K = V on 1,000-wide rows (the ordered top-k's local sort takes k <= 1,024)
    V = 1000;
    std::vector<float> w2s((size_t) R * V), bs(V), bases((size_t) V * n);
    for (auto & v : w2s) v = nd(rng) * 0.05f;
    for (auto & v : bs) v = nd(rng) * 0.1f;
    for (auto & v : bases) v = nd(rng) * 3.0f;
    run(be, V, bases, w2s, bs, m, n, r);
    { bool ok = true; std::string why;
      for (int i = 0; i < n; ++i) if (r.full[i] != r.shortl[i]) { ok = false; why += " row " + std::to_string(i) + ": " + std::to_string(r.full[i]) + " vs " + std::to_string(r.shortl[i]); }
      const std::string pw = probe_vs_full(r);
      check("kv", ok && pw.empty(), why + pw); }
    // k256: the full chain's winner forced into the base top-256 (a large base value at a random id)
    V = 200058;
    {
        std::vector<float> bb = base;
        for (int i = 0; i < n; ++i) bb[(size_t) i * V + (size_t) (rng() % V)] = 40.0f;
        run(be, 256, bb, w2, b, m, n, r);
        bool ok = true; std::string why;
        for (int i = 0; i < n; ++i) if (r.full[i] != r.shortl[i]) { ok = false; why += " row " + std::to_string(i); }
        const std::string pw = probe_vs_full(r);
        check("k256", ok && pw.empty(), why + pw);
    }
    // probe (0243): the full chain's winner OUTSIDE the base top-256: id x with a low base value (-5, far under the
    // top-256 cut of N(0, 3) rows at ~8) and a correction of +60 through its bias; softcapped it is ~28.5 against
    // the rest's <= ~15: the full chain picks x, the shortlist (which never sees x) another id
    {
        std::vector<float> bb = base, bp = b;
        const int32_t x = (int32_t) (rng() % V);
        for (int i = 0; i < n; ++i) bb[(size_t) i * V + (size_t) x] = -5.0f;
        bp[(size_t) x] = 60.0f;
        run(be, 256, bb, w2, bp, m, n, r);
        bool ok = true; std::string why;
        for (int i = 0; i < n; ++i) {
            const bool in = dspark_probe_inside(r.idx_all.data() + (size_t) i * 256, 256, r.probe[i]);
            if (r.full[i] != x || r.probe[i] != x || r.shortl[i] == x || in) {
                ok = false;
                why += " row " + std::to_string(i) + ": full " + std::to_string(r.full[i]) + " probe " + std::to_string(r.probe[i]) +
                       " short " + std::to_string(r.shortl[i]) + (in ? " inside" : " outside") + " (x " + std::to_string(x) + ")";
            }
        }
        check("probe", ok, why);
    }
    // full (0236): the full chain's ids, the graph's ARGMAX a drafted step, against the host's pick on the same
    // logits (the full path's columns: base + bias, softcapped), and the step cut's truncation through the take rule
    V = 1000;
    printf("DSPARKIDS backend %s\n", ggml_backend_name(be));
    {
        const int nb = 3, steps = 3, ib = 1, bd = ib + steps;   // an Inkling block: the anchor's row 0, three drafts
        std::vector<float> bb((size_t) V * bd * nb), bq((size_t) V * bd * nb);
        for (auto & v : bb) v = nd(rng) * 3.0f;
        for (auto & v : bq) v = nd(rng) * 0.5f;
        Full f; std::string err;
        bool ok = run_full(be, V, nb, ib, steps, bb, bq, f, err);
        std::string why = err;
        if (ok && f.ids.size() != (size_t) steps * nb) { ok = false; why += " ids " + std::to_string(f.ids.size()); }
        for (int s = 0; ok && s < steps; ++s) for (int b = 0; b < nb; ++b) {
            const int32_t g = f.ids[(size_t) b * steps + s];   // the accessor's order: dspark_ids[b*steps + s]
            const int     h = host_pick_row(f.cols.data() + (size_t) (s * nb + b) * V, V);
            if (g < 0 || g >= V) { ok = false; why += " s " + std::to_string(s) + " b " + std::to_string(b) + ": id " + std::to_string(g) + " outside [0, V)"; }
            else if (g != h) { ok = false; why += " s " + std::to_string(s) + " b " + std::to_string(b) + ": graph " + std::to_string(g) + " host " + std::to_string(h); }
        }
        // the cut: one block's ids are the chain's steps (an anchor's row is not one), the take rule truncates them
        std::vector<int32_t> b0;   // block 0's ids are the contiguous first steps in the tensor
        for (int s = 0; s < steps; ++s) b0.push_back(f.ids[(size_t) s]);
        if (ok && host_take(b0, steps, 3, V) != std::vector<int>(b0.begin(), b0.end())) { ok = false; why += " the take rule dropped a step"; }
        if (ok && host_take(b0, steps, 2, V) != std::vector<int>(b0.begin(), b0.begin() + 2)) { ok = false; why += " n_take 2"; }
        check_ids("full", ok, why);
    }
    // ftie (0236): two equal maxima on every drafted row (bias 0, the softcap on: equal in, equal out): the HIGHEST
    // id must win, in the graph and in the host's rule — red 11 (the first maximum) fails this case deterministically
    {
        const int nb = 3, steps = 3, ib = 1, bd = ib + steps;
        std::vector<float> bb((size_t) V * bd * nb, 0.0f), bq((size_t) V * bd * nb, 0.0f);
        const int lo = 7, hi = 300;
        for (int i = ib; i < bd; ++i) for (int b = 0; b < nb; ++b) {
            const size_t c = (size_t) (b * bd + i) * V;   // dflash's strided view reads column b*block_drafts + i
            bb[c + lo] = 50.0f; bb[c + hi] = 50.0f;
        }
        Full f; std::string err;
        bool ok = run_full(be, V, nb, ib, steps, bb, bq, f, err);
        std::string why = err;
        for (int s = 0; ok && s < steps; ++s) for (int b = 0; b < nb; ++b) {
            const int32_t g = f.ids[(size_t) b * steps + s];
            const int     h = host_pick_row(f.cols.data() + (size_t) (s * nb + b) * V, V);
            if (g != hi || h != hi) {
                ok = false;
                why += " s " + std::to_string(s) + " b " + std::to_string(b) + ": graph " + std::to_string(g) +
                       " host " + std::to_string(h) + " (tie at " + std::to_string(lo) + "/" + std::to_string(hi) + ")";
            }
        }
        check_ids("ftie", ok, why);
    }
    // foov (0236): an out-of-vocabulary id is refused exactly as dspark_ids_take refuses it (nothing drafted); the
    // full case above asserts the graph's ids are always inside [0, V), so the rule only guards a broken graph
    {
        const std::vector<int32_t> good = { 3, 0, 5 }, bad = { 3, V, 5 }, neg = { 3, -1, 5 };
        const bool ok = host_take(good, 3, 3, V) == std::vector<int>{ 3, 0, 5 } &&
                        host_take(good, 3, 2, V) == std::vector<int>{ 3, 0 } &&
                        host_take(bad, 3, 3, V).empty() && host_take(neg, 3, 3, V).empty();
        check_ids("foov", ok, ok ? "" : " the take rule did not refuse an id outside [0, V)");
    }
    // tie: K = V (1,000-wide rows); corrections zero, two equal base maxima: the higher id must win (id 7 in lane 7,
    // id 300 in lane 44 of the next round of a 256-lane scan)
    V = 1000;
    {
        std::vector<float> z0((size_t) R * V, 0.0f), zb(V, 0.0f), bb((size_t) V * n);
        for (auto & v : bb) v = nd(rng);
        const int lo = 7, hi = 300;
        for (int i = 0; i < n; ++i) { bb[(size_t) i * V + lo] = 50.0f; bb[(size_t) i * V + hi] = 50.0f; }
        run(be, V, bb, z0, zb, m, n, r);
        bool ok = true; std::string why;
        for (int i = 0; i < n; ++i) if (r.shortl[i] != hi || r.full[i] != hi) { ok = false; why += " row " + std::to_string(i) + ": full " + std::to_string(r.full[i]) + " short " + std::to_string(r.shortl[i]); }
        const std::string pw = probe_vs_full(r);
        check("tie", ok && pw.empty(), why + pw);
    }
    // cut: K = 256 on 200,058-wide rows; 255 values above, then three equal values at ranks 256-258: ids 9, 120000 and 200057 tie;
    // the ordered top-k takes the highest (200057) and returns ascending ids
    {
        V = 200058;
        std::vector<float> bb((size_t) V * n);
        for (auto & v : bb) v = -10.0f + nd(rng) * 0.01f;
        for (int i = 0; i < n; ++i) {
            for (int t = 0; t < 255; ++t) bb[(size_t) i * V + 1000 + (size_t) t * 7] = 20.0f + (float) t;
            bb[(size_t) i * V + 9] = 5.0f; bb[(size_t) i * V + 120000] = 5.0f; bb[(size_t) i * V + (V - 1)] = 5.0f;
        }
        std::vector<float> z0((size_t) R * V, 0.0f), zb(V, 0.0f);
        run(be, 256, bb, z0, zb, m, n, r);
        const bool asc = std::is_sorted(r.idx_row0.begin(), r.idx_row0.end());
        const bool has_hi = std::find(r.idx_row0.begin(), r.idx_row0.end(), V - 1) != r.idx_row0.end();
        const bool no_lo = std::find(r.idx_row0.begin(), r.idx_row0.end(), 9) == r.idx_row0.end() &&
                           std::find(r.idx_row0.begin(), r.idx_row0.end(), 120000) == r.idx_row0.end();
        check("cut", asc && has_hi && no_lo, std::string(asc ? "" : " not ascending") + (has_hi ? "" : " 200057 missing") + (no_lo ? "" : " a lower tied id taken"));
        // det: 20 runs of the same row
        std::vector<int32_t> first = r.idx_row0; bool same = true;
        for (int t = 0; t < 19 && same; ++t) { run(be, 256, bb, z0, zb, m, n, r); same = r.idx_row0 == first; }
        check("det", same, same ? "" : " the set or its order changed between runs");
    }
    // ml (0246): the use_short branch for several blocks a row. Today the branch gathers the fold rows and the bias
    // values once for every row of every block and slices each step's view out of them: for nb > 1 every such view is
    // strided and contig() copies it, a ggml_cont of [R, K, nb] floats a step. The structural condition: the graph
    // holds no fold copy and no bias copy, keeps exactly one int ids copy a step (the flatten of the ids view asserts
    // a contiguous source, and so does the tok gather's reshape of idx_i) and the untouched base_k copies; and the
    // drafted ids equal the single-lane composition's pick for the same rows: same weight rows, same ids, same
    // arithmetic, whatever layout the gather is expressed in
    V = 1000;
    {
        const int K = 128, steps = 3, ib = 1, bd = ib + steps;   // an Inkling block: the anchor's row 0, three drafts
        std::vector<float> bb((size_t) V * bd * 3), ww((size_t) R * V), bq(V), mm((size_t) R * bd * 3);
        for (auto & v : bb) v = nd(rng) * 3.0f;
        for (auto & v : ww) v = nd(rng) * 0.05f;
        for (auto & v : bq) v = nd(rng) * 0.1f;
        for (auto & v : mm) v = std::tanh(nd(rng));
        for (const int nb : { 3, 1 }) {
            std::vector<int32_t> ids; StepCopies sc; std::string err;
            bool ok = run_blocks(be, K, ib, steps, nb, bb, ww, bq, mm, ids, sc, err);
            std::string why = err;
            const int exp = nb > 1 ? steps : 0;   // one block: every step view is contiguous, no copy a step at all
            if (ok && (sc.fold || sc.bias)) {
                ok = false;
                if (sc.fold) why += (why.empty() ? std::string() : " ") + std::to_string(sc.fold) + " ggml_cont copies of the [R, K, " +
                                     std::to_string(nb) + "] fold view, first: " + sc.first_fold;
                if (sc.bias) why += (why.empty() ? std::string() : " ") + std::to_string(sc.bias) +
                                     " ggml_cont copies of the [K, " + std::to_string(nb) + "] bias view";
            }
            if (ok && (sc.ids != exp || sc.base != exp)) {
                ok = false;
                why += (why.empty() ? std::string() : " ") + " ids copies " + std::to_string(sc.ids) + " base_k copies " +
                       std::to_string(sc.base) + " (expected " + std::to_string(exp) + " and " + std::to_string(exp) + ")";
            }
            if (ok) {   // the arithmetic pin: every (step, block) id equals the single-lane composition's on that row
                const int n2 = steps * nb;
                std::vector<float> bb2((size_t) V * n2), mm2((size_t) R * n2);
                for (int s = 0; s < steps; ++s) for (int b = 0; b < nb; ++b) {
                    const size_t row = (size_t) (b * bd + ib + s), dst = (size_t) (s * nb + b);
                    std::copy(bb.begin() + (size_t) row * V,     bb.begin() + (size_t) (row + 1) * V,     bb2.begin() + dst * V);
                    std::copy(mm.begin() + (size_t) row * R,     mm.begin() + (size_t) (row + 1) * R,     mm2.begin() + dst * R);
                }
                Run r2;
                run(be, K, bb2, ww, bq, mm2, n2, r2);
                for (int s = 0; ok && s < steps; ++s) for (int b = 0; ok && b < nb; ++b) {
                    const int32_t g = ids[(size_t) b * steps + s], h = r2.shortl[(size_t) s * nb + b];
                    if (g != h) ok = false, why += " s " + std::to_string(s) + " b " + std::to_string(b) +
                                                  ": blocks " + std::to_string(g) + " single-lane " + std::to_string(h);
                }
            }
            check(nb == 3 ? "ml3" : "ml1", ok, why);
        }
    }
    printf("SHORTLIST %s\n", g_fail ? "FAIL" : "PASS");
    ggml_backend_free(be);
    return g_fail;
}
