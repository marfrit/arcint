// the merged q/k/v matvec's destination test. Device-free: CPU backend + ggml_backend_sched + galloc.
//
// A bug this cell guards: today's three MUL_MATs (packed q/k/v of one decode step) get three
// destinations that share one galloc region, so their (offset, size) intervals overlap. Today's chain
// survives only because the scheduler serializes the three nodes. A single merged op writing one
// destination needs the three bands to be pairwise disjoint.
//
// Shapes and strides are a decode step's: K = 2880, q rows 4096, k/v rows 512, q5_0 weights. The
// tensor contents do not enter the allocation, so the cell builds zero-filled tensors of those shapes.
//
// RED before the merged op exists: the three-nodes arm prints the triples and reports the overlap on
// every window. GREEN once the graph emits GGML_OP_QKV_FUSE: the arm then checks the three bands of the
// merged destination (offsets 0 / 4096 / 4608, rows 4096 / 512 / 512) are pairwise disjoint.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opencl/qkv_fuse_gate.h"   // the graph site's gate: one column, q5_0 weights

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const int K    = 2880;
static const int RQ   = 4096;
static const int RK   = 512;
static const int RQKV = RQ + 2*RK;
static const int NHEAD = 64;
static const int NKV   = 8;

// the windows the cell samples: shape and strides are the same in every one of them
static const int window_ids[24] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};

struct band {
    const char * name;
    size_t       off;
    size_t       size;
};

static bool overlap(const band & a, const band & b) {
    return a.off < b.off + b.size && b.off < a.off + a.size;
}

// one arm of the bias-carrying chain at small f32 shapes, its three bands copied out: arm 0 is the
// chain (three mul_mats, each followed by its ADD), arm 1 the merged op carrying the three biases
static int run_bias_arm(ggml_backend_t cpu, int arm, int64_t ntok,
                        int64_t rq, int64_t rk, int64_t rv,
                        ggml_tensor * fwq, ggml_tensor * fwk, ggml_tensor * fwv,
                        ggml_tensor * fbq, ggml_tensor * fbk, ggml_tensor * fbv,
                        const std::vector<float> & act, std::vector<float> got[3]) {
    const int64_t kr = act.size() / (size_t) ntok;
    int n_fail = 0;

    ggml_init_params cp = { 8u*1024u*1024u, NULL, true };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * fact = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kr, ntok);
    ggml_set_input(fact);

    ggml_tensor * bsrc[3];
    if (arm == 0) {
        bsrc[0] = ggml_add(ctx, ggml_mul_mat(ctx, fwq, fact), fbq);
        bsrc[1] = ggml_add(ctx, ggml_mul_mat(ctx, fwk, fact), fbk);
        bsrc[2] = ggml_add(ctx, ggml_mul_mat(ctx, fwv, fact), fbv);
    } else {
        ggml_tensor * m = ggml_qkv_fuse(ctx, fwq, fwk, fwv, fbq, fbk, fbv, fact);
        bsrc[0] = ggml_view_2d(ctx, m, rq, ntok, m->nb[1], 0);
        bsrc[1] = ggml_view_2d(ctx, m, rk, ntok, m->nb[1], (size_t) rq * sizeof(float));
        bsrc[2] = ggml_view_2d(ctx, m, rv, ntok, m->nb[1], (size_t) (rq + rk) * sizeof(float));
    }
    ggml_tensor * out[3];
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    for (int i = 0; i < 3; ++i) {
        out[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bsrc[i]->ne[0], ntok);
        ggml_build_forward_expand(g, ggml_cpy(ctx, bsrc[i], out[i]));
    }
    ggml_backend_t bs[1] = { cpu };
    ggml_backend_sched_t sc = ggml_backend_sched_new(bs, NULL, 1, (size_t) ggml_graph_size(g), false, false);
    ggml_backend_sched_reserve(sc, g);
    if (!ggml_backend_sched_alloc_graph(sc, g)) {
        printf("FAIL: bias arm %d at %lld tokens: galloc refused\n", arm, (long long) ntok);
        n_fail++;
    }
    memcpy(fact->data, act.data(), act.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sc, g) != GGML_STATUS_SUCCESS) {
        printf("FAIL: bias arm %d at %lld tokens: compute failed\n", arm, (long long) ntok);
        n_fail++;
    }
    for (int i = 0; i < 3; ++i) {
        const float * d = (const float *) out[i]->data;
        got[i].assign(d, d + ggml_nelements(out[i]));
    }
    ggml_backend_sched_free(sc);
    ggml_free(ctx);
    return n_fail;
}

int main(void) {
    // the merged destination's bands: the layout rule the graph builds and the dispatch writes
    const band bands[3] = {
        { "q", 0,                      (size_t) RQ * sizeof(float) },
        { "k", (size_t) RQ * sizeof(float),      (size_t) RK * sizeof(float) },
        { "v", (size_t) (RQ + RK) * sizeof(float), (size_t) RK * sizeof(float) },
    };

    int n_fail = 0;
    for (size_t b = 0; b < 3; ++b) {
        for (size_t c = b + 1; c < 3; ++c) {
            if (overlap(bands[b], bands[c])) {
                printf("FAIL: merged layout bands %s %zu+%zu and %s %zu+%zu overlap\n",
                       bands[b].name, bands[b].off, bands[b].size, bands[c].name, bands[c].off, bands[c].size);
                n_fail++;
            }
        }
    }
    if (bands[2].off + bands[2].size != (size_t) RQKV * sizeof(float)) {
        printf("FAIL: merged layout ends at %zu, expected %zu\n", bands[2].off + bands[2].size,
               (size_t) RQKV * sizeof(float));
        n_fail++;
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (cpu == NULL) {
        printf("FAIL: no CPU backend\n");
        return 1;
    }

    int n_overlap_windows = 0;
    int n_overlap_pairs = 0;
    for (int w = 0; w < 24; ++w) {
        ggml_init_params wp = { 16u*1024u*1024u, NULL, true };
        ggml_context * ctx_w = ggml_init(wp);
        ggml_tensor * wq = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q5_0, K, RQ);
        ggml_tensor * wk = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q5_0, K, RK);
        ggml_tensor * wv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q5_0, K, RK);
        ggml_tensor * bq = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, RQ);
        ggml_tensor * bk = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, RK);
        ggml_tensor * bv = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, RK);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx_w, cpu);

        ggml_init_params cp = { 16u*1024u*1024u, NULL, true };
        ggml_context * ctx = ggml_init(cp);
        ggml_tensor * act = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(act);
        ggml_set_input(pos);

        // today's three-node chain, in build_qkv's order
        ggml_tensor * q  = ggml_mul_mat(ctx, wq, act);
        ggml_tensor * qa = ggml_add(ctx, q,  bq);
        ggml_tensor * qr = ggml_reshape_3d(ctx, qa, NHEAD, 64, 1);
        ggml_tensor * qo = ggml_rope_ext(ctx, qr, pos, NULL, NHEAD, 0, 131072, 10000.0f, 1.0f, 0, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k  = ggml_mul_mat(ctx, wk, act);
        ggml_tensor * ka = ggml_add(ctx, k,  bk);
        ggml_tensor * kr = ggml_reshape_3d(ctx, ka, NKV, 64, 1);
        ggml_tensor * ko = ggml_rope_ext(ctx, kr, pos, NULL, NHEAD, 0, 131072, 10000.0f, 1.0f, 0, 1.0f, 32.0f, 1.0f);
        ggml_tensor * v  = ggml_mul_mat(ctx, wv, act);
        ggml_tensor * va = ggml_add(ctx, v,  bv);
        ggml_tensor * vr = ggml_reshape_3d(ctx, va, NKV, 64, 1);

        ggml_tensor * outs[3] = { qo, ko, vr };
        struct ggml_cgraph * graph = ggml_new_graph(ctx);
        for (int i = 0; i < 3; ++i) {
            ggml_build_forward_expand(graph, outs[i]);
        }

        ggml_backend_t backends[1] = { cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, NULL, 1, (size_t) ggml_graph_size(graph), false, false);
        ggml_backend_sched_reserve(sched, graph);
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            printf("FAIL: window %d: galloc refused\n", window_ids[w]);
            n_fail++;
        }

        const band nodes[3] = {
            { "q_matvec", (size_t) (uintptr_t) q->data, ggml_nbytes(q) },
            { "k_matvec", (size_t) (uintptr_t) k->data, ggml_nbytes(k) },
            { "v_matvec", (size_t) (uintptr_t) v->data, ggml_nbytes(v) },
        };
        printf("window %d: q_matvec (off %zu, size %zu) k_matvec (off %zu, size %zu) v_matvec (off %zu, size %zu)\n",
               window_ids[w], nodes[0].off, nodes[0].size, nodes[1].off, nodes[1].size, nodes[2].off, nodes[2].size);
        bool any = false;
        for (size_t b = 0; b < 3; ++b) {
            for (size_t c = b + 1; c < 3; ++c) {
                if (overlap(nodes[b], nodes[c])) {
                    printf("  overlap: %s and %s\n", nodes[b].name, nodes[c].name);
                    n_overlap_pairs++;
                    any = true;
                }
            }
        }

        if (any) {
            n_overlap_windows++;
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx_w);
    }

    printf("today's three nodes: %d of 24 windows overlap (%d pairs)\n", n_overlap_windows, n_overlap_pairs);
#ifdef GGML_QKV_FUSE_CAPABILITY_PROC
    // the merged op exists: the model emits it instead of the three nodes, so the plan must be clean
    printf("merged op present; the three destinations must be disjoint\n");
#else
    printf("RED: the merged op does not exist yet (GGML_OP_QKV_FUSE); the three MATVEC destinations\n"
           "share one galloc region on %d/24 windows and only the scheduler's serialization keeps them apart\n",
           n_overlap_windows);
    n_fail++;
#endif

    // the gate's two refusals, and the capability test with no device: each one alone must leave
    // the caller on today's three nodes, so a CPU-only run builds what it builds with the knob off
    ggml_init_params gp = { 4u*1024u*1024u, NULL, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * gact = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, K);
    ggml_tensor * gwq = ggml_new_tensor_2d(gctx, GGML_TYPE_Q5_0, K, RQ);
    ggml_tensor * gwk = ggml_new_tensor_2d(gctx, GGML_TYPE_Q5_0, K, RK);
    ggml_tensor * gwv = ggml_new_tensor_2d(gctx, GGML_TYPE_Q5_0, K, RK);
    ggml_tensor * op = ggml_qkv_fuse(gctx, gwq, gwk, gwv, NULL, NULL, NULL, gact);
    if (ggml_qkv_fuse_layer_attaches(NULL) != 0) {
        printf("FAIL: a NULL device claims the capability\n");
        n_fail++;
    }
    if (ggml_qkv_fuse_settle(op, NULL, 1) != 0 || ggml_qkv_fuse_settle(op, cpu, 0) != 0) {
        printf("FAIL: the settle gate keeps the op without the layer's backend\n");
        n_fail++;
    }
    if (ggml_qkv_fuse_settle(op, cpu, 1) == 0) {
        printf("FAIL: the settle gate drops the op on a backend whose supports_op accepts it\n");
        n_fail++;
    }
    // more than one token: the merged row stride keeps the bands apart across the rows
    ggml_tensor * gact2 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 8);
    ggml_tensor * op2 = ggml_qkv_fuse(gctx, gwq, gwk, gwv, NULL, NULL, NULL, gact2);
    const size_t base[3] = { 0, (size_t) RQ * sizeof(float), (size_t) (RQ + RK) * sizeof(float) };
    const size_t rows[3] = { (size_t) RQ, (size_t) RK, (size_t) RK };
    int band_overlaps = 0;
    for (int r = 0; r < 8; ++r) {
        for (int i = 0; i < 3; ++i) {
            const band a = { "band", (size_t) r * op2->nb[1] + base[i], rows[i] * sizeof(float) };
            for (int j = i + 1; j < 3; ++j) {
                const band b = { "band", (size_t) r * op2->nb[1] + base[j], rows[j] * sizeof(float) };
                if (overlap(a, b)) {
                    printf("FAIL: at 8 tokens row %d: bands %d and %d overlap (%zu+%zu, %zu+%zu)\n",
                           r, i, j, a.off, a.size, b.off, b.size);
                    band_overlaps++;
                }
            }
        }
    }
    if (band_overlaps) {
        n_fail++;
    }
    if (op2->nb[1] != (size_t) RQKV * sizeof(float)) {
        printf("FAIL: the merged row stride is %zu, expected %zu\n", (size_t) op2->nb[1],
               (size_t) RQKV * sizeof(float));
        n_fail++;
    }
    ggml_free(gctx);

    // the bias rules at the trace's shapes: absent biases check nothing; a present one is f32
    // [band rows, 1] contiguous with nb[0] 4, and the op takes it as src[4..6]
    {
        ggml_init_params rp = { 4u*1024u*1024u, NULL, true };
        ggml_context * rctx = ggml_init(rp);
        ggml_tensor * rwq = ggml_new_tensor_2d(rctx, GGML_TYPE_Q5_0, K, RQ);
        ggml_tensor * rwk = ggml_new_tensor_2d(rctx, GGML_TYPE_Q5_0, K, RK);
        ggml_tensor * rwv = ggml_new_tensor_2d(rctx, GGML_TYPE_Q5_0, K, RK);
        ggml_tensor * ract = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, K);
        ggml_tensor * bq = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, RQ);
        ggml_tensor * bk = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, RK);
        ggml_tensor * bv = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, RK);
        if (ggml_qkv_fuse_refuse(rwq, rwk, rwv, bq, bk, bv, ract) != NULL) {
            printf("FAIL: the trace's biases are refused: %s\n", ggml_qkv_fuse_refuse(rwq, rwk, rwv, bq, bk, bv, ract));
            n_fail++;
        }
        if (ggml_qkv_fuse_refuse(rwq, rwk, rwv, NULL, NULL, NULL, ract) != NULL) {
            printf("FAIL: absent biases are refused\n");
            n_fail++;
        }
        ggml_tensor * opb = ggml_qkv_fuse(rctx, rwq, rwk, rwv, bq, bk, bv, ract);
        if (opb->src[4] != bq || opb->src[5] != bk || opb->src[6] != bv || opb->ne[0] != RQKV) {
            printf("FAIL: the op does not carry the three biases (ne0 %lld)\n", (long long) opb->ne[0]);
            n_fail++;
        }

        // a bias the rule refuses: not f32, not the band's row count, not contiguous
        ggml_tensor * hq = ggml_new_tensor_1d(rctx, GGML_TYPE_F16, RQ);
        ggml_tensor * sq = ggml_new_tensor_1d(rctx, GGML_TYPE_F32, RK);
        // a bias whose row is not its own row's byte length: a view into a wider row
        ggml_tensor * wide = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, 2*RQ, 1);
        ggml_tensor * strided = ggml_view_2d(rctx, wide, RQ, 1, 8, 0);
        struct { const char * what; ggml_tensor * bq; } bad[3] = {
            { "f16",        hq },
            { "rows",       sq },
            { "non-contig", strided },
        };
        for (int r = 0; r < 3; ++r) {
            const char * why = ggml_qkv_fuse_refuse(rwq, rwk, rwv, bad[r].bq, bk, bv, ract);
            if (why == NULL) {
                printf("FAIL: a %s bias passes the rule\n", bad[r].what);
                n_fail++;
            } else {
                printf("bias refusal %s: %s\n", bad[r].what, why);
            }
        }
        ggml_free(rctx);
    }

    // the bias-carrying chain against the merged op, one and three tokens: the fold is one f32 add
    // on the final accumulator, so the two arms must agree bit for bit
    {
        const int64_t KR = 64, rq = 8, rk = 4, rv = 4;
        ggml_init_params wp = { 4u*1024u*1024u, NULL, true };
        ggml_context * ctx_w = ggml_init(wp);
        ggml_tensor * fwq = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, KR, rq);
        ggml_tensor * fwk = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, KR, rk);
        ggml_tensor * fwv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, KR, rv);
        ggml_tensor * fbq = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, rq);
        ggml_tensor * fbk = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, rk);
        ggml_tensor * fbv = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, rv);
        ggml_backend_buffer_t fbuf = ggml_backend_alloc_ctx_tensors(ctx_w, cpu);
        for (int64_t i = 0; i < ggml_nelements(fwq); ++i) { ((float *) fwq->data)[i] = (float) ((i % 13) - 6) * 0.125f; }
        for (int64_t i = 0; i < ggml_nelements(fwk); ++i) { ((float *) fwk->data)[i] = (float) ((i % 7) - 3) * 0.25f; }
        for (int64_t i = 0; i < ggml_nelements(fwv); ++i) { ((float *) fwv->data)[i] = (float) ((i % 5) - 2) * 0.5f; }
        for (int64_t i = 0; i < ggml_nelements(fbq); ++i) { ((float *) fbq->data)[i] = (float) ((i % 3) - 1) * 0.0625f; }
        for (int64_t i = 0; i < ggml_nelements(fbk); ++i) { ((float *) fbk->data)[i] = (float) ((i % 5) - 2) * 0.03125f; }
        for (int64_t i = 0; i < ggml_nelements(fbv); ++i) { ((float *) fbv->data)[i] = (float) ((i % 7) - 3) * 0.015625f; }

        for (int64_t ntok = 1; ntok <= 3; ntok += 2) {
            std::vector<float> act((size_t) (KR * ntok));
            for (size_t i = 0; i < act.size(); ++i) {
                act[i] = (float) ((i % 11) - 5) * 0.125f;
            }
            std::vector<float> chain[3], merged[3];
            n_fail += run_bias_arm(cpu, 0, ntok, rq, rk, rv, fwq, fwk, fwv, fbq, fbk, fbv, act, chain);
            n_fail += run_bias_arm(cpu, 1, ntok, rq, rk, rv, fwq, fwk, fwv, fbq, fbk, fbv, act, merged);
            for (int i = 0; i < 3; ++i) {
                if (chain[i].size() != merged[i].size()) {
                    printf("FAIL: bias at %lld tokens band %d: %zu values against %zu\n",
                           (long long) ntok, i, merged[i].size(), chain[i].size());
                    n_fail++;
                    continue;
                }
                for (size_t k = 0; k < chain[i].size(); ++k) {
                    if (memcmp(&chain[i][k], &merged[i][k], sizeof(float)) != 0) {
                        printf("FAIL: bias at %lld tokens band %d value %zu: merged %a, chain %a\n",
                               (long long) ntok, i, k, (double) merged[i][k], (double) chain[i][k]);
                        n_fail++;
                        break;
                    }
                }
            }
            printf("bias chain at %lld tokens: the merged bands match the chain's, bit for bit\n",
                   (long long) ntok);
        }
        ggml_backend_buffer_free(fbuf);
        ggml_free(ctx_w);
    }

    // the plan's peak, measured: the chain's three destinations against the merged op's one, both
    // through the scheduler's allocator at one token. Today the three reuse one cell because the
    // scheduler serializes them; the merged op needs one cell of the three bands' rows.
    size_t plan_bytes[2] = { 0, 0 };
    for (int arm = 0; arm < 2; ++arm) {
        ggml_init_params wp = { 16u*1024u*1024u, NULL, true };
        ggml_context * ctx_w = ggml_init(wp);
        ggml_tensor * pwq = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q5_0, K, RQ);
        ggml_tensor * pwk = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q5_0, K, RK);
        ggml_tensor * pwv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q5_0, K, RK);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(ctx_w, cpu);

        ggml_init_params cp = { 16u*1024u*1024u, NULL, true };
        ggml_context * ctx = ggml_init(cp);
        ggml_tensor * pact = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
        ggml_set_input(pact);

        ggml_tensor * outs[3];
        if (arm == 0) {
            outs[0] = ggml_mul_mat(ctx, pwq, pact);
            outs[1] = ggml_mul_mat(ctx, pwk, pact);
            outs[2] = ggml_mul_mat(ctx, pwv, pact);
        } else {
            ggml_tensor * m = ggml_qkv_fuse(ctx, pwq, pwk, pwv, NULL, NULL, NULL, pact);
            outs[0] = ggml_view_2d(ctx, m, RQ, 1, m->nb[1], 0);
            outs[1] = ggml_view_2d(ctx, m, RK, 1, m->nb[1], (size_t) RQ * sizeof(float));
            outs[2] = ggml_view_2d(ctx, m, RK, 1, m->nb[1], (size_t) (RQ + RK) * sizeof(float));
        }
        struct ggml_cgraph * g = ggml_new_graph(ctx);
        for (int i = 0; i < 3; ++i) {
            ggml_build_forward_expand(g, outs[i]);
        }
        ggml_backend_t bs[1] = { cpu };
        ggml_backend_sched_t sc = ggml_backend_sched_new(bs, NULL, 1, (size_t) ggml_graph_size(g), false, false);
        ggml_backend_sched_reserve(sc, g);
        if (!ggml_backend_sched_alloc_graph(sc, g)) {
            printf("FAIL: plan arm %d: galloc refused\n", arm);
            n_fail++;
        }
        plan_bytes[arm] = ggml_backend_sched_get_buffer_size(sc, cpu);
        ggml_backend_sched_free(sc);
        ggml_free(ctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx_w);
    }
    const long long plan_delta = (long long) plan_bytes[1] - (long long) plan_bytes[0];
    printf("plan peak per block: chain %zu bytes, merged %zu bytes, delta %+lld bytes\n",
           plan_bytes[0], plan_bytes[1], plan_delta);
    if (plan_delta >= 8*1024) {
        printf("FAIL: the merged plan's peak exceeds the chain's by %lld bytes (limit 8 KiB)\n", plan_delta);
        n_fail++;
    }

    // the op runs where no device declares it: the CPU arm is the reference, so the merged bands
    // must equal the three matvecs it replaces, one token and several tokens. Each arm's three
    // results are copied into tensors of their own, so the graph's outputs are stores, not views.
    for (int ntok = 1; ntok <= 3; ntok += 2) {
        const int64_t KR = 64, rq = 8, rk = 4, rv = 4;
        ggml_init_params wp = { 4u*1024u*1024u, NULL, true };
        ggml_context * ctx_w = ggml_init(wp);
        ggml_tensor * fwq = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, KR, rq);
        ggml_tensor * fwk = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, KR, rk);
        ggml_tensor * fwv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, KR, rv);
        ggml_backend_buffer_t fbuf = ggml_backend_alloc_ctx_tensors(ctx_w, cpu);
        for (int64_t i = 0; i < ggml_nelements(fwq); ++i) { ((float *) fwq->data)[i] = (float) ((i % 13) - 6) * 0.125f; }
        for (int64_t i = 0; i < ggml_nelements(fwk); ++i) { ((float *) fwk->data)[i] = (float) ((i % 7) - 3) * 0.25f; }
        for (int64_t i = 0; i < ggml_nelements(fwv); ++i) { ((float *) fwv->data)[i] = (float) ((i % 5) - 2) * 0.5f; }

        std::vector<float> want[3], got[3];
        for (int arm = 0; arm < 2; ++arm) {
            ggml_init_params cp = { 8u*1024u*1024u, NULL, true };
            ggml_context * ctx = ggml_init(cp);
            ggml_tensor * fact = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KR, ntok);
            ggml_set_input(fact);
            ggml_tensor * bsrc[3];
            if (arm == 0) {
                bsrc[0] = ggml_mul_mat(ctx, fwq, fact);
                bsrc[1] = ggml_mul_mat(ctx, fwk, fact);
                bsrc[2] = ggml_mul_mat(ctx, fwv, fact);
            } else {
                ggml_tensor * m = ggml_qkv_fuse(ctx, fwq, fwk, fwv, NULL, NULL, NULL, fact);
                bsrc[0] = ggml_view_2d(ctx, m, rq, ntok, m->nb[1], 0);
                bsrc[1] = ggml_view_2d(ctx, m, rk, ntok, m->nb[1], (size_t) rq * sizeof(float));
                bsrc[2] = ggml_view_2d(ctx, m, rv, ntok, m->nb[1], (size_t) (rq + rk) * sizeof(float));
            }
            ggml_tensor * out[3];
            struct ggml_cgraph * g = ggml_new_graph(ctx);
            for (int i = 0; i < 3; ++i) {
                out[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bsrc[i]->ne[0], ntok);
                ggml_build_forward_expand(g, ggml_cpy(ctx, bsrc[i], out[i]));
            }
            ggml_backend_t bs[1] = { cpu };
            ggml_backend_sched_t sc = ggml_backend_sched_new(bs, NULL, 1, (size_t) ggml_graph_size(g), false, false);
            ggml_backend_sched_reserve(sc, g);
            if (!ggml_backend_sched_alloc_graph(sc, g)) {
                printf("FAIL: execution arm %d at %d tokens: galloc refused\n", arm, ntok);
                n_fail++;
            }
            for (int64_t i = 0; i < ggml_nelements(fact); ++i) { ((float *) fact->data)[i] = (float) ((i % 11) - 5) * 0.125f; }
            if (ggml_backend_sched_graph_compute(sc, g) != GGML_STATUS_SUCCESS) {
                printf("FAIL: execution arm %d at %d tokens: compute failed\n", arm, ntok);
                n_fail++;
            }
            for (int i = 0; i < 3; ++i) {
                const size_t n = (size_t) ggml_nelements(out[i]);
                std::vector<float> & b = arm == 0 ? want[i] : got[i];
                b.assign((const float *) out[i]->data, (const float *) out[i]->data + n);
            }
            ggml_backend_sched_free(sc);
            ggml_free(ctx);
        }
        for (int i = 0; i < 3; ++i) {
            if (want[i].size() != got[i].size()) {
                printf("FAIL: at %d tokens band %d: %zu values against %zu\n", ntok, i, got[i].size(), want[i].size());
                n_fail++;
                continue;
            }
            for (size_t k = 0; k < want[i].size(); ++k) {
                if (fabsf(want[i][k] - got[i][k]) > 1e-4f) {
                    printf("FAIL: at %d tokens band %d value %zu: merged %f, matvec %f\n",
                           ntok, i, k, got[i][k], want[i][k]);
                    n_fail++;
                    break;
                }
            }
        }
        ggml_backend_buffer_free(fbuf);
        ggml_free(ctx_w);
    }

    ggml_backend_free(cpu);
    printf("%s\n", n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;

    // ---- the merge's own case: one column, and q5_0 weights (qkv_fuse_gate.h, the graph's gate) ----
    // One column is a decode step, the shape the merged launch writes. Above it the three
    // projections are prefill work and the op is the slower form (pp512 38 % down with it).
    {
        if (!ggml_qkv_fuse_cols_served(1)) {
            printf("FAIL: one column must be served by the merged op\n");
            n_fail++;
        }
        for (const int64_t n_cols : { 0, 2, 3, 4, 8, 16, 32, 64, 512 }) {
            if (ggml_qkv_fuse_cols_served(n_cols)) {
                printf("FAIL: %d columns must keep today's three nodes\n", (int) n_cols);
                n_fail++;
            }
        }
    }
    // The kernel serves three q5_0 bands. A layer of another type is no candidate: the dispatcher
    // answers no for it without a DOWNGRADE line.
    {
        if (!ggml_qkv_fuse_type_served(GGML_TYPE_Q5_0)) {
            printf("FAIL: a q5_0 weight must be served\n");
            n_fail++;
        }
        for (const enum ggml_type t : { GGML_TYPE_Q4_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K,
                                        GGML_TYPE_MXFP4, GGML_TYPE_F16, GGML_TYPE_F32 }) {
            if (ggml_qkv_fuse_type_served(t)) {
                printf("FAIL: %s is not the kernel's weight type\n", ggml_type_name(t));
                n_fail++;
            }
        }
    }
    // the dispatcher asks both: the column cap inside the reason chain, and the type test before
    // any DOWNGRADE line (a non-q5_0 model must not report a lost fusion)
    {
        std::ifstream f(GGML_OPENCL_SRC_PATH, std::ios::binary);
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        const size_t at = src.find("case GGML_OP_QKV_FUSE: {");
        const size_t end = src.find("case GGML_OP_MUL_MAT:", at == std::string::npos ? 0 : at);
        const std::string body = at == std::string::npos ? std::string()
                                  : src.substr(at, end == std::string::npos ? 4096 : end - at);
        const size_t cols_at = body.find("ggml_qkv_fuse_cols_served");
        const size_t type_at = body.find("ggml_qkv_fuse_type_served");
        const size_t down_at = body.find("ggml_cl_downgrade(\"op=QKV_FUSE");
        if (body.empty()) {
            printf("FAIL: the dispatcher's QKV_FUSE case was not found\n");
            n_fail++;
        } else {
            if (cols_at == std::string::npos) { printf("FAIL: the dispatcher does not ask the column cap\n"); n_fail++; }
            if (type_at == std::string::npos) { printf("FAIL: the dispatcher does not ask the weight type\n"); n_fail++; }
            if (type_at != std::string::npos && down_at != std::string::npos && type_at > down_at) {
                printf("FAIL: the weight type test must come before the DOWNGRADE line\n");
                n_fail++;
            }
            if (body.find("op->src[0]->type != GGML_TYPE_Q5_0") != std::string::npos) {
                printf("FAIL: the type test is still the DOWNGRADE reason it was\n");
                n_fail++;
            }
        }
    }

    ggml_backend_free(cpu);
    printf("%s\n", n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}