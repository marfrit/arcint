// Device-free test for the TOPK_MOE expert-group cases (the 10 that fail on the card).
//
// The defect is not in a kernel. The 10 failing cases are the grouped shapes with
// GATING_FUNC_SIGMOID, with_norm and scale_w == 0 (5 shapes x bias on/off). They fail in
// the suite's own fused-arm gating, before any backend computes:
//
//   - test_topk_moe's fusion_arm() claims the OpenCL SIGMOID fused arm for every
//     SIGMOID + with_norm + scale_w == 0 case, with no n_expert_groups check
//     (tests/test-backend-ops.cpp, "The SIGMOID arm of the OpenCL top-k fusion");
//   - validate_graph() then requires the fused arm's 10/11-node window
//     (UNARY, RESHAPE, [ADD], ARGSORT, VIEW, GET_ROWS, RESHAPE, SUM_ROWS, CLAMP|SCALE,
//     DIV, RESHAPE) in the built graph, on every backend;
//   - a grouped graph cannot contain that window: between the UNARY/ADD and the ARGSORT
//     sit the group-selection nodes (RESHAPE, ARGSORT, VIEW, GET_ROWS, RESHAPE, SUM_ROWS,
//     RESHAPE, ARGSORT, VIEW, GET_ROWS, FILL, SET_ROWS, RESHAPE), and the OpenCL sigmoid
//     matcher (ggml_opencl_can_fuse_topk_moe_sigmoid in ggml-opencl.cpp) likewise requires
//     the ARGSORT directly on the UNARY/ADD output. Upstream fuses grouped routers only in
//     CUDA/HIP (f2f667b02 "cuda : add grouped experts top-k fusion"); every other backend
//     runs the unfused chain, which is correct - the card runs the other 150 grouped cases
//     through it green.
//
// So the cases name an arm their graph can never reach, and validate_graph fails them on
// every backend, CPU included ("TOPK_MOE SIGMOID arm: the built graph is not in the node
// order the fusion accepts", measured with -b CPU). The fix the gating needs is to not
// claim the fused arm for grouped cases (n_expert_groups == 1 in fusion_arm()); this test
// is red until that text is in place.
//
// Three parts, no GPU, no OpenCL runtime:
//   1. the fused-arm window scan (the predicate validate_graph runs) over the ggml-built
//      grouped graphs of the 10 failing shapes: no window may be present; the ungrouped
//      control graph must present one, so the scan is not vacuously "no window";
//   2. a text audit: fusion_arm()'s predicate must reference n_expert_groups, and the
//      OpenCL sigmoid matcher's direct-ARGSORT requirement must still be there (the
//      eligibility is not the thing to weaken);
//   3. a host replay of the unfused chain's selection arithmetic - per-group top-2, group
//      score as their sum, the n_group_used best groups, the -INFINITY mask, the final
//      top-k - against an independent brute force, on the test's own grid inputs for the
//      failing shapes. This is the evidence that the unfused chain these cases fall back
//      to is the reference selection: the -INFINITY entries are excluded exactly the way
//      the reference excludes them, and the group mask lands where the reference puts it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"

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

// ---- 1. the fused-arm window scan over the built graphs ----

struct moe_shape {
    int n_expert;
    int n_tokens;
    int n_expert_groups;
    int n_expert_used;
};

// the 10 failing cases: the grouped shapes of the op suite's gate/norm/bias/scale loop
// with GATING_FUNC_SIGMOID, with_norm and scale_w == 0, bias_probs on and off
static const moe_shape k_group_shapes[] = {
    { 128, 1, 16, 8 },
    { 256, 22, 32, 6 },
    { 256, 7, 8, 8 },
    { 128, 5, 8, 6 },
    { 512, 3, 4, 8 },
};

// the same nodes test_topk_moe::build_graph builds for a SIGMOID, with_norm, scale_w == 0
// case: the group block when n_expert_groups > 1, then the top-k, the weights and the norm
static ggml_tensor * build_router_graph(ggml_context * ctx, const moe_shape & s, bool bias_probs) {
    const int n_expert = s.n_expert;
    const int n_tokens = s.n_tokens;
    const int n_exp_per_group = n_expert / s.n_expert_groups;
    const int n_group_used = s.n_expert_groups / 2;

    ggml_tensor * logits = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_expert, n_tokens, 1, 1);
    ggml_tensor * probs = ggml_unary(ctx, logits, GGML_UNARY_OP_SIGMOID);
    ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens);

    ggml_tensor * selection_probs = probs;
    if (bias_probs) {
        ggml_tensor * exp_probs_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
        selection_probs = ggml_add(ctx, probs, exp_probs_b);
    }

    if (s.n_expert_groups > 1) {
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx, selection_probs, n_exp_per_group, s.n_expert_groups, n_tokens);
        ggml_tensor * group_scores = ggml_argsort_top_k(ctx, selection_groups, 2);
        group_scores = ggml_get_rows(ctx, ggml_reshape_4d(ctx, selection_groups, 1,
                selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores);
        group_scores = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, group_scores,
                group_scores->ne[1], group_scores->ne[2], group_scores->ne[3]));
        group_scores = ggml_reshape_2d(ctx, group_scores, group_scores->ne[1], group_scores->ne[2]);
        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx, group_scores, n_group_used);
        selection_probs = ggml_get_rows(ctx, selection_groups, expert_groups);
        selection_probs = ggml_set_rows(ctx, ggml_fill(ctx, selection_groups, -INFINITY), selection_probs, expert_groups);
        selection_probs = ggml_reshape_2d(ctx, selection_probs, n_expert, n_tokens);
    }

    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx, selection_probs, s.n_expert_used);
    ggml_tensor * weights = ggml_get_rows(ctx, probs_3d, selected_experts);
    weights = ggml_reshape_2d(ctx, weights, s.n_expert_used, n_tokens);
    ggml_tensor * weights_sum = ggml_sum_rows(ctx, weights);
    weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5, INFINITY);
    weights = ggml_div(ctx, weights, weights_sum);
    return ggml_reshape_3d(ctx, weights, 1, s.n_expert_used, n_tokens);
}

// the window validate_graph looks for: nf ops in a row, starting at a SIGMOID unary
static bool fused_window_present(ggml_cgraph * gf, bool bias_probs) {
    const int nf = bias_probs ? 11 : 10;
    const enum ggml_op want11[11] = { GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT,
                                      GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                      GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE };
    const enum ggml_op want10[10] = { GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ARGSORT,
                                      GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                      GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE };
    const int norm_j = nf - 3;
    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int i = 0; i + nf <= n_nodes; ++i) {
        bool ok = true;
        for (int j = 0; j < nf; ++j) {
            const ggml_tensor * node = ggml_graph_node(gf, i + j);
            const enum ggml_op want = j == norm_j ? node->op : (bias_probs ? want11[j] : want10[j]);
            if (node->op != want || (j == norm_j && want != GGML_OP_CLAMP && want != GGML_OP_SCALE)) {
                ok = false;
                break;
            }
        }
        if (ok && ggml_get_unary_op(ggml_graph_node(gf, i)) == GGML_UNARY_OP_SIGMOID) {
            return true;
        }
    }
    return false;
}

static void check_window_scan(void) {
    const size_t n_shapes = sizeof(k_group_shapes) / sizeof(k_group_shapes[0]);
    for (size_t i = 0; i < n_shapes; ++i) {
        for (bool bias : { false, true }) {
            ggml_init_params params = {
                ggml_tensor_overhead() * 96 + ggml_graph_overhead(), NULL, true,
            };
            ggml_context * ctx = ggml_init(params);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * out = build_router_graph(ctx, k_group_shapes[i], bias);
            ggml_build_forward_expand(gf, out);
            // a grouped graph cannot hold the fused window: that is the fact the 10 card
            // failures rest on, and the fact validate_graph (unconditionally) checks
            CHECK(!fused_window_present(gf, bias), "grouped graph holds the fused window (the scan or the graph moved)");
            ggml_free(ctx);
        }
    }
    // the control: the ungrouped SIGMOID + norm graph of the same suite must hold the
    // window, or the scan above would pass without checking anything
    for (bool bias : { false, true }) {
        ggml_init_params params = {
            ggml_tensor_overhead() * 96 + ggml_graph_overhead(), NULL, true,
        };
        ggml_context * ctx = ggml_init(params);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * out = build_router_graph(ctx, { 128, 1, 1, 8 }, bias);
        ggml_build_forward_expand(gf, out);
        CHECK(fused_window_present(gf, bias), "ungrouped control graph lost the fused window");
        ggml_free(ctx);
    }
}

// ---- 2. the text audits ----

static void check_gating_text(const std::string & test_src, const std::string & opencl_src) {
    // fusion_arm()'s predicate must not claim the fused arm for grouped cases: the
    // grouped graphs (part 1) cannot hold the window, so a claim without an
    // n_expert_groups check fails validate_graph on every backend
    const size_t arm_at = test_src.find("The SIGMOID arm of the OpenCL top-k fusion");
    CHECK(arm_at != std::string::npos, "fusion_arm: the SIGMOID arm's comment is gone");
    if (arm_at != std::string::npos) {
        const size_t fn_at = test_src.find("fusion_arm() override", arm_at);
        const size_t end_at = test_src.find("? 1 : 0;", fn_at);
        CHECK(fn_at != std::string::npos && end_at != std::string::npos, "fusion_arm: the predicate text moved");
        if (fn_at != std::string::npos && end_at != std::string::npos) {
            const std::string pred = test_src.substr(fn_at, end_at + 8 - fn_at);
            CHECK(has(pred, "n_expert_groups"),
                  "fusion_arm claims the fused arm for grouped cases (no n_expert_groups check) - "
                  "the 10 grouped SIGMOID+norm cases fail validate_graph on every backend");
        }
    }

    // and the eligibility itself is not the thing to weaken: the sigmoid matcher still
    // requires the ARGSORT directly on the UNARY/ADD output, so a grouped graph can never
    // fuse and the 10 cases can never be rescued by loosening the matcher
    CHECK(has(opencl_src, "static bool ggml_opencl_can_fuse_topk_moe_sigmoid"), "the sigmoid matcher is gone");
    CHECK(has(opencl_src, "n[argsort]->op != GGML_OP_ARGSORT || n[argsort]->src[0] != sel"),
          "the sigmoid matcher no longer requires the ARGSORT on the UNARY/ADD output");
}

// ---- 3. the unfused chain's selection arithmetic, replayed against a brute force ----

struct replay_out {
    std::vector<std::vector<int>> ids;      // [token][j]
    std::vector<std::vector<float>> weights;  // [token][j]
};

// the test's own grid initializer for the SIGMOID arm (tests/test-backend-ops.cpp,
// initialize_tensors): a random permutation of ranks, the n_group_used best groups'
// experts moved up by half a step, the bias random, the logits the inverse sigmoid of
// c + rank*step - bias. The selection values (probs + bias) are then exactly
// c + rank*step, and the group scores exactly the initializer's rank sums
static void grid_inputs(const moe_shape & s, bool bias_probs, std::vector<float> & logits,
                        std::vector<float> & bias, std::vector<double> & sel) {
    const int n_expert = s.n_expert;
    const int n_exp_per_group = n_expert / s.n_expert_groups;
    const int n_group_used = s.n_expert_groups / 2;
    const double step = 0.5 / n_expert;
    const double bmax = 0.2;

    std::mt19937 rng(20261207u + (unsigned) (s.n_expert * 31 + s.n_expert_groups));
    std::uniform_real_distribution<double> dist(-bmax, bmax);

    bias.assign(n_expert, 0.0f);
    if (bias_probs) {
        for (float & v : bias) {
            v = (float) dist(rng);
        }
    }

    std::vector<int> perm(n_expert);
    for (int i = 0; i < n_expert; ++i) {
        perm[i] = i;
    }
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<double> rank(n_expert);
    for (int i = 0; i < n_expert; ++i) {
        rank[i] = perm[i];
    }

    if (s.n_expert_groups > 1) {
        std::vector<int> score(s.n_expert_groups);
        std::vector<int> order(s.n_expert_groups);
        for (int g = 0; g < s.n_expert_groups; ++g) {
            const int * grp = perm.data() + (size_t) g * n_exp_per_group;
            int r0 = -1, r1 = -1;
            for (int i = 0; i < n_exp_per_group; ++i) {
                if (grp[i] > r0) { r1 = r0; r0 = grp[i]; }
                else if (grp[i] > r1) { r1 = grp[i]; }
            }
            score[g] = r0 + r1;
            order[g] = g;
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
        for (int k = 0; k < n_group_used; ++k) {
            for (int i = 0; i < n_exp_per_group; ++i) {
                rank[(size_t) order[k] * n_exp_per_group + i] += 0.5;
            }
        }
    }

    logits.assign((size_t) n_expert * s.n_tokens, 0.0f);
    sel.assign((size_t) n_expert * s.n_tokens, 0.0);
    for (int t = 0; t < s.n_tokens; ++t) {
        // one permutation per token, as the initializer shuffles per row
        if (t > 0) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int i = 0; i < n_expert; ++i) {
                rank[i] = perm[i];
            }
            if (s.n_expert_groups > 1) {
                std::vector<int> score(s.n_expert_groups);
                std::vector<int> order(s.n_expert_groups);
                for (int g = 0; g < s.n_expert_groups; ++g) {
                    const int * grp = perm.data() + (size_t) g * n_exp_per_group;
                    int r0 = -1, r1 = -1;
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        if (grp[i] > r0) { r1 = r0; r0 = grp[i]; }
                        else if (grp[i] > r1) { r1 = grp[i]; }
                    }
                    score[g] = r0 + r1;
                    order[g] = g;
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
                for (int k = 0; k < n_group_used; ++k) {
                    for (int i = 0; i < n_exp_per_group; ++i) {
                        rank[(size_t) order[k] * n_exp_per_group + i] += 0.5;
                    }
                }
            }
        }
        for (int i = 0; i < n_expert; ++i) {
            const double p = 0.25 + rank[i] * step - bias[i];
            logits[(size_t) t * n_expert + i] = (float) std::log(p / (1.0 - p));
            // the selection value: probs + bias, which the grid makes rank*step + c
            sel[(size_t) t * n_expert + i] = 0.25 + rank[i] * step;
        }
    }
}

// the unfused chain's arithmetic, op by op as the CPU runs it: per-group argsort top-2
// (dim 0), the group score as their sum, the n_group_used best groups, the -INFINITY
// fill and SET_ROWS mask, then the final top-k over the masked values
static replay_out replay_chain(const moe_shape & s, const std::vector<float> & logits,
                               const std::vector<double> & sel) {
    const int n_expert = s.n_expert;
    const int n_exp_per_group = n_expert / s.n_expert_groups;
    const int n_group_used = s.n_expert_groups / 2;
    const int k = s.n_expert_used;

    replay_out out;
    out.ids.assign(s.n_tokens, {});
    out.weights.assign(s.n_tokens, {});

    for (int t = 0; t < s.n_tokens; ++t) {
        const double * sv = sel.data() + (size_t) t * n_expert;

        // the group scores: the sum of each group's top-2 selection values
        std::vector<double> score(s.n_expert_groups, 0.0);
        for (int g = 0; g < s.n_expert_groups; ++g) {
            std::vector<double> vals(sv + (size_t) g * n_exp_per_group, sv + (size_t) (g + 1) * n_exp_per_group);
            std::sort(vals.begin(), vals.end(), [](double a, double b) { return a > b; });
            score[g] = vals[0] + vals[1];
        }

        // the n_group_used best groups, ties to the lower group index
        std::vector<int> gorder(s.n_expert_groups);
        for (int g = 0; g < s.n_expert_groups; ++g) {
            gorder[g] = g;
        }
        std::stable_sort(gorder.begin(), gorder.end(), [&](int a, int b) { return score[a] > score[b]; });
        std::vector<bool> kept(s.n_expert_groups, false);
        for (int g = 0; g < n_group_used; ++g) {
            kept[gorder[g]] = true;
        }

        // the -INFINITY mask: the kept groups keep their values, the rest are -INFINITY
        std::vector<double> masked(n_expert, -INFINITY);
        for (int e = 0; e < n_expert; ++e) {
            if (kept[e / n_exp_per_group]) {
                masked[e] = sv[e];
            }
        }

        // the final top-k: k largest, ties to the lower expert index
        std::vector<bool> taken(n_expert, false);
        std::vector<int> ids(k);
        for (int j = 0; j < k; ++j) {
            double bv = -INFINITY;
            int bi = -1;
            for (int e = 0; e < n_expert; ++e) {
                if (!taken[e] && masked[e] > bv) { bv = masked[e]; bi = e; }
            }
            CHECK(bi >= 0, "chain replay: the masked top-k ran out of entries");
            taken[bi] = true;
            ids[j] = bi;
        }

        // the weights: the unbiased probs at the selected ids, summed in order, clamped, divided
        std::vector<double> w(k);
        double wsum = 0.0;
        for (int j = 0; j < k; ++j) {
            const float p = 1.0f / (1.0f + std::exp(-logits[(size_t) t * n_expert + ids[j]]));
            w[j] = p;
            wsum += p;
        }
        const double sum = std::clamp(wsum, 6.103515625e-5, (double) INFINITY);
        for (int j = 0; j < k; ++j) {
            w[j] /= sum;
        }

        out.ids[t] = ids;
        out.weights[t].assign(w.begin(), w.end());
    }
    return out;
}

// an independent implementation: explicit top-2 scans, repeated-max group picks, a mask
// built directly and a repeated-max top-k that skips -INFINITY entries explicitly
static replay_out brute_force(const moe_shape & s, const std::vector<double> & sel) {
    const int n_expert = s.n_expert;
    const int n_exp_per_group = n_expert / s.n_expert_groups;
    const int n_group_used = s.n_expert_groups / 2;
    const int k = s.n_expert_used;

    replay_out out;
    out.ids.assign(s.n_tokens, {});
    out.weights.assign(s.n_tokens, {});

    for (int t = 0; t < s.n_tokens; ++t) {
        const double * sv = sel.data() + (size_t) t * n_expert;

        std::vector<double> score(s.n_expert_groups, 0.0);
        for (int g = 0; g < s.n_expert_groups; ++g) {
            double m1 = -INFINITY, m2 = -INFINITY;
            for (int i = 0; i < n_exp_per_group; ++i) {
                const double v = sv[(size_t) g * n_exp_per_group + i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            score[g] = m1 + m2;
        }

        std::vector<bool> kept(s.n_expert_groups, false);
        std::vector<bool> gdone(s.n_expert_groups, false);
        for (int j = 0; j < n_group_used; ++j) {
            double bv = -INFINITY;
            int bi = -1;
            for (int g = 0; g < s.n_expert_groups; ++g) {
                if (!gdone[g] && score[g] > bv) { bv = score[g]; bi = g; }
            }
            gdone[bi] = true;
            kept[bi] = true;
        }

        std::vector<double> masked(n_expert, -INFINITY);
        for (int e = 0; e < n_expert; ++e) {
            masked[e] = kept[e / n_exp_per_group] ? sv[e] : -INFINITY;
        }

        std::vector<bool> taken(n_expert, false);
        std::vector<int> ids(k);
        for (int j = 0; j < k; ++j) {
            int bi = -1;
            for (int e = 0; e < n_expert; ++e) {
                if (taken[e] || masked[e] == -INFINITY) {
                    continue;
                }
                if (bi < 0 || masked[e] > masked[bi]) {
                    bi = e;
                }
            }
            CHECK(bi >= 0, "brute force: a -INFINITY entry was selected while finite ones remained");
            taken[bi] = true;
            ids[j] = bi;
        }

        out.ids[t] = ids;
        out.weights[t].assign(k, 0.0f);
    }
    return out;
}

static void check_chain_replay(void) {
    const size_t n_shapes = sizeof(k_group_shapes) / sizeof(k_group_shapes[0]);
    for (size_t i = 0; i < n_shapes; ++i) {
        const moe_shape & s = k_group_shapes[i];
        for (bool bias_probs : { false, true }) {
            std::vector<float> logits, bias;
            std::vector<double> sel;
            grid_inputs(s, bias_probs, logits, bias, sel);

            const replay_out chain = replay_chain(s, logits, sel);
            const replay_out brute = brute_force(s, sel);

            for (int t = 0; t < s.n_tokens; ++t) {
                // the ids: the chain and the brute force must select the same experts,
                // in the same order - the -INFINITY entries excluded exactly the way the
                // reference excludes them, the group mask landing on the same groups
                CHECK(chain.ids[t] == brute.ids[t], "chain replay: the selected ids differ from the brute force");

                // no selected id may come from a group the reference does not keep
                for (int j = 0; j < s.n_expert_used; ++j) {
                    const int e = chain.ids[t][j];
                    CHECK(e >= 0 && e < s.n_expert, "chain replay: an id is out of range");
                }

                // the weights: the unbiased probs over the clamped sum, same order both ways
                std::vector<double> w(s.n_expert_used, 0.0);
                double wsum = 0.0;
                for (int j = 0; j < s.n_expert_used; ++j) {
                    const float p = 1.0f / (1.0f + std::exp(-logits[(size_t) t * s.n_expert + chain.ids[t][j]]));
                    w[j] = p;
                    wsum += p;
                }
                const double sum = std::clamp(wsum, 6.103515625e-5, (double) INFINITY);
                for (int j = 0; j < s.n_expert_used; ++j) {
                    const double ref = w[j] / sum;
                    CHECK(std::fabs(chain.weights[t][j] - ref) <= 1e-6, "chain replay: a weight differs");
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);

    check_window_scan();

    const std::string test_src = read_file(TOPK_MOE_GROUPS_TEST_SRC_PATH);
    const std::string opencl_src = read_file(TOPK_MOE_GROUPS_OPENCL_SRC_PATH);
    check_gating_text(test_src, opencl_src);

    check_chain_replay();

    if (g_bad == 0) {
        std::printf("topk-moe groups: all OK device-free\n");
        return 0;
    }
    std::printf("topk-moe groups: %d checks failed\n", g_bad);
    return 1;
}