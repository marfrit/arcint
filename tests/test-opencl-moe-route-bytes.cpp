// The fused GPT-OSS routing arm's op-level byte compare, ON A DEVICE.
//
// The arm ggml_cl_moe_route_gptoss_fused runs the chain {ADD (the router bias over its logits), RESHAPE,
// ARGSORT (DESC), VIEW (the k ids), GET_ROWS (the k biased logits), RESHAPE, SOFT_MAX (over the k),
// RESHAPE} as one kernel and writes the two outputs the layer reads: the ids and the weights. The arm's
// contract is exactness against the ordinary ops path, node for node: the sort is argsort.cl's network,
// the gather reads the same biased tensor, and the softmax is softmax_4_f32.cl's arithmetic. This test
// runs the same chain with the arm (GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS=1) and without (0) and compares
// the ids and the weights BYTE for BYTE; a per-element tolerance would not be a check of this contract.
//
// Two processes, not two graphs in one: ggml_opencl_can_fuse_moe_route_gptoss keeps the knob's text in a
// function-local static, so a process takes one path for good. The parent execs this binary twice with
// --dump <file> <on|off>; each child sets the knob before the backend starts, runs both token counts and
// writes the ids and the weights raw, with a header that also carries how many expert columns of the sort
// buffer stayed untouched. The parent reads the two files back and compares them. This is also how the
// card A/B is run.
//
// The shapes are GPT-OSS 20B's router: hidden 2880, 32 experts, top-4, at one token (decode) and 20
// (prefill). The router logits come from the real MUL_MAT, fed one-hot so the matmul is exact (1.0*x is x
// and the zeros add nothing, so the logits are the gate row's bytes) and so the pattern below lands on the
// device unchanged. The bias is a real [32, 1] F32 tensor. The pattern holds two EXACT ties: a three-way
// tie over {1, 9, 17} at the top (all three are k ids) and a two-way tie {2, 10} below the cut; and one
// very close pair {5, 13}, 7.0625 against 7.0, whose higher member is the k-th id and whose lower member
// sits at the cut. The ties are the rule the kernel copies from argsort.cl: strict comparisons, so equal
// values never swap, and their ids stay in ascending index order. The pattern is f32-exact and f16-exact,
// so it survives the backend's f16 weight copy too; the test keeps the F32 weights anyway.
//
// Why the two paths are asserted by the sort buffer's columns, not by a log line: when the arm runs it
// skips ARGSORT altogether and writes only the k id columns of the sort buffer (the ids VIEW aliases it);
// when the ordinary path runs, argsort.cl writes every expert column of that buffer. A marker value left
// in columns k..31 therefore proves, in the device's own bytes, which path ran - and the byte compare
// then proves the arm wrote the ids and the weights the ordinary path writes. A trace name would only
// say what the graph loop intended; the marker says what the device did.
//
// Two related arms are turned off for this cell: the mm_bias arm (GGML_OPENCL_FUSE_MM_BIAS=0) would
// legally fold MUL_MAT + ADD and skip the ADD the routing arm's window starts at, and the F32 weights'
// f16 copy (GGML_OPENCL_F32W_F16=0) would round the router tensor. Neither is the arm under test; with
// them off the ADD is its own dispatch, as it is in the GPT-OSS layer this test measures.
//
// No device: the parent prints a skip line and exits 0, like the other test-opencl-* tools. On a device:
//   test-opencl-moe-route-bytes [-b <device>]
//     moe-route-bytes ids <n> equal|DIFFER, weights <n> equal|DIFFER[, first-diff ids @<off> (<hex> vs <hex>)]
// The dump file's header: "MRB1", the knob (1 on, 0 off), k, the two token counts, the two untouched-
// column counts, one spare word (8 uint32), then ids and weights for the first token count, then for the
// second, each k * tokens * 4 bytes.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>
#include <sys/wait.h>

static int g_bad = 0;
#define FAIL(...) do { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } while (0)

//------------------------------------------------------------------------------
// the pattern
//------------------------------------------------------------------------------

static const int64_t N_EMBD   = 2880;
static const int64_t N_EXPERT = 32;
static const int64_t N_TOP_K  = 4;

// the router's selection logits, before the bias: the tie trio, the close pair and the second tie
static float router_value(int64_t e) {
    if (e == 1 || e == 9 || e == 17) {
        return 8.0f;        // the exact tie at the top, all three are ids
    }
    if (e == 5) {
        return 7.0625f;     // the close pair's high member, the k-th id
    }
    if (e == 13) {
        return 7.0f;        // the close pair's low member, at the cut
    }
    if (e == 2 || e == 10) {
        return 6.0f;        // the exact tie below the cut
    }
    return 0.5f + (float) ((e * 11) % 32) / 32.0f;
}

// equal bias within each tied group, so the ties survive the ADD: e % 8 drives it
static float router_bias(int64_t e) {
    return 0.0625f * (float) ((e % 8) - 4);
}

// two token patterns by shift, so a row-stride copy error shows up: both stay f32 and f16 exact
static float router_shift(int64_t t) {
    return (t % 2) ? 0.5f : 0.0f;
}

//------------------------------------------------------------------------------
// the chain, as build_moe_ffn builds the GPT-OSS gating form
//------------------------------------------------------------------------------

struct layer {
    ggml_backend_t         backend = nullptr;
    ggml_context *         ctx     = nullptr;
    ggml_backend_buffer_t  buf     = nullptr;
    ggml_cgraph *          gf      = nullptr;

    ggml_tensor * gate    = nullptr;   // the router's MUL_MAT weight: [2880, 32]
    ggml_tensor * cur     = nullptr;   // the layer input: [2880, tokens], one-hot
    ggml_tensor * probs   = nullptr;   // the router logits: [32, tokens]
    ggml_tensor * bias    = nullptr;   // exp_probs_b: [32, 1]
    ggml_tensor * add     = nullptr;   // the biased logits, the arm's lead
    ggml_tensor * ids     = nullptr;   // the k-id VIEW over the argsort
    ggml_tensor * sort    = nullptr;   // the argsort's output: [32, tokens] i32
    ggml_tensor * soft    = nullptr;   // the weights over the k: [k, tokens]
    ggml_tensor * merge   = nullptr;   // the closing reshape: [1, k, tokens]
};

static bool build_layer(layer & L, int64_t n_tokens) {
    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc*/ true };
    L.ctx = ggml_init(params);
    if (L.ctx == nullptr) {
        FAIL("ggml_init");
        return false;
    }

    L.gate  = ggml_new_tensor_2d(L.ctx, GGML_TYPE_F32, N_EMBD, N_EXPERT);
    L.cur   = ggml_new_tensor_2d(L.ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
    L.probs = ggml_mul_mat(L.ctx, L.gate, L.cur);
    L.bias  = ggml_new_tensor_2d(L.ctx, GGML_TYPE_F32, N_EXPERT, 1);
    L.add   = ggml_add(L.ctx, L.probs, L.bias);
    L.ids   = ggml_argsort_top_k(L.ctx, L.add, (int) N_TOP_K);
    L.sort  = L.ids->src[0];

    // the graph's gather reads the biased tensor reshaped to a one-element row, as the layer's does
    ggml_tensor * table = ggml_reshape_3d(L.ctx, L.add, 1, N_EXPERT, n_tokens);
    ggml_tensor * rows  = ggml_get_rows(L.ctx, table, L.ids);
    ggml_tensor * krows = ggml_reshape_2d(L.ctx, rows, N_TOP_K, n_tokens);
    L.soft  = ggml_soft_max(L.ctx, krows);
    L.merge = ggml_reshape_3d(L.ctx, L.soft, 1, N_TOP_K, n_tokens);

    L.gf = ggml_new_graph(L.ctx);
    ggml_build_forward_expand(L.gf, L.merge);

    // the node order the arm's predicate pins: the router, the ADD lead, then the seven
    if (ggml_graph_n_nodes(L.gf) != 9) {
        FAIL("%lld tokens: the chain is %d nodes, not 9", (long long) n_tokens, ggml_graph_n_nodes(L.gf));
        return false;
    }
    if (ggml_graph_node(L.gf, 0)->op != GGML_OP_MUL_MAT || ggml_graph_node(L.gf, 1) != L.add) {
        FAIL("%lld tokens: the ADD is not the node the loop reaches after the router", (long long) n_tokens);
        return false;
    }

    L.buf = ggml_backend_alloc_ctx_tensors(L.ctx, L.backend);
    if (L.buf == nullptr) {
        FAIL("%lld tokens: tensor allocation [%s]", (long long) n_tokens, ggml_backend_name(L.backend));
        return false;
    }
    return true;
}

// the inputs: the gate holds each token's logits in its own row, cur is one-hot, the bias the real tensor
static bool fill_inputs(layer & L, int64_t n_tokens) {
    std::vector<float> gate_v((size_t) N_EMBD * N_EXPERT, 0.0f);
    for (int64_t e = 0; e < N_EXPERT; ++e) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            gate_v[(size_t) e * N_EMBD + t] = router_value(e) + router_shift(t);
        }
    }
    ggml_backend_tensor_set(L.gate, gate_v.data(), 0, gate_v.size() * sizeof(float));

    std::vector<float> cur_v((size_t) N_EMBD * n_tokens, 0.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        cur_v[(size_t) t * N_EMBD + t] = 1.0f;
    }
    ggml_backend_tensor_set(L.cur, cur_v.data(), 0, cur_v.size() * sizeof(float));

    std::vector<float> bias_v((size_t) N_EXPERT);
    for (int64_t e = 0; e < N_EXPERT; ++e) {
        bias_v[(size_t) e] = router_bias(e);
    }
    ggml_backend_tensor_set(L.bias, bias_v.data(), 0, bias_v.size() * sizeof(float));
    return true;
}

// a marker in every expert column of the sort buffer; the ids VIEW writes only columns 0..k-1
static const int32_t SORT_MARKER = 0x7e7e7e7e;
static void mark_sort(layer & L, int64_t n_tokens) {
    std::vector<int32_t> mark((size_t) N_EXPERT * n_tokens, SORT_MARKER);
    ggml_backend_tensor_set(L.sort, mark.data(), 0, mark.size() * sizeof(int32_t));
}

// one graph: the knob is the process's, set before the backend started
static bool compute(layer & L, int64_t n_tokens, bool fused) {
    const ggml_status st = ggml_backend_graph_compute(L.backend, L.gf);
    if (st != GGML_STATUS_SUCCESS) {
        FAIL("%lld tokens, %s path: graph compute: %s", (long long) n_tokens, fused ? "fused" : "ordinary",
             ggml_status_to_string(st));
        return false;
    }
    return true;
}

//------------------------------------------------------------------------------
// the read-back
//------------------------------------------------------------------------------

struct run_dump {
    int64_t n_tokens   = 0;
    int     marker_left = 0;                 // the sort columns k..31 still holding the marker
    std::vector<uint8_t> ids;                // k * tokens * 4: the VIEW's bytes, row-compact
    std::vector<uint8_t> weights;            // k * tokens * 4: the SOFT_MAX node's bytes
};

struct outcome {
    std::vector<uint8_t> sort;     // the argsort buffer, the ids' storage and the path marker
    std::vector<uint8_t> probs;    // the router logits, as the ADD's operand
};

static void read_out(layer & L, outcome & o) {
    o.sort.resize(ggml_nbytes(L.sort));
    ggml_backend_tensor_get(L.sort, o.sort.data(), 0, o.sort.size());
    o.probs.resize(ggml_nbytes(L.probs));
    ggml_backend_tensor_get(L.probs, o.probs.data(), 0, o.probs.size());
}

// the ids as the VIEW addresses them: the first k i32 of each sort row, packed row by row. The view
// keeps the sort's row stride, so the ids are not one contiguous run in the buffer.
static void take_ids(const outcome & o, int64_t n_tokens, std::vector<uint8_t> & ids) {
    const size_t row   = (size_t) N_EXPERT * sizeof(int32_t);
    const size_t k_row = (size_t) N_TOP_K * sizeof(int32_t);
    ids.resize(k_row * (size_t) n_tokens);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::memcpy(ids.data() + (size_t) t * k_row, o.sort.data() + (size_t) t * row, k_row);
    }
}

static void take_weights(layer & L, run_dump & r) {
    r.weights.resize(ggml_nbytes(L.soft));
    ggml_backend_tensor_get(L.soft, r.weights.data(), 0, r.weights.size());
}

// the expert columns the ids VIEW never covers, counted while they still hold the marker
static int marker_columns(const outcome & o, int64_t n_tokens) {
    int n = 0;
    int32_t v = 0;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = N_TOP_K; e < N_EXPERT; ++e) {
            std::memcpy(&v, o.sort.data() + ((size_t) t * N_EXPERT + e) * sizeof(int32_t), sizeof(v));
            if (v == SORT_MARKER) {
                ++n;
            }
        }
    }
    return n;
}

static int all_columns(int64_t n_tokens) {
    return (int) ((N_EXPERT - N_TOP_K) * n_tokens);
}

static int32_t id_at(const std::vector<uint8_t> & ids, int64_t t, int64_t j) {
    int32_t v = 0;
    std::memcpy(&v, ids.data() + ((size_t) t * N_TOP_K + j) * sizeof(int32_t), sizeof(v));
    return v;
}

static float weight_at(const std::vector<uint8_t> & w, int64_t t, int64_t j) {
    float v = 0.0f;
    std::memcpy(&v, w.data() + ((size_t) t * N_TOP_K + j) * sizeof(float), sizeof(v));
    return v;
}

// the pattern landed: the special experts read back as designed, so a tie killed by a precision change
// is said here, not read as a routing difference
static bool check_pattern(const outcome & o, int64_t n_tokens) {
    static const int64_t specials[] = { 1, 9, 17, 5, 13, 2, 10 };
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e : specials) {
            float v = 0.0f;
            std::memcpy(&v, o.probs.data() + ((size_t) t * N_EXPERT + e) * sizeof(float), sizeof(v));
            const float want = router_value(e) + router_shift(t);
            if (v != want) {
                FAIL("%lld tokens: the router logits did not land: expert %lld reads %.9g, the pattern %.9g",
                     (long long) n_tokens, (long long) e, v, want);
                return false;
            }
        }
    }
    return true;
}

// the ordinary path's ids: the tie trio ascending (equal values never swap), then the close pair's high
// member; the tie's weights are bit-equal because equal logits take the same exp
static bool check_reference(const run_dump & r) {
    if (r.marker_left != 0) {
        FAIL("%lld tokens: the ordinary path left %d expert columns as set, so the ARGSORT did not run",
             (long long) r.n_tokens, r.marker_left);
        return false;
    }
    for (int64_t t = 0; t < r.n_tokens; ++t) {
        const int32_t want[] = { 1, 9, 17, 5 };
        for (int j = 0; j < 4; ++j) {
            const int32_t got = id_at(r.ids, t, j);
            if (got != want[j]) {
                FAIL("%lld tokens, row %lld: id %d is %d, the tie rule gives %d",
                     (long long) r.n_tokens, (long long) t, j, got, want[j]);
                return false;
            }
        }
        if (weight_at(r.weights, t, 0) != weight_at(r.weights, t, 1) ||
            weight_at(r.weights, t, 0) != weight_at(r.weights, t, 2)) {
            FAIL("%lld tokens, row %lld: the tied trio's weights %g %g %g are not bit-equal",
                 (long long) r.n_tokens, (long long) t, weight_at(r.weights, t, 0), weight_at(r.weights, t, 1),
                 weight_at(r.weights, t, 2));
            return false;
        }
    }
    std::printf("moe-route-bytes %lld tokens: tie ids 1, 9, 17 ascending, their weights bit-equal; "
                "close pair 5 vs 13 split at the cut; the ordinary path wrote all %lld sort columns\n",
                (long long) r.n_tokens, (long long) N_EXPERT);
    return true;
}

//------------------------------------------------------------------------------
// the byte compare
//------------------------------------------------------------------------------

static bool first_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, size_t * off) {
    if (a.size() != b.size()) {
        *off = a.size() < b.size() ? a.size() : b.size();
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            *off = i;
            return false;
        }
    }
    return true;
}

static void print_line(const run_dump & off, const run_dump & on) {
    size_t off_i = 0, off_w = 0;
    const bool ids_eq = first_diff(off.ids, on.ids, &off_i);
    const bool w_eq   = first_diff(off.weights, on.weights, &off_w);

    std::printf("moe-route-bytes ids %zu %s, weights %zu %s", off.ids.size(), ids_eq ? "equal" : "DIFFER",
                off.weights.size(), w_eq ? "equal" : "DIFFER");
    if (!ids_eq) {
        std::printf(", first-diff ids @%zu (%02x vs %02x)", off_i, off.ids[off_i], on.ids[off_i]);
    }
    if (!w_eq) {
        std::printf("%sfirst-diff weights @%zu (%02x vs %02x)", ids_eq ? ", " : " ", off_w,
                    off.weights[off_w], on.weights[off_w]);
    }
    std::printf("\n");
}

//------------------------------------------------------------------------------
// the dump file
//------------------------------------------------------------------------------

static const uint32_t DUMP_MAGIC = 0x3142524d;   // "MRB1", little-endian
static const size_t   DUMP_WORDS = 8;            // the header: magic, knob, k, tokens[2], left[2], spare

// one section: k * tokens * 4 bytes of ids or weights
static bool read_section(std::FILE * f, int64_t n_tokens, std::vector<uint8_t> & v) {
    const size_t n = (size_t) N_TOP_K * (size_t) n_tokens * sizeof(int32_t);
    v.resize(n);
    return std::fread(v.data(), 1, n, f) == n;
}

// the child writes: one process, one knob, both token counts
static bool write_dump(const char * path, bool fused, const run_dump & first, const run_dump & second) {
    std::FILE * f = std::fopen(path, "wb");
    if (f == nullptr) {
        FAIL("cannot write %s", path);
        return false;
    }
    const uint32_t head[DUMP_WORDS] = {
        DUMP_MAGIC, fused ? 1u : 0u, (uint32_t) N_TOP_K,
        (uint32_t) first.n_tokens, (uint32_t) second.n_tokens,
        (uint32_t) first.marker_left, (uint32_t) second.marker_left, 0u,
    };
    bool ok = std::fwrite(head, sizeof(uint32_t), DUMP_WORDS, f) == DUMP_WORDS;
    for (const run_dump * r : { &first, &second }) {
        ok = ok && std::fwrite(r->ids.data(), 1, r->ids.size(), f) == r->ids.size();
        ok = ok && std::fwrite(r->weights.data(), 1, r->weights.size(), f) == r->weights.size();
    }
    ok = ok && std::fclose(f) == 0;
    if (!ok) {
        FAIL("writing %s failed", path);
    }
    return ok;
}

static bool read_dump(const char * path, bool want_fused, run_dump & first, run_dump & second) {
    std::FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        FAIL("cannot read %s", path);
        return false;
    }
    uint32_t head[DUMP_WORDS] = { 0 };
    bool ok = std::fread(head, sizeof(uint32_t), DUMP_WORDS, f) == DUMP_WORDS;
    if (ok && (head[0] != DUMP_MAGIC || head[1] != (want_fused ? 1u : 0u) || head[2] != (uint32_t) N_TOP_K ||
               head[3] != 1u || head[4] != 20u)) {
        FAIL("%s: header is not the %s dump of this chain", path, want_fused ? "on" : "off");
        ok = false;
    }
    if (ok) {
        first.n_tokens    = (int64_t) head[3];
        second.n_tokens   = (int64_t) head[4];
        first.marker_left  = (int) head[5];
        second.marker_left = (int) head[6];
        ok = ok && read_section(f, first.n_tokens, first.ids) && read_section(f, first.n_tokens, first.weights)
                && read_section(f, second.n_tokens, second.ids) && read_section(f, second.n_tokens, second.weights);
    }
    std::fclose(f);
    if (!ok) {
        FAIL("%s: short or malformed dump", path);
    }
    return ok;
}

//------------------------------------------------------------------------------
// the device
//------------------------------------------------------------------------------

static bool is_opencl(ggml_backend_dev_t dev) {
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "OpenCL") == 0;
}

static ggml_backend_dev_t pick_device(const char * want) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (want != nullptr) {
            if (std::strcmp(want, ggml_backend_dev_name(dev)) == 0) {
                return dev;
            }
        } else if (is_opencl(dev)) {
            return dev;
        }
    }
    return nullptr;
}

//------------------------------------------------------------------------------
// the child: one knob, both token counts, the dump
//------------------------------------------------------------------------------

static int child_main(const char * path, bool fused, const char * want) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = pick_device(want);
    if (dev == nullptr || !is_opencl(dev)) {
        std::printf("FAIL: no OpenCL device for the %s dump\n", fused ? "on" : "off");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::printf("FAIL: the OpenCL backend did not start on %s\n", ggml_backend_dev_name(dev));
        return 1;
    }

    bool ok = true;
    run_dump runs[2];
    const int64_t sizes[] = { 1, 20 };
    for (int i = 0; i < 2; ++i) {
        const int64_t n_tokens = sizes[i];
        layer L;
        L.backend = backend;
        outcome o;
        ok = build_layer(L, n_tokens) && fill_inputs(L, n_tokens);
        if (ok) {
            mark_sort(L, n_tokens);
            ok = compute(L, n_tokens, fused);
        }
        if (ok) {
            read_out(L, o);
            ok = check_pattern(o, n_tokens);
        }
        if (ok) {
            runs[i].n_tokens    = n_tokens;
            runs[i].marker_left = marker_columns(o, n_tokens);
            take_ids(o, n_tokens, runs[i].ids);
            take_weights(L, runs[i]);
            // the path from the device's own bytes: the arm skips the ARGSORT, the ordinary path runs it
            const int want_left = fused ? all_columns(n_tokens) : 0;
            if (runs[i].marker_left != want_left) {
                FAIL("%lld tokens, %s dump: %d expert columns stayed set, %d expected",
                     (long long) n_tokens, fused ? "on" : "off", runs[i].marker_left, want_left);
                ok = false;
            }
        }
        if (L.buf != nullptr) {
            ggml_backend_buffer_free(L.buf);
        }
        if (L.ctx != nullptr) {
            ggml_free(L.ctx);
        }
        if (!ok) {
            ggml_backend_free(backend);
            return 1;
        }
    }

    ok = write_dump(path, fused, runs[0], runs[1]);
    ggml_backend_free(backend);
    if (!ok) {
        return 1;
    }
    std::printf("moe-route-bytes-dump %s: %s, tokens 1 and 20, sort columns left %d and %d\n",
                fused ? "on" : "off", path, runs[0].marker_left, runs[1].marker_left);
    return 0;
}

//------------------------------------------------------------------------------
// the parent: two processes, then the compare
//------------------------------------------------------------------------------

static bool spawn(const char * self, const char * device, const char * path, bool fused) {
    const pid_t pid = fork();
    if (pid < 0) {
        FAIL("fork");
        return false;
    }
    if (pid == 0) {
        char * const args[] = { const_cast<char *>(self), const_cast<char *>("--dump"),
                                const_cast<char *>(path), const_cast<char *>(fused ? "on" : "off"),
                                const_cast<char *>("-b"), const_cast<char *>(device), nullptr };
        execvp(self, args);
        std::perror("execvp");
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        FAIL("the %s dump process failed (status %d)", fused ? "on" : "off",
             WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    const char * want      = nullptr;
    const char * dump_path = nullptr;
    const char * dump_mode = nullptr;
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-b") == 0 || std::strcmp(argv[i], "--backend") == 0) && i + 1 < argc) {
            want = argv[++i];
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 2 < argc) {
            dump_path = argv[i + 1];
            dump_mode = argv[i + 2];
            i += 2;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [-b <device>]\n       %s --dump <file> <on|off> [-b <device>]\n", argv[0], argv[0]);
            return 0;
        } else {
            std::printf("Usage: %s [-b <device>]\n", argv[0]);
            return 1;
        }
    }
    if (dump_path != nullptr && std::strcmp(dump_mode, "on") != 0 && std::strcmp(dump_mode, "off") != 0) {
        std::printf("Usage: %s --dump <file> <on|off> [-b <device>]\n", argv[0]);
        return 1;
    }

    // before the backend reads its switches in either mode: the routing knob is what the dump's mode
    // says, the two related arms are off (the ADD stays its own dispatch, the F32 router stays F32)
    if (dump_path != nullptr) {
        setenv("GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS", std::strcmp(dump_mode, "on") == 0 ? "1" : "0", 1);
    } else {
        unsetenv("GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS");
    }
    unsetenv("GGML_OPENCL_DISABLE_FUSION");
    setenv("GGML_OPENCL_FUSE_MM_BIAS", "0", 1);
    setenv("GGML_OPENCL_F32W_F16", "0", 1);

    if (dump_path != nullptr) {
        return child_main(dump_path, std::strcmp(dump_mode, "on") == 0, want);
    }

    // the parent: find the device once (its skip is this tool's no-device line), then hand its name to
    // the two children so both run it
    ggml_backend_load_all();
    ggml_backend_dev_t dev = pick_device(want);
    if (dev == nullptr && want != nullptr) {
        std::printf("FAIL: no device named '%s'\n", want);
        return 1;
    }
    if (dev == nullptr) {
        std::printf("moe-route-bytes: no OpenCL device on this host, skipped (the byte compare needs a card)\n");
        return 0;
    }
    if (!is_opencl(dev)) {
        std::printf("moe-route-bytes: device '%s' is not an OpenCL device, skipped\n", ggml_backend_dev_name(dev));
        return 0;
    }

    char tmp[] = "/tmp/moe-route-bytes-XXXXXX";
    if (mkdtemp(tmp) == nullptr) {
        std::printf("FAIL: no temp dir\n");
        return 1;
    }
    const std::string on_path  = std::string(tmp) + "/on.bin";
    const std::string off_path = std::string(tmp) + "/off.bin";
    const char * device = ggml_backend_dev_name(dev);

    bool ok = spawn(argv[0], device, off_path.c_str(), false) && spawn(argv[0], device, on_path.c_str(), true);
    run_dump off[2], on[2];
    if (ok) {
        ok = read_dump(off_path.c_str(), false, off[0], off[1]) && read_dump(on_path.c_str(), true, on[0], on[1]);
    }
    std::remove(on_path.c_str());
    std::remove(off_path.c_str());
    rmdir(tmp);
    if (!ok) {
        std::printf("test-opencl-moe-route-bytes: the dump did not complete\n");
        return 1;
    }

    std::printf("moe-route-bytes: device %s\n", device);
    for (int i = 0; i < 2; ++i) {
        if (!check_reference(off[i])) {
            return 1;
        }
        // the arm skipped the ARGSORT: every expert column past k still holds the marker
        if (on[i].marker_left != all_columns(on[i].n_tokens)) {
            std::printf("FAIL: %lld tokens: the fused knob did not take the arm: %d of %d expert columns were rewritten\n",
                        (long long) on[i].n_tokens, all_columns(on[i].n_tokens) - on[i].marker_left,
                        all_columns(on[i].n_tokens));
            return 1;
        }
        std::printf("moe-route-bytes %lld tokens: the fused path left %d expert columns as set (the ARGSORT was skipped)\n",
                    (long long) on[i].n_tokens, on[i].marker_left);
        print_line(off[i], on[i]);
        size_t off_i = 0, off_w = 0;
        if (!first_diff(off[i].ids, on[i].ids, &off_i)) {
            ++g_bad;
        }
        if (!first_diff(off[i].weights, on[i].weights, &off_w)) {
            ++g_bad;
        }
    }

    if (g_bad != 0) {
        std::printf("test-opencl-moe-route-bytes: %d failure(s)\n", g_bad);
        return 1;
    }
    std::printf("test-opencl-moe-route-bytes: ok\n");
    return 0;
}
