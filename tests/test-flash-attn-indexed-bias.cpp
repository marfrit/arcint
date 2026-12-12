// GGML_OP_FLASH_ATTN_EXT indexed bias, upstream's contract (ggml_flash_attn_ext_set_bias): the table
// is F32 [n_bins, n_head, rows] at src[6] (the heads on dim 1, a row's bins contiguous), the bins are
// I32 [n_kv, rows] at src[7], and the bias table[indices[key, query], head, query] is added in F32 to
// the F16 mask value (the mask is rounded, the sum is not). The expectations below are computed by
// hand, not against the CPU backend, so a backend that rounds the sum again, reads another layout or
// keeps the table elsewhere fails them. The deprecated ggml_flash_attn_ext_add_indexed_bias is the
// same contract by another name: it must land in the same slots and give the same answers.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "../ggml/src/ggml-opencl/fa_port_gate.h"   // fa_port_carries: what the port arm reads, pure

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"   // the deprecated name is under test too
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static void test_indexed_bias(ggml_backend_t backend, int width, int n_query, int cells = 768) {
    constexpr int heads = 6, kv_heads = 2, streams = 2, bins = 17;
    const int cols = cells;

    ggml_context * ctx = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, n_query, heads, streams);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, cells, kv_heads, streams);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cols, n_query, 1, streams);
    auto * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, heads, n_query*streams);
    auto * indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cols, n_query*streams);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/sqrtf(width), 0, 0);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    const bool supports_plain = ggml_backend_supports_op(backend, out);
    // one contract, two names: set_bias and the deprecated add_indexed_bias put the table at
    // src[6] and the bins at src[7], and nothing anywhere else
    ggml_flash_attn_ext_add_indexed_bias(out, table, indices);
    GGML_ASSERT(ggml_flash_attn_ext_has_indexed_bias(out));
    GGML_ASSERT(out->src[6] == table && out->src[7] == indices && "the indexed bias is set_bias's src[6]/src[7]");
    GGML_ASSERT(!out->src[12] && !out->src[13]);
    ggml_flash_attn_ext_set_bias(out, nullptr, nullptr);
    GGML_ASSERT(!ggml_flash_attn_ext_has_indexed_bias(out) && !out->src[6] && !out->src[7]);
    GGML_ASSERT(ggml_backend_supports_op(backend, out) == supports_plain);
    ggml_flash_attn_ext_set_bias(out, table, indices);
    ggml_prec_set_acc(out, GGML_PREC_F32);

    if (!ggml_backend_supports_op(backend, out)) {
        ggml_free(ctx);
        return;
    }

    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);
    ggml_backend_buffer_clear(buf, 0);

    std::vector<int32_t> idx(ggml_nelements(indices));
    std::vector<ggml_fp16_t> visibility(idx.size()), values(ggml_nelements(v));
    std::vector<ggml_fp16_t> keys(ggml_nelements(k));
    std::vector<float> queries(ggml_nelements(q));
    float sink_logits[heads];
    for (int h = 0; h < heads; ++h) {
        sink_logits[h] = float(2*h - 3);
    }
    for (size_t i = 0; i < queries.size(); i += width) {
        queries[i] = 4.0f;
    }
    std::vector<float> biases(ggml_nelements(table)), expected(n_query*streams*heads), output(ggml_nelements(out));
    for (int s = 0; s < v->ne[3]; ++s) {
        for (int h = 0; h < kv_heads; ++h) {
            for (int c = 0; c < cells; ++c) {
                const float x = float((c + 3*h + 5*s) % 23 - 11)/16;
                const int offset = ((s*kv_heads + h)*cells + c)*width;
                std::fill_n(values.data() + offset, width, ggml_fp32_to_fp16(x));
                keys[offset] = ggml_fp32_to_fp16(float((7*c + 2*h + 3*s) % 29 - 14)/4);
            }
        }
    }
    for (int s = 0; s < streams; ++s) {
        for (int j = 0; j < n_query; ++j) {
            const int query = s*n_query + j;
            for (int h = 0; h < heads; ++h) {
                for (int b = 0; b < bins; ++b) {
                    biases[(query*heads + h)*bins + b] = float((b*(3 + h) + query) % 13 - 6)/2.9f;
                }
                double sum = exp(double(sink_logits[h])), weighted = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const int i = query*cols + c;
                    idx[i] = (c + 3*query) % bins;
                    const bool visible = (s != 1 || j != 0) && (c + j) % 7 != 0;
                    visibility[i] = ggml_fp32_to_fp16(visible ? 0.25f : -INFINITY);
                    if (visible) {
                        const int vk = s*kv_heads + h/(heads/kv_heads);
                        const double qk = 4.0*ggml_fp16_to_fp32(keys[(vk*cells + c)*width])/sqrt(width);
                        // the f16 mask value plus the f32 bias, not rounded again
                        const float m = ggml_fp16_to_fp32(ggml_fp32_to_fp16(0.25f)) + biases[(query*heads + h)*bins + idx[i]];
                        const double weight = exp(qk + m);
                        weighted += weight*ggml_fp16_to_fp32(values[(vk*cells + c)*width]);
                        sum += weight;
                    }
                }
                expected[query*heads + h] = weighted/sum;
            }
        }
    }
    ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, keys.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, visibility.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(table, biases.data(), 0, ggml_nbytes(table));
    ggml_backend_tensor_set(sinks, sink_logits, 0, sizeof(sink_logits));
    ggml_backend_tensor_set(indices, idx.data(), 0, ggml_nbytes(indices));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    float max_error = 0.0f;
    for (size_t i = 0; i < output.size(); ++i) {
        GGML_ASSERT(std::isfinite(output[i]));
        max_error = std::max(max_error, fabsf(output[i] - expected[i/width]));
    }
    printf("%s: width=%d, queries=%d, cells=%d, max error=%g\n", ggml_backend_name(backend), width, n_query, cells, max_error);
    GGML_ASSERT(max_error < 0.001f);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// a small indexed-bias case whose data the caller fills in, computed twice if wanted: with the bias
// (table + indices) and without it (a dense mask). Runs the same K/V, Q and sink data both times.
struct bias_case {
    int width = 128;
    int heads = 4;
    int kv_heads = 2;
    int n_query = 3;
    int cells = 96;
    int bins = 8;

    ggml_context * ctx = nullptr;
    ggml_tensor * q, * k, * v, * mask, * table, * indices, * sinks, * out;

    // alias: set the bias through the deprecated name (the same contract)
    bias_case(bool with_bias, int heads_ = 4, int kv_heads_ = 2, bool alias = false) : heads(heads_), kv_heads(kv_heads_) {
        ctx = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, n_query, heads, 1);
        k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, cells, kv_heads, 1);
        v = ggml_dup_tensor(ctx, k);
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, n_query, 1, 1);
        table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, heads, n_query);
        indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cells, n_query);
        sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
        out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/sqrtf(width), 0, 0);
        ggml_flash_attn_ext_add_sinks(out, sinks);
        if (with_bias && alias) {
            ggml_flash_attn_ext_add_indexed_bias(out, table, indices);
        } else if (with_bias) {
            ggml_flash_attn_ext_set_bias(out, table, indices);
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
    }
    ~bias_case() { ggml_free(ctx); }

    // graph buffers of a case: allocated for the whole context, so table and indices are allocated
    // even when the bias is off (they are simply not sources then)
    std::vector<float> run(ggml_backend_t backend, const std::vector<float> & qv, const std::vector<ggml_fp16_t> & kv,
            const std::vector<ggml_fp16_t> & vm, const std::vector<ggml_fp16_t> & mv, const std::vector<float> & tv,
            const std::vector<int32_t> & iv, const std::vector<float> & sv) {
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, kv.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v, vm.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(mask, mv.data(), 0, ggml_nbytes(mask));
        ggml_backend_tensor_set(table, tv.data(), 0, ggml_nbytes(table));
        ggml_backend_tensor_set(indices, iv.data(), 0, ggml_nbytes(indices));
        ggml_backend_tensor_set(sinks, sv.data(), 0, ggml_nbytes(sinks));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> r(ggml_nelements(out));
        ggml_backend_tensor_get(out, r.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        return r;
    }
};

static void fill_case_data(const bias_case & c, int bin, float mask_vis,
        std::vector<float> & qv, std::vector<ggml_fp16_t> & kv, std::vector<ggml_fp16_t> & vm,
        std::vector<float> & tv, std::vector<int32_t> & iv, std::vector<float> & sv) {
    // every head shares one table column per bin, so a constant bin is a constant dense-mask value
    for (int query = 0; query < c.n_query; ++query) {
        for (int h = 0; h < c.heads; ++h) {
            for (int b = 0; b < c.bins; ++b) {
                tv[(query*c.heads + h)*c.bins + b] = (b == bin) ? 1.5f : float(b)/8;
            }
            sv[h] = 0.0f; // the model's zero sink
        }
        for (int key = 0; key < c.cells; ++key) {
            iv[query*c.cells + key] = bin;
        }
    }
    qv.assign(c.width*c.n_query*c.heads, 1.0f);
    kv.assign(c.width*c.cells*c.kv_heads, ggml_fp32_to_fp16(0.5f));
    vm.assign(c.width*c.cells*c.kv_heads, 0.0f);
    GGML_UNUSED(mask_vis);
}

// red case 3: a constant bin's indices must give the answer of a dense mask holding that bin's value,
// which a backend that ignores the table and reads the mask alone cannot reproduce
static void test_constant_bin(ggml_backend_t backend) {
    bias_case cb(true), nb(false);

    std::vector<float> qv; std::vector<ggml_fp16_t> kv, vm;
    std::vector<float> tv(ggml_nelements(cb.table)), sv(cb.heads);
    std::vector<int32_t> iv(ggml_nelements(cb.indices));
    fill_case_data(cb, 5, 0.25f, qv, kv, vm, tv, iv, sv);

    std::vector<ggml_fp16_t> m_bias(ggml_nelements(cb.mask)), m_dense(ggml_nelements(nb.mask));
    for (size_t i = 0; i < m_bias.size(); ++i) {
        const int query = i / cb.cells;
        const bool visible = i % cb.cells % 10 != 9; // whole blocks of invisible cells too
        const float m = visible ? 0.25f : -INFINITY;
        m_bias[i] = ggml_fp32_to_fp16(m);
        // the same mask with the constant bin's value folded in (0.25 + 1.5 is exact in f16)
        m_dense[i] = ggml_fp32_to_fp16(visible ? m + tv[query*cb.heads*cb.bins + 5] : m);
    }

    if (!ggml_backend_supports_op(backend, cb.out)) {
        return;   // the case's destructor frees its context
    }

    std::vector<float> r_bias  = cb.run(backend, qv, kv, vm, m_bias, tv, iv, sv);
    std::vector<float> r_dense = nb.run(backend, qv, kv, vm, m_dense, tv, iv, sv);
    float max_diff = 0.0f;
    for (size_t i = 0; i < r_bias.size(); ++i) {
        max_diff = std::max(max_diff, fabsf(r_bias[i] - r_dense[i]));
    }
    printf("%s: constant bin 5 vs dense mask, max difference=%g\n", ggml_backend_name(backend), max_diff);
    GGML_ASSERT(max_diff < 1e-6f);
}

// red case 6: the bias is added in F32 to the F16 mask value and the sum is not rounded again
// (upstream's order: round the mask, then add). Two bins of a different bias phase over a mask of
// 100.0 land on different sides of the F16 grid at magnitude 100, so a sum rounded again loses bin
// 1's 0.03; V follows the bins, so the answer moves by ~0.015 with the rounding and an
// implementation that rounds mask + bias once more misses it. Run through both names.
static void test_bias_rounding(ggml_backend_t backend, bool alias) {
    bias_case cb(true, 1, 1, alias);

    std::vector<float> qv; std::vector<ggml_fp16_t> kv, vm;
    std::vector<float> tv(ggml_nelements(cb.table)), sv(cb.heads);
    std::vector<int32_t> iv(ggml_nelements(cb.indices));
    fill_case_data(cb, 0, 0.25f, qv, kv, vm, tv, iv, sv);

    for (size_t i = 0; i < tv.size(); ++i) {
        tv[i] = 0.0f;
    }
    for (int query = 0; query < cb.n_query; ++query) {
        tv[query*cb.bins + 1] = 0.03f; // bin 1: 100.0 + 0.03 rounds down to 100.0, bin 0 stays 100.0
    }

    std::vector<ggml_fp16_t> m(ggml_nelements(cb.mask));
    for (size_t i = 0; i < m.size(); ++i) {
        m[i] = ggml_fp32_to_fp16(100.0f);
    }
    for (int query = 0; query < cb.n_query; ++query) {
        for (int key = 0; key < cb.cells; ++key) {
            iv[query*cb.cells + key] = key % 2;
            vm[key*cb.width] = ggml_fp32_to_fp16(key % 2 == 0 ? 1.0f : -1.0f);
        }
    }

    if (!ggml_backend_supports_op(backend, cb.out)) {
        return;   // the case's destructor frees its context
    }

    std::vector<float> r = cb.run(backend, qv, kv, vm, m, tv, iv, sv);

    // hand-computed: exp(qk + f16(mask) + bias), the sum not rounded (upstream's), and the same with
    // the sum rounded to f16 again (the form before)
    // one head, so the output's row i/width is the query and the table row of a query is its bins
    GGML_ASSERT(cb.heads == 1);
    const auto expect = [&](bool rounded) {
        std::vector<float> e(cb.n_query);
        for (int query = 0; query < cb.n_query; ++query) {
            const int h = 0;
            const float qk = ggml_fp16_to_fp32(kv[0])/sqrtf(float(cb.width));
            double sum = exp(double(sv[h])), weighted = 0.0;
            for (int c = 0; c < cb.cells; ++c) {
                const float m16 = ggml_fp16_to_fp32(m[query*cb.cells + c]);
                const float s = m16 + tv[query*cb.bins + iv[query*cb.cells + c]];
                const float ms = rounded ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(s)) : s;
                const double w = exp(qk + ms);
                weighted += w*ggml_fp16_to_fp32(vm[c*cb.width]);
                sum += w;
            }
            e[query] = float(weighted/sum);
        }
        return e;
    };
    const std::vector<float> e_round = expect(true), e_raw = expect(false);
    float discrimination = 0.0f;
    for (size_t i = 0; i < e_round.size(); ++i) {
        discrimination = std::max(discrimination, fabsf(e_round[i] - e_raw[i]));
    }
    GGML_ASSERT(discrimination > 1e-2f); // else the case would pass either way

    // V holds its +-1 in dim 0 only: dim 0 is the attention's answer, every other dim is 0
    float max_error = 0.0f;
    for (size_t i = 0; i < r.size(); ++i) {
        const float want = i % cb.width == 0 ? e_raw[i/cb.width] : 0.0f;
        max_error = std::max(max_error, fabsf(r[i] - want));
    }
    printf("%s: f16 mask + f32 bias (%s), max error=%g, rounded vs unrounded expectation=%g\n",
           ggml_backend_name(backend), alias ? "add_indexed_bias" : "set_bias", max_error, discrimination);
    GGML_ASSERT(max_error < 1e-3f);
}

// the port arm reads the same contract: an op whose indexed bias is set_bias's (src[6]/src[7]) and
// that carries the port's per-query sinks is the port's (fa_port_carries); its gate reads the table
// and the bins from those slots. Pure, no backend.
static void test_port_reads_set_bias() {
    constexpr int heads = 4, kv_heads = 2, n_query = 16, cells = 64, bins = 33, width = 128;
    ggml_context * ctx = ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, n_query, heads, 1);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, cells, kv_heads, 1);
    auto * v = ggml_dup_tensor(ctx, k);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, n_query, 1, 1);
    auto * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, heads, n_query);
    auto * indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cells, n_query);
    auto * sinks_q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, n_query);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/sqrtf(width), 0, 0);
    ggml_flash_attn_ext_set_bias(out, table, indices);
    ggml_flash_attn_ext_add_query_sinks(out, sinks_q);
    const int carries = fa_port_carries(out);
    printf("port: an op with set_bias's table and bins and the per-query sinks is the port's: %s\n", carries ? "yes" : "NO");
    GGML_ASSERT(carries && "the port reads the indexed bias from set_bias's slots");
    ggml_flash_attn_ext_set_bias(out, nullptr, nullptr);
    GGML_ASSERT(!fa_port_carries(out));
    ggml_free(ctx);
}

// the port's class pass (fa_port_gate.h): what an op's bins are, asked once for every launch that shares
// them. When one answer may be kept for a graph, from which row count it is asked at all, and what its
// buffer takes. Pure, no backend.
static void test_port_class() {
    constexpr int heads = 24, kv_heads = 8, n_query = 64, cells = 256, bins = 33, width = 128;
    ggml_context * ctx = ggml_init({64*ggml_tensor_overhead() + 8*ggml_graph_overhead(), nullptr, true});
    auto * bins_a = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cells, n_query);
    auto * bins_b = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cells, n_query);
    auto * table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, heads, n_query);
    const auto attn = [&](ggml_tensor * b) {
        auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, n_query, heads, 1);
        auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, width, cells, kv_heads, 1);
        auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cells, n_query, 1, 1);
        auto * out = ggml_flash_attn_ext(ctx, q, k, ggml_dup_tensor(ctx, k), mask, 1.0f/sqrtf(width), 0, 0);
        ggml_flash_attn_ext_set_bias(out, table, b);
        return out;
    };
    const auto graph = [&](const std::vector<ggml_tensor *> & nodes) {
        auto * gf = ggml_new_graph(ctx);
        for (auto * t : nodes) { ggml_build_forward_expand(gf, t); }
        return gf;
    };
    auto * computed = ggml_cont(ctx, bins_b);
    auto * write    = ggml_cpy(ctx, bins_b, bins_a);      // an op of the graph that writes the bins' bytes
    auto * other    = ggml_cpy(ctx, bins_a, bins_b);
    auto * a1 = attn(bins_a), * a2 = attn(bins_a), * a3 = attn(computed), * a4 = attn(computed);
    auto * buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    GGML_ASSERT(buf);
    const struct { const char * what; ggml_cgraph * gf; ggml_tensor * b; int want; } rows[] = {
        { "two attentions on one plain input",                              graph({ a1, a2 }),        bins_a,   1 },
        { "the same, the input written between them",                       graph({ a1, write, a2 }), bins_a,   0 },
        { "the same, the input written after the last",                     graph({ a1, a2, write }), bins_a,   1 },
        { "the same, other bytes written between them",                     graph({ a1, other, a2 }), bins_a,   1 },
        { "two attentions on bins the graph computes",                      graph({ a3, a4 }),        computed, 0 },
        { "a graph none of whose attentions reads the bins",                graph({ a3, write }),     bins_a,   0 },
        { "no graph under way",                                             nullptr,                  bins_a,   0 },
    };
    for (const auto & r : rows) {
        const int got = fa_port_class_keepable(r.gf, r.b);
        printf("class: %s: %s\n", r.what, got ? "kept" : "asked again");
        GGML_ASSERT(got == r.want && "what a graph may keep of its bins");
    }
    ggml_backend_buffer_free(buf);

    // no port launch has 8 rows or less (a decode or verify step: the gate), so no class pass has; from 9
    // rows on the pass runs where the call has the row-groups that pay for it
    GGML_ASSERT(fa_port_class_min_rows(heads, 32768, 1, 0) <= 9 && fa_port_class_min_rows(heads, 4096, 1, 0) <= 9);
    GGML_ASSERT(fa_port_class_min_rows(heads, 2048, 1, 0) <= 9 && fa_port_class_min_rows(heads, 256, 1, 0) == 32);
    GGML_ASSERT(fa_port_class_min_rows(heads, 256, 0, 0) == 256);
    GGML_ASSERT(fa_port_class_min_rows(heads, 256, 1, 1) == 1);
    printf("class: least rows at 24 heads: %d at 256 keys, %d at 1,024, %d at 4,096\n", fa_port_class_min_rows(heads, 256, 1, 0),
           fa_port_class_min_rows(heads, 1024, 1, 0), fa_port_class_min_rows(heads, 4096, 1, 0));

    // the buffer, for a 1,024-row batch: what the load-time figure counts and the launch allocates
    GGML_ASSERT(fa_port_class_bytes(1024, 32768) == 1024*1024 && fa_port_class_bytes(1024, 262144) == 8*1024*1024);
    GGML_ASSERT(fa_port_class_bytes(1024, 2048) == 64*1024 && fa_port_class_bytes(20, 2048) == 64*1024);
    GGML_ASSERT(fa_port_class_bytes(2048, 2048) == 128*1024 && fa_port_class_pitch(33) == 4);
    // capped, and never under what a call that may have one needs; counted for every entry of a device
    GGML_ASSERT(fa_port_class_bytes(8192, 262144) == 16*1024*1024 && FA_PORT_CLASS_MAX_BYTES == 16*1024*1024);
    GGML_ASSERT(fa_port_class_need(8192, 262144) > FA_PORT_CLASS_MAX_BYTES && fa_port_class_need(2048, 262144) == FA_PORT_CLASS_MAX_BYTES);
    for (int64_t rows : { 9, 12, 1000, 1024, 1025, 3000, 8192 }) {
        for (int64_t kv : { 17, 2048, 2063, 32768, 262144 }) {
            GGML_ASSERT(fa_port_class_need(rows, kv) <= fa_port_class_bytes(rows, kv) || fa_port_class_need(rows, kv) > FA_PORT_CLASS_MAX_BYTES);
        }
    }
    GGML_ASSERT(fa_port_class_total(1024, 32768) == 2*1024*1024 && fa_port_class_total(1024, 262144) == 16*1024*1024);
    GGML_ASSERT(fa_port_class_total(8192, 262144) == 32*1024*1024 && FA_PORT_CLASS_SLOTS == 2);
    ggml_free(ctx);
}

// with an argument, one part only: layout (slots, layout, answers), rounding, port, class
int main(int argc, char ** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    const auto on = [&](const char * name) { return part.empty() || part == name; };
    GGML_ASSERT(on("layout") || on("rounding") || on("port") || on("class"));
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        GGML_ASSERT(backend);
        if (on("layout")) {
            for (int width : {64, 128}) {
                test_indexed_bias(backend, width, 7, 16);
                for (int n_query : {1, 7, 65}) {
                    test_indexed_bias(backend, width, n_query);
                }
            }
            test_constant_bin(backend);
        }
        if (on("rounding")) {
            test_bias_rounding(backend, false);
            test_bias_rounding(backend, true);
        }
        ggml_backend_free(backend);
    }
    if (on("port")) {
        test_port_reads_set_bias();
    }
    if (on("class")) {
        test_port_class();
    }
}
