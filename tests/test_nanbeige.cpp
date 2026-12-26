// Nanbeige 4.3 3B ('nanbeige', the pin's looped trunk, contrib/llama.cpp 0616): the KV sizing
// rule, the load contract, and the looped graph's numerics - output_norm at the end of every
// loop when skip_loop_final_norm is false or absent, once after the last loop when true, one KV
// slot per execution layer (block_count * num_loops), multi-step decode included.
//
// The GGUF cases load fixtures tools/nanbeige-fixture.py writes at configure time (tiny
// all-f32 'nanbeige' files, two physical blocks) and compare the engine's logits against a
// reference implementation of the same graph reading the fixtures' .ref sidecars - the weights
// are the same numbers by construction, so a mismatch is a graph difference, not a data one.
// The reference is the trunk's own shape: embed, then loops x blocks of attention + ffn over
// shared weights, the norm rule above, tied output (the fixtures carry no output.weight, and
// nanbeige.cpp duplicates token_embd when it is absent).
#include "core/nanbeige.h"
#include "harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ARCINT_LLAMA
#include "llama-ext.h"  // llama_model_n_layer_physical (patch 0108); pulls llama.h in
#endif

// ---------------------------------------------------------------- pure terms

TEST(nanbeige_kv_layers_formula) {
    // The shipped file: 22 physical blocks at 2 loops -> 44 KV layers, one slot per execution
    // layer (the engine expands n_layer_all = block_count * num_loops before it allocates).
    CHECK_EQ(lgc::nanbeige_kv_layers(22, 2), 44);
    CHECK_EQ(lgc::nanbeige_kv_layers(22, 3), 66);
    CHECK_EQ(lgc::nanbeige_kv_layers(22, 1), 22);
    // A pass count below 1 - an absent key, the engine's own default - reads as one pass.
    CHECK_EQ(lgc::nanbeige_kv_layers(22, 0), 22);
    CHECK_EQ(lgc::nanbeige_kv_layers(22, -3), 22);
    // No blocks declared: nothing to size (a refusal upstream, never a size).
    CHECK_EQ(lgc::nanbeige_kv_layers(0, 2), 0);
    CHECK_EQ(lgc::nanbeige_kv_layers(-1, 2), 0);
}

TEST(nanbeige_check_loaded_rules) {
    CHECK(lgc::nanbeige_check_loaded(22, 2, 44, 22).empty());
    // The bare file: no num_loops key, one pass, 22 KV layers for 22 blocks.
    CHECK(lgc::nanbeige_check_loaded(22, 0, 22, 22).empty());
    CHECK(lgc::nanbeige_check_loaded(22, 1, 22, 22).empty());
    // Physical blocks not the file's: the loop count did not take the way it should.
    const auto bad_phys = lgc::nanbeige_check_loaded(22, 2, 44, 44);
    CHECK(!bad_phys.empty());
    CHECK(bad_phys.find("physical") != std::string::npos);
    // KV layers not block_count * loops: the expansion did not happen - serving the unlooped
    // model at half the KV is a refusal, never a quiet fallback.
    const auto bad_kv = lgc::nanbeige_check_loaded(22, 2, 22, 22);
    CHECK(!bad_kv.empty());
    CHECK(bad_kv.find("44") != std::string::npos);
    CHECK(!lgc::nanbeige_check_loaded(0, 2, 0, 0).empty());
}

#ifdef ARCINT_LLAMA

// ---------------------------------------------------------------- fixtures

#ifndef ARCINT_NANBEIGE_FIXTURES_DIR
#error "ARCINT_NANBEIGE_FIXTURES_DIR missing: tools/nanbeige-fixture.py did not run at configure"
#endif
inline std::string nb_path(const std::string& name) {
    return std::string(ARCINT_NANBEIGE_FIXTURES_DIR) + "/" + name;
}

struct NbBlock {
    std::vector<double> attn_norm, q, k, v, wo, ffn_norm, gate, up, down;
};

// The reference graph: the same weights as the fixture, recomputed step by step in double.
struct NbRef {
    int loops = 0, skip = 0, n_phys = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
    double eps = 0, freq_base = 0;
    std::vector<double> tok_embd, output_norm;
    std::vector<NbBlock> blocks;
    std::vector<std::vector<double>> kc, vc;  // per execution slot: K and V, pos*head_dim + d
    std::vector<int> kv_len;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        f.read(magic, 8);
        if (std::string(magic, 8) != "NBREF1v1") return false;
        uint32_t u[9] = {};
        float eps_f = 0, fb = 0;
        f.read(reinterpret_cast<char*>(u), sizeof u);
        f.read(reinterpret_cast<char*>(&eps_f), 4);
        f.read(reinterpret_cast<char*>(&fb), 4);
        loops = u[0]; skip = (int) u[1]; n_phys = u[2]; n_embd = u[3]; n_head = u[4]; n_head_kv = u[5];
        head_dim = u[6]; n_ff = u[7]; n_vocab = u[8];
        eps = eps_f; freq_base = fb;
        auto rd = [&](size_t n) {
            std::vector<float> v(n);
            f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) n * 4);
            std::vector<double> d(n);
            for (size_t i = 0; i < n; ++i) d[i] = v[i];
            return d;
        };
        tok_embd   = rd((size_t) n_embd * n_vocab);  // [n_embd, n_vocab], column v at v*n_embd
        output_norm = rd(n_embd);
        blocks.resize(n_phys);
        const int nq = n_head * head_dim, nkv = n_head_kv * head_dim;
        for (auto& bl : blocks) {
            bl.attn_norm = rd(n_embd);
            bl.q  = rd((size_t) n_embd * nq);
            bl.k  = rd((size_t) n_embd * nkv);
            bl.v  = rd((size_t) n_embd * nkv);
            bl.wo = rd((size_t) nq * n_embd);
            bl.ffn_norm = rd(n_embd);
            bl.gate = rd((size_t) n_embd * n_ff);
            bl.up   = rd((size_t) n_embd * n_ff);
            bl.down = rd((size_t) n_ff * n_embd);
        }
        return true;
    }

    void reset() {
        kc.assign((size_t) loops * n_phys, {});
        vc.assign((size_t) loops * n_phys, {});
        kv_len.assign((size_t) loops * n_phys, 0);
    }

    static std::vector<double> normed(const std::vector<double>& x, const std::vector<double>& w, double eps) {
        double ms = 0;
        for (double v : x) ms += v * v;
        const double r = 1.0 / std::sqrt(ms / (double) x.size() + eps);
        std::vector<double> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * r * w[i];
        return y;
    }

    // y[j] = sum_i x[i] * W[i + j*nin], W column-major [nin, nout] - the layout create_tensor
    // asks for and the GGUF stores.
    static void matvec(const std::vector<double>& x, const std::vector<double>& w, int nin, int nout,
                       std::vector<double>& y) {
        std::fill(y.begin(), y.end(), 0.0);
        for (int i = 0; i < nin; ++i)
            for (int j = 0; j < nout; ++j) y[j] += x[i] * w[i + (size_t) j * nin];
    }

    // Interleaved rope over the whole head. nanbeige is LLAMA_ROPE_TYPE_NORM (== GGML_ROPE_TYPE_NORMAL,
    // llama_model_rope_type), which the CPU rope runs as rotate_pairs with stride 1: pairs (2j, 2j+1),
    // angle = pos * base^(-2j/head_dim) - NOT the NeoX (i, i + head_dim/2) split. (At pos 0 every angle
    // is 0 and the two pairings coincide, which is why a first-token check hides the difference.)
    void rope(std::vector<double>& buf, int n_heads, int pos) const {
        const int half = head_dim / 2;
        for (int h = 0; h < n_heads; ++h) {
            for (int j = 0; j < half; ++j) {
                const double theta = pos * std::pow(freq_base, -2.0 * j / head_dim);
                const double c = std::cos(theta), s = std::sin(theta);
                double& x1 = buf[h * head_dim + 2 * j];
                double& x2 = buf[h * head_dim + 2 * j + 1];
                const double n1 = x1 * c - x2 * s;
                const double n2 = x2 * c + x1 * s;
                x1 = n1;
                x2 = n2;
            }
        }
    }

    void block(std::vector<double>& x, int slot, int pos) {
        const NbBlock& bl = blocks[slot % n_phys];
        const int nq = n_head * head_dim, nkv = n_head_kv * head_dim;
        const std::vector<double> h = normed(x, bl.attn_norm, eps);
        std::vector<double> q(nq), k(nkv), v(nkv), y(x.size()), attn(nq, 0.0);
        matvec(h, bl.q, n_embd, nq, q);
        matvec(h, bl.k, n_embd, nkv, k);
        matvec(h, bl.v, n_embd, nkv, v);
        rope(q, n_head, pos);
        rope(k, n_head_kv, pos);
        // One KV slot per execution layer: the slot's cache grows with the sequence, nkv wide
        // (n_head_kv heads of head_dim), laid out pos*nkv + h*head_dim + d.
        kc[slot].resize((size_t) (pos + 1) * nkv, 0.0);
        vc[slot].resize((size_t) (pos + 1) * nkv, 0.0);
        for (int h = 0; h < n_head_kv; ++h)
            for (int d = 0; d < head_dim; ++d) {
                kc[slot][(size_t) pos * nkv + h * head_dim + d] = k[h * head_dim + d];
                vc[slot][(size_t) pos * nkv + h * head_dim + d] = v[h * head_dim + d];
            }
        kv_len[slot] = pos + 1;
        // Causal attention over the slot's cache, per query head, scale 1/sqrt(head_dim); the
        // query heads group over the KV heads the way the engine's GQA does (h / group).
        const double scale = 1.0 / std::sqrt((double) head_dim);
        const int group = n_head / n_head_kv;
        for (int h = 0; h < n_head; ++h) {
            double mx = -INFINITY;
            std::vector<double> p(kv_len[slot]);
            for (int t = 0; t < kv_len[slot]; ++t) {
                double s = 0;
                for (int d = 0; d < head_dim; ++d)
                    s += q[h * head_dim + d] * kc[slot][(size_t) t * nkv + (h / group) * head_dim + d];
                p[t] = s * scale;
                if (p[t] > mx) mx = p[t];
            }
            double sum = 0;
            for (int t = 0; t < kv_len[slot]; ++t) {
                p[t] = std::exp(p[t] - mx);
                sum += p[t];
            }
            for (int t = 0; t < kv_len[slot]; ++t) p[t] /= sum;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0;
                for (int t = 0; t < kv_len[slot]; ++t)
                    acc += p[t] * vc[slot][(size_t) t * nkv + (h / group) * head_dim + d];
                attn[h * head_dim + d] = acc;
            }
        }
        matvec(attn, bl.wo, nq, n_embd, y);
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        // FFN: silu(gate) * up, down.
        const std::vector<double> h2 = normed(x, bl.ffn_norm, eps);
        std::vector<double> g(n_ff), u(n_ff), z(n_embd, 0.0);
        matvec(h2, bl.gate, n_embd, n_ff, g);
        matvec(h2, bl.up, n_embd, n_ff, u);
        for (int j = 0; j < n_ff; ++j) g[j] = g[j] / (1.0 + std::exp(-g[j])) * u[j];
        matvec(g, bl.down, n_ff, n_embd, z);
        for (size_t i = 0; i < x.size(); ++i) x[i] += z[i];
    }

    // One token at `pos`; the KV cache carries the sequence. Returns the tied-output logits.
    std::vector<double> step(int token, int pos) {
        std::vector<double> x(n_embd);
        for (int e = 0; e < n_embd; ++e) x[e] = tok_embd[e + (size_t) token * n_embd];
        for (int loop = 0; loop < loops; ++loop) {
            for (int b = 0; b < n_phys; ++b) block(x, loop * n_phys + b, pos);
            // The loop-boundary norm: every loop's end when skip_loop_final_norm is false or
            // absent, none when it is true (the final norm below then lands the whole thing).
            if (loop + 1 < loops && !skip) x = normed(x, output_norm, eps);
        }
        x = normed(x, output_norm, eps);  // the final norm, always
        std::vector<double> logits(n_vocab);
        for (int vo = 0; vo < n_vocab; ++vo) {
            double s = 0;
            for (int e = 0; e < n_embd; ++e) s += x[e] * tok_embd[e + (size_t) vo * n_embd];
            logits[vo] = s;
        }
        return logits;
    }
};

// ---------------------------------------------------------------- engine side

void nb_backend_once() {
    static bool done = false;
    if (!done) {
        llama_backend_init();
        done = true;
    }
}

llama_model* nb_load(const std::string& path) {
    nb_backend_once();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;  // CPU: the parity is against a CPU reference
    llama_model* m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) throw std::runtime_error("llama_model_load_from_file failed: " + path);
    return m;
}

std::string nb_meta(llama_model* m, const char* key) {
    char buf[64] = {};
    return llama_model_meta_val_str(m, key, buf, sizeof buf) >= 0 ? std::string(buf) : std::string();
}

// One decode call: the tokens as a batch, positions pos0.., logits for the last entry.
std::vector<double> nb_decode(llama_context* ctx, const std::vector<int>& toks, int pos0, int n_vocab) {
    llama_batch_ext* b = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        if (idx < 0) throw std::runtime_error("llama_batch_ext_add_token returned " + std::to_string(idx));
        const llama_pos p = (llama_pos) (pos0 + (int) i);
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_logits(b, idx, i + 1 == toks.size());
    }
    const int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    llama_batch_ext_free(b);
    if (r != 0) throw std::runtime_error("llama_process returned " + std::to_string(r));
    const float* lg = llama_get_logits_ith(ctx, -1);
    if (!lg) throw std::runtime_error("llama_get_logits_ith returned null");
    return std::vector<double>(lg, lg + n_vocab);
}

double nb_maxdiff(const std::vector<double>& a, const std::vector<double>& b) {
    double mx = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

struct NbSession {
    llama_model* m = nullptr;
    llama_context* ctx = nullptr;
    NbRef ref;
    int n_vocab = 0;

    explicit NbSession(const std::string& name) {
        m = nb_load(nb_path(name));
        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_seq_max = 1;
        ctx = llama_init_from_model(m, cp);
        if (!ctx) throw std::runtime_error("llama_init_from_model failed: " + name);
        const std::string stem = name.substr(0, name.size() - 5);  // minus ".gguf"
        if (!ref.load(nb_path(stem + ".ref")))
            throw std::runtime_error("reference sidecar unreadable: " + name + " tried " + nb_path(stem + ".ref"));
        ref.reset();
    }
    ~NbSession() {
        if (ctx) llama_free(ctx);
        if (m) llama_model_free(m);
    }
    NbSession(const NbSession&) = delete;
    NbSession& operator=(const NbSession&) = delete;
};

TEST(nanbeige_load_geometry) {
    // loops2: 2 physical blocks at 2 loops -> 4 execution layers, 2 physical, the KV slots the
    // formula says (core/nanbeige.h), and the file's own flags readable back.
    NbSession s("loops2.gguf");
    CHECK_EQ(llama_model_n_layer(s.m), 4);
    CHECK_EQ(llama_model_n_layer_physical(s.m), 2);
    CHECK_EQ(nb_meta(s.m, "nanbeige.block_count"), std::string("2"));
    CHECK_EQ(nb_meta(s.m, "nanbeige.num_loops"), std::string("2"));
    CHECK_EQ(nb_meta(s.m, "nanbeige.skip_loop_final_norm"), std::string("false"));
    CHECK_EQ(lgc::nanbeige_kv_layers(std::atoi(nb_meta(s.m, "nanbeige.block_count").c_str()),
                                     std::atoi(nb_meta(s.m, "nanbeige.num_loops").c_str())),
             llama_model_n_layer(s.m));
    CHECK(lgc::nanbeige_check_loaded(2, 2, llama_model_n_layer(s.m), llama_model_n_layer_physical(s.m)).empty());

    // loops3: three passes over the same two blocks.
    NbSession s3("loops3.gguf");
    CHECK_EQ(llama_model_n_layer(s3.m), 6);
    CHECK_EQ(llama_model_n_layer_physical(s3.m), 2);
    CHECK_EQ(nb_meta(s3.m, "nanbeige.num_loops"), std::string("3"));
    CHECK(lgc::nanbeige_check_loaded(2, 3, llama_model_n_layer(s3.m), llama_model_n_layer_physical(s3.m)).empty());

    // bare: no num_loops key - the engine's default, one pass, no expansion.
    NbSession sb("bare.gguf");
    CHECK_EQ(llama_model_n_layer(sb.m), 2);
    CHECK_EQ(llama_model_n_layer_physical(sb.m), 2);
    CHECK_EQ(nb_meta(sb.m, "nanbeige.num_loops"), std::string(""));
    CHECK(lgc::nanbeige_check_loaded(2, 0, llama_model_n_layer(sb.m), llama_model_n_layer_physical(sb.m)).empty());

    // skip: the flag reads back true, the geometry unchanged.
    NbSession ss("skip.gguf");
    CHECK_EQ(nb_meta(ss.m, "nanbeige.skip_loop_final_norm"), std::string("true"));
    CHECK_EQ(llama_model_n_layer(ss.m), 4);
}

TEST(nanbeige_forward_parity_loops2) {
    // Prefill two tokens in one batch, then two more one at a time: the KV cache has to carry
    // the sequence across calls, slot per execution layer, and the reference walks the same
    // route - embed, two loops of two blocks, the norm at the end of loop 0 (skip=false), the
    // final norm, tied output.
    NbSession s("loops2.gguf");
    const std::vector<int> toks = {5, 6, 7, 8};
    auto e1 = nb_decode(s.ctx, {5, 6}, 0, s.n_vocab);
    std::vector<double> r;
    for (int t = 0; t < 2; ++t) r = s.ref.step(toks[t], t);
    CHECK_NEAR(nb_maxdiff(e1, r), 0.0, 5e-3);
    auto e2 = nb_decode(s.ctx, {7}, 2, s.n_vocab);
    r = s.ref.step(toks[2], 2);
    CHECK_NEAR(nb_maxdiff(e2, r), 0.0, 5e-3);
    auto e3 = nb_decode(s.ctx, {8}, 3, s.n_vocab);
    r = s.ref.step(toks[3], 3);
    CHECK_NEAR(nb_maxdiff(e3, r), 0.0, 5e-3);
}

TEST(nanbeige_forward_parity_loops3) {
    // Three passes: the norm lands at the end of loops 0 and 1, once more after loop 2.
    NbSession s("loops3.gguf");
    s.ref.reset();
    const std::vector<int> toks = {9, 10, 11};
    for (size_t t = 0; t < toks.size(); ++t) {
        auto e = nb_decode(s.ctx, {toks[t]}, (int) t, s.n_vocab);
        const auto r = s.ref.step(toks[t], (int) t);
        CHECK_NEAR(nb_maxdiff(e, r), 0.0, 5e-3);
    }
}

TEST(nanbeige_skip_norm_flag_reaches_graph) {
    // skip.gguf and loops2.gguf carry the same weights (the fixture's generator is a function
    // of the name): the only difference is nanbeige.skip_loop_final_norm. With it true the
    // loop-boundary norm does not run, so the logits must differ from loops2's - and match the
    // skip reference, which applies the norm once after the last loop.
    NbSession a("loops2.gguf");
    NbSession b("skip.gguf");
    CHECK(nb_maxdiff(a.ref.tok_embd, b.ref.tok_embd) == 0.0);  // same weights, by construction
    a.ref.reset();
    b.ref.reset();
    const std::vector<int> toks = {5, 6, 7};
    std::vector<double> la, lb;
    for (size_t t = 0; t < toks.size(); ++t) {
        auto ea = nb_decode(a.ctx, {toks[t]}, (int) t, a.n_vocab);
        auto eb = nb_decode(b.ctx, {toks[t]}, (int) t, b.n_vocab);
        la = a.ref.step(toks[t], (int) t);
        lb = b.ref.step(toks[t], (int) t);
        CHECK_NEAR(nb_maxdiff(ea, la), 0.0, 5e-3);
        CHECK_NEAR(nb_maxdiff(eb, lb), 0.0, 5e-3);
    }
    // The flag changed the answer: the norm placement is load-bearing, not decorative.
    CHECK(nb_maxdiff(la, lb) > 1e-3);
}

TEST(nanbeige_bare_single_pass_parity) {
    // The bare file (no num_loops key): one pass, the final norm only, and the same parity.
    NbSession s("bare.gguf");
    s.ref.reset();
    const std::vector<int> toks = {3, 4};
    for (size_t t = 0; t < toks.size(); ++t) {
        auto e = nb_decode(s.ctx, {toks[t]}, (int) t, s.n_vocab);
        const auto r = s.ref.step(toks[t], (int) t);
        CHECK_NEAR(nb_maxdiff(e, r), 0.0, 5e-3);
    }
}

#endif  // ARCINT_LLAMA