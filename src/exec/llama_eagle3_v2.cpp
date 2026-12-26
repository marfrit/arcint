// Neutrino-2 EAGLE-3 v2 NF4 speculative decoding driver (LlamaSpec):
// pairs an `eagle3_v2` GGUF (tools/convert_neutrino2_draft_to_gguf.py,
// llama.cpp patch 0621) with an `inkling2_loop` FV51 target model.
//
// Lifecycle per token step:
//   1. decode_multi(): runs target forward (capturing post-layer-17 pass 0/1/2
//      and final-norm taps [17, 29, 41, 48]), then injects target taps into the
//      drafter's per-layer context K/V cache (up to max_draft_ctx = 32768) and
//      stores carried_0 rows in each lane's DsparkRing.
//   2. draft_multi(): runs up to n_draft autoregressive causal draft steps for
//      all active lanes in lockstep (step 0 reads carried_0 from the ring at
//      pos0 - 1; step s > 0 reads carried_s from the previous step's t_h_nextn).
//      Draft K/V at >= pos0 is removed afterward so verify's context K/V lands
//      cleanly at pos0.. . Lanes at pos0 >= max_draft_ctx step aside cleanly.
//   3. seq_rm() / carried_state() / set_carried_state(): trims or checkpoints
//      the draft KV cache and carried_0 ring together.
#ifdef ARCINT_LLAMA

#include "exec/dspark_ring.h"
#include "exec/eagle3_v2_plan.h"
#include "exec/ftrace_phase.h"
#include "exec/llama_spec.h"
#include "exec/spec_state.h"
#include "util/log.h"

#include <llama-ext.h>
#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace lgc {
namespace {

ggml_type eagle3_kv_ggml(const std::string& name) {
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_0") return GGML_TYPE_Q4_0;
    return GGML_TYPE_F16;
}

class LlamaEagle3V2 : public LlamaSpec {
public:
    LlamaEagle3V2(llama_model* model, llama_context* ctx_tgt, int n_draft, int n_seq, int n_ubatch, int threads,
                  double min_p, bool kv_unified, const std::string& kv_k, const std::string& kv_v, std::string& err)
        : ctx_tgt_(ctx_tgt), min_p_(min_p) {
        if (!llama_model_is_eagle3_v2(model)) {
            err = "model is not an eagle3_v2 draft GGUF";
            return;
        }

        const llama_model* mtgt = llama_get_model(ctx_tgt);
        char               tarch[64]{};
        if (llama_model_meta_val_str(mtgt, "general.architecture", tarch, sizeof(tarch)) < 0) tarch[0] = '\0';
        const std::string refusal = eagle3_v2_target_refusal(tarch);
        if (!refusal.empty()) {
            err = refusal;
            return;
        }

        const int32_t* ids   = llama_model_target_layer_ids(model);
        const uint32_t n_ids = llama_model_target_layer_ids_n(model);
        if (ids == nullptr || n_ids == 0) {
            err = "EAGLE-3 v2 GGUF has no target_layers metadata";
            return;
        }
        const uint32_t n_tgt_layers = static_cast<uint32_t>(llama_model_n_layer(mtgt));
        taps_.reserve(n_ids);
        for (uint32_t i = 0; i < n_ids; ++i) {
            if (ids[i] < 0 || static_cast<uint32_t>(ids[i]) > n_tgt_layers) {
                err = log::format("EAGLE-3 v2 target_layer %d out of range [0, %u]", ids[i], n_tgt_layers);
                return;
            }
            taps_.push_back(static_cast<uint32_t>(ids[i]));
        }

        n_vocab_       = llama_vocab_n_tokens(llama_model_get_vocab(model));
        n_embd_tgt_    = llama_model_n_embd_inp(mtgt);
        n_embd_dec_    = llama_model_n_embd_inp(model);
        n_embd_enc_    = static_cast<int>(taps_.size()) * n_embd_tgt_;
        max_draft_ctx_ = llama_model_eagle3_v2_max_ctx(model);
        if (max_draft_ctx_ == 0) max_draft_ctx_ = kEagle3V2DefaultMaxCtx;

        if (n_embd_dec_ != n_embd_tgt_) {
            err = log::format("EAGLE-3 v2 embedding_length %d != target %d", n_embd_dec_, n_embd_tgt_);
            return;
        }
        if (n_vocab_ != llama_vocab_n_tokens(llama_model_get_vocab(mtgt))) {
            err = log::format("EAGLE-3 v2 vocab %d != target vocab %d", n_vocab_,
                              llama_vocab_n_tokens(llama_model_get_vocab(mtgt)));
            return;
        }

        n_draft_ = std::clamp(n_draft > 0 ? n_draft : kEagle3V2DefaultDrafts, 1, kEagle3V2MaxDrafts);

        // Size the draft KV cache to min(target per-seq ctx, max_draft_ctx + headroom) * n_seq
        // so 131K target sessions keep compact 32K draft KV memory.
        const uint32_t tgt_ctx_seq = llama_n_ctx_seq(ctx_tgt);
        const uint32_t dft_ctx_seq = std::min<uint32_t>(tgt_ctx_seq, max_draft_ctx_ + static_cast<uint32_t>(n_draft_) + 16);

        llama_context_params cp  = llama_context_default_params();
        cp.n_ctx                 = dft_ctx_seq * static_cast<uint32_t>(n_seq);
        cp.kv_unified            = kv_unified;
        cp.swa_full              = false;
        cp.n_ubatch              = static_cast<uint32_t>(std::max(n_ubatch, std::max(n_seq, 64)));
        cp.n_batch               = cp.n_ubatch;
        cp.n_seq_max             = static_cast<uint32_t>(n_seq);
        cp.n_rs_seq              = 0;
        cp.n_outputs_max         = static_cast<uint32_t>(std::max(n_seq, 1));
        cp.n_outputs_max_per_seq = 1;
        cp.ctx_other             = ctx_tgt;
        const DsparkKvPlan kvp   = dspark_kv_plan(kv_k, kv_v);
        cp.flash_attn_type       = kvp.flash_attn_on ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.type_k                = eagle3_kv_ggml(kvp.type_k);
        cp.type_v                = eagle3_kv_ggml(kvp.type_v);
        cp.n_threads             = threads;
        cp.n_threads_batch       = threads;

        ctx_dft_ = llama_init_from_model(model, cp);
        if (ctx_dft_ == nullptr) {
            err = log::format("llama.cpp could not create EAGLE-3 v2 draft context (K/V %s:%s)",
                              kvp.type_k.c_str(), kvp.type_v.c_str());
            return;
        }
        n_ubatch_dft_ = static_cast<int>(llama_n_ubatch(ctx_dft_));
        llama_set_causal_attn(ctx_dft_, true);
        llama_set_embeddings_nextn(ctx_dft_, true, /*masked=*/false);

        // Enable target tap extraction; prefer zero-copy device buffer when supported.
        for (uint32_t lid : taps_) llama_set_embeddings_layer_inp(ctx_tgt_, lid, true);
        llama_set_embeddings_layer_inp_dev(ctx_tgt_, true);
        use_dev_ = llama_supports_embd_row(ctx_dft_);
        if (!use_dev_) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt_, false);
        }

        bt_ = llama_batch_ext_init(ctx_tgt_);
        bd_ = llama_batch_ext_init(ctx_dft_);
        if (bt_ == nullptr || bd_ == nullptr) {
            err = "could not allocate llama_batch_ext for EAGLE-3 v2";
            return;
        }

        lanes_.reserve(static_cast<size_t>(n_seq));
        const size_t ring_rows = static_cast<size_t>(n_draft_ + 2);
        for (int s = 0; s < n_seq; ++s) {
            Lane ln;
            ln.ring = DsparkRing(ring_rows, static_cast<size_t>(n_embd_dec_));
            lanes_.push_back(std::move(ln));
        }

        log::info("eagle3_v2",
                  "EAGLE-3 v2 drafter (Neutrino-2 NF4): %d draft steps, max_draft_ctx=%u, K/V=%s:%s, "
                  "taps=%zu (%s), min_p=%.3f",
                  n_draft_, max_draft_ctx_, kvp.type_k.c_str(), kvp.type_v.c_str(),
                  taps_.size(), use_dev_ ? "device-zero-copy" : "host-copy", min_p_);
    }

    ~LlamaEagle3V2() override {
        if (bd_ != nullptr) llama_batch_ext_free(bd_);
        if (bt_ != nullptr) llama_batch_ext_free(bt_);
        if (ctx_dft_ != nullptr) llama_free(ctx_dft_);
    }

    bool ok() const { return bd_ != nullptr && bt_ != nullptr && ctx_dft_ != nullptr; }
    int  n_draft() const { return n_draft_; }

    llama_context* draft_context() const override { return ctx_dft_; }
    size_t         draft_head_device_bytes() const override { return 0; }

    int decode(const int* toks, size_t n, size_t pos, int seq, bool all_logits) override {
        const SpecPart p{ seq, toks, n, pos, all_logits };
        return decode_multi(&p, 1);
    }

    int decode_multi(const SpecPart* parts, size_t n_parts) override {
        llama_batch_ext_clear(bt_);
        for (size_t k = 0; k < n_parts; ++k) {
            for (size_t i = 0; i < parts[k].n; ++i) {
                const int32_t idx = llama_batch_ext_add_token(bt_, parts[k].seq, parts[k].toks[i]);
                if (idx < 0) return -1;
                const llama_pos p = static_cast<llama_pos>(parts[k].pos + i);
                llama_batch_ext_set_pos(bt_, idx, &p);
                if (parts[k].all_logits) llama_batch_ext_set_output_logits(bt_, idx, true);
            }
        }
        const int r = llama_process(ctx_tgt_, LLAMA_PROCESS_TYPE_DECODE, bt_);
        if (r != 0) return r;
        size_t off = 0;
        for (size_t k = 0; k < n_parts; ++k) {
            const int ri = inject(parts[k], off);
            if (ri != 0) return ri;
            off += parts[k].n;
        }
        return 0;
    }

    std::vector<int> draft(int seq, int id_last, size_t pos0, int n_max) override {
        std::vector<int> out;
        DraftPart        p{ seq, id_last, pos0, n_max, &out };
        draft_multi(&p, 1);
        return out;
    }

    void draft_multi(DraftPart* parts, size_t n_parts) override {
        const size_t w = static_cast<size_t>(n_embd_dec_);

        std::vector<int>   budget(n_parts, 0);
        std::vector<int>   cur_tok(n_parts, 0);
        std::vector<bool>  active(n_parts, false);
        std::vector<bool>  touched(n_parts, false);
        std::vector<float> cur_carried(n_parts * w, 0.0f);

        int max_steps = 0;
        for (size_t k = 0; k < n_parts; ++k) {
            DraftPart& p = parts[k];
            p.out->clear();
            if (p.probs != nullptr) p.probs->clear();
            const int b = eagle3_v2_step_budget(n_draft_, p.n_max, p.pos0, max_draft_ctx_);
            if (b <= 0) continue;
            Lane&        ln = lanes_[static_cast<size_t>(p.seq)];
            const float* c0 = ln.ring.get(static_cast<int64_t>(p.pos0) - 1);
            if (c0 == nullptr) {
                if (ln.no_context++ == 0)
                    log::verbose("eagle3_v2",
                                 "lane %d: no carried_0 row for position %zu: no draft this step (logged once)",
                                 p.seq, p.pos0 > 0 ? p.pos0 - 1 : 0);
                continue;
            }
            budget[k]  = b;
            cur_tok[k] = p.id_last;
            active[k]  = true;
            std::memcpy(cur_carried.data() + k * w, c0, w * sizeof(float));
            if (b > max_steps) max_steps = b;
        }

        if (max_steps == 0) return;

        std::vector<int32_t> batch_idx(n_parts, -1);
        const size_t         vocab = static_cast<size_t>(n_vocab_);

        for (int step = 0; step < max_steps; ++step) {
            llama_batch_ext_clear(bd_);
            std::fill(batch_idx.begin(), batch_idx.end(), -1);
            bool any = false;

            for (size_t k = 0; k < n_parts; ++k) {
                if (!active[k] || step >= budget[k]) continue;
                DraftPart&    p   = parts[k];
                const int32_t idx = llama_batch_ext_add_token(bd_, p.seq, cur_tok[k]);
                if (idx < 0) {
                    active[k] = false;
                    continue;
                }
                const llama_pos pos = static_cast<llama_pos>(p.pos0 + static_cast<size_t>(step));
                llama_batch_ext_set_pos(bd_, idx, &pos);
                llama_batch_ext_set_output_logits(bd_, idx, true);
                if (!llama_batch_ext_set_embd_state(bd_, idx, llama_embd{ cur_carried.data() + k * w, 1, w })) {
                    log::warn("eagle3_v2", "draft context rejected embd_state: stopping draft");
                    active[k] = false;
                    continue;
                }
                batch_idx[k] = idx;
                touched[k]   = true;
                any          = true;
            }
            if (!any) break;

            const FtracePhase ftp(GGML_FTRACE_PHASE_OTHER);
            const int         rc = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);
            if (rc != 0) {
                log::warn("eagle3_v2", "draft step %d failed (%d): stopping chain", step, rc);
                break;
            }

            const float* next_carried_all = llama_get_embeddings_nextn(ctx_dft_);
            for (size_t k = 0; k < n_parts; ++k) {
                if (batch_idx[k] < 0) continue;
                DraftPart&   p      = parts[k];
                const float* logits = llama_get_logits_ith(ctx_dft_, batch_idx[k]);
                if (logits == nullptr) {
                    active[k] = false;
                    continue;
                }
                const bool need_prob = (min_p_ > 0.0) || (p.probs != nullptr);
                float      top1_p    = 1.0f;
                const int  nxt       = eagle3_v2_pick_top1(logits, vocab, need_prob, &top1_p);
                if (nxt < 0) {
                    active[k] = false;
                    continue;
                }
                if (p.probs != nullptr) p.probs->push_back(top1_p);
                if (min_p_ > 0.0 && static_cast<double>(top1_p) < min_p_) {
                    active[k] = false;
                    continue;
                }
                p.out->push_back(nxt);
                cur_tok[k] = nxt;
                if (next_carried_all != nullptr) {
                    std::memcpy(cur_carried.data() + k * w,
                                next_carried_all + static_cast<size_t>(batch_idx[k]) * w,
                                w * sizeof(float));
                } else {
                    active[k] = false;
                }
            }
        }

        // Remove speculative draft KV entries at >= pos0 so verified context K/V lands cleanly.
        llama_memory_t md = llama_get_memory(ctx_dft_);
        for (size_t k = 0; k < n_parts; ++k) {
            if (!touched[k]) continue;
            llama_memory_seq_rm(md, parts[k].seq, static_cast<llama_pos>(parts[k].pos0), -1);
        }
    }

    void reset(int /*seq*/) override {}
    void accept(int /*seq*/, int /*n_accepted*/) override {}

    bool seq_rm(int seq, size_t from) override {
        llama_memory_t mt = llama_get_memory(ctx_tgt_);
        llama_memory_t md = llama_get_memory(ctx_dft_);
        Lane&          ln = lanes_[static_cast<size_t>(seq)];
        if (!llama_memory_seq_rm(mt, seq, static_cast<llama_pos>(from), -1)) {
            llama_memory_seq_rm(mt, seq, -1, -1);
            llama_memory_seq_rm(md, seq, -1, -1);
            ln.ring.clear();
            return false;
        }
        llama_memory_seq_rm(md, seq, static_cast<llama_pos>(from), -1);
        ln.ring.trim(static_cast<int64_t>(from));
        return true;
    }

    Bytes carried_state(int seq, size_t n) override {
        if (n == 0 || n > static_cast<size_t>(max_draft_ctx_)) return {};
        const size_t               size = llama_state_seq_get_size_ext(ctx_dft_, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const std::vector<uint8_t> ring = lanes_[static_cast<size_t>(seq)].ring.save(static_cast<int64_t>(n));
        const uint64_t             sz   = size;
        Bytes s = spec_state_alloc(SpecStateKind::Eagle3V2WindowRing, n, 8 + size + ring.size());
        uint8_t* at = s.data() + kSpecStateHeader;
        std::memcpy(at, &sz, 8);
        if (size > 0 &&
            llama_state_seq_get_data_ext(ctx_dft_, at + 8, size, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size)
            return {};
        std::memcpy(at + 8 + size, ring.data(), ring.size());
        return s;
    }

    void set_carried_state(int seq, size_t n, const Bytes& state) override {
        llama_memory_t md = llama_get_memory(ctx_dft_);
        Lane&          ln = lanes_[static_cast<size_t>(seq)];
        if (n == 0) {
            llama_memory_seq_rm(md, seq, -1, -1);
            ln.ring.clear();
            return;
        }
        if (n > static_cast<size_t>(max_draft_ctx_)) {
            llama_memory_seq_rm(md, seq, -1, -1);
            ln.ring.clear();
            return;
        }
        SpecStateView    v;
        DsparkStateParts parts;
        bool ok = spec_state_view(state, SpecStateKind::Eagle3V2WindowRing, n, v) &&
                  dspark_state_split(v.data, v.size, parts);
        if (ok && parts.win_size > 0)
            ok = llama_state_seq_set_data_ext(ctx_dft_, v.data + parts.win_off, parts.win_size, seq,
                                              LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == parts.win_size;
        if (ok) ok = ln.ring.load(static_cast<int64_t>(n), v.data + parts.ring_off, parts.ring_size);
        if (ln.health.on_restore(ok)) {
            llama_memory_seq_rm(md, seq, -1, -1);
            ln.ring.clear();
            log::warn("eagle3_v2",
                      "lane %d: draft state restore failed at %zu tokens (%s); stepping aside until prefill "
                      "(failures: %llu)",
                      seq, n, state.empty() ? "none saved" : "refused",
                      static_cast<unsigned long long>(ln.health.restore_failures));
            return;
        }
        llama_memory_seq_rm(md, seq, static_cast<llama_pos>(n), -1);
    }

    int state_failures() const override {
        uint64_t f = 0;
        for (const Lane& ln : lanes_) f += ln.health.restore_failures;
        return static_cast<int>(f);
    }

    void prefill_plan(int seq, size_t n_end, const std::vector<size_t>& ckpts) override {
        Lane& ln = lanes_[static_cast<size_t>(seq)];
        ln.n_end = static_cast<int64_t>(n_end);
        ln.ckpts.assign(ckpts.begin(), ckpts.end());
    }

    bool set_kv_windows(const uint32_t* n_cells, int n) override {
        return llama_memory_seq_windows(llama_get_memory(ctx_dft_), n_cells, n);
    }

private:
    struct Lane {
        DsparkRing           ring;
        int64_t              n_end      = -1;
        std::vector<int64_t> ckpts;
        uint64_t             no_context = 0;
        DsparkLaneHealth     health;
    };

    int inject(const SpecPart& p, size_t off) {
        const size_t n_inj = eagle3_v2_inject_span(p.pos, p.n, max_draft_ctx_);
        if (n_inj == 0) return 0;   // stepped aside above max_draft_ctx

        Lane&                     ln = lanes_[static_cast<size_t>(p.seq)];
        std::vector<const float*> src(taps_.size());
        if (!use_dev_) {
            for (size_t k = 0; k < taps_.size(); ++k) {
                src[k] = llama_get_embeddings_layer_inp(ctx_tgt_, taps_[k]);
                if (src[k] == nullptr) return -1;
            }
        }

        const size_t  ch   = static_cast<size_t>(n_ubatch_dft_);
        const size_t  we   = static_cast<size_t>(n_embd_enc_);
        const size_t  wt   = static_cast<size_t>(n_embd_tgt_);
        const size_t  wd   = static_cast<size_t>(n_embd_dec_);
        const int64_t rows = static_cast<int64_t>(ln.ring.rows());

        for (size_t at = 0; at < n_inj; at += ch) {
            const size_t  n_chunk = std::min(ch, n_inj - at);
            const int64_t lo      = static_cast<int64_t>(p.pos + at);
            const int64_t hi      = lo + static_cast<int64_t>(n_chunk);
            const bool    want    = dspark_chunk_needs_rows(lo, hi, p.all_logits, ln.n_end, ln.ckpts, rows) ||
                                    (at + n_chunk == n_inj);

            if (!use_dev_) {
                feat_.resize(n_chunk * we);
                for (size_t k = 0; k < taps_.size(); ++k)
                    for (size_t i = 0; i < n_chunk; ++i)
                        std::memcpy(feat_.data() + i * we + k * wt,
                                    src[k] + (off + at + i) * wt,
                                    wt * sizeof(float));
            }

            llama_batch_ext_clear(bd_);
            for (size_t i = 0; i < n_chunk; ++i) {
                const int32_t idx = use_dev_
                        ? llama_batch_ext_add_embd_row(bd_, p.seq, static_cast<int32_t>(off + at + i))
                        : llama_batch_ext_add_embd(bd_, p.seq, llama_embd{ feat_.data() + i * we, 1, we });
                if (idx < 0) return -1;
                const llama_pos q = static_cast<llama_pos>(lo + static_cast<int64_t>(i));
                llama_batch_ext_set_pos(bd_, idx, &q);
            }

            llama_set_embeddings_nextn_skip(ctx_dft_, !want);
            const FtracePhase ftp(GGML_FTRACE_PHASE_OTHER);
            const int         rc = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);
            llama_set_embeddings_nextn_skip(ctx_dft_, false);
            if (rc != 0) {
                log::error("eagle3_v2", "lane %d: inject %zu rows at %lld failed (%d)",
                           p.seq, n_chunk, static_cast<long long>(lo), rc);
                return rc;
            }
            if (!want) continue;

            const float* f = llama_get_embeddings_nextn(ctx_dft_);
            if (f == nullptr) {
                log::error("eagle3_v2", "lane %d: draft context returned no carried_0 rows", p.seq);
                return -1;
            }
            for (size_t i = 0; i < n_chunk; ++i) {
                ln.ring.put(lo + static_cast<int64_t>(i), f + i * wd);
            }
        }
        return 0;
    }

    llama_context*        ctx_tgt_       = nullptr;
    llama_context*        ctx_dft_       = nullptr;
    llama_batch_ext*      bt_            = nullptr;
    llama_batch_ext*      bd_            = nullptr;
    std::vector<uint32_t> taps_;
    std::vector<float>    feat_;
    std::vector<Lane>     lanes_;
    int                   n_draft_       = kEagle3V2DefaultDrafts;
    int                   n_vocab_       = 0;
    int                   n_embd_tgt_    = 0;
    int                   n_embd_dec_    = 0;
    int                   n_embd_enc_    = 0;
    int                   n_ubatch_dft_  = 64;
    uint32_t              max_draft_ctx_ = kEagle3V2DefaultMaxCtx;
    double                min_p_         = 0.0;
    bool                  use_dev_       = false;
};

}  // namespace

std::unique_ptr<LlamaSpec> make_llama_eagle3_v2(llama_model* model_dft, llama_context* ctx_tgt, int& n_draft,
                                                int n_seq, int n_ubatch, int threads, double min_p, bool kv_unified,
                                                const std::string& kv_k, const std::string& kv_v, std::string& err) {
    auto s = std::make_unique<LlamaEagle3V2>(model_dft, ctx_tgt, n_draft, n_seq, n_ubatch, threads, min_p, kv_unified,
                                             kv_k, kv_v, err);
    if (!s->ok() || !err.empty()) return nullptr;
    n_draft = s->n_draft();
    return s;
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
