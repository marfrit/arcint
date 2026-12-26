// Lossless CPU N-gram copy-lookup speculative drafter (standalone and hybrid
// overlay over DFlash2 / DSpark / MTP), implementing LlamaSpec.
#include "exec/llama_spec.h"

#ifdef ARCINT_LLAMA

#include "exec/copy_lookup.h"
#include "util/log.h"

#include <llama-ext.h>
#include <llama.h>

#include <algorithm>
#include <vector>

namespace lgc {
namespace {

// Standalone lossless copy-lookup drafter: no draft model, zero VRAM.
class LlamaCopyLookup final : public LlamaSpec {
public:
    LlamaCopyLookup(llama_context* ctx_tgt, int n_draft, int n_seq, int ngram, int min_hit)
        : ctx_tgt_(ctx_tgt), n_draft_(n_draft), min_hit_(std::max(1, min_hit)) {
        lanes_.reserve(static_cast<size_t>(std::max(1, n_seq)));
        for (int i = 0; i < std::max(1, n_seq); ++i) lanes_.emplace_back(ngram);
        // The pin's batch API is context-based (include/llama.h): the batch's capacity is the
        // context's n_batch, and there is no sized init - the three-argument call this replaced
        // matches no declaration in the series (found by TQ #470's build gate, commit 88611b6e).
        bt_ = llama_batch_ext_init(ctx_tgt_);
    }

    ~LlamaCopyLookup() override {
        if (bt_ != nullptr) llama_batch_ext_free(bt_);
    }

    bool ok() const { return bt_ != nullptr; }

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
        for (size_t k = 0; k < n_parts; ++k) {
            if (parts[k].seq >= 0 && static_cast<size_t>(parts[k].seq) < lanes_.size()) {
                lanes_[static_cast<size_t>(parts[k].seq)].feed(parts[k].toks, parts[k].n, parts[k].pos);
            }
        }
        return 0;
    }

    void draft_multi(DraftPart* parts, size_t n_parts) override {
        for (size_t k = 0; k < n_parts; ++k) {
            DraftPart& p = parts[k];
            p.out->clear();
            if (p.probs != nullptr) p.probs->clear();
            if (p.seq < 0 || static_cast<size_t>(p.seq) >= lanes_.size()) continue;
            const int lim = std::min(p.n_max, n_draft_);
            const size_t got = lanes_[static_cast<size_t>(p.seq)].draft(p.id_last, p.pos0, lim, *p.out);
            if (static_cast<int>(got) < min_hit_) p.out->clear();
        }
    }

    std::vector<int> draft(int seq, int id_last, size_t pos0, int n_max) override {
        std::vector<int> out;
        DraftPart        p{ seq, id_last, pos0, n_max, &out, nullptr };
        draft_multi(&p, 1);
        return out;
    }

    void reset(int seq) override {
        if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) lanes_[static_cast<size_t>(seq)].clear();
    }

    void accept(int seq, int n_accepted) override {
        (void) seq;
        (void) n_accepted;
    }

    bool seq_rm(int seq, size_t from) override {
        const bool ok_tgt = llama_memory_seq_rm(llama_get_memory(ctx_tgt_), seq, static_cast<llama_pos>(from), -1);
        if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) {
            if (ok_tgt) lanes_[static_cast<size_t>(seq)].truncate(from);
            else lanes_[static_cast<size_t>(seq)].clear();
        }
        return ok_tgt;
    }

    Bytes carried_state(int seq, size_t n) override {
        if (seq < 0 || static_cast<size_t>(seq) >= lanes_.size()) return {};
        return lanes_[static_cast<size_t>(seq)].save_state(n);
    }

    void set_carried_state(int seq, size_t n, const Bytes& state) override {
        if (seq < 0 || static_cast<size_t>(seq) >= lanes_.size()) return;
        lanes_[static_cast<size_t>(seq)].load_state(n, state);
    }

    bool set_kv_windows(const uint32_t* n_cells, int n) override {
        (void) n_cells;
        (void) n;
        return true;   // no draft KV context
    }

private:
    llama_context*              ctx_tgt_ = nullptr;
    llama_batch_ext*            bt_      = nullptr;
    int                         n_draft_ = 0;
    int                         min_hit_ = 1;
    std::vector<CopyLookupLane> lanes_;
};

// Hybrid overlay: tries CPU 4-gram copy-lookup first; lanes with a match of
// >= min_hit tokens skip the inner GPU drafter (DFlash2 / DSpark / MTP), while
// misses fall seamlessly through to the inner drafter.
class LlamaCopyLookupOverlay final : public LlamaSpec {
public:
    LlamaCopyLookupOverlay(std::unique_ptr<LlamaSpec> inner, int inner_n_draft, int copy_max, int n_seq,
                           int ngram, int min_hit)
        : inner_(std::move(inner)),
          inner_n_draft_(inner_n_draft),
          copy_max_(copy_max),
          min_hit_(std::max(1, min_hit)) {
        lanes_.reserve(static_cast<size_t>(std::max(1, n_seq)));
        for (int i = 0; i < std::max(1, n_seq); ++i) lanes_.emplace_back(ngram);
    }

    int decode(const int* toks, size_t n, size_t pos, int seq, bool all_logits) override {
        const int r = inner_->decode(toks, n, pos, seq, all_logits);
        if (r == 0 && seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) {
            lanes_[static_cast<size_t>(seq)].feed(toks, n, pos);
        }
        return r;
    }

    int decode_multi(const SpecPart* parts, size_t n_parts) override {
        const int r = inner_->decode_multi(parts, n_parts);
        if (r == 0) {
            for (size_t k = 0; k < n_parts; ++k) {
                if (parts[k].seq >= 0 && static_cast<size_t>(parts[k].seq) < lanes_.size()) {
                    lanes_[static_cast<size_t>(parts[k].seq)].feed(parts[k].toks, parts[k].n, parts[k].pos);
                }
            }
        }
        return r;
    }

    void draft_multi(DraftPart* parts, size_t n_parts) override {
        std::vector<DraftPart> misses;
        misses.reserve(n_parts);
        for (size_t k = 0; k < n_parts; ++k) {
            DraftPart& p = parts[k];
            p.out->clear();
            if (p.probs != nullptr) p.probs->clear();
            bool hit = false;
            if (p.seq >= 0 && static_cast<size_t>(p.seq) < lanes_.size()) {
                const int lim = std::min(p.n_max, copy_max_);
                const size_t got = lanes_[static_cast<size_t>(p.seq)].draft(p.id_last, p.pos0, lim, *p.out);
                if (static_cast<int>(got) >= min_hit_) {
                    hit = true;
                } else {
                    p.out->clear();
                }
            }
            if (!hit) {
                DraftPart sub = p;
                sub.n_max     = std::min(p.n_max, inner_n_draft_);
                misses.push_back(sub);
            }
        }
        if (!misses.empty()) {
            inner_->draft_multi(misses.data(), misses.size());
        }
    }

    std::vector<int> draft(int seq, int id_last, size_t pos0, int n_max) override {
        std::vector<int> out;
        DraftPart        p{ seq, id_last, pos0, n_max, &out, nullptr };
        draft_multi(&p, 1);
        return out;
    }

    void reset(int seq) override {
        if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) lanes_[static_cast<size_t>(seq)].clear();
        inner_->reset(seq);
    }

    void accept(int seq, int n_accepted) override { inner_->accept(seq, n_accepted); }

    bool seq_rm(int seq, size_t from) override {
        const bool ok = inner_->seq_rm(seq, from);
        if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) {
            if (ok) lanes_[static_cast<size_t>(seq)].truncate(from);
            else lanes_[static_cast<size_t>(seq)].clear();
        }
        return ok;
    }

    Bytes carried_state(int seq, size_t n) override {
        const Bytes in_state = inner_->carried_state(seq, n);
        Bytes       cp_state;
        if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) {
            cp_state = lanes_[static_cast<size_t>(seq)].save_state(n);
        }
        return pack_copy_overlay_state(in_state, cp_state);
    }

    void set_carried_state(int seq, size_t n, const Bytes& state) override {
        Bytes in_state, cp_state;
        if (unpack_copy_overlay_state(state, in_state, cp_state)) {
            inner_->set_carried_state(seq, n, in_state);
            if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) {
                lanes_[static_cast<size_t>(seq)].load_state(n, cp_state);
            }
        } else {
            inner_->set_carried_state(seq, n, state);
            if (seq >= 0 && static_cast<size_t>(seq) < lanes_.size()) {
                lanes_[static_cast<size_t>(seq)].clear();
            }
        }
    }

    void prefill_plan(int seq, size_t n_end, const std::vector<size_t>& ckpts) override {
        inner_->prefill_plan(seq, n_end, ckpts);
    }
    int            state_failures() const override { return inner_->state_failures(); }
    llama_context* draft_context() const override { return inner_->draft_context(); }
    size_t         draft_head_device_bytes() const override { return inner_->draft_head_device_bytes(); }
    void           feature_check_report(uint64_t* rows, uint64_t* mismatches) override {
        inner_->feature_check_report(rows, mismatches);
    }
    bool        set_kv_windows(const uint32_t* n_cells, int n) override { return inner_->set_kv_windows(n_cells, n); }
    bool        mtp_policy_on() const override { return inner_->mtp_policy_on(); }
    void        mtp_observe(int seq, const std::vector<float>& probs, int drafted, int accepted, int rows,
                            double ms, size_t pos) override {
        inner_->mtp_observe(seq, probs, drafted, accepted, rows, ms, pos);
    }
    std::string mtp_cost_table() const override { return inner_->mtp_cost_table(); }

private:
    std::unique_ptr<LlamaSpec>  inner_;
    int                         inner_n_draft_ = 0;
    int                         copy_max_      = 0;
    int                         min_hit_       = 4;
    std::vector<CopyLookupLane> lanes_;
};

}  // namespace

std::unique_ptr<LlamaSpec> make_llama_copy_lookup(llama_context* ctx_tgt, int n_draft, int n_seq, int ngram,
                                                  int min_hit, std::string& err) {
    auto p = std::make_unique<LlamaCopyLookup>(ctx_tgt, n_draft, n_seq, ngram, min_hit);
    if (!p->ok()) {
        err = "could not allocate batch for copy-lookup drafter";
        return nullptr;
    }
    log::info("spec", "copy-lookup drafter ready: max=%d ngram=%d min_hit=%d (0 B VRAM, lossless)",
              n_draft, ngram, min_hit);
    return p;
}

std::unique_ptr<LlamaSpec> make_llama_copy_lookup_overlay(std::unique_ptr<LlamaSpec> inner, int inner_n_draft,
                                                          int copy_max, int n_seq, int ngram, int min_hit) {
    log::info("spec", "copy-lookup overlay enabled: max=%d ngram=%d min_hit=%d over inner drafter (max=%d)",
              copy_max, ngram, min_hit, inner_n_draft);
    return std::make_unique<LlamaCopyLookupOverlay>(std::move(inner), inner_n_draft, copy_max, n_seq, ngram, min_hit);
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
