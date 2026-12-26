// Dory 2.0 self-speculative loop decoding driver implementing LlamaSpec (TQ #454):
//
// Each speculative round for a lane `seq` running at `target_loops` (> `draft_loops`):
//   1. `llama_memory_seq_cp(mem, seq, seq_dft, -1, -1)` — zero-copy Attention KV
//      sharing in the unified pool + copy-on-write GDP recurrent state fork.
//   2. `llama_set_dory_loops(ctx_tgt, draft_loops)` — run up to `n_draft` 1-token
//      causal steps on `seq_dft` starting with `id_last` at `pos0`, stopping early
//      if `min_p > 0` and top-1 softmax probability drops below `min_p`.
//   3. `llama_memory_seq_rm(mem, seq_dft, -1, -1)` — free `seq_dft` temporary KV
//      cells and recurrent cell; `seq` is untouched.
//   4. `llama_set_dory_loops(ctx_tgt, target_loops)` — verify `[id_last, d_0, ...]`
//      in a single batched target decode on `seq`; rejected tail rolls back both
//      Attention KV and GDP recurrent+conv state via `rs_replay` (patch 0622).
//
// When a lane's active `target_loops <= draft_loops` (e.g. a per-request k=1
// request under --llama-dory-max-loops), `draft()` returns `{}` cleanly.
#include "exec/llama_spec.h"

#ifdef ARCINT_LLAMA

#include "exec/dory_loop_draft_plan.h"
#include "util/log.h"

#include <llama-ext.h>
#include <llama.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace lgc {
namespace {

class LlamaDoryLoopDraft final : public LlamaSpec {
public:
    LlamaDoryLoopDraft(llama_context* ctx_tgt, int n_draft, int draft_loops, int n_seq,
                       double min_p, std::function<int(int)> target_loops_fn)
        : ctx_tgt_(ctx_tgt),
          n_draft_(n_draft),
          draft_loops_(draft_loops),
          n_seq_(std::max(1, n_seq)),
          seq_dft_(dory_loop_draft_scratch_seq(n_seq)),
          min_p_(min_p),
          target_loops_fn_(std::move(target_loops_fn)) {
        const llama_model* model = llama_get_model(ctx_tgt_);
        n_vocab_ = static_cast<int>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
        bt_ = llama_batch_ext_init(ctx_tgt_);
        bd_ = llama_batch_ext_init(ctx_tgt_);
    }

    ~LlamaDoryLoopDraft() override {
        if (bd_ != nullptr) llama_batch_ext_free(bd_);
        if (bt_ != nullptr) llama_batch_ext_free(bt_);
    }

    bool ok() const { return bt_ != nullptr && bd_ != nullptr && n_vocab_ > 0; }

    int decode(const int* toks, size_t n, size_t pos, int seq, bool all_logits) override {
        const SpecPart p{ seq, toks, n, pos, all_logits };
        return decode_multi(&p, 1);
    }

    int decode_multi(const SpecPart* parts, size_t n_parts) override {
        if (n_parts == 0) return 0;
        std::vector<int> loops(n_parts);
        for (size_t k = 0; k < n_parts; ++k) {
            loops[k] = target_loops_for(parts[k].seq);
        }
        // Heterogeneous loop counts across lanes cannot share one graph execution;
        // returning -1 lets step_combined fall back cleanly to lane-by-lane decode.
        if (!dory_loop_draft_same_loops(loops.data(), n_parts)) {
            return -1;
        }
#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
        if (!llama_set_dory_loops(ctx_tgt_, static_cast<uint32_t>(loops[0]))) {
            log::error("dory-loop-draft", "llama_set_dory_loops(%d) refused on verify", loops[0]);
            return -1;
        }
#endif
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
        return llama_process(ctx_tgt_, LLAMA_PROCESS_TYPE_DECODE, bt_);
    }

    void draft_multi(DraftPart* parts, size_t n_parts) override {
        for (size_t k = 0; k < n_parts; ++k) {
            draft_one(parts[k]);
        }
    }

    std::vector<int> draft(int seq, int id_last, size_t pos0, int n_max) override {
        std::vector<int> out;
        DraftPart        p{ seq, id_last, pos0, n_max, &out, nullptr };
        draft_one(p);
        return out;
    }

    void reset(int seq) override {
        (void) seq;
    }

    void accept(int seq, int n_accepted) override {
        (void) seq;
        (void) n_accepted;
    }

    bool seq_rm(int seq, size_t from) override {
        return llama_memory_seq_rm(llama_get_memory(ctx_tgt_), seq, static_cast<llama_pos>(from), -1);
    }

    Bytes carried_state(int seq, size_t n) override {
        (void) seq;
        (void) n;
        return {};
    }

    void set_carried_state(int seq, size_t n, const Bytes& state) override {
        (void) seq;
        (void) n;
        (void) state;
    }

    bool set_kv_windows(const uint32_t* n_cells, int n) override {
        (void) n_cells;
        (void) n;
        return true;
    }

private:
    int target_loops_for(int seq) const {
        if (target_loops_fn_) {
            const int v = target_loops_fn_(seq);
            if (v > 0) return v;
        }
#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
        return static_cast<int>(llama_get_dory_loops(ctx_tgt_));
#else
        return draft_loops_ + 1;
#endif
    }

    void draft_one(DraftPart& p) {
        p.out->clear();
        if (p.probs != nullptr) p.probs->clear();
        if (p.seq < 0 || p.seq >= n_seq_) return;
        const int tgt = target_loops_for(p.seq);
        const int lim = std::min(p.n_max, n_draft_);
        if (!dory_loop_draft_active(tgt, draft_loops_, lim)) return;

        llama_memory_t mem = llama_get_memory(ctx_tgt_);
        // Defensive clear before forking, then zero-copy KV + COW recurrent fork.
        llama_memory_seq_rm(mem, seq_dft_, -1, -1);
        llama_memory_seq_cp(mem, p.seq, seq_dft_, -1, -1);

        auto cleanup = [&]() {
            llama_memory_seq_rm(mem, seq_dft_, -1, -1);
#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
            llama_set_dory_loops(ctx_tgt_, static_cast<uint32_t>(tgt));
#endif
        };

#ifdef ARCINT_LLAMA_DORY_TURN_LOOPS
        if (!llama_set_dory_loops(ctx_tgt_, static_cast<uint32_t>(draft_loops_))) {
            log::warn("dory-loop-draft", "llama_set_dory_loops(%d) refused on draft; stepping aside", draft_loops_);
            cleanup();
            return;
        }
#else
        cleanup();
        return;
#endif

        const bool need_prob = min_p_ > 0.0 || p.probs != nullptr;
        int        tok       = p.id_last;
        for (int i = 0; i < lim; ++i) {
            llama_batch_ext_clear(bd_);
            const int32_t idx = llama_batch_ext_add_token(bd_, seq_dft_, tok);
            if (idx < 0) break;
            const llama_pos pos = static_cast<llama_pos>(p.pos0 + static_cast<size_t>(i));
            llama_batch_ext_set_pos(bd_, idx, &pos);
            llama_batch_ext_set_output_logits(bd_, idx, true);
            if (llama_process(ctx_tgt_, LLAMA_PROCESS_TYPE_DECODE, bd_) != 0) {
                break;
            }
            const float* logits = llama_get_logits_ith(ctx_tgt_, 0);
            if (logits == nullptr) break;
            float     top_p    = 0.0f;
            const int next_tok = dory_loop_draft_argmax(logits, n_vocab_, need_prob ? &top_p : nullptr);
            if (p.probs != nullptr) p.probs->push_back(top_p);
            if (min_p_ > 0.0 && static_cast<double>(top_p) < min_p_) {
                break;
            }
            p.out->push_back(next_tok);
            tok = next_tok;
        }
        cleanup();
    }

    llama_context*        ctx_tgt_     = nullptr;
    llama_batch_ext*      bt_          = nullptr;
    llama_batch_ext*      bd_          = nullptr;
    int                   n_draft_     = 0;
    int                   draft_loops_ = kDoryLoopDraftLoopsDefault;
    int                   n_seq_       = 1;
    int                   seq_dft_     = 1;
    int                   n_vocab_     = 0;
    double                min_p_       = 0.0;
    std::function<int(int)> target_loops_fn_;
};

}  // namespace

std::unique_ptr<LlamaSpec> make_llama_dory_loop_draft(llama_context* ctx_tgt, int n_draft, int draft_loops,
                                                      int n_seq, double min_p,
                                                      std::function<int(int)> target_loops_fn, std::string& err) {
#ifndef ARCINT_LLAMA_DORY_TURN_LOOPS
    (void) ctx_tgt; (void) n_draft; (void) draft_loops; (void) n_seq; (void) min_p; (void) target_loops_fn;
    err = "this build's llama.cpp lacks dynamic Dory loop switching (contrib/llama.cpp patches 0118/0615/0622)";
    return nullptr;
#else
    if (ctx_tgt == nullptr) {
        err = "null target context";
        return nullptr;
    }
    if (n_draft < 1 || n_draft > kDoryLoopDraftMax) {
        err = "n_draft must be in 1.." + std::to_string(kDoryLoopDraftMax);
        return nullptr;
    }
    if (draft_loops < 1 || draft_loops >= kDoryMaxLoops) {
        err = "draft_loops must be in 1.." + std::to_string(kDoryMaxLoops - 1);
        return nullptr;
    }
    const llama_model* model = llama_get_model(ctx_tgt);
    if (model == nullptr) {
        err = "target context has no model";
        return nullptr;
    }
    const uint32_t loops_max = llama_model_dory_loops_max(model);
    if (loops_max <= static_cast<uint32_t>(draft_loops)) {
        err = "model max loops (" + std::to_string(loops_max) + ") must exceed draft loops (" +
              std::to_string(draft_loops) + ")";
        return nullptr;
    }
    auto drv = std::make_unique<LlamaDoryLoopDraft>(ctx_tgt, n_draft, draft_loops, n_seq, min_p,
                                                    std::move(target_loops_fn));
    if (!drv->ok()) {
        err = "could not allocate llama_batch_ext for Dory loop drafter";
        return nullptr;
    }
    log::info("dory-loop-draft", "armed: draft_loops=%d, n_draft=%d, scratch_seq=%d, min_p=%.3f",
              draft_loops, n_draft, dory_loop_draft_scratch_seq(n_seq), min_p);
    return drv;
#endif
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
