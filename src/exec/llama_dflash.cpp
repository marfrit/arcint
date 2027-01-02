// The DFlash2 drafter for the libllama engine (llama_spec.h,
// --llama-dflash-gguf), on libllama alone: llama.cpp's draft-dflash at the
// pin (common/speculative.cpp, common_speculative_impl_draft_dflash,
// :981-1429) with the server's cycle around it
// (tools/server/server-context.cpp). The common library is not linked (see
// llama_spec.cpp). docs/campaigns/dflash2-agent.md is the design.
//
// The drafter is a five-layer model of its own architecture (`dflash`,
// src/models/dflash.cpp) that keeps a K/V cache of the target's hidden
// states, a 2,048-position sliding window:
// - after every target decode (prompt chunks and verifies alike) the target's
//   inputs of the drafter's target layers (llama_get_embeddings_layer_inp,
//   five rows of n_embd a token) are concatenated per token and decoded into
//   the draft context as an embedding batch at the tokens' positions: the
//   drafter writes them into its cache as K/V ("KV injection",
//   dflash.cpp:844-916); where the target writes those layer inputs into its
//   device buffer and the drafter can read it (llama_supports_embd_row), the
//   batch names their rows there instead and nothing of them crosses the host
//   (llama_batch_ext_add_embd_row), which is how the pin's own draft-dflash
//   reads them (common/speculative.cpp:1125-1136, :1225-1244);
// - a draft is one drafter decode of [id_last, mask x N] at pos0..pos0+N,
//   non-causal over the injected context and the block (dflash.cpp:953-1045)
//   with the target's LM head; the DFlash2 selector packs each position's
//   top-k candidates and their transition scores into the nextn rows
//   (dflash.cpp:550-639), and the walk (exec/dflash_walk.h) picks the drafts;
// - the block's K/V then leave the draft cache, so the verify's features land
//   there (server-context.cpp:3444); after the verify walk both contexts are
//   cut at the accepted end (server-context.cpp:4529).
// The target's recurrent rollback (n_rs_seq) and arcint's verify walk are the
// MTP path's: nothing in them is MTP-specific.
// A context checkpoint carries the drafter's window, as the server's does
// (carried_state).
// Beyond the reference: a prefill injects only the prompt rows the drafter's
// window and the prefill's checkpoints need (kDflashPrefillRows,
// prefill_plan), and a decode whose rows are all outside the plan has the
// target extract no layer inputs at all (set_features).
#include "exec/llama_spec.h"

#ifdef ARCINT_LLAMA

#include <llama-ext.h>   // staging API of the pinned llama.cpp: layer inputs, nextn rows, DFlash metadata
#include <llama.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "exec/dflash_mask.h"
#include "exec/dflash_plan.h"
#include "exec/dflash_walk.h"
#include "exec/ftrace_phase.h"
#include "exec/spec_state.h"
#include "exec/state_trace.h"
#include "util/log.h"

#ifndef ARCINT_DFLASH_RED
#define ARCINT_DFLASH_RED 0
#endif

namespace lgc {
namespace {

// Prompt rows a prefill injects into the drafter: its 2,048-position window
// plus a 512-row ubatch. Beyond the reference (llama.cpp injects every
// prompt row): the drafter attends 2,048 positions, so rows further back
// reach no draft; the operator's decision, 2026-10-16
// (docs/campaigns/dflash2-agent.md, open question 5). The window before
// each context checkpoint the same prefill takes is injected too
// (prefill_plan), so a checkpoint carries the drafter state the reference
// would have saved with it.
constexpr size_t kDflashPrefillRows = 2560;

// ARCINT_DFLASH_FEAT_DEV: the target's layer features handed to the drafter through the layer input device
// buffer (llama_set_embeddings_layer_inp_dev + llama_batch_ext_add_embd_row) instead of host copies.
// Default on since the B70 CHECK (184 rows, 0 mismatches, tolerance 0) and host-vs-dev greedy parity
// (identical 420 B) passed; an explicit 0 stays the host fallback (the CHECK reference).
#ifndef ARCINT_DFLASH_FEAT_DEV_DEFAULT
#define ARCINT_DFLASH_FEAT_DEV_DEFAULT 1
#endif

class LlamaDflash final : public LlamaSpec {
public:
    LlamaDflash(llama_model* model, llama_context* ctx_tgt, int n_draft, int n_seq, int n_ubatch, int threads,
                double min_p, bool kv_unified, std::string& err)
        : ctx_tgt_(ctx_tgt), min_p_(static_cast<float>(min_p)) {
        char arch[64] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        if (std::string(arch) != "dflash") {
            err = log::format("the drafter is a '%s' model, not a DFlash drafter ('dflash')", arch);
            return;
        }
        const llama_model* tgt = llama_get_model(ctx_tgt);
        top_k_ = llama_model_dflash_selector_top_k(model);
        char meta[32] = {};
        if (top_k_ <= 0 || llama_model_meta_val_str(model, "lilicorr.candidate_topk", meta, sizeof(meta)) >= 0) {
            err = "the drafter has no DFlash2 selector (a DFlash1, LiliCorr or DSpark drafter without a Markov "
                  "context); --llama-dflash-gguf drives DFlash2 and Inkling 2's DSpark";
            return;
        }
        const int32_t* ids = llama_model_target_layer_ids(model);
        const uint32_t n_ids = llama_model_target_layer_ids_n(model);
        if (ids == nullptr || n_ids == 0) {
            err = "the drafter names no target layers (dflash.target_layers)";
            return;
        }
        n_embd_tgt_ = llama_model_n_embd(tgt);
        n_embd_dec_ = llama_model_n_embd(model);
        // the drafter's input rows are n_ids x its own n_embd
        // (llama_model_dflash::load_arch_hparams), the target's features
        // n_ids x the target's: one width
        if (n_embd_dec_ != n_embd_tgt_ || llama_model_n_embd_out(model) != n_embd_dec_) {
            err = log::format("the drafter's width %d does not match the model's %d", n_embd_dec_, n_embd_tgt_);
            return;
        }
        const int n_vocab_dft = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const int n_vocab_tgt = llama_vocab_n_tokens(llama_model_get_vocab(tgt));
        n_vocab_tgt_ = n_vocab_tgt;
        int n_vocab_tgt_padded = n_vocab_tgt;
        {
            char tgt_arch[64] = {};
            if (llama_model_meta_val_str(tgt, "general.architecture", tgt_arch, sizeof(tgt_arch)) >= 0) {
                char key[96] = {};
                std::snprintf(key, sizeof(key), "%s.vocab_size", tgt_arch);
                if (llama_model_meta_val_str(tgt, key, meta, sizeof(meta)) >= 0) {
                    const int v = std::atoi(meta);
                    if (v > n_vocab_tgt_padded) n_vocab_tgt_padded = v;
                }
            }
        }
        if (n_vocab_dft != n_vocab_tgt && n_vocab_dft != n_vocab_tgt_padded) {
            if (n_vocab_tgt_padded != n_vocab_tgt)
                err = log::format("the drafter's vocabulary (%d) is not the model's (%d, padded %d)",
                                  n_vocab_dft, n_vocab_tgt, n_vocab_tgt_padded);
            else
                err = log::format("the drafter's vocabulary (%d) is not the model's (%d)", n_vocab_dft, n_vocab_tgt);
            return;
        }
        if (static_cast<size_t>(top_k_) + static_cast<size_t>(top_k_) * static_cast<size_t>(top_k_) >
            static_cast<size_t>(n_embd_dec_)) {
            err = log::format("the selector's %d candidates do not fit a row of %d", top_k_, n_embd_dec_);
            return;
        }
        const int n_layer_tgt = llama_model_n_layer(tgt);
        for (uint32_t k = 0; k < n_ids; ++k) {
            // the converter writes the checkpoint's ids + 1: layer input i is
            // the output of layer i - 1 (conversion/qwen.py:825)
            int32_t id = ids[k];
#if ARCINT_DFLASH_RED == 1
            id -= 1;   // red case: the checkpoint's ids without the converter's + 1 (the wrong layers)
#endif
            if (id < 0 || id > n_layer_tgt) {
                err = log::format("the drafter's target layer %d is not a layer of the model (0-%d)", id, n_layer_tgt);
                return;
            }
            layers_.push_back(static_cast<uint32_t>(id));
        }
        n_embd_enc_ = static_cast<int>(n_ids) * n_embd_tgt_;

        // the block: llama.cpp's dflash.block_size (default 16), drafts up
        // to block_size - 1 (common/speculative.cpp:1045-1097)
        int block = 16;
        if (llama_model_meta_val_str(model, "dflash.block_size", meta, sizeof(meta)) >= 0) block = std::atoi(meta);
        if (block < 2) {
            err = log::format("the drafter's block size %d drafts nothing", block);
            return;
        }
        n_draft_ = std::min(n_draft, block - 1);
        if (n_draft_ < n_draft)
            log::warn("dflash", "--llama-dflash %d exceeds the drafter's trained block of %d: %d drafts", n_draft, block,
                      n_draft_);
        bool causal = false;
        if (llama_model_meta_val_str(model, "dflash.attention.causal", meta, sizeof(meta)) >= 0)
            causal = std::strcmp(meta, "true") == 0;
        mask_ = llama_vocab_mask(llama_model_get_vocab(model));
        if (mask_ == LLAMA_TOKEN_NULL) {
            // A drafter-only GGUF carries no tokenizer: it declares tokenizer.ggml.model = "no_vocab" and its
            // vocabulary size in dflash.vocab_size, and llama_vocab's no_vocab path returns before it reads
            // tokenizer.ggml.mask_token_id (llama-vocab.cpp:2293-2316), so special_mask_id stays LLAMA_TOKEN_NULL.
            // dflash_mask.h reads the key the file does carry, bound-checked against the draft's vocabulary,
            // which the check above already made the target's.
            char meta_mask[32] = {};
            const bool has_mask_key =
                llama_model_meta_val_str(model, "tokenizer.ggml.mask_token_id", meta_mask, sizeof(meta_mask)) >= 0;
            const int id = dflash_mask_token(kDflashNoToken, has_mask_key ? meta_mask : nullptr, n_vocab_dft);
            if (id != kDflashNoToken) {
                mask_ = static_cast<llama_token>(id);
                log::info("dflash", "the drafter's mask token %d comes from its tokenizer.ggml.mask_token_id "
                                    "(a drafter-only file has no vocabulary to resolve it in)", id);
            }
        }
        if (mask_ == LLAMA_TOKEN_NULL) {
            err = "the drafter's vocabulary has no mask token";
            return;
        }
        n_swa_ = std::max(0, llama_model_n_swa(model));

        // the draft context, as llama.cpp makes it (common/speculative.cpp:
        // 2572-2700): the target's n_ctx and stream layout, no recurrent
        // snapshots, ctx_other = the target (embeddings and LM head), the
        // draft's default f16 cache, outputs a block a lane. Not llama.cpp's
        // library default swa_full = true: that sizes the sliding-window
        // cache to the whole context (common's default is false)
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = llama_n_ctx(ctx_tgt);
        cp.kv_unified      = kv_unified;
        cp.swa_full        = false;
        // every lane's block fits one ubatch (the selector reads whole
        // blocks of one ubatch, dflash.cpp:560-567); injections are cut into
        // chunks of it; the batch is the ubatch. llama.cpp reserves the
        // compute buffer for a token ubatch of this size, and the dflash
        // graph computes the LM head for every row: n_ubatch x the
        // vocabulary in f32 (the target's 512: 485 MiB at 248,320 tokens).
        // llama.cpp's draft context takes --spec-draft-n-ubatch for it
        // (common/arg.cpp:4178, speculative.cpp:2609-2611)
        const int block_rows = n_seq * (n_draft_ + 1);
        cp.n_ubatch        = static_cast<uint32_t>(std::max(n_ubatch, block_rows));
        cp.n_batch         = cp.n_ubatch;
        cp.n_seq_max       = static_cast<uint32_t>(n_seq);
        cp.n_rs_seq        = 0;
        cp.n_outputs_max         = static_cast<uint32_t>(block_rows);
        cp.n_outputs_max_per_seq = 1;
        cp.ctx_other       = ctx_tgt;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.n_threads       = threads;
        cp.n_threads_batch = threads;
        ctx_dft_           = llama_init_from_model(model, cp);
        if (ctx_dft_ == nullptr) {
            err = "llama.cpp could not create the DFlash draft context";
            return;
        }
        n_ubatch_dft_ = static_cast<int>(llama_n_ubatch(ctx_dft_));
        llama_set_causal_attn(ctx_dft_, causal);
        // DFlash2 reads its lattice from the nextn rows, one a token, and no
        // logits (common/speculative.cpp:1137)
        llama_set_embeddings_nextn(ctx_dft_, true, /*masked=*/false);
        for (uint32_t id : layers_) llama_set_embeddings_layer_inp(ctx_tgt, id, true);
        llama_set_embeddings_layer_inp_hc_mixed(ctx_tgt, llama_model_dflash_hc_mixed(llama_get_model(ctx_dft_)));
        // Where the taps are read: the target can keep the layer inputs in a device buffer and the drafter read
        // its rows there (the pin's llama_batch_ext_add_embd_row), so nothing of them crosses the host. Its rows
        // are the enabled layers in ascending layer id order, the drafter's input row is them in this GGUF's
        // order, so the two agree only when the ids ascend (common/speculative.cpp:1125-1136 makes the same
        // condition). Otherwise, or without a backend that can read the buffer, the rows stay host copies.
        std::string ls;
        for (uint32_t id : layers_) ls += (ls.empty() ? "" : ",") + std::to_string(id);
        // the feature handoff device-to-device: the device buffer's columns are in ascending layer id order,
        // the host feature_ columns in the GGUF's target_layers order; strictly ascending is the precondition
        bool ascending = true;
        for (size_t k = 1; k < layers_.size(); ++k)
            if (layers_[k - 1] >= layers_[k]) ascending = false;
        const char * dev_env = std::getenv("ARCINT_DFLASH_FEAT_DEV");
        bool want_dev = dev_env != nullptr ? std::atoi(dev_env) != 0 : ARCINT_DFLASH_FEAT_DEV_DEFAULT != 0;
        const bool dev_explicit_off = dev_env != nullptr && std::atoi(dev_env) == 0;
        const char * chk_env = std::getenv("ARCINT_DFLASH_FEAT_DEV_CHECK");
        bool want_check = chk_env != nullptr && std::atoi(chk_env) != 0;
        if (want_check && dev_explicit_off) {
            log::warn("dflash", "ARCINT_DFLASH_FEAT_DEV_CHECK=1 with ARCINT_DFLASH_FEAT_DEV=0: the check is off (the host path has nothing to compare); feature-dev refusals=1");
            ++feat_dev_refusals_;
            want_check = false;
        }
        if (want_check) want_dev = true;
        if (want_dev && ascending) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt_, true);
            dev_features_ = llama_supports_embd_row(ctx_dft_);
            if (!dev_features_) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt_, false);
                ++feat_dev_refusals_;
                log::warn("dflash", "feature device handoff unavailable: the draft context cannot read embd rows; "
                          "running the host path%s; feature-dev refusals=%llu",
                          want_check ? " (the feature check is off)" : "", static_cast<unsigned long long>(feat_dev_refusals_));
            } else if (want_check) {
                llama_set_embeddings_layer_inp_dev_check(ctx_tgt_, true);
                check_features_ = true;
            }
        } else if (want_dev) {
            ++feat_dev_refusals_;
            log::warn("dflash", "feature device handoff unavailable: target layers [%s] are not strictly ascending; "
                      "running the host path; feature-dev refusals=%llu", ls.c_str(), static_cast<unsigned long long>(feat_dev_refusals_));
        }
        bt_ = llama_batch_ext_init(ctx_tgt);
        bd_ = llama_batch_ext_init(ctx_dft_);
        if (bt_ == nullptr || bd_ == nullptr) {
            err = "the batches for the target's layer inputs or the drafter could not be allocated";
            return;
        }
        lanes_.resize(static_cast<size_t>(n_seq));
        // off unless a start asks for it: the deferred path reorders the drafter's injections against the
        // target's accept, and that sequencing has no card row on this tree yet
        const char * defer_env = std::getenv("ARCINT_DFLASH_DEFER_INJECT");
        defer_inject_ = defer_env != nullptr && std::atoi(defer_env) != 0;

        // DFlash2's lattice walk on the device (the draft context's h_nextn buffer, the OpenCL proc): off by
        // default; ARCINT_DFLASH_WALK_CHECK=1 turns it on and compares the drafted ids with the host walk on
        // the same rows, tolerance 0
        const char * walk_env = std::getenv("ARCINT_DFLASH_WALK");
        bool want_walk = walk_env != nullptr && std::atoi(walk_env) != 0;
        const char * walk_chk_env = std::getenv("ARCINT_DFLASH_WALK_CHECK");
        bool want_walk_check = walk_chk_env != nullptr && std::atoi(walk_chk_env) != 0;
        if (want_walk_check) want_walk = true;
        if (want_walk) {
            if (llama_set_embeddings_nextn_dev(ctx_dft_, true)) {
                walk_dev_ = true;
                walk_check_ = want_walk_check;
            } else {
                ++walk_refusals_;
                log::warn("dflash", "the lattice walk device buffer is unavailable: the host walk stays active%s; walk-dev refusals=%llu",
                          want_walk_check ? " (the walk check is off)" : "", static_cast<unsigned long long>(walk_refusals_));
            }
        }

        log::info("dflash", "DFlash2 drafter: %d drafts a block of %d, top-%d selector, target layer inputs %s, "
                            "read from %s, window %d, %s attention, p_min %.2f, verify inject %s; draft context of n_ctx %u (its cache holds the window), ubatch %d",
                  n_draft_, block, top_k_, ls.c_str(),
                  dev_features_ ? "the target's device buffer" : "host copies", n_swa_, causal ? "causal" : "non-causal",
                  static_cast<double>(min_p_), defer_inject_ ? "deferred (accepted rows only)" : "immediate (all rows)",
                  llama_n_ctx(ctx_dft_), n_ubatch_dft_);
        log::info("dflash", "DFlash2 target features: %s", dev_features_
                  ? (check_features_ ? "device buffer (CHECK: comparing against the host extraction, tolerance 0)" : "device buffer")
                  : "host copies");
        if (walk_dev_)
            log::info("dflash", "DFlash2 lattice walk: %s", walk_check_ ? "device buffer (CHECK: comparing the drafted ids with the host walk, tolerance 0)" : "device buffer");
#if ARCINT_DFLASH_RED != 0
        log::warn("dflash", "THIS BUILD IS THE DFLASH RED CASE %d (ARCINT_DFLASH_RED): not for serving", ARCINT_DFLASH_RED);
#endif
    }

    ~LlamaDflash() override {
        if (ctx_tgt_ != nullptr) {
            // the last injection's read of the target's layer input buffer is on this queue: it goes before the buffer
            if (ctx_dft_ != nullptr) llama_synchronize(ctx_dft_);
            llama_set_embeddings_layer_inp_dev(ctx_tgt_, false);
            for (uint32_t id : layers_) llama_set_embeddings_layer_inp(ctx_tgt_, id, false);
            llama_set_embeddings_layer_inp_hc_mixed(ctx_tgt_, false);
        }
        if (bt_ != nullptr) llama_batch_ext_free(bt_);
        if (bd_ != nullptr) llama_batch_ext_free(bd_);
        if (ctx_dft_ != nullptr) llama_free(ctx_dft_);
    }

    bool ok() const { return bd_ != nullptr; }
    int  n_draft() const { return n_draft_; }

    void feature_check_report(uint64_t* rows, uint64_t* mismatches) override {
        *rows        = feat_check_rows_;
        *mismatches  = feat_check_mismatches_;
        feat_check_rows_ = feat_check_mismatches_ = 0;
    }

    llama_context* draft_context() const override { return ctx_dft_; }
    size_t draft_head_device_bytes() const override { return 0; }   // shares the target's head

    int decode(const int* toks, size_t n, size_t pos, int seq, bool all_logits) override {
        const SpecPart p{ seq, toks, n, pos, all_logits };
        return decode_multi(&p, 1);
    }

    // One target decode of every part, then each part's rows into the
    // drafter (common_speculative_process after every target decode).
    // For a single-lane verify batch with deferred injection enabled, the
    // drafter injection waits until accept(seq, n_accepted) so rejected draft
    // rows are never fed into ctx_dft_ or later removed by seq_rm.
    int decode_multi(const SpecPart* parts, size_t n_parts) override {
        const int rf = flush_pending();
        if (rf != 0) return rf;
        llama_batch_ext_clear(bt_);
        for (size_t k = 0; k < n_parts; ++k)
            for (size_t i = 0; i < parts[k].n; ++i) {
                const int32_t idx = llama_batch_ext_add_token(bt_, parts[k].seq, parts[k].toks[i]);
                if (idx < 0) return -1;
                const llama_pos p = static_cast<llama_pos>(parts[k].pos + i);
                llama_batch_ext_set_pos(bt_, idx, &p);
                if (parts[k].all_logits) llama_batch_ext_set_output_logits(bt_, idx, true);
            }
        // The rows this decode injects: when the plan leaves every part out, the target need not extract any
        // layer input for it - no device write, no host copy
        bool any_rows = false;
        for (size_t k = 0; k < n_parts && !any_rows; ++k) {
            const SpecPart& p = parts[k];
            any_rows = dflash_first_row(lanes_[static_cast<size_t>(p.seq)].keep, p.pos, p.n, p.all_logits) < p.n;
        }
        set_features(any_rows);
        const int r = llama_process(ctx_tgt_, LLAMA_PROCESS_TYPE_DECODE, bt_);
        if (r != 0) return r;
#if ARCINT_DFLASH_RED != 5
        // Single-lane verify: defer until accept() tells us which rows survived
        // walk_verify(). Multi-lane combined verifies stay immediate because
        // mu_ is released before each lane calls accept().
        if (defer_inject_ && n_parts == 1 && parts[0].all_logits && parts[0].n > 0) {
            pending_ = PendingInject{ true, parts[0].seq, parts[0].pos, parts[0].n, 0 };
            return 0;
        }
#endif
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

    // One drafter decode of every lane's block [id_last, mask x N] at
    // pos0..pos0+N (always N + 1 positions: one graph shape, llama.cpp's
    // n_max + 1), the walk truncated to each lane's budget, then the blocks'
    // K/V out of the draft cache
    void draft_multi(DraftPart* parts, size_t n_parts) override {
        if (flush_pending() != 0) return;
        llama_batch_ext_clear(bd_);
        std::vector<int32_t> beg(n_parts, -1);
        const int            n_block = n_draft_ + 1;
        for (size_t k = 0; k < n_parts; ++k) {
            DraftPart& p = parts[k];
            p.out->clear();
#if ARCINT_DFLASH_RED == 9
            continue;   // the diagnostic: no drafts, the layer inputs and the injection as served
#endif
            if (p.n_max <= 0) continue;
            check_window(p.seq, p.pos0);
            for (int i = 0; i < n_block; ++i) {
                const int32_t idx = llama_batch_ext_add_token(bd_, p.seq, i == 0 ? p.id_last : mask_);
                if (idx < 0) return;
                if (i == 0) beg[k] = idx;
#if ARCINT_DFLASH_RED == 3
                const llama_pos pos = static_cast<llama_pos>(p.pos0 + static_cast<size_t>(i) + 1);   // red case: the block off by one
#else
                const llama_pos pos = static_cast<llama_pos>(p.pos0 + static_cast<size_t>(i));
#endif
                llama_batch_ext_set_pos(bd_, idx, &pos);
            }
        }
        bool any = false;
        for (int32_t b : beg) any |= b >= 0;
        if (!any) return;
        const FtracePhase ftp(GGML_FTRACE_PHASE_OTHER);
        const int rc = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);
        const size_t stride = static_cast<size_t>(n_embd_dec_);
        std::vector<int32_t> walk_nmax, walk_ids, walk_counts;
        bool dev_walk_done = false;
        if (rc == 0 && walk_dev_) {
            walk_nmax.assign(n_parts, 0);
            for (size_t k = 0; k < n_parts; ++k) {
                if (beg[k] >= 0) walk_nmax[k] = std::min(parts[k].n_max, n_draft_);
            }
            walk_ids.assign(n_parts * static_cast<size_t>(n_draft_), 0);
            walk_counts.assign(n_parts, 0);
            dev_walk_done = llama_dflash_walk_dev(ctx_dft_, static_cast<int32_t>(n_parts), beg.data(), walk_nmax.data(),
                                                  n_block, top_k_, min_p_, n_draft_, walk_ids.data(), walk_counts.data());
            if (!dev_walk_done) {
                ++walk_refusals_;
                if (walk_refusal_logs_++ < 2)
                    log::warn("dflash", "the device lattice walk is unavailable: falling back to the host walk; "
                                       "walk-dev refusals=%llu", static_cast<unsigned long long>(walk_refusals_));
            }
        }
        const float* lattice = rc == 0 && !walk_dev_ ? llama_get_embeddings_nextn(ctx_dft_) : nullptr;
        if (rc != 0) log::warn("dflash", "the drafter's decode failed (%d): no drafts this step", rc);
        for (size_t k = 0; k < n_parts; ++k) {
            if (beg[k] < 0) continue;
            DraftPart& p = parts[k];
            const int nmax = std::min(p.n_max, n_draft_);
            if (dev_walk_done) {
                const int count = std::min(walk_counts[k], nmax);
                if (walk_counts[k] < 0 || walk_counts[k] > nmax) {
                    ++walk_check_diffs_;
                    log::warn("dflash", "lane %d: the device walk's count %d is outside 0..%d", p.seq, walk_counts[k], nmax);
                }
                for (int i = 0; i < count; ++i) p.out->push_back(walk_ids[k * static_cast<size_t>(n_draft_) + i]);
                if (walk_check_) {
                    // tolerance 0: the same rows read back from the device buffer, the host walk's own picks
                    std::vector<float> hbuf(stride * static_cast<size_t>(n_block));
                    std::vector<int> expect;
                    if (llama_get_embeddings_nextn_rows(ctx_dft_, beg[k], n_block, hbuf.data()))
                        expect = dflash_walk(hbuf.data(), static_cast<size_t>(n_block), stride, top_k_, min_p_, nmax);
                    uint64_t diff = 0;
                    if (expect.size() != static_cast<size_t>(count)) {
                        diff += 1;
                    } else {
                        for (size_t i = 0; i < expect.size(); ++i) diff += expect[i] != (*p.out)[i] ? 1 : 0;
                    }
                    ++walk_check_sites_;
                    walk_check_diffs_ += diff;
                    if (diff != 0 || walk_check_sites_ <= 4)
                        log::warn("dflash", "DFLASHWALK-CHECK lane %d: rows=%d stride=%zu top_k=%d drafted=%d expected=%zu "
                                  "differ=%llu sites=%llu total-differ=%llu%s", p.seq, n_block, stride, top_k_, count,
                                  expect.size(), static_cast<unsigned long long>(diff),
                                  static_cast<unsigned long long>(walk_check_sites_),
                                  static_cast<unsigned long long>(walk_check_diffs_), diff != 0 ? " RED" : "");
                    if (diff != 0) std::abort();
                }
            } else if (rc == 0 && walk_dev_) {
                // the proc refused or the kernel was not built: the device buffer still holds the rows
                std::vector<float> hbuf(stride * static_cast<size_t>(n_block));
                if (llama_get_embeddings_nextn_rows(ctx_dft_, beg[k], n_block, hbuf.data()))
                    *p.out = dflash_walk(hbuf.data(), static_cast<size_t>(n_block), stride, top_k_, min_p_, nmax);
                else
                    ++walk_refusals_;
            } else if (lattice != nullptr) {
                *p.out = dflash_walk(lattice + static_cast<size_t>(beg[k]) * stride, static_cast<size_t>(n_block), stride,
                                     top_k_, min_p_, nmax);
            }
            // Padded-vocab drafters (e.g. 201024 vs unpadded 200058) can emit a padding id
            // outside [0, n_vocab_tgt_); truncate at the first out-of-range id so the target's
            // verify batch never fails with an invalid token id.
            for (size_t i = 0; i < p.out->size(); ++i) {
                if ((*p.out)[i] < 0 || (*p.out)[i] >= n_vocab_tgt_) {
                    p.out->resize(i);
                    break;
                }
            }
#if ARCINT_DFLASH_RED != 4
            // the block leaves; the verify's features land at pos0.. next
            llama_memory_seq_rm(llama_get_memory(ctx_dft_), p.seq, static_cast<llama_pos>(p.pos0), -1);
#endif
        }
    }

    void reset(int seq) override {
        if (pending_.valid && pending_.seq == seq) pending_ = {};
    }

    // Inject only the accepted prefix (anchor + n_accepted drafts) of a
    // deferred single-lane verify batch before seq_rm() cuts the rejected tail.
    void accept(int seq, int n_accepted) override {
        if (!pending_.valid || pending_.seq != seq) return;
        const PendingInject p = pending_;
        pending_ = {};
        const size_t n_keep = dflash_accepted_rows(p.n, n_accepted);
        if (n_keep == 0) return;
        const SpecPart part{ p.seq, nullptr, n_keep, p.pos, true };
        if (inject(part, p.off) != 0) {
            // a rejected-row condition is not a served-request failure: the drafter keeps the rows it had and
            // the next round refills them, so the request goes on and only this round's drafts are dropped
            log::warn("dflash", "DFlash2 draft injection of %zu accepted rows failed; the drafter keeps its rows", n_keep);
        }
    }

    bool seq_rm(int seq, size_t from) override {
        if (pending_.valid && pending_.seq == seq) {
            const PendingInject p = pending_;
            pending_ = {};
            const size_t n_keep = dflash_rows_before(p.pos, p.n, from);
            if (n_keep > 0) {
                const SpecPart part{ p.seq, nullptr, n_keep, p.pos, true };
                if (inject(part, p.off) != 0)
                    log::warn("dflash", "DFlash2 draft injection of %zu rows before a cut failed; the drafter keeps its rows", n_keep);
            }
        }
        llama_memory_t mt = llama_get_memory(ctx_tgt_);
        llama_memory_t md = llama_get_memory(ctx_dft_);
        if (!llama_memory_seq_rm(mt, seq, static_cast<llama_pos>(from), -1)) {
            llama_memory_seq_rm(mt, seq, -1, -1);
            llama_memory_seq_rm(md, seq, -1, -1);
            return false;
        }
#if ARCINT_DFLASH_RED == 5
        if (from == 0)   // red case: the rejected rows stay in the drafter (a sequence is still cleared)
#endif
            llama_memory_seq_rm(md, seq, static_cast<llama_pos>(from), -1);
        return true;
    }

    // the drafter's window K/V (its sliding-window cache: PARTIAL_ONLY
    // writes the SWA caches only, llama-kv-cache.cpp:2280), as the server's
    // checkpoint.update_dft (server-context.cpp:2597)
    Bytes carried_state(int seq, size_t n) override {
#if ARCINT_DFLASH_RED == 6
        (void) seq;
        (void) n;
        return {};   // red case: checkpoints without the drafter's state
#else
        if (n == 0) return {};
        if (pending_.valid && pending_.seq == seq && flush_pending() != 0) return {};
        const size_t size = llama_state_seq_get_size_ext(ctx_dft_, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (size == 0) return {};
        Bytes s = spec_state_alloc(SpecStateKind::DflashWindow, n, size);
        if (llama_state_seq_get_data_ext(ctx_dft_, s.data() + kSpecStateHeader, size, seq,
                                         LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size)
            return {};
        return s;
#endif
    }

    // after a checkpoint's restore: its window back (the server's load_dft,
    // server-context.cpp:3770-3771), cut to n; without one the drafter's
    // sequence starts empty and the next injections refill it
    void set_carried_state(int seq, size_t n, const Bytes& state) override {
        if (pending_.valid && pending_.seq == seq) pending_ = {};
        llama_memory_t md = llama_get_memory(ctx_dft_);
        SpecStateView  v;
        if (n == 0 || !spec_state_view(state, SpecStateKind::DflashWindow, n, v)) {
            llama_memory_seq_rm(md, seq, -1, -1);
            log::verbose("dflash", "lane %d: no drafter state with the checkpoint at %zu tokens: the window refills", seq, n);
            return;
        }
        if (llama_state_seq_set_data_ext(ctx_dft_, v.data, v.size, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != v.size) {
            llama_memory_seq_rm(md, seq, -1, -1);
            log::warn("dflash", "lane %d: loading the drafter's state at %zu tokens failed: the window refills", seq, n);
            return;
        }
        llama_memory_seq_rm(md, seq, static_cast<llama_pos>(n), -1);
    }

    // the prompt rows the drafter takes: the last kDflashPrefillRows before
    // n_end (its window at the first draft; at least the window) and the
    // window before each checkpoint (its saved state); the others stay out.
    // A drafter without a sliding window attends every row: it takes them all
    void prefill_plan(int seq, size_t n_end, const std::vector<size_t>& ckpts) override {
        Lane& ln = lanes_[static_cast<size_t>(seq)];
        ln.keep.clear();
#if ARCINT_DFLASH_RED == 8
        (void) n_end;
        (void) ckpts;
        return;   // the equivalence arm: every prompt row, as the reference injects them
#endif
        if (n_swa_ <= 0) return;
        const size_t w    = static_cast<size_t>(n_swa_);
        const size_t rows = std::max(kDflashPrefillRows, w);
        ln.keep.emplace_back(n_end > rows ? n_end - rows : 0, n_end);
        for (size_t c : ckpts) ln.keep.emplace_back(c > w ? c - w : 0, c);
    }

    bool set_kv_windows(const uint32_t* n_cells, int n) override {
        return llama_memory_seq_windows(llama_get_memory(ctx_dft_), n_cells, n);
    }

private:
    struct Lane {
        // a prefill's prompt rows the drafter takes, [from, to) ranges
        // (prefill_plan); none planned: every row
        DflashKeep keep;
        uint64_t   mismatches = 0;   // drafts whose drafter did not end where the target does
    };

    struct PendingInject {
        bool   valid = false;
        int    seq   = 0;
        size_t pos   = 0;
        size_t n     = 0;
        size_t off   = 0;
    };

    // Inject a deferred verify batch in full if another operation arrives
    // before accept() consumed it (e.g. a second lane entering decode_multi()).
    int flush_pending() {
        if (!pending_.valid) return 0;
        const PendingInject p = pending_;
        pending_ = {};
        const SpecPart part{ p.seq, nullptr, p.n, p.pos, true };
        return inject(part, p.off);
    }

    // The target's extraction of the layers this drafter reads, on or off for the
    // decode that follows: a decode whose rows the plan drops needs none of it, so
    // no layer input is written to the device buffer or copied to the host for it.
    // The device buffer goes with the layers - libllama's graph writes every
    // enabled layer into it and expects the buffer to hold exactly them
    // (llm_graph_context::build_layer_inp_dev) - and it is one allocation either
    // way, so a flip costs the reserve it forces, once a change and not once a
    // decode (the plan's decisions are monotone over a prefill: out, then in)
    void set_features(bool on) {
        if (on == features_on_) return;
        if (!on && dev_features_) {
            // the buffer goes with the flag, and this queue is the one that reads it
            llama_synchronize(ctx_dft_);
            llama_set_embeddings_layer_inp_dev(ctx_tgt_, false);
        }
        for (uint32_t id : layers_) llama_set_embeddings_layer_inp(ctx_tgt_, id, on);
        if (on && dev_features_) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt_, true);
            if (!llama_supports_embd_row(ctx_dft_)) {
                // the buffer did not come back (an allocation that no longer fits): the host copies still work
                dev_features_   = false;
                check_features_ = false;
                ++feat_dev_refusals_;
                if (!warned_dev_) log::warn("dflash", "the target's layer input device buffer did not come back: the "
                                                      "drafter reads its rows from host copies from here on");
                warned_dev_ = true;
            }
        }
        features_on_ = on;
    }

    // The part's rows (from batch offset `off` of the target's decode) into
    // the drafter at their positions: the target layers' inputs side by side
    // a token, in chunks of the draft ubatch (common/speculative.cpp:1209-1271).
    // A prompt part injects its rows from the first one in a planned range
    // on (the ranges end at batch boundaries: a checkpoint starts a batch,
    // n_end ends the last, so a part's rows in them are its tail); a
    // verify's are all injected, as the reference injects every row
    int inject(const SpecPart& p, size_t off) {
        Lane&        ln = lanes_[static_cast<size_t>(p.seq)];
        const size_t i0 = dflash_first_row(ln.keep, p.pos, p.n, p.all_logits);
        if (i0 >= p.n) return 0;
        llama_memory_t  md    = llama_get_memory(ctx_dft_);
        const llama_pos start = static_cast<llama_pos>(p.pos + i0);
        // past rows that stayed out: the drafter's cells start a new run (the
        // rows before reach no draft; a checkpoint that needed them is saved)
        if (!p.all_logits) {
            const llama_pos pm = llama_memory_seq_pos_max(md, p.seq);
            if (pm >= 0 && start > pm + 1) llama_memory_seq_rm(md, p.seq, -1, -1);
        }
        // the host extraction is computed on the host path, and in CHECK mode beside the device handoff
        const bool host_feat = !dev_features_ || check_features_;
        std::vector<const float*> src(host_feat ? layers_.size() : 0);
        if (host_feat) {
            for (size_t k = 0; k < layers_.size(); ++k) {
                src[k] = llama_get_embeddings_layer_inp(ctx_tgt_, layers_[k]);
                if (src[k] == nullptr) return -1;
            }
        }
        const size_t n_rows = p.n - i0;
        const size_t ch     = static_cast<size_t>(n_ubatch_dft_);
        const size_t we     = static_cast<size_t>(n_embd_enc_);
        const size_t wt     = static_cast<size_t>(n_embd_tgt_);
        std::vector<float> dev_row(check_features_ ? we : 0);
        for (size_t at = 0; at < n_rows; at += ch) {
            const size_t n_chunk = std::min(ch, n_rows - at);
            // this injected row's row in the target's batch
            const auto row_of = [&](size_t i) -> size_t {
#if ARCINT_DFLASH_RED == 2
                return off + i0 + at + (n_chunk - 1 - i);   // red case: the rows shuffled (reversed)
#else
                return off + i0 + at + i;
#endif
            };
            if (host_feat) {
                feat_.resize(n_chunk * we);
                for (size_t k = 0; k < layers_.size(); ++k)
                    for (size_t i = 0; i < n_chunk; ++i)
                        std::memcpy(feat_.data() + i * we + k * wt, src[k] + row_of(i) * wt, wt * sizeof(float));
            }
            llama_batch_ext_clear(bd_);
            for (size_t i = 0; i < n_chunk; ++i) {
                const llama_pos q      = start + static_cast<llama_pos>(at + i);
                // an M-RoPE draft reads four positions an embedding row
                // (llama_batch_ext::set_token_pos), the others the first
                const llama_pos pos[4] = { q, q, q, 0 };
                int32_t idx;
                if (dev_features_) {
                    // the row arithmetic is the host path's: target batch row of this part's token
                    const size_t row = row_of(i);
                    if (row > static_cast<size_t>(INT32_MAX)) return -1;
                    idx = llama_batch_ext_add_embd_row(bd_, p.seq, static_cast<int32_t>(row));
                } else {
                    idx = llama_batch_ext_add_embd(bd_, p.seq, llama_embd{ feat_.data() + i * we, 1, we });
                }
                if (idx < 0) return -1;
                llama_batch_ext_set_pos(bd_, idx, pos);
            }
            if (check_features_) {
                // tolerance 0: both rows carry the same bits of the same target layer tensors; the device row is
                // row-indexed by target batch index, layers in ascending id order, as the host feature_ columns are
                for (size_t i = 0; i < n_chunk; ++i) {
                    const size_t row = row_of(i);
                    ++feat_check_rows_;
                    if (!llama_get_embeddings_layer_inp_dev_row(ctx_tgt_, static_cast<int64_t>(row), dev_row.data())) {
                        ++feat_check_mismatches_;
                        if (feat_check_mismatch_logs_++ == 0)
                            log::warn("dflash", "lane %d: feature device CHECK: no device row %zu at pos %d", p.seq, row,
                                      static_cast<int>(start + static_cast<llama_pos>(at + i)));
                        continue;
                    }
                    if (std::memcmp(feat_.data() + i * we, dev_row.data(), we * sizeof(float)) != 0) {
                        ++feat_check_mismatches_;
                        if (feat_check_mismatch_logs_++ < 4)
                            log::warn("dflash", "lane %d: feature device CHECK: row %zu at pos %d differs from the host row",
                                      p.seq, row, static_cast<int>(start + static_cast<llama_pos>(at + i)));
                    }
                }
            }
            const FtracePhase ftp(GGML_FTRACE_PHASE_OTHER);
            const int rc = llama_process(ctx_dft_, LLAMA_PROCESS_TYPE_DECODE, bd_);
            if (rc != 0) {
                log::error("dflash", "lane %d: injecting %zu rows at %d into the drafter failed (%d)", p.seq, n_chunk,
                           static_cast<int>(start + static_cast<llama_pos>(at)), rc);
                return rc;
            }
        }
        if (state_trace_on()) {
            const llama_pos dft_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft_), p.seq);
            st_inject(0, p.seq, static_cast<long long>(p.pos),
                      static_cast<long long>(p.pos + p.n),
                      static_cast<long long>(dft_max));
        }
        return 0;
    }

    // Before a draft at pos0 the drafter holds the target's rows through
    // pos0 - 1, as the server's begin() checks (common/speculative.cpp:
    // 1155-1171): a drafter that ends elsewhere drafts from a stale or
    // shifted window. Counted and logged once a lane; the drafts stay
    // verified either way
    void check_window(int seq, size_t pos0) {
        const llama_pos pd = llama_memory_seq_pos_max(llama_get_memory(ctx_dft_), seq);
        if (pd == static_cast<llama_pos>(pos0) - 1) return;
        Lane& ln = lanes_[static_cast<size_t>(seq)];
        if (ln.mismatches++ == 0)
            log::warn("dflash", "lane %d: the drafter holds positions up to %d before a draft at %zu (the target's %d): "
                                "its window and the target disagree", seq, static_cast<int>(pd), pos0,
                      static_cast<int>(pos0) - 1);
    }

    llama_context*        ctx_tgt_     = nullptr;
    llama_context*        ctx_dft_     = nullptr;
    llama_batch_ext*      bt_          = nullptr;
    llama_batch_ext*      bd_          = nullptr;
    std::vector<uint32_t> layers_;   // the target layers whose inputs the drafter takes
    std::vector<float>    feat_;     // one injection chunk: [n, n_layers x n_embd]
    std::vector<Lane>     lanes_;
    float                 min_p_       = 0.0f;
    int                   n_draft_     = 0;
    int                   n_vocab_tgt_ = 0;
    int                   top_k_       = 0;
    int                   n_embd_tgt_  = 0;
    int                   n_embd_dec_  = 0;
    int                   n_embd_enc_  = 0;
    int                   n_ubatch_dft_ = 512;
    int                   n_swa_       = 0;
    llama_token           mask_        = LLAMA_TOKEN_NULL;
    bool                  dev_features_ = false;   // the drafter reads the target's layer input device buffer
    bool                  check_features_ = false; // ARCINT_DFLASH_FEAT_DEV_CHECK: host compare beside the device path
    bool                  features_on_ = true;     // the target extracts the layers this drafter reads
    bool                  defer_inject_ = false;   // ARCINT_DFLASH_DEFER_INJECT=1: inject only accepted verify rows
    bool                  walk_dev_    = false;    // ARCINT_DFLASH_WALK=1: the lattice walk over the h_nextn device buffer
    bool                  walk_check_  = false;    // ARCINT_DFLASH_WALK_CHECK=1: host compare beside the device walk
    bool                  warned_dev_  = false;
    uint64_t              walk_refusals_ = 0, walk_refusal_logs_ = 0, walk_check_sites_ = 0, walk_check_diffs_ = 0;
    PendingInject         pending_;
    uint64_t              feat_check_rows_ = 0, feat_check_mismatches_ = 0, feat_check_mismatch_logs_ = 0;
    uint64_t              feat_dev_refusals_ = 0;  // preconditions that kept the device handoff off (loud, never silent)
};

}  // namespace

std::unique_ptr<LlamaSpec> make_llama_dflash(llama_model* model_dft, llama_context* ctx_tgt, int& n_draft, int n_seq,
                                             int n_ubatch, int threads, double min_p, bool kv_unified,
                                             std::string& err) {
    auto s = std::make_unique<LlamaDflash>(model_dft, ctx_tgt, n_draft, n_seq, n_ubatch, threads, min_p, kv_unified, err);
    if (!s->ok() || !err.empty()) return nullptr;
    n_draft = s->n_draft();
    return s;
}

}  // namespace lgc

#endif  // ARCINT_LLAMA
