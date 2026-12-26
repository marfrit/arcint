// The libllama engine's speculative decoding behind a narrow interface: the
// GGUF's MTP head drafting (llama.cpp's draft-mtp, rebuilt on libllama in
// llama_spec.cpp), a DFlash2 drafter (llama.cpp's draft-dflash, rebuilt in
// llama_dflash.cpp) or Inkling 2's DSpark drafter (llama.cpp's draft-dspark
// with #32218's Markov context, rebuilt in llama_dspark.cpp), the target
// verifying.
#pragma once

#ifdef ARCINT_LLAMA

#include "exec/bytes.h"   // Bytes: the drafter's state a checkpoint carries

#include <cstddef>
#include <cstdint>
#include <functional>
#include <ggml.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;

namespace lgc {

// One lane's tokens in a target decode shared by several lanes: the target's
// logits rows of a part start at the sum of the earlier parts' n
struct SpecPart {
    int        seq        = 0;
    const int* toks       = nullptr;
    size_t     n          = 0;
    size_t     pos        = 0;
    bool       all_logits = false;
};

// The combined verify's row map (step_combined, src/exec/backend_llama.cpp):
// part k's logits row i is the batch's row off_k + i, off_k the earlier parts'
// n summed. That holds only when every part asks for every token's logits: a
// part with all_logits false has no rows in the batch (decode above), and the
// rows of every later part would be read from the wrong lane. The combiner
// calls this before its target decode; it throws std::logic_error naming the
// first part without them.
inline void spec_require_all_logits(const SpecPart* parts, size_t n_parts) {
    for (size_t k = 0; k < n_parts; ++k)
        if (!parts[k].all_logits)
            throw std::logic_error("step_combined: part " + std::to_string(k) + " (lane " + std::to_string(parts[k].seq) +
                                   ") asks for no logits; the rows of every later part would be read from the wrong lane");
}

// One lane's drafting in a draft step shared by several lanes: up to n_max
// drafts after id_last at pos0, into *out
struct DraftPart {
    int               seq     = 0;
    int               id_last = 0;
    size_t            pos0    = 0;
    int               n_max   = 0;
    std::vector<int>* out     = nullptr;
    // ARCINT_MTP_TRACE (exec/mtp_trace.h): the head's top probability of every
    // draft step the chain made, in order, then the stopping draft's when
    // --llama-mtp-min-p cut the chain. Null: no probability computed beyond
    // what min-p itself needs, the off switch's zero cost.
    std::vector<float>* probs = nullptr;
};

class LlamaSpec {
public:
    virtual ~LlamaSpec() = default;

    // One target decode of tokens [pos, pos + n) of `seq`, with logits for
    // every token when `all_logits` (a verify) and for none otherwise, the
    // batch then fed to the drafter (it pairs each token with the target's
    // hidden row). The logits of token i are llama_get_logits_ith(ctx, i).
    // llama.cpp's return code.
    virtual int decode(const int* toks, size_t n, size_t pos, int seq, bool all_logits) = 0;
    // Several lanes' tokens in one target decode (each lane's verify rows, as
    // llama.cpp's server batches its slots), then one MTP-context decode with
    // every lane's entries. The parts' sequences are distinct.
    virtual int decode_multi(const SpecPart* parts, size_t n_parts) = 0;
    // Several lanes' drafts, one MTP-context decode a draft step for all the
    // lanes still drafting (llama.cpp's common_speculative_draft drafts for
    // every slot at once). The parts' sequences are distinct.
    virtual void draft_multi(DraftPart* parts, size_t n_parts) = 0;
    // Up to n_max tokens following `id_last` at position pos0.
    virtual std::vector<int> draft(int seq, int id_last, size_t pos0, int n_max) = 0;
    // The sequence's context no longer ends where the drafter's carried
    // hidden row belongs (a trimmed prefix): start that row afresh.
    virtual void reset(int seq) = 0;
    // How many of the last draft's tokens the verify kept.
    virtual void accept(int seq, int n_accepted) = 0;
    // Drop positions >= from in both contexts; false when the target's
    // memory refuses (beyond its recurrent snapshots), and then both are
    // cleared for the sequence.
    virtual bool seq_rm(int seq, size_t from) = 0;
    // The drafter's state of a sequence that holds exactly n tokens, as
    // opaque bytes (exec/spec_state.h): the MTP drafter's carried hidden row
    // (the target's row of position n - 1; empty when it carries none
    // there), the DFlash2 drafter's sliding-window K/V. Stored with a context
    // checkpoint and set back after its restore and the cut to n, as
    // llama.cpp's server stashes the draft side with each checkpoint
    // (common_speculative_get_state and the draft context's partial state).
    // A state that is not this drafter's at n is not loaded.
    virtual Bytes carried_state(int seq, size_t n) = 0;
    virtual void  set_carried_state(int seq, size_t n, const Bytes& state) = 0;
    // A prefill of the sequence is about to run up to n_end tokens and save
    // context checkpoints at the token counts `ckpts`: a drafter may leave
    // out prompt rows neither the drafts after n_end nor those checkpoints'
    // states need. The MTP drafter takes every row.
    virtual void prefill_plan(int seq, size_t n_end, const std::vector<size_t>& ckpts) {
        (void) seq;
        (void) n_end;
        (void) ckpts;
    }
    // The spill guard's own accounting of the drafter's device allocations: the draft
    // context (its model's weights, KV and compute buffers, from llama_get_memory_breakdown)
    // and the MTP draft head's row buffer (allocated outside that breakdown). Null/0 when
    // this drafter has none.
    // Failed restores of the drafter's state with a checkpoint, cumulative over every lane (the decode line's
    // "dflash lane failures"): a drafter whose state did not come back drafts worse for the rest of the lane's life
    virtual int state_failures() const { return 0; }
    virtual llama_context* draft_context() const { return nullptr; }
    virtual size_t draft_head_device_bytes() const { return 0; }
    // DFlash feature-handoff CHECK (ARCINT_DFLASH_FEAT_DEV_CHECK=1): rows compared against the
    // host extraction and rows that differed since the last report; the report resets both.
    virtual void feature_check_report(uint64_t* rows, uint64_t* mismatches) {
        *rows = 0;
        *mismatches = 0;
    }

    // Named lanes: the draft context's cell windows, as the target's
    // (llama_memory_seq_windows, contrib/llama.cpp 0026); false when its
    // memory cannot take them.
    virtual bool set_kv_windows(const uint32_t* n_cells, int n) = 0;
    // --llama-mtp-policy cost (section 5.2): the draft chain is the cost-aware
    // rule's, and the step loop reports each round's outcome. False: the fixed
    // ceiling and the min-p floor alone, nothing extra computed.
    virtual bool mtp_policy_on() const { return false; }
    // One round's outcome to the policy, after the verify and the rollback:
    // `probs` the verified drafts' head probabilities in order, `accepted` the
    // walk's kept drafts (bounded by the verified window), `rows` the verify's
    // own rows, `ms` the round's start to now, `pos` the round's first row.
    virtual void mtp_observe(int seq, const std::vector<float>& probs, int drafted, int accepted, int rows,
                             double ms, size_t pos) {
        (void) seq; (void) probs; (void) drafted; (void) accepted; (void) rows; (void) ms; (void) pos;
    }
    // The learned per-width cost table, as Strata's log line (/props reports it).
    virtual std::string mtp_cost_table() const { return {}; }
};

// model: loaded with load_mtp from `gguf`; ctx_tgt: n_rs_seq >= n_draft.
// rows_gguf: the served file; the draft vocabulary's rows are read from it
// when `gguf` has no output.weight (an MTP head file made without one, patch
// 0105; exec/mtp_head_file.h refuses that without a vocabulary).
// vocab: the file of token ids the drafts are drawn from (empty: all).
// min_p: drafting stops at a token the head gives less than min_p, which is
// left out (0: always n_draft; with cost_policy it stays a floor over the
// policy's choice, the reference's cost arm has none).
// cost_policy: --llama-mtp-policy cost, with cost_seed as Strata's
// STRATA_SPEC_COST_TABLE form (empty: no seed; the learned table starts a
// width from kShape). One lane only: the policy is off with n_seq > 1.
// kv_unified: the target's (named lanes, --lane-ctx): the draft context then
// holds one pool of the target's n_ctx that every sequence can reach, as the
// target does; else n_ctx / n_seq per sequence, the target's stream.
// Null with `err` set when the model has no MTP layer, a context cannot be
// made or the draft vocabulary cannot be built.
std::unique_ptr<LlamaSpec> make_llama_mtp(llama_model* model, llama_context* ctx_tgt, int n_draft, int n_seq,
                                          int n_batch, int n_ubatch, int threads, const std::string& gguf,
                                          const std::string& vocab, double min_p, bool cost_policy,
                                          const std::string& cost_seed, ggml_type type_k, ggml_type type_v,
                                          bool kv_unified, uint32_t n_kv_reserve, const std::string& rows_gguf,
                                          std::string& err);

// model_dft: a DFlash2 drafter (general.architecture "dflash" with a
// selector), loaded on the target's card; ctx_tgt: n_rs_seq >= n_draft,
// n_outputs_max_per_seq >= 1 + n_draft. The draft context is llama.cpp's
// (common/speculative.cpp:2572-2700): the target's n_ctx and kv_unified,
// ctx_other = ctx_tgt (the target's embeddings and LM head), f16 K/V, a
// sliding-window cache. min_p: the selector's stop (0: n_draft always).
// n_ubatch: the draft context's (--llama-dflash-ubatch), raised to a block a
// lane. n_draft: requested, and set to what the drafter's
// trained block allows (block_size - 1). Null with `err` set when the GGUF
// is not a DFlash2 drafter for this target or the context cannot be made.
std::unique_ptr<LlamaSpec> make_llama_dflash(llama_model* model_dft, llama_context* ctx_tgt, int& n_draft, int n_seq,
                                             int n_ubatch, int threads, double min_p, bool kv_unified,
                                             std::string& err);

// True when model_dft is an Inkling 2 DSpark drafter (general.architecture "dflash"
// with dflash.has_markov_context = true, tools/inkling2_dspark_to_gguf.py): the
// backend then makes it with make_llama_dspark, not make_llama_dflash.
bool llama_model_is_dspark_markov(const llama_model* model_dft);

// model_dft: an Inkling 2 DSpark drafter (llama_model_is_dspark_markov), loaded
// on the target's card; ctx_tgt: n_rs_seq >= n_draft, n_outputs_max_per_seq >=
// 1 + n_draft. The draft context is llama.cpp's for draft-dspark: the target's
// n_ctx and kv_unified (the global drafter layer attends the whole context, as
// the vLLM-XPU reference sizes it), ctx_other = ctx_tgt (the target's
// embeddings and LM head), f16 K/V, the windowed layers at window size. Every
// draft is the trained block (8 rows), its Markov chain over the first n_draft
// rows (contrib/llama.cpp 0218), the drafts their argmax (exec/dspark_ring.h).
// n_draft: requested (--llama-dflash, 1..7, default 7 as the reference's
// INKLING2_DRAFT_MAX), set to what the block allows (block_size - 1).
// min_p: must be 0 (the drafter has no confidence head). n_ubatch: the draft
// context's (--llama-dflash-ubatch), raised to a block a lane. Null with `err`
// set when the GGUF is not an Inkling 2 DSpark drafter for this target or the
// context cannot be made (a K/V type it cannot take included).
// kv_k / kv_v: --llama-dflash-kv's types for the draft context ("f16" as trained, "q8_0", "q4_0" for V).
// shortlist: --llama-dflash-shortlist's K (0: the full chain; patch 0241).
// shortlist_given: the flag was given; absent, a drafter the shortlist's graph declines falls back to 0.
// probe_path: --llama-dflash-shortlist-probe's log (empty: off; patch 0243), a line a verified draft.
std::unique_ptr<LlamaSpec> make_llama_dspark(llama_model* model_dft, llama_context* ctx_tgt, int& n_draft, int n_seq,
                                             int n_ubatch, int threads, double min_p, bool kv_unified,
                                             const std::string& kv_k, const std::string& kv_v, int shortlist,
                                             bool shortlist_given, const std::string& probe_path, std::string& err);

// Neutrino-2 EAGLE-3 v2 NF4 drafter (llama_model_is_eagle3_v2, patch 0621):
// 3-layer causal drafter sharing target FV51 embeddings and LM head (fast
// sub-vocab t1||t0 when d2t is present), stepping aside above max_draft_ctx.
std::unique_ptr<LlamaSpec> make_llama_eagle3_v2(llama_model* model_dft, llama_context* ctx_tgt, int& n_draft,
                                                int n_seq, int n_ubatch, int threads, double min_p, bool kv_unified,
                                                const std::string& kv_k, const std::string& kv_v, std::string& err);

// Standalone lossless CPU N-gram copy-lookup drafter (zero VRAM).
std::unique_ptr<LlamaSpec> make_llama_copy_lookup(llama_context* ctx_tgt, int n_draft, int n_seq, int ngram,
                                                  int min_hit, std::string& err);

// Hybrid overlay: tries CPU N-gram copy-lookup first; misses delegate to `inner`.
std::unique_ptr<LlamaSpec> make_llama_copy_lookup_overlay(std::unique_ptr<LlamaSpec> inner, int inner_n_draft,
                                                          int copy_max, int n_seq, int ngram, int min_hit);

// Dory 2.0 self-speculative loop decoding (TQ #454, patch 0622): drafts at
// `draft_loops` (default 1) on scratch sequence `seq_dft = n_seq` via zero-copy
// KV / copy-on-write recurrent seq_cp, frees `seq_dft`, then verifies `1 + N`
// tokens on the lane at its target loop count (`target_loops_fn(seq)`) with
// rs_replay rollback. Steps aside cleanly when target_loops <= draft_loops.
std::unique_ptr<LlamaSpec> make_llama_dory_loop_draft(llama_context* ctx_tgt, int n_draft, int draft_loops,
                                                      int n_seq, double min_p,
                                                      std::function<int(int)> target_loops_fn, std::string& err);

}  // namespace lgc

#endif  // ARCINT_LLAMA
