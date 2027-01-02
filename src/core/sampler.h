#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/sampling.h"

// DESIGN.md §3.6: greedy, temperature, top-k, top-p, repetition penalty.
// Nothing else in v1, and nothing silent — a request that asks for temperature
// gets temperature, or an error, never argmax wearing a temperature label.
//
// Kept out of the backend so it can be tested on a machine with no GPU: given
// the same logits and seed it must produce the same token, every time.
//
// The token history is owned here and maintained incrementally. Rebuilding it
// per step would make decode O(prompt_length) per token, on models whose
// advertised context is 262144.
namespace lgc {

// clean-turns step 2: a constraint on which token may come next (the
// tool-call grammar, src/exec/llama_toolgrammar.h). An interface so the
// sampler stays device-free and testable on synthetic rows; the llama backend
// supplies the grammar. The sampler drives it as llama.cpp's
// common_sampler_sample does (common/sampling.cpp at the pin): draw first,
// test the drawn token alone, and only when it is rejected mask the row and
// draw again; every generated token is accepted into it.
class TokenConstraint {
public:
    virtual ~TokenConstraint() = default;
    // May `token` come next? Cheap: one token.
    virtual bool allows(int token) = 0;
    // Set every logit the constraint rejects to -inf (the whole row).
    virtual void mask(float* logits, size_t vocab) = 0;
    // `token` was generated; advance.
    virtual void accept(int token) = 0;

    // clean-turns review B4: how many times this request's constraint lost
    // sync with the generated text -- the moment it refuses to trust its own
    // engine and the rest of the request runs unconstrained (fail open, so a
    // broken grammar cannot strand the turn at the length cap). The backend
    // copies the count into the per-request stats line, so the operator sees
    // it in the request's own numbers without hunting through the logs.
    int desync() const { return desyncs_; }

    // One desync per request, counted once: the helper latches, not the
    // callers. A second loss of sync in the same request still re-logs (the
    // error line is the incident record) but does not re-count, so the stats
    // line stays accurate no matter how many paths record through it. Public,
    // not protected: the sampler's mask guard records a thrown mask through
    // it too -- the constraint's own guard (like allows') handles its engine,
    // and the sampler's backstop handles whatever constraint throws anyway.
    void note_desync(int token, const std::string& why);

protected:
    int desyncs_ = 0;
    bool note_desynced_ = false;
};

class Sampler {
public:
    Sampler(const SamplerParams& params, uint64_t seed);

    // The prompt counts toward `repetition_penalty` but NOT toward
    // `presence_penalty` or `frequency_penalty`: OpenAI and vLLM apply those
    // two over generated tokens only. Counting an 8k prompt into them would
    // dock every common word before the model has said anything.
    void set_prompt(const std::vector<int>& prompt);

    // Records a token the model actually generated, with the text that token
    // decoded to. The id and the text are one observation: the think-block
    // tracker decides on the id when the vocabulary spells the tag as one
    // special token (a spelled-out closer is ordinary tokens and does not
    // close the block), and falls back to the text otherwise. `piece` may be
    // empty (a caller that only tracks the id, e.g. the TTS codec loop, which
    // never runs the think-block tracker).
    void observe(int token, std::string_view piece = {});

    // clean-turns: the think-block mask. `start_in_think_block` says whether
    // the template opened the block before the first token (the ChatML form
    // writes the opener as the lead of the assistant turn, so the block is open
    // before the model has produced anything). `observe` feeds the (id, text)
    // pairs in generation order so the mask clears when the block closes, and
    // engages when the model opens the block itself. Both are
    // inert unless params.think_eog_mask or params.tool_grammar is set (the
    // grammar needs the block's state; only think_eog_mask masks anything).
    // `after_close`: the template closed an empty block at the prompt's end
    // (ThinkStart::Closed). The tracker then skips a closer the model repeats
    // at the lead, by the split's own rule (repeated_closer_step), and stays
    // undecided, so a block the model opens after it is tracked as the split
    // tracks it.
    void start_in_think_block(bool open, bool after_close = false);
    // Text-only feed, for a caller that has no token id (the tests; a
    // backend always calls observe(id, piece)). It is the text fallback: a
    // known id still governs its role, so ordinary text cannot close or open
    // a block whose tag is one special token.
    void observe_think_text(std::string_view piece);
    // The tracker alone, without the history counts, for the tests that drive
    // the think block and the loop guard by (id, text). No decode loop calls
    // it: every one, the verify walk included, makes one observe(id, piece)
    // per emitted token, and a second feed here would count the token twice.
    void observe_think(int token, std::string_view piece);
    bool think_block_open() const { return think_state_ == ThinkState::thinking; }

    // Replace which tokens and tags spell the block. The params carry the
    // switch; only the backend knows the vocabulary, so it hands the ids in
    // here once per request.
    void set_think_mask_ids(ThinkBlockIds ids);

    // feyntalk W3.4: the context guard's budget, at request start. The
    // backend computes n_ctx - prompt_tokens - reserve (the sampler knows
    // neither) and hands it here after set_prompt(), BEFORE
    // start_in_think_block(), which is what arms a prompt already inside the
    // reserve. It is a no-op unless params.think_ctx_reserve > 0 or
    // params.think_budget > 0: both 0 is
    // the switch off, byte-identical to before. Counted down per emitted token
    // while the block is open, in observe() (the verify walk's accepted drafts
    // are the emitted tokens it observes, so each counts once); at 0 the
    // think-block's closer id is forced as the next sampled token, through the
    // loop guard's own forced-closer seam.
    // The thinking budget (params.think_budget) arrives here too, the tighter of
    // the two limits (think_turn_budget). When IT is the limit counted, the
    // token that opened the block is a marker and does not spend it (observe());
    // the context guard counts every token inside the block.
    // by_think_budget says which limit won, so a budget's close is not reported
    // as a context guard's.
    void set_think_ctx_budget(int budget, bool by_think_budget = false);
    // Test hook: tokens still allowed inside the block, -1 when off. No
    // response key (the Responses event's numbers come from the API's own
    // prompt/completion counts and n_ctx).
    int think_ctx_remaining() const { return ctx_budget_; }

    // clean-turns step 2: the tool-call grammar, or nullptr. Not owned. It is
    // dormant while a think block is open (the reference's lazy grammar is not
    // applied while the reasoning budget sampler counts, common/sampling.cpp
    // grammar_should_apply), so it needs the block's state: tracks_think()
    // holds for params.tool_grammar, mask or not, so the decode loop's one
    // observe(id, piece) per emitted token keeps it.
    void set_constraint(TokenConstraint* c) { constraint_ = c; }

    // loop-guard: the fixed sentence's ids, tokenised by the backend (which
    // owns the vocabulary). The sampler forces them one a draw, at a token
    // boundary, so the caller's emit/observe/decode path carries them exactly
    // as a drawn token. Empty keeps the ladder's nudge rung inert.
    void set_loop_guard_nudge(std::vector<int> ids) {
        params_.loop_guard_nudge_ids = std::move(ids);
    }
    // loop-guard door: the multi-newline token ids, computed by the backend
    // from its vocabulary's pieces (two or more newline characters and nothing
    // else). Masked while the door rung is open and the block is open.
    void set_loop_guard_door(std::vector<int> ids) {
        params_.loop_guard_door_ids = std::move(ids);
    }
    // The per-request counters, for the stats line and the response object.
    struct LoopGuardCounts {
        int detections = 0;
        int nudges     = 0;
        int slaps      = 0;
        int aborts     = 0;
        // door: the block closed by the model's own draw while the door was
        // open (not by a slap), and the draws at which the door mask was active
        // and a masked token sat in the candidate set the draw sampled from.
        int self_closes = 0;
        int door_masked = 0;
        // gap 2: draws at which an end-of-generation id was a finite candidate
        // the door removed inside the open block (think_eog_mask off).
        int door_eog_masked = 0;
        // feyntalk W3.4: the context guard's counter -- how many times it
        // forced the think-block's closer -- and how many times it was armed
        // and could not force one (the text-closer family has no closer id;
        // the event says so). ctx_forced_index is the emitted-token position
        // the forced closer took in the accepted stream (-1: none), the same
        // index space as arcint:token, so the event can name it.
        int ctx_closes      = 0;
        int ctx_no_closer    = 0;
        int think_closes     = 0;
        int ctx_forced_index = -1;
    };
    LoopGuardCounts loop_guard_counts() const {
        return {loop_detections_, loop_nudges_, loop_slaps_, loop_aborts_,
                loop_self_closes_, loop_door_masked_, loop_door_eog_masked_,
                ctx_closes_, ctx_no_closer_, think_closes_, ctx_forced_index_};
    }
    // -vv, the served check of the one-feed rule: the think tracker's calls
    // (observe_think_, every entry) against the observed tokens, and how many
    // of those landed inside the block (the opener included, the closer not).
    // A decode path that feeds the tracker once per emitted token shows
    // calls == emitted. No response key.
    struct ThinkFeedCounts {
        int tracker_calls = 0;
        int emitted       = 0;
        int thinking      = 0;
    };
    ThinkFeedCounts think_feed_counts() const { return {think_feed_calls_, emitted_, think_emitted_}; }
    // The answer phase kept looping after a slap: the caller ends the turn on
    // FinishReason::Loop instead of emitting another token. Latching: once set
    // the turn is over.
    bool loop_abort() const { return loop_abort_; }

    // Picks the next token from one row of logits. The row is scratch space and
    // is modified in place.
    int sample(float* logits, size_t vocab);
    // Would every draw of this request be exactly replayed from the k largest
    // (value, id) pairs of its rows? True only when no penalty, think/loop mask,
    // forced token and grammar can change a row before the top-k: repetition 1.0,
    // absence of presence/frequency penalty in both rows, think_eog_mask off,
    // loop guard off, no constraint, no forced token pending.
    bool topk_request_eligible() const;
    // The draw over the k candidate pairs (sorted by value descending, as the
    // sampler sorts a full row's candidates): the same truncation, min-p, top-p,
    // temperature and draw the full-row path takes, with no penalty or mask.
    // Returns false (taken=false) when a forced token and no candidate set apply.
    int sample_k(const float* vals, const int32_t* ids, size_t k, size_t vocab);
    // the k the verify top-k graph result is asked for (the largest top_k the current and answer rows use)
    int topk_request_k() const;
    // the greedy device path (ARCINT_GREEDY_DEVICE): see sampler.cpp
    bool hint_eligible() const;
    int  sample_hint(int best, size_t vocab, bool& taken);
    // the masked device path (ARCINT_MASK_DEV, llama.cpp 0612): see sampler.cpp
    bool device_mask_eligible() const;
    bool device_mask_ids(std::vector<int>& out) const;
    int  sample_hint_masked(int best, size_t vocab, bool& taken);
    int  sample_rest(float* logits, size_t vocab);

    // llava: the sampler values this draw would use right now -- the thinking
    // row, or the answer row when the block closed in a thinking turn. The
    // test hook for the switch's cases; it reads no state that sample() does
    // not read, so it is the row the next draw gets.
    struct EffectiveRow {
        float temperature;
        float top_p;
        int   top_k;
        float min_p;
        // llava: the row also decides which presence/frequency values apply
        // and which history they read; a draw after the switch uses the
        // answer row's values over the answer's own history.
        float presence_penalty;
        float frequency_penalty;
        bool  answer_row;
    };
    EffectiveRow effective_row() const;

    uint64_t seed() const { return seed_; }

    // Tests: how many draws took the full-vocabulary sort (attempt-1 retry of a
    // short probe, or a probe that could not settle). The no-truncation path
    // (top_k 0 / top_p >= 1.0 / min_p 0) must never take one.
    size_t full_sort_count() const { return full_sorts_; }
    // Tests: override the candidate-probe size (default 2048). A probe forced
    // below the vocabulary exercises the top_p < 1.0 path's probe-short walk.
    void set_probe_size_for_test(size_t n) { probe_size_ = n; }
    // Tests: make the untruncated draw's walk skip every k-th token (0 = off).
    // A deliberately wrong draw for the chi-square negative control.
    void set_untruncated_skip_every_for_test(size_t k) { skip_every_ = k; }

    // loop-guard: test hook for the zero-cost path -- how many ids the token
    // stretch's tracker has taken (1.2.5's speed gate measures the door-closed
    // and guard-off paths, where this must never rise). No response key.
    int loop_guard_tokens_seen() const { return loop_token_seen_; }

    // Tests: everything observe() feeds, read at once, so a decode path (the
    // verify walk) can be held against the plain loop field by field. Ordered
    // maps, so two states compare and print the same. No response key.
    struct ObservedStateForTest {
        int                     emitted = 0;
        std::map<int, int>      seen, generated, answer_generated;
        int                     think_state = 0;   // ThinkState as int
        bool                    think_block_ever_open = false;
        int                     ctx_budget = -1;
        bool                    ctx_pending = false, ctx_settled = false;
        bool                    door_open = false, door_opened = false, door_lifted = false;
        int                     door_tokens = 0, since_detect = 0, since_nudge = 0;
        std::vector<int>        token_ids;          // the k-gram window's ids
        std::map<uint64_t, int> token_grams;
        size_t                  token_pos = 0;
        int                     token_positions = 0, token_repeats = 0, tokens_seen = 0;
        std::string             open_line;
        std::vector<std::string> window_lines;
        LoopGuardCounts         counts;
    };
    ObservedStateForTest observed_state_for_test() const;

    // Exposed for tests: the pure argmax the greedy path must agree with.
    static int argmax(const float* logits, size_t vocab);
    bool forced_token_(size_t vocab, int& out);

private:
    int    draw(float* logits, size_t vocab);
    bool   tracks_think() const
        { return params_.think_eog_mask || params_.tool_grammar || params_.answer_configured()
                 || params_.loop_guard != LoopGuardMode::Off || params_.think_ctx_reserve > 0
                 || params_.think_budget > 0; }
    // llava: the answer row applies only in a thinking turn, after a block
    // actually opened and closed. A non-thinking turn, or one whose block
    // never opened, keeps the thinking row.
    bool   use_answer_row() const {
        return params_.answer_configured() && params_.thinking_turn && think_block_ever_open_
               && think_state_ == ThinkState::content;
    }
    // loop-guard: the ladder's state and its per-request counters.
    void   loop_observe_(std::string_view piece);
    void   loop_line_ended_(const std::string& line);
    // near match: the line's hashed character-3-grams, sorted and deduped;
    // compared by Jaccard against the remembered distinct counted lines.
    using LoopGrams = std::vector<uint32_t>;
    LoopGrams loop_grams_(const std::string& line) const;
    bool      loop_near_match_(const LoopGrams& grams) const;
    void   loop_on_detect_();
    // gap 1: the answer gets a clean detector window at the block's close (by
    // the model's own draw after the door opened, or by the slap's forced
    // closer), so no reasoning line counts against the answer.
    void   loop_start_answer_();
    void   loop_do_nudge_();
    void   loop_do_slap_();
    void   loop_do_abort_();
    // W6b: one span event into the request's vector, stamped with emitted_.
    void span_event_(std::string span, std::string rung, std::string match = {},
                     bool forced = false, int budget = -1);
    // feyntalk W3.4: the context guard's once-per-turn arm, at (or already past)
    // the budget with the block open.
    void   think_ctx_arm_();
    // door (no ladder): the budget spent -- lift the masks and go on unguarded
    void   loop_door_lift_();
    // the ladder's escalation, by counted lines once the door is open (shared
    // with the token stretch in observe_think_); `share` is the recovery
    // evidence the call's budget point provides -- the detector's line share
    // from a counted line, or the token stretch's own k-gram share from a
    // stretch boundary.
    void   loop_escalate_(float share);
    // loop-guard: the token stretch's own evidence. While the door is open the
    // newest generated ids sit in a ring and their k-grams in a hash multiset,
    // so a stretch the line detector cannot see (short lines, or text without
    // newlines) is still judged by the tokens themselves. Nothing is recorded
    // while the door is closed or the guard is off: that path costs zero.
    void   loop_token_record_(int token);
    // A decision -- the counted line's as well as the stretch's -- keeps the
    // window and resets the share's counters; a new context (the door opens,
    // lifts, the block closes, the turn starts) clears both.
    void   loop_token_span_reset_();
    void   loop_token_reset_();
    float  loop_token_share_() const;
    void   apply_penalties(float* logits, size_t vocab) const;
    void   mask_illegal_while_thinking(float* logits, size_t vocab) const;
    // loop-guard door: mask the multi-newline ids while the door is open and
    // the block is open. It keeps only the masked ids' logits, for the counter
    // the draw reads once its candidate set exists.
    void   mask_door_while_thinking(float* logits, size_t vocab);
    // Review B3, one place for both masks: is the id the closer of a family
    // the mask could kill, and the once-per-request warn when it is.
    bool   closer_in_masked_set_(int id) const;
    void   note_closer_stripped_(int id) const;
    // loop-guard door counter: was a masked id among the candidates the draw
    // samples from -- the set after the row's top-k/top-p/min-p truncation, not
    // every finite logit in the row. Measured against the logits the ids had at
    // mask time. Consumes the stored list, so a grammar redraw in the same
    // sample() does not count twice; the n == 0 draw spends it too.
    void   count_door_masked_(float floor);
    // gap 2's counter: the same test for the end-of-generation ids the door
    // removed inside the open block, over the draw's own candidate set.
    void   count_door_eog_masked_(float floor);
    void   measure_think_tags();
    void   build_think_id_table();
    void   observe_think_(std::string_view piece, int token);
    size_t collect_candidates(const float* logits, size_t vocab, bool full, int top_k);
    // The no-truncation draw (top_k 0 / top_p >= 1.0 / min_p 0): one pass for
    // max and min, one pass for per-token mass, then an id-order walk. No
    // pair array, no partial sort, no renorm pass, no full sort.
    int    draw_untruncated(const float* logits, size_t vocab, float temp);

    // Where the block is in the generation. undecided: the opening is not
    // settled yet and the lead is still examined; thinking: the block is open
    // and the tail is watched for the closer; content: settled (the block
    // closed, or never opened) and the lead is never examined again for the
    // rest of the turn. The mask and the grammar's dormancy both read
    // "thinking"; nothing else can be undone.
    enum class ThinkState { undecided, thinking, content };

    SamplerParams   params_;
    uint64_t        seed_;
    std::mt19937_64 rng_;

    std::unordered_map<int, int> seen_;       // prompt + generated
    std::unordered_map<int, int> generated_;  // generated only
    // llava: the answer row's own history. Empty at the switch; the closer
    // token itself is not counted, every token observed after it is. Read only
    // while the answer row is in effect; before the switch and in a turn that
    // never switches, the two penalty counts read `generated_` as before.
    std::unordered_map<int, int> answer_generated_;
    bool answer_closer_now_ = false;   // the token that closed the block, once

    std::vector<std::pair<float, int>> scratch_;
    // The untruncated draw's per-token mass, reused across draws.
    std::vector<float> mass_;
    // How many candidates the top_p < 1.0 probe pulls before falling back to a
    // full sort. Softmax mass concentrates hard on a 248k vocabulary, so this
    // covers top_p in practice while avoiding a quarter-million-element sort
    // per token. Correctness does not depend on it: the probe's probabilities
    // are normalised over the whole vocabulary, so a probe short of the top_p
    // mass is seen and falls back.
    size_t              probe_size_ = 2048;
    size_t              full_sorts_ = 0;
    size_t              skip_every_ = 0;

    // The mask's state (see ThinkState), plus the two text windows the states
    // examine. Both are bounded by the longest tag, so they cost nothing per
    // step: the lead holds the generation's first non-blank characters until
    // the opening is settled, the tail the newest characters to see a closer
    // that straddles two pieces.
    ThinkState  think_state_ = ThinkState::undecided;
    // llava: whether the block ever opened in this turn. The answer row
    // switches only after a block that actually opened; a turn that settled
    // undecided -> content without one keeps the thinking row.
    bool        think_block_ever_open_ = false;
    std::string think_tail_;   // the newest characters, to see a closer land
    std::string think_lead_;   // the first non-blank characters, until the
                               // block's opening is settled
    // ThinkStart::Closed: the lead may still carry a repeated closer. Its
    // undecided bytes, and the per-pair ids the rule matches by.
    bool        think_after_close_ = false;
    std::string think_close_lead_;
    std::vector<std::pair<int, int>> think_close_pairs_;
    size_t      think_max_tag_ = 0;   // the longest tag: the closer tail's bound
    size_t      think_max_open_ = 0;  // the longest opener: the lead's bound
                                      // (N1: the look-ahead is bounded by it)

    // The id rule: when the vocabulary spells a tag as one special token the
    // block opens and closes on that id, not on the decoded text (a model that
    // QUOTES the closer spells it from ordinary tokens and produces the same
    // text; the text path read that as the real closer). close_id_ is the id
    // that closes the block that is open: the first close id when the template
    // opened it, the close id paired with the opener that opened it otherwise.
    // -1 means "no id; the text fallback is in force for that role".
    int          think_close_id_ = -1;
    bool         think_has_open_ids_ = false;   // at least one opener is one id
    std::vector<std::pair<int, int>> think_open_to_close_;   // open id -> its close id

    // The closer guard's once-latch (review B3): the closer id was found in
    // the masked set and left in the row so the block can close; the warn is
    // printed once per request, not once per step.
    mutable bool closer_stripped_ = false;

    TokenConstraint* constraint_ = nullptr;

    // loop-guard: the incremental line share. Only lines longer than 20
    // characters count; a line ends at a newline in the decoded text. The
    // window holds the newest `loop_guard_window` such lines, each flagged
    // whether it repeats an earlier line of this turn; the share is the flag's
    // count over the window's size. No whole-text re-scan per token.
    struct LoopLine {
        std::string text;
        bool        repeated = false;
    };
    std::string                       loop_line_;   // the open line's text
    std::deque<LoopLine>              loop_window_;
    std::unordered_map<std::string, int> loop_seen_;   // line -> prior count
    // The near rule's memory: the last kLoopGuardNearMemory distinct counted
    // lines' gram sets, per request. Exact repeats are not stored twice.
    std::deque<LoopGrams>             loop_gram_memory_;
    // Hysteresis: true while the share is below (threshold - 0.1). A
    // detection counts only on a low -> over crossing, so a dip just under the
    // threshold (a nudge's own line) does not count a second loop.
    bool loop_low_       = true;
    bool loop_nudged_    = false;
    bool loop_slapped_   = false;
    bool loop_abort_     = false;
    bool loop_slap_pending_ = false;
    // door: open from the detection moment through nudge and slap until the
    // block closes (or, in `door` mode, until the budget lifts it); the mask
    // reads this and the block's state. `forced_closer`
    // marks the token sample() returned for a slap, so observe_think_ does not
    // count that close as the model's own.
    bool loop_door_open_     = false;
    // A door the budget lifted stays shut for the rest of the turn (door mode,
    // and a ladder that recovered or has no closer to force); a later
    // detection cannot reopen a mask the guard already gave up.
    bool loop_door_lifted_   = false;
    // Whether the door OPENED in this turn, surviving a lift. The answer watch
    // (gap 1) keys on this: a turn whose door opened and was lifted before the
    // close is still watched in its answer.
    bool loop_door_opened_   = false;
    bool loop_forced_closer_ = false;
    // counted line-equivalents since the detection: ended lines, and stretches
    // of tokens without one while the door is open. Drives the door grace and
    // `door` mode's lift budget.
    int  loop_since_detect_  = 0;
    // Generated tokens since the last counted line while the door is open; a
    // full stretch counts as one line-equivalent for the budget (A).
    int  loop_door_tokens_   = 0;
    // Set for the lines a piece ends when the closer completes in the same
    // piece: counted, but the ladder does not act, or a nudge lands in the
    // answer after the block closed.
    bool loop_suppress_escalation_ = false;
    // The detector's last share. A counted line's budget point judges by it
    // (unchanged); a stretch's budget point reads the token k-gram share below
    // instead, since the line share is stale there.
    float loop_share_ = 0.0f;

    // The token stretch's evidence (kLoopTokenGram / kLoopTokenWindow in
    // sampler.cpp): `loop_token_ids_` is the turn's newest ids' bounded queue,
    // one entry per position; `loop_token_gram_ring_` holds that position's
    // k-gram hash (0 until the first k ids are in); and the multiset counts how
    // many of those grams are in the window. A position whose gram was already
    // in the multiset is a repeat -- anywhere in the window, not only in this
    // span; the share is the repeats over the positions with a full k-gram
    // since the last decision.
    std::deque<int>           loop_token_ids_;
    std::deque<uint64_t>      loop_token_gram_ring_;
    std::unordered_map<uint64_t, int> loop_token_grams_;
    size_t loop_token_pos_       = 0;   // ids recorded since the door opened
    int    loop_token_positions_ = 0;   // full-k-gram positions since the decision
    int    loop_token_repeats_   = 0;   // of those, the ones seen earlier in the window
    int  loop_token_seen_      = 0;   // test hook only: ids taken by the tracker
    int  loop_self_closes_   = 0;
    int  loop_door_masked_   = 0;
    int  loop_door_eog_masked_ = 0;

    // feyntalk W3.4: the context guard. ctx_budget_ is the tokens still allowed
    // inside the block (-1: off, no budget was handed over). ctx_pending_ is
    // the armed forced closer, consumed by the next sample() at the draw
    // boundary; ctx_settled_ is the once-latch (a forced close, or a text
    // family that cannot be forced, is decided once per turn). emitted_ counts
    // observed tokens, the same index space the event names.
    int  ctx_budget_         = -1;   // tokens left inside the block; -1 when off
    bool ctx_armed_          = false; // a budget was handed over (reserve > 0)
    bool ctx_pending_        = false;
    bool ctx_settled_        = false;
    int  ctx_closes_         = 0;
    int  ctx_no_closer_      = 0;
    int  think_closes_       = 0;
    bool ctx_by_think_       = false;  // the thinking budget is the limit counted
    int  ctx_forced_index_   = -1;
    int  emitted_            = 0;
    int  think_feed_calls_   = 0;   // observe_think_ entries (think_feed_counts)
    int  think_emitted_      = 0;   // observed tokens inside the block (think_feed_counts)
    mutable bool ctx_warned_ = false;
    // The masked ids' logits at mask time, not the whole row: the count reads
    // them against the candidate floor the draw's collection gives.
    std::vector<float> door_masked_logits_;
    std::vector<float> door_eog_masked_logits_;
    int  loop_nudge_cursor_ = -1;   // next nudge id, -1 when none pending
    // Set when sample() returns the last nudge id: observe_think_ clears the
    // partial reasoning line after that piece is fed, so the sentence's tail
    // does not prefix the model's next reasoning line.
    bool loop_nudge_flush_ = false;
    int  loop_since_nudge_  = 0;    // counted lines since the nudge
    int  loop_detections_   = 0;
    int  loop_nudges_       = 0;
    int  loop_slaps_        = 0;
    int  loop_aborts_       = 0;
    mutable bool loop_closer_warned_ = false;
};

}  // namespace lgc
