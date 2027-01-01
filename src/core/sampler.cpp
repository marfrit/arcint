#include "core/sampler.h"

#include "core/reasoning.h"
#include "util/log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#ifdef ARCINT_LLAMA
#include "llama.h"
#endif

namespace lgc {
namespace {


// LLAMA_SAMPLER_FAST_TOPK (default 0, off): take a row's top-k straight from
// the logits instead of building the whole vocabulary's candidate array and
// partial-sorting it. The selection is llama's, and it is exact: the same
// entries and the same order of equal logits as std::partial_sort
// (llama_top_k_from_logits, patch 0084; test_fast_topk.cpp checks it).
bool sampler_fast_topk() {
#ifdef ARCINT_LLAMA
    static const bool v = [] {
        const char* e = std::getenv("LLAMA_SAMPLER_FAST_TOPK");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
#else
    return false;
#endif
}

// The door's budget in tokens: a counted reasoning line costs 15-25 tokens on
// a small model (a line counts above 20 characters, a token is 2-4 bytes), so
// a stretch of 64 generated tokens without a counted line is several lines'
// worth. Past it the budget advances by one line-equivalent: a model that
// switches to newline-free text can then not hold the masks to the token cap.
// Conservative on purpose: 64 makes the stretch slower than ordinary lines,
// so a turn with lines keeps the line budget exactly.
constexpr int kDoorStretchTokens = 64;

// The token stretch's evidence, for a stretch the line detector cannot see (a
// loop of lines of 20 characters or fewer, or text without newlines). k = 8
// is one short phrase: a cycle of up to 8 token ids keeps its whole k-gram
// inside the cycle, so the second pass of the cycle repeats every position at
// once and the share rises without waiting for a longer history. k = 4 catches
// finer cycles but fires on ordinary word-order recurrence ("the", "of", a
// repeated bigram); k = 12 delays a 10-token phrase cycle by two passes and
// needs a longer stretch to show. Eight is the smallest that holds a phrase.
// The window is 2048 ids (~8 KiB of ring plus a multiset of the same order):
// a repeat is judged against the turn's last 2048 ids, across stretch
// boundaries, so a repeated sentence of period 30-80 ids (the realistic
// newline-free loop) repeats inside it; a period longer than the window is not
// seen, the documented limit. Memory stays bounded per request.
constexpr int    kLoopTokenGram   = 8;
constexpr size_t kLoopTokenWindow = 2048;

// FNV-1a over the k ids of a gram, as 32-bit words: stable across processes
// (no std::hash, whose seed and implementation differ), and cheap (k ≤ 8).
uint64_t token_gram_hash(const int* ids, int k) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < k; ++i) {
        h ^= static_cast<uint32_t>(ids[i]);
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

Sampler::Sampler(const SamplerParams& params, uint64_t seed)
    : params_(params), seed_(seed), rng_(seed) {}

void Sampler::set_prompt(const std::vector<int>& prompt) {
    seen_.clear();
    generated_.clear();
    answer_generated_.clear();
    answer_closer_now_ = false;
    seen_.reserve(prompt.size());
    for (int id : prompt) {
        if (id >= 0) ++seen_[id];
    }
}

void TokenConstraint::note_desync(int token, const std::string& why) {
    if (!note_desynced_) {
        note_desynced_ = true;
        ++desyncs_;
    }
    // Not warn: a broken constraint is an incident, and the error line is what
    // the log grep keeps. Latched, not once: a second loss of sync in the same
    // request is re-logged, and only the count refuses to run away per token.
    log::error("grammar", "desync: %s (token %d); the rest of this request is unconstrained", why.c_str(), token);
}

void Sampler::observe(int token, std::string_view piece) {
    if (token < 0) return;
    ++emitted_;
    ++seen_[token];
    ++generated_[token];
    // The think-block tracker sees the (id, text) pair of every generated
    // token, in generation order. The id decides when the vocabulary spells a
    // tag as one special token; the text is the fallback otherwise.
    const bool was_thinking = think_state_ == ThinkState::thinking;
    observe_think_(piece, token);
    // feyntalk W3.4: the context guard counts down one per emitted token that
    // lands INSIDE the block: a closer or an answer token excluded (-> content).
    // This is the one call a decode loop makes per emitted token, and in the
    // verify walk it is the walk's own observe() after `emit`, so an accepted
    // draft counts once each -- not once per proposed row. The forced closer
    // itself returns from sample() before the masks and is observed like any
    // drawn token: it closes the block, so it does not count down. At 0 the
    // next draw is the closer.
    //
    // The token that OPENED the block (undecided -> thinking, in the tracker
    // call above) is a marker, not reasoning, and a THINKING BUDGET does not
    // spend itself on it: a budget of N is N reasoning tokens on a block the
    // model opens itself as much as on a template-opened one. Counting the
    // opener made a budget of 1 close an EMPTY block, and the model then
    // reasoned on in a second block the once-per-turn settle latch leaves
    // unbounded -- a turn with a budget of 1 and thousands of reasoning tokens.
    // The opener still arms: a budget already at or past 0 forces the closer
    // at the next draw, right after it. The CONTEXT guard is the lane's own
    // arithmetic (n_ctx - prompt_tokens - reserve) and keeps counting every
    // token inside the block, the opener included, as W3.4 specified.
    if (ctx_armed_ && think_state_ == ThinkState::thinking) {
        if (was_thinking || !ctx_by_think_) --ctx_budget_;
        think_ctx_arm_();
    }
    if (think_state_ == ThinkState::thinking) ++think_emitted_;
    // A token inside an open think block is reasoning, not a call: arcint
    // parses calls from the content only (split_reasoning), so the grammar is
    // not fed it -- a call opener the model mentions while thinking does not
    // trigger it. A closer is fed (harmless: the lazy grammar is still
    // waiting) and the first token after it is the first the grammar can
    // trigger on.
    if (constraint_ != nullptr && think_state_ != ThinkState::thinking) constraint_->accept(token);
    // llava: the answer row's history starts at the closer, not with it. The
    // token that closed the block is reasoning's last token; it is not counted
    // here, and the flag is consumed so the next token is. Inert before the
    // switch and in a turn that never switches; filled only when the answer row
    // owns a penalty, so an answer row without one keeps today's history.
    const bool closer_here = answer_closer_now_;
    answer_closer_now_ = false;
    if (use_answer_row()
        && (params_.answer_presence_penalty || params_.answer_frequency_penalty)
        && !closer_here)
        ++answer_generated_[token];
}

Sampler::ObservedStateForTest Sampler::observed_state_for_test() const {
    ObservedStateForTest o;
    o.emitted               = emitted_;
    o.seen                  = {seen_.begin(), seen_.end()};
    o.generated             = {generated_.begin(), generated_.end()};
    o.answer_generated      = {answer_generated_.begin(), answer_generated_.end()};
    o.think_state           = static_cast<int>(think_state_);
    o.think_block_ever_open = think_block_ever_open_;
    o.ctx_budget            = ctx_budget_;
    o.ctx_pending           = ctx_pending_;
    o.ctx_settled           = ctx_settled_;
    o.door_open             = loop_door_open_;
    o.door_opened           = loop_door_opened_;
    o.door_lifted           = loop_door_lifted_;
    o.door_tokens           = loop_door_tokens_;
    o.since_detect          = loop_since_detect_;
    o.since_nudge           = loop_since_nudge_;
    o.token_ids             = {loop_token_ids_.begin(), loop_token_ids_.end()};
    o.token_grams           = {loop_token_grams_.begin(), loop_token_grams_.end()};
    o.token_pos             = loop_token_pos_;
    o.token_positions       = loop_token_positions_;
    o.token_repeats         = loop_token_repeats_;
    o.tokens_seen           = loop_token_seen_;
    o.open_line             = loop_line_;
    for (const LoopLine& l : loop_window_) o.window_lines.push_back(l.text);
    o.counts = loop_guard_counts();
    return o;
}

void Sampler::observe_think_text(std::string_view piece) { observe_think_(piece, -1); }

void Sampler::observe_think(int token, std::string_view piece) { observe_think_(piece, token); }

// feyntalk W3.4: the context guard's budget, at request start. The backend
// computes n_ctx - prompt_tokens - reserve and hands it over after set_prompt;
// the sampler knows neither. reserve 0 and think_budget 0 are the switches off
// and no budget is stored, so nothing below runs. A budget <= 0 means the prompt already sits
// inside the reserve: the closer is forced at the first thinking token. The
// arm is also checked here, so a caller that hands the budget after
// start_in_think_block() still gets the prompt-inside-reserve rule.
void Sampler::set_think_ctx_budget(int budget, bool by_think_budget) {
    if (params_.think_ctx_reserve <= 0 && params_.think_budget <= 0) return;
    ctx_budget_  = budget;
    ctx_by_think_ = by_think_budget;
    ctx_armed_   = true;
    ctx_pending_ = false;
    ctx_settled_ = false;
    think_ctx_arm_();
}

// The once-per-turn arm: at (or already past) the budget with the block OPEN.
// The state check is the fix for review F2: a prompt inside the reserve arms
// nothing while the block is undecided, because there is no closer id yet --
// spending the arm there latched the guard dead before the model could open the
// block itself. The opener's observe() re-arms (the countdown sees thinking).
// settle latches the decision so a text-closer family is not re-armed every
// token after the budget went negative.
void Sampler::think_ctx_arm_() {
    if (ctx_armed_ && think_state_ == ThinkState::thinking && ctx_budget_ <= 0
        && !ctx_settled_ && !ctx_pending_)
        ctx_pending_ = true;
}

void Sampler::set_think_mask_ids(ThinkBlockIds ids) {
    params_.think_ids = std::move(ids);
    measure_think_tags();
}

// The tail kept to notice a closer that straddles two pieces is bounded by the
// longest tag, so the check costs nothing per step. Both entry points measure:
// the ids may arrive in the params (a test, or a backend that already knows
// them) or through set_think_mask_ids.
void Sampler::measure_think_tags() {
    think_max_tag_  = 0;
    think_max_open_ = 0;
    for (const std::string& t : params_.think_ids.close_tags) think_max_tag_ = std::max(think_max_tag_, t.size());
    for (const std::string& t : params_.think_ids.open_tags) {
        think_max_tag_  = std::max(think_max_tag_, t.size());
        think_max_open_ = std::max(think_max_open_, t.size());
    }
}

// The id rule's table: which open ids close which close ids, from the
// per-pair field the backend fills (ThinkBlockIds::open_close_ids, aligned
// with the tag pairs). A block opened by one pair's opener is closed by that
// pair's closer, exactly as the split pairs them. For a caller that only fills
// the flattened id lists, the ids are zipped positionally.
void Sampler::build_think_id_table() {
    think_open_to_close_.clear();
    think_has_open_ids_ = false;
    if (!params_.think_ids.open_close_ids.empty()) {
        for (const auto& [oid, cid] : params_.think_ids.open_close_ids) {
            if (oid < 0) continue;
            think_has_open_ids_ = true;
            think_open_to_close_.emplace_back(oid, cid);
        }
        return;
    }
    // The flattened lists are id SETS as the backend fills them: a pair whose
    // role is text contributes no entry, so an id's index stops being its tag
    // pair's index as soon as any role is skipped. Zipping two filtered lists
    // would then pair an opener with another family's closer -- a wrong closer
    // forced by a later slap is worse than no pairing at all. The zip is only
    // meaningful when every pair contributed both ids; otherwise this
    // test-only convenience builds nothing, and a caller with skipped roles
    // must fill open_close_ids (the backend does).
    const size_t pairs = std::max(params_.think_ids.open_tags.size(),
                                  params_.think_ids.close_tags.size());
    if (pairs == 0 || params_.think_ids.open_ids.size() != pairs
        || params_.think_ids.close_ids.size() != pairs)
        return;
    for (size_t i = 0; i < params_.think_ids.open_ids.size(); ++i) {
        const int oid = params_.think_ids.open_ids[i];
        if (oid < 0) continue;
        think_has_open_ids_ = true;
        think_open_to_close_.emplace_back(oid, params_.think_ids.close_ids[i]);
    }
}

void Sampler::start_in_think_block(bool open, bool after_close) {
    measure_think_tags();
    build_think_id_table();
    // The template wrote the opener as the lead of the turn: the block is
    // already open before the first token. Otherwise the first tokens decide.
    think_state_ = (tracks_think() && open) ? ThinkState::thinking : ThinkState::undecided;
    // The template closed an empty block: a closer repeated at the lead is
    // skipped as the split skips it. The ids per pair, aligned with the close
    // tags: the paired table, or the flattened one when that is all there is.
    think_after_close_ = think_state_ == ThinkState::undecided && after_close;
    think_close_lead_.clear();
    think_close_pairs_ = params_.think_ids.open_close_ids;
    if (think_close_pairs_.empty() && params_.think_ids.close_ids.size() == params_.think_ids.close_tags.size()) {
        for (size_t i = 0; i < params_.think_ids.close_ids.size(); ++i)
            think_close_pairs_.emplace_back(i < params_.think_ids.open_ids.size() ? params_.think_ids.open_ids[i] : -1,
                                            params_.think_ids.close_ids[i]);
    }
    // llava: the answer row needs a block that actually opened, not merely a
    // request that declared thinking.
    think_block_ever_open_ = think_state_ == ThinkState::thinking;
    answer_generated_.clear();
    answer_closer_now_ = false;
    think_tail_.clear();
    think_lead_.clear();
    // loop-guard door: a fresh request starts with the door shut and no forced
    // closer in flight; the counters are per request too (a new Sampler per
    // request anyway, but this keeps a reused sampler correct).
    loop_door_open_     = false;
    loop_door_lifted_   = false;
    loop_door_opened_   = false;
    loop_forced_closer_ = false;
    loop_door_tokens_   = 0;
    loop_since_detect_  = 0;
    loop_self_closes_   = 0;
    loop_door_masked_   = 0;
    loop_door_eog_masked_ = 0;
    // A reused sampler starts with a clean tracker; the door's opening clears
    // it again, so this is the earlier of two and harmless.
    loop_token_reset_();
    // feyntalk W3.4: the context guard's per-request state. The budget belongs
    // to set_think_ctx_budget() (called before this, after set_prompt); reserve
    // 0 clears it so a reused sampler cannot carry a stale one. emitted_ is the
    // accepted-stream index the event names, reset per turn.
    if (params_.think_ctx_reserve <= 0 && params_.think_budget <= 0) {
        ctx_budget_ = -1;
        ctx_armed_  = false;
    }
    ctx_pending_        = false;
    ctx_settled_        = false;
    ctx_closes_         = 0;
    ctx_no_closer_      = 0;
    think_closes_       = 0;
    ctx_forced_index_   = -1;
    emitted_            = 0;
    // The closer of a template-opened block: the first pair's close id, or the
    // first flattened close id. -1 keeps the text fallback.
    int cid = -1;
    if (!params_.think_ids.open_close_ids.empty()) cid = params_.think_ids.open_close_ids.front().second;
    else if (!params_.think_ids.close_ids.empty()) cid = params_.think_ids.close_ids.front();
    think_close_id_ = think_state_ == ThinkState::thinking && cid >= 0 ? cid : -1;
    // A prompt already inside the reserve: the block is open before the first
    // token, so the closer is armed now and the first sample() forces it.
    think_ctx_arm_();
}

// Feed one generated token -- its text and its id -- to the think-block
// tracker, in generation order. The states: undecided (the opening is not
// settled yet), thinking (the block is open) or content (settled: the block
// closed, or never opened).
//
// The id rule: when the vocabulary spells a tag as one special token, that
// role is decided by the id and the decoded text is not looked at for it. A
// model that QUOTES the closer, spelling it from ordinary sub-word tokens,
// produces identical text but a different id; the text path read that as the
// real closer (reasoning ended early, planning spilled into the answer). A tag
// with no id (the stub backend, a template whose vocabulary spells it as text)
// keeps the text fallback below, exactly as before.
//
// The undecided state examines the stripped lead exactly as lead_of
// split_reasoning does, so the mask and the reasoning split agree about where
// the block is. Once content the state is final for the turn: nothing
// re-opens the block.
void Sampler::observe_think_(std::string_view piece, int token) {
    ++think_feed_calls_;   // the -vv think-tracker line's count, every entry
    if (!tracks_think()) return;

    // loop-guard door: a closer that sample() forced for a slap is not the
    // model's own draw, so it must not count as a self-close even though the
    // door is open. Consumed with the token it belongs to.
    const bool forced_closer = loop_forced_closer_;
    loop_forced_closer_      = false;

    // loop-guard: which bytes of this piece are reasoning, and whether a
    // closer completes in it. The detector must not see the closer or the
    // answer -- a piece that carries a line end and then the closer would
    // otherwise trip the ladder, and the nudge would land in the answer after
    // the block closed in the same call. Text-fallback vocabularies are the
    // only case with bytes after the tag; an id closer marks its whole piece.
    bool             closer_now   = false;
    std::string_view reason_piece = piece;
    if (params_.loop_guard != LoopGuardMode::Off && think_state_ == ThinkState::thinking) {
        if (think_close_id_ >= 0) {
            closer_now = token == think_close_id_;
            if (closer_now) reason_piece = {};
        } else {
            const size_t    prior = think_tail_.size();
            std::string     probe = think_tail_;
            probe.append(piece);
            size_t at = std::string::npos;
            for (const std::string& t : params_.think_ids.close_tags) {
                const size_t p = probe.find(t);
                if (p != std::string::npos && (at == std::string::npos || p < at)) at = p;
            }
            if (at != std::string::npos) {
                closer_now = true;
                // Bytes of THIS piece before the closer; a closer already
                // complete in the earlier tail would have closed in that piece.
                const size_t len = at > prior ? at - prior : 0;
                reason_piece     = std::string_view(piece).substr(0, std::min(len, piece.size()));
            }
        }
    }

    // The door's budget also advances by generated tokens, so a newline-free
    // stretch cannot evade it (A of the round-1 review): each stretch of
    // kDoorStretchTokens tokens with no counted line is one line-equivalent for
    // the budget, never for the detector's window. Skipped when the closer is
    // in this piece -- the block is closing, nothing needs the budget. It runs
    // BEFORE the detector feeds, so a counted line in the same call resets the
    // stretch it absorbed (the line, not the line plus one token).
    if (params_.loop_guard != LoopGuardMode::Off && !closer_now && !forced_closer
        && think_state_ == ThinkState::thinking && loop_door_open_) {
        // The stretch's evidence: the id's k-gram, into the bounded window.
        loop_token_record_(token);
        if (++loop_door_tokens_ >= kDoorStretchTokens) {
            loop_door_tokens_ = 0;
            ++loop_since_detect_;
            if (loop_nudged_ && !loop_slapped_) ++loop_since_nudge_;
            // The card's check of the one-feed rule: between two such lines
            // with no counted line, `emitted` (the turn's observed tokens)
            // moves by the stretch length, on the plain loop and the verify
            // walk alike; a path that fed the tracker twice moved it by half.
            // `spent` is the budget points spent since the detection.
            log::debug("loop-guard",
                       "the door's budget advances by a %d-token stretch without a counted line "
                       "(emitted %d, door ids %zu, spent %d)",
                       kDoorStretchTokens, emitted_, loop_token_pos_, loop_since_detect_);
            // A budget point reached by stretches: the line share stands where
            // the last counted line left it and is stale here by definition --
            // the trigger takes 64 tokens since the last counted line. The
            // tokens judge instead, so a short-line loop or a newline-free
            // cycle after a varied stretch is not read as recovered. A budget
            // point reached by a counted line keeps the line share
            // (loop_line_ended_), unchanged. The span is the tokens since the
            // last decision; a span with no full k-gram yet (the door just
            // opened, or a text-only feed) falls back to the detector's share,
            // as 1.2.5's stretch did.
            // The decision resets the span's counters (loop_escalate_); the
            // WINDOW stays -- ids, gram ring and multiset are the last
            // kLoopTokenWindow ids of the turn, not one stretch, because
            // clearing them at every boundary would make a repeat visible only
            // inside one 64-token stretch: a newline-free sentence of period
            // 30-80 tokens could then never repeat and would read as recovered.
            loop_escalate_(loop_token_share_());
        }
    }

    // loop-guard: feed the detector from the same piece stream the tracker
    // sees. Reasoning is watched while the block is open; the answer phase is
    // watched after a slap, and after a turn whose door opened (gap 1: the
    // model can close by its own draw and then loop in the answer). A turn
    // whose door never opened keeps the answer unwatched, as in 1.2.3, and so
    // do detect/nudge/slap, which never open the door.
    if (params_.loop_guard != LoopGuardMode::Off) {
        // The last nudge id's piece is observed after sample() returned it; the
        // sentence is not reasoning the detector should hold, so the buffer is
        // dropped once that piece has landed (the sample() side only marks it):
        // cleared before it, the sentence's tail would prefix the model's next
        // line.
        const bool nudge_done = loop_nudge_flush_;
        loop_nudge_flush_ = false;
        // A line ended in this piece is counted, but the ladder does not act on
        // it: the model is closing the block in the same call, so a nudge now
        // would land in the answer. The turn still counts the detection.
        const bool saved_suppress = loop_suppress_escalation_;
        loop_suppress_escalation_ = closer_now;
        if (think_state_ == ThinkState::thinking
            || (think_state_ == ThinkState::content && (loop_slapped_ || loop_door_opened_)))
            loop_observe_(reason_piece);
        loop_suppress_escalation_ = saved_suppress;
        if (nudge_done) loop_line_.clear();
    }

    // The closer id: the block that is open closes only on it. A spelled-out
    // closer is ordinary tokens and cannot get here.
    if (think_state_ == ThinkState::thinking && think_close_id_ >= 0 && token == think_close_id_) {
        if (loop_door_open_ && !forced_closer) ++loop_self_closes_;
        // gap 1: the answer is judged from a clean window at the close. The
        // reasoning lines (including the loop that opened the door) must not
        // count as answer repeats, and an answer that restates a line or two
        // of its reasoning once is normal.
        // gap 1 keys on the door having OPENED in this turn, not on it still
        // being open: a turn whose door was lifted before the close (recovered)
        // is still watched in its answer.
        if (loop_door_opened_ || loop_slapped_) loop_start_answer_();
        think_state_ = ThinkState::content;
        think_tail_.clear();
        think_lead_.clear();
        answer_closer_now_ = true;   // llava: this token is the answer history's edge
        return;
    }

    // The opener id: the model opened the block itself with one special token.
    // It pairs with that tag's own closer.
    if (think_state_ == ThinkState::undecided && token >= 0) {
        for (const auto& [oid, cid] : think_open_to_close_) {
            if (token != oid) continue;
            think_state_    = ThinkState::thinking;
            think_block_ever_open_ = true;
            think_close_id_ = cid;
            think_lead_.clear();
            think_tail_.clear();
            return;   // the opener token's whole piece is the marker
        }
    }

    // ThinkStart::Closed: a closer the model repeats at the lead is the
    // template's, skipped with its layout by the split's own rule; the state
    // stays undecided until the answer starts, and the opener rules below then
    // see what follows it.
    std::string after_close_rest;
    if (think_state_ == ThinkState::undecided && think_after_close_) {
        bool dropped = false;
        if (repeated_closer_step(think_close_lead_, piece, token, params_.think_ids.close_tags, think_close_pairs_,
                                 dropped) == LeadState::Hold)
            return;
        think_after_close_ = false;
        after_close_rest.swap(think_close_lead_);
        piece = after_close_rest;
    }

    if (think_state_ == ThinkState::undecided) {
        // N1: err towards STAYING undecided. A lead that could still grow into
        // an opener keeps the state undecided; a full opener match opens it; a
        // lead that can no longer grow into any opener settles to content.
        // Committing a merely looming lead to thinking (the old `matched ||
        // loomed`) is the defect this settles: if the text then diverges, no
        // closer ever comes, every turn-ender stays masked, and the turn runs
        // to the length cap. A pair whose opener is one special id keeps its
        // id rule here: its text can neither open nor settle the block.
        think_lead_.append(piece);
        // Strip the lead exactly as lead_of does, so a pad of spaces and
        // newlines before a self-opened block is not part of the opener and
        // the mask engages where the split would. The lead is bounded by the
        // longest OPENER (a closer can never be the lead, so its length is
        // irrelevant here): the decision needs no more, so a long plain
        // answer costs nothing.
        const std::string_view lead = lead_of(think_lead_);
        if (lead.size() != think_lead_.size()) think_lead_.erase(0, think_lead_.size() - lead.size());
        if (think_lead_.size() > think_max_open_) think_lead_.resize(think_max_open_);

        bool matched = false;
        bool loomed  = false;
        size_t matched_pair = 0;
        for (size_t i = 0; i < params_.think_ids.open_tags.size(); ++i) {
            // A pair whose opener is a known id is decided by that id alone.
            if (!params_.think_ids.open_close_ids.empty() && i < params_.think_ids.open_close_ids.size()
                && params_.think_ids.open_close_ids[i].first >= 0)
                continue;
            const std::string& t = params_.think_ids.open_tags[i];
            if (think_lead_.size() >= t.size()) {
                if (think_lead_.compare(0, t.size(), t) == 0) {
                    matched      = true;
                    matched_pair = i;
                    break;
                }
            } else if (!think_lead_.empty() && t.compare(0, think_lead_.size(), think_lead_) == 0) {
                loomed = true;
            }
        }
        if (matched) {
            // A full text opener at the lead, for a pair with no id: open from
            // here, paired with its own closer id when that exists; otherwise
            // the closer scan below runs on the rest of this piece.
            think_state_ = ThinkState::thinking;
            think_block_ever_open_ = true;
            think_close_id_ =
                !params_.think_ids.open_close_ids.empty() && matched_pair < params_.think_ids.open_close_ids.size()
                    ? params_.think_ids.open_close_ids[matched_pair].second
                    : (!params_.think_ids.close_ids.empty() && matched_pair < params_.think_ids.close_ids.size()
                           ? params_.think_ids.close_ids[matched_pair]
                           : -1);
            think_lead_.clear();
        } else if (loomed || think_lead_.empty()) {
            return;   // nothing is open; no closer scan on this piece
        } else {
            think_state_ = ThinkState::content;
            think_lead_.clear();
            return;
        }
    }

    if (think_state_ != ThinkState::thinking) return;

    // thinking. A known closer id is the whole rule above: no text can close
    // the block, so a spelled-out closer stays reasoning and there is nothing
    // to scan. Only the text fallback watches the tail.
    if (think_close_id_ >= 0) return;

    think_tail_.append(piece);
    // Keep enough of the tail to see a closer that straddles two pieces, and
    // never less than the piece just appended: a closer wholly inside one long
    // piece must still be seen.
    const size_t keep = std::max(think_max_tag_ * 2 + 8, piece.size());
    if (think_tail_.size() > keep) think_tail_.erase(0, think_tail_.size() - keep);
    for (const std::string& t : params_.think_ids.close_tags) {
        if (think_tail_.find(t) != std::string::npos) {
            // Settled: content. Both windows are cleared, so neither the
            // stale lead nor a tail remnant can re-open the block later.
            if (loop_door_open_ && !forced_closer) ++loop_self_closes_;
            // gap 1: same clean window at the text-closer close.
            if (loop_door_opened_ || loop_slapped_) loop_start_answer_();
            think_state_ = ThinkState::content;
            think_tail_.clear();
            think_lead_.clear();
            answer_closer_now_ = true;   // llava: the text closer is the history's edge
            return;
        }
    }
}

// loop-guard: the detector. A line ends at a newline in the decoded text and
// counts only when it is longer than 20 characters (an empty or one-word line
// says nothing about repetition). A line is a repeat when the same text
// occurred earlier in this turn. The share is the repeat count over the newest
// window lines; it trips at/above the threshold once at least 10 lines (or the
// window, when smaller) are in hand, so two identical lines at the start of a
// turn cannot pass for a loop. Everything is incremental: appending a piece
// and testing the newline is the only per-token work.
// The longest open reasoning line the detector keeps (bytes).
constexpr size_t kLoopLineCap = 4096;

void Sampler::loop_observe_(std::string_view piece) {
    // Only the appended bytes can hold a new line end: the open line before
    // them has none, so the search starts where they do.
    size_t from = loop_line_.size();
    loop_line_.append(piece);
    size_t nl = 0;
    while ((nl = loop_line_.find('\n', from)) != std::string::npos) {
        const std::string line = loop_line_.substr(0, nl);
        loop_line_.erase(0, nl + 1);
        loop_line_ended_(line);
        from = 0;
    }
    // An open line is judged by its head: past the cap (a line of code or data
    // that long is not a reasoning loop's line) its bytes are dropped, so a
    // newline-free stretch costs the piece's length, not the line's.
    if (loop_line_.size() > kLoopLineCap) loop_line_.resize(kLoopLineCap);
}

// The near rule's 3-grams, hashed with FNV-1a and kept sorted/deduped so the
// Jaccard of two lines is a merge over two small sorted vectors. One pass per
// ended line; the text is never rescanned.
Sampler::LoopGrams Sampler::loop_grams_(const std::string& line) const {
    LoopGrams grams;
    if (line.size() < 3) return grams;
    grams.reserve(line.size() - 2);
    for (size_t i = 0; i + 2 < line.size(); ++i) {
        uint32_t h = 2166136261u;
        for (size_t k = 0; k < 3; ++k)
            h = (h ^ static_cast<unsigned char>(line[i + k])) * 16777619u;
        grams.push_back(h);
    }
    std::sort(grams.begin(), grams.end());
    grams.erase(std::unique(grams.begin(), grams.end()), grams.end());
    return grams;
}

bool Sampler::loop_near_match_(const LoopGrams& grams) const {
    for (const LoopGrams& prev : loop_gram_memory_) {
        size_t inter = 0;
        size_t i = 0, j = 0;
        while (i < grams.size() && j < prev.size()) {
            if (grams[i] < prev[j]) ++i;
            else if (grams[i] > prev[j]) ++j;
            else { ++inter; ++i; ++j; }
        }
        const size_t uni = grams.size() + prev.size() - inter;
        if (uni > 0 && static_cast<float>(inter) >= kLoopGuardNearJaccard * static_cast<float>(uni))
            return true;
    }
    return false;
}

void Sampler::loop_line_ended_(const std::string& raw_line) {
    // The offline measurement that set the thresholds stripped each line before
    // the length bar and the comparison. The engine must judge the same text:
    // indentation is not content, and a short indented comment (eight spaces +
    // "# Correct.") is below the bar in both places. ASCII whitespace only:
    // the decoded text is bytes, and a Unicode space would be line content.
    const auto      ws = " \t\r\n\f\v";
    const size_t    first = raw_line.find_first_not_of(ws);
    if (first == std::string::npos) return;
    const size_t    last  = raw_line.find_last_not_of(ws);
    const std::string line = raw_line.substr(first, last - first + 1);
    if (line.size() <= 20) return;

    // loop_observe_ is only fed from the gates in observe_think_: reasoning
    // while the block is open, content only after a slap. The phase test here
    // must not carry a second copy of the slap condition, or the gate and the
    // phase latch can disagree about what the answer phase is.
    const bool thinking = think_state_ == ThinkState::thinking;
    const bool content  = think_state_ == ThinkState::content;
    if (!thinking && !content) return;

    if (thinking && loop_nudged_ && !loop_slapped_) ++loop_since_nudge_;
    // door: counted lines since the detection moment, and the door (or the
    // lift budget). Incremented while the door is already open, so the
    // detection line itself is zero and K = 0 nudges on the first line after
    // it. A counted line resets the token stretch it absorbed (A): the budget
    // advances once per counted line, not once per line and stretch.
    if (thinking && loop_door_open_) {
        ++loop_since_detect_;
        loop_door_tokens_ = 0;
    }
    const bool exact_repeat = loop_seen_[line]++ > 0;
    bool       repeated     = exact_repeat;
    if (!exact_repeat && params_.loop_guard_match == LoopGuardMatch::Near) {
        LoopGrams grams = loop_grams_(line);
        repeated        = loop_near_match_(grams);
        // Every distinct counted line joins the near memory, the near matches
        // too: a counting loop's number lines are distinct text and must be
        // comparable with the next number line. Exact repeats already sit in
        // the memory once.
        loop_gram_memory_.push_back(std::move(grams));
        while (loop_gram_memory_.size() > kLoopGuardNearMemory) loop_gram_memory_.pop_front();
    }
    loop_window_.push_back(LoopLine{line, repeated});
    const size_t window = static_cast<size_t>(std::max(1, params_.loop_guard_window));
    while (loop_window_.size() > window) loop_window_.pop_front();

    const size_t floor = std::min<size_t>(window, 10);
    if (loop_window_.size() < floor) return;
    size_t repeats = 0;
    for (const LoopLine& l : loop_window_) repeats += l.repeated ? 1 : 0;
    const float share = static_cast<float>(repeats) / static_cast<float>(loop_window_.size());
    // The last share the detector computed. The token stretch has no line to
    // judge, so the ladder's recovery decision at that budget point reads this
    // -- the share the detector stood at when the stretch began.
    loop_share_      = share;
    const bool  over     = share >= params_.loop_guard_threshold;
    // Hysteresis: low is re-armed only below (threshold - 0.1). A nudge's own
    // new line pushes the share just under the threshold; that dip must not
    // make the next repeat count as a second detection. A real fall below the
    // low mark is a new loop onset when the share rises again.
    const float low_mark = params_.loop_guard_threshold - 0.1f;
    if (share < low_mark) loop_low_ = true;
    const bool crossing = over && loop_low_;

    if (thinking) {
        if (crossing) {
            loop_low_ = false;
            ++loop_detections_;
            log::info("loop-guard", "reasoning loop detected: %zu of %zu recent lines repeat (%.2f), after %zu lines",
                      repeats, loop_window_.size(), share, loop_seen_.size());
            // The detection is counted, but a closer completing in this same
            // piece means the model is ending the block: no rung acts, or a
            // nudge (or door) would land in the answer. B4.
            if (!loop_suppress_escalation_) loop_on_detect_();
        }
        // Escalation, shared with the token stretch (A). A line ending in this
        // piece while the closer is in it does not escalate: the model is
        // closing the block, so a nudge would land in the answer.
        if (!loop_suppress_escalation_) loop_escalate_(share);
    } else if (content && over && !loop_abort_) {
        loop_do_abort_();
    }
}

// The door rung's escalation: by counted lines, and once the door is open by
// the budget alone, not by the share. The door has changed the row the model
// draws from, so the guard owns the turn's ending: a share that dips below the
// threshold without a close must not leave the turn running to the token cap.
// The nudge fires door_grace counted lines after the detection and the slap
// grace counted lines after the nudge. ladder-nodoor never opens the door, so
// there escalation stays on over lines (1.2.3's semantics). `door` mode has
// neither rung: after door_grace + grace counted lines without a close it
// lifts the masks, so a mask alone cannot hold the turn to the cap either.
//
// A turn that recovers (the share back below the low mark) does not escalate
// at a budget point: the ladder lifts the door's masks instead, latched. The
// masks were put there to end a loop; healthy reasoning needs no closer
// forced in its middle. Below the LOW MARK, not merely below the threshold:
// the hysteresis already treats the band between the two as still looping (a
// dip just under the threshold must not re-arm a detection), so half-recovered
// text keeps the door. From the lift on the turn is ladder-nodoor's rule: a
// renewed loop escalates on over lines, without reopening the door.
// A text-closer family has no id to force, so a slap that cannot force the
// closer lifts the masks at the slap point instead of holding the turn to the
// cap.
// The recovery evidence the budget point provides: the detector's line share
// from a counted line, or the token stretch's own k-gram share (a stretch
// boundary, loop_token_share_).
void Sampler::loop_escalate_(float share) {
    const bool recovered = share < params_.loop_guard_threshold - 0.1f;
    const bool over      = share >= params_.loop_guard_threshold;
    if (loop_guard_door_ladder(params_.loop_guard) && loop_door_open_ && !loop_nudged_
        && loop_since_detect_ >= params_.loop_guard_door_grace) {
        if (recovered) loop_door_lift_();   // no nudge into healthy reasoning
        else loop_do_nudge_();
    }
    if (loop_guard_is_ladder(params_.loop_guard) && loop_nudged_ && !loop_slapped_
        && loop_since_nudge_ >= params_.loop_guard_grace
        && (over || loop_door_open_)) {
        // Recovered at the slap point, or no closer id to force (text-closer
        // family): lift the masks instead of forcing a close. Ladder-nodoor
        // holds no mask, so it keeps its own slap path unchanged.
        if (loop_door_open_ && (recovered || think_close_id_ < 0)) loop_door_lift_();
        else loop_do_slap_();
    }
    if (params_.loop_guard == LoopGuardMode::Door && loop_door_open_
        && loop_since_detect_ >= params_.loop_guard_door_grace + params_.loop_guard_grace) {
        loop_door_lift_();
    }
    // EVERY decision starts the next span here, the counted line's as well as
    // the stretch's: a line's tokens must not be carried into a later stretch's
    // share. A long counted-line loop whose repeat positions stayed in the span
    // made a genuinely recovered newline-free stretch read as looping and
    // nudge. The window is not cleared -- it is the turn's, not the span's.
    loop_token_span_reset_();
}

void Sampler::loop_token_record_(int token) {
    // Text-only feeds carry no id: no evidence, nothing recorded. The gate in
    // observe_think_ already keeps this off while the door is closed or the
    // guard is off, so that path allocates nothing and takes no hash.
    if (token < 0) return;
    ++loop_token_seen_;
    const int    k = kLoopTokenGram;
    const size_t W = kLoopTokenWindow;
    const size_t i = loop_token_pos_;
    if (i >= W) {
        // The id at position i-W leaves the window, and so does the k-gram that
        // ends at it (the front of both queues, at one position each); the
        // multiset drops it before this position's gram is added.
        if (i - W + 1 >= static_cast<size_t>(k)) {
            auto it = loop_token_grams_.find(loop_token_gram_ring_.front());
            if (it != loop_token_grams_.end() && --it->second <= 0) loop_token_grams_.erase(it);
        }
        loop_token_ids_.pop_front();
        loop_token_gram_ring_.pop_front();
    }
    loop_token_ids_.push_back(token);
    loop_token_pos_ = i + 1;
    if (loop_token_ids_.size() < static_cast<size_t>(k)) {
        loop_token_gram_ring_.push_back(0);   // not a full gram: a placeholder
        return;
    }
    int ids[kLoopTokenGram];
    const size_t from = loop_token_ids_.size() - static_cast<size_t>(k);
    for (int j = 0; j < k; ++j) ids[j] = loop_token_ids_[from + static_cast<size_t>(j)];
    const uint64_t gram = token_gram_hash(ids, k);
    loop_token_gram_ring_.push_back(gram);
    // "Occurred earlier in the window": the multiset count before this position
    // is the number of earlier positions holding the same gram.
    int& count = loop_token_grams_[gram];
    const bool earlier = count > 0;
    ++count;
    ++loop_token_positions_;
    if (earlier) ++loop_token_repeats_;
}

// A decision's span reset: only the share's counters. A repeat is judged
// against the window, which is the turn's last kLoopTokenWindow ids and stays
// across stretch boundaries; resetting the window here (as 1.2.6's first
// round did) left it one 64-token stretch wide, so a cycle of period 40 or a
// repeated sentence of 30-80 ids could never repeat inside it.
void Sampler::loop_token_span_reset_() {
    loop_token_positions_ = 0;
    loop_token_repeats_   = 0;
}

// The full reset: a new context -- the door opens, the door lifts, the block
// closes, the turn starts. The window belongs to no earlier context, so it
// goes too.
void Sampler::loop_token_reset_() {
    loop_token_ids_.clear();
    loop_token_gram_ring_.clear();
    loop_token_grams_.clear();
    loop_token_pos_       = 0;
    loop_token_positions_ = 0;
    loop_token_repeats_   = 0;
}

float Sampler::loop_token_share_() const {
    // No full k-gram in the span (the door just opened, or a text-only feed):
    // the detector's share stands, exactly as 1.2.5's stretch judged it.
    if (loop_token_positions_ == 0) return loop_share_;
    return static_cast<float>(loop_token_repeats_) / static_cast<float>(loop_token_positions_);
}

// feyntalk W6b (docs/campaigns/feyntalk.md D3): the span sink. Cheap and
// inert unless token mode handed a vector in; token_index is `emitted_`, the
// index the decision applies to. Same thread as the API's drain.
void Sampler::span_event_(std::string span, std::string rung, std::string match,
                          bool forced, int budget) {
    if (!params_.span_events) return;
    SamplerSpanEvent e;
    e.span        = std::move(span);
    e.rung        = std::move(rung);
    e.match       = std::move(match);
    e.forced      = forced;
    e.budget      = budget;
    e.token_index = emitted_;
    params_.span_events->push_back(std::move(e));
}

void Sampler::loop_on_detect_() {
    switch (params_.loop_guard) {
        case LoopGuardMode::Off:    return;
        case LoopGuardMode::Detect:
            span_event_("loop_guard", "detect", loop_guard_match_name(params_.loop_guard_match));
            return;   // counted and logged above
        case LoopGuardMode::Nudge:  loop_do_nudge_(); return;
        case LoopGuardMode::Slap:   loop_do_slap_(); return;
        case LoopGuardMode::Door:
            // the mask alone; no injection, no forced token. A door the
            // budget already lifted is not reopened: from the lift on the
            // turn is the switch-off path (loop_door_lift_).
            if (loop_door_lifted_) return;
            loop_door_open_    = true;
            loop_door_opened_  = true;   // survives a lift (the answer watch)
            loop_door_tokens_  = 0;
            loop_since_detect_ = 0;   // the door's grace starts at its opening
            loop_token_reset_();
            span_event_("loop_guard", "door", loop_guard_match_name(params_.loop_guard_match));
            return;
        case LoopGuardMode::Ladder:
            // the door opens first; the nudge and slap follow by counted lines
            // (loop_escalate_), or the door is lifted when the share recovers.
            // After a lift the ladder is ladder-nodoor's rule: a renewed loop
            // nudges at its detection, without reopening the door.
            if (loop_door_lifted_) { loop_do_nudge_(); return; }
            loop_door_open_    = true;
            loop_door_opened_  = true;   // survives a lift (the answer watch)
            loop_door_tokens_  = 0;
            loop_since_detect_ = 0;   // the door's grace starts at its opening
            loop_token_reset_();
            span_event_("loop_guard", "door", loop_guard_match_name(params_.loop_guard_match));
            return;
        case LoopGuardMode::LadderNoDoor: loop_do_nudge_(); return;   // today's order
    }
}

// gap 1: what the answer's detector starts from, and why: the window, the
// exact-repeat memory, the near memory and the open line all belonged to the
// reasoning. The hysteresis low mark is not re-armed here: the content-phase
// row aborts on the share being over the threshold, not on a low -> over
// crossing, so it reads no hysteresis. A cleared window on the reasoning side
// (the slap, which can fire while the block is still open) re-arms itself on
// its first line below the low mark. The counters and the ladder state stay:
// self_closes/aborts and loop_slapped_ are what the caller reports.
void Sampler::loop_start_answer_() {
    loop_window_.clear();
    loop_seen_.clear();
    loop_gram_memory_.clear();
    loop_line_.clear();
    // The token stretch is reasoning's evidence; the answer is judged by its
    // own lines (and the door is not open there for the stretch to advance).
    loop_token_reset_();
}

void Sampler::loop_do_nudge_() {
    if (loop_nudged_) return;
    if (params_.loop_guard_nudge_ids.empty()) {
        log::warn("loop-guard", "the nudge rung has no tokenised sentence (the backend did not set it); no nudge");
        return;
    }
    loop_nudged_     = true;
    span_event_("loop_guard", "nudge", loop_guard_match_name(params_.loop_guard_match));
    loop_nudge_cursor_ = 0;
    loop_since_nudge_  = 0;
    ++loop_nudges_;
    log::info("loop-guard", "nudge injected (%zu tokens), watching for %d more lines",
              params_.loop_guard_nudge_ids.size(), params_.loop_guard_grace);
}

void Sampler::loop_do_slap_() {
    if (loop_slapped_) return;
    loop_slapped_   = true;
    span_event_("loop_guard", "slap", loop_guard_match_name(params_.loop_guard_match));
    loop_slap_pending_ = true;
    ++loop_slaps_;
    // The answer phase gets its own window: the reasoning loop that caused the
    // slap must not count as the first answer lines (that would abort before
    // the model has said anything). Content lines are counted from here.
    loop_start_answer_();
    log::info("loop-guard", "slap: the think-block's closer is forced as the next token");
}

// `door` mode's budget: after door_grace + grace counted lines with the block
// still open, the door lifts its masks so the turn cannot be held to the cap
// by a mask alone. One log line, no counter, no response key: from here the
// turn is the switch-off path.
void Sampler::loop_door_lift_() {
    span_event_("loop_guard", "door_lift", loop_guard_match_name(params_.loop_guard_match));
    loop_door_open_   = false;
    loop_door_lifted_ = true;
    loop_door_tokens_ = 0;
    loop_token_reset_();
    log::info("loop-guard", "the door lifts its masks after %d counted lines without a close; "
                            "the turn continues unguarded",
              loop_since_detect_);
}

void Sampler::loop_do_abort_() {
    if (loop_abort_) return;
    span_event_("loop_guard", "abort", loop_guard_match_name(params_.loop_guard_match));
    loop_abort_ = true;
    ++loop_aborts_;
    log::warn("loop-guard", "the answer phase is looping (after a slap or a door self-close); "
                            "ending the turn (finish loop)");
}

// While the block is open the turn-ending ids and a second opener are not
// legal next tokens. The turn-ending set is exactly the one the decode loop's
// stop check ends on (is_stop): the vocabulary's EOG ids, unless the request
// ignores them, plus the client's stop ids. Both mechanisms read the same
// fields of the same SamplerParams -- the EOG list the backend fills from the
// vocabulary's predicate, the client list straight from the request -- so the
// two are one source, not two lists: a stop id the check honours is one the
// mask holds back while the block is open, and an id the check would pass
// (ignore_eos) is offered, not masked.
// Applied to the logits, not to the stop check: a filter in the stop check
// would let the token be sampled, take its probability mass, and then be
// ignored, so the sampled token would not be the one the distribution
// describes.
void Sampler::mask_illegal_while_thinking(float* logits, size_t vocab) const {
    if (!params_.think_eog_mask || think_state_ != ThinkState::thinking) return;
    // Review B3: the closer must never be in the masked set. If an artifact's
    // end-of-thinking marker were one of the turn-ending ids -- or a client
    // stop id -- the mask would make the block unclosable and the turn could
    // end only at the length cap. The guard strips it from every source the
    // mask kills, and says so once.
    auto kill = [&](const std::vector<int>& ids) {
        for (int id : ids) {
            if (closer_in_masked_set_(id)) {
                note_closer_stripped_(id);
                continue;
            }
            if (id >= 0 && static_cast<size_t>(id) < vocab) logits[static_cast<size_t>(id)] = -INFINITY;
        }
    };
    if (!params_.ignore_eos) kill(params_.think_ids.eog);
    kill(params_.stop_token_ids);
    kill(params_.think_ids.open_ids);
}

// Review B3, shared by the two masks: is this id the closer of a family the
// mask could kill? If so the mask leaves it offered -- the block could not
// close otherwise -- and the warn is printed once per request, not once per
// step.
bool Sampler::closer_in_masked_set_(int id) const {
    return std::find(params_.think_ids.close_ids.begin(), params_.think_ids.close_ids.end(), id)
           != params_.think_ids.close_ids.end();
}

void Sampler::note_closer_stripped_(int id) const {
    if (closer_stripped_) return;
    closer_stripped_ = true;
    log::warn("mask", "the think block's closer id %d is in the turn-ending set; "
                      "the mask leaves it offered so the block can close",
              id);
}

// loop-guard door: while the door is open and the block is open, the tokens
// whose piece is two or more newline characters and nothing else are not legal
// next tokens. The single-newline token stays legal, so after a sentence the
// model can take the one newline that the closer follows. The mask is applied
// to the logits before the penalties and the draw, so it is exactly the row the
// model draws from -- and the reply's forced-token/grammar paths see the same
// row. The -inf writes stay here; only the counter moved. This keeps just the
// masked ids' logits at mask time, not a copy of the row, and the draw reads
// them once its candidate set exists (count_door_masked_).
//
// gap 2: the same window also makes the turn-ending ids illegal when the door
// is open and think_eog_mask is off (the coder-style config). The door masks
// the multi-newline tokens, and without this the model can take an EOG inside
// the open block: the turn ends with finish `stop`, no content and no
// self-close -- the back door. Only think_ids.eog is added (no client stop ids,
// no open ids), never the closer (review B3), and never when ignore_eos is set.
// With think_eog_mask on, mask_illegal_while_thinking already killed the same
// EOG ids once, so this adds nothing and the result is the same mask.
void Sampler::mask_door_while_thinking(float* logits, size_t vocab) {
    // Cleared every draw, so a forced-token return or a sparse candidate set
    // cannot read a stale pair from an earlier sample.
    door_masked_logits_.clear();
    door_eog_masked_logits_.clear();
    if (!loop_door_open_ || think_state_ != ThinkState::thinking || vocab == 0) return;
    if (!params_.loop_guard_door_ids.empty()) {
        for (int id : params_.loop_guard_door_ids) {
            if (id < 0 || static_cast<size_t>(id) >= vocab) continue;
            const float l = logits[static_cast<size_t>(id)];
            if (std::isfinite(l)) door_masked_logits_.push_back(l);
            logits[static_cast<size_t>(id)] = -INFINITY;
        }
    }
    if (params_.think_eog_mask || params_.ignore_eos) return;
    // Review B3, the same guard the think mask uses: the closer must never be
    // in the masked set, or the block becomes unclosable and the turn can end
    // only at the length cap. Latched with the think mask's warn.
    for (int id : params_.think_ids.eog) {
        if (closer_in_masked_set_(id)) {
            note_closer_stripped_(id);
            continue;
        }
        if (id < 0 || static_cast<size_t>(id) >= vocab) continue;
        const float l = logits[static_cast<size_t>(id)];
        if (std::isfinite(l)) door_eog_masked_logits_.push_back(l);
        logits[static_cast<size_t>(id)] = -INFINITY;
    }
}

// loop-guard door counter: "candidate" means a member of the candidate set the
// draw samples from -- the tokens that survived the effective row's truncation
// (top-k, top-p, min-p as that row has them; the single argmax on a greedy
// row). A masked id is among them when its logit at mask time is at or above
// that set's floor, the lowest surviving candidate. Not "any finite logit in
// the row": at top_k 0 without a top-p cutoff the whole row is the set, but a
// top-p cutoff makes it a prefix and an id below the prefix was never a
// candidate. Whether the model would otherwise have taken it is not knowable.
// The stored logits are the row before the penalties, the floor after them; a
// masked id whose penalty would have lowered it can over-report, and that is
// the counter's documented slack. Consumed once per sample(), so a grammar
// redraw does not count the same draw twice.
void Sampler::count_door_masked_(float floor) {
    if (door_masked_logits_.empty()) return;
    bool in_set = false;
    for (float l : door_masked_logits_)
        if (l >= floor) in_set = true;
    door_masked_logits_.clear();
    if (in_set) ++loop_door_masked_;
}

// gap 2 counter: the end-of-generation ids the door removed while the block is
// open, measured against the floor of the candidate set the draw actually
// samples from (after top-k/top-p/min-p truncation, as count_door_masked_ is).
// The stored logits are the row at mask time; a token counts once per sample().
void Sampler::count_door_eog_masked_(float floor) {
    if (door_eog_masked_logits_.empty()) return;
    bool in_set = false;
    for (float l : door_eog_masked_logits_)
        if (l >= floor) in_set = true;
    door_eog_masked_logits_.clear();
    if (in_set) ++loop_door_eog_masked_;
}

// The same answer eight logits at a time: the scalar loop below keeps the first index of the largest
// value (a later equal one is not greater; a NaN is never greater), so the answer is the first index
// whose value equals the row's maximum under the same comparison. Pass one takes that maximum with the
// loop's own comparison (blend where x > m, so a NaN never enters), pass two finds its first index.
// A NaN at index 0 would be kept by the scalar loop for the whole row: that row goes the scalar way.
// ARCINT_ARGMAX_SIMD=0: the scalar loop always.
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#include <cstdlib>
__attribute__((target("avx2")))
static size_t argmax_avx2(const float* logits, size_t vocab) {
    __m256 m = _mm256_set1_ps(logits[0]);
    size_t i = 0;
    for (; i + 8 <= vocab; i += 8) {
        const __m256 x = _mm256_loadu_ps(logits + i);
        m = _mm256_blendv_ps(m, x, _mm256_cmp_ps(x, m, _CMP_GT_OQ));
    }
    float lane[8];
    _mm256_storeu_ps(lane, m);
    float top = logits[0];
    for (int k = 0; k < 8; ++k)
        if (lane[k] > top) top = lane[k];
    for (; i < vocab; ++i)
        if (logits[i] > top) top = logits[i];
    const __m256 t = _mm256_set1_ps(top);
    for (i = 0; i + 8 <= vocab; i += 8) {
        const int eq = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + i), t, _CMP_EQ_OQ));
        if (eq != 0) return i + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(eq)));
    }
    for (; i < vocab; ++i)
        if (logits[i] == top) return i;
    return 0;
}
static bool argmax_simd_on() {
    static const bool on = [] {
        const char* e = std::getenv("ARCINT_ARGMAX_SIMD");
        return (e == nullptr || std::atoi(e) != 0) && __builtin_cpu_supports("avx2");
    }();
    return on;
}
#endif

int Sampler::argmax(const float* logits, size_t vocab) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (vocab >= 64 && logits[0] == logits[0] && argmax_simd_on()) return static_cast<int>(argmax_avx2(logits, vocab));
#endif
    size_t best = 0;
    float  top  = logits[0];
    for (size_t i = 1; i < vocab; ++i) {
        if (logits[i] > top) {
            top  = logits[i];
            best = i;
        }
    }
    return static_cast<int>(best);
}

void Sampler::apply_penalties(float* logits, size_t vocab) const {
    // llava: the effective row decides both the values and the history. When
    // the answer row owns a penalty (either answer_* field is configured), its
    // presence/frequency counts read only the tokens drawn after the closer --
    // the identifiers the reasoning just worked out are not docked. With no
    // answer penalty configured the fields fall back to the thinking row's
    // values and read the whole generated history, byte-identically to before.
    // repetition_penalty is unchanged: it counts the prompt too, by design
    // (set_prompt), and is not part of the switch.
    const EffectiveRow row = effective_row();
    const bool rep  = params_.repetition_penalty != 1.0f;
    const bool pres = row.presence_penalty != 0.0f;
    const bool freq = row.frequency_penalty != 0.0f;
    const bool answer_hist = row.answer_row
                             && (params_.answer_presence_penalty || params_.answer_frequency_penalty);
    const auto& hist = answer_hist ? answer_generated_ : generated_;

    if (rep) {
        for (const auto& [id, n] : seen_) {
            (void)n;
            if (static_cast<size_t>(id) >= vocab) continue;
            float& l = logits[static_cast<size_t>(id)];
            // llama.cpp's convention: dividing a positive logit and multiplying
            // a negative one both push the token down.
            l = l > 0.0f ? l / params_.repetition_penalty : l * params_.repetition_penalty;
        }
    }
    if (pres || freq) {
        for (const auto& [id, n] : hist) {
            if (static_cast<size_t>(id) >= vocab) continue;
            float& l = logits[static_cast<size_t>(id)];
            if (pres) l -= row.presence_penalty;
            if (freq) l -= row.frequency_penalty * static_cast<float>(n);
        }
    }
}

// Fills scratch_ with the candidates worth considering, largest logit first.
// Returns how many are usable.
size_t Sampler::collect_candidates(const float* logits, size_t vocab, bool full, int top_k) {
    const size_t want = full ? vocab
                        : top_k > 0
                            ? std::min(static_cast<size_t>(top_k), vocab)
                            : std::min(probe_size_, vocab);

#ifdef ARCINT_LLAMA
    if (top_k > 0 && want < vocab && sampler_fast_topk()) {
        std::vector<llama_token_data> sel(want);
        llama_top_k_from_logits(logits, static_cast<int32_t>(vocab), static_cast<int32_t>(want), sel.data());
        scratch_.resize(want);
        for (size_t i = 0; i < want; ++i) scratch_[i] = {sel[i].logit, static_cast<int>(sel[i].id)};
        return want;
    }
#endif

    scratch_.clear();
    scratch_.reserve(vocab);
    for (size_t i = 0; i < vocab; ++i) scratch_.emplace_back(logits[i], static_cast<int>(i));

    auto by_logit = [](const auto& a, const auto& b) { return a.first > b.first; };
    if (want < vocab) {
        std::partial_sort(scratch_.begin(), scratch_.begin() + static_cast<long>(want),
                          scratch_.end(), by_logit);
        scratch_.resize(want);
    } else {
        if (full) ++full_sorts_;   // a full-vocabulary sort (the short-probe retry)
        std::sort(scratch_.begin(), scratch_.end(), by_logit);
    }
    return scratch_.size();
}

// The tokens sample() returns without looking at the row (the loop guard's nudge and slap, the context
// guard's closer): true and the token, or false and the draw goes on.
bool Sampler::forced_token_(size_t vocab, int& out) {

    // loop-guard: a forced token is returned at the draw boundary, before the
    // mask and the penalties -- it is not a draw from the model's row, and
    // changing that row would not change what this step emits. The caller
    // emits it, observes it (history and tracker) and decodes it into the KV
    // exactly as a drawn token, which is how the nudge lands in
    // reasoning_content, the stream and the history.
    if (params_.loop_guard != LoopGuardMode::Off) {
        if (loop_nudge_cursor_ >= 0) {
            const int id = params_.loop_guard_nudge_ids[static_cast<size_t>(loop_nudge_cursor_)];
            ++loop_nudge_cursor_;
            if (loop_nudge_cursor_ >= static_cast<int>(params_.loop_guard_nudge_ids.size())) {
                loop_nudge_cursor_ = -1;      // the sentence is delivered once
                loop_nudge_flush_  = true;    // observe_think_ clears before its piece
            }
            { out = id; return true; }
        }
        if (loop_slap_pending_) {
            loop_slap_pending_ = false;
            // The closer of the family that is open, and only that one: a
            // fallback to the first flattened close id would force another
            // family's closer into the output. A family whose closer is text
            // has no id to force, so the slap cannot force it.
            const int closer = think_close_id_;
            if (closer >= 0 && static_cast<size_t>(closer) < vocab) {
                loop_forced_closer_ = true;   // not the model's own draw
                { out = closer; return true; }
            }
            if (!loop_closer_warned_) {
                loop_closer_warned_ = true;
                log::warn("loop-guard", "the slap has no closer id in this vocabulary; the block cannot be forced shut");
            }
        }
    }

    // feyntalk W3.4: the context guard's forced closer, a second trigger of the
    // loop guard's forced-closer seam, with its own reason and counter. It runs
    // after the loop guard's nudge/slap (a slap is the same closer and wins) and
    // before the masks and the draw, exactly as the slap does. The caller emits,
    // observes and decodes it like any drawn token, so it lands in the KV, the
    // history, reasoning_content and the stream. A text-closer family has no id
    // to force: no token, one counter and one warn, as the slap does there. The
    // forced return is ahead of every mask, so neither think_eog_mask nor the
    // door can ever take the closer from the guard (review B3).
    if (ctx_pending_) {
        // Review F1: the force is meaningful only while the block is OPEN. A
        // close can land first -- the slap's forced closer (its branch runs
        // above and does not clear this arm), the model's own draw, or a text
        // closer -- and then this branch must not put a second closer into the
        // answer or the tool grammar. One state gate covers every close site,
        // present and future, rather than enumerating them; a void arm is
        // dropped silently (it is not a text-closer family: the closer existed
        // and someone else used it) and the turn is settled, content is final.
        ctx_pending_ = false;
        ctx_settled_ = true;
        if (think_state_ == ThinkState::thinking) {
            const int closer = think_close_id_;
            if (closer >= 0 && static_cast<size_t>(closer) < vocab) {
                if (ctx_by_think_) ++think_closes_;
                else ++ctx_closes_;
                ctx_forced_index_ = emitted_;   // the index this token takes
                span_event_(ctx_by_think_ ? "think_budget" : "context_guard", "", "", true, ctx_budget_);
                loop_forced_closer_ = true;     // not the model's own draw
                log::info(ctx_by_think_ ? "think-budget" : "context-guard",
                          "the %s reached its budget (%d left); "
                          "the think-block's closer is forced as the next token",
                          ctx_by_think_ ? "thinking budget" : "context guard", ctx_budget_);
                { out = closer; return true; }
            }
            ++ctx_no_closer_;
            span_event_("context_guard", "", "", false, ctx_budget_);
            if (!ctx_warned_) {
                ctx_warned_ = true;
                log::warn("context-guard", "the context guard reached its budget, but this "
                          "vocabulary spells the closer as text; no token is forced");
            }
        }
    }
    return false;
}

int Sampler::topk_request_k() const {
    int k = effective_row().top_k;
    if (params_.answer_configured() && params_.answer_top_k && *params_.answer_top_k > k) k = *params_.answer_top_k;
    return k;
}

bool Sampler::topk_request_eligible() const {
    // penalties change the row before the top-k; a mask/force/grammar can too
    if (params_.repetition_penalty != 1.0f) return false;
    if (params_.think_eog_mask) return false;
    if (params_.loop_guard != LoopGuardMode::Off) return false;
    if (constraint_ != nullptr) return false;
    if (loop_nudge_cursor_ >= 0 || loop_slap_pending_ || ctx_pending_) return false;
    const EffectiveRow r = effective_row();
    if (r.presence_penalty != 0.0f || r.frequency_penalty != 0.0f) return false;
    if (r.top_k <= 0 || r.top_k > 1024) return false;
    if (params_.answer_configured() && params_.answer_top_k &&
        (*params_.answer_top_k <= 0 || *params_.answer_top_k > 1024)) return false;
    if (params_.answer_configured()) {
        // the answer row may switch mid-verify: its penalties must be clean too
        if (params_.answer_presence_penalty && *params_.answer_presence_penalty != 0.0f) return false;
        if (params_.answer_frequency_penalty && *params_.answer_frequency_penalty != 0.0f) return false;
    }
    return true;
}

int Sampler::sample_k(const float* vals, const int32_t* ids, size_t k, size_t vocab) {
    int forced = 0;
    if (forced_token_(vocab, forced)) return forced;
    int f = 0; (void) f;
    const EffectiveRow row = effective_row();
    if (row.temperature <= 0.0f || row.top_k == 1) {
        size_t best = 0;
        for (size_t i = 1; i < k; ++i) if (vals[i] > vals[best]) best = i;
        return ids[best];
    }
    // candidates are already sorted by value descending (the caller sorts the
    // device's k pairs just as the full-row collect_candidates does)
    const size_t want = row.top_k > 0 ? std::min((size_t) row.top_k, k) : k;
    const float temp = row.temperature > 0.0f ? row.temperature : 1.0f;
    const float max  = vals[0];
    double sum = 0.0;
    std::vector<double> probs(want);
    for (size_t i = 0; i < want; ++i) {
        probs[i] = std::exp((double)(vals[i] - max) / temp);
        sum += probs[i];
    }
    if (!std::isfinite(sum) || sum <= 0.0) return ids[0];
    for (double &p : probs) p /= sum;
    size_t min_p_cut = want;
    bool min_p_closed = false;
    if (row.min_p > 0.0f) {
        const float floor = max + std::log(row.min_p);
        min_p_cut = 1;
        while (min_p_cut < want && vals[min_p_cut] >= floor) ++min_p_cut;
        min_p_closed = min_p_cut < want;
    }
    (void) min_p_closed;
    size_t cutoff = want;
    if (row.top_p < 1.0f) {
        double acc = 0.0;
        cutoff = want;
        for (size_t i = 0; i < want; ++i) {
            acc += probs[i];
            if (acc >= (double) row.top_p) { cutoff = i + 1; break; }
        }
    }
    cutoff = std::min(cutoff, min_p_cut);
    double renorm = 0.0;
    for (size_t i = 0; i < cutoff; ++i) renorm += probs[i];
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng_) * renorm;
    for (size_t i = 0; i < cutoff; ++i) {
        r -= probs[i];
        if (r <= 0.0) return ids[i];
    }
    return ids[cutoff - 1];
}

int Sampler::sample(float* logits, size_t vocab) {
    if (vocab == 0) return 0;
    int forced = 0;
    if (forced_token_(vocab, forced)) return forced;
    return sample_rest(logits, vocab);
}

// Would the draw be the plain argmax of the row as the model gave it? Greedy row, no penalty, the loop
// guard's door shut, no grammar in force. (The think mask is decided per token in sample_hint.)
bool Sampler::hint_eligible() const {
    const EffectiveRow row = effective_row();
    if (!(row.temperature <= 0.0f || row.top_k == 1)) return false;
    if (params_.repetition_penalty != 1.0f || row.presence_penalty != 0.0f || row.frequency_penalty != 0.0f) return false;
    if (loop_door_open_ && think_state_ == ThinkState::thinking) return false;
    if (constraint_ != nullptr && think_state_ != ThinkState::thinking) return false;
    return true;
}

// sample() for a caller that holds the row's argmax (`best`, the first index of its largest logit) and not
// the row. taken: the returned token is what sample() would have returned on that row. Not taken: the
// caller fetches the row and calls sample_rest(). The masks only lower logits to -inf, so a `best` no mask
// kills is still the first largest of the masked row; with no penalty and a greedy row the draw is that
// index, and its door counters have nothing stored to count.
int Sampler::sample_hint(int best, size_t vocab, bool& taken) {
    taken = true;
    if (vocab == 0) return 0;
    int forced = 0;
    if (forced_token_(vocab, forced)) return forced;
    if (best < 0 || static_cast<size_t>(best) >= vocab || !hint_eligible()) {
        taken = false;
        return -1;
    }
    if (params_.think_eog_mask && think_state_ == ThinkState::thinking) {
        // mask_illegal_while_thinking's sets and its closer guard, asked for one id
        bool killed = false;
        auto kill = [&](const std::vector<int>& ids) {
            for (int id : ids) {
                if (closer_in_masked_set_(id)) {
                    note_closer_stripped_(id);
                    continue;
                }
                if (id == best) killed = true;
            }
        };
        if (!params_.ignore_eos) kill(params_.think_ids.eog);
        kill(params_.stop_token_ids);
        kill(params_.think_ids.open_ids);
        if (killed) {
            taken = false;
            return -1;
        }
    }
    door_masked_logits_.clear();       // as mask_door_while_thinking leaves them at every draw
    door_eog_masked_logits_.clear();
    return best;
}

// ARCINT_MASK_DEV: the masked device draw's eligibility and its id set. The device fold answers the
// first index of the largest unmasked logit (llava: the same id sample() would draw on the masked row),
// so the mask must be an id set the caller can hand to the fold and nothing else may move the row:
// a greedy row (temperature <= 0 or top_k 1), repetition 1.0, no presence/frequency penalty, no forced
// token pending, no grammar in force (a grammar's mask is a full-vocabulary pass the host owns, not
// an id set the fold can take), and at least one mask source active (the think mask in the block, or
// the loop-guard door open in the block). The id set is the same set mask_illegal_while_thinking and
// mask_door_while_thinking kill, closer guard included, so the fold's masked row is the row the draw
// reads. False: nothing to gain, the row path stays.
bool Sampler::device_mask_eligible() const {
    const EffectiveRow row = effective_row();
    if (!(row.temperature <= 0.0f || row.top_k == 1)) return false;
    if (params_.repetition_penalty != 1.0f || row.presence_penalty != 0.0f || row.frequency_penalty != 0.0f) return false;
    if (loop_nudge_cursor_ >= 0 || loop_slap_pending_ || ctx_pending_) return false;
    if (constraint_ != nullptr && think_state_ != ThinkState::thinking) return false;
    if (think_state_ != ThinkState::thinking) return false;
    return (params_.think_eog_mask) || (loop_door_open_ && !params_.loop_guard_door_ids.empty());
}

bool Sampler::device_mask_ids(std::vector<int>& out) const {
    out.clear();
    if (!device_mask_eligible()) return false;
    auto kill = [&](const std::vector<int>& ids) {
        for (int id : ids) {
            if (closer_in_masked_set_(id)) continue;   // the closer stays offered (review B3)
            out.push_back(id);
        }
    };
    if (params_.think_eog_mask) {
        if (!params_.ignore_eos) kill(params_.think_ids.eog);
        kill(params_.stop_token_ids);
        kill(params_.think_ids.open_ids);
    }
    if (loop_door_open_ && think_state_ == ThinkState::thinking) {
        for (int id : params_.loop_guard_door_ids) out.push_back(id);
        if (!params_.think_eog_mask && !params_.ignore_eos) kill(params_.think_ids.eog);
    }
    return true;
}

// sample() for a caller that holds the row's masked argmax (`best`): the masks already applied on the
// device, so the draw is that index when the row is greedy and nothing else (a penalty, a grammar, a
// forced token) is in its way. taken=false: read the row and call sample_rest(). The door's masked-id
// counters are not incremented on this path (their logits never reach the host).
int Sampler::sample_hint_masked(int best, size_t vocab, bool& taken) {
    taken = true;
    if (vocab == 0) return 0;
    int forced = 0;
    if (forced_token_(vocab, forced)) return forced;
    if (best < 0 || static_cast<size_t>(best) >= vocab || !device_mask_eligible()) {
        taken = false;
        return -1;
    }
    door_masked_logits_.clear();       // as the mask functions leave them at every draw
    door_eog_masked_logits_.clear();
    return best;
}

// sample() behind the forced tokens: the masks, the penalties, the draw, the grammar.
int Sampler::sample_rest(float* logits, size_t vocab) {
    if (vocab == 0) return 0;

    mask_illegal_while_thinking(logits, vocab);
    // loop-guard door: before the penalties and the draw, as the think mask
    // works. Inside sample(), so the verify walk sees it like any other mask: a
    // draft the door forbids is a mismatch and drops the rest of the drafts.
    mask_door_while_thinking(logits, vocab);
    apply_penalties(logits, vocab);

    const int tok = draw(logits, vocab);
    if (constraint_ == nullptr || think_state_ == ThinkState::thinking || constraint_->allows(tok)) return tok;
    // Grammar-based rejection sampling, as the reference's
    // common_sampler_sample: the drawn token does not fit, so mask the row
    // (after the think mask and the penalties, as the reference re-runs its
    // chain over the masked candidates) and draw again. A rejection costs one
    // full-vocabulary grammar pass; a token that fits costs one token's test.
    // Guarded like allows(): the constraint's own guard handles its engine
    // (broken_, counted, fail open), and this backstop handles a constraint
    // whose mask() throws anyway -- counted once, the constraint detached so
    // the rest of the request runs unconstrained, and the redraw draws from
    // the unmasked row, instead of the throw escaping sample() as a 500
    // mid-stream. The backend reads the count through its own pointer, so the
    // stats line still carries it.
    try {
        constraint_->mask(logits, vocab);
    } catch (const std::exception& e) {
        constraint_->note_desync(tok, e.what());
        constraint_ = nullptr;
        return draw(logits, vocab);
    }
    return draw(logits, vocab);
}

Sampler::EffectiveRow Sampler::effective_row() const {
    const bool answer = use_answer_row();
    EffectiveRow r;
    r.answer_row  = answer;
    r.temperature = answer && params_.answer_temperature ? *params_.answer_temperature : params_.temperature;
    r.top_p       = answer && params_.answer_top_p ? *params_.answer_top_p : params_.top_p;
    r.top_k       = answer && params_.answer_top_k ? *params_.answer_top_k : params_.top_k;
    r.min_p       = answer && params_.answer_min_p ? *params_.answer_min_p : params_.min_p;
    r.presence_penalty  = answer && params_.answer_presence_penalty
                              ? *params_.answer_presence_penalty : params_.presence_penalty;
    r.frequency_penalty = answer && params_.answer_frequency_penalty
                              ? *params_.answer_frequency_penalty : params_.frequency_penalty;
    return r;
}

int Sampler::draw_untruncated(const float* logits, size_t vocab, float temp) {
    // One pass for the row's max and min (the door floor), no allocation.
    float max_logit = logits[0];
    float min_logit = logits[0];
    for (size_t i = 1; i < vocab; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
        if (logits[i] < min_logit) min_logit = logits[i];
    }
    // One pass: per-token mass, float in the buffer, double sum accumulated.
    // No branches in the body so the compiler can vectorise it. The candidate
    // set is the whole row, so there is nothing to sort and no renorm pass:
    // the draw is r = u * sum and the walk consumes mass in id order.
    mass_.resize(vocab);
    double sum = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        const float e = std::exp((logits[i] - max_logit) / temp);
        mass_[i] = e;
        sum += static_cast<double>(e);
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
        // Every logit -inf (a wholly masked row): the draw is the argmax, the
        // same answer the empty-candidate path takes, with its counters.
        const int best = argmax(logits, vocab);
        count_door_masked_(logits[static_cast<size_t>(best)]);
        count_door_eog_masked_(logits[static_cast<size_t>(best)]);
        return best;
    }

    // The door counters take the floor of the candidate set; no truncation
    // means the whole row, so the floor is the smallest logit.
    if (!door_masked_logits_.empty()) count_door_masked_(min_logit);
    if (!door_eog_masked_logits_.empty()) count_door_eog_masked_(min_logit);

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double                                 r = dist(rng_) * sum;
    for (size_t i = 0; i < vocab; ++i) {
        if (skip_every_ != 0 && i % skip_every_ == 0) continue;   // test only
        r -= static_cast<double>(mass_[i]);
        if (r <= 0.0) return static_cast<int>(i);
    }
    // Rounding fallback: the token with the largest id that still carries
    // mass survives as the last candidate.
    for (size_t i = vocab; i-- > 0;) {
        if (mass_[i] > 0.0f) return static_cast<int>(i);
    }
    return static_cast<int>(argmax(logits, vocab));
}

int Sampler::draw(float* logits, size_t vocab) {
    // llava: one row per draw. The state cannot move inside sample(), so the
    // row decided here is the row this token is drawn with -- also in a verify
    // walk, where observe() advances the state before the next row's sample().
    const EffectiveRow row = effective_row();
    // Penalties can reorder the distribution, so greedy is decided after them.
    if (row.temperature <= 0.0f || row.top_k == 1) {
        const int best = argmax(logits, vocab);
        count_door_masked_(logits[static_cast<size_t>(best)]);
        count_door_eog_masked_(logits[static_cast<size_t>(best)]);
        return best;
    }

    // No truncation at all (top_k 0 / top_p >= 1.0 / min_p 0): the candidate
    // set is the whole row, so there is no partial or full sort to take.
    // Walk the row's float mass in id order. The distribution is the same
    // softmax as the old full sort; the walk's relative order may differ,
    // which is accepted.
    if (row.top_k <= 0 && row.top_p >= 1.0f && row.min_p <= 0.0f) {
        return draw_untruncated(logits, vocab, row.temperature > 0.0f ? row.temperature : 1.0f);
    }

    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool   probing = attempt == 0 && row.top_k <= 0 && probe_size_ < vocab;
        const size_t n       = collect_candidates(logits, vocab, attempt > 0, row.top_k);
        if (n == 0) {
            // No candidate at all (every logit -inf, e.g. a whole row masked):
            // the draw is the argmax, so the counters are spent against it like
            // the greedy path, not left stored for a later sample().
            const int best = argmax(logits, vocab);
            count_door_masked_(logits[static_cast<size_t>(best)]);
            count_door_eog_masked_(logits[static_cast<size_t>(best)]);
            return best;
        }

        const float temp = row.temperature > 0.0f ? row.temperature : 1.0f;
        const float max  = scratch_.front().first;

        double              sum = 0.0;
        std::vector<double> probs(scratch_.size());
        for (size_t i = 0; i < scratch_.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(scratch_[i].first - max) / temp);
            sum += probs[i];
        }
        // A probe holds part of the vocabulary: normalise over all of it, so
        // top_p measures the true mass and a short probe is noticed
        if (probing) {
            sum = 0.0;
            for (size_t i = 0; i < vocab; ++i) sum += std::exp(static_cast<double>(logits[i] - max) / temp);
        }
        for (double& p : probs) p /= sum;

        // min-p as llama.cpp applies it (src/llama-sampler.cpp,
        // llama_sampler_min_p_apply): keep the logits at or above
        // max + ln(min_p), i.e. p >= min_p * p_max before temperature. The
        // candidates are sorted, so it keeps a prefix; once a candidate falls
        // below the floor, so does the rest of the vocabulary, and the probe
        // needs no full sort.
        size_t min_p_cut    = probs.size();
        bool   min_p_closed = false;
        if (row.min_p > 0.0f) {
            const float floor = max + std::log(row.min_p);
            min_p_cut         = 1;
            while (min_p_cut < scratch_.size() && scratch_[min_p_cut].first >= floor) ++min_p_cut;
            min_p_closed = min_p_cut < scratch_.size();
        }

        // top-p over the already-sorted order. At least one candidate always
        // survives, so a tiny top_p degenerates to greedy rather than nothing.
        size_t cutoff = probs.size();
        bool   short_of_mass = false;
        if (row.top_p < 1.0f) {
            double acc = 0.0;
            cutoff     = probs.size();
            for (size_t i = 0; i < probs.size(); ++i) {
                acc += probs[i];
                if (acc >= static_cast<double>(row.top_p)) {
                    cutoff = i + 1;
                    break;
                }
            }
            // The probe held less mass than top_p asked for; only then is the
            // full sort actually needed.
            if (acc < static_cast<double>(row.top_p) && probing && !min_p_closed) short_of_mass = true;
        } else if (probing && scratch_.size() < vocab && !min_p_closed) {
            short_of_mass = true;
        }
        cutoff = std::min(cutoff, min_p_cut);

        if (short_of_mass) continue;   // the full set next pass (this token only)

        // loop-guard door counter: the candidate set this draw actually samples
        // from, now that the probe (if any) has settled to the full pass. That
        // is the kept prefix after BOTH truncations: top-k (collect_candidates
        // sized the set) and top-p/min-p (cutoff trims it). The floor is the
        // last surviving candidate, so an id below it was never a candidate --
        // at top_k 0 a top-p cutoff can exclude a finite masked logit, and
        // counting the whole row there is what 1.2.4 did in error.
        const float door_floor = scratch_[cutoff - 1].first;
        if (!door_masked_logits_.empty())
            count_door_masked_(door_floor);
        if (!door_eog_masked_logits_.empty())
            count_door_eog_masked_(door_floor);

        double renorm = 0.0;
        for (size_t i = 0; i < cutoff; ++i) renorm += probs[i];

        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double                                 r = dist(rng_) * renorm;
        for (size_t i = 0; i < cutoff; ++i) {
            r -= probs[i];
            if (r <= 0.0) return scratch_[i].second;
        }
        return scratch_[cutoff - 1].second;
    }
    return argmax(logits, vocab);
}

}  // namespace lgc
