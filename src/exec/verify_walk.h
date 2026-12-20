// The verify walk of speculative decoding (the libllama engine's --llama-mtp):
// one target decode has produced logits for [last, draft_0, .., draft_{n-1}];
// the sampler draws those rows in order, from the history it has itself
// accepted, and keeps a draft token while it draws that same token. Every
// sample() is the one the plain loop would make at that point, so the
// emitted tokens are distributed as the plain loop's. Pure: no context, no
// lock, so the walk is testable on synthetic logits (tests/test_verify_walk.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/sampler.h"
#include "exec/backend.h"

namespace lgc {

struct VerifyWalk {
    int          accepted = 0;     // draft tokens kept
    int          emitted  = 0;     // tokens handed to `emit`
    int          last     = -1;    // the last token drawn (the next step's first, unless done)
    bool         done     = false;
    FinishReason reason   = FinishReason::Stop;
};

// rows: n_rows x vocab logits (sample() may rewrite them); draft: the
// n_rows - 1 drafted tokens; budget: how many tokens may still be emitted
// (max_tokens and the context, as the plain loop checks them); emit hands a
// token on, writes the text it decoded the token to into `piece` (left empty
// by a caller without text), and says whether to go on. The walk then makes
// the token's one observation, observe(token, piece), as the plain loop does
// after its own emit: emit must not feed the sampler itself, or the history
// and the think tracker (the loop guard's door budget, its k-gram window, the
// context guard) count the token twice.
inline VerifyWalk walk_verify(float* rows, size_t n_rows, size_t vocab, const std::vector<int>& draft,
                              Sampler& sampler, int budget, const std::function<bool(int)>& is_stop,
                              const std::function<Control(int, std::string&)>& emit) {
    VerifyWalk w;
    for (size_t i = 0; i < n_rows; ++i) {
        const int tok = sampler.sample(rows + i * vocab, vocab);
        w.last        = tok;
        if (is_stop(tok)) {
            w.done = true;
            break;
        }
        if (w.emitted >= budget) {
            w.done   = true;
            w.reason = FinishReason::Length;
            break;
        }
        std::string   piece;
        const Control ctl = emit(tok, piece);
        ++w.emitted;
        sampler.observe(tok, piece);
        // loop-guard: a forced token (nudge or slap) returns from sample() and
        // is emitted/observed like any drawn token. When it differs from the
        // draft at this position the `tok == draft[i]` check below fails and
        // the walk breaks, which is the rule that drops the remaining drafts at
        // the boundary -- the KV is rolled back to what was emitted and the
        // in-flight drafts past it are never accepted. A forced token that
        // happens to equal the draft is simply accepted as that draft.
        // The door rung needs no boundary of its own: its mask is applied in
        // sample() to the row before the draw, so a draft token the mask forbids
        // is simply not the drawn token, and the same `tok == draft[i]` mismatch
        // drops the rest of the drafts. A legal single newline drafted ahead of
        // the block's closer is unaffected.
        if (sampler.loop_abort()) {
            w.done   = true;
            w.reason = FinishReason::Loop;
            break;
        }
        if (ctl != Control::Continue) {
            w.done   = true;
            w.reason = ctl == Control::Cancel ? FinishReason::Abort : FinishReason::Stop;
            break;
        }
        if (i < draft.size() && tok == draft[i]) {
            ++w.accepted;
            continue;
        }
        break;
    }
    return w;
}

// The drafting loop's round tail (generate_spec_lane): id_last and the drafts
// the walk accepted join the lane's tokens (the KV is then cut to them); the
// walk's last draw becomes the next round's id_last and stands in no lane
// token until a round decodes it. So the lane's tokens are the prompt and the
// emitted tokens at every round's end, as the plain loop's are.
inline void spec_round_commit(std::vector<int>& have, int& id_last, const std::vector<int>& draft,
                              const VerifyWalk& w) {
    have.push_back(id_last);
    have.insert(have.end(), draft.begin(), draft.begin() + w.accepted);
    id_last = w.last;
}


// The same walk over the k candidate pairs of every row (verified top-k logits on the
// device): row i's draw is Sampler::sample_k on its k pairs; every emitted token is
// the target's own draw, so an accepted draft is still the target's token.
inline VerifyWalk walk_verify_k(const float* vals, const int32_t* ids, size_t n_rows, size_t k, size_t vocab,
                                const std::vector<int>& draft, Sampler& sampler, int budget,
                                const std::function<bool(int)>& is_stop,
                                const std::function<Control(int, std::string&)>& emit) {
    VerifyWalk w;
    for (size_t i = 0; i < n_rows; ++i) {
        const int tok = sampler.sample_k(vals + i * k, ids + i * k, k, vocab);
        w.last        = tok;
        if (is_stop(tok)) { w.done = true; break; }
        if (w.emitted >= budget) { w.done = true; w.reason = FinishReason::Length; break; }
        std::string   piece;
        const Control ctl = emit(tok, piece);
        ++w.emitted;
        sampler.observe(tok, piece);
        if (sampler.loop_abort()) { w.done = true; w.reason = FinishReason::Loop; break; }
        if (ctl != Control::Continue) {
            w.done = true; w.reason = ctl == Control::Cancel ? FinishReason::Abort : FinishReason::Stop;
            break;
        }
        if (i < draft.size() && tok == draft[i]) { ++w.accepted; continue; }
        break;
    }
    return w;
}

}  // namespace lgc
