// The MTP draft-depth cutoff (--llama-mtp-depth-max), as the serving loop's
// round decides it: a slot drafts while the context it would hold is at or
// under the cutoff, and decodes one token a round past it. The reference is
// the fork's --spec-draft-depth-max (`code`,
// arc-b580/tools/server/server-context.cpp:447,3654-3657): drafting stops when
// `prompt.n_tokens() > N` and the draft-model hook is skipped for a batch
// beyond the cutoff; N 0 drafts always.
//
// The depth is the round's, not the request's: `pos0 + 1` -- the lane's slot
// tokens at the round's start plus the id_last that stands in the context
// next. Recomputing it every round is what lets a later, shorter request on
// the same slot draft again.
//
// The cutoff changes how many tokens a verify carries, never which token a row
// draws: the verify walk samples the target's own row and keeps a draft only
// when it equals the draw (src/exec/verify_walk.h), so with the same rows the
// greedy stream is the drafting arm's. Under sampling the texts may differ by
// design (operator, 2026-11-02: the answer's facts stay the bar).
#pragma once

#include <algorithm>
#include <cstddef>

namespace lgc {

// True while the slot may draft: depth at or under the cutoff, or cutoff 0
// (off, today's behaviour).
inline bool spec_drafting_at(size_t depth, int depth_max) {
    return depth_max <= 0 || depth <= static_cast<size_t>(depth_max);
}

// The round's draft width: the fixed ceiling clipped by the tokens that may
// still be emitted (the loop's plain-loop budget), then 0 past the cutoff. The
// cutoff off is byte-identical to the width computed before the flag existed.
inline int spec_width(int n_draft, int budget, int depth_max, size_t depth) {
    const int n_max = std::max(0, std::min(n_draft, budget - 1));
    return spec_drafting_at(depth, depth_max) ? n_max : 0;
}

// The plain loop's emit check (generate(), src/exec/backend_llama.cpp): the
// token sampled after the lane's `have` tokens is emitted while max_tokens is
// not reached and have + 1 < cap, else the request ends with Length. The
// emitted token is then decoded at position have, so with the context binding
// the last decode is at cap - 2 and the answer has cap - 1 - P tokens (P the
// prompt's).
inline bool plain_may_emit(int cap, size_t have, int max_tokens, int completion_tokens) {
    if (max_tokens >= 0 && completion_tokens >= max_tokens) return false;
    return static_cast<int>(have) + 1 < cap;
}

// The drafting loop's round head (generate_spec_lane). `have` is the lane's
// tokens before the round WITHOUT id_last, which the round's verify decodes at
// position have: one less than the plain loop's count at the same point of an
// answer (the prefill leaves the prompt's last token as the first id_last).
// The request ends with Length at have + 1 >= cap; otherwise the round may emit
// `budget` tokens, the plain loop's context and max_tokens checks in this
// count: a verify of 1 + n_max rows (n_max <= budget - 1, spec_width) ends at
// position have + budget - 1 <= cap - 3, and a round at budget 0 decodes
// id_last alone at cap - 2 -- the last emitted token, where the plain loop
// decodes it -- and draws a token it does not emit.
struct SpecRoundHead {
    bool length = false;   // the request ends with Length before this round
    int  budget = 0;       // the tokens this round may emit (walk_verify's budget)
};

inline SpecRoundHead spec_round_head(int cap, size_t have, int max_tokens, int completion_tokens) {
    SpecRoundHead h;
    if (static_cast<int>(have) + 1 >= cap) {
        h.length = true;
        return h;
    }
#if defined(ARCINT_SPEC_ROUND_RED) && ARCINT_SPEC_ROUND_RED == 1
    int budget = cap - static_cast<int>(have) - 1;   // the red case: one token more than the plain loop's check
#else
    int budget = cap - static_cast<int>(have) - 2;
#endif
    if (max_tokens >= 0) budget = std::min(budget, max_tokens - completion_tokens);
#if defined(ARCINT_SPEC_ROUND_RED) && ARCINT_SPEC_ROUND_RED == 2
    if (budget <= 0) {   // the red case: the request ends before the round that decodes the last emitted token
        h.length = true;
        return h;
    }
#endif
    h.budget = budget;
    return h;
}

}  // namespace lgc
