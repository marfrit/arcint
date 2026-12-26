// The MTP draft head's min-p stop rule, in host form.
//
// The chain stops at the first draft whose top-1 probability is below the
// floor (Strata's spec-min-p): one below stays out, and what follows it is
// not drafted. Two shapes of the rule live here:
//
//   * the device form, which ARCINT_MTP_MIN_P_DEV puts in the head's graph:
//     prob_ = ggml_get_rows(ggml_soft_max(flat), ggml_argmax(flat)) is the
//     exact softmax at the argmax (no cut), and below_ = ggml_relu(floor - prob_)
//     is the predicate (this ggml has no comparison op; relu(0) = 0 keeps the
//     strictness). draft_top_prob_exact and draft_below_floor model it.
//   * the host form, the head's fallback: DraftHead::top_prob sums only the
//     terms above lmax - 16 (each omitted term is under e^-16, so the host
//     probability is within (n - 1) * e^-16 of the exact one, and the two
//     rules can disagree only in that band around the floor); the cut form
//     is modelled here as draft_top_prob_cut so the cell can price the band.
//
// The chain applies the predicate per draft step: each draft's head input
// comes from the MTP decode of the previous draft, so the picks cannot be
// batched into one copy a block. draft_stop_index is the block form of the
// same predicate - the first row below the floor, -1 when none is - for
// callers that already hold a block's probabilities (the trace, the cells).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cmath>

// the first index of the row's maximum, std::max_element's rule: a later
// equal value is not greater. n == 0 is refused (-1)
inline int draft_top_index(const float* l, size_t n) {
    if (n == 0) return -1;
    return static_cast<int>(std::max_element(l, l + n) - l);
}

// the device form's probability: 1 / sum(exp(l_i - lmax)) over every term,
// the softmax at the maximum. lmax is the row's maximum (draft_top_index).
inline float draft_top_prob_exact(const float* l, size_t n, float lmax) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += std::exp(l[i] - lmax);
    return 1.0f / sum;
}

// the host form's probability, DraftHead::top_prob: terms below lmax - 16
// (under 1.2e-7 each) are left out. Kept here only so the cell can bound
// the two forms against each other; the head's own path is unchanged.
inline float draft_top_prob_cut(const float* l, size_t n, float lmax) {
    const float cut = lmax - 16.0f;
    float       sum = 0.0f;
    for (size_t i = 0; i < n; ++i)
        if (l[i] > cut) sum += std::exp(l[i] - lmax);
    return 1.0f / sum;
}

// the stop predicate, strict: a probability equal to the floor is not
// below it. min_p <= 0 is no floor (the caller does not compute a
// probability at all then, so this is never asked).
inline bool draft_below_floor(float prob, float min_p) { return prob < min_p; }

// the first row of the block whose probability is below the floor, -1
// when none is (or when there is no floor). The chain's per-step predicate
// applied to a block's probabilities in order.
inline int draft_stop_index(const float* probs, int n, float min_p) {
    if (min_p <= 0.0f || probs == nullptr) return -1;
    for (int i = 0; i < n; ++i)
        if (draft_below_floor(probs[i], min_p)) return i;
    return -1;
}
