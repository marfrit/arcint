// The speculative drafter watchdog (generate_spec_lane, src/exec/backend_llama.cpp):
// after a run of verifies that accepted none of their drafts the drafter is reset;
// after three such resets without recovery drafting is switched off for the rest of
// the request. Pure, so the rule is unit-tested without a model (tests/test_spec_watchdog.cpp).
//
// Two regimes, because the meaning of an all-rejected verify differs:
// - greedy target draw (temperature <= 0 or top_k == 1): the target takes the row's
//   argmax, the drafter's greedy draft is the same argmax of its lattice, so an
//   all-rejected run is evidence of a stale or misaligned drafter: 8 rounds and at
//   least 24 proposed drafts (24 = 8 x 3 at K=3), as before.
// - stochastic target draw (temperature > 0 and top_k != 1): the target samples from
//   a temperature-scaled top-k/top-p distribution while the drafter proposes its
//   lattice pick. Near-flat target rows make a single-draft miss likely (p of the
//   draft's argmax can be 0.1-0.3), so 8 all-rejected rounds in a row are a normal
//   streak at a card temperature (measured on the B70: zero runs of 8 rounds at
//   positions 940..947 and 2543..2550 of a 5,839-token model-card request, each
//   recovered on the next round with no drafter reset); switching drafting off on
//   that false positive costs the rest of the request its speculation. There the
//   run has to be a long one before it counts as a collapse: 64 rounds and at least
//   192 proposed drafts, where an independent miss of p = 0.2 is 0.8^64 ~ 2e-6.
#ifndef ARCINT_SPEC_WATCHDOG_H
#define ARCINT_SPEC_WATCHDOG_H

namespace lgc {

class SpecWatchdog {
public:
    static constexpr int kGreedyRounds     = 8;
    static constexpr int kGreedyProposed   = 24;
    static constexpr int kStochasticRounds = 64;
    static constexpr int kStochasticProposed = 192;
    static constexpr int kResetsToDisable  = 3;

    // One verify's outcome: proposed >= 0 drafts, `accepted` of them kept.
    // Returns true when a reset fires (the caller logs and calls spec_->reset).
    bool observe(int proposed, int accepted, bool stochastic) {
        fired_off = false;
        last_rounds = 0;
        last_proposed = 0;
        if (proposed > 0 && accepted == 0) {
            ++zero_rounds;
            zero_proposed += proposed;
        } else {
            zero_rounds = 0;
            zero_proposed = 0;
        }
        const int rounds   = stochastic ? kStochasticRounds   : kGreedyRounds;
        const int proposed_floor = stochastic ? kStochasticProposed : kGreedyProposed;
        if (zero_rounds < rounds || zero_proposed < proposed_floor) {
            return false;
        }
        last_rounds   = zero_rounds;
        last_proposed = zero_proposed;
        zero_rounds   = 0;
        zero_proposed = 0;
        ++resets;
        if (resets >= kResetsToDisable) {
            drafting_off = true;
            fired_off    = true;
        }
        return true;
    }

    bool     stochastic     = false; // last regime read, for diagnostics
    int      zero_rounds    = 0;
    int      zero_proposed  = 0;
    int      resets         = 0;
    bool     drafting_off   = false;
    bool     fired_off      = false; // the last observe() also switched drafting off
    int      last_rounds    = 0;     // the run length of the last fired reset
    int      last_proposed  = 0;
};

}  // namespace lgc

#endif  // ARCINT_SPEC_WATCHDOG_H
