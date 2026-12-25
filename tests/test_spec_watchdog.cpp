// The speculative watchdog rule (src/exec/spec_watchdog.h) on synthetic rounds:
// reproduces the B70 collapse false positive (a stochastic model-card request at
// temperature 1.0 with a near-flat row: 8 all-rejected rounds) and shows the fixed
// rule does not reset or switch drafting off there, while a greedy all-rejected
// run still does after 8 rounds / 24 proposed drafts.
#include "exec/spec_watchdog.h"
#include "harness.h"

using namespace lgc;

namespace {

// rounds all rejected at K=3: proposed 3 each, accepted 0
int feed(SpecWatchdog& wd, int rounds, bool stochastic) {
    int fired = 0;
    for (int i = 0; i < rounds; ++i)
        if (wd.observe(3, 0, stochastic)) ++fired;
    return fired;
}

}  // namespace

TEST(spec_watchdog_reproduces_the_stochastic_collapse_without_firing) {
    // before the fix the rule had one threshold for both regimes: 8 rounds / 24
    // proposed -> three episodes (24 rounds) switched drafting off for the rest of
    // the request. At a card temperature a near-flat target row gives p ~ 0.2 on
    // the draft's pick, so 8 all-rejected rounds are one normal streak.
    SpecWatchdog wd;
    CHECK(feed(wd, 8, true) == 0);            // one 8-round streak: no reset
    CHECK(!wd.drafting_off);
    CHECK(wd.resets == 0);
    CHECK(wd.zero_rounds == 8);               // counted, not acted on
    CHECK(feed(wd, 55, true) == 0);           // 63 rounds: still below the stochastic floor
    CHECK(!wd.drafting_off);
}

TEST(spec_watchdog_stochastic_collapse_fires_at_the_long_threshold) {
    SpecWatchdog wd;
    CHECK(feed(wd, 63, true) == 0);
    CHECK(wd.observe(3, 0, true) == true);    // 64 rounds, 192 proposed
    CHECK(wd.resets == 1 && !wd.drafting_off);
    CHECK(wd.last_rounds == 64 && wd.last_proposed == 192);
    CHECK(wd.zero_rounds == 0);               // the run restarts after the reset
    CHECK(feed(wd, 63, true) == 0);
    CHECK(wd.observe(3, 0, true) && wd.resets == 2 && !wd.fired_off);
    CHECK(feed(wd, 63, true) == 0);
    CHECK(wd.observe(3, 0, true) && wd.resets == 3 && wd.fired_off && wd.drafting_off);
}

TEST(spec_watchdog_greedy_run_still_fires_after_eight_rounds) {
    SpecWatchdog wd;
    CHECK(feed(wd, 7, false) == 0);
    CHECK(wd.observe(3, 0, false) == true);
    CHECK(wd.last_rounds == 8 && wd.last_proposed == 24 && wd.resets == 1);
    CHECK(!wd.drafting_off);
    CHECK(feed(wd, 8, false) == 1);
    CHECK(feed(wd, 8, false) == 1);
    CHECK(wd.resets == 3 && wd.fired_off && wd.drafting_off);
}

TEST(spec_watchdog_an_accepted_round_clears_the_streak) {
    SpecWatchdog wd;
    CHECK(feed(wd, 7, false) == 0);
    wd.observe(3, 1, false);                  // recovery: streak cleared
    CHECK(wd.zero_rounds == 0 && wd.zero_proposed == 0);
    CHECK(feed(wd, 7, false) == 0);           // need a full fresh run again
    CHECK(wd.observe(3, 0, false) == true);
}

TEST(spec_watchdog_no_drafts_do_not_count_as_a_rejection) {
    SpecWatchdog wd;
    // budget-capped rounds propose 0 drafts: accepted 0 is not a drafter miss
    CHECK(feed(wd, 0, false) == 0);
    for (int i = 0; i < 8; ++i) CHECK(!wd.observe(0, 0, false));
    CHECK(wd.zero_rounds == 0 && wd.zero_proposed == 0 && wd.resets == 0);
}

TEST(spec_watchdog_needs_both_rounds_and_proposed) {
    SpecWatchdog wd;
    // one proposed a round (a K=1 request): 8 rounds is only 8 proposed < 24
    int fired = 0;
    for (int i = 0; i < 8; ++i) fired += wd.observe(1, 0, false) ? 1 : 0;
    CHECK(fired == 0);
    for (int i = 0; i < 16; ++i) fired += wd.observe(1, 0, false) ? 1 : 0;
    CHECK(fired == 1 && wd.last_rounds == 24 && wd.last_proposed == 24);
}
