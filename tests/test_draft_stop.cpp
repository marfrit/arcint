// The MTP min-p stop rule (src/exec/draft_stop.h) on synthetic rows: the
// device form's exact softmax at the argmax against the host form's
// lmax - 16 cut, the strictness of the floor, and the block stop index.
//
// The red case: a probability exactly at the floor is NOT below it. A rule
// written with <= stops one draft early on every such row, and the
// {0.9, 0.5, 0.4} block at floor 0.5 pins the stop to index 2, not 1 -
// the case fails if the predicate is loosened, and the cut-vs-exact case
// fails if the two forms are taken to be identical.
#include "exec/draft_stop.h"
#include "harness.h"

#include <cmath>
#include <vector>

namespace {

float exact_softmax_at(const float* l, size_t n, float lmax) {
    // the reference, in double, no cut: what the device's ggml_soft_max
    // computes, up to float rounding in the graph
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(static_cast<double>(l[i]) - lmax);
    return static_cast<float>(1.0 / sum);
}

}  // namespace

TEST(draft_stop_top_index_takes_the_first_of_equal_maxima) {
    const float row[] = {1.0f, 3.0f, 3.0f, 2.0f};
    CHECK_EQ(draft_top_index(row, 4), 1);
    const float one[] = {5.0f};
    CHECK_EQ(draft_top_index(one, 1), 0);
    CHECK_EQ(draft_top_index(row, 0), -1);
}

TEST(draft_stop_exact_probability_is_the_full_softmax_at_the_argmax) {
    const float row[] = {1.0f, 3.0f, 3.0f, 2.0f};
    const float p = draft_top_prob_exact(row, 4, 3.0f);
    CHECK_NEAR(p, exact_softmax_at(row, 4, 3.0f), 1e-6f);
    // the two maxima split the mass: the pick is below 0.5
    CHECK(p < 0.5f);
    // a single logit is all the mass
    const float one[] = {5.0f};
    CHECK_NEAR(draft_top_prob_exact(one, 1, 5.0f), 1.0f, 1e-7f);
}

TEST(draft_stop_the_cut_form_is_within_the_bound_of_the_exact_one) {
    // every term inside the cut: the forms agree exactly
    const float row[] = {1.0f, 3.0f, 3.0f, 2.0f};
    CHECK_NEAR(draft_top_prob_cut(row, 4, 3.0f), draft_top_prob_exact(row, 4, 3.0f), 1e-7f);
    // a term below the cut: the cut form drops it and overstates the pick,
    // by at most (n - 1) * e^-16 (each omitted term is under e^-16 and the
    // kept sum is at least the maximum's 1)
    std::vector<float> many(100001, 0.0f);
    many.back() = 17.0f;   // lmax, last: the small terms accumulate before the 1.0, or float rounding swallows them
    const float cut   = draft_top_prob_cut(many.data(), many.size(), 17.0f);
    const float exact = draft_top_prob_exact(many.data(), many.size(), 17.0f);
    CHECK(cut > exact);
    const float bound = static_cast<float>(many.size() - 1) * std::exp(-16.0f);
    CHECK(cut - exact <= bound);
    CHECK(exact < 1.0f);
}

TEST(draft_stop_the_floor_is_strict) {
    // a probability equal to the floor is not below it; one ulp under is
    CHECK(!draft_below_floor(0.5f, 0.5f));
    CHECK(draft_below_floor(0.49999997f, 0.5f));
    CHECK(!draft_below_floor(0.50000006f, 0.5f));
    CHECK(!draft_below_floor(1.0f, 0.5f));
    CHECK(draft_below_floor(0.0f, 0.5f));
}

TEST(draft_stop_block_index_is_the_first_row_below) {
    const float probs[] = {0.9f, 0.5f, 0.4f, 0.1f};
    CHECK_EQ(draft_stop_index(probs, 4, 0.5f), 2);   // 0.5 is not below 0.5
    CHECK_EQ(draft_stop_index(probs, 4, 0.95f), 0);
    CHECK_EQ(draft_stop_index(probs, 4, 0.1f), -1);  // 0.1 is not below 0.1
    CHECK_EQ(draft_stop_index(probs, 4, 0.05f), -1);
    CHECK_EQ(draft_stop_index(probs, 4, 0.0f), -1);  // no floor
    CHECK_EQ(draft_stop_index(probs, 4, -1.0f), -1);
    CHECK_EQ(draft_stop_index(probs, 0, 0.5f), -1);
    CHECK_EQ(draft_stop_index(nullptr, 4, 0.5f), -1);
}

TEST(draft_stop_the_stop_follows_the_exact_form_at_the_boundary) {
    // a row whose exact probability is under the floor while the cut form
    // reads at or over it: the device rule stops, the host rule would not.
    // The device predicate is the exact one; the switch's CHECK compares
    // the predicate against the readback, never against the cut form.
    std::vector<float> many(100001, 0.0f);
    many.back() = 17.0f;
    const float exact = draft_top_prob_exact(many.data(), many.size(), 17.0f);
    const float cut   = draft_top_prob_cut(many.data(), many.size(), 17.0f);
    CHECK(cut >= 1.0f - 1e-6f);   // the cut form reads a certain pick
    CHECK(exact < 0.999f);        // the exact one does not
    CHECK(draft_below_floor(exact, 0.999f));
    CHECK(!draft_below_floor(cut, 0.999f));
}
