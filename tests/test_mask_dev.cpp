// The masked device argmax (ARCINT_MASK_DEV, llama.cpp 0612): src/exec/mask_dev.h's pure rule on
// synthetic rows and the sampler's masked-draw eligibility and id set.
//
// The rule the card folds: the first index of the largest unmasked logit, the serial loop's strict >
// (a tie keeps the lower index), skipping every index whose bit in mask_bits_for_ids's words is set;
// -1 when every index is masked or the words are short of the vocabulary (the caller reads the row).
// The sampler's side: the same id set mask_illegal_while_thinking and mask_door_while_thinking kill
// (closer guard included), and sample_hint_masked agreeing with sample() on the masked row.
//
// The red case: a rule that lets a masked id win (the skip dropped) picks the masked argmax and fails
// the masked-row cell; a rule with >= instead of > keeps the later tie and fails the tie cell.
#include "core/sampler.h"
#include "core/reasoning.h"
#include "exec/mask_dev.h"
#include "harness.h"

#include <vector>

using namespace lgc;

namespace {

SamplerParams greedy_params() {
    SamplerParams p;
    p.temperature        = 0.0f;
    p.top_k              = 0;
    p.top_p              = 1.0f;
    p.repetition_penalty = 1.0f;
    return p;
}

ThinkBlockIds table_ids() {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    ThinkBlockIds t;
    t.eog        = {0};
    t.open_ids   = {1};
    t.close_tags = {pairs[0].second};
    t.open_tags  = {pairs[0].first};
    return t;
}

SamplerParams masked_params(bool on) {
    SamplerParams p  = greedy_params();
    p.think_eog_mask = on;
    p.think_ids      = table_ids();
    return p;
}

}  // namespace

// ---------------------------------------------------------------- the pure rule

TEST(mask_dev_argmax_skips_the_masked_indices) {
    const float          row[] = {0.1f, 5.0f, 4.0f, 3.0f, 2.5f};   // id 1 is the argmax
    std::vector<uint32_t> b0 = mask_bits_for_ids({}, 5);
    CHECK_EQ(masked_argmax(row, 5, b0.data(), b0.size()), 1);
    std::vector<uint32_t> b1 = mask_bits_for_ids({1}, 5);
    CHECK_EQ(masked_argmax(row, 5, b1.data(), b1.size()), 2);   // the next unmasked
    std::vector<uint32_t> b2 = mask_bits_for_ids({1, 2}, 5);
    CHECK_EQ(masked_argmax(row, 5, b2.data(), b2.size()), 3);
    std::vector<uint32_t> b3 = mask_bits_for_ids({0, 1, 2, 3, 4}, 5);
    CHECK_EQ(masked_argmax(row, 5, b3.data(), b3.size()), -1);   // every index masked: the row is read
}

TEST(mask_dev_argmax_keeps_the_first_of_equal_unmasked_maxima) {
    const float          row[] = {1.0f, 3.0f, 3.0f, 2.0f};
    std::vector<uint32_t> b0 = mask_bits_for_ids({}, 4);
    CHECK_EQ(masked_argmax(row, 4, b0.data(), b0.size()), 1);   // the lower index of the tie
    std::vector<uint32_t> b1 = mask_bits_for_ids({1}, 4);
    CHECK_EQ(masked_argmax(row, 4, b1.data(), b1.size()), 2);   // the tie's other index, then
}

TEST(mask_dev_argmax_refuses_short_or_missing_words) {
    const float          row[] = {0.1f, 5.0f};
    std::vector<uint32_t> one = mask_bits_for_ids({}, 2);   // 2 ids -> 1 word, but ask for 1 of 2 words
    CHECK_EQ(masked_argmax(row, 2, one.data(), 1), 1);        // 1 word covers [0, 32): enough for 2 ids
    CHECK_EQ(masked_argmax(row, 35, one.data(), 1), -1);      // 35 ids need 2 words: short -> -1
    CHECK_EQ(masked_argmax(row, 2, nullptr, 0), -1);
    CHECK_EQ(masked_argmax(nullptr, 2, one.data(), one.size()), -1);
}

TEST(mask_dev_ids_outside_the_vocabulary_are_dropped) {
    std::vector<uint32_t> b = mask_bits_for_ids({-1, 99, 3}, 8);
    CHECK_EQ(b.size(), 1u);
    CHECK_EQ(b[0], 1u << 3);
}

// ---------------------------------------------------------------- the sampler's masked draw

TEST(mask_dev_sampler_fills_the_think_mask_ids) {
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(true);
    CHECK(s.device_mask_eligible());
    std::vector<int> ids;
    CHECK(s.device_mask_ids(ids));
    CHECK_EQ(ids, std::vector<int>({0, 1}));   // eog + opener, the mask_illegal_while_thinking sets
}

TEST(mask_dev_sampler_ids_follow_the_block_state) {
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(false);
    CHECK(!s.device_mask_eligible());   // block closed: no mask, the plain hint path covers it
    s.observe_think_text(think_tag_pairs(ChatDialect::Qwen)[0].first + "why");
    CHECK(s.device_mask_eligible());
}

TEST(mask_dev_sampler_declines_off_the_greedy_row_and_with_a_penalty) {
    SamplerParams p = masked_params(true);
    p.temperature   = 0.7f;
    Sampler s(p, 1);
    s.start_in_think_block(true);
    CHECK(!s.device_mask_eligible());   // a distribution draw: not the masked argmax

    SamplerParams q = masked_params(true);
    q.repetition_penalty = 1.2f;
    Sampler s2(q, 1);
    s2.start_in_think_block(true);
    CHECK(!s2.device_mask_eligible());   // a penalty moves the row
}

TEST(mask_dev_sampler_grammar_dormant_in_the_block_else_declines) {
    // a grammar's mask is a full-vocabulary pass the host owns, not an id set the fold can take. While the
    // think block is open the grammar is dormant (the sampler's rule: `think_state_ == thinking` skips it),
    // so the mask is the think mask alone and the device mask is taken; with the block closed the grammar is
    // in force and the row stays.
    struct Permissive : TokenConstraint {
        bool allows(int) override { return true; }
        void mask(float*, size_t) override {}
        void accept(int) override {}
    } c;
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(true);
    s.set_constraint(&c);
    CHECK(s.device_mask_eligible());   // the grammar is dormant in the block
    Sampler s2(greedy_params(), 2);
    s2.start_in_think_block(false);
    s2.set_constraint(&c);
    CHECK(!s2.device_mask_eligible());   // the grammar is in force: the row stays
}

TEST(mask_dev_sampler_takes_the_masked_argmax_where_sample_draws_it) {
    // eog is the argmax (0), the think mask kills it: the masked fold answers 3, and sample_hint_masked
    // returns 3 too - the id sample() draws on the masked row.
    std::vector<float> l = {5.0f, 4.0f, 1.0f, 3.0f};
    Sampler            s(masked_params(true), 1);
    s.start_in_think_block(true);
    std::vector<int> ids;
    CHECK(s.device_mask_ids(ids));
    std::vector<uint32_t> bits = mask_bits_for_ids(ids, l.size());
    const int             got  = masked_argmax(l.data(), l.size(), bits.data(), bits.size());
    CHECK_EQ(got, 3);
    bool taken = false;
    CHECK_EQ(s.sample_hint_masked(got, l.size(), taken), 3);
    CHECK(taken);
    std::vector<float> row = l;
    CHECK_EQ(s.sample(row.data(), row.size()), 3);   // the host draw of the same masked row
}

TEST(mask_dev_sampler_all_masked_returns_minus_one_and_reads_the_row) {
    // every id masked: the fold refuses (-1), the caller reads the row; sample()'s own all-masked
    // fallback is the argmax of the row (its documented behaviour)
    std::vector<float> l = {0.1f, 0.9f, 0.4f};
    std::vector<uint32_t> bits = mask_bits_for_ids({0, 1, 2}, 3);
    CHECK_EQ(masked_argmax(l.data(), l.size(), bits.data(), bits.size()), -1);
}
