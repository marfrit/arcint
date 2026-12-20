#include "core/reasoning.h"
#include "core/sampler.h"
#include "harness.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

using namespace lgc;

namespace {

SamplerParams greedy_params() {
    SamplerParams p;
    p.temperature = 0.0f;
    p.top_k       = 0;
    p.top_p       = 1.0f;
    p.repetition_penalty = 1.0f;
    return p;
}

SamplerParams sampling_params(float temp, int top_k, float top_p) {
    SamplerParams p;
    p.temperature        = temp;
    p.top_k              = top_k;
    p.top_p              = top_p;
    p.repetition_penalty = 1.0f;
    return p;
}

std::vector<float> logits(std::vector<float> v) { return v; }

}  // namespace

TEST(sampler_greedy_is_argmax) {
    auto    l = logits({0.1f, 0.9f, 0.4f, -2.0f});
    Sampler s(greedy_params(), 1);
    CHECK_EQ(s.sample(l.data(), l.size()), 1);
    CHECK_EQ(Sampler::argmax(l.data(), l.size()), 1);
}

// The greedy device path (ARCINT_GREEDY_DEVICE): a caller that holds only the row's argmax draws the row's own
// token while the draw would be the plain argmax, and reads the row (sample_rest) when something is in its way.
TEST(sampler_hint_takes_the_plain_argmax) {
    std::vector<float> l = logits({0.1f, 0.9f, 0.4f, -2.0f});
    Sampler            s(greedy_params(), 1);
    const int          best = Sampler::argmax(l.data(), l.size());
    CHECK(s.hint_eligible());
    bool taken = false;
    CHECK_EQ(s.sample_hint(best, l.size(), taken), best);
    CHECK(taken);
    std::vector<float> r = l;   // the row as the card gave it
    CHECK_EQ(s.sample(r.data(), r.size()), best);
}

TEST(sampler_hint_declines_with_a_penalty_in_force) {
    SamplerParams p      = greedy_params();
    p.repetition_penalty = 1.2f;   // a penalty: the draw is not the plain argmax of the row
    Sampler            s(p, 1);
    std::vector<float> l = logits({0.1f, 0.9f, 0.4f});
    CHECK(!s.hint_eligible());
    bool taken = true;
    CHECK_EQ(s.sample_hint(1, l.size(), taken), -1);
    CHECK(!taken);
    std::vector<float> r = l;
    CHECK_EQ(s.sample(r.data(), r.size()), 1);
}

// The argmax's answer (ARCINT_ARGMAX_SIMD: the AVX2 form against the scalar loop, both the first index of the
// row's maximum): a later equal value is not greater, and 65 and 300 values cross the eight-at-a-time path.
TEST(sampler_argmax_is_the_first_largest) {
    for (size_t n : {2, 7, 64, 65, 300}) {
        std::vector<float> l(n);
        for (size_t i = 0; i < n; ++i) {
            l[i] = static_cast<float>((i * 37) % 97) / 97.0f;
        }
        l[n / 2] = 5.0f;
        if (n > 2) l[n - 1] = 5.0f;   // a tie with a later index: the first one wins
        size_t got = 0;
        float  top = l[0];
        for (size_t i = 1; i < n; ++i) {
            if (l[i] > top) {
                top = l[i];
                got = i;
            }
        }
        CHECK_EQ(Sampler::argmax(l.data(), n), static_cast<int>(got));
    }
}

TEST(sampler_top_k_one_is_greedy_too) {
    // top_k 1 collapses the distribution exactly as temperature 0 does; both
    // must take the same path or "greedy" means two things.
    auto l = logits({0.1f, 0.9f, 0.4f});
    SamplerParams p = sampling_params(1.0f, 1, 1.0f);
    Sampler s(p, 12345);
    CHECK(p.greedy());
    CHECK_EQ(s.sample(l.data(), l.size()), 1);
}

TEST(sampler_is_reproducible_for_a_seed) {
    auto draw = [](uint64_t seed) {
        Sampler          s(sampling_params(1.0f, 0, 1.0f), seed);
        std::vector<int> out;
        for (int i = 0; i < 24; ++i) {
            auto l = logits({1.0f, 1.05f, 0.95f, 1.02f, 0.9f});
            out.push_back(s.sample(l.data(), l.size()));
        }
        return out;
    };
    CHECK_EQ(draw(42), draw(42));
    CHECK(draw(42) != draw(43));
}

TEST(sampler_respects_top_k) {
    // Only ids 0 and 1 may ever come out, however long we draw.
    Sampler s(sampling_params(2.0f, 2, 1.0f), 7);
    for (int i = 0; i < 200; ++i) {
        auto      l  = logits({5.0f, 4.9f, 1.0f, 0.5f, 0.1f});
        const int id = s.sample(l.data(), l.size());
        CHECK(id == 0 || id == 1);
    }
}

TEST(sampler_respects_top_p) {
    // One token holds essentially all the mass; a modest top_p must keep only it.
    Sampler s(sampling_params(1.0f, 0, 0.5f), 3);
    for (int i = 0; i < 100; ++i) {
        auto l = logits({12.0f, 0.0f, -1.0f, -2.0f});
        CHECK_EQ(s.sample(l.data(), l.size()), 0);
    }
}

TEST(sampler_never_returns_nothing_for_a_tiny_top_p) {
    // top_p 0 must degenerate to greedy, not to an empty candidate set.
    Sampler s(sampling_params(1.0f, 0, 0.0001f), 5);
    auto    l = logits({0.5f, 2.0f, 0.1f});
    CHECK_EQ(s.sample(l.data(), l.size()), 1);
}

TEST(sampler_temperature_widens_the_distribution) {
    auto spread = [](float temp) {
        Sampler       s(sampling_params(temp, 0, 1.0f), 99);
        std::map<int, int> seen;
        for (int i = 0; i < 400; ++i) {
            auto l = logits({2.0f, 1.0f, 0.0f, -1.0f});
            ++seen[s.sample(l.data(), l.size())];
        }
        return seen.size();
    };
    CHECK(spread(2.0f) >= spread(0.2f));
}

TEST(sampler_repetition_penalty_pushes_seen_tokens_down) {
    SamplerParams p = greedy_params();
    p.repetition_penalty = 4.0f;

    // Without history, id 1 wins. With id 1 in history it must lose.
    auto    fresh = logits({1.0f, 2.0f, 1.5f});
    Sampler a(p, 1);
    CHECK_EQ(a.sample(fresh.data(), fresh.size()), 1);

    auto    penalised = logits({1.0f, 2.0f, 1.5f});
    Sampler b(p, 1);
    b.set_prompt({1, 1, 1});
    CHECK_EQ(b.sample(penalised.data(), penalised.size()), 2);
}

TEST(sampler_penalties_apply_before_greedy_is_decided) {
    // A greedy request with a penalty must still feel the penalty; deciding
    // greedy first would skip it entirely.
    SamplerParams p    = greedy_params();
    p.presence_penalty = 5.0f;

    auto    l = logits({1.0f, 2.0f});
    Sampler s(p, 1);
    s.observe(1);
    CHECK_EQ(s.sample(l.data(), l.size()), 0);
}

TEST(sampler_frequency_penalty_scales_with_count) {
    SamplerParams p     = greedy_params();
    p.frequency_penalty = 0.4f;

    auto    once = logits({1.0f, 1.5f});
    Sampler a(p, 1);
    a.observe(1);
    CHECK_EQ(a.sample(once.data(), once.size()), 1);  // 1.5 - 0.4 = 1.1 still wins

    auto    twice = logits({1.0f, 1.5f});
    Sampler b(p, 1);
    b.observe(1);
    b.observe(1);
    CHECK_EQ(b.sample(twice.data(), twice.size()), 0);  // 1.5 - 0.8 = 0.7 loses
}

TEST(sampler_ignores_out_of_range_history_ids) {
    SamplerParams p = greedy_params();
    p.repetition_penalty = 2.0f;

    auto    l = logits({1.0f, 2.0f});
    Sampler s(p, 1);
    s.set_prompt({-1, 999999});
    CHECK_EQ(s.sample(l.data(), l.size()), 1);
}


// --------------------------------------------------------------------------
// Penalty scope. repetition_penalty spans prompt + output; presence and
// frequency are generated-only, as OpenAI and vLLM define them.

TEST(sampler_presence_penalty_ignores_the_prompt) {
    SamplerParams p    = greedy_params();
    p.presence_penalty = 5.0f;

    // Token 1 appears only in the prompt: presence must not touch it.
    auto    l = logits({1.0f, 2.0f});
    Sampler s(p, 1);
    s.set_prompt({1, 1, 1});
    CHECK_EQ(s.sample(l.data(), l.size()), 1);

    // Once generated, it is penalised.
    auto    l2 = logits({1.0f, 2.0f});
    Sampler t(p, 1);
    t.set_prompt({1, 1, 1});
    t.observe(1);
    CHECK_EQ(t.sample(l2.data(), l2.size()), 0);
}

TEST(sampler_frequency_penalty_ignores_the_prompt) {
    SamplerParams p     = greedy_params();
    p.frequency_penalty = 0.4f;

    auto    l = logits({1.0f, 1.5f});
    Sampler s(p, 1);
    s.set_prompt(std::vector<int>(50, 1));  // 50 prompt occurrences
    CHECK_EQ(s.sample(l.data(), l.size()), 1);  // untouched: 1.5 still wins
}

TEST(sampler_repetition_penalty_does_count_the_prompt) {
    SamplerParams p      = greedy_params();
    p.repetition_penalty = 4.0f;

    auto    l = logits({1.0f, 2.0f, 1.5f});
    Sampler s(p, 1);
    s.set_prompt({1});
    CHECK_EQ(s.sample(l.data(), l.size()), 2);
}

TEST(sampler_history_is_incremental_not_rebuilt) {
    // Behavioural check that observe() accumulates: three observations must
    // penalise like three, not like one.
    SamplerParams p     = greedy_params();
    p.frequency_penalty = 0.3f;

    auto    l = logits({1.0f, 1.8f});
    Sampler s(p, 1);
    s.observe(1);
    s.observe(1);
    s.observe(1);                                  // 1.8 - 0.9 = 0.9
    CHECK_EQ(s.sample(l.data(), l.size()), 0);
}

TEST(sampler_large_vocabulary_top_p_still_finds_the_mass) {
    // The candidate probe must not silently truncate the distribution: with a
    // flat 8k vocabulary, top_p 0.95 needs far more than the probe's head.
    SamplerParams p = sampling_params(1.0f, 0, 0.95f);
    Sampler       s(p, 5);

    std::vector<float> flat(8000, 1.0f);
    const int          id = s.sample(flat.data(), flat.size());
    CHECK(id >= 0);
    CHECK(id < 8000);
}

TEST(sampler_respects_min_p) {
    // llama.cpp's min-p: keep p >= min_p * p_max on the logits before
    // temperature. Logits 0, -1, -3, -8: ratios to the top 1, 0.37, 0.05,
    // 0.0003. min_p 0.1 keeps tokens 0 and 1 only, whatever the temperature.
    auto           l = logits({0.0f, -1.0f, -3.0f, -8.0f});
    std::map<int, int> seen;
    SamplerParams  p = sampling_params(2.0f, 0, 1.0f);
    p.min_p          = 0.1f;
    Sampler        s(p, 7);
    for (int i = 0; i < 400; ++i) {
        auto c = l;
        ++seen[s.sample(c.data(), c.size())];
    }
    CHECK(seen.count(0) && seen.count(1));
    CHECK(!seen.count(2) && !seen.count(3));
}

TEST(sampler_min_p_over_a_large_vocabulary_without_top_k) {
    // top_k 0 samples from a probe of the largest logits; min-p closes the
    // set inside the probe, so tokens far down the vocabulary never appear
    std::vector<float> l(200000, -20.0f);
    l[5] = 0.0f;
    l[9] = -0.5f;
    SamplerParams p = sampling_params(1.5f, 0, 1.0f);
    p.min_p         = 0.05f;
    Sampler s(p, 3);
    for (int i = 0; i < 200; ++i) {
        auto c = l;
        const int t = s.sample(c.data(), c.size());
        CHECK(t == 5 || t == 9);
    }
}

TEST(sampler_top_p_on_the_probe_uses_the_whole_vocabulary) {
    // top_k 0 takes a probe of the largest logits. 4000 equal logits: the
    // probe holds about half the mass, so top_p 0.9 needs tokens beyond it.
    // Normalised within the probe alone, the nucleus would stop inside it.
    std::vector<float> l(4000, 0.0f);
    SamplerParams p = sampling_params(1.0f, 0, 0.9f);
    Sampler s(p, 5);
    int beyond = 0;
    for (int i = 0; i < 400; ++i) {
        auto c = l;
        if (s.sample(c.data(), c.size()) >= 2048) ++beyond;
    }
    CHECK(beyond > 100);
}

TEST(sampler_min_p_with_top_p) {
    // both cuts keep a prefix of the sorted order: the result is the shorter
    // one. Logits 0, -0.1, -0.2, -5: min_p 0.5 keeps three, top_p 0.5 keeps
    // the first two (each about a third of the mass)
    auto           l = logits({0.0f, -0.1f, -0.2f, -5.0f});
    std::map<int, int> seen;
    SamplerParams  p = sampling_params(1.0f, 0, 0.5f);
    p.min_p          = 0.5f;
    Sampler        s(p, 9);
    for (int i = 0; i < 400; ++i) {
        auto c = l;
        ++seen[s.sample(c.data(), c.size())];
    }
    CHECK(seen.count(0) && seen.count(1));
    CHECK(!seen.count(2) && !seen.count(3));
}

// ---------------------------------------------------------------------------
// clean-turns: the think-block mask. Tag strings are assembled from parts here
// The mask's own cases are appended below; they take the tag strings from
// think_tag_pairs(), the same table split_reasoning() reads. Nothing in this
// file writes a tag out.

namespace {

// The mask's ids for a test: stand-in ids for the two specials, and the tags
// exactly as the reasoning table spells them.
ThinkBlockIds table_ids() {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    ThinkBlockIds t;
    t.eog        = {0};      // stands in for the turn-ending id
    t.open_ids   = {1};      // stands in for the block's opener id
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

// The end-of-generation token is the argmax; the next best is id 3.
std::vector<float> eog_first() { return logits({5.0f, 4.0f, 1.0f, 3.0f}); }

}  // namespace

TEST(sampler_mask_off_keeps_the_end_of_generation_token) {
    // The red case: without the mask the turn ends inside the think block.
    auto    l = eog_first();
    Sampler s(masked_params(false), 1);
    s.start_in_think_block(true);
    CHECK_EQ(s.sample(l.data(), l.size()), 0);
}

TEST(sampler_mask_on_blocks_the_end_of_generation_token_while_open) {
    auto    l = eog_first();
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(true);
    CHECK_EQ(s.sample(l.data(), l.size()), 3);
}

TEST(sampler_mask_on_blocks_a_second_opener_while_open) {
    // A reopened block is the same defect one step later: while the block is
    // open the opener id is not a legal next token either.
    auto    l = logits({1.0f, 5.0f, 0.5f, 3.0f});
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(true);
    CHECK_EQ(s.sample(l.data(), l.size()), 3);
}

TEST(sampler_mask_clears_once_the_closer_has_been_emitted) {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    Sampler     s(masked_params(true), 1);
    s.start_in_think_block(true);
    s.observe_think_text("some reasoning");
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);            // still blocked
    s.observe_think_text(pairs[0].second);
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);            // the turn may end
}

TEST(sampler_mask_engages_when_the_model_opens_the_block_itself) {
    // The template did not open it; the model's own opener, at the lead of the
    // generation, engages the mask.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    Sampler     s(masked_params(true), 1);
    s.start_in_think_block(false);
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);            // not open: allowed
    s.observe_think_text(pairs[0].first + "why");
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);            // open from here
}

TEST(sampler_mask_ignores_an_opener_that_is_not_at_the_lead) {
    // Mirrors split_reasoning: only an opener at the very start opens a block.
    // An answer that quotes a tag later must still be able to end normally.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    Sampler     s(masked_params(true), 1);
    s.start_in_think_block(false);
    s.observe_think_text("the template writes " + pairs[0].first + " first");
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

TEST(sampler_mask_off_is_the_old_behaviour_even_with_the_ids_set) {
    auto    l = eog_first();
    Sampler s(masked_params(false), 1);
    s.start_in_think_block(true);
    s.observe_think_text(think_tag_pairs(ChatDialect::Qwen)[0].first);
    CHECK_EQ(s.sample(l.data(), l.size()), 0);
}

TEST(sampler_mask_leaves_every_other_token_alone) {
    // The mask names two ids. Nothing else in the row moves, so a normal
    // answer is sampled exactly as it was before. (sample() rewrites its row:
    // each call gets a copy, as every decode loop does.)
    const std::vector<float> row = logits({5.0f, 4.0f, 2.5f, 3.0f});

    auto    a = row;
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(true);
    CHECK_EQ(s.sample(a.data(), a.size()), 3);
    size_t changed = 0;
    for (size_t i = 0; i < row.size(); ++i)
        if (a[i] != row[i]) ++changed;
    CHECK_EQ(static_cast<int>(changed), 2);   // the turn-ender and the opener

    auto    b = row;
    Sampler s2(masked_params(false), 1);
    s2.start_in_think_block(true);
    CHECK_EQ(s2.sample(b.data(), b.size()), 0);
    CHECK(b == row);                          // off: the row is not touched
}

TEST(sampler_mask_covers_the_client_stop_ids_too) {
    // Review B2: the decode loop's stop check ends the turn on the
    // vocabulary's EOG ids plus the client's stop ids; the mask must cover
    // exactly that set while the block is open, not only the EOG list. A stop
    // id the check honours that the mask left unmasked would end the turn
    // with no answer, the same defect the mask exists to close.
    SamplerParams p = masked_params(true);    // think_ids.eog = {0}, open_ids = {1}
    p.stop_token_ids = {3};                   // a client stop id, the argmax below

    auto    l = logits({3.5f, 3.4f, 1.0f, 4.5f});   // the stop id is the argmax
    Sampler s(p, 1);
    s.start_in_think_block(true);
    CHECK_EQ(s.sample(l.data(), l.size()), 2);  // 0, 1 and 3 are held back; id 2 wins

    // and once the block has closed the stop id is offered again: the mask
    // holds it back only while the block is open, exactly as the stop check
    // ends the turn only when it comes.
    s.observe_think_text(think_tag_pairs(ChatDialect::Qwen)[0].second);
    auto l2 = logits({3.5f, 3.4f, 1.0f, 4.5f});
    CHECK_EQ(s.sample(l2.data(), l2.size()), 3);
}

TEST(sampler_mask_honours_ignore_eos_like_the_stop_check) {
    // Review B2, the other half: the stop check's EOG half is gated on
    // ignore_eos, so the mask's must be too. With the flag set the EOG id is
    // ordinary content for this request and the mask leaves it, while the
    // client's stop ids are still held back.
    SamplerParams p = masked_params(true);
    p.stop_token_ids = {3};
    p.ignore_eos     = true;

    auto    l = logits({5.0f, 4.0f, 1.0f, 0.5f});
    Sampler s(p, 1);
    s.start_in_think_block(true);
    CHECK_EQ(s.sample(l.data(), l.size()), 0);  // the EOG id is offered: the check would not end on it

    auto l2 = logits({0.5f, 4.0f, 1.0f, 5.0f});
    CHECK_EQ(s.sample(l2.data(), l2.size()), 2);  // the stop id is still held back (opener 1 too)
}

TEST(sampler_mask_notices_a_closer_split_across_pieces) {
    // Cut from the table's own string, never written out here: a closer that
    // straddles two emitted pieces still clears the mask.
    const std::string closer = think_tag_pairs(ChatDialect::Qwen)[0].second;
    const size_t      cut    = closer.size() / 2;
    Sampler           s(masked_params(true), 1);
    s.start_in_think_block(true);
    s.observe_think_text(closer.substr(0, cut));
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);            // not closed yet
    s.observe_think_text(closer.substr(cut));
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

TEST(sampler_mask_notices_a_closer_inside_one_long_piece) {
    // The tail kept for the straddle is never shorter than the piece just
    // appended: a closer that lands wholly inside a long piece is still seen.
    const std::string closer = think_tag_pairs(ChatDialect::Qwen)[0].second;
    Sampler           s(masked_params(true), 1);
    s.start_in_think_block(true);
    s.observe_think_text(std::string(closer.size() * 3, 'x') + closer + std::string(closer.size() * 3, 'y'));
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

TEST(sampler_mask_engages_on_an_opener_split_across_pieces) {
    // Cut from the table's own string. The N1 rule: the first half only looms
    // -- it could still grow into an opener, so the state stays undecided and
    // the mask does not engage yet (engaging on a partial match is what
    // stranded a diverging lead at the length cap). The full match engages.
    const std::string opener = think_tag_pairs(ChatDialect::Qwen)[0].first;
    const size_t      cut    = opener.size() / 2;
    Sampler           s(masked_params(true), 1);
    s.start_in_think_block(false);
    s.observe_think_text(opener.substr(0, cut));
    CHECK(!s.think_block_open());                    // looms: still undecided
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);    // not masked yet
    s.observe_think_text(opener.substr(cut) + "because");
    CHECK(s.think_block_open());                     // the full match opens it
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);    // and holds from here
}

TEST(sampler_mask_a_looming_lead_that_diverges_stays_undecided) {
    // N1 (reviewer item, the text fallback): a lead that could still grow
    // into an opener used to commit the state to thinking at once. If the
    // text then diverges no closer ever comes, every turn-ender stays masked,
    // and the turn runs to the length cap. While the lead only looms the
    // state must stay undecided; on divergence it settles to content and the
    // turn may end.
    const auto&      pairs  = think_tag_pairs(ChatDialect::Qwen);
    const std::string opener = pairs[0].first;
    Sampler          s(masked_params(true), 1);
    s.start_in_think_block(false);
    // The opener's first bytes: could still grow into it
    s.observe_think_text(opener.substr(0, 2));
    CHECK(!s.think_block_open());                    // looms: undecided, not thinking
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);    // the turn-ender is still legal
    // The text diverges: no opener completes, no closer will come
    s.observe_think_text("x is not a block");
    CHECK(!s.think_block_open());                    // settled content
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);    // the turn may end
}

TEST(sampler_mask_lets_go_when_the_lead_is_plainly_not_an_opener) {
    // The other side of the same rule: an answer that starts as content is not
    // held back for the length of a tag.
    const std::string opener = think_tag_pairs(ChatDialect::Qwen)[0].first;
    Sampler           s(masked_params(true), 1);
    s.start_in_think_block(false);
    s.observe_think_text(opener.substr(0, 1) + "n ordinary sentence");
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

// ---------------------------------------------------------------------------
// The state machine must settle. Before the fix the block was one bool plus a
// lead string that was re-examined for the whole turn: a closed block's lead
// could re-open it on the first content piece, and the raw lead disagreed
// with split_reasoning's stripped lead. The cases below are red on that code.

TEST(sampler_mask_stays_released_after_a_self_opened_block_closes) {
    // The model opened the block itself, closed it, and the answer begins.
    // The state is settled content: the first content piece must not
    // re-open the block, and the turn-ender is legal again.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    Sampler     s(masked_params(true), 1);
    s.start_in_think_block(false);
    s.observe_think_text(pairs[0].first + "why");
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);    // open: the mask holds
    s.observe_think_text(pairs[0].second);
    CHECK(!s.think_block_open());
    s.observe_think_text("the answer begins");
    CHECK(!s.think_block_open());
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);    // settled: the turn may end
    s.observe_think_text(" and it goes on");
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

TEST(sampler_mask_stays_released_after_a_template_opened_block_closes) {
    // The template opened the block and the model closed it; the answer's
    // first piece is a strict prefix of the opener. It is content, and it
    // must not re-open the block: with the old bool plus lead, the empty
    // lead absorbed the piece and matched the opener's prefix again.
    const auto& pairs     = think_tag_pairs(ChatDialect::Qwen);
    const std::string opener_prefix = pairs[0].first.substr(0, 3);
    Sampler s(masked_params(true), 1);
    s.start_in_think_block(true);
    s.observe_think_text("some reasoning");
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);    // open: the mask holds
    s.observe_think_text(pairs[0].second);
    CHECK(!s.think_block_open());
    s.observe_think_text(opener_prefix);
    CHECK(!s.think_block_open());                    // still content
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);    // the turn may end
    s.observe_think_text(" the rest");
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

TEST(sampler_mask_engages_on_a_blank_lead_like_split_reasoning) {
    // A run of newlines before a self-opened block is a pad, not the start of
    // an answer: split_reasoning strips it before looking for the opener, and
    // the mask must agree. With the old raw-lead comparison the lead settled
    // as content on the blanks and the mask never engaged.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    const std::string raw = "\n\n" + pairs[0].first + "why" + pairs[0].second;
    const ReasoningSplit split = split_reasoning(raw, false, ChatDialect::Qwen);
    CHECK(split.closed);
    CHECK_EQ(split.reasoning, "why");
    CHECK(split.content.empty());

    Sampler s(masked_params(true), 1);
    s.start_in_think_block(false);
    s.observe_think_text("\n\n");
    CHECK(!s.think_block_open());                    // the pad alone opens nothing
    s.observe_think_text(pairs[0].first + "why");
    CHECK(s.think_block_open());                     // the opener, past the pad
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);    // the mask holds
    s.observe_think_text(pairs[0].second);
    CHECK(!s.think_block_open());
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);    // and it releases
}

TEST(sampler_mask_still_holds_while_the_block_is_open) {
    // Control for the settling cases above: a block that has not closed keeps
    // masking the turn-ender, template-opened and self-opened alike. This one
    // is green before and after.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    Sampler     s(masked_params(true), 1);
    s.start_in_think_block(true);
    s.observe_think_text("still reasoning");
    CHECK(s.think_block_open());
    CHECK_EQ(s.sample(eog_first().data(), 4), 3);

    Sampler t(masked_params(true), 1);
    t.start_in_think_block(false);
    t.observe_think_text(pairs[0].first + "still reasoning");
    CHECK(t.think_block_open());
    CHECK_EQ(t.sample(eog_first().data(), 4), 3);
}

// ---------------------------------------------------------------------------
// Review B3: the EOG set is not checked against the closer ids. A vocabulary
// in which the block's closer is one of the turn-ending ids must never end up
// with the closer masked: with it killed the block could not close and the
// turn could end only at the length cap. The guard strips the closer from the
// masked set and says so once.

namespace {

// A vocabulary whose closer id is also a turn-ending id: 0 a plain EOG id,
// 1 the closer (in the EOG list and, separately, as a client stop id), 2 the
// opener. The tags come from the shared table; nothing is written out.
ThinkBlockIds pathologic_ids() {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    ThinkBlockIds t;
    t.eog        = {0, 1};
    t.open_ids   = {2};
    t.close_ids  = {1};
    t.close_tags = {pairs[0].second};
    t.open_tags  = {pairs[0].first};
    return t;
}

}  // namespace

TEST(sampler_mask_never_masks_the_closer_id) {
    // The closer id in the EOG set: the guard leaves it offered. The other
    // EOG id and the opener are masked, and with the closer as the argmax it
    // is drawn -- the block can close, and the turn can end.
    SamplerParams p = greedy_params();
    p.think_eog_mask = true;
    p.think_ids      = pathologic_ids();

    Sampler s(p, 1);
    s.start_in_think_block(true);

    auto l = logits({5.0f, 4.0f, 3.0f, 1.0f});
    s.sample(l.data(), l.size());
    CHECK(l[0] == -INFINITY);   // the other EOG id is masked
    CHECK(l[1] != -INFINITY);   // the closer is never masked
    CHECK(l[2] == -INFINITY);   // the opener is masked
    CHECK(l[3] == 1.0f);        // everything else untouched

    auto l2 = logits({5.0f, 6.0f, 3.0f, 1.0f});
    CHECK_EQ(s.sample(l2.data(), l2.size()), 1);  // the closer is offered: the block closes
}

TEST(sampler_mask_never_masks_the_closer_id_from_the_stop_ids_either) {
    // The same guard reaches the client stop ids: a closer id a client put in
    // stop_token_ids is still offered while the block is open.
    SamplerParams p = greedy_params();
    p.think_eog_mask = true;
    p.think_ids      = pathologic_ids();
    p.think_ids.eog  = {0};   // the closer is not in the EOG list here
    p.stop_token_ids = {1};

    Sampler s(p, 1);
    s.start_in_think_block(true);
    auto l = logits({5.0f, 6.0f, 3.0f, 1.0f});
    s.sample(l.data(), l.size());
    CHECK(l[0] == -INFINITY);   // the EOG id is masked
    CHECK(l[1] != -INFINITY);   // the closer is not, though it is a client stop id
    CHECK(l[2] == -INFINITY);   // the opener is masked
}

// ---------------------------------------------------------------------------
// clean-turns step 2: the block's state is decided by the token id, not by the
// decoded text. A model that merely MENTIONS the closer -- spelling it from
// ordinary sub-word tokens while quoting it in its reasoning or writing it
// into code -- produces the same text. The text path read that as the real
// closer: reasoning ended early, planning spilled into the answer. The id path
// does not: a role whose tag is one special token is decided by its id alone.

namespace {

// A vocabulary whose closer is one special token, id 2. The opener has no id
// (the template opened the block, as the Qwen templates do when thinking is
// on), so these cases take the id path in the close role alone. The tag
// strings come from the shared table; nothing is written out here.
ThinkBlockIds id_close_ids() {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    ThinkBlockIds t;
    t.eog        = {0};
    t.close_ids  = {2};
    t.close_tags = {pairs[0].second};
    t.open_tags  = {pairs[0].first};
    return t;
}

SamplerParams id_close_params() {
    SamplerParams p = greedy_params();
    p.think_eog_mask = true;
    p.think_ids      = id_close_ids();
    return p;
}

// The closer spelled from ordinary tokens: same text, different ids. Assembled
// from the table's own string, never written out here.
std::string spelled_closer() { return std::string(think_tag_pairs(ChatDialect::Qwen)[0].second); }

}  // namespace

TEST(sampler_id_rule_a_spelled_closer_does_not_close_the_block) {
    // The red case: the model quotes the closer in its reasoning. The decoded
    // text equals the real closer, but no special token was emitted: the state
    // must stay thinking and the turn-ender must stay masked.
    Sampler s(id_close_params(), 1);
    s.start_in_think_block(true);
    s.observe_think_text("the marker is ");
    const std::string c = spelled_closer();
    s.observe_think_text(c.substr(0, 3)); s.observe(30);
    s.observe_think_text(c.substr(3, 3)); s.observe(31);
    s.observe_think_text(c.substr(6));     s.observe(32);
    CHECK(s.think_block_open());                    // still thinking
    CHECK_EQ(s.sample(eog_first().data(), 4), 1);   // the turn-ender (0) still masked
}

TEST(sampler_id_rule_the_special_closer_closes_the_block) {
    // The closer as one special token, id 2: it closes the block whatever its
    // text says; no text scan can do it. Red before the id rule: observe() did
    // not look at the id, so the block stayed open.
    Sampler s(id_close_params(), 1);
    s.start_in_think_block(true);
    s.observe_think_text("reasoning that ends");
    CHECK(s.think_block_open());
    CHECK_EQ(s.sample(eog_first().data(), 4), 1);   // the turn-ender (0) still masked
    s.observe(2);                                   // the closer id, text not needed
    CHECK(!s.think_block_open());
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);   // settled: the turn may end
}

TEST(sampler_id_rule_no_ids_keeps_the_text_behaviour) {
    // The fallback: a template whose tags are not single special tokens (no ids
    // known) behaves exactly as before -- the closer matched as text closes the
    // block. This case is green before and after the id rule.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    Sampler     s(masked_params(true), 1);   // table_ids(): no close_ids
    s.start_in_think_block(true);
    s.observe_think_text("reasoning");
    CHECK(s.think_block_open());
    s.observe_think_text(pairs[0].second);   // the closer as text
    CHECK(!s.think_block_open());
    CHECK_EQ(s.sample(eog_first().data(), 4), 0);
}

// ---------------------------------------------------------------------------
// llava: the answer row after the think block, within one turn. The switch is
// off unless an answer field is set and the turn declared thinking; the block
// must actually have opened. The rows are asserted through effective_row(),
// the same values draw() reads for the next sample.

namespace {

// The id-close table (the closer is one special token, id 2) plus a thinking
// row and an answer row that differ in every field, so a switch is unmistakable.
SamplerParams answer_params(bool thinking_turn) {
    SamplerParams p = id_close_params();
    p.temperature        = 0.9f;
    p.top_p              = 0.95f;
    p.top_k              = 40;
    p.min_p              = 0.05f;
    p.answer_temperature = 0.3f;
    p.answer_top_p       = 0.8f;
    p.answer_top_k       = 10;
    p.answer_min_p       = 0.0f;
    p.thinking_turn      = thinking_turn;
    return p;
}

}  // namespace

TEST(sampler_answer_row_switches_after_the_closer) {
    // Inside the block the thinking row draws; after the closer id the answer
    // row. Red before the switch: the answer fields were ignored, so both draws
    // reported the thinking row.
    Sampler s(answer_params(true), 1);
    s.start_in_think_block(true);
    auto r = s.effective_row();
    CHECK(!r.answer_row);
    CHECK(r.temperature == 0.9f && r.top_p == 0.95f && r.top_k == 40 && r.min_p == 0.05f);
    CHECK(s.think_block_open());
    s.observe(2);   // the closer id
    CHECK(!s.think_block_open());
    r = s.effective_row();
    CHECK(r.answer_row);
    CHECK(r.temperature == 0.3f && r.top_p == 0.8f && r.top_k == 10 && r.min_p == 0.0f);
}

TEST(sampler_answer_row_unset_changes_nothing_after_the_closer) {
    // No answer row configured: today's behaviour, byte-identical. Green before
    // and after the switch.
    SamplerParams p = id_close_params();
    p.thinking_turn = true;
    Sampler s(p, 1);
    s.start_in_think_block(true);
    s.observe(2);
    const auto r = s.effective_row();
    CHECK(!r.answer_row);
    CHECK(r.temperature == p.temperature && r.top_p == p.top_p && r.top_k == p.top_k && r.min_p == p.min_p);
}

TEST(sampler_answer_row_never_switches_in_a_non_thinking_turn) {
    // The request said enable_thinking false: whatever tags the model writes,
    // the answer row stays off. Red before the thinking_turn guard.
    Sampler s(answer_params(false), 1);
    s.start_in_think_block(true);
    s.observe(2);
    const auto r = s.effective_row();
    CHECK(!r.answer_row);
    CHECK(r.temperature == 0.9f && r.top_p == 0.95f && r.top_k == 40 && r.min_p == 0.05f);
}

TEST(sampler_answer_row_never_switches_when_the_block_never_opened) {
    // A thinking turn that produced plain content: no block ever opened, so the
    // answer row is not for this turn. Red before the block-was-open guard.
    Sampler s(answer_params(true), 1);
    s.start_in_think_block(false);
    s.observe_think_text("a plain answer, no block");
    const auto r = s.effective_row();
    CHECK(!r.answer_row);
    CHECK(r.temperature == 0.9f && r.top_p == 0.95f && r.top_k == 40 && r.min_p == 0.05f);
}

TEST(sampler_answer_row_a_spelled_closer_inside_the_block_does_not_switch) {
    // Ordinary tokens spelling the closer are still reasoning: the id rule does
    // not close the block on text, so the answer row must not take over. Red
    // before the id rule (the text path would have switched here).
    Sampler s(answer_params(true), 1);
    s.start_in_think_block(true);
    s.observe(30, spelled_closer());   // ordinary token, the closer's text
    CHECK(s.think_block_open());
    const auto r = s.effective_row();
    CHECK(!r.answer_row);
    CHECK(r.temperature == 0.9f && r.top_p == 0.95f && r.top_k == 40 && r.min_p == 0.05f);
}

// ---------------------------------------------------------------------------
// llava: the answer row's presence (and frequency) penalty counts the answer,
// not the reasoning. In a real non-thinking turn there is no think block, so
// the penalty sees only the answer; after a switch it must see the same thing,
// or it docks exactly the identifiers the reasoning just worked out.

namespace {

// The id-close table (closer id 2), greedy in both phases, and only the answer
// presence configured: that field alone arms the switch, and the thinking row's
// values stay in force for every other field.
SamplerParams answer_penalty_params(bool thinking_turn, float answer_presence,
                                    float answer_frequency = 0.0f) {
    SamplerParams p = id_close_params();
    p.thinking_turn            = thinking_turn;
    p.answer_presence_penalty  = answer_presence;
    p.answer_frequency_penalty = answer_frequency;
    return p;
}

}  // namespace

TEST(sampler_answer_presence_reads_the_answer_history_only) {
    // A token seen in the reasoning only and no longer penalised after the
    // switch; a token drawn after the switch is. Red before the second count
    // map: presence read generated_, so the reasoning's token dropped by the
    // answer penalty and lost the draw.
    Sampler s(answer_penalty_params(true, 1.5f), 1);
    s.start_in_think_block(true);
    s.observe(5);   // reasoning only
    s.observe(2);   // the closer id
    CHECK(s.effective_row().answer_row);

    // id5 (reasoning) 1.2, id7 1.0. With the wrong history id5 drops by 1.5
    // to -0.3 and 7 wins; correct, 5 is untouched and wins.
    auto l = logits({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.2f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_EQ(s.sample(l.data(), l.size()), 5);

    // Now an answer token: id7 drawn after the switch. It is in the answer
    // history, so it drops by 1.5 and id8 (1.0) wins.
    s.observe(7);
    auto l2 = logits({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.2f, 1.0f, 0.0f, 0.0f, 0.0f});
    CHECK_EQ(s.sample(l2.data(), l2.size()), 8);
}

TEST(sampler_answer_history_excludes_the_closer_token) {
    // The closer that ended the reasoning is the history's edge, not its first
    // entry. Red before the fix: the closer was in generated_ and got docked,
    // so it lost a draw it should win.
    Sampler s(answer_penalty_params(true, 1.5f), 1);
    s.start_in_think_block(true);
    s.observe(2);   // the closer id, the only token generated so far
    CHECK(s.effective_row().answer_row);

    // id2 (the closer) 1.2, id9 1.0: if the closer were counted it would drop
    // by 1.5 to -0.3 and 9 would win.
    auto l = logits({0.0f, 0.0f, 1.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f});
    CHECK_EQ(s.sample(l.data(), l.size()), 2);
}

TEST(sampler_no_answer_penalty_keeps_the_whole_history_in_both_phases) {
    // No answer presence/frequency configured: the answer row may switch on
    // another field, but these penalties stay the thinking row's values over
    // the whole generated history, exactly as today. Green before and after.
    SamplerParams p     = answer_params(true);
    p.temperature       = 0.0f;
    p.answer_temperature = 0.0f;
    p.answer_top_k      = 0;
    p.answer_top_p      = 1.0f;
    p.answer_min_p      = 0.0f;
    p.presence_penalty  = 1.5f;
    p.frequency_penalty = 0.5f;
    Sampler s(p, 1);
    s.start_in_think_block(true);
    s.observe(5);
    s.observe(5);   // twice: -0.5*2 frequency

    // Before the switch: 1.2 - 1.5 - 1.0 = -1.3, so id7 (1.0) wins.
    auto l = logits({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.2f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_EQ(s.sample(l.data(), l.size()), 7);

    s.observe(2);
    CHECK(s.effective_row().answer_row);
    // After the switch the same, whole-history counts still apply: id5 stays
    // penalised and 7 wins again.
    auto l2 = logits({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.2f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_EQ(s.sample(l2.data(), l2.size()), 7);
}

TEST(sampler_non_thinking_turn_keeps_the_normal_rows_presence_over_all_history) {
    // A turn that never switches: the answer presence is configured but inert,
    // and the normal row's presence applies over the whole history, as today.
    // The answer value differs from the normal one so a wrong-field read shows.
    SamplerParams p = answer_penalty_params(false, 3.0f);
    p.presence_penalty = 1.5f;
    Sampler s(p, 1);
    s.start_in_think_block(true);
    s.observe(5);
    s.observe(2);   // whatever the model writes, this turn never switches
    CHECK(!s.effective_row().answer_row);

    // id5 2.8 - 1.5 = 1.3, so 5 wins. Under the answer value (3.0) it would be
    // -0.2 and id7 (1.0) would win.
    auto l = logits({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.8f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_EQ(s.sample(l.data(), l.size()), 5);
}

// ---------------------------------------------------------------------------
// Round-2 fix B3: the positional id fallback. When the backend fills the
// flattened id lists a role whose tag is text contributes no entry, so an id's
// index is no longer its tag pair's index. Zipping two filtered lists would
// pair an opener with another family's closer; a later slap would force a
// closer that family never emits. Only a set of lists that kept one id per pair
// can be zipped; otherwise no pairing is built at all.
TEST(sampler_positional_ids_refuse_a_lossy_pairing) {
    const auto& pairs = think_tag_pairs(ChatDialect::Extended);
    SamplerParams p = greedy_params();
    p.think_eog_mask = true;
    p.think_ids.open_tags  = {pairs[0].first, pairs[1].first};
    p.think_ids.close_tags = {pairs[0].second, pairs[1].second};
    // The backend's flattened sets for the pairs (-1 open / one-token close for
    // family 0; one-token open / one-token close for family 1): open_ids has one
    // entry, close_ids two, and no index carries the pair it came from.
    p.think_ids.open_ids  = {6};
    p.think_ids.close_ids = {5, 7};

    Sampler s(p, 1);
    s.start_in_think_block(false);
    s.observe_think(6, "");   // family 1's opener id
    // A zip by position would open the block paired with family 0's closer 5.
    // The guard refuses: the id does not open an unpaired block.
    CHECK(!s.think_block_open());
}

// ---------------------------------------------------------------------------
// The no-truncation draw (top_k 0 / top_p >= 1.0 / min_p 0). No full sort.

namespace {

SamplerParams untruncated_params(float temp) {
    SamplerParams p;
    p.temperature        = temp;
    p.top_k              = 0;
    p.top_p              = 1.0f;
    p.min_p              = 0.0f;
    p.repetition_penalty = 1.0f;
    return p;
}

std::vector<float> realistic_tail_row(size_t vocab) {
    // A handful of logits near the max, a long deterministic tail: the shape a
    // real 248k row has (mass concentrated in a few tokens, a long flat tail).
    std::vector<float> l(vocab);
    for (size_t i = 0; i < 8; ++i) l[i] = 2.9f - 0.01f * static_cast<float>(i);
    for (size_t i = 8; i < vocab; ++i) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u;
        h ^= h >> 13;
        h *= 2246822519u;
        h ^= h >> 16;
        const float u = (h & 0xFFFFFF) / 16777216.0f;
        l[i] = -12.0f + 2.0f * u;
    }
    return l;
}

}  // namespace

TEST(sampler_untruncated_draw_never_takes_a_full_sort) {
    // 1,000 draws on a 248,320-token row. On the old code every draw took the
    // full 248k sort (the probe always came short); on the new path the answer
    // is zero.
    auto l = realistic_tail_row(248320);
    Sampler s(untruncated_params(0.8f), 1234);
    for (int i = 0; i < 1000; ++i) {
        s.sample(l.data(), l.size());   // no penalties in the row: logits untouched
    }
    CHECK_EQ(s.full_sort_count(), 0u);
}

TEST(sampler_untruncated_draw_matches_analytic_softmax) {
    // 200,000 draws at temperature 1.0 on a row whose mass is spread so that
    // no token holds more than ~1/200 of it: 4,096 tokens, logits linearly
    // decreasing from 0 to -4. Tokens grouped in id order into bins of roughly
    // equal analytic mass; the chi-square statistic over bin counts (expected
    // = N * bin_mass) must sit under the 0.999 quantile (~ 103.4 for 63 dof).
    constexpr size_t vocab = 4096;
    constexpr int n_draws = 200000;
    std::vector<float> l(vocab);
    for (size_t i = 0; i < vocab; ++i)
        l[i] = -4.0f * static_cast<float>(i) / static_cast<float>(vocab - 1);

    // Analytic softmax over the whole row.
    float max_logit = l[0];
    for (float v : l) max_logit = std::max(max_logit, v);
    std::vector<double> exps(vocab);
    double z = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        exps[i] = std::exp(static_cast<double>(l[i] - max_logit));
        z += exps[i];
    }

    // Bins of roughly equal analytic mass, tokens kept in id order.
    struct Bin {
        size_t lo = 0;
        size_t hi = 0;
        double expected = 0.0;
    };
    std::vector<Bin> bins;
    size_t bin_start = 0;
    double bin_acc = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        bin_acc += exps[i] / z;
        if (bin_acc >= 1.0 / 64.0) {
            bins.push_back({bin_start, i + 1, bin_acc});
            bin_start = i + 1;
            bin_acc = 0.0;
        }
    }
    if (bin_start < vocab) bins.push_back({bin_start, vocab, bin_acc});

    // chi2 = sum over bins of (observed_count - expected_count)^2 / expected_count.
    auto bin_chi2 = [&](const std::vector<double>& empirical_counts) {
        double chi2 = 0.0;
        for (const auto& bin : bins) {
            double observed = 0.0;
            for (size_t i = bin.lo; i < bin.hi; ++i) observed += empirical_counts[i];
            const double expected = n_draws * bin.expected;
            const double diff = observed - expected;
            chi2 += diff * diff / expected;
        }
        return chi2;
    };

    std::vector<double> counts(vocab, 0.0);
    {
        Sampler s(untruncated_params(1.0f), 4711);
        for (int i = 0; i < n_draws; ++i)
            counts[static_cast<size_t>(s.sample(l.data(), l.size()))] += 1.0;
    }

    // The deep half of the row must be populated: the draw is not starved in
    // the tail, so the check is not vacuous.
    double tail_draws = 0.0;
    for (size_t i = vocab / 2; i < vocab; ++i) tail_draws += counts[i];
    CHECK(tail_draws > 1000.0);

    const double chi2 = bin_chi2(counts);
    std::printf("chi-square (%zu bins, %.0f draws): %.1f\n", bins.size(),
                static_cast<double>(n_draws), chi2);
    CHECK(chi2 < 103.4);

    // The check must fail on a smaller deliberate error: the real sampler, but
    // the walk skips every 16th token (its mass is never consumed, the token
    // is never returned).
    std::vector<double> wrong_counts(vocab, 0.0);
    {
        Sampler s(untruncated_params(1.0f), 4711);
        s.set_untruncated_skip_every_for_test(16);
        for (int i = 0; i < n_draws; ++i)
            wrong_counts[static_cast<size_t>(s.sample(l.data(), l.size()))] += 1.0;
    }
    const double wrong_chi2 = bin_chi2(wrong_counts);
    std::printf("wrong-walk chi-square (%zu bins): %.1f\n", bins.size(), wrong_chi2);
    CHECK(wrong_chi2 > 103.4);
}

TEST(sampler_untruncated_draw_timing) {
    // Printed, not asserted. Two configurations at vocabulary 248,320.
    const size_t vocab = 248320;
    auto l = realistic_tail_row(vocab);

    const int n_draws = 300;

    // top_k 0 / top_p 1.0 / temp 0.8: the no-truncation path.
    {
        Sampler s(untruncated_params(0.8f), 99);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_draws; ++i) {
            s.sample(l.data(), l.size());
        }
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / n_draws;
        std::printf("timing top_k 0 / top_p 1.0 / temp 0.8 (248,320): %.1f us per draw\n", us);
    }

    // top_k 20: the fast top-k path, as the baseline.
    {
        SamplerParams p;
        p.temperature        = 0.8f;
        p.top_k              = 20;
        p.top_p              = 1.0f;
        p.min_p              = 0.0f;
        p.repetition_penalty = 1.0f;
        Sampler s(p, 99);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_draws; ++i) {
            s.sample(l.data(), l.size());
        }
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / n_draws;
        std::printf("timing top_k 20 / temp 0.8 (248,320):          %.1f us per draw\n", us);
    }
}

// ---------------------------------------------------------------------------
// The greedy device path (ARCINT_GREEDY_DEVICE), the decision's own cases: the id a card's argmax carries is the
// id the row's own draw returns, on every row; and every case the hint cannot take (a grammar, a penalty, a
// non-greedy row, a mask that kills the winner) reads the row exactly as sample() does. What no device-free case
// can show is the device half - the fold on the card and the pairs read back - which is the card's row.

namespace {

// A tool grammar in force, permissive so nothing is masked: it only has to be there.
struct PermissiveConstraint : TokenConstraint {
    int asked = 0;
    int masks = 0;
    bool allows(int) override {
        ++asked;
        return true;
    }
    void mask(float*, size_t) override { ++masks; }
    void accept(int) override {}
};

}  // namespace

TEST(sampler_hint_is_the_rows_own_draw_on_many_rows) {
    // Sizes cross the SIMD argmax's 64-value gate; a tie at the top keeps the first index, which is the index the
    // card's fold returns too (the same comparison, in order).
    for (size_t n : {1u, 2u, 3u, 17u, 64u, 65u, 129u, 4096u}) {
        std::vector<float> l(n);
        uint32_t           x = 0x9e3779b9u ^ static_cast<uint32_t>(n);
        for (size_t i = 0; i < n; ++i) {
            x    = x * 1664525u + 1013904223u;
            l[i] = static_cast<float>(x >> 8) / 16777216.0f - 0.5f;
        }
        if (n > 4) {
            l[n / 3] = 7.0f;
            l[n - 1] = 7.0f;   // a tie with a later index: the first one is the draw
        }
        const int best = Sampler::argmax(l.data(), n);
        Sampler   s(greedy_params(), 1);
        CHECK(s.hint_eligible());
        bool taken = false;
        CHECK_EQ(s.sample_hint(best, n, taken), best);
        CHECK(taken);
        std::vector<float> r = l;   // the row as the card gave it
        CHECK_EQ(s.sample(r.data(), r.size()), best);
    }
}

TEST(sampler_hint_takes_top_k_one) {
    // top_k 1 asks for the argmax as a temperature-0 row does (SamplerParams::greedy), so the hint is taken.
    std::vector<float> l    = logits({0.1f, 0.9f, 0.4f, -2.0f});
    Sampler            s(sampling_params(1.0f, 1, 1.0f), 5);
    CHECK(s.hint_eligible());
    bool taken = false;
    CHECK_EQ(s.sample_hint(1, l.size(), taken), 1);
    CHECK(taken);
}

TEST(sampler_hint_declines_off_the_greedy_row) {
    // A temperature above 0: the draw is a distribution, not the row's argmax, whatever the card computed.
    std::vector<float> l = logits({0.1f, 0.9f, 0.4f});
    Sampler            s(sampling_params(0.7f, 0, 1.0f), 5);
    CHECK(!s.hint_eligible());
    bool taken = true;
    CHECK_EQ(s.sample_hint(1, l.size(), taken), -1);
    CHECK(!taken);
}

TEST(sampler_hint_declines_with_a_grammar_in_force) {
    // A grammar may reject the drawn token and redraw on the masked row, so the plain argmax is not the decision.
    std::vector<float>   l = logits({0.1f, 0.9f, 0.4f});
    Sampler              s(greedy_params(), 1);
    PermissiveConstraint c;
    s.set_constraint(&c);
    CHECK(!s.hint_eligible());
    bool taken = true;
    CHECK_EQ(s.sample_hint(1, l.size(), taken), -1);
    CHECK(!taken);
    std::vector<float> r = l;
    CHECK_EQ(s.sample(r.data(), r.size()), 1);
    CHECK(c.asked > 0);   // the grammar was asked, as sample_rest asks it
}

TEST(sampler_hint_reads_the_row_when_a_mask_kills_the_winner) {
    // Inside the think block with the end-of-generation mask on, the card's argmax (the end-of-generation id) is
    // killed by the mask: the hint declines and the row's own draw decides. The same row without the mask takes
    // the card's id, so the mask is what the row was read for.
    const auto         l    = eog_first();
    const int          best = Sampler::argmax(l.data(), l.size());
    CHECK_EQ(best, 0);

    Sampler open(masked_params(true), 1);
    open.start_in_think_block(true);
    CHECK(open.hint_eligible());
    bool taken = true;
    CHECK_EQ(open.sample_hint(best, l.size(), taken), -1);
    CHECK(!taken);
    std::vector<float> r = l;
    CHECK_EQ(open.sample(r.data(), r.size()), 3);

    Sampler shut(masked_params(true), 1);
    shut.start_in_think_block(false);
    taken = false;
    CHECK_EQ(shut.sample_hint(best, l.size(), taken), best);
    CHECK(taken);
}
