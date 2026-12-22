// The verify walk of speculative decoding (src/exec/verify_walk.h) on
// synthetic logits: what it keeps, emits and ends on, and that a sampled
// walk draws exactly what the plain loop draws from the same rows.
#include "exec/verify_walk.h"
#include "harness.h"

#include <algorithm>
#include <vector>

#ifdef ARCINT_LLAMA
#include "exec/llama_spec.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#endif

using namespace lgc;

namespace {

constexpr size_t kVocab = 16;

// rows whose argmax is the given token, row by row (a ramp, so a sampled
// draw has every token to choose from)
std::vector<float> rows_with_argmax(const std::vector<int>& argmax) {
    std::vector<float> r(argmax.size() * kVocab);
    for (size_t i = 0; i < argmax.size(); ++i)
        for (size_t v = 0; v < kVocab; ++v)
            r[i * kVocab + v] = static_cast<int>(v) == argmax[i] ? 4.0f : 0.1f * static_cast<float>(v % 5);
    return r;
}

SamplerParams greedy() {
    SamplerParams p;
    p.temperature        = 0.0f;
    p.repetition_penalty = 1.0f;
    return p;
}

#ifdef ARCINT_LLAMA
// the guard's verdict on a combined verify's parts: "" when it takes them, its
// exception's text when it refuses them
std::string refusal_of(const std::vector<SpecPart>& parts) {
    try {
        spec_require_all_logits(parts.data(), parts.size());
    } catch (const std::logic_error& e) {
        return e.what();
    }
    return "";
}
#endif

struct Run {
    VerifyWalk       w;
    std::vector<int> out;
};

Run walk(std::vector<float> rows, const std::vector<int>& draft, int budget, int stop_tok = -1,
         int cancel_at = -1, const SamplerParams& sp = greedy(), uint64_t seed = 1) {
    Sampler sampler(sp, seed);
    Run     r;
    r.w = walk_verify(rows.data(), rows.size() / kVocab, kVocab, draft, sampler, budget,
                      [&](int t) { return t == stop_tok; },
                      [&](int t, std::string&) {
                          r.out.push_back(t);
                          return static_cast<int>(r.out.size()) - 1 == cancel_at ? Control::Cancel : Control::Continue;
                      });
    return r;
}

// the same rows through the k-pair walk: the k largest (value, id) pairs of every row, sorted by
// value descending, are what sample_k draws from
// rows with no two equal values, so a sort by value is unambiguous: the pair walk and the full-row
// walk then see the same 16 candidates in the same order a row
std::vector<float> rows_distinct(const std::vector<int>& argmax) {
    std::vector<float> r(argmax.size() * kVocab);
    for (size_t i = 0; i < argmax.size(); ++i)
        for (size_t v = 0; v < kVocab; ++v)
            r[i * kVocab + v] = static_cast<int>(v) == argmax[i] ? 32.0f : 0.05f * static_cast<float>(v + 1);
    return r;
}

Run walk_k(std::vector<float> rows, const std::vector<int>& draft, int budget, size_t k,
           int stop_tok = -1, const SamplerParams& sp = greedy(), uint64_t seed = 1) {
    Sampler sampler(sp, seed);
    Run     r;
    const size_t n_rows = rows.size() / kVocab;
    std::vector<float>   vals(n_rows * k);
    std::vector<int32_t> ids(n_rows * k);
    for (size_t i = 0; i < n_rows; ++i) {
        std::vector<int> ord(kVocab);
        for (size_t v = 0; v < kVocab; ++v) ord[v] = static_cast<int>(v);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return rows[i * kVocab + a] > rows[i * kVocab + b]; });
        for (size_t a = 0; a < k; ++a) {
            vals[i * k + a] = rows[i * kVocab + ord[a]];
            ids[i * k + a]  = ord[a];
        }
    }
    r.w = walk_verify_k(vals.data(), ids.data(), n_rows, k, kVocab, draft, sampler, budget,
                        [&](int t) { return t == stop_tok; },
                        [&](int t, std::string&) {
                            r.out.push_back(t);
                            return Control::Continue;
                        });
    return r;
}

}  // namespace

// ARCINT_SPEC_TOPK's walk against the full-row one: the same rows, the same draft and the same
// seed give the same tokens, the same accepted count and the same ending - the pairs are a subset
// of the row the full walk reads, and a draw that never leaves the k largest is the same draw
TEST(k_pair_walk_matches_the_full_row_walk) {
    const std::vector<int> draft = { 3, 5, 7, 9 };
    for (int stop_tok : { -1, 5 }) {
        for (int budget : { 1, 3, 8 }) {
            for (uint64_t seed : { 1u, 7u, 42u }) {
                for (float temperature : { 0.0f, 0.8f, 1.3f }) {
                    SamplerParams sp;
                    sp.temperature        = temperature;
                    sp.repetition_penalty = 1.0f;
                    const auto rows = rows_distinct({ 3, 5, 7, 9, 11, 13 });
                    const Run full = walk(rows, draft, budget, stop_tok, -1, sp, seed);
                    // k >= the vocabulary's distinct values a row can take keeps the walk exact: the
                    // full row has 16 candidates, the pairs the same 16, so nothing is truncated away
                    const Run pairs = walk_k(rows, draft, budget, kVocab, stop_tok, sp, seed);
                    CHECK_EQ(full.out, pairs.out);
                    CHECK_EQ(full.w.emitted, pairs.w.emitted);
                    CHECK_EQ(full.w.accepted, pairs.w.accepted);
                    CHECK_EQ(static_cast<int>(full.w.done), static_cast<int>(pairs.w.done));
                }
            }
        }
    }
}

// a smaller k is the top-k truncation the full path applies as well: with k = 2 and a greedy draw
// the pair walk still takes the row's argmax, and it keeps the same acceptance rule
TEST(k_pair_walk_takes_the_argmax_the_full_walk_takes) {
    const std::vector<int> draft = { 3, 5, 7 };
    const auto rows = rows_distinct({ 3, 5, 7, 9 });
    const Run full = walk(rows, draft, 4);
    const Run pairs = walk_k(rows, draft, 4, 2);
    CHECK_EQ(full.out, pairs.out);
    CHECK_EQ(full.w.accepted, pairs.w.accepted);
}

// sample_k's own contract, on one row: a greedy row is its argmax, and the eligible-row gate is
// what the caller asks before it trusts a draw from pairs
TEST(sample_k_greedy_is_the_argmax_and_the_gate_asks_the_sampler) {
    SamplerParams sp;
    sp.temperature        = 0.0f;
    sp.repetition_penalty = 1.0f;
    Sampler sampler(sp, 3);
    const float   vals[4] = { 9.0f, 4.0f, 7.5f, 1.0f };
    const int32_t ids[4]  = { 11, 12, 13, 14 };
    CHECK_EQ(sampler.sample_k(vals, ids, 4, kVocab), 11);

    // the gate: a clean row is eligible, and it stays eligible while nothing rewrites the row
    CHECK(sampler.topk_request_eligible());
    CHECK(sampler.topk_request_k() >= 0);

    SamplerParams with_rep;
    with_rep.repetition_penalty = 1.1f;
    Sampler penalised(with_rep, 3);
    CHECK(!penalised.topk_request_eligible());   // a penalty rewrites the row before the top-k

    SamplerParams wide;
    wide.temperature = 0.7f;
    wide.top_k       = 5000;                     // above the 1024 the graph result carries
    Sampler too_wide(wide, 3);
    CHECK(!too_wide.topk_request_eligible());
}

#ifdef ARCINT_LLAMA
// The combined verify (step_combined) reads part k's rows at the earlier parts'
// n summed: a part that asks for no logits rows shifts every later part's. The
// guard refuses such a part, naming the first one, before the target decode.
TEST(combined_verify_refuses_a_part_without_logits) {
    const int toks[6] = { 1, 2, 3, 4, 5, 6 };
    CHECK_EQ(refusal_of({ SpecPart{ 0, toks, 2, 10, true }, SpecPart{ 1, toks + 2, 3, 20, false } }),
             std::string("step_combined: part 1 (lane 1) asks for no logits; the rows of every later part would be "
                         "read from the wrong lane"));
    CHECK_EQ(refusal_of({ SpecPart{ 2, toks, 1, 7, false }, SpecPart{ 0, toks + 1, 4, 30, true } }),
             std::string("step_combined: part 0 (lane 2) asks for no logits; the rows of every later part would be "
                         "read from the wrong lane"));
    CHECK_EQ(refusal_of({ SpecPart{ 3, toks, 6, 0, false } }),
             std::string("step_combined: part 0 (lane 3) asks for no logits; the rows of every later part would be "
                         "read from the wrong lane"));
}

// the control: parts that all ask for their rows (the backend's verifies) and an empty step pass
TEST(combined_verify_takes_parts_that_all_ask_for_logits) {
    const int toks[6] = { 1, 2, 3, 4, 5, 6 };
    CHECK_EQ(refusal_of({}), std::string(""));
    CHECK_EQ(refusal_of({ SpecPart{ 0, toks, 6, 0, true } }), std::string(""));
    CHECK_EQ(refusal_of({ SpecPart{ 0, toks, 1, 5, true }, SpecPart{ 1, toks + 1, 5, 9, true } }), std::string(""));
}

// the combiner calls the guard after it built the parts and before its target
// decode (source scan; step_combined needs a card)
TEST(combined_verify_checks_its_parts_before_the_decode) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src   = ss.str();
    const size_t      fn    = src.find("int step_combined(StepReq& r) {");
    const size_t      built = src.find("parts.push_back(SpecPart{ q->seq, q->batch->data(), q->batch->size(), q->pos, true });", fn);
    const size_t      guard = src.find("spec_require_all_logits(parts.data(), parts.size());", fn);
    const size_t      dec   = src.find("rc = spec_->decode_multi(parts.data(), parts.size());", fn);
    CHECK(fn != std::string::npos);
    CHECK(built != std::string::npos);
    CHECK(guard != std::string::npos);
    CHECK(dec != std::string::npos);
    CHECK(built < guard);
    CHECK(guard < dec);
}
#endif

TEST(verify_walk_full_acceptance_emits_every_row) {
    const Run r = walk(rows_with_argmax({5, 6, 7}), {5, 6}, 100);
    CHECK_EQ(r.w.accepted, 2);
    CHECK_EQ(r.w.emitted, 3);
    CHECK_EQ(r.w.last, 7);
    CHECK(!r.w.done);
    CHECK(r.out == std::vector<int>({5, 6, 7}));
}

TEST(verify_walk_mismatch_keeps_the_prefix) {
    const Run r = walk(rows_with_argmax({5, 9, 7}), {5, 6}, 100);
    CHECK_EQ(r.w.accepted, 1);
    CHECK_EQ(r.w.emitted, 2);   // the matching draft, then the target's own token
    CHECK_EQ(r.w.last, 9);
    CHECK(!r.w.done);
}

TEST(verify_walk_stop_token_is_not_emitted) {
    const Run r = walk(rows_with_argmax({5, 9, 7}), {5, 6}, 100, /*stop_tok=*/9);
    CHECK_EQ(r.w.accepted, 1);
    CHECK_EQ(r.w.emitted, 1);
    CHECK(r.w.done);
    CHECK(r.w.reason == FinishReason::Stop);
}

TEST(verify_walk_budget_ends_on_length) {
    // a full acceptance with room for two tokens: the third row is not emitted
    const Run r = walk(rows_with_argmax({5, 6, 7}), {5, 6}, 2);
    CHECK_EQ(r.w.emitted, 2);
    CHECK_EQ(r.w.accepted, 2);
    CHECK(r.w.done);
    CHECK(r.w.reason == FinishReason::Length);
}

TEST(verify_walk_cancel_aborts_after_the_token) {
    const Run r = walk(rows_with_argmax({5, 6, 7}), {5, 6}, 100, -1, /*cancel_at=*/0);
    CHECK_EQ(r.w.emitted, 1);
    CHECK_EQ(r.w.accepted, 0);
    CHECK(r.w.done);
    CHECK(r.w.reason == FinishReason::Abort);
}

TEST(verify_walk_sampled_draws_what_the_plain_loop_draws) {
    SamplerParams sp;
    sp.temperature        = 1.0f;
    sp.top_p              = 1.0f;
    sp.top_k              = 0;
    sp.repetition_penalty = 1.3f;   // history matters: observe() order must match
    const std::vector<float> base = rows_with_argmax({3, 3, 3, 3, 3, 3});
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        // the plain loop: sample a row, observe it, next row
        Sampler          plain(sp, seed);
        std::vector<float> rows = base;
        std::vector<int> want;
        for (size_t i = 0; i < 6; ++i) {
            const int t = plain.sample(rows.data() + i * kVocab, kVocab);
            want.push_back(t);
            plain.observe(t);
        }
        // a draft equal to the plain draws is kept whole
        const Run all = walk(base, std::vector<int>(want.begin(), want.end() - 1), 100, -1, -1, sp, seed);
        CHECK(all.out == want);
        CHECK_EQ(all.w.accepted, 5);
        // a draft wrong at position 2 stops there, with the plain draws so far
        std::vector<int> bad(want.begin(), want.end() - 1);
        bad[2] = (bad[2] + 1) % static_cast<int>(kVocab);
        const Run part = walk(base, bad, 100, -1, -1, sp, seed);
        CHECK_EQ(part.w.accepted, 2);
        CHECK(part.out == std::vector<int>(want.begin(), want.begin() + 3));
    }
}
