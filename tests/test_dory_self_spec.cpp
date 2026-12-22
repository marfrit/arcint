// Unit tests for Dory self-speculative loop drafting
// (contrib/llama.cpp/drafts/dory-self-spec-prototype.h).
#include <cstdint>
#include <string>
#include <vector>

#include "../contrib/llama.cpp/drafts/dory-self-spec-prototype.h"
#include "harness.h"

using namespace lgc;

namespace {

std::vector<float> one_hot(size_t vocab, int best) {
    std::vector<float> row(vocab, -10.0f);
    if (best >= 0 && static_cast<size_t>(best) < vocab) {
        row[static_cast<size_t>(best)] = 10.0f;
    }
    return row;
}

Sampler greedy_sampler() {
    SamplerParams p;
    p.temperature        = 0.0f;
    p.repetition_penalty = 1.0f;
    return Sampler(p, 0);
}

}  // namespace

TEST(dory_self_spec_rejects_non_last_loop_and_bad_bounds) {
    DorySelfSpecConfig cfg;
    cfg.last_loop    = false;
    cfg.draft_loops  = 1;
    cfg.target_loops = 4;
    cfg.draft_k      = 3;
    CHECK(!dory_self_spec_eligible(cfg));

    cfg.last_loop   = true;
    cfg.draft_loops = 4;
    CHECK(!dory_self_spec_eligible(cfg));

    cfg.draft_loops = 0;
    CHECK(!dory_self_spec_eligible(cfg));

    cfg.draft_loops  = 2;
    cfg.target_loops = 4;
    CHECK(dory_self_spec_eligible(cfg));
}

TEST(dory_self_spec_all_drafts_accepted_and_loops_restored) {
    constexpr size_t vocab = 16;
    DorySelfSpecConfig cfg{ /*draft_loops=*/1, /*target_loops=*/4, /*draft_k=*/3, /*last_loop=*/true };

    std::vector<uint32_t> loop_calls;
    std::vector<int32_t>  rollbacks;
    uint32_t              cur_loops = 4;

    // Draft proposes [5, 6, 7]; target confirms [5, 6, 7, 8].
    const int draft_seq[3]  = { 5, 6, 7 };
    const int target_seq[4] = { 5, 6, 7, 8 };

    DorySelfSpecCallbacks cb;
    cb.set_loops = [&](uint32_t l) {
        loop_calls.push_back(l);
        cur_loops = l;
        return true;
    };
    cb.decode_one = [&](int /*tok*/, int32_t pos, std::vector<float>& logits) {
        CHECK_EQ(cur_loops, uint32_t{1});
        logits = one_hot(vocab, draft_seq[pos - 2]);
        return true;
    };
    cb.verify_batch = [&](const std::vector<int>& toks, int32_t pos0, std::vector<float>& all_logits) {
        CHECK_EQ(cur_loops, uint32_t{4});
        CHECK_EQ(pos0, int32_t{2});
        CHECK_EQ(toks.size(), size_t{4});
        CHECK_EQ(toks[0], 4);
        CHECK_EQ(toks[1], 5);
        CHECK_EQ(toks[2], 6);
        CHECK_EQ(toks[3], 7);
        all_logits.clear();
        for (int t : target_seq) {
            auto r = one_hot(vocab, t);
            all_logits.insert(all_logits.end(), r.begin(), r.end());
        }
        return true;
    };
    cb.rollback_kv = [&](int32_t from) { rollbacks.push_back(from); };

    std::vector<int> have{ 1, 2 };
    int              id_last = 4;
    std::vector<int> emitted;
    Sampler          sampler = greedy_sampler();
    VerifyWalk       w;

    const bool ok = dory_self_spec_round(
        cfg, cb, have, id_last, vocab, sampler, /*budget=*/10,
        [](int t) { return t == 0; },
        [&](int t, std::string&) {
            emitted.push_back(t);
            return Control::Continue;
        },
        w);

    CHECK(ok);
    CHECK_EQ(w.accepted, 3);
    CHECK_EQ(w.emitted, 4);
    CHECK_EQ(id_last, 8);
    CHECK_EQ(have.size(), size_t{6});  // [1, 2, 4, 5, 6, 7]
    CHECK_EQ(cur_loops, uint32_t{4});
    CHECK_EQ(emitted.size(), size_t{4});
    CHECK_EQ(emitted[0], 5);
    CHECK_EQ(emitted[3], 8);
    CHECK_EQ(rollbacks.size(), size_t{2});
    CHECK_EQ(rollbacks[0], int32_t{2});  // drop draft tail before verify
    CHECK_EQ(rollbacks[1], int32_t{6});  // drop rejected tail (none here)
}

TEST(dory_self_spec_partial_reject_rolls_back_and_keeps_target_token) {
    constexpr size_t vocab = 16;
    DorySelfSpecConfig cfg{ /*draft_loops=*/2, /*target_loops=*/4, /*draft_k=*/3, /*last_loop=*/true };
    uint32_t cur_loops = 4;
    std::vector<int32_t> rollbacks;

    // Draft proposes [5, 6, 7]; target emits [5, 9, ...], rejecting 6 & 7.
    const int draft_seq[3]  = { 5, 6, 7 };
    const int target_seq[4] = { 5, 9, 10, 11 };

    DorySelfSpecCallbacks cb;
    cb.set_loops = [&](uint32_t l) {
        cur_loops = l;
        return true;
    };
    cb.decode_one = [&](int /*tok*/, int32_t pos, std::vector<float>& logits) {
        logits = one_hot(vocab, draft_seq[pos - 1]);
        return true;
    };
    cb.verify_batch = [&](const std::vector<int>& /*toks*/, int32_t /*pos0*/, std::vector<float>& all_logits) {
        all_logits.clear();
        for (int t : target_seq) {
            auto r = one_hot(vocab, t);
            all_logits.insert(all_logits.end(), r.begin(), r.end());
        }
        return true;
    };
    cb.rollback_kv = [&](int32_t from) { rollbacks.push_back(from); };

    std::vector<int> have{ 1 };
    int              id_last = 3;
    std::vector<int> emitted;
    Sampler          sampler = greedy_sampler();
    VerifyWalk       w;

    CHECK(dory_self_spec_round(
        cfg, cb, have, id_last, vocab, sampler, /*budget=*/10,
        [](int t) { return t == 0; },
        [&](int t, std::string&) {
            emitted.push_back(t);
            return Control::Continue;
        },
        w));

    CHECK_EQ(w.accepted, 1);
    CHECK_EQ(w.emitted, 2);
    CHECK_EQ(emitted[0], 5);
    CHECK_EQ(emitted[1], 9);
    CHECK_EQ(id_last, 9);
    CHECK_EQ(have.size(), size_t{3});  // [1, 3, 5]
    CHECK_EQ(rollbacks.back(), int32_t{3});
    CHECK_EQ(cur_loops, uint32_t{4});
}

TEST(dory_self_spec_guard_restores_loops_on_draft_failure) {
    constexpr size_t vocab = 16;
    DorySelfSpecConfig cfg{ /*draft_loops=*/1, /*target_loops=*/4, /*draft_k=*/3, /*last_loop=*/true };
    uint32_t cur_loops = 4;
    int32_t  last_rb   = -1;

    DorySelfSpecCallbacks cb;
    cb.set_loops = [&](uint32_t l) {
        cur_loops = l;
        return true;
    };
    cb.decode_one = [&](int /*tok*/, int32_t /*pos*/, std::vector<float>& /*logits*/) {
        return false;  // simulate decode error mid-draft
    };
    cb.verify_batch = [&](const std::vector<int>&, int32_t, std::vector<float>&) { return false; };
    cb.rollback_kv  = [&](int32_t from) { last_rb = from; };

    std::vector<int> have{ 1, 2, 3 };
    int              id_last = 4;
    Sampler          sampler = greedy_sampler();
    VerifyWalk       w;

    const bool ok = dory_self_spec_round(
        cfg, cb, have, id_last, vocab, sampler, /*budget=*/10,
        [](int t) { return t == 0; },
        [](int, std::string&) { return Control::Continue; },
        w);

    CHECK(!ok);
    CHECK_EQ(cur_loops, uint32_t{4});  // RAII guard restored target_loops
    CHECK_EQ(last_rb, int32_t{3});     // KV rolled back to pos0
}
