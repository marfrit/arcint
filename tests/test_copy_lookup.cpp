// Lossless CPU N-gram copy-lookup drafter (src/exec/copy_lookup.h) and CLI config.
#include "config.h"
#include "exec/copy_lookup.h"
#include "harness.h"

#include <chrono>
#include <numeric>
#include <vector>

using namespace lgc;

TEST(copy_lookup_basic_4gram_match_and_continuation) {
    CopyLookupLane lane(4);
    std::vector<int> prompt = { 10, 20, 30, 40, 50, 60, 70, 80, 90, 99, 100, 10, 20, 30 };
    lane.feed(prompt.data(), prompt.size(), 0);

    std::vector<int> out;
    const size_t n = lane.draft(40, prompt.size(), 4, out);
    CHECK_EQ(n, 4u);
    CHECK(out == std::vector<int>({ 50, 60, 70, 80 }));
}

TEST(copy_lookup_prefers_most_recent_occurrence) {
    CopyLookupLane lane(4);
    std::vector<int> hist = {
        1, 2, 3, 4, 100, 101, 102,
        9, 9,
        1, 2, 3, 4, 200, 201, 202,
        8, 8,
        1, 2, 3
    };
    lane.feed(hist.data(), hist.size(), 0);

    std::vector<int> out;
    CHECK(lane.draft(4, hist.size(), 8, out) >= 3u);
    CHECK_EQ(out[0], 200);
    CHECK_EQ(out[1], 201);
    CHECK_EQ(out[2], 202);
}

TEST(copy_lookup_rollback_restores_previous_match) {
    CopyLookupLane lane(4);
    std::vector<int> base = { 1, 2, 3, 4, 100, 101, 102, 50, 51 };
    lane.feed(base.data(), base.size(), 0);

    std::vector<int> spec = { 1, 2, 3, 4, 200, 201 };
    lane.feed(spec.data(), spec.size(), base.size());
    CHECK_EQ(lane.size(), base.size() + spec.size());

    lane.truncate(base.size());
    CHECK_EQ(lane.size(), base.size());

    std::vector<int> q = { 1, 2, 3 };
    lane.feed(q.data(), q.size(), base.size());
    std::vector<int> out;
    CHECK_EQ(lane.draft(4, lane.size(), 3, out), 3u);
    CHECK(out == std::vector<int>({ 100, 101, 102 }));
}

TEST(copy_lookup_miss_and_short_history_return_empty) {
    CopyLookupLane lane(4);
    std::vector<int> short_h = { 1, 2 };
    lane.feed(short_h.data(), short_h.size(), 0);
    std::vector<int> out = { 999 };
    CHECK_EQ(lane.draft(3, lane.size(), 8, out), 0u);
    CHECK(out.empty());

    std::vector<int> more = { 3, 4, 5, 6, 7, 8 };
    lane.feed(more.data(), more.size(), short_h.size());
    CHECK_EQ(lane.draft(99, lane.size(), 8, out), 0u);
    CHECK(out.empty());
}

TEST(copy_lookup_state_checkpoint_and_overlay_roundtrip) {
    CopyLookupLane lane(4);
    std::vector<int> hist = { 11, 22, 33, 44, 55, 66, 77, 11, 22, 33 };
    lane.feed(hist.data(), hist.size(), 0);

    const Bytes saved = lane.save_state(hist.size());
    CHECK(!saved.empty());

    CopyLookupLane restored(4);
    CHECK(restored.load_state(hist.size(), saved));
    CHECK(restored.tokens() == hist);

    std::vector<int> out;
    CHECK_EQ(restored.draft(44, hist.size(), 3, out), 3u);
    CHECK(out == std::vector<int>({ 55, 66, 77 }));

    CHECK(!restored.load_state(hist.size() - 1, saved));

    const Bytes inner  = { 1, 2, 3, 4, 5 };
    const Bytes packed = pack_copy_overlay_state(inner, saved);
    Bytes u_in, u_cp;
    CHECK(unpack_copy_overlay_state(packed, u_in, u_cp));
    CHECK(u_in == inner);
    CHECK(u_cp == saved);
}

TEST(copy_lookup_o1_latency_at_256k_context) {
    CopyLookupLane lane(4);
    constexpr size_t N = 262144;
    std::vector<int> big(N);
    std::iota(big.begin(), big.end(), 1000);
    big[100000] = 7;
    big[100001] = 8;
    big[100002] = 9;
    big[100003] = 10;
    big[100004] = 42;
    big[100005] = 43;
    big[N - 3]  = 7;
    big[N - 2]  = 8;
    big[N - 1]  = 9;
    lane.feed(big.data(), big.size(), 0);

    std::vector<int> out;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t got = lane.draft(10, big.size(), 64, out);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    CHECK_EQ(got, 64u);
    CHECK_EQ(out[0], 42);
    CHECK_EQ(out[1], 43);
    CHECK(us < 1000);
}

TEST(copy_lookup_cli_config_parsing_and_bounds) {
    {
        const char* argv[] = { "arcint", "--gguf", "m.gguf", "--llama-copy-lookup", "64" };
        Config cfg;
        auto r = parse_args(5, const_cast<char**>(argv), cfg);
        CHECK(r.ok);
        CHECK_EQ(cfg.llama_copy_lookup, 64);
        CHECK_EQ(cfg.llama_copy_lookup_ngram, 4);
        CHECK_EQ(cfg.llama_copy_lookup_min, 1);
    }
    {
        const char* argv[] = { "arcint", "--gguf", "m.gguf", "--llama-dflash-gguf", "d.gguf",
                               "--llama-copy-lookup", "64", "--llama-copy-lookup-ngram", "4" };
        Config cfg;
        auto r = parse_args(9, const_cast<char**>(argv), cfg);
        CHECK(r.ok);
        CHECK_EQ(cfg.llama_copy_lookup, 64);
        CHECK_EQ(cfg.llama_copy_lookup_min, 4);
    }
    {
        const char* argv[] = { "arcint", "--gguf", "m.gguf", "--llama-copy-lookup", "128" };
        Config cfg;
        auto r = parse_args(5, const_cast<char**>(argv), cfg);
        CHECK(!r.ok);
    }
    {
        const char* argv[] = { "arcint", "--stub", "--llama-copy-lookup", "16" };
        Config cfg;
        auto r = parse_args(4, const_cast<char**>(argv), cfg);
        CHECK(!r.ok);
    }
}
