// The MTP draft-depth cutoff (--llama-mtp-depth-max, src/exec/spec_depth.h):
// the round's draft width as the serving loop computes it, and the property
// the cutoff is allowed to have at greedy -- with no draft proposed, the
// emitted token stream is the drafting arm's.
//
// The loop site (`generate_spec_lane`, src/exec/backend_llama.cpp) hands the
// helper the round's depth `pos0 + 1` (the lane's slot tokens at the round's
// start, scope: the round, not the request), so a later, shorter request on
// the same slot drafts again.
//
// The loops at the context ceiling and at max_tokens (the spec_round_* cases):
// the plain loop and the drafting loop make their per-token decisions through
// plain_may_emit and spec_round_head (spec_depth.h) and spec_round_commit
// (verify_walk.h); the loops need a card, so plain_arm and spec_arm replay them
// on the target_at() model and a source scan holds the loops to the helpers.
// With max_tokens unset and the lane's context binding, or max_tokens binding,
// the two arms emit the same tokens, decode the last emitted one at the same
// position, keep the prompt and the answer as the lane's tokens, and the
// drafting arm makes no target decode beyond the plain arm's one a token.
// Red cases: ARCINT_SPEC_ROUND_RED=1 (a budget of one token more) fails
// spec_round_cap_binding_arms_emit_the_same_tokens and
// spec_round_lane_tokens_are_the_prompt_and_the_answer; =2 (the request ends
// before a budget-0 round) fails spec_round_verify_rows_end_where_the_plain_loop_decodes,
// spec_round_lane_tokens_are_the_prompt_and_the_answer and
// spec_round_costs_no_target_decode_beyond_the_plain_loops.
#include "config.h"
#include "exec/spec_depth.h"
#include "exec/verify_walk.h"
#include "harness.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace lgc;

namespace {

ArgParse parse(std::vector<const char*> args, Config& cfg) {
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>("arcint"));
    for (const char* a : args) argv.push_back(const_cast<char*>(a));
    return parse_args(static_cast<int>(argv.size()), argv.data(), cfg);
}

constexpr size_t kVocab = 16;

// The target's own greedy pick at position k -- a deterministic sequence, so
// the two arms of a run compare tokens and not a random draw.
int target_at(size_t k) { return static_cast<int>((k * 7 + 3) % kVocab); }

// Rows whose argmax is `target_at(k)`: row i is the target's pick at the
// position draft i stands for, so row 0 is the token after the round's
// id_last and row i is the token the walk compares draft i-1 against.
std::vector<float> rows_at(size_t emitted, size_t n_rows) {
    std::vector<float> r(n_rows * kVocab);
    for (size_t i = 0; i < n_rows; ++i)
        for (size_t v = 0; v < kVocab; ++v)
            r[i * kVocab + v] = static_cast<int>(v) == target_at(emitted + i) ? 4.0f : 0.1f * static_cast<float>(v % 5);
    return r;
}

SamplerParams greedy() {
    SamplerParams p;
    p.temperature        = 0.0f;
    p.repetition_penalty = 1.0f;
    return p;
}

struct Arm {
    std::vector<int> out;
    int              proposed = 0;   // draft tokens handed to the verify
    int              rounds   = 0;
};

// The serving loop's round arithmetic, without a context: a lane whose slot
// holds `prompt_len` tokens and emits greedily until `gen` tokens exist. The
// oracle drafter proposes the target's own pick at every second draft and a
// wrong token at the others, so the walk has to reject drafts from the target's
// row alone -- what a cutoff arm emits cannot depend on where a draft came from.
Arm run(int depth_max, size_t prompt_len, int gen, int n_draft, int budget) {
    Arm a;
    size_t emitted = 0;
    while (emitted < static_cast<size_t>(gen)) {
        // the loop's `pos0` is have.size(); the depth the context would hold
        // once id_last stands in it is one more
        const size_t depth = prompt_len + emitted;
        const int    room  = std::min(budget, gen - static_cast<int>(emitted));
        const int    n_max = spec_width(n_draft, room, depth_max, depth);
        std::vector<int> draft;
        for (int i = 0; i < n_max; ++i) {
            const int truth = target_at(emitted + static_cast<size_t>(i));
            draft.push_back(i % 2 == 1 ? (truth + 5) % static_cast<int>(kVocab) : truth);
        }
        a.proposed += static_cast<int>(draft.size());
        ++a.rounds;
        Sampler sampler(greedy(), 1);
        VerifyWalk w;
        std::vector<float> rows = rows_at(emitted, static_cast<size_t>(n_max) + 1);
        w = walk_verify(rows.data(), static_cast<size_t>(n_max) + 1, kVocab, draft, sampler, room,
                        [](int) { return false; },
                        [&](int tok, std::string&) {
                            a.out.push_back(tok);
                            return Control::Continue;
                        });
        emitted += static_cast<size_t>(w.emitted);
        if (w.done) break;
    }
    return a;
}

// One arm of a request: the lane's tokens at its end (slot_tokens_), the
// emitted tokens, the target decodes after the prompt's batches (the plain
// loop's one a token, the prompt's last included; the drafting loop's one a
// round), the highest position a target decode wrote, and the end.
struct LoopArm {
    std::vector<int> have;
    std::vector<int> out;
    int              decodes  = 0;
    long long        last_pos = -1;
    bool             length   = false;
};

// prompt ids the target never picks (target_at() stays below kVocab)
std::vector<int> prompt_of(size_t n) {
    std::vector<int> p;
    for (size_t i = 0; i < n; ++i) p.push_back(static_cast<int>(kVocab + i));
    return p;
}

// generate() after its prefill (backend_llama.cpp, the decode loop): the
// prompt's last token decoded alone at P - 1 for its logits; then sample, the
// emit check, emit, and decode the emitted token at position have
LoopArm plain_arm(int cap, size_t prompt_len, int max_tokens) {
    LoopArm a;
    a.have = prompt_of(prompt_len);
    ++a.decodes;
    a.last_pos = static_cast<long long>(prompt_len) - 1;
    Sampler            sampler(greedy(), 1);
    std::vector<float> row  = rows_at(0, 1);
    int                next = sampler.sample(row.data(), kVocab);
    while (true) {
        if (!plain_may_emit(cap, a.have.size(), max_tokens, static_cast<int>(a.out.size()))) {
            a.length = true;
            break;
        }
        a.out.push_back(next);
        sampler.observe(next, "");
        ++a.decodes;
        a.last_pos = static_cast<long long>(a.have.size());
        a.have.push_back(next);
        row  = rows_at(a.out.size(), 1);
        next = sampler.sample(row.data(), kVocab);
    }
    return a;
}

// generate_spec_lane after its prefill (all but the prompt's last token, which
// is the first round's id_last): the round head, the width, the oracle's
// drafts (run()'s: every second draft wrong), one verify of 1 + n_max rows at
// positions have .. have + n_max, the walk, the round tail
LoopArm spec_arm(int cap, size_t prompt_len, int max_tokens, int n_draft) {
    LoopArm                a;
    const std::vector<int> prompt = prompt_of(prompt_len);
    a.have.assign(prompt.begin(), prompt.end() - 1);
    int     id_last = prompt.back();
    Sampler sampler(greedy(), 1);
    while (true) {
        const SpecRoundHead head = spec_round_head(cap, a.have.size(), max_tokens, static_cast<int>(a.out.size()));
        if (head.length) {
            a.length = true;
            break;
        }
        const int        n_max = spec_width(n_draft, head.budget, 0, a.have.size() + 1);
        std::vector<int> draft;
        for (int i = 0; i < n_max; ++i) {
            const int truth = target_at(a.out.size() + static_cast<size_t>(i));
            draft.push_back(i % 2 == 1 ? (truth + 5) % static_cast<int>(kVocab) : truth);
        }
        ++a.decodes;
        a.last_pos = std::max(a.last_pos, static_cast<long long>(a.have.size()) + n_max);
        std::vector<float> rows = rows_at(a.out.size(), static_cast<size_t>(n_max) + 1);
        const VerifyWalk   w    = walk_verify(rows.data(), static_cast<size_t>(n_max) + 1, kVocab, draft, sampler,
                                              head.budget, [](int) { return false; },
                                              [&](int tok, std::string&) {
                                                  a.out.push_back(tok);
                                                  return Control::Continue;
                                              });
        spec_round_commit(a.have, id_last, draft, w);
        if (w.done) {
            a.length = w.reason == FinishReason::Length;
            break;
        }
    }
    return a;
}

// the prompt lengths of a lane of `cap` tokens: short ones and the three last
// that fit (P = cap - 1 emits nothing in either arm)
std::vector<size_t> prompt_lengths(int cap) {
    const size_t c = static_cast<size_t>(cap);
    return { 1, 2, 5, c - 3, c - 2, c - 1 };
}

std::vector<int> joined(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> r = a;
    r.insert(r.end(), b.begin(), b.end());
    return r;
}

size_t count_of(const std::string& hay, const std::string& needle) {
    size_t n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + needle.size())) ++n;
    return n;
}

}  // namespace

// Cutoff 0 is today: the width is the ceiling clipped by the emit budget, the
// same integer the loop computed before the flag existed.
TEST(mtp_depth_off_is_the_width_as_before) {
    const int ceil[]   = {0, 1, 3, 5, 7};
    const int budgets[] = {-2, 0, 1, 2, 4, 8, 64};
    for (int c : ceil)
        for (int b : budgets)
            for (size_t d : {size_t(0), size_t(1), size_t(4096), size_t(212992)}) {
                const int want = std::max(0, std::min(c, b - 1));
                CHECK_EQ(spec_width(c, b, 0, d), want);
            }
}

TEST(mtp_depth_below_the_prompt_proposes_nothing) {
    // a 900-token prompt, cutoff 512: no round ever drafts
    const Arm a = run(512, 900, 40, 5, 1000);
    CHECK_EQ(a.proposed, 0);
    CHECK_EQ(a.out.size(), size_t(40));   // one token a round, no stop
}

TEST(mtp_depth_at_the_cutoff_still_drafts_one_past_it_does_not) {
    CHECK(spec_drafting_at(512, 512));   // prompt.n_tokens() > N is the reference's rule
    CHECK(!spec_drafting_at(513, 512));
    // 500-token prompt, 5 drafts: the second draft is wrong, so a drafting
    // round emits two tokens and the depth grows by 2; the rounds at depth
    // 500, 502, .., 512 draft (a 6-row verify each), the next one does not
    const Arm a = run(512, 500, 40, 5, 1000);
    CHECK_EQ(a.proposed, 7 * 5);         // 512 - 500 in steps of 2: seven rounds
    CHECK_EQ(a.out.size(), size_t(40));
}

TEST(mtp_depth_reenters_on_a_shorter_request_same_slot) {
    // one slot, two requests: the long one is all above the cutoff, the short
    // one below it. The decision is recomputed from the round's depth, so
    // drafting comes back with the second request.
    const Arm long_req  = run(512, 900, 40, 5, 1000);
    const Arm short_req = run(512, 64, 40, 5, 1000);
    CHECK_EQ(long_req.proposed, 0);
    CHECK(short_req.proposed > 0);
    // and the slot's second request is not drafted "off" by the first one's
    CHECK(short_req.rounds < long_req.rounds);   // 6 rows a round against 1
}

TEST(mtp_depth_greedy_stream_is_the_arms_with_drafts) {
    const Arm off   = run(0, 900, 40, 5, 1000);     // today: 6-row verifies
    const Arm below = run(512, 900, 40, 5, 1000);   // cutoff under the prompt: 1-row
    CHECK(off.proposed > 0);
    CHECK_EQ(below.proposed, 0);
    CHECK_EQ(below.out.size(), size_t(40));   // one token a round, no stop
    CHECK(off.out == below.out);   // the target's own picks, draft or not
}

// The loop's depth is the round's live slot count, not a request's prompt
// length or a cached flag: the cutoff has to re-enter on a shorter request.
// source scan, as /props' KV tripwire is (the loop needs a card).
TEST(mtp_depth_reads_the_round_depth_at_the_loop_site) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    CHECK(src.find("spec_width(n_draft_, budget, mtp_depth_max_, pos0 + 1)") != std::string::npos);
}

// max_tokens unset and the lane's context binding: the plain arm emits
// cap - 1 - P tokens, and the drafting arm, at every width, the same ones
TEST(spec_round_cap_binding_arms_emit_the_same_tokens) {
    for (int cap : { 16, 33, 64 })
        for (size_t P : prompt_lengths(cap))
            for (int n_draft : { 0, 1, 3, 5 }) {
                const LoopArm plain = plain_arm(cap, P, -1);
                const LoopArm spec  = spec_arm(cap, P, -1, n_draft);
                CHECK(plain.length);
                CHECK(spec.length);
                CHECK_EQ(plain.out.size(), static_cast<size_t>(cap) - 1 - P);
                CHECK_EQ(spec.out.size(), plain.out.size());
                CHECK(spec.out == plain.out);
            }
}

// every verify row stays inside the lane's context, and the drafting arm's
// last target decode is where the plain arm's is: cap - 2 once a token was
// emitted (the prompt's last, P - 1, when none can be)
TEST(spec_round_verify_rows_end_where_the_plain_loop_decodes) {
    for (int cap : { 16, 33, 64 })
        for (size_t P : prompt_lengths(cap))
            for (int n_draft : { 0, 1, 3, 5 }) {
                const LoopArm plain = plain_arm(cap, P, -1);
                const LoopArm spec  = spec_arm(cap, P, -1, n_draft);
                CHECK(spec.last_pos <= cap - 2);
                CHECK_EQ(plain.last_pos, static_cast<long long>(cap) - 2);
                CHECK_EQ(spec.last_pos, plain.last_pos);
            }
}

// at the request's end the lane's tokens are the prompt and the emitted
// tokens -- never a token the client did not get, never one short -- with the
// context binding and with max_tokens binding (0, 1, 2, 7, 8 in a wide lane)
TEST(spec_round_lane_tokens_are_the_prompt_and_the_answer) {
    for (int cap : { 16, 33, 64 })
        for (size_t P : prompt_lengths(cap))
            for (int n_draft : { 0, 1, 3, 5 }) {
                const LoopArm plain = plain_arm(cap, P, -1);
                const LoopArm spec  = spec_arm(cap, P, -1, n_draft);
                CHECK(plain.have == joined(prompt_of(P), plain.out));
                CHECK(spec.have == joined(prompt_of(P), spec.out));
            }
    for (int max_tokens : { 0, 1, 2, 7, 8 })
        for (int n_draft : { 0, 1, 3, 5 }) {
            const LoopArm plain = plain_arm(4096, 5, max_tokens);
            const LoopArm spec  = spec_arm(4096, 5, max_tokens, n_draft);
            CHECK(spec.length);
            CHECK_EQ(plain.out.size(), static_cast<size_t>(max_tokens));
            CHECK(spec.out == plain.out);
            CHECK(plain.have == joined(prompt_of(5), plain.out));
            CHECK(spec.have == joined(prompt_of(5), spec.out));
        }
}

// a round a token (width 0) makes exactly the plain arm's target decodes, and
// drafting makes no more; with the context binding and with max_tokens binding
TEST(spec_round_costs_no_target_decode_beyond_the_plain_loops) {
    for (int cap : { 16, 33, 64 })
        for (size_t P : prompt_lengths(cap)) {
            const LoopArm plain = plain_arm(cap, P, -1);
            CHECK_EQ(plain.decodes, cap - static_cast<int>(P));
            CHECK_EQ(spec_arm(cap, P, -1, 0).decodes, plain.decodes);
            for (int n_draft : { 1, 3, 5 }) CHECK(spec_arm(cap, P, -1, n_draft).decodes <= plain.decodes);
        }
    for (int max_tokens : { 0, 1, 2, 7, 8 }) {
        const LoopArm plain = plain_arm(4096, 5, max_tokens);
        CHECK_EQ(plain.decodes, max_tokens + 1);
        CHECK_EQ(spec_arm(4096, 5, max_tokens, 0).decodes, plain.decodes);
        for (int n_draft : { 1, 3, 5 }) CHECK(spec_arm(4096, 5, max_tokens, n_draft).decodes <= plain.decodes);
    }
}

// the loops decide through the helpers above: one call site each, and none of
// their inline arithmetic left (source scan; the loops need a card)
TEST(spec_round_the_loops_decide_through_the_helpers) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    CHECK_EQ(count_of(src, "if (!plain_may_emit(cap, have.size(), in.sampler.max_tokens, stats.completion_tokens)) {"),
             size_t(1));
    CHECK_EQ(count_of(src, "const SpecRoundHead head = spec_round_head(cap, have.size(), in.sampler.max_tokens, "
                           "stats.completion_tokens);"),
             size_t(1));
    CHECK_EQ(count_of(src, "spec_round_commit(have, id_last, draft, w);"), size_t(1));
    CHECK_EQ(count_of(src, "static_cast<int>(have.size()) + 1 >= cap"), size_t(0));
    CHECK_EQ(count_of(src, "cap - static_cast<int>(have.size()) - 2"), size_t(0));
    CHECK_EQ(count_of(src, "have.push_back(id_last);"), size_t(0));
}

// The flag: 0 default (today), a token count past --llama-mtp, and its refusals
TEST(mtp_depth_flag_defaults_off_and_needs_mtp) {
    Config cfg;
    CHECK(parse({"--gguf", "/m/q.gguf", "--llama-mtp", "5"}, cfg).ok);
    CHECK_EQ(cfg.llama_mtp_depth_max, 0);
    Config c2;
    CHECK(parse({"--gguf", "/m/q.gguf", "--llama-mtp", "5", "--llama-mtp-depth-max", "32768"}, c2).ok);
    CHECK_EQ(c2.llama_mtp_depth_max, 32768);
    Config c3;
    CHECK(!parse({"--gguf", "/m/q.gguf", "--llama-mtp", "5", "--llama-mtp-depth-max", "-1"}, c3).ok);
    Config c4;
    CHECK(!parse({"--gguf", "/m/q.gguf", "--llama-mtp", "5", "--llama-mtp-depth-max", "x"}, c4).ok);
    Config c5;
    CHECK(!parse({"--gguf", "/m/q.gguf", "--llama-mtp-depth-max", "32768"}, c5).ok);   // needs the drafter
}
