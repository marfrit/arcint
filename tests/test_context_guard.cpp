// feyntalk W3.4 — the context guard. One turn can think itself out of its
// context before the between-turn compaction can act; the sampler owns the
// reserve and forces the think-block's closer through the loop guard's own
// forced-closer seam. Synthetic rows, no card, no tokenizer.
//
// Every case here is sampler-level or reporting-level on purpose: the stub
// backend runs no sampler, so the arithmetic and the forced draw are tested
// where they live (src/core/sampler.cpp) and the event/counter plumbing where
// it is mapped (src/api/generate.cpp, responses_stream.cpp).
#include "api/generate.h"
#include "api/handlers.h"
#include "config.h"
#include "core/chat.h"
#include "core/reasoning.h"
#include "core/sampler.h"
#include "core/sampling.h"
#include "exec/backend.h"
#include "exec/verify_walk.h"
#include "harness.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

using namespace lgc;

namespace {

SamplerParams ctx_params() {
    SamplerParams p;
    p.temperature        = 0.0f;
    p.top_k              = 0;
    p.top_p              = 1.0f;
    p.repetition_penalty = 1.0f;
    p.loop_guard         = LoopGuardMode::Off;
    // A vocabulary where the closer is one special token and the template
    // opened the block (the agent's shape). The opener has no id.
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    p.think_ids.eog        = {0};
    p.think_ids.close_ids  = {5};
    p.think_ids.close_tags = {pairs[0].second};
    p.think_ids.open_tags  = {pairs[0].first};
    return p;
}

std::vector<float> row_with_argmax(int id, size_t vocab = 8) {
    std::vector<float> r(vocab, -1.0f);
    r[static_cast<size_t>(id)] = 5.0f;
    return r;
}

// A decode step as the plain loop makes it: sample, then emit and observe.
int drive(Sampler& s, int fallback_id = 2, std::string_view piece = {}) {
    std::vector<float> l = row_with_argmax(fallback_id);
    const int id = s.sample(l.data(), l.size());
    s.observe(id, piece);
    return id;
}

ArgParse run(std::vector<const char*> args, Config& cfg) {
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>("arcint"));
    for (const char* a : args) argv.push_back(const_cast<char*>(a));
    return parse_args(static_cast<int>(argv.size()), argv.data(), cfg);
}

class UnusedTokenizer final : public Tokenizer {
public:
    std::vector<int> encode(std::string_view) override { return {}; }
    std::string      decode(const std::vector<int>&) override { return {}; }
    std::string      decode_one(int) override { return {}; }
    int              eos_id() const override { return 0; }
};

// /props reads status() and template_caps(); nothing else is called.
class PropsBackend final : public Backend {
public:
    ModelStatus st;
    const ModelStatus& status() const override { return st; }
    Tokenizer&          tokenizer() override { return tok_; }
    std::string         render_chat(const ChatRequest&) const override { return {}; }
    FinishReason generate(const GenerationInput&, int, const TokenCallback&,
                          GenerationStats&) override {
        return FinishReason::Stop;
    }

private:
    UnusedTokenizer tok_;
};

class AllowOnly final : public TokenConstraint {
public:
    explicit AllowOnly(int only) : only_(only) {}
    bool allows(int token) override { return token == only_; }
    void mask(float* logits, size_t vocab) override {
        for (size_t i = 0; i < vocab; ++i)
            if (i != static_cast<size_t>(only_)) logits[i] = -INFINITY;
    }
    void accept(int) override {}
    int rejections() const { return 0; }

private:
    int only_;
};

}  // namespace

// The thinking budget: the same seam, a limit in tokens a turn. A long reasoning
// that never repeats is what the loop guard cannot see.
TEST(think_turn_budget_is_the_tighter_limit) {
    CHECK_EQ(think_turn_budget(4096, 100, 0, 50), 50);      // the budget alone
    CHECK_EQ(think_turn_budget(4096, 100, 256, 0), 3740);   // the reserve alone
    CHECK_EQ(think_turn_budget(4096, 100, 256, 50), 50);    // the budget is tighter
    CHECK_EQ(think_turn_budget(4096, 4000, 256, 50), -160); // the context is
}

TEST(a_think_budget_forces_the_closer_after_its_tokens) {
    SamplerParams p = ctx_params();
    p.think_budget = 3;
    Sampler s(p, 1);
    s.set_prompt({1, 2});
    s.set_think_ctx_budget(p.think_budget);
    s.start_in_think_block(true);
    CHECK_EQ(drive(s), 2);
    CHECK_EQ(drive(s), 2);
    CHECK_EQ(drive(s), 2);
    CHECK_EQ(drive(s), 5);   // the closer, by id, instead of the row's argmax
}

TEST(a_think_budget_is_not_a_context_guard_close) {
    SamplerParams p = ctx_params();
    p.think_budget = 2;
    Sampler s(p, 1);
    s.set_prompt({1, 2});
    s.set_think_ctx_budget(2, true);
    s.start_in_think_block(true);
    drive(s);
    drive(s);
    CHECK_EQ(drive(s), 5);
    CHECK_EQ(s.loop_guard_counts().think_closes, 1);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);
}

TEST(a_context_limit_still_closes_as_the_context_guard) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 8;
    p.think_budget = 900;
    Sampler s(p, 1);
    s.set_prompt({1, 2});
    s.set_think_ctx_budget(1, false);    // the context is the tighter limit
    s.start_in_think_block(true);
    drive(s);
    CHECK_EQ(drive(s), 5);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
    CHECK_EQ(s.loop_guard_counts().think_closes, 0);
}

TEST(a_think_budget_counts_nothing_with_the_switch_off) {
    SamplerParams p = ctx_params();
    p.think_budget = 0;
    p.think_eog_mask = true;             // the block is tracked, the budget is not on
    Sampler s(p, 1);
    s.set_prompt({1, 2});
    s.set_think_ctx_budget(1);
    s.start_in_think_block(true);
    for (int i = 0; i < 16; ++i) CHECK_EQ(drive(s), 2);
    CHECK_EQ(s.think_ctx_remaining(), -1);
}

TEST(a_think_budget_leaves_the_answer_alone) {
    // The closer is forced at the budget; what follows is never closed again.
    SamplerParams p = ctx_params();
    p.think_budget = 1;
    Sampler s(p, 1);
    s.set_prompt({1, 2});
    s.set_think_ctx_budget(1, true);
    s.start_in_think_block(true);
    drive(s);
    std::vector<float> l = row_with_argmax(2);
    const int closer = s.sample(l.data(), l.size());
    CHECK_EQ(closer, 5);
    s.observe(closer, think_tag_pairs(ChatDialect::Qwen)[0].second);
    for (int i = 0; i < 8; ++i) CHECK_EQ(drive(s), 2);
    CHECK_EQ(s.loop_guard_counts().think_closes, 1);
}

TEST(a_think_budget_does_not_spend_itself_on_the_opener) {
    // A block the model opens itself: the opener is a marker, not reasoning, so
    // a budget of 1 is one reasoning token and then the forced closer. With the
    // opener spending the budget the block closed EMPTY, and the model reasoned
    // on in a second block the once-per-turn latch leaves unbounded -- a turn
    // with a budget of 1 and thousands of reasoning tokens (measured on the
    // Inkling-2 answer gate, both backends).
    SamplerParams p = ctx_params();
    p.think_budget = 1;
    p.think_ids.open_close_ids = {{6, 5}};   // the model opens with id 6, closes with 5
    Sampler s(p, 1);
    s.set_prompt({1, 2});
    s.set_think_ctx_budget(1, true);
    s.start_in_think_block(false);          // the template did NOT open the block

    std::vector<float> l = row_with_argmax(6);
    CHECK_EQ(s.sample(l.data(), l.size()), 6);
    s.observe(6, "opened");
    CHECK(s.think_block_open());
    CHECK_EQ(s.think_ctx_remaining(), 1);   // the opener is not a reasoning token
    CHECK_EQ(drive(s), 2);                  // the one reasoning token the budget allows
    CHECK_EQ(s.think_ctx_remaining(), 0);
    CHECK_EQ(drive(s), 5);                  // the closer, forced
    CHECK_EQ(s.loop_guard_counts().think_closes, 1);
    CHECK(!s.think_block_open());
}

TEST(think_budget_flag_and_request_field) {
    Config cfg;
    CHECK(run({"--stub", "--think-budget", "20000"}, cfg).ok);
    CHECK_EQ(cfg.think_budget, 20000);
    Config neg;
    CHECK(!run({"--stub", "--think-budget", "-1"}, neg).ok);

    SamplerOverrides o;
    SamplerParams p;
    o.think_budget = -1;
    CHECK(sampler_apply(p, o).has_value());     // refused
    p.think_budget = 900;                       // the operator's
    o.think_budget = 0;                         // the request turns it off
    CHECK(!sampler_apply(p, o).has_value());
    CHECK_EQ(p.think_budget, 0);
    o.think_budget = 64;
    CHECK(!sampler_apply(p, o).has_value());
    CHECK_EQ(p.think_budget, 64);
    // A value past int32 is refused, never wrapped into a tiny budget.
    const nlohmann::json huge = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "x"}}})},
                                 {"think_budget", 4294967297LL}};
    ChatRequest req;
    CHECK(parse_chat_request(huge, req).has_value());
    const nlohmann::json ok = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "x"}}})},
                               {"think_budget", 64}};
    ChatRequest req2;
    CHECK(!parse_chat_request(ok, req2).has_value());
    CHECK_EQ(*req2.sampler.think_budget, 64);
}

// 1. The budget arithmetic. The sampler gets n_ctx - prompt_tokens - reserve
// at request start and counts it down per EMITTED token inside the block; a
// speculative chain the verify walk accepts is the tokens it observes, so each
// draft counts once, not per proposed row.
TEST(context_guard_budget_arithmetic_counts_accepted_drafts_once) {
    CHECK_EQ(think_ctx_budget(4096, 100, 256), 3740);
    CHECK_EQ(think_ctx_budget(4096, 4000, 256), -160);   // prompt inside the reserve
    CHECK_EQ(think_ctx_budget(4096, 4, 0), 4092);        // arithmetic only: reserve 0 is off

    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 8;
    Sampler s(p, 1);
    s.set_prompt({1, 2, 3, 4});
    s.set_think_ctx_budget(think_ctx_budget(64, 4, 8));   // 52
    s.start_in_think_block(true);
    CHECK_EQ(s.think_ctx_remaining(), 52);

    for (int i = 0; i < 5; ++i) drive(s);
    CHECK_EQ(s.think_ctx_remaining(), 47);   // five emitted reasoning tokens

    // Three accepted drafts in one verify chain: the walk observes each emitted
    // token once, so the budget moves by three, not by the step or the drafts.
    const int rows_n = 3;
    std::vector<float> rows(static_cast<size_t>(rows_n) * 8);
    for (int r = 0; r < rows_n; ++r) {
        std::vector<float> one = row_with_argmax(2);
        for (size_t i = 0; i < one.size(); ++i) rows[static_cast<size_t>(r) * 8 + i] = one[i];
    }
    const std::vector<int> draft = {2, 2, 2};
    const VerifyWalk w = walk_verify(rows.data(), static_cast<size_t>(rows_n), 8, draft, s, 32,
                                     [](int) { return false; }, [](int, std::string&) { return Control::Continue; });
    CHECK_EQ(w.emitted, 3);
    CHECK_EQ(w.accepted, 3);
    CHECK_EQ(s.think_ctx_remaining(), 44);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);
}

// 2. The forced close fires exactly when the budget reaches 0, under the
// agent's think-block mask (--think-eog-mask). The forced token is returned
// before the mask is applied, so a row whose argmax is an EOG the mask removes
// still yields the closer; the mask never fights it (review B3).
TEST(context_guard_forced_close_fires_at_budget_zero_with_the_think_mask) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 32;
    p.think_eog_mask    = true;
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(5);
    s.start_in_think_block(true);

    for (int i = 0; i < 5; ++i) {
        // Rows whose argmax is the EOG id 0: the mask kills it while the block
        // is open, so the drawn token is 2. The budget still counts 2.
        std::vector<float> l(8, -1.0f);
        l[0] = 5.0f;
        l[2] = 1.0f;
        const int id = s.sample(l.data(), l.size());
        CHECK_EQ(id, 2);
        s.observe(id);
        CHECK_EQ(s.think_ctx_remaining(), 5 - (i + 1));
    }
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);

    // Budget 0: the next draw is the closer id, before the mask touches the row.
    std::vector<float> l(8, -1.0f);
    l[0] = 5.0f;
    l[2] = 1.0f;
    CHECK_EQ(s.sample(l.data(), l.size()), 5);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
    s.observe(5);
    CHECK(!s.think_block_open());   // the answer flows now
}

// 3. The same forced close with the mask off and the door ladder open (the
// coder's shape). The door's mask is applied inside sample(), after the forced
// return, so a row whose argmax is a door-masked newline still yields the
// closer.
TEST(context_guard_forced_close_fires_with_the_door_ladder_and_no_think_mask) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve    = 16;
    p.think_eog_mask       = false;
    p.loop_guard           = LoopGuardMode::Ladder;
    p.loop_guard_window    = 2;
    p.loop_guard_threshold = 0.5f;
    p.loop_guard_door_grace = 1000;   // no nudge/slap before the reserve fires
    p.loop_guard_door_ids  = {4};
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(4);
    s.start_in_think_block(true);

    const std::string line = "reasoning line: the same plan again and again, unchanged\n";
    s.observe(1, line);   // first counted line
    s.observe(1, line);   // second: share 1.0, the door opens
    CHECK_EQ(s.loop_guard_counts().detections, 1);
    CHECK_EQ(s.think_ctx_remaining(), 2);

    s.observe(2);
    s.observe(2);
    CHECK_EQ(s.think_ctx_remaining(), 0);

    std::vector<float> l(8, -1.0f);
    l[4] = 5.0f;   // the door would mask this newline token
    l[2] = 1.0f;
    CHECK_EQ(s.sample(l.data(), l.size()), 5);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
    CHECK_EQ(s.loop_guard_counts().slaps, 0);   // no loop rung fired
    s.observe(5, "closed");
    CHECK_EQ(s.loop_guard_counts().self_closes, 0);   // a forced close is not a self-close
}

// 4. After a forced close with --tool-grammar, the answer is grammatical: the
// constraint was dormant while the block was open and is live once the closer
// has closed it, so a tool call inside the reserve still parses.
TEST(context_guard_grammar_constrains_the_answer_after_the_forced_close) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 8;
    p.tool_grammar      = true;
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(3);
    s.start_in_think_block(true);

    AllowOnly grammar(7);
    s.set_constraint(&grammar);
    s.observe(2);
    s.observe(2);
    // While thinking the grammar is dormant, so the row's own argmax comes.
    std::vector<float> l = row_with_argmax(6);
    const int dormant = s.sample(l.data(), l.size());
    CHECK_EQ(dormant, 6);
    s.observe(dormant);   // the budget reaches 0: the next draw is forced

    std::vector<float> l2 = row_with_argmax(2);
    const int closer = s.sample(l2.data(), l2.size());
    CHECK_EQ(closer, 5);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
    s.observe(closer);   // content: the grammar accepts the closer and triggers

    // The answer row's argmax (6) is outside the grammar; the sampler redraws
    // into the allowed id, exactly as before the guard existed.
    std::vector<float> l3 = row_with_argmax(6);
    CHECK_EQ(s.sample(l3.data(), l3.size()), 7);
}

// 5. A text-closer family has no closer id to force. The guard copies the
// slap's behaviour there: no forced token, one counter and one warn saying so.
TEST(context_guard_text_closer_family_forces_nothing_and_says_so) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 8;
    p.think_ids.close_ids.clear();   // the closer is text, not one id
    p.think_ids.open_close_ids.clear();
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(2);
    s.start_in_think_block(true);

    s.observe(2);
    s.observe(2);
    CHECK_EQ(s.think_ctx_remaining(), 0);
    const int id = drive(s);   // no closer to force: the draw stands
    CHECK_EQ(id, 2);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);
    CHECK_EQ(s.loop_guard_counts().ctx_no_closer, 1);
    CHECK(s.think_block_open());   // the block is still open; the guard gave up
}

// 6. A prompt already inside the reserve (n_ctx - prompt_tokens <= reserve):
// the closer is forced at the first thinking token, so thinking is skipped and
// the model answers inside what is left. No refusal.
TEST(context_guard_prompt_inside_the_reserve_forces_at_the_first_token) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 256;
    Sampler s(p, 1);
    s.set_prompt(std::vector<int>(200, 1));
    s.set_think_ctx_budget(think_ctx_budget(256, 200, 256));   // -200
    s.start_in_think_block(true);

    std::vector<float> l = row_with_argmax(2);
    const int first = s.sample(l.data(), l.size());
    CHECK_EQ(first, 5);   // the closer, no thinking token emitted
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
    CHECK_EQ(s.loop_guard_counts().ctx_forced_index, 0);
    s.observe(5);
    CHECK(!s.think_block_open());
}

// 7. Reserve 0 is the switch off: a handed budget is ignored (never stored),
// no counter moves, no token is forced -- today's behaviour exactly.
TEST(context_guard_reserve_zero_is_off) {
    CHECK_EQ(think_ctx_budget(256, 10, 0), 246);
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 0;
    p.think_eog_mask    = true;   // the agent's shape, so the block is tracked
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(0);   // ignored: reserve 0 is off
    s.start_in_think_block(true);
    CHECK_EQ(s.think_ctx_remaining(), -1);
    for (int i = 0; i < 50; ++i) CHECK_EQ(drive(s), 2);
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);
    CHECK_EQ(s.loop_guard_counts().ctx_no_closer, 0);
    CHECK(s.think_block_open());
}

// 8. The counters reach the stats consumers: the loop-guard object (chat and
// Responses) and the slot line. The chat route has no context event.
TEST(context_guard_counters_reach_the_object_and_the_line) {
    GenerationStats st;
    st.loop_context_closes    = 1;
    st.loop_context_no_closer = 0;
    st.loop_context_token_index = 17;
    const nlohmann::json j = api::loop_guard_json(st);
    CHECK(j.contains("context_closes"));
    if (j.contains("context_closes")) CHECK_EQ(j.at("context_closes").get<int>(), 1);
    CHECK(j.contains("context_no_closer"));
    if (j.contains("context_no_closer")) CHECK_EQ(j.at("context_no_closer").get<int>(), 0);
    const std::string line = api::decode_suffix_for(st);
    CHECK(line.find("context guard") != std::string::npos);
    CHECK(line.find("closed 1") != std::string::npos);

    GenerationStats plain;
    CHECK(api::decode_suffix_for(plain).find("context guard") == std::string::npos);
}

// 9. The operator flag parses, validates, travels into the sampler defaults and
// is named in /props.
TEST(context_guard_flag_parses_and_reaches_props) {
    Config cfg;
    std::vector<const char*> args = {"--stub", "--think-ctx-reserve", "256"};
    CHECK(run(args, cfg).ok);
    CHECK_EQ(cfg.think_ctx_reserve, 256);

    Config plain;
    CHECK(run({"--stub"}, plain).ok);
    CHECK_EQ(plain.think_ctx_reserve, 0);

    Config bad;
    CHECK(!run({"--stub", "--think-ctx-reserve", "-1"}, bad).ok);

    SamplerDefaults d;
    CHECK(!apply_operator_defaults(cfg, d).has_value());
    CHECK_EQ(d.think_ctx_reserve, 256);
    CHECK(d.provenance == "operator");

    PropsBackend backend;
    backend.st.id        = "model.gguf";
    backend.st.served_id = backend.st.id;
    backend.st.loaded    = true;
    backend.st.n_ctx     = 4096;
    backend.st.sampler_defaults = d;   // what the load path serves
    api::SlotPool slots(1);
    api::Context  ctx{&cfg, &backend, &slots};
    const nlohmann::json p = api::props(ctx);
    const nlohmann::json sd = p.at("sampler_defaults");
    CHECK(sd.contains("think_ctx_reserve"));
    if (sd.contains("think_ctx_reserve")) CHECK_EQ(sd.at("think_ctx_reserve").get<int>(), 256);
    CHECK(sd.contains("think_budget"));
}

// -------------------------------------------------- W3.4b review findings
namespace {
std::string repeated_reasoning_line() {
    return "reasoning line: the same plan again and again and again, unchanged\n";
}
}  // namespace

// F1 (blocking): a pending context-guard force must not survive a close by the
// slap. The budget reaches 0 in the SAME observe() whose counted line trips
// the lane; the slap's closer is drawn next, closes the block, and the guard
// must not put a second closer into the answer (nor into the tool grammar).
TEST(context_guard_pending_force_does_not_survive_a_slap_close) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve    = 8;
    p.loop_guard           = LoopGuardMode::Slap;
    p.loop_guard_window    = 2;
    p.loop_guard_threshold = 0.5f;
    p.loop_guard_match     = LoopGuardMatch::Exact;
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(2);
    s.start_in_think_block(true);

    const std::string line = repeated_reasoning_line();
    s.observe(1, line);   // first counted line; budget 2 -> 1
    s.observe(1, line);   // second line: share 1.0, the slap arms AND the budget hits 0
    CHECK_EQ(s.loop_guard_counts().slaps, 1);
    CHECK_EQ(s.think_ctx_remaining(), 0);

    std::vector<float> l = row_with_argmax(3);
    CHECK_EQ(s.sample(l.data(), l.size()), 5);   // the slap's closer
    s.observe(5, "closed");
    CHECK(!s.think_block_open());

    std::vector<float> l2 = row_with_argmax(3);
    CHECK_EQ(s.sample(l2.data(), l2.size()), 3);   // NOT the closer again
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);
    CHECK_EQ(s.loop_guard_counts().ctx_no_closer, 0);
}

// F1, the nudge-in-flight variant: the detection nudges, the nudge sentence is
// delivered, the grace lines then trip the slap; the pending context force from
// the detection moment must not fire after that close.
TEST(context_guard_pending_force_does_not_survive_a_nudge_then_slap) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve    = 8;
    p.loop_guard           = LoopGuardMode::LadderNoDoor;
    p.loop_guard_window    = 2;
    p.loop_guard_threshold = 0.5f;
    p.loop_guard_match     = LoopGuardMatch::Exact;
    p.loop_guard_grace     = 2;
    p.loop_guard_nudge_ids = {101, 102};
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(2);
    s.start_in_think_block(true);

    const std::string line = repeated_reasoning_line();
    s.observe(1, line);
    s.observe(1, line);   // detection -> nudge; budget hits 0
    CHECK_EQ(s.loop_guard_counts().nudges, 1);
    CHECK_EQ(s.think_ctx_remaining(), 0);

    // Deliver the nudge sentence, one forced id a draw (the context force is
    // pending but a nudge in flight comes first).
    for (int id : {101, 102}) {
        std::vector<float> l = row_with_argmax(2);
        CHECK_EQ(s.sample(l.data(), l.size()), id);
        s.observe(id, "nudge");
    }
    CHECK(s.think_block_open());

    s.observe(1, line);   // grace 1
    s.observe(1, line);   // grace 2: the slap arms
    CHECK_EQ(s.loop_guard_counts().slaps, 1);

    std::vector<float> l = row_with_argmax(3);
    CHECK_EQ(s.sample(l.data(), l.size()), 5);   // the slap's closer
    s.observe(5, "closed");
    CHECK(!s.think_block_open());

    std::vector<float> l2 = row_with_argmax(3);
    CHECK_EQ(s.sample(l2.data(), l2.size()), 3);   // NOT the closer again
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 0);
}

// F2 (blocking): a prompt inside the reserve with the block NOT template-opened.
// The arm must wait for the thinking state; when the model opens the block
// itself the guard must still fire (the opener's observe() re-arms).
TEST(context_guard_undecided_start_arms_when_the_model_opens_the_block) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve      = 64;
    p.think_ids.open_close_ids = {{6, 5}};   // the model can open with id 6, close 5
    Sampler s(p, 1);
    s.set_prompt(std::vector<int>(200, 1));
    s.set_think_ctx_budget(think_ctx_budget(256, 200, 64));   // -8: prompt inside the reserve
    s.start_in_think_block(false);   // the template did NOT open the block
    CHECK(!s.think_block_open());

    // The model opens the block itself. Before the opener, no arm may be spent:
    // no closer id exists yet, and a spent arm would latch the guard dead.
    std::vector<float> l = row_with_argmax(6);
    CHECK_EQ(s.sample(l.data(), l.size()), 6);
    CHECK_EQ(s.loop_guard_counts().ctx_no_closer, 0);
    s.observe(6, "opened");
    CHECK(s.think_block_open());
    // The context guard still counts the opener (a thinking budget does not): -8 -> -9.
    CHECK_EQ(s.think_ctx_remaining(), think_ctx_budget(256, 200, 64) - 1);

    std::vector<float> l2 = row_with_argmax(2);
    CHECK_EQ(s.sample(l2.data(), l2.size()), 5);   // the guard fires at the opener
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
    s.observe(5, "closed");
    CHECK(!s.think_block_open());
}

// The missing verify-walk case: a context-forced closer that mismatches a draft
// token truncates the chain exactly as the slap's does -- the drafts behind it
// are never accepted.
TEST(context_guard_forced_closer_breaks_the_verify_walk_at_its_row) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 8;
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(2);
    s.start_in_think_block(true);
    s.observe(2);
    s.observe(2);   // the budget reaches 0: the next draw is the closer

    const size_t       vocab = 8;
    std::vector<float> rows;
    for (int r = 0; r < 3; ++r) {
        const std::vector<float> row = row_with_argmax(2, vocab);
        rows.insert(rows.end(), row.begin(), row.end());
    }
    std::vector<int> out;
    const VerifyWalk w = walk_verify(
        rows.data(), 3, vocab, {2, 2}, s, 100, [](int) { return false; },
        [&](int t, std::string&) {
            out.push_back(t);
            return Control::Continue;
        });
    CHECK_EQ(w.emitted, 1);
    CHECK_EQ(w.accepted, 0);
    CHECK_EQ(w.last, 5);
    CHECK_EQ(out, std::vector<int>({5}));
    CHECK_EQ(s.loop_guard_counts().ctx_closes, 1);
}

// feyntalk W6b: the context guard's forced closer lands in the span vector with
// the index the forced token takes and the budget it was forced at. With no
// vector handed, nothing is built.
TEST(context_guard_span_event_lands_in_the_request_vector) {
    SamplerParams p = ctx_params();
    p.think_ctx_reserve = 8;
    p.span_events = std::make_shared<std::vector<SamplerSpanEvent>>();
    Sampler s(p, 1);
    s.set_prompt({1});
    s.set_think_ctx_budget(0);   // prompt inside the reserve: force at the first draw
    s.start_in_think_block(true);
    std::vector<float> l = row_with_argmax(2);
    CHECK_EQ(s.sample(l.data(), l.size()), 5);
    CHECK_EQ(p.span_events->size(), size_t(1));
    if (p.span_events->empty()) return;
    const SamplerSpanEvent& e = p.span_events->front();
    CHECK_EQ(e.span, std::string("context_guard"));
    CHECK_EQ(e.forced, true);
    CHECK_EQ(e.budget, 0);
    CHECK_EQ(e.token_index, 0);
}
