#include "core/qwen35_loop.h"
#include "harness.h"

#include <fstream>
#include <sstream>
#include <string>

// The looped 27B served in production (contrib/llama.cpp 0305-0314). The defect these cases exist
// for: the merged series can run T passes, but nothing outside its own tests asked it to, so a
// looped file served by arcint ran one pass - the unlooped model - and no line anywhere said so.
// The device-free half of the wiring lives here (core/qwen35_loop.h); the calls themselves are in
// exec/backend_llama.cpp, a translation unit that needs a card, and are scanned at the end.
namespace {

using lgc::LoopServed;

// The shipped 27B file: a 16-block core of a 64-block trunk, trained at 4 passes, able to run 8,
// and loaded with the reserve at its maximum (no LLAMA_QWEN35_LOOP_PASSES in the environment).
LoopServed shipped() {
    LoopServed s;
    s.present  = true;
    s.passes   = 1;   // what a fresh context runs until the switch says otherwise
    s.max      = 8;
    s.reserved = 8;
    s.file     = 4;
    s.core     = 16;
    return s;
}

TEST(a_loop_file_without_the_switch_runs_one_pass) {
    // opt-in, and the number is stated: the served default of a looped file is the unlooped model
    LoopServed s = shipped();
    s.passes     = 0;
    CHECK(lgc::qwen35_loop_refusal(0, s, false).empty());
    CHECK_EQ(lgc::qwen35_loop_implicit_passes(), 1);
}

TEST(the_switch_serves_any_count_the_artifact_allows) {
    const LoopServed s = shipped();
    for (int n : {1, 2, 3, 4, 5, 8}) CHECK(lgc::qwen35_loop_refusal(n, s, false).empty());
}

TEST(a_count_above_the_artifacts_ceiling_is_refused_naming_it) {
    const LoopServed s = shipped();
    const std::string r = lgc::qwen35_loop_refusal(9, s, false);
    CHECK(!r.empty());
    CHECK(r.find("9") != std::string::npos);        // what was asked
    CHECK(r.find("8") != std::string::npos);        // loop.max_passes
    CHECK(r.find("loop.max_passes") != std::string::npos);
}

TEST(a_count_above_the_reserve_is_refused_and_names_the_variable_that_buys_it) {
    // the operator reserved 2 passes of cache rows; a count of 4 has no rows to run on
    LoopServed s = shipped();
    s.reserved   = 2;
    const std::string r = lgc::qwen35_loop_refusal(4, s, false);
    CHECK(!r.empty());
    CHECK(r.find("LLAMA_QWEN35_LOOP_PASSES") != std::string::npos);
    CHECK(r.find("2") != std::string::npos);   // the reserve that exists
    CHECK(r.find("4") != std::string::npos);   // the count that was asked for
}

TEST(the_reserve_is_what_the_memory_costs) {
    // T = 4 of an 8-pass file with the default reserve pays 8 passes of rows: (8-1)*16 = 112 extra,
    // not (4-1)*16 = 48. The refusal text of an over-reserve asks for exactly this, so the numbers
    // the operator reads must be the numbers the loader installed.
    LoopServed s = shipped();
    s.reserved   = 4;
    const std::string ok = lgc::qwen35_loop_refusal(4, s, false);
    CHECK(ok.empty());   // reserving 4 makes 4 runnable
    const std::string no = lgc::qwen35_loop_refusal(5, s, false);
    CHECK(!no.empty());
    CHECK(no.find("4") != std::string::npos);
}

TEST(a_drafter_shares_the_context_so_the_count_is_refused) {
    // --llama-mtp/-dflash draft inside the same llama_decode the passes run in: the count would
    // apply to a graph the drafter built, the same reason --llama-dory-max-loops refuses a drafter
    const std::string r = lgc::qwen35_loop_refusal(4, shipped(), true);
    CHECK(!r.empty());
    CHECK(r.find("--llama-mtp") != std::string::npos);
}

TEST(a_count_below_one_is_not_a_pass_count) {
    const std::string r = lgc::qwen35_loop_refusal(-1, shipped(), false);
    CHECK(!r.empty());
    CHECK(r.find("--llama-qwen35-loop-passes") != std::string::npos);
}

TEST(an_artifact_that_declares_nothing_is_refused) {
    // loop.max_passes 0 is not a looped file this server can run: saying "8" would be inventing it
    LoopServed s;
    s.present = true;
    s.passes  = 1;
    s.max     = 0;
    s.reserved = 0;
    const std::string r = lgc::qwen35_loop_refusal(2, s, false);
    CHECK(!r.empty());
    CHECK(!lgc::qwen35_loop_refusal(0, s, false).empty());   // off is fine with no count to check
}

// GDN rollback by replay (LLAMA_GDN_REPLAY=1) is the second way a looped file can lose the loop
// without anyone noticing. The replay list in the engine's recurrent memory names qwen35, qwen35moe
// and qwen4exp; a file whose arch string is qwen35_loop is not in it, so with the variable set the
// engine keeps the snapshot rollback planes of the earlier patch - the lane rolls back by a
// different mechanism than every other qwen35 lane, which changes what a rewind costs and how an
// evicted row comes back. That is a revert, not a failure, and the engine's only note is that
// replay is "off (snapshot planes)", which does not name the arch as the reason: nothing here tells
// the operator the loop is why. The server refuses it out loud instead. Admitting the arch to the
// list is an engine change (a numbered llama patch), not something this tree may do on its own: the
// question and a ready patch are on record.
TEST(replay_on_a_loop_file_that_is_not_admitted_is_refused) {
    const std::string r = lgc::qwen35_loop_replay_refusal("qwen35_loop", "1");
    CHECK(!r.empty());
    CHECK(r.find("LLAMA_GDN_REPLAY") != std::string::npos);   // names the variable to act on
    CHECK(r.find("qwen35_loop") != std::string::npos);        // names the arch that lost its replay
    CHECK(r.find("snapshot") != std::string::npos);           // names what it silently falls back to
    CHECK(r.find("unset") != std::string::npos);              // and says what the operator can do
    // it must not read as though replay were running
    CHECK(r.find("replay is on") == std::string::npos);
    CHECK(r.find("enabled") == std::string::npos);
}

TEST(the_replay_refusal_uses_the_engines_own_idea_of_on) {
    // The engine's test for the variable is atoi(env) != 0. Refusing a wider set than that would
    // reject a start the server runs correctly; a narrower one would keep the silent revert.
    for (const char* v : {"", "0", "00", " 0", "on", "yes", "abc", "false", "no"})
        CHECK(lgc::qwen35_loop_replay_refusal("qwen35_loop", v).empty());
    for (const char* v : {"1", "2", "-1", "1x", " 7"})
        CHECK(!lgc::qwen35_loop_replay_refusal("qwen35_loop", v).empty());
}

TEST(the_replay_refusal_leaves_an_unlooped_file_alone) {
    // qwen35 and its siblings ARE in the replay list; a looped file is the only one that is not
    for (const char* a : {"qwen35", "qwen35moe", "qwen4exp", "qwen3", "", "gpt2"})
        CHECK(lgc::qwen35_loop_replay_refusal(a, "1").empty());
}

TEST(the_backend_refuses_the_silent_revert_before_it_serves) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    std::string nows;
    for (char c : ss.str())
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') nows += c;
    CHECK(nows.find("qwen35_loop_replay_refusal(") != std::string::npos);
    CHECK(nows.find("getenv(\"LLAMA_GDN_REPLAY\")") != std::string::npos);
}

// The call site itself needs a card to reach, so this is the tripwire, as the other backend scans:
// the looped file's count must be SET, READ BACK, and land on the answer's stats line. A build whose
// llama.cpp lacks the API must refuse the switch instead of serving one pass quietly.
TEST(the_backend_sets_and_reads_back_the_pass_count) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    std::string nows;
    for (char c : ss.str())
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') nows += c;
    CHECK(nows.find("llama_set_loop_passes(ctx_,static_cast<uint32_t>(") != std::string::npos);
    CHECK(nows.find("llama_get_loop_passes(ctx_") != std::string::npos);
    CHECK(nows.find("llama_model_loop_passes_max(model_)") != std::string::npos);
    CHECK(nows.find("llama_model_loop_passes_reserved(model_)") != std::string::npos);
    CHECK(nows.find("qwen35_loop_refusal(") != std::string::npos);
    // and it reaches the answer: the stats line names the count the request ran at
    std::ifstream hd(std::string(ARCINT_SOURCE_DIR) + "/src/api/handlers.cpp");
    CHECK(hd.good());
    std::stringstream hs;
    hs << hd.rdbuf();
    const std::string hsrc = hs.str();
    std::string hnows;
    for (char c : hsrc)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') hnows += c;
    // the count the request ran at, on the line the answer's cost is named on
    CHECK(hnows.find("if(stats.loop_passes>0)decode_suffix+=log::format") != std::string::npos);
    CHECK(hsrc.find(" | loop passes %d") != std::string::npos);
}

}  // namespace
