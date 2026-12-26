// Device-free unit tests for Dory 2.0 self-speculative loop decoding (TQ #454):
// planning, CLI config validation, arch/loop refusals, step-aside semantics,
// scratch sequence sizing, heterogeneous verify guard, and argmax / min-p math.
#include "config.h"
#include "exec/dory_loop_draft_plan.h"
#include "harness.h"

#include <cmath>
#include <string>
#include <vector>

using namespace lgc;

namespace {

bool has(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

Config parse_ok(std::initializer_list<const char*> args) {
    std::vector<std::string> owned;
    owned.emplace_back("arcint");
    for (const char* a : args) owned.emplace_back(a);
    std::vector<char*> argv;
    for (std::string& s : owned) argv.push_back(s.data());
    Config        cfg;
    const ArgParse r = parse_args(static_cast<int>(argv.size()), argv.data(), cfg);
    CHECK(r.ok);
    return cfg;
}

std::string parse_err(std::initializer_list<const char*> args) {
    std::vector<std::string> owned;
    owned.emplace_back("arcint");
    for (const char* a : args) owned.emplace_back(a);
    std::vector<char*> argv;
    for (std::string& s : owned) argv.push_back(s.data());
    Config        cfg;
    const ArgParse r = parse_args(static_cast<int>(argv.size()), argv.data(), cfg);
    CHECK(!r.ok);
    return r.error;
}

}  // namespace

TEST(dory_loop_draft_active_and_step_aside) {
    // Active when target > draft and n_draft > 0.
    CHECK(dory_loop_draft_active(4, 1, 3));
    CHECK(dory_loop_draft_active(2, 1, 1));
    CHECK(dory_loop_draft_active(4, 2, 4));
    // Steps aside cleanly when target <= draft or disabled.
    CHECK(!dory_loop_draft_active(1, 1, 3));
    CHECK(!dory_loop_draft_active(2, 2, 3));
    CHECK(!dory_loop_draft_active(1, 2, 3));
    CHECK(!dory_loop_draft_active(4, 1, 0));
    CHECK(!dory_loop_draft_active(4, 0, 3));
}

TEST(dory_loop_draft_scratch_seq_and_seq_max) {
    CHECK_EQ(dory_loop_draft_scratch_seq(1), 1);
    CHECK_EQ(dory_loop_draft_scratch_seq(4), 4);
    CHECK_EQ(dory_loop_draft_seq_max(1, false), 1);
    CHECK_EQ(dory_loop_draft_seq_max(1, true), 2);
    CHECK_EQ(dory_loop_draft_seq_max(3, true), 4);
}

TEST(dory_loop_draft_config_refusals) {
    // Default off is valid.
    CHECK(dory_loop_draft_config_refusal(0, 1, false, 0.0, 4, 0, false, false).empty());
    // Valid active combinations.
    CHECK(dory_loop_draft_config_refusal(3, 1, false, 0.0, 4, 0, false, false).empty());
    CHECK(dory_loop_draft_config_refusal(4, 2, true, 0.25, 4, 0, false, false).empty());
    // With --llama-dory-max-loops 4, unit default k=1 is valid (higher requests draft, k=1 steps aside).
    CHECK(dory_loop_draft_config_refusal(3, 1, false, 0.0, 1, 4, false, false).empty());

    // Bounds checks.
    CHECK(has(dory_loop_draft_config_refusal(-1, 1, false, 0.0, 4, 0, false, false), "--llama-dory-loop-draft"));
    CHECK(has(dory_loop_draft_config_refusal(9, 1, false, 0.0, 4, 0, false, false), "--llama-dory-loop-draft"));
    CHECK(has(dory_loop_draft_config_refusal(3, 0, true, 0.0, 4, 0, false, false), "--llama-dory-loop-draft-loops"));
    CHECK(has(dory_loop_draft_config_refusal(3, 4, true, 0.0, 4, 0, false, false), "--llama-dory-loop-draft-loops"));
    CHECK(has(dory_loop_draft_config_refusal(3, 1, false, 1.0, 4, 0, false, false), "--llama-dory-loop-draft-min-p"));
    CHECK(has(dory_loop_draft_config_refusal(3, 1, false, -0.1, 4, 0, false, false), "--llama-dory-loop-draft-min-p"));

    // Sub-flags without main flag.
    CHECK(has(dory_loop_draft_config_refusal(0, 2, true, 0.0, 4, 0, false, false), "requires --llama-dory-loop-draft"));
    CHECK(has(dory_loop_draft_config_refusal(0, 1, false, 0.2, 4, 0, false, false), "requires --llama-dory-loop-draft"));

    // Conflicts with other drafters.
    CHECK(has(dory_loop_draft_config_refusal(3, 1, false, 0.0, 4, 0, true, false), "--llama-mtp"));
    CHECK(has(dory_loop_draft_config_refusal(3, 1, false, 0.0, 4, 0, false, true), "--llama-dflash-gguf"));

    // Target loops <= draft loops.
    CHECK(has(dory_loop_draft_config_refusal(3, 1, false, 0.0, 1, 0, false, false), "target loops"));
    CHECK(has(dory_loop_draft_config_refusal(3, 2, true, 0.0, 2, 0, false, false), "target loops"));
    CHECK(has(dory_loop_draft_config_refusal(3, 2, true, 0.0, 1, 2, false, false), "--llama-dory-max-loops"));
}

TEST(dory_loop_draft_arch_refusals) {
    CHECK(dory_loop_draft_arch_refusal("qwen35moe", 0, 4, 0, 1).empty());
    CHECK(dory_loop_draft_arch_refusal("dory2", 3, 4, 0, 1).empty());
    CHECK(dory_loop_draft_arch_refusal("dory2", 3, 1, 4, 1).empty());
    CHECK(has(dory_loop_draft_arch_refusal("dory", 3, 4, 0, 1), "dory2"));
    CHECK(has(dory_loop_draft_arch_refusal("qwen35moe", 3, 4, 0, 1), "dory2"));
    CHECK(has(dory_loop_draft_arch_refusal("dory2", 3, 1, 0, 1), "served loops"));
    CHECK(has(dory_loop_draft_arch_refusal("dory2", 3, 2, 2, 2), "served loops"));
}

TEST(dory_loop_draft_same_loops_and_argmax) {
    const int same[3] = { 4, 4, 4 };
    const int diff[3] = { 4, 2, 4 };
    CHECK(dory_loop_draft_same_loops(same, 0));
    CHECK(dory_loop_draft_same_loops(same, 1));
    CHECK(dory_loop_draft_same_loops(same, 3));
    CHECK(!dory_loop_draft_same_loops(diff, 3));

    const float logits[4] = { 1.0f, 3.0f, 2.0f, 0.0f };
    float       p         = 0.0f;
    CHECK_EQ(dory_loop_draft_argmax(logits, 4, &p), 1);
    const double expected_p = 1.0 / (std::exp(-2.0) + 1.0 + std::exp(-1.0) + std::exp(-3.0));
    CHECK(std::fabs(static_cast<double>(p) - expected_p) < 1e-5);
    CHECK_EQ(dory_loop_draft_argmax(logits, 4, nullptr), 1);
}

TEST(dory_loop_draft_cli_defaults_and_refusals) {
    // Default is OFF (lever-default law).
    const Config def = parse_ok({"--stub"});
    CHECK_EQ(def.llama_dory_loop_draft, 0);
    CHECK_EQ(def.llama_dory_loop_draft_loops, 1);
    CHECK_EQ(def.llama_dory_loop_draft_min_p, 0.0);

    // Valid GPU CLI.
    const Config ok = parse_ok({"--gguf", "/tmp/dory2.gguf", "--device", "GPU.0",
                                  "--llama-dory-loops", "4", "--llama-dory-loop-draft", "3",
                                  "--llama-dory-loop-draft-loops", "1", "--llama-dory-loop-draft-min-p", "0.15"});
    CHECK_EQ(ok.llama_dory_loop_draft, 3);
    CHECK_EQ(ok.llama_dory_loop_draft_loops, 1);
    CHECK(std::fabs(ok.llama_dory_loop_draft_min_p - 0.15) < 1e-9);

    // Refused under --device CPU (matches existing --llama-dory-* guard).
    CHECK(has(parse_err({"--gguf", "/tmp/dory2.gguf", "--device", "CPU", "--llama-dory-loop-draft", "3"}),
              "need one"));
    // Refused with --llama-dory-loops 1 when --llama-dory-max-loops is unset.
    CHECK(has(parse_err({"--gguf", "/tmp/dory2.gguf", "--device", "GPU.0",
                         "--llama-dory-loops", "1", "--llama-dory-loop-draft", "3"}),
              "target loops"));
    // Refused with --llama-mtp.
    CHECK(has(parse_err({"--gguf", "/tmp/dory2.gguf", "--device", "GPU.0",
                         "--llama-mtp", "3", "--llama-dory-loop-draft", "3"}),
              "--llama-mtp"));
}
