// Device-free unit tests for Neutrino-2 EAGLE-3 v2 draft head bookkeeping
// (src/exec/eagle3_v2_plan.h + SpecStateKind::Eagle3V2WindowRing).
#include "exec/eagle3_v2_plan.h"
#include "exec/spec_state.h"
#include "harness.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace lgc;

TEST(eagle3_v2_step_aside_at_max_draft_ctx) {
    CHECK(!eagle3_v2_can_draft(0, 32768));
    CHECK(eagle3_v2_can_draft(1, 32768));
    CHECK(eagle3_v2_can_draft(32767, 32768));
    CHECK(!eagle3_v2_can_draft(32768, 32768));
    CHECK(!eagle3_v2_can_draft(100000, 32768));
    CHECK(!eagle3_v2_can_draft(10, 0));
}

TEST(eagle3_v2_inject_span_clamps_at_boundary) {
    CHECK(eagle3_v2_inject_span(0, 512, 32768) == 512);
    CHECK(eagle3_v2_inject_span(32760, 64, 32768) == 8);
    CHECK(eagle3_v2_inject_span(32768, 64, 32768) == 0);
    CHECK(eagle3_v2_inject_span(50000, 128, 32768) == 0);
}

TEST(eagle3_v2_step_budget_respects_all_caps) {
    CHECK(eagle3_v2_step_budget(4, 10, 100, 32768) == 4);
    CHECK(eagle3_v2_step_budget(4, 2, 100, 32768) == 2);
    CHECK(eagle3_v2_step_budget(32, 32, 100, 32768) == kEagle3V2MaxDrafts);
    CHECK(eagle3_v2_step_budget(4, 4, 32766, 32768) == 2);
    CHECK(eagle3_v2_step_budget(4, 4, 32768, 32768) == 0);
    CHECK(eagle3_v2_step_budget(4, 4, 0, 32768) == 0);
}

TEST(eagle3_v2_target_arch_guard) {
    CHECK(eagle3_v2_target_refusal("inkling2_loop").empty());
    CHECK(eagle3_v2_target_refusal("inkling2").empty());
    CHECK(!eagle3_v2_target_refusal("qwen3").empty());
    CHECK(!eagle3_v2_target_refusal("").empty());
}

TEST(eagle3_v2_pick_top1_handles_masked_subvocab_logits) {
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> logits(16, -inf);
    logits[3]  = 1.0f;
    logits[11] = 3.0f;
    logits[14] = 1.0f;
    float p = 0.0f;
    CHECK(eagle3_v2_pick_top1(logits.data(), logits.size(), true, &p) == 11);
    const double want = 1.0 / (1.0 + 2.0 * std::exp(-2.0));
    CHECK(std::fabs(static_cast<double>(p) - want) < 1e-5);

    // All -INF returns -1
    std::vector<float> empty(8, -inf);
    CHECK(eagle3_v2_pick_top1(empty.data(), empty.size(), true, &p) == -1);
}

TEST(eagle3_v2_spec_state_kind_round_trip) {
    const uint8_t payload[4] = { 1, 2, 3, 4 };
    const Bytes   s          = spec_state_pack(SpecStateKind::Eagle3V2WindowRing, 42, payload, sizeof(payload));
    SpecStateView v;
    CHECK(spec_state_view(s, SpecStateKind::Eagle3V2WindowRing, 42, v));
    CHECK(v.size == 4 && v.data[0] == 1 && v.data[3] == 4);
    // Rejects wrong kind or wrong token count
    CHECK(!spec_state_view(s, SpecStateKind::DsparkWindowRing, 42, v));
    CHECK(!spec_state_view(s, SpecStateKind::Eagle3V2WindowRing, 43, v));
}
