// Device-free bookkeeping and rules for Neutrino-2's EAGLE-3 v2 NF4 drafter
// (src/exec/llama_eagle3_v2.cpp, llama.cpp patch 0621): context step-aside at
// max_draft_ctx (32768), injection chunk clamping, per-step draft budget,
// sub-vocab-aware top-1 argmax/probability (skipping -INFINITY masked entries),
// and target-architecture gating. Tested directly in tests/test_eagle3_v2.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace lgc {

constexpr int      kEagle3V2DefaultDrafts   = 4;
constexpr int      kEagle3V2MaxDrafts       = 16;
constexpr uint32_t kEagle3V2DefaultMaxCtx   = 32768;

// Context-length step-aside: Neutrino-2-Draft steps aside once context reaches
// max_draft_ctx (32768) so 131K sessions stay within compact draft KV memory.
inline bool eagle3_v2_can_draft(size_t pos0, uint32_t max_draft_ctx) {
    return pos0 > 0 && max_draft_ctx > 0 && pos0 < static_cast<size_t>(max_draft_ctx);
}

// How many tokens from a target decode chunk starting at position `lo` of length `n`
// should be injected into the draft context without exceeding `max_draft_ctx`.
inline size_t eagle3_v2_inject_span(size_t lo, size_t n, uint32_t max_draft_ctx) {
    if (max_draft_ctx == 0 || lo >= static_cast<size_t>(max_draft_ctx)) return 0;
    return std::min(n, static_cast<size_t>(max_draft_ctx) - lo);
}

// Maximum draft steps to run from `pos0` given configured `n_draft`, caller's `n_max`,
// and remaining room below `max_draft_ctx`.
inline int eagle3_v2_step_budget(int n_draft, int n_max, size_t pos0, uint32_t max_draft_ctx) {
    if (!eagle3_v2_can_draft(pos0, max_draft_ctx)) return 0;
    const int cap   = std::min(std::min(n_draft, n_max), kEagle3V2MaxDrafts);
    const size_t rem = static_cast<size_t>(max_draft_ctx) - pos0;
    if (cap <= 0 || rem == 0) return 0;
    return static_cast<int>(std::min<size_t>(static_cast<size_t>(cap), rem));
}

// Target architecture guard: EAGLE-3 v2 (Neutrino-2) shares the target's FV51
// embeddings and LM head and taps inkling2_loop post-layer outputs.
inline std::string eagle3_v2_target_refusal(const std::string& target_arch) {
    if (target_arch == "inkling2_loop" || target_arch == "inkling2") return {};
    return "EAGLE-3 v2 drafter expects an inkling2_loop target model (got '" + target_arch + "')";
}

// Pick argmax token ID from `logits[0..n_vocab)` (which may contain -INFINITY
// outside the d2t sub-vocabulary). When `need_prob` is true, computes the exact
// softmax top-1 probability over all finite logits in one extra pass.
// Returns -1 if no finite logit exists.
inline int eagle3_v2_pick_top1(const float* logits, size_t n_vocab, bool need_prob, float* prob_out) {
    if (logits == nullptr || n_vocab == 0) return -1;
    int   best_id = -1;
    float best_v  = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > best_v) {
            best_v  = v;
            best_id = static_cast<int>(i);
        }
    }
    if (best_id < 0 || !std::isfinite(best_v)) return -1;
    if (need_prob && prob_out != nullptr) {
        double sum = 0.0;
        for (size_t i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (std::isfinite(v)) sum += std::exp(static_cast<double>(v - best_v));
        }
        *prob_out = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
    }
    return best_id;
}

}  // namespace lgc
