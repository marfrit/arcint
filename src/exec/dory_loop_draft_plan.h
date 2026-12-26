// Device-free planning, validation, and helper logic for Dory 2.0 self-speculative
// loop decoding (TQ #454): draft at fewer loops (default k=1) on a scratch sequence
// via zero-copy KV / copy-on-write recurrent seq_cp, clear the scratch sequence,
// then verify 1 + N tokens on the lane at its target loop count (k=2..4) with
// rs_replay rollback on rejection (contrib/llama.cpp patch 0622).
#pragma once

#include "core/dory.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>

namespace lgc {

constexpr int kDoryLoopDraftMax          = 8;
constexpr int kDoryLoopDraftLoopsDefault = 1;

// True when a lane at `target_loops` should run self-speculative loop drafting.
// When target_loops <= draft_loops (e.g. a per-request k=1 override under
// --llama-dory-max-loops), the drafter steps aside with zero overhead.
inline bool dory_loop_draft_active(int target_loops, int draft_loops, int n_draft) {
    return n_draft > 0 && draft_loops >= 1 && target_loops > draft_loops;
}

// Scratch sequence ID for drafting: one slot past the served lanes [0, lanes).
inline int dory_loop_draft_scratch_seq(int lanes) {
    return std::max(1, lanes);
}

// Total sequence slots needed on the context when loop drafting is on vs off.
inline int dory_loop_draft_seq_max(int lanes, bool enabled) {
    const int n = std::max(1, lanes);
    return enabled ? n + 1 : n;
}

// Config-time validation (before GGUF load). Returns empty string when valid.
inline std::string dory_loop_draft_config_refusal(int n_draft, int draft_loops, bool draft_loops_given,
                                                  double min_p, int target_loops, int max_loops,
                                                  bool mtp, bool dflash) {
    if (n_draft < 0 || n_draft > kDoryLoopDraftMax) {
        return "--llama-dory-loop-draft needs 0 (off) or 1 to " + std::to_string(kDoryLoopDraftMax);
    }
    if (draft_loops < 1 || draft_loops >= kDoryMaxLoops) {
        return "--llama-dory-loop-draft-loops needs 1 to " + std::to_string(kDoryMaxLoops - 1);
    }
    if (!std::isfinite(min_p) || min_p < 0.0 || min_p >= 1.0) {
        return "--llama-dory-loop-draft-min-p needs a probability in [0, 1)";
    }
    if (n_draft == 0) {
        if (draft_loops_given) {
            return "--llama-dory-loop-draft-loops requires --llama-dory-loop-draft N (1 to " +
                   std::to_string(kDoryLoopDraftMax) + ")";
        }
        if (min_p > 0.0) {
            return "--llama-dory-loop-draft-min-p requires --llama-dory-loop-draft N (1 to " +
                   std::to_string(kDoryLoopDraftMax) + ")";
        }
        return {};
    }
    if (mtp) {
        return "--llama-dory-loop-draft cannot be combined with --llama-mtp";
    }
    if (dflash) {
        return "--llama-dory-loop-draft cannot be combined with --llama-dflash-gguf";
    }
    // When max_loops is off and target_loops was explicitly given on the CLI,
    // verify that target_loops strictly exceeds draft_loops.
    if (max_loops <= 0 && target_loops > 0 && target_loops <= draft_loops) {
        return "--llama-dory-loop-draft requires target loops (" + std::to_string(target_loops) +
               ") > draft loops (" + std::to_string(draft_loops) + ")";
    }
    if (max_loops > 0 && max_loops <= draft_loops) {
        return "--llama-dory-loop-draft requires --llama-dory-max-loops (" + std::to_string(max_loops) +
               ") > draft loops (" + std::to_string(draft_loops) + ")";
    }
    return {};
}

// Load-time architecture and resolved loop-geometry validation.
inline std::string dory_loop_draft_arch_refusal(std::string_view arch, int n_draft,
                                                int resolved_loops, int resolved_max_loops,
                                                int draft_loops) {
    if (n_draft <= 0) return {};
    if (!dory2_arch(arch)) {
        return "--llama-dory-loop-draft requires a 'dory2' model (got '" + std::string(arch) + "')";
    }
    const int ceiling = std::max(resolved_loops, resolved_max_loops);
    if (ceiling <= draft_loops) {
        return "--llama-dory-loop-draft requires served loops (" + std::to_string(ceiling) +
               ") > draft loops (" + std::to_string(draft_loops) + ")";
    }
    return {};
}

// True when all lanes in a multi-lane verify batch share one target loop count.
inline bool dory_loop_draft_same_loops(const int* loops, size_t n) {
    if (n <= 1) return true;
    for (size_t i = 1; i < n; ++i) {
        if (loops[i] != loops[0]) return false;
    }
    return true;
}

// Deterministic greedy argmax over logits, with optional numerically-stable
// softmax top-1 probability (computed only when top_prob != nullptr).
inline int dory_loop_draft_argmax(const float* logits, int n_vocab, float* top_prob = nullptr) {
    if (logits == nullptr || n_vocab <= 0) {
        if (top_prob != nullptr) *top_prob = 0.0f;
        return 0;
    }
    int   best_id  = 0;
    float best_val = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id  = i;
        }
    }
    if (top_prob != nullptr) {
        if (!std::isfinite(best_val)) {
            *top_prob = 0.0f;
        } else {
            double denom = 0.0;
            for (int i = 0; i < n_vocab; ++i) {
                const float v = logits[i];
                if (std::isfinite(v)) {
                    denom += std::exp(static_cast<double>(v - best_val));
                }
            }
            *top_prob = denom > 0.0 ? static_cast<float>(1.0 / denom) : 0.0f;
        }
    }
    return best_id;
}

}  // namespace lgc
