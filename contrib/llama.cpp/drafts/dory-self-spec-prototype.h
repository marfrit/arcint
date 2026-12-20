// Pure C++ self-speculative loop-drafting prototype for Dory (patch 0118).
//
// Why no new libllama API is required:
//   contrib/llama.cpp/patches/0118-dory-loops-per-context.patch already states:
//     "ARC-LAB 0118: Dory's loop count for the next decodes of this context...
//      The cache is not touched."
//   It is only arcint's cross-turn slot reuse policy (`dory_reuse()` in
//   src/core/dory.h) that forces Reprefill between turns. Inside one turn on
//   `last_loop`, switching loops 1/2 -> N preserves `< pos0` KV automatically.
//
// Strict invariants:
//   1. Only valid on `last_loop` with `1 <= draft_loops < target_loops <= max_loops`.
//   2. RAII guard restores `target_loops` on every exit (return, stop, abort).
//   3. Draft tail `[pos0 .. pos0 + k - 1]` is always rolled back before target
//      verify; every emitted token is drawn by the target (`target_loops`) via
//      `walk_verify()` + `spec_round_commit()`, so output distribution is exact.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/sampler.h"
#include "exec/verify_walk.h"

namespace lgc {

struct DorySelfSpecConfig {
    uint32_t draft_loops  = 1;
    uint32_t target_loops = 4;
    int      draft_k      = 3;
    bool     last_loop    = false;
};

struct DorySelfSpecCallbacks {
    std::function<bool(uint32_t loops)>                                     set_loops;
    std::function<bool(int tok, int32_t pos, std::vector<float>& logits)>   decode_one;
    std::function<bool(const std::vector<int>& toks, int32_t pos0,
                       std::vector<float>& all_logits)>                     verify_batch;
    std::function<void(int32_t pos_from)>                                   rollback_kv;
};

struct DorySelfSpecGuard {
    std::function<bool(uint32_t)> set_loops;
    uint32_t                      restore_loops = 0;
    bool                          active        = false;

    DorySelfSpecGuard(std::function<bool(uint32_t)> fn, uint32_t restore)
        : set_loops(std::move(fn)), restore_loops(restore), active(bool(set_loops)) {}

    ~DorySelfSpecGuard() {
        if (active && set_loops) {
            set_loops(restore_loops);
        }
    }

    DorySelfSpecGuard(const DorySelfSpecGuard&)            = delete;
    DorySelfSpecGuard& operator=(const DorySelfSpecGuard&) = delete;
};

inline bool dory_self_spec_eligible(const DorySelfSpecConfig& cfg) {
    return cfg.last_loop && cfg.draft_k > 0 && cfg.draft_loops >= 1 &&
           cfg.draft_loops < cfg.target_loops && cfg.target_loops <= 4;
}

// Run one lossless self-speculative round starting from `id_last` at `pos0 = have.size()`.
// Returns false if a callback failed (KV is rolled back to `pos0` and loops restored).
inline bool dory_self_spec_round(const DorySelfSpecConfig& cfg,
                                 const DorySelfSpecCallbacks& cb,
                                 std::vector<int>& have,
                                 int& id_last,
                                 size_t vocab,
                                 Sampler& sampler,
                                 int budget,
                                 const std::function<bool(int)>& is_stop,
                                 const std::function<Control(int, std::string&)>& emit,
                                 VerifyWalk& out_walk) {
    out_walk = VerifyWalk{};
    if (!dory_self_spec_eligible(cfg) || !cb.set_loops || !cb.decode_one ||
        !cb.verify_batch || !cb.rollback_kv || vocab == 0 || budget <= 0) {
        return false;
    }

    const int32_t pos0 = static_cast<int32_t>(have.size());
    DorySelfSpecGuard guard(cb.set_loops, cfg.target_loops);

    // 1. Draft `k` greedy tokens at `draft_loops` (positions pos0 .. pos0 + k - 1).
    if (!cb.set_loops(cfg.draft_loops)) {
        return false;
    }
    const int k = std::min(cfg.draft_k, budget);
    std::vector<int>   draft;
    std::vector<float> dlogits;
    draft.reserve(static_cast<size_t>(k));
    int cur = id_last;
    for (int i = 0; i < k; ++i) {
        dlogits.clear();
        if (!cb.decode_one(cur, pos0 + i, dlogits) || dlogits.size() != vocab) {
            cb.rollback_kv(pos0);
            return false;
        }
        const auto it = std::max_element(dlogits.begin(), dlogits.end());
        cur = static_cast<int>(it - dlogits.begin());
        if (is_stop(cur)) {
            break;
        }
        draft.push_back(cur);
    }

    // 2. Drop draft tail `[pos0, -1)` — `< pos0` target KV remains untouched.
    cb.rollback_kv(pos0);

    // 3. Switch back to `target_loops` and verify `[id_last, draft_0, ...]`.
    if (!cb.set_loops(cfg.target_loops)) {
        return false;
    }
    std::vector<int> verify_toks;
    verify_toks.reserve(1 + draft.size());
    verify_toks.push_back(id_last);
    verify_toks.insert(verify_toks.end(), draft.begin(), draft.end());

    std::vector<float> vlogits;
    if (!cb.verify_batch(verify_toks, pos0, vlogits) ||
        vlogits.size() != verify_toks.size() * vocab) {
        cb.rollback_kv(pos0);
        return false;
    }

    out_walk = walk_verify(vlogits.data(), verify_toks.size(), vocab, draft,
                           sampler, budget, is_stop, emit);
    spec_round_commit(have, id_last, draft, out_walk);
    cb.rollback_kv(static_cast<int32_t>(have.size()));
    return true;
}

}  // namespace lgc
