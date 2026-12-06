// The line a lane prints when a prompt's cached prefix could not be reused as it stood: the cut
// back to the shared prefix was refused (a recurrent state cannot step back past its snapshots,
// llama_memory_recurrent::seq_rm), or a window-sized SWA cache no longer holds what the cut needs
// (core/swa_window.h). The lane then resumes from a checkpoint inside the prefix, or starts over;
// either way tokens the cache held are run again, and without this line the only trace is a lower
// cache_hit_tokens in the request's stats. One line a request, greppable by its first words.
#pragma once

#include <cstddef>
#include <string>

namespace lgc {

// What became of the checkpoint the lane looked for after the refused cut.
enum class PrefixCheckpoint {
    none,       // no checkpoint inside the prefix (or cache_prompt false, which never resumes from one)
    restored,   // resumed from a checkpoint at `ckpt_tokens`
    cut_refused // a checkpoint was found but the cut to it was refused too
};

// `cached`: the tokens the lane held; `common`: the shared prefix with the new prompt; `swa_ok`: the
// window rule let the cut stand; `spec_refused`: the target's own cut went through and the
// speculator's seq_rm (the target's cut to a checkpoint and the drafter's) refused. `prompt_tokens` and `resumed` give the tokens run again: prompt_tokens - resumed.
inline std::string prefix_reuse_refused_line(int lane, size_t cached, size_t common, bool swa_ok,
                                             bool spec_refused, PrefixCheckpoint ck, size_t ckpt_tokens,
                                             size_t prompt_tokens, size_t resumed) {
    std::string reason = spec_refused    ? "speculative seq_rm refused"
                       : !swa_ok         ? "swa window trim incomplete"
                                         : "seq_rm refused";
    switch (ck) {
        case PrefixCheckpoint::none:        reason += ", no checkpoint"; break;
        case PrefixCheckpoint::restored:    reason += ", checkpoint at " + std::to_string(ckpt_tokens); break;
        case PrefixCheckpoint::cut_refused: reason += ", checkpoint cut refused"; break;
    }
    return "prefix reuse refused: lane " + std::to_string(lane) + ", cached " + std::to_string(cached) +
           " tokens, common prefix " + std::to_string(common) + ", reason " + reason + ", re-prefilled " +
           std::to_string(prompt_tokens > resumed ? prompt_tokens - resumed : 0) + " tokens";
}

}  // namespace lgc
