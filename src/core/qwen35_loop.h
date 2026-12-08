#pragma once
#include <string>
#include <string_view>

namespace lgc {

// The looped 27B ('qwen35_loop', contrib/llama.cpp patches 0305-0314): a qwen35 file whose trunk
// carries a looped core. The blocks in `loop.start .. loop.end` run `T` times over one set of
// weights, so a file with 64 physical blocks, a 16-block core and T = 4 executes 64 + 3 * 16
// blocks' worth of work; the cache rows for the extra passes are reserved at the LOAD, per
// sequence, and a context can only ask for a count whose rows exist.
//
// Two separate quantities, and the difference is the whole point of the switch:
//   - what the file ALLOWS, `loop.max_passes` (the shipped 27B: 8, the trained horizon);
//   - what the load RESERVES, `LLAMA_QWEN35_LOOP_PASSES` at the start, that same maximum when the
//     variable is unset: the reserve is `(passes - 1) * (loop.end - loop.start)` extra cache rows,
//     16 rows a pass for the shipped file.
// `--llama-qwen35-loop-passes N` chooses neither of them: it is the count the CONTEXT runs, set
// once before the first decode (llama_set_loop_passes). Serving N therefore pays the reserve the
// process was started with, which is why T = 4 on a file that allows 8 costs 8 passes of state
// memory unless the operator lowers the reserve with the variable.
//
// Without the switch a looped file runs T = 1: the context's own default, one pass, which is the
// unlooped model. The switch is opt-in, and the served value is read back and reported, never
// assumed (the same rule as a dory loop count that did not take effect).

// What the engine installed, read back after the load with llama_model_loop_passes_*; 0 means the
// file does not say, and a looped file that says nothing is refused rather than served at one pass.
struct LoopServed {
    bool present  = false;   // the loaded model is a looped file at all
    int  passes   = 0;       // the count this context runs (0 until it is set)
    int  max      = 0;       // loop.max_passes, the artifact's ceiling
    int  reserved = 0;       // passes the cache rows cover
    int  file     = 0;       // loop.count, the count the artifact was trained at
    int  core     = 0;       // blocks a pass runs (loop.end - loop.start)
};

// The refusal for `--llama-qwen35-loop-passes asked` on a model that installed `served`, and the
// one for a drafter sharing the context's decodes. Empty text: nothing to refuse. Every message
// names the number the server would run and where it comes from, because the failure this exists
// for is a looped file quietly served as an unlooped one.
std::string qwen35_loop_refusal(int asked, const LoopServed& served, bool drafter);

// What the context runs with no switch asked: 1, the engine's default of a single pass. Named here
// so the log line, /props and the tests all say the same number.
int qwen35_loop_implicit_passes();

// The refusal for starting a looped file with GDN rollback by replay asked for. The replay list in
// the engine's recurrent memory is matched on the arch; it holds qwen35, qwen35moe, qwen4exp and both
// qwen looped arches, whose passes are cache slots of the trunk block and restore as the base row of
// the slot they hold.
// A looped arch still outside that list keeps the snapshot rollback planes and rolls back by the other
// mechanism, and its only note is that replay is off, not why. `gdn_replay` is the variable's
// value as the environment holds it; on means what the engine means by it, `atoi(value) != 0`, so a
// value the engine reads as off is not refused here either. Empty text: nothing to refuse, because
// the arch is not a looped one, is on the list, or nothing was asked for.
//
// This is the loud version of the revert, not its fix. Admitting an arch to the list is a decision
// about the looped trunk's cache geometry - the rows a pass writes must be the rows replay restores -
// and it belongs to the engine, not to this tree.
std::string qwen35_loop_replay_refusal(std::string_view arch, const std::string& gdn_replay);

// True if the engine's replay gate names `arch`. Mirror of the engine's list; the loop test reads the
// engine's text and fails if the two drift.
bool gdn_replay_lists(std::string_view arch);

// True if `arch` is one of the looped loaders (its arch string ends in the loop suffix), so a file of
// that arch reserves its loop passes as cache slots.
bool arch_is_looped(std::string_view arch);

}  // namespace lgc
