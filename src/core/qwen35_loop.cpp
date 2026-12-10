#include "core/qwen35_loop.h"

#include <array>
#include <cstdlib>
#include <string>

namespace lgc {

// A fresh context runs one pass: llama_context::get_loop_passes() answers `cparams.loop_passes ?
// cparams.loop_passes : 1`, and nothing in arcint sets cparams.loop_passes at the create (the field
// is internal to llama.cpp; llama_set_loop_passes is the public door). One pass is the unlooped
// model, so a looped file served without the switch is a deliberate choice, not an accident, and
// the boot line says the number.
int qwen35_loop_implicit_passes() {
    return 1;
}

std::string qwen35_loop_refusal(int asked, const LoopServed& served, bool drafter) {
    if (asked < 0) return "--llama-qwen35-loop-passes needs a pass count >= 1 (0: the context's own default of one pass)";
    if (asked == 0) {
        // nothing asked: the switch is off and the count is the context's default. A looped file that
        // declares no ceiling is still worth naming here, because the operator cannot ask for a count.
        if (served.present && served.max < 1)
            return "a qwen35_loop file whose loop.max_passes is " + std::to_string(served.max) +
                   ": the artifact declares no pass the trunk can run, so there is nothing to serve";
        return std::string();
    }
    if (!served.present)
        return "--llama-qwen35-loop-passes " + std::to_string(asked) +
               ": the loaded model is not a looped file (arch qwen35_loop), so it has no pass count";
    if (drafter)
        return "--llama-qwen35-loop-passes " + std::to_string(asked) +
               ": a drafter (--llama-mtp, --llama-dflash-gguf) shares the context's decodes, and the "
               "loop's passes run in the same graph; serve one of the two";
    if (asked < 1) return "--llama-qwen35-loop-passes needs a pass count >= 1 (0: the context's own default of one pass)";
    // The ceiling first: a count above loop.max_passes has no trained trunk to run on, and no reserve
    // buys one. Then the reserve, which is memory and the operator's to change at the start.
    if (served.max < 1)
        return "a qwen35_loop file whose loop.max_passes is " + std::to_string(served.max) +
               ": the artifact declares no pass the trunk can run, so --llama-qwen35-loop-passes " + std::to_string(asked) + " cannot serve";
    if (asked > served.max)
        return "--llama-qwen35-loop-passes " + std::to_string(asked) + ": the file was trained to run at most " +
               std::to_string(served.max) + " passes (loop.max_passes" +
               (served.file > 0 ? ", its own loop.count is " + std::to_string(served.file) : "") +
               "); serve a count of " + std::to_string(served.max) + " or less";
    if (asked > served.reserved)
        return "--llama-qwen35-loop-passes " + std::to_string(asked) + ": the load reserved cache rows for " +
               std::to_string(served.reserved) + " passes of the " + std::to_string(served.max) +
               " the file allows, and a pass runs on rows that exist. The reserve is a quantity of the load, not of this flag: it is "
               "(passes - 1) * (loop.end - loop.start) extra rows per sequence, " +
               std::to_string(served.core > 0 ? served.core : 0) + " rows a pass here. Start with LLAMA_QWEN35_LOOP_PASSES >= " +
               std::to_string(asked) + " in the environment to pay for it, or serve " + std::to_string(served.reserved) + " or less";
    return std::string();
}

// atoi, as the engine reads the variable: leading spaces, an optional sign, then digits; a value
// that does not start that way, or starts with zeros, is 0, and 0 means the replay list was never
// consulted. Testing something wider (a non-empty string, say) would refuse a start the engine
// serves with replay off, which is the right behaviour for a looped file, so the parity is the
// whole function. Past int range atoi is UB in theory; a magnitude that large is on either way.
namespace {
bool replay_env_means_on(const std::string& v) {
    size_t i = 0;
    while (i < v.size() && (v[i] == ' ' || v[i] == '\t' || v[i] == '\n' || v[i] == '\r' || v[i] == '\f' || v[i] == '\v')) ++i;
    if (i < v.size() && (v[i] == '+' || v[i] == '-')) ++i;  // the sign cannot make a non-zero value zero
    long       value = 0;
    bool       any   = false;
    for (; i < v.size() && v[i] >= '0' && v[i] <= '9'; ++i) {
        any   = true;
        value = value < 1000000000L ? value * 10 + (v[i] - '0') : 1000000000L;
    }
    return any && value != 0;
}
}  // namespace

// The arches the engine's replay gate names (src/llama-memory-recurrent.cpp, the LLAMA_GDN_REPLAY
// block). The list lives in the engine and is matched on the arch; a looped file whose arch is not in
// it keeps the snapshot planes, so this mirror decides what the server may stay quiet about. The cell
// in the loop test reads the engine's own text and fails if the two drift.
static const std::array<std::string_view, 5> GDN_REPLAY_ARCHES = {
    "qwen35", "qwen35moe", "qwen4exp", "qwen35_loop", "qwen4exp_loop",
};

bool gdn_replay_lists(std::string_view arch) {
    for (const std::string_view a : GDN_REPLAY_ARCHES)
        if (a == arch) return true;
    return false;
}

bool arch_is_looped(std::string_view arch) {
    // The looped loaders of the series are qwen35_loop, qwen4exp_loop and the inkling2 loop; every
    // one of them carries the suffix the arch string ends with (llm_arch_from_string matches it the
    // same way), and no unlooped arch name does.
    return arch.size() > 5 && arch.compare(arch.size() - 5, 5, "_loop") == 0;
}

std::string qwen35_loop_replay_refusal(std::string_view arch, const std::string& gdn_replay) {
    if (!arch_is_looped(arch) || gdn_replay_lists(arch) || !replay_env_means_on(gdn_replay))
        return std::string();
    const std::string a(arch);
    return std::string("LLAMA_GDN_REPLAY=") + gdn_replay + " on a looped file (arch " + a +
           "): rollback by "
           "replay is a list of arches in the engine's recurrent memory, and it holds qwen35, qwen35moe, "
           "qwen4exp, qwen35_loop and qwen4exp_loop - not this one. The load goes on with the snapshot "
           "rollback planes of the earlier patch, "
           "and its only note is that replay is 'off (snapshot planes)', without saying that the arch was the "
           "reason: the lane then evicts and restores a sequence's state by another mechanism than a qwen35 "
           "lane does, which is what the variable was set to avoid. Either unset LLAMA_GDN_REPLAY (or set it "
           "to 0) to serve the looped file as it stands, or admit " + a + " to that list - an engine change, "
           "and one that needs the looped trunk's cache rows checked against what replay restores.";
}

}  // namespace lgc
