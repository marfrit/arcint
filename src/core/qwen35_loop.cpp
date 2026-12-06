#include "core/qwen35_loop.h"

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

}  // namespace lgc
