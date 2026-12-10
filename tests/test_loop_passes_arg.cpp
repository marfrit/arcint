// The tools' pass-count door, parsed: --loop-passes N on the patched tree's common
// argument parser. Device-free: the parser reads the option table and the argv, it
// loads no model and touches no device.
//
// Why this is a compiled cell and not a text scan: the contract is the parser's
// answer, not its source. An absent flag must leave common_params::loop_passes at
// 0 (no call is the tools' path for a model that is not looped), a given count
// must land as given, and a value the option refuses must make the parse answer
// false -- the same shape --repeat-last-n has, where the handler's exception is
// turned into a refusal instead of a silently kept default.
//
// The option is registered for the two examples that load a context (perplexity,
// bench) and for no other, so a tool that cannot make the call does not advertise
// the flag. llama-bench parses its own arguments and takes the count in that
// parser too; that half is a source tripwire (tests/python/test_loop_passes_tools.py),
// because bringing its parser up here would mean compiling the whole tool.

#include "arg.h"
#include "common.h"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;

static void check(const char * name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failures += ok ? 0 : 1;
}

static bool parses(const std::vector<std::string> & args, common_params & params, enum llama_example ex) {
    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (const auto & a : args) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    argv.push_back(nullptr);
    return common_params_parse((int) args.size(), argv.data(), params, ex);
}

static bool offers(const char * arg, enum llama_example ex) {
    common_params params;
    const auto ctx = common_params_parser_init(params, ex, nullptr);
    for (const auto & opt : ctx.options) {
        for (const auto & a : opt.args) {
            if (std::string(a) == arg) {
                return opt.handler_int != nullptr;
            }
        }
    }
    return false;
}

int main(void) {
    // the field's own default: an untouched params has no count to call with
    {
        common_params params;
        check("the default is 0, which makes no call", params.loop_passes == 0);
    }

    // the option reaches the two examples that load a context, and only those
    check("perplexity offers --loop-passes as an integer", offers("--loop-passes", LLAMA_EXAMPLE_PERPLEXITY));
    check("bench offers --loop-passes as an integer", offers("--loop-passes", LLAMA_EXAMPLE_BENCH));
    check("completion does not offer --loop-passes", !offers("--loop-passes", LLAMA_EXAMPLE_COMPLETION));

    // absent: parses clean, stays 0
    {
        common_params params;
        check("an absent flag parses", parses({"probe", "-m", "none.gguf"}, params, LLAMA_EXAMPLE_PERPLEXITY));
        check("an absent flag leaves 0", params.loop_passes == 0);
    }

    // given: lands as given
    {
        common_params params;
        check("--loop-passes 3 parses", parses({"probe", "-m", "none.gguf", "--loop-passes", "3"},
                                               params, LLAMA_EXAMPLE_PERPLEXITY));
        check("--loop-passes 3 lands as 3", params.loop_passes == 3);
    };

    // the run's own count: 0 is the flag's "no call", accepted and kept
    {
        common_params params;
        check("--loop-passes 0 parses", parses({"probe", "-m", "none.gguf", "--loop-passes", "0"},
                                               params, LLAMA_EXAMPLE_PERPLEXITY));
        check("--loop-passes 0 keeps 0", params.loop_passes == 0);
    }

    // refused like the other integer options: a negative count and a non-number
    {
        common_params params;
        check("--loop-passes -1 is refused", !parses({"probe", "-m", "none.gguf", "--loop-passes", "-1"},
                                                     params, LLAMA_EXAMPLE_PERPLEXITY));
        check("a refused count leaves 0", params.loop_passes == 0);
    }
    {
        common_params params;
        check("--loop-passes <not a number> is refused",
              !parses({"probe", "-m", "none.gguf", "--loop-passes", "x"}, params, LLAMA_EXAMPLE_PERPLEXITY));
        check("a non-number leaves 0", params.loop_passes == 0);
    }

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    return 0;
}
