"""The tools' pass-count door, source side: both context-loading tools call it, once,
guarded, and llama-bench's rows carry the count the context actually runs.

The parser half is a compiled cell (tests/test_loop_passes_arg.cpp) because the contract
there is the parser's answer. This file covers what cannot be brought up device-free: the
two tool sources, and llama-bench's own argument parser, which is not llama.cpp's common
parser (the tool parses its own argv), so the count has to be taken twice -- once in
common/arg.cpp for the examples, once in the tool.

What a red looks like, each cell named:
  - common/arg.cpp without the option: the registration cells fail, and the compiled cell
    refuses --loop-passes as an unknown argument.
  - either tool without the call: its call cell fails; without the non-zero guard, the
    absence cell fails (a model that is not looped must walk today's path, no call at
    all); without the answer check, the refusal cell fails (a refused count must exit,
    never be measured as a different loop).
  - the call after the first decode: the order cell fails.
  - llama-bench's column taken from the parameter instead of the context: the column cell
    fails -- an absent flag would print a fake 0 beside a loop that ran.
Source-text assertions, not numerics.
"""
import os
import unittest
from pathlib import Path

ARG = "common/arg.cpp"
COMMON = "common/common.h"
PPL = "tools/perplexity/perplexity.cpp"
BENCH = "tools/llama-bench/llama-bench.cpp"


def _llama_root():
    raw = os.environ.get("LLAMA_SRC")
    if not raw:
        raise unittest.SkipTest("LLAMA_SRC is unset: the patched llama tree is not available")
    root = Path(raw)
    for cand in (root, root.parent):
        if (cand / ARG).exists():
            return cand
    raise unittest.SkipTest("LLAMA_SRC has no common/arg.cpp")


class LoopPassesTools(unittest.TestCase):

    def setUp(self):
        self.root = _llama_root()
        self.arg = (self.root / ARG).read_text()
        self.com = (self.root / COMMON).read_text()
        self.ppl = (self.root / PPL).read_text()
        self.bench = (self.root / BENCH).read_text()

    def test_the_parameter_default_is_no_call(self):
        i = self.com.find("loop_passes")
        self.assertGreater(i, 0, "common.h has no loop_passes field")
        line = self.com[self.com.rfind("\n", 0, i) + 1:self.com.find("\n", i)]
        self.assertIn("0", line, "the field must default to 0, which is the tools' no-call value")
        self.assertIn("int32_t", line, "the count is an integer, as the other context-size fields are")

    def test_the_option_is_registered_for_the_two_context_tools(self):
        i = self.arg.find('{"--loop-passes"}, "N"')
        self.assertGreater(i, 0, "common/arg.cpp has no --loop-passes integer option")
        j = self.arg.find(").set_examples(", i)
        self.assertGreater(j, i, "the option has no example registration")
        tail = self.arg[i:self.arg.find(";", j) + 1]
        self.assertIn("params.loop_passes = value;", tail, "the handler must store the count on common_params")
        self.assertIn("value < 0", tail, "a negative count must be refused like the other integer options")
        self.assertIn("LLAMA_EXAMPLE_PERPLEXITY", tail)
        self.assertIn("LLAMA_EXAMPLE_BENCH", tail)

    def test_perplexity_calls_the_door_guarded_and_checked(self):
        call = self.ppl.find("llama_set_loop_passes(ctx, (uint32_t) params.loop_passes)")
        self.assertGreater(call, 0, "perplexity does not call llama_set_loop_passes with the flag")
        guard = self.ppl.rfind("if (params.loop_passes != 0)", 0, call)
        self.assertGreater(guard, 0, "the call must sit behind the non-zero guard: 0 makes no call")
        body = self.ppl[guard:self.ppl.find("\n    }", guard) + 1]
        self.assertIn("return 1;", body, "a refused count must exit non-zero, not measure something else")
        self.assertLess(guard, self.ppl.find("results = perplexity(ctx"), "the call must precede the first decode")
        self.assertLess(guard, self.ppl.find("kl_divergence(ctx"), "the call must precede the first decode")

    def test_bench_calls_the_door_guarded_and_checked(self):
        call = self.bench.find("llama_set_loop_passes(ctx, (uint32_t) inst.loop_passes)")
        self.assertGreater(call, 0, "llama-bench does not call llama_set_loop_passes with the flag")
        guard = self.bench.rfind("if (inst.loop_passes != 0)", 0, call)
        self.assertGreater(guard, 0, "the call must sit behind the non-zero guard: 0 makes no call")
        body = self.bench[guard:self.bench.find("\n        }", guard) + 1]
        self.assertIn("return 1;", body, "a refused count must exit non-zero, not write a row")
        self.assertLess(guard, self.bench.find("bool res = test_prompt(ctx"),
                      "the call must precede the first decode (the warmup prompt)")
        self.assertLess(guard, self.bench.find("bool res = test_gen(ctx"),
                      "the call must precede the first decode (the warmup generation)")

    def test_bench_takes_its_own_count_and_refuses_a_negative(self):
        i = self.bench.find('arg == "--loop-passes"')
        self.assertGreater(i, 0, "llama-bench has its own parser: the flag must be taken there too")
        tail = self.bench[i:self.bench.find("} else if", i)]
        self.assertIn("std::stoi(argv[i])", tail, "the count must be parsed as an integer")
        self.assertIn("< 0", tail, "a negative count must be refused")

    def test_bench_column_is_the_context_count_not_a_fake_zero(self):
        fields = self.bench[self.bench.find("static const std::vector<std::string> & get_fields()"):
                            self.bench.find("return fields;", self.bench.find("get_fields()"))]
        self.assertIn('"loop_passes"', fields, "the row must carry the pass count")
        ctx = self.bench.find("llama_get_loop_passes(ctx)")
        self.assertGreater(ctx, 0, "the row's count must come from the context")
        value = self.bench[self.bench.find("std::vector<std::string> values = {")::]
        self.assertIn("std::to_string(loop_passes)", value[:value.find("};")],
                      "the column must print the member the constructor set from the context")
        self.assertNotIn("std::to_string(inst.loop_passes)", self.bench,
                         "printing the parameter would put a fake 0 beside an absent flag")


if __name__ == "__main__":
    unittest.main()
