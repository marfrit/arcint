# clean-turns — fewer unwanted stops and clean tool calls in agent turns

**Open.** On `development`, both switches off by default: the think-block mask (`--think-eog-mask`, 1.2.2) and the
tool-call grammar (`--tool-grammar`, 1.2.2) for the Qwen call form, which since 1.6.2 enforces listed string values
and the inline parameter closer, and since 1.8.3 also constrains Inkling 2 Mini's JSON call form with a stricter
string rule than mainline llama.cpp's. Open: the units' settings (the operator's), a later thinking block reaching
the Inkling trigger, `tool_choice: required`, a grammar cache.

## Charter

Mission (operator, 2026-10-20): agent turns that do not stop empty and whose tool calls arrive parseable. The CSV
acceptance task is only a concentration indicator here. Per change: the CSV sanity glance (T=0 x3 plus 5 sampled at
0.7 on the served configuration) and one decode t/s number; no 30-run batteries, no statistics campaigns.

Two mechanisms, one defect family:

1. **An end of turn inside an open think block.** The turn-ending token wins a step while the think block is still
   open: finish `stop`, no content, no call. On Qwen-family models it also appears when the model *mentions* a
   control token and emits the real special token instead of the text.
2. **Tool calls parsed after the fact.** The parser runs on the finished text; a malformed or unterminated call
   block is returned as raw content with a log line. Without a grammar nothing constrains the call while it is
   generated.

The loop inside a think block is [loop-guard](loop-guard.md); a lost prefix between turns is
[turn-prefix-reuse](turn-prefix-reuse.md).

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| llama.cpp, the pin (`3e4dfa8`): `common/parsers/qwen3-coder.cpp`; `src/llama-grammar.cpp:1359-1398` (`llama_grammar_apply_impl`: rejected logits to `-INFINITY`, the turn-ender blocked while no stack is complete at `:1384-1387`), `:1313`, `:1362`, `:1407-1409` (lazy: the grammar waits for a trigger); `common/sampling.cpp:606`, `:658` (draw, test the drawn token, mask the row only on a refusal), `:690` (`common_sampler_sample_and_accept_n`), `:226-251` (word, pattern and token triggers) | the Qwen coder's call grammar built from the declared schemas, driven as a lazy grammar sampler with grammar-based rejection sampling; speculative rows accepted only as drawn | built (step 2): the same grammar (vendored as `third_party/llama-peg`), the same rejection sampling around arcint's own sampler; deviations below | `code` |
| mainline llama.cpp (`690b87d8`): `common/parsers/inkling.cpp:63-72` (the markers; reasoning ends at the block closer), `:128-131` (`open` = name, call marker and `{"name":..,"args":`, then `args` = `p.json()`), `:146` (lazy unless `required` or a response format), `:154` (trigger `<\|message_model\|>([^<])`), `:159` (Inkling 1's anchored trigger); `common/peg-parser.cpp:1745-1747` (the string rule in GBNF) | Inkling 2 Mini's call form as a lazy grammar from the tool name on; every block the model writes reaches the trigger | built (1.8.3), with three stricter deviations and the grammar dormant in the first thinking block (below) | `code` |
| NInfer (`64d10fbf`): `src/models/common/qwen/frontend/tool_grammar.cpp:16-25`, `:50-82`, `:85-106`; `src/text/grammar.cpp:106-120`, `:220-241`. Infernix (`b741710c`) carries the same form: `src/models/qwen3_5/frontend/tool_grammar.cpp:35-37`, `:134`, `:270-272` | the Qwen call grammar on xgrammar from each tool's JSON schema; the grammar prefixed by an automaton that admits any text up to the reasoning close, so it engages only after the think block; with `required` the grammar starts at the call opener; compiled grammars cached under a key of the tools, `required`, `parallel` and the reasoning close | the dormant think block is arcint's form too; `required` and the cache are not built (Open) | `code` |
| Strata (`5f0ae5b5`), FreeToken (`ba31db2`), inferzero (`39e8d1a`) | no constrained tool-call decoding found in their sources (searched for GBNF, xgrammar, llguidance, outlines, guided decoding) | - | `code` |

## Gate

- **Step 1** must be able to fail: a probe that provokes the defect ends empty with the think block open without the
  switch and continues with it; `reasoning_closed` tells an empty answer after the block closed from the defect.
- **Step 2:** a forced-malformed call is unreachable with the switch on (vocabulary probe and endpoint pair); every
  shape is red at least once with the switch off; an on arm without a call where its off twin made one fails.
- **Inkling's form:** device-free reds on llama.cpp's grammar engine and on arcint's sampler; on the card the raw-TAB
  case passes and decode with the grammar on equals off.
- **Every step:** the CSV glance stays green, decode t/s moves by no more than the run-to-run spread; the default
  stays the current behaviour until the operator decides.

## Current state

Rows before 2026-11-20 (steps 0-2, the 1.2.2 release check): cap not recorded. The Inkling rows of 1.8.3: the Arc Pro
B60 at 165 W.

### Step 0: the baseline (`measured-here`, 2026-10-20, existing logs only)

`tools/turn_defect_audit.py` counts defect classes in an agent client's logs and in the card host's journals; it
builds every control token from parts, so the file holds none. In 27 client log files (2,653 assistant turns; files
holding an excluded word skipped whole): 6 turns ended with neither text nor a call (4 at finish `stop`, 2 at
`length`), 85 aborted or errored, 8 of 2,561 calls failed at the tool on an argument or quoting error, 0 calls had
unparseable `arguments`, and 4 control tokens stood in client-visible text. In the journals, unterminated call-block
warnings: 0 in 861 completions of the coder on the Arc A770, 1 in 648 of Flash-Next and 1 in 886 of the dense agent
on the Arc Pro B60.

The empty stop is rare per turn and total per occurrence; a tail event that only a probe that provokes it can see.
Syntax failure was not the dominant cost (2 in 2,395 completions), so step 2's benefit is unreachability of the
malformed call, not repair of observed breakage. The audit's "open think block" class read the block's state from
client-visible fields (content empty, reasoning present), which cannot tell a mid-block stop from an empty answer
after the block closed; the coder battery below settled it for that model (`code`).

### Step 1: the think-block mask (1.2.2, off by default)

`--think-eog-mask` (request field `think_eog_mask`, `/props` reports it): while a think block is open (opened by the
template or by the model's own opener), the end-of-generation ids (unless `ignore_eos`), the request's
`stop_token_ids` and a second opener are masked in the sampler before the penalties and the draw; the closer is never
masked. The ids come from `llama_vocab_is_eog` over the whole vocabulary, the same predicate the stop check asks, so
the two cannot disagree. Fed in the plain, multimodal and speculative-verify loops; the verify walk keeps a draft
only if the masked sampler drew it (`code`, `src/core/sampler.cpp`, `src/exec/backend_llama.cpp`,
`src/exec/verify_walk.h`). The block's state is decided by the closer's token id (a closer spelled from ordinary
tokens stays reasoning), and the message and the final stream chunk carry `reasoning_closed`.

On the coder's served GGUF (248,320 tokens, `measured-here`, vocab only): 5 ids end generation; the think opener and
closer are one `user_defined` token each, which llama.cpp's special-token cache covers (`src/llama-vocab.cpp:3177`,
`:3399-3410` at the pin, `code`).

- **The coder (the Arc A770)**: the full battery of 5 probe shapes, both temperatures, mask off and on, 20 arms at a
  4,096 cap, every arm `reasoning_closed=true`: no turn ended inside an open block. The empty stops there are empty
  answers after the block closed, a model-quality matter the mask does not and should not touch (`measured-here`).
- **Flash-Next (the Arc Pro B60, 2026-10-20)**: a raw completions probe with `ignore_eos` showed generation going on
  past an end-of-turn token the model wrote inside its open reasoning, and the chat probe ended `stop` with empty
  content and the reasoning cut mid-sentence (`measured-here`, the operator's probe).
- **The dense agent (the Arc Pro B60)**, the 1.2.2 release check: the empty stop with the mask off, answered with
  it on (`measured-here`).

So the defect is model-specific. Since 1.2.4 the loop guard's door masks the same ids while it is open, also with
`think_eog_mask` off ([loop-guard](loop-guard.md)).

### Step 2: the Qwen call grammar (1.2.2, off by default)

`--tool-grammar` (request field `tool_grammar`, `/props`): a GBNF built per request from the declared tools
(`src/core/toolgrammar.cpp`, after the pin's `common/parsers/qwen3-coder.cpp`): the opener, a declared function, its
required parameters in any order, the optional ones, each non-string value typed by its schema, the closer; parallel
calls when the request allows them. libllama's lazy grammar sampler is triggered by the opener as one token where the
vocabulary holds it so (`src/exec/llama_toolgrammar.cpp`). The sampler draws, tests the drawn token alone and masks
the row only on a refusal; `observe()` feeds every kept token, so a rejected draft never reaches the grammar. A
non-object schema, or one the closure refuses, is the client's 400 before any token. A lost sync fails open and is
counted on the decode line instead of escaping as a 500.

Deviations from the pin's grammar, on record in `src/core/toolgrammar.h`:
- **Dormant while a think block is open.** The pin ends reasoning at the call opener and triggers there; arcint
  parses calls from the content only, so a call spelled inside the block is reasoning text. NInfer and Infernix keep
  their grammars out of the reasoning the same way (above).
- **Listed strings enforced** (1.6.2, operator decision 2026-11-09): a string value whose schema lists its strings
  (enum, const, also in anyOf / oneOf, a type array, a `$ref`) is exactly one of them. Seen served: a call arrived as
  `"kind":"<parameter=class>\nunclear"`, the model having opened a value and written the next parameter into it.
- **The inline parameter closer** (1.6.2): `</parameter>` with or without the newline before it. Seen served (a raw
  trace): a model closing short values inline never completed the canonical grammar, the end of generation stayed
  masked and the turn ran to the cap or repeated the call (67-96 parsed calls).
- **`tool_choice: required` and a named function stay lazy**, and a named function is not narrowed (Open).

Kept from the reference: a call opener spelled from text tokens does not trigger the grammar; once a call is complete
only another call or the turn-ender may follow; a call forced by the grammar is a declared function, not necessarily
the one the user meant.

The gate (`measured-here`, 2026-10-21, the coder on the Arc A770, the served flags: 98,304 context, MTP 4, q8_0:q4_0):
- Vocabulary probe (`tools/tool_grammar_probe.cpp`, no device): an adversary preferring a malformed call over a valid
  one, five shapes, plain and speculative, T=0 and two seeds at 0.7: off 30 of 30 malformed, on 30 of 30
  schema-valid; the red desync build fails 12 of the 15 speculative arms.
- Endpoint (`tools/tool_grammar_gate.py`): forced-malformed prompts, off 11 of 12 malformed, on 0 of 12 invalid,
  every shape red at least once off; reproduced after the review's fixes.
- The CSV task through a `write_file` call: 10/10 in every run, the T=0 answers byte-identical off and on; decode
  79.5 / 79.5 t/s off against 79.5 / 79.5 / 79.4 on; sample time 0.06 against 0.07 s over 681 tokens; one refusal
  costs about 0.02 s (a full-row mask). The 1.2.2 release check repeated it (decode 79.2-79.3 against 79.3-79.4).

### Inkling 2 Mini's call form (1.8.3)

The defect (`measured-here`, served, twice on 2026-11-26): a correctly framed bash call whose `command` string held
tab-indented C copied raw into a heredoc came back as raw content: the JSON held a raw TAB and `json::parse` refused
it. 1.8.0-1.8.2 refused `--tool-grammar` for Inkling (the grammar knew only the Qwen form); mainline applies a lazy
one.

The grammar (`generate_inkling_tool_grammar`, `src/core/toolgrammar.cpp:400`; `code`): triggered by the header, then
whitespace skipped, then a byte that is neither `<` nor whitespace (`<\|message_model\|>\s*([^<\s])`), the grammar
starting at the tool name; one of the request's tools, the compact `{"name":<name>,"args":` prefix, a JSON object, `}`
and `<|end_message|>`; parallel calls as the request says. `<|content_model_end_sampling|>` is the GGUF's eos and eot
id, so a completed call can end the turn. Deviations from mainline, all stricter:
- a JSON string admits no raw control byte 0x00-0x1F (the escapes stay legal), where mainline's string rule is
  `[^"\\]` plus the escapes and admits the raw TAB; a `\u` escape may not be a lone surrogate;
- `args` must be an object (the template writes one; the parser takes only one);
- whitespace after the header: mainline's trigger fires on it and its grammar then refuses that byte, so the call
  runs unconstrained; here the trigger skips it, and the grammar admits up to 8 bytes of whitespace between the
  name and the call marker (the parser trims the name).

A prompt whose last tokens are the header (an Inkling 1 template) is refused for the grammar before the prefill. The
grammar is dormant in the first thinking block of a turn, with `--think-eog-mask` on or off; that is the operator's
constraint, since on the coder the mask with a grammar dormant inside the think block gave endless turns. Under
`--tool-grammar` a tool whose name the form cannot carry (empty, starting with `<`, whitespace at either end, a NUL,
the call marker) is a 400. The parser's log line named five different rejects "unterminated"; it now names the
reason (no `{` after the marker; the object never closes; the JSON parse error; a name / args mismatch; no closer
after the object) and the failing byte, without the model's text, and still returns the block as raw content
(`tool_call_reject_message`, `src/core/toolcall.cpp`).

Evidence:
- Device-free (`tests/test_inkling_grammar.cpp`, `code` / `measured-here` on the recipe host): the GBNF on llama.cpp's
  grammar engine refuses every raw control byte in a string and accepts the escapes, and the reference's rule admits
  the raw TAB (the red arm); arcint's sampler with the production grammar on the pin's GPT-2 vocabulary emits the raw
  TAB without the grammar (the call lost) and `\t` with it; a thinking block that spells the call syntax leaves the
  grammar dormant, mask on and off, and wakes it when the tracker is unarmed.
- On the card (the Arc Pro B60 at 165 W, served, `measured-here`): the tab heredoc, the call-syntax reasoning with the
  mask off and on, two calls in one turn and a forced reject with its reason line pass; decode on 37.19 / 37.14 /
  37.18 against off 37.12 / 37.19 / 37.20 t/s. The model escapes every TAB itself, so the masking was exercised
  through a test-only bias: at a raw-TAB bias of +24 to +48 every call valid with no raw TAB (28 of 28), the unmasked
  control leaking raw TABs (+24: 3 of 3) or losing the call (+32 / +48: 0 of 6 formed).
- The trigger's search of the turn's text (`tools/inkling_trigger_cost.cpp`, the recipe host's CPU, `measured-here`):
  67 us a token after 2,000 tokens and 530 us after 16,000, against about 30 ms a token of decode; mainline's
  trigger the same.
- The agent-level run of 1.8.3's 8:4 configuration with every switch and `--tool-grammar` (one run, the Arc Pro B60
  at 165 W, `measured-here`): the task passed in ~120 min, 190 turns, 189 tool calls, the grammar armed on 190 turns
  with 0 masked draws and 0 rejects, 0 call leaks. Every switch without the grammar did not finish and leaked two
  calls (one run each, not a rate).

## Open

- **The defaults.** Both switches are off in the code; whether a unit sets them is the operator's. The coder role is
  retired (1.8.4), so no coder row will follow.
- **A later thinking block reaches the Inkling trigger** (known limit, counted, not changed; operator, 2026-11-26):
  the tracker settles after the first block, so a call spelled in a later block starts the grammar inside reasoning.
  It logs one line and adds `grammar after a later think block 1` to the decode line. Mainline feeds every block.
- **The grammar dormant in the think block** (both forms): the pin ends reasoning at the Qwen call opener and
  triggers the grammar there; arcint keeps it dormant until the block closes. A deviation from the pin, the
  operator's to accept or send back; an operator question. Price (`inferred`): with the pin's form a call spelled in
  the reasoning is constrained and then parsed as a call, which arcint's API, parsing calls from the content only,
  does not do today.
- **`tool_choice: required`** (Qwen and Inkling) and a named function stay lazy: the references' mechanism (mainline's
  non-lazy grammar for `required`, `inkling.cpp:146`; NInfer's grammar starting at the opener, `tool_grammar.cpp:76-78`)
  is not built here; the operator's to accept or send back, an operator question. Price (`inferred`): a grammar from the first generated token, carrying a
  reasoning prefix as NInfer's does, since arcint renders the generation prefix itself. No agent in the baseline sent
  either.
- **A grammar cache** keyed on the declared tools (NInfer's compiled-grammar cache): not built; an operator question.
  The per-request build is not measured alone; the probe's upper bound is 31 builds, 60 arms, the vocabulary load and
  its piece table in 7.6 s wall (`measured-here`).
- **Inkling's `args` are not checked against the tools' schemas**, as in mainline; the Qwen form types its values.
- **The tool-name 400** has a device-free cell on the grammar function, no handler-level case (`code`).
- **The empty answer after a closed block** (the coder) is a model-quality matter outside the mask; whether to pursue
  it is the operator's call.
- **Cards:** the Qwen grammar's gate (the endpoint pair, the CSV rows) ran on the coder on the Arc A770 only; no
  gate row on the Arc Pro B60's models (the 1.6.2 served traces of AREX-2 name no card). The Inkling rows are the Arc Pro B60's; no Arc Pro B70 row. Flash-Next, where the mid-block stop was
  first seen, has no masked arm on record in development's documents.

## Where it lives

- Code (`development`): `src/core/sampler.{h,cpp}` (the mask, `TokenConstraint`), `src/core/reasoning.{h,cpp}` (the
  tag table, `think_tag_pairs`), `src/core/toolgrammar.{h,cpp}` (both grammars, the trigger, the Inkling 1 check, the
  deviations' record), `src/exec/llama_toolgrammar.{h,cpp}` (the lazy sampler, the guards, the late-block watch),
  `src/exec/backend_llama.cpp` (`prepare_think_mask`, `prepare_tool_grammar`), `src/core/toolcall.cpp` (the parsers,
  the reject reasons), `src/api/handlers.cpp` (`reasoning_closed`, the decode line), `third_party/llama-peg`.
- Tests and tools: `tests/test_toolgrammar.cpp`, `tests/test_inkling_grammar.cpp` and `tools/inkling_trigger_cost.cpp`
  (on `development`), `tests/python/test_clean_turns_gate.py`, `tests/python/test_tool_grammar_gate.py`;
  `tools/turn_defect_audit.py`, `tools/think_eog_probe.py`, `tools/think_vocab_probe.py`, `tools/vocab_eog_probe.cpp`,
  `tools/clean_turns_gate.py`, `tools/tool_grammar_probe.cpp`, `tools/tool_grammar_gate.py`.
- `development`'s documents: CHANGELOG 1.2.2 (the mask, the grammar, the token-id split, `reasoning_closed`), 1.2.4
  (the door), 1.6.2 (listed strings, the inline closer), 1.8.3 (Inkling); README "Tool calls under `--tool-grammar`
  (1.8.3)".
- The step-by-step record (the endpoint legs, the gate's first misreading, the converter link test, the probe bugs,
  the review findings): this document at b17cc513; the step-2 handover: [clean-turns-handover](clean-turns-handover.md).
