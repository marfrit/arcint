# turn-prefix-reuse — a served conversation's next turn finds the previous turn in the lane's cache

**Open.** Three causes of a lost prefix are fixed on `development` (1.8.2, 1.8.3); the fourth, a split the model
sampled and the tokenizer would not produce, is handled for Responses continuations (toward 1.8.5), with its card
row for that class owed and no counterpart on the Chat Completions route.

## Charter

A client sends a conversation's whole history every turn. The lane keeps the ids it last served: the prompt and
every token it emitted (`src/exec/backend_llama.cpp:2234`). The next request is rendered, tokenized, and its ids
are compared with the lane's from the first position (`kv_prefix_common`, `src/exec/kv_prefix.h:21-29`, called at
`backend_llama.cpp:2134`). Everything before the first differing id is reused. Where the memory cannot step back
to that point (a recurrent state, a sliding window that would be left short), the lane resumes from its newest
checkpoint inside the prefix, or else starts over (`backend_llama.cpp:2135-2153`) (`code`). So any change in the
ids of earlier text costs a re-read from that point. On Inkling 2 Mini at q8_0 KV before 1.8.3, which had no
checkpoints there, that meant the whole prompt.

This campaign owns each cause of such a change between turns, its fix, and the evidence that a follow-up turn's
cache covers the previous turn's prompt and output. The Responses API surface (`arcint.return_output_ids`, the
event mapping) is recorded in [feyntalk](feyntalk.md). Checkpoint restore is recorded in
[kv-checkpoint-restore](kv-checkpoint-restore.md).

## Reference to follow

| reference | what a continuation serves | how arcint compares | class |
|---|---|---|---|
| llama.cpp, the pin (`3e4dfa8`): `tools/server/server-context.cpp:582`, `:3608-3610`; `server-common.h:248`; `server-chat.cpp:10-11`; `server-common.cpp:925-938` | the slot appends each sampled token; the next prompt is re-tokenized and matched on ids; `/v1/responses` refuses `previous_response_id`; a prompt may be sent as ids, so only a client that keeps them avoids the re-tokenization | the same match; arcint keeps the ids on the server side for a Responses continuation | `code` |
| Strata (`5f0ae5b5`): `serve/responses.py:432-436`; `tools/strata_tokenizer.py:416-432`, wired at `serve/server.py:5013-5023`; `serve/split.py:188`, `:356` | stateless Responses (`previous_response_id` refused); `PromptEncoder` reuses an earlier prompt's ids at a special-token boundary; the engine reuses the common id prefix (Open) | the tokenizer's ids, as on arcint's Chat Completions route: a sampled split ends the match there | `code` |
| NInfer (`64d10fbf`): `src/serve/openai_responses_store.h:3-5`, `:21-39`; `src/models/common/qwen/prefix_identity.h:22`, `:55`, `:46-47` | a stored Responses context is kept as chat turns, flattened and re-rendered; the resident prefix appends the generated tokens and an exact token comparison decides reuse | re-rendered and re-tokenized; no splice of the emitted ids found | `code` |
| Infernix (`b741710c`): `src/serve/prefix_miss.h:3-4`, `:28-45`, `:53-56` | a prefix-miss record: a request that computes at least 4,096 prompt tokens is compared with the last 16 contexts (prompt and output), classed Diverged or Evicted, with 64 tokens on each side of the divergence | not built here (Open) | `code` |
| inferzero (`39e8d1a`): `tools/server.cpp:821`, `:903-910` | the common id prefix, then the largest resume point inside it | the same match and checkpoint rule | `code` |
| FreeToken (`ba31db2`): `python/freetoken/server/responses_api.py:10-12`; `python/freetoken/kvcache/base.py:233` | stateless Responses (`previous_response_id` ignored); a radix prefix cache on ids | the same match | `code` |
| arcint's own earlier form, feyntalk token mode ([feyntalk](feyntalk.md), the `arcint.input_ids` rule) | the server concatenates the stored prompt ids, the stored output ids and the client's delta ids | never served: `arcint.input_ids` is refused on `development` (`src/api/responses.cpp:571-583`) | `code` |

None of the six trees splices the model's emitted ids into a continuation (`code`, the files above read for it).
The splice described under Current state is arcint's own mechanism.

## Gate

- **Cache.** On a two-turn continuation, the second turn's `cached_tokens` equals the first turn's prompt plus
  output, exactly, on the class each fix is for. For a tool loop, every follow-up turn hits.
- **Answers right** on every turn, by the answer-level bar of `CLAUDE.md`. A spliced prompt differs from the whole
  render's tokenization only where the emitted ids, or the seam between the stored and the new text, tokenize
  differently (`code`).
- **Byte identity where the rule says so.**
  - Without `arcint.return_output_ids`, every Responses body is unchanged, except the token counts of a spliced
    continuation.
  - With unique call ids, the Inkling render is byte-identical to 1.8.2's.
  - A history without call ids still starts at `call_0`.
- **Red first.** Each rule's tests fail on the base before the change.

## Current state

The card figures are from the Arc Pro B60 with served Inkling 2 Mini. The 1.8.1-1.8.3 rows ran at 165 W (B60). The
stored-ids rows ran uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70), on a freshly
started unit. Depth and KV precision are given where the CHANGELOG states them, and named as not recorded where it
does not.

### The causes and their fixes

| cause | how the ids changed | fix | evidence |
|---|---|---|---|
| the tokenizer lacked `ignore_merges` | 337 vocabulary entries (239 with a leading space) were split by the BPE merges, e.g. ` welches` (171256) became ` `, `welch`, `es` (220, 31889, 590); the model samples the single token, so the re-tokenized history no longer matched the lane | 0210 (1.8.2, mainline `d2bceda3d`) | CPU red / green on ` welches`, ` voices`, ` kwargs`, control ` welcher`; on the 1.8.1 unit, two of two turns with ` welches` missed and six control turns hit. About one occurrence in 18k-24k tokens of English or C++, none in 24k of German notes (`measured-here`) |
| tool call ids repeated across turns | every response numbered from `call_0`; Inkling's template looks a nameless tool result's id up over all messages and appends every match (`readbash`), rewriting earlier text | 1.8.2: a response's calls are numbered after the highest `call_N` in the history (`next_call_index`, `src/core/toolcall.cpp:559`), on both routes, streamed and not, input and stored ids alike | the operator's 5-turn tool test on the 1.8.1 unit: prefix hits in the 4 follow-ups, 1 as-is and 4 with unique ids; a miss cost about 48 s at 41k tokens, q8_0 KV (`measured-here`) |
| a client or proxy rewrites ids per turn | the same merge as above, with ids arcint did not mint | 1.8.3: for the Inkling dialect, a tool result without a `name` gets the name of the call it answers (`tool_result_call_name`, `src/exec/chat_json.h:22`; `src/core/dialect.h:58`). The nearest earlier assistant turn with the id wins, and duplicate ids pair by position. A client's `name` is kept | a `name` on the result gave 4 of 4 hits on the served unit (`measured-here`) |
| the model samples a split the tokenizer would not produce | the stored turn's text re-tokenizes to other ids | stored output ids, below | below |

The 1.8.2 card gate on the Inkling unit's flags: 21 of 21 word turns and 4 of 4 tool turns reused the cache, where
1.8.1 reused 1 of 4 (`measured-here`; KV precision and depth not recorded).

### Stored output ids (toward 1.8.5, Responses only)

- **What is stored.** A stored turn keeps the ids of the prompt it served and the id of every emitted piece. This
  holds in text and token mode, streamed and not (`src/api/responses_state.cpp:184-189`). A piece without an id
  (a stop sequence that cut a token) leaves the turn without ids (`output_ids_of`,
  `src/api/responses.cpp:1293-1304`).
- **The splice.** A `previous_response_id` turn serves the stored prompt ids, then the output ids, then the rest of
  its own render tokenized alone (`src/api/responses.cpp:1156-1214`). It does so only when all three hold:
  - the ids are complete;
  - `truncation: "auto"` dropped no reasoning block in either turn;
  - the render starts with the stored prompt and the emitted text byte for byte.

  Otherwise the render is tokenized whole, and the first fallback of each reason prints one INFO line a process
  (`no-ids`, `truncated`, `render-differs`; `:992-1012`). A spliced count that reaches the lane's context gets the
  same 400 as an overflowing render (`code`).
- **Store cost.** Each id costs 4 bytes against `--responses-store-bytes` (16 MiB a lane). A 100,000-token prompt's
  entry holds about 400 KB more than before, so fewer long turns stay (`code`).
- **CPU evidence** (`measured-here`, the unit tests):
  - the 16 cases of `tests/test_responses_outids.cpp` are green, and so is the unit runner's 1,193;
  - 14 red builds (`ARCINT_OUTIDS_RED=1..14`) each fail the cases their rule names;
  - 15 of the 16 cases are failed by at least one red build; the entry-without-ids case is a control.
- **Card evidence** (`measured-here`, uncapped as above; KV precision and depth not recorded): two two-turn
  continuations with `arcint.return_output_ids`, one streamed and one non-streamed whose first turn carried reasoning.
  - The second turn's cached tokens were the first turn's prompt plus output exactly: 26 + 50 = 76 and
    32 + 55 = 87.
  - `arcint.output_ids` held the first turn's output, no fallback line was logged, and the answers were right.
  - A first turn cut by `max_output_tokens` (status `incomplete`) is not re-rendered byte for byte, so its
    continuation takes `render-differs` and is tokenized whole.

### Open

- **The class it is for, on the card.** A non-streamed continuation whose German first answer has ` welches`, with
  a cap that lets both turns finish. Until it is green, the item is not in a production unit or a release
  (CHANGELOG).
- **The `max_output_tokens`-cut turn** always falls back (`measured-here`). Why the re-render differs is not
  recorded; the root cause is owed before any change.
- **A turn that ends in a tool call** has no card row. The Inkling dialect replays a call's arguments as an object
  (`src/core/dialect.h:52`), so the re-rendered call may not equal the emitted text byte for byte. The splice would
  then not engage in a tool loop (`inferred`); the fallback keeps it correct either way (`code`).
- **Templates that drop reasoning** before a new user message re-render the stored turn without its block, which is
  `render-differs` by construction (the case `outids_text_mismatch_falls_back`, `code`). Which production templates
  do this per turn is not measured.
- **The overflow 400 on a spliced count** has no CPU case and no card row (`code`, the 16 cases read).
- **The Chat Completions route** keeps no turn. Its history is re-tokenized whole, so a sampled split still ends the
  match there. Since 1.8.3 the lane resumes from its newest checkpoint inside the prefix (`code`). The rate of
  sampled splits the tokenizer would not produce is not measured.
- **Other models and the Arc Pro B70.** Only Inkling 2 Mini on the Arc Pro B60 has rows.
- **Strata's `PromptEncoder`** (`tools/strata_tokenizer.py:416-432`, wired at `serve/server.py:5013-5023`) is the
  reference's mechanism, not built here; an operator question. It takes the ids of an earlier prompt up to a
  special-token boundary both prompts share and encodes only the rest, with the same ids as a full encode. Price:
  arcint tokenizes the whole render each turn, and that encode time is not measured here; the reference's own
  comment puts a full re-encode at hundreds of milliseconds at 100K tokens (`tools/strata_tokenizer.py:419-421`,
  `code`; for arcint `inferred`).
- **Infernix's prefix-miss record** is the reference's mechanism, not built here; an operator question. Price
  (`inferred`):
  - per request that prefills 4,096 tokens or more, one id comparison against up to 16 kept contexts;
  - the contexts' ids at 4 bytes an id, about 6.4 MB for 16 contexts of 100k tokens.

  Today arcint shows a miss only as a drop in `cached_tokens`.
- **The record.** The code's comments cite a feyntalk section "stored output_ids" (`src/api/responses.cpp:992`,
  `:1156`, `:1482`; `responses_state.cpp:184`; `responses_stream.cpp:524`). [feyntalk](feyntalk.md) has no section
  or heading of that name: the words appear only inside its token-mode rule, the `arcint.input_ids` concatenation
  `stored.prompt_ids ∪ stored output_ids ∪ input_ids` (refused on `development`), and its State section carries the
  unspliced text-mode rule `stored.prompt ∪ stored output ∪ new input`. The spliced continuation's record is this
  document; on `development` its description is `docs/feyntalk.md` "Continuations".

## Where it lives

- `development`:
  - CHANGELOG 1.8.2 (the tokenizer, unique call ids), 1.8.3 (the tool result name), and the entry toward 1.8.5
    "Responses continuations are built from the model's own ids";
  - `contrib/llama.cpp/patches/0210-vocab-inkling2-ignore-merges.patch` and its README section;
  - `docs/feyntalk.md` "Continuations"; README "Running"; `llm.txt`.
- Code:
  - `src/exec/kv_prefix.h` (the match);
  - `src/exec/backend_llama.cpp` (prefill, checkpoint fallback);
  - `src/core/toolcall.cpp` (`next_call_index`, `number_calls`);
  - `src/exec/chat_json.h`, `src/core/dialect.h` (the tool result name);
  - `src/api/responses.cpp`, `responses_state.cpp`, `responses_stream.cpp` (the stored ids, the splice,
    `arcint.return_output_ids`);
  - the red arms behind the CMake option `ARCINT_OUTIDS_RED`.
- Tests: `tests/test_responses_outids.cpp`.
- Related: [feyntalk](feyntalk.md), [kv-checkpoint-restore](kv-checkpoint-restore.md),
  [inkling2-mini-b60](inkling2-mini-b60.md), [clean-turns](clean-turns.md).
