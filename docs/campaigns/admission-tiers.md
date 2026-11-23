# Admission tiers: "optimized for", "verified", "runs"

Status: design note for 1.8.1, operator decision 2026-11-22; tier assignment decided 2026-11-23 (below). It is built after spill guard step 2 (a start that does
not fit the card is refused from the load-time memory line, measured against the driver's card total, not OpenCL's).
Nothing here is implemented yet.

## The decision

The hard admission refusal (`src/core/admission.cpp`, `admission_refusal`) gives way to three tiers:

- **optimized for**: arcint's own kernels or fast path, the release gates passed, numbers in the README. Today:
  Inkling 2 Mini, the Qwen3.8 27B agent, Flash-Next.
- **verified**: the generic path, with KL, acceptance and a served check passed. Today: the coder (iwolucion v4) and
  Dory1.0-4B.
- **runs**: anything libllama loads that passes the memory guard. There is no promise. The server warns at start, and
  `/props` reports the tier.

## What the admission table encodes beyond geometry (`code`, qfndev 748c82ab)

`admit_model` returns an `AdmittedModel`. Outside `admission.cpp` the backend reads it in three places only
(`src/exec/backend_llama.cpp` around lines 807-857):

1. **The chat dialect.** `dialect_of(admitted)` gives Mistral Small 24B the Extended think tags, Gemma 4 E4B its own
   channel, Inkling its own block framing, and **everything else the Qwen dialect**. The template then overrides
   this for Inkling only (`dialect_from_template`, `src/core/chat.cpp`). The dialect drives several things:
   - think-tag splitting;
   - the tool-call parser;
   - whether `--tool-grammar` is allowed (refused for Gemma 4 and Inkling);
   - argument replay;
   - whether the gateway renderer material, and with it token mode, is built (lines 1214ff: refused for Gemma 4 and
     Inkling, built for every Qwen-dialect model).
2. **A missing chat template.** It is allowed only for Llama 2 7B (the token-id `/v1/completions` model) and for
   `--tts`, both with a ChatML fallback. Any other model without a template is refused (line 1183).
3. **Dory's loop wiring.** `dory_resolve`, `dory_check_max` and `dory_check_loaded` run when the admitted model is
   Dory. The layer-count checks refuse a loop count that did not take effect.

The rest of what the admission note mentions is not keyed on the admission result:

- **Physical block count:** a looped model's layer count for the geometry match is chosen by the architecture string
  (`dory`, `inkling2_loop`, line 790). It matters only for the match itself.
- **KV budgeting:** there is no per-model formula. Sizing is libllama's own; the memory line (`llama_get_memory_breakdown`)
  reports it, and spill guard step 2 turns that report into a refusal. This is the generic piece the tiers depend on.
- **Context checkpoints:** generic. `can_snapshot` comes from `llama_model_is_hybrid` / `llama_model_is_recurrent`
  (line 1155).
- **MTP:** generic in its wiring. The head file is probed and refused by its own contents (`mtp_head_file_refusal`).
  Only the log line about a head without `output.weight` names `qwen35moe`.
- **reasoning_effort handling and the strict effort set:** read from the template text, not from the table.
- **Expected downgrades:** keyed per unit (`tests/acceptance/expected-downgrades.json`), not per architecture.

## What an unknown architecture needs: the fallback defaults

Dropping the refusal is safe only once these defaults are in place. Each is a refusal or a neutral default, never a
silent guess.

| Concern | Today, for a non-admitted model | Needed for "runs" |
|---|---|---|
| Dialect | (refused; an admitted one falls to Qwen) | **A neutral dialect**: split think blocks only where the vocabulary holds think tags as single tokens (`build_think_ids` already finds them by id), otherwise leave the text alone. Parse no tool calls; return the raw text and say so in the start warning. `--tool-grammar` refused. The Qwen dialect only when the template carries the Qwen call form. |
| Token mode / renderer material | built for every Qwen-dialect model | **Off for "runs"**: the material advertises the Qwen parser rows, which an unknown model's output would not match. |
| No chat template | refused | **Refuse chat routes with a 400 that names the cause**, and serve `/v1/completions` (token ids and text) only. No ChatML fallback: it would render a prompt the model was never trained on. |
| Looped or other custom-layer models | Dory: wired; Inkling: own patches | Nothing to add. libllama either builds the graph or fails the load, and the load failure is the refusal. |
| Ops the card declines | the DOWNGRADE lines and `/props` `downgrades` (0111) | **Count them in the start warning**: weights on the host, CPU-side ops and graph splits. An unknown model on CPU islands is slow, not wrong, and the operator should read that at start. |
| Memory | spill guard step 1 (a guard in the windows), step 2 owed | **Step 2 is the prerequisite**: the memory line refuses a start that does not fit, using the driver's card total. |
| Downgrade gate | per unit | "runs" models have no entry. Report their downgrades; gate nothing. |
| Sampling defaults | the unit's flags | Unchanged. The unit or the request decides. |

So the "runs" tier needs one new fallback default, **the neutral dialect**, plus three refusals or warnings: no
token mode, a 400 for chat routes without a template, and the downgrade count in the warning. "verified" and
"optimized for" need no fallback: they are recorded identities (architecture plus geometry, as today) with their
dialects named.

## Which tier each admitted model goes into

The tiers are keyed like today's table: architecture plus geometry. One change matters: `qwen35`, `qwen35moe`,
`qwen4exp` and `qwen2vl` are admitted today at **any size**. Under the tiers, only the measured sizes keep
"optimized for" or "verified"; other sizes become "runs", with the Qwen dialect kept because the template carries
the Qwen forms.

Operator decision (2026-11-23): only measured sizes keep a tier; Qwen2-VL is verified; Gemma 4 E4B, Granite 4.2 8B and
Mistral Small 24B (Cydonia) are "runs"; the "runs" defaults are as below.

| Model | Tier | Evidence on the record (CHANGELOG) |
|---|---|---|
| Inkling 2 Mini | optimized for | the 1.8.0 gates |
| Qwen3.8 27B (the agent, `qwen35` at its geometry) | optimized for | every release gate since 1.5 |
| Qwen3.8 Flash-Next (`qwen4exp` at its geometry) | optimized for | every release gate since 1.5 |
| The coder, iwolucion v4 (`qwen35moe` 35B-A3B) | verified | release A/Bs and acceptance 10/10 up to 1.7.0 |
| Dory1.0-4B | verified | 11 of 11 checks, 1.6.2 and 1.7.0 |
| Gemma 4 E4B | runs | KL and op gates with 0106/0107/0110 (1.6.1); never served by a unit |
| Granite 4.2 8B | runs | prefill figures and 0 downgrades (1.6.1); no KL or acceptance recorded |
| Mistral Small 24B (the writer, Cydonia) | runs | same text in both A/B arms (1.6.x gates); no KL recorded |
| Qwen2-VL (`qwen2vl`, the VLM) | verified | the C1/C2 gate 9/9 (1.2.0); same text in the A/B arms |
| Llama 2 7B | verified (`/v1/completions` only) | the KL arms of every ladder gate |
| Qwen3-TTS (`--tts`) | verified (the speech routes) | B3/C4 (1.2.0) |

## Order of work

1. Spill guard step 2: the refusal from the memory line, against the driver's card total.
2. The tier table in `admission.cpp`. `admit_model` returns a tier plus the model; the refusal is kept only for a
   load that libllama refuses or that fails the memory guard.
3. The neutral dialect and the three "runs" rules, each with a red case: a "runs" model must not build renderer
   material, must refuse a chat route without a template, and must warn with its downgrade count.
4. `/props` `admission_tier` and the start warning, with unit tests for each tier's text.
5. A served check with one model from outside the table. It should be a small one, for example a Llama 3 or Mistral
   7B GGUF, so it fits the card next to the units' windows.
