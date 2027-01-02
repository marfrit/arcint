# arcint — Design

State as of 2026-12-21: arcint **1.9.6**, released 2026-12-21 (tag `v1.9.6`; the
`CHANGELOG.md` entry is headed 2026-12-20; 1.9.5 released 2026-12-17)
on llama.cpp **`74e7f44`** (2026-12-03) with the patch series
`contrib/llama.cpp/patches`: 407 patch files, the 12 folded ones
(`0000-01` to `0000-12`, the former 0001-0096; `FOLDED.md` there resolves the old
numbers) and 0097-0586 one by one (0119-0123, 0125, 0126 and 0129-0131n are the KV window, an opt-in; 0126 also widens `GGML_MAX_SRC` for every tensor). One engine: libllama with
ggml's OpenCL backend and arcint's Intel kernels. Three language services run
in production on Intel Arc cards: the dense Qwen3.8-27B agent on the 24 GB Arc
Pro B60, Qwen3.8-Flash-Next (125B-A6B) on the 32 GB Arc Pro B70 since 1.8.x
(on demand on the B60 before), and since 1.8.0 Inkling 2 Mini on the B60; the MoE coder on the 16 GiB Arc A770
was retired with that card after 1.7.0. Since 1.1.0 an image service (Z-Image Turbo;
since 1.1.1 also Qwen-Image and FLUX.2 klein, one unit each)
runs on the B60 on demand: stable-diffusion.cpp's `sd-server` built against
the same patched ggml tree, a separate binary (§3.11). Since 1.2.0 voice
and vision run on the B60 on demand, one unit each: image input
(Qwen2.5-VL) and text to speech with enrolled voices (Qwen3-TTS) in
arcint's own binary through llama.cpp's `libmtmd`, speech to text in
whisper.cpp's server on the same ggml, a separate binary
(`docs/speech-service.md`, `docs/milestone-1.2.0.md`).

**History.** Until 0.7.12 arcint also had an OpenVINO engine: OpenVINO IRs on
a patched GPU plugin (`marfrit-openvino`, plugin patches 0003-0077), with
arcint's own paged KV, prefix cache, host prefix tier, measured admission and
a Flash-Next expert tier between card and RAM. It was retired by the
operator's decision of 2026-10-15 (charter item A6,
`docs/milestone-1.0.0.md`). Its design, its record index (§7.0.2a-§7.0.2da)
and every document of that era are kept at the tag **`openvino-history`**:
`git show openvino-history:DESIGN.md`, or
<https://github.com/marfrit/arcint/tree/openvino-history>.
`docs/history.md` lists the retired documents. A citation of the form "DESIGN
§7.0.2x" anywhere in the record points into that tagged DESIGN.md.

Every disposition below carries its evidence class: `paper` (a published
text), `code` (read in source), `measured-here` (run on this project's
cards), or `decision` (the operator's, dated). Measurements name card,
depth, KV precision and configuration. Debugging narratives and superseded
numbers live in the campaign documents and in git history, not here.

How to read it: §1-§6 are the architecture, the rules and the serving
surface; §7 is the state of play; §8 is the open work, each item against the
reference that already does it.

## 1. The one idea

llama.cpp is the model runtime and ggml's OpenCL backend the kernel library;
arcint is the serving layer and the Intel work below it. arcint owns the HTTP
surface, chat templates, tool calls and reasoning, the sampler, named lanes
and their admission, speculative decoding with the model's own MTP head, the
context checkpoints a lane resumes from, the expert-cache policy and the
CPU's share of its misses, and the kernels that make ggml fast on Arc. The
GGUF is served as published, with no export step.

The kernels are the reason the engine is usable here at all. Stock ggml
OpenCL is tuned for Adreno: on the B60 the dense 27B prefilled 71 t/s and
decoded 10.3 t/s, and the coder's K-quant experts ran on the CPU
(`measured-here`, llama-bench, 2026-10-03). With the series the same files
serve at 695 t/s prefill at 55k tokens, the coder decodes 44-51 t/s and
Flash-Next 43 t/s (§7).

**References first.** Inference-engine expertise lives in the reference
engines, and their source is the design reference (operator rule,
2026-10-01; `CLAUDE.md`, `AGENTS.md`):

- **Strata** (`~/src/Strata-ref`), written for Qwen3.8-Flash-Next on one
  12 GB GPU plus RAM: expert cache with an adapt rule, CPU-computed misses
  through a doorbell, multi-token MTP drafting, prefill streaming of the
  non-resident experts (`code`; paper `docs/paper/Strata-Paper.pdf`). Its
  README reports, on an RTX 5070 + Ryzen 5 7600 + 64 GB DDR5, IQ3_XXS: 62
  t/s decode on a short chat, 49 t/s at 128K, 1,750 t/s prompt reading at
  32K (`paper`).
- **FreeToken** (`~/src/FreeToken-ref`), an edge-MoE engine: CPU-resident
  experts, one GPU LRU expert pool, bandwidth-adaptive split, double-buffered
  prefill streaming (`code`; paper arXiv 2608.16157).
- **Infernix** (`~/src/Infernix-ref`), CUDA Flash-Next on one GPU: a global
  LFRU expert cache, layer-walk prefill, a shared prefix cache
  (`docs/campaigns/research-infernix.md` (on tag `qfndev-history`)).
- **llama.cpp** itself (CUDA and Vulkan backends for kernel shapes, its
  server for checkpoints and slot batching), **NInfer** (`~/src/ninfer`;
  dense models fully resident on one GPU), **vllm-xpu-kernels** and
  **sycl-tla** (Xe2 kernels).

An arcint measurement counts against a reference technique only if it tested
the reference's mechanism; a conflict between a reference mechanism and an
invariant here goes to the operator, priced. The audit that applies this
rule to the record is `docs/campaigns/research-reference-audit.md` (on tag `qfndev-history`).

### 1.1 When llama.cpp has to change: smallest sufficient divergence

In order: (1) an upstream PR written to upstream's conventions; (2) a
numbered patch against the pinned commit, carried in
`contrib/llama.cpp/patches/` and applied at build time, each patch
PR-shaped and documented in that directory's `README.md` with its
measurement and its red case; (3) a maintained fork, only with a stated
reason and an exit condition (none exists). Whatever is carried is
published; a number that depends on a patch nobody else has is reproducible
from that directory. The pin and the patch count are part of every release
note (`CHANGELOG.md`).

Moving the pin is a procedure, not an event: survey upstream, port the
series one commit at a time, run the op suites on both cards, the patches'
own red cases, KL as served and the three services
(`contrib/llama.cpp/README.md`, "Moving the pin"; the move of 2026-10-15 is
`docs/campaigns/research-upstream-llama-2026-10.md` (on tag `qfndev-history`)).

## 2. Target constraints

All served Qwen models are hybrid GatedDeltaNet / attention transformers:
most layers carry a fixed-size recurrent state (conv + delta-rule state), a
minority are attention layers with a KV cache. The engine admits a GGUF by
its own `general.architecture`, in three tiers (`code`: the pure decision is
`src/core/admission.cpp`, unit-tested with no model in `tests/test_admission.cpp`;
the backend reads the numbers from the loaded model):

- **optimized for** — arcint's own kernels or fast path, release gates passed:
  Inkling 2 Mini, the Qwen3.8 27B agent, Flash-Next.
- **verified** — the generic path with KL, acceptance and a served check passed:
  the coder, Dory1.0-4B, Llama 2 7B, Qwen3-TTS under `--tts`, Qwen2.5-VL-7B.
- **runs** — anything libllama loads that passes the spill guard: no promise, a
  start warning. Gemma 4 E4B, Granite 8B, Mistral Small 24B, every unmeasured
  size of `qwen35` / `qwen35moe` / `qwen4exp` / `qwen2vl`, and every architecture
  not in the table. A table-named runs model keeps its known dialect; every
  other runs model gets the neutral one. Renderer material and token mode are
  off, `--tool-grammar` is refused at the start and per request, and a chat
  route without a template answers 400 `no chat template: use
  /v1/completions` (no ChatML guess).

The hard refusal is gone: an unknown architecture or an untested size is not
refused at load, it is a "runs" start that the memory guard must pass. Qwen3-TTS
without `--tts` is refused: it is an audio-generation backbone, not a language
model.

Two models admitted 2026-11-06 (operator's order: admit now, optimise later;
card-free work only). The geometry and dialect claims below are what the files
and the code say (`code`); the card results at the end of the Gemma row were
measured on 2026-11-07.

- **Gemma 4 E4B** (`gemma4`; `code`, read from the GGUF's metadata): 42 layers,
  `n_embd` 2560, 8 query heads over 2 KV heads, key length 512 (256 on the
  sliding-window layers, window 512), 18 shared-KV layers, context trained
  131,072, vocabulary 262,144, tokenizer model `gemma4`. The pinned llama.cpp
  carries the architecture (`code`: `LLM_ARCH_GEMMA4` in `src/llama-arch.cpp`
  of the pin). Its chat dialect differs from Qwen's: reasoning is a thought
  channel (an opener of the channel-start marker, the word thought and a
  newline; closed by the channel-end marker) and a tool call is its own marker
  pair around `call:NAME{key:value,...}` with a string delimiter token around
  string values (`code`: the template text and the token table; the markers are
  single special tokens of the vocabulary, user-defined type). The server
  parses both only when this model is loaded (`ChatDialect::Gemma4`,
  `src/core/dialect.h`): the channel goes to `reasoning_content`, calls to
  `tool_calls`, on the chat routes streamed and not (`measured-here`: the unit
  tests drive both through a scripted backend). `--tool-grammar` is the Qwen
  call form: on this model it refuses at start, and a request that asks for it
  is refused with a 400 on the non-streaming routes; on a streaming route the
  refusal is thrown inside `generate` after the 200 and goes in the stream as
  an error event (the existing pattern of that function, not changed here).
  A request that says nothing about thinking is a non-thinking turn on this
  model, as its template defaults (`enable_thinking | default(false)`):
  `ChatDialect::thinks_by_default` resolves it before the render, so the
  template, the non-thinking sampler row and the answer-row switch agree;
  `--think-default` and the request still win (`code`, `tests/test_gemma4.cpp`;
  the Qwen dialects, Granite's included, keep thinking as the unset default).
  And the gateway's renderer material, which carries Qwen parser
  rows only, is not built (token mode off on that unit, said in the load log).
  On the cards (`measured-here`, 2026-11-07, contrib/llama.cpp patches 0106,
  0107, 0110): Gemma 4 E4B is on the fast path at both KV types, and the
  f16-KV decode defect is fixed. B60, ctx 16,384, a 6.5k-token prompt, against
  1.6.0: q8_0:q4_0 prefill 176-246 -> 1,905-2,053 t/s, decode about 65 -> 75.5
  t/s; f16 prefill 1,276-1,294 -> 2,113-2,381 t/s, decode 79 -> 81 t/s, thinking
  answers right 3 of 3 (2 of 3 broken before). KL against the CPU reference:
  f16 ubatch 512 0.0079 (B60) and 0.0095 (A770), ubatch 1 0.0044 (both cards,
  was 3.37 without 0107), q8_0:q4_0 0.019. The one downgrade key left is
  `type=f32 k=512`, the K Hadamard rotation at 512 (q8_0:q4_0 only). The
  F32-weights copy (0110) is gated on ops and KL; its served prefill gain is
  inside the run-to-run spread and a repeated benchmark is pending.
- **Granite 4.2 8B** (`granite`; `code`, from the GGUF's metadata): 40 layers,
  `n_embd` 4096, 32 query heads over 8 KV heads (head size 128, derived: the
  file carries no key length), context trained 131,072, vocabulary 100,352,
  BPE (`tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = granite-docling`). Its template uses the Qwen forms (`code`:
  read from the template text): the ChatML turn framing, the plain think pair
  with the generation prompt ending inside the open block when thinking is on
  and an empty pair when it is off, and the function/parameter tool-call form
  of the Qwen coder; tools are declared in a JSON block, a template-side matter.
  So it takes the Qwen dialect and needs no parser change; the think pair and
  the call pair are single special tokens in its vocabulary (`code`: the token
  table).
- **Dory1.0-4B** (`dory`, NVIDIA's looped nGPT; admitted 2026-11-07 for the card
  arm to measure, loaded and served on both cards since 2026-11-07;
  contrib/llama.cpp patches 0108 and 0109). `code`, read from the GGUF's metadata: 72 physical blocks (16
  input, 40 recurrent, 16 output) of 2560 width, 16 query heads over 4 KV heads,
  key length 256, a sliding window of 1,024 on three of every four attention
  blocks, context trained 262,144, vocabulary 131,072, and the recurrent blocks
  run `dory.num_loops` times (4 in the file) over the same weights. libllama's
  `llama_model_n_layer` reports the executed count (112 at 2 loops, 192 at 4),
  so admission matches the physical blocks (`llama_model_n_layer_physical`, patch
  0108) and a geometry carrying the executed count is refused; the loop count is
  not part of the identity. Two knobs change the computation, and both are the
  operator's: `--llama-dory-loops N` (1 to 4) and `--llama-dory-kv per_loop|last_loop`
  reach libllama as the metadata overrides `dory.num_loops` and
  `dory.recurrent_kv_cache_mode`. With neither flag the file's own value serves;
  the load log line and `/props` `dory` name the value that serves and where it
  came from (`flag`, `gguf`, or `default` for an absent KV-mode key). After the load
  the layer count libllama reports must equal 16 + 40 x loops + 16, or the start
  fails (an override that did not take effect is not a quiet fallback). Refused at
  start, from the GGUF's architecture and before the load: `--llama-mtp` (no head),
  `--llama-dflash-gguf` (no drafter) and `--llama-layer-split` (the placement counts
  the physical and the executed layers apart, a split of that is untested), and
  the two dory flags on any other architecture.

  **A loop count per request** (`--llama-dory-max-loops N`, contrib/llama.cpp
  0118, off by default). With N the load builds libllama's tables for N loops
  (`LLAMA_DORY_MAX_LOOPS`, read back with `llama_model_dory_loops_max`, a mismatch
  refuses the start) and a request runs 1 to N. The count comes from the same
  source as the effort the chat template is rendered with
  (`effective_reasoning_effort`, `src/core/chat.cpp`: an explicit
  `chat_template_kwargs.reasoning_effort` wins over the typed `reasoning_effort` /
  Responses `reasoning.effort`, which holds the unit's `--chat-template-kwarg
  reasoning_effort` default when the request names none). The template may
  receive a mapped name (minimal as low, high and xhigh swapped by what the
  template quotes) while the count comes from the unmapped one; each mapped pair
  has the same count. The seven names are exact
  and lower case: none, off, minimal, low map to 1, medium to 2, high, xhigh to 4,
  capped at N. An effective effort that is present and is not one of them, or a
  kwarg that is not a string, is a 400 (`dory_request_loops`, `src/core/dory.cpp`),
  never a fallback to the unit's count. A typed `reasoning_effort` that is the
  empty string and a `chat_template_kwargs.reasoning_effort` that is `null` read
  as no effort, as they do for the template (the flag does not change how a request
  is read); a kwarg that is the empty string is present and is a 400. A request that names no effort runs the
  count of the unit's default effort when `--chat-template-kwarg reasoning_effort=...`
  is set (a default outside the seven names is refused at the start, with or without
  this flag), else `--llama-dory-loops` (the file's count without it);
  `/props` `dory.effort_loops.unset` says which. `/v1/completions` has no effort and
  always runs the unit's `--llama-dory-loops` count, whatever default effort the
  unit has. The recurrent KV must resolve to `last_loop` (`--llama-dory-kv`, or the
  file's own mode; with `per_loop`, either way, the start is refused: a request at
  another count would read cache layers no earlier request wrote). The start is also
  refused for N below the unit's count, a build without the 0118 symbol, a GGUF that
  is not a Dory model (the message names the flag), and a drafter, a projector or
  `--tts`. A slot whose cells were
  written at another count is dropped and the prompt prefilled again at the new
  one, never continued: continuing moved the mean KL by +0.001 to +0.006 nats over
  the floor and cost 0 to 1.6 points of argmax agreement over six count
  transitions of 724-765 rows each on six conversations, the worst single
  conversation losing 5.0 points (1->4); the table with its floor is in the 0118
  section of `contrib/llama.cpp/README.md` (`measured-here`, CPU, Dory1.0-4B
  Q5_K_M, f16 cache, context 4,096, micro-batch 512, 8 threads, patch 0118). That
  is under the answer-level bar in mean KL and not in agreement for three of the
  six transitions (1->4 -1.3, 2->1 -1.05, 4->1 -1.6 points), which is no equivalence, while a load at N loops and a request at N
  loops on tables for 4 were bit-equal in logits (18 greedy cases, 2,252 rows). The
  count is set on the context before every decode under the decode lock; one
  `llama_decode` carries one lane's rows on this path. Every answer names the count
  (`dory: {loops, reprefill}`). `reprefill: true` is exactly what the code computes
  (`dory_reuse`): the slot held at least one cached token, written at a count other
  than this request's. It is also true when the new prompt shares no prefix with
  those tokens, where nothing would have been reused anyway; a slot that held nothing,
  or held cells at this count, reports false. `/props` `dory` carries `max_loops`
  and the map; its `executed_layers` stays what a request at the unit's own count
  executes, with the flag on or off (the tables of the maximum are `table_layers`
  internally and are what the load checks and the cache-layer count read).
  Known limit: slot choice does not look at the count, so with more than one
  slot a request can land on a slot written at another count and re-prefill
  where another slot would have served it; and two lanes at different counts
  switch the count, rebuild the graph and re-plan the allocation on every decode
  (neither cost is measured). With the flag off nothing a request or a response
  sees changes, with two documented exceptions: a Dory start that inherits
  `LLAMA_DORY_MAX_LOOPS` above the unit's count is refused when the recurrent cache
  is `last_loop` (with patch 0118 the library would build larger tables than the
  unit asked for; with `per_loop` the library ignores the variable and the start
  proceeds), and `/props` `dory`
  always carries `max_loops` (0 when off) and `effort_loops` (null when off).

  Card record (`measured-here`, 2026-11-12, the 16 GB card, OpenCL, Dory1.0-4B
  Q5_K_M, the served unit's arguments, greedy, five fresh processes, made-up
  prompts; figures and arms in the 0118 section of `contrib/llama.cpp/README.md`,
  tool `tools/dory_loops_spot.py`): on the flagged process (2 loops, maximum 4)
  20 of 20 answers equal those of the process loaded at that count, but the
  reference answers differ between counts in only 2 of 5 prompts, so 3 of 5
  could not have shown a wrong count; chat, chat stream, Responses and token mode
  named their count; a changing
  effort re-prefilled on each change and not on a repeat; card memory is equal
  to a load at 1, 2 or 4 loops (tables for 4 cost 0.0 MiB). The library's red
  switch did not fail on this route (cause by code reading, in the README); the
  served check has no red run of its own. Not measured: a deep prompt (a level
  change deep in a session costs a full prefill), the B60, KL on the card, any
  sampled run. No served unit carries the flag.

  `last_loop` makes a token's hidden
  state depend on where the chunk boundaries of its prefill fall (loop i attends to
  loop i's KV inside the chunk and to the last loop's KV before it; upstream's own
  test compares such a model only against the same batch), so equivalence across
  chunk sizes is judged at the answer; `per_loop` has no such dependence. Prefix
  reuse is exact as `swa_full` stays at the library default (the sliding-window
  layers keep a full-length cache); context shift is off for this architecture
  (`code`, patch 0108). The template is ChatML framing, the plain think pair (the
  generation prompt ends inside the open block when thinking is on, which the
  template defaults to) and the Qwen coder's function/parameter call form with the
  arguments rendered from an object (`code`: the template text), so it takes the
  Qwen dialect and the capability probe replays the arguments as an object;
  `tests/test_chat_render.cpp` and `tests/test_toolcall.cpp` run that shape and
  `tests/test_admission.cpp` pins the dialect.
  The KV mode is confirmed the same way the loop count is: after the context, a
  throwaway 256-cell context reserves a graph and the start counts its cache
  tensors, which must be 96 at 4 loops under `per_loop` (8 + 20 x 4 + 8 attention
  blocks) and 36 under `last_loop`, or the start fails (`dory_check_kv`). A file that
  carries per-tensor `.scale` tensors is refused by the patch (the generic scale pass
  would read them by executed layer). Sizing of the cache (`code`, arithmetic on the
  GGUF's numbers; 4 KV heads of 256, the sliding layers kept at full length by
  `swa_full`): the default context of 32,768 cells costs 12.0 GiB at f16 over 96
  layers, 4.9 GiB at `q8_0:q4_0`, and 4.5 GiB at f16 under `last_loop` (36 layers);
  the Q5_K_M file is 3.4 GiB. With the terms below (`code`, the forecast's arithmetic;
  its constants are measured at 2 loops `last_loop` only) f16 at 4 loops `per_loop`
  comes to 16,126 MiB at 32,768 cells, past the A770's 15,473.6 MiB (OpenCL's figure), and `q8_0:q4_0` to
  8,830 MiB, which fits. The B60 (24 GiB) holds the f16 default.
  The card's memory by term (`measured-here`, 2026-11-12, the A770, 1.6.2, Q5_K_M, 2
  loops, `last_loop`, `q8_0:q4_0`, one lane, contexts of 8,192 to 131,072 cells,
  micro-batch 512 at every size with prompts filling 90 % of it; at micro-batch 256
  the load lines at 8,192 and 131,072 cells and one filled peak, at 8,192; the
  driver's resident VRAM for the process against libllama's own lines): the cache is 59,904 bytes a
  cell, the arithmetic's figure, which libllama's own KV lines match to 0.04 MiB at
  131,072 cells; the weights on the card are 2,854 MiB
  of the file's 3,496, the other 642 MiB being libllama's host buffer (`code`: the
  input layer, which holds the token embedding, is not offloaded); the compute buffer
  is micro-batch x (127,020 + 4 x cells) bytes, where the part that grows with the
  context is the attention mask, [cells, micro-batch] in f16, once for the global
  layers and once for the sliding ones (`code`: libllama's `build_attn_inp_kq_mask`
  and `build_attn_inp_kv_iswa`; the cells are one sequence's, so with `--parallel N`
  a lane's share, which has not been run; libllama pads the pool, and a lane's
  share, to 256 cells, and the forecast takes the padded counts; with
  `--llama-reserve-cells R` libllama keeps the buffer at R cells and a batch deeper
  in the cache takes smaller micro-batches (`code`: `llama_context::decode`, contrib
  llama.cpp 0052), so the forecast's mask spans R cells at most, which has not been
  run for Dory; that code's floor of 2 rows a micro-batch with one lane gives a
  batch deeper than 256 x R cells a wider mask at micro-batch 512, a case the
  forecast does not model); and up to 858 MiB sit outside libllama's
  buffers: 134 at load, 678 more with the first request, and 14 to 46 more by the
  deepest fill (21 to 46 at micro-batch 512, 14 at 256), which makes 833.1 / 841.2 /
  857.3 / 857.4 MiB at the peaks of the four contexts at micro-batch 512 and 825.6 at
  8,192 cells with micro-batch 256; the later run at 196,608 cells below made it
  857.8 at the peak. The forecast carries the largest of the six, rounded up. Prompt
  depth and context size moved
  together in these runs, so which one the last part follows is not separated, and
  what allocates any of it is not measured. The sum, 3,774 MiB + 61,952 bytes a cell
  at micro-batch 512, gives 4,258 / 5,710 / 7,646 / 11,518 MiB at 8,192 / 32,768 /
  65,536 / 131,072 cells against measured peaks of 4,233 / 5,693 / 7,645 / 11,517 with
  prompts filling 90 % of each context: 24.9 / 16.8 / 0.7 / 0.6 MiB above them, so
  the two deepest points of this series leave under 1 MiB (the constants come from
  it; the run at 196,608 cells below is the one point measured after them, and
  no prompt deeper than its 176,888 tokens has been run). Up to and including 1.6.2 the forecast
  was the file's tensor bytes plus the
  cache against 92 % of the card's OpenCL figure: as a figure it was 269 / 325 / 405
  / 533 MiB below those four peaks (the host-held 642 MiB counted, the compute buffer
  and the backend memory not), and its 8 % margin stood in for the difference.
  The start now logs the forecast with its terms (`dory_forecast_line`; the weight
  term is read from libllama's "model buffer size" lines of the load) and warns when
  the sum passes the card's OpenCL global memory (`dory_fit_warning`), which Intel's
  runtime reports as 16,225,243,136 bytes (15,473.6 MiB) for the A770's 16,288 MiB
  (`measured-here`, clinfo's `CL_DEVICE_GLOBAL_MEM_SIZE` on the card host, the query
  the start itself makes for the card figure; ggml prints it truncated as 15473 MB,
  the forecast line rounded as 15474). Against that figure (`code`, the forecast's
  arithmetic): 196,608 cells forecast 15,390 MiB
  and do not warn, 204,800 cells forecast 15,874 and do, 262,144 cells 19,262; the
  first cell count that warns is 198,030 at micro-batch 512 and 201,892 at 256 by
  the arithmetic. libllama allocates in steps of 256 cells, so the last `--n-ctx`
  without a warning is 197,888 (201,728 at micro-batch 256) and anything above it
  allocates 198,144 cells (201,984) and warns. The new rule is the more permissive
  one: the old one warned from about 187,996 cells, where the new forecast stands
  593 MiB under the OpenCL figure at micro-batch 512 (807 at 256; the old rule did
  not read the micro-batch), and the new one warns about 10,034 cells later
  with no margin of its own. Between OpenCL's figure and the card's memory by the
  driver's count lie 814 MiB on the A770. A start at 196,608 cells (`measured-here`,
  2026-11-12, the A770, a build of this change with the arguments of a served Dory
  start) logged a forecast of 15,390 MiB and held 15,389.1 MiB resident with prompts
  of 49,096, 98,250 and 176,888 tokens (peak 15,389.4; the needle found at each
  depth; no line of the process' log matches `RESOURCES`, `ALLOCATION_FAILURE`,
  `alloc.*fail`, `out of memory`, `CL_OUT`, `CL_MEM` or `error`): the peak is 0.2 MiB
  under the forecast's 15,389.6 and the resident figure 0.5 under, both 84 MiB under
  OpenCL's figure. At 8,192 cells the line read 4,258 MiB against a filled peak of
  4,232.7. The binary of that window and the committed code differ in comments,
  tests and one function that composes the same calls (`dory_start_forecast`, which
  the start and the tests share; `code`, a diff of the two sources); the arithmetic
  is the same, and the tests hold the window's forecast lines at 196,608 and 204,800
  cells and its warning character for character.
  It is a forecast against that figure, because arcint cannot read an OpenCL card's
  free memory, and not a refusal: a start past it is not stopped. In the same
  window a start at 204,800 cells logged 15,874 MiB and the warning, loaded, and
  answered prompts of 18, 600 and 2,000 tokens with 15,838.9 MiB resident, 365 MiB
  past OpenCL's figure and 449 MiB under the driver's count; a deep prompt at that
  size has not been run, so where a start past the figure fails is not known. The
  compute and backend constants are that card's and that configuration's: 4 loops,
  `per_loop`, f16, more than one lane and the B60 have not been measured, and the
  forecast applies the same constants there.
  Card results (`measured-here`, 2026-11-07, build 6fa32c1e, Q5_K_M; decode over
  400 tokens including the prefill, prefill over 5.9k tokens; the record does not
  state the context size of these runs, so their peaks are no check of the forecast
  above): A770 2 loops
  q8_0:q4_0 23.7 t/s, 512-665 t/s, peak 5.2 GiB; 2 loops f16 24.9 t/s, 727 t/s,
  7.1 GiB; 4 loops q8_0:q4_0 14.3 t/s, 396 t/s, 6.2 GiB; 4 loops `last_loop`
  14.3 t/s, 392 t/s, 4.7 GiB. B60 2 loops q8_0:q4_0 36.4 t/s / 1,287 t/s, 2
  loops f16 37.9 / 1,592, 4 loops q8_0:q4_0 22.0 / 742. The cache layers counted
  at start were 56, 96 and 36; the answers are right in every cell; KL against
  the CPU reference on the A770 is 0.0091 at 2 loops, 0.0107 at 4 and 0.016 with
  q8_0:q4_0; 0 DOWNGRADE lines. Patch 0109 red/green (A770, 2 loops, q8_0:q4_0):
  decode 14.7 -> 23.7 t/s, prefill 540 -> 665 t/s; the red arm printed no
  DOWNGRADE line, because a weight-fed op declined by `supports_op` goes to the
  CPU without a key. That is an open gap in the downgrade accounting.
  Patches 0113 and 0114 (2026-11-07) deviate from the PR's graph for speed, which
  the operator allowed for Dory, judged at the answer-level bar: the scale vectors'
  constant chains are computed once at load in F32 from the file's bytes, the q norm's
  1/sqrt(hd) moves into its vector, the SwiGLU is one GLU node, and a residual that is
  already a norm's output is not normalised again (`LLAMA_DORY_FOLD`, 2 by default, 1
  the folded vectors only, 0 the PR's graph); OpenCL runs the nGPT residual update
  as one kernel (`GGML_OPENCL_FUSE_NGPT`). Launching nodes a forward on the CPU
  graph (`measured-here`): 3,771 -> 2,535 at 2 loops q8_0:q4_0, 6,461 -> 4,341 at
  4; the card's launches about 3,151 -> 1,580 and 5,397 -> 2,704 (`inferred`, the
  backend's fusions applied by op adjacency). On the CPU, KL against the PR's graph
  is 0 with the folded vectors and 0.0080 with the norms dropped, against 0.0090
  for a control that moves every layer's output by one ulp: this model's rounding
  floor, the same as the A770's 0.0091 against the CPU. On the cards (`measured-here`, 2026-11-07, served, a 5.9k-token prompt and a 400-token greedy decode, base = the build without the fold, 2 loops q8_0:q4_0): decode 28.6 -> 39.1 t/s on the B60 and 19.1 -> 28.5 on the A770; KL against the CPU running the PR graph is unchanged within 0.0004 nats at 2 loops f16 (B60 0.00787 -> 0.00787, A770 0.00796 -> 0.00792; `contrib/llama.cpp/README.md`, sections 0113 and 0114).

- **Dory 2.0-4B** (`dory2`, NVIDIA-Nemotron-Labs-Dory2.0-4B, admitted 2026-12-25 at tier `runs`
  until the card gate TQ #453; contrib/llama.cpp patches 0614 and 0615; `src/core/dory.h`).
  `code`, read from the GGUF's metadata: 52 physical blocks (14 input, 24 recurrent, 14 output),
  pattern `M*-` (M = GDP, `*` = NoPE attention, `-` = ReLU^2 MLP), 3072 wide, 24 query heads over
  8 KV heads, key length 128, vocabulary 131,072, `dory2.loop_conditioning.max_loops` 4, and the
  24 recurrent blocks run `dory2.num_loops` times over the same weights. `llama_model_n_layer`
  reports the executed count (52/76/100/124 at 1..4 loops), so admission matches the physical 52
  (`llama_model_n_layer_physical`) and an executed count is refused with no identity. The same
  `--llama-dory-loops`, `--llama-dory-kv` and `--llama-dory-max-loops` flags serve it, reaching
  libllama as the metadata overrides `dory2.num_loops` and `dory2.recurrent_kv_cache_mode`. Refused
  at start as for Dory1.0: `--llama-mtp`, `--llama-dflash-gguf`, `--llama-layer-split`, the dory
  flags on any other architecture, and `--mmproj`/`--tts` with the per-request flag. Unlike
  Dory1.0, `--llama-dory-max-loops` accepts `per_loop` too: the attention KV layers are 6
  (`last_loop`) or 2 + 3k + 1 = 6/9/12/15 (`per_loop`), while the GDP recurrent+conv state layers
  stay per-loop in both modes at 6 + 11k + 6 = 23/34/45/56 (~900 KiB a layer a slot at f32, `code`:
  `dory2_gdp_state_bytes`; `measured-here` from libllama's RS buffer lines on the BF16 file:
  49.22 MiB at 56 layers, 20.21 MiB at 23). Per-request loop control on dory2: the effort map
  (none/off/minimal 1; low is 2 when the unit's count >= 2 else 1; medium 2; high/xhigh 4, capped
  at max_loops) AND an explicit `num_loops` override from `extra_body.vllm_xargs.num_loops` or
  `chat_template_kwargs.num_loops` (JSON integer only, 1..max_loops, wins over effort), with the
  same per-lane loop tracking and automatic re-prefill on a count change (`dory_prepare_locked`).
  The memory forecast adds the GDP state term (`dory2_start_forecast`, `dory2_forecast_line`,
  `dory2_fit_warning`) and `dory2_boot_line` names both cache layer counts. `/props` `dory` carries
  `arch` (`dory2`), `loops`/`loops_source`, `max_loops`, `recurrent_kv`/`recurrent_kv_source`,
  `physical_layers` (52), `executed_layers` (14+24k+14), `kv_cache_layers`, `gdp_state_layers`
  and the dory2 `effort_loops` map (`code`, `tests/test_dory2.cpp`, `tests/test_props.cpp`;
  card rows owed, TQ #453).

  **Chat template, reasoning and tool calls** (TQ #452). `code`: the GGUF's
  template byte for byte (10,152 bytes, sha256 82753bef…, the same text Dory1.0-4B
  ships; vendored under `third_party/model-templates/dory2-4b/`) and its token
  table: ChatML framing (the turn markers of `core/markers.h`), the plain think
  pair (the same pair; see `core/markers.h`) with the generation prompt opening the block when thinking is on and the
  bare pair with no layout when off, the template's `enable_thinking`,
  `medium_effort` (last user turn gets `\n\n{reasoning effort: efficient}`) and
  `truncate_history_thinking` switches, and a tools block in `<tools>`. The model
  speaks `ChatDialect::Dory2` (`src/core/dialect.h`, admitted as Dory2_0_4B at tier
  `runs` until TQ #453; `dialect_from_template` reads the template's own
  signature, so Dory1.0's identical template gets it too). `template_context`
  maps `reasoning_effort` onto the template's three modes: off/none ->
  `enable_thinking=false` + `medium_effort=false`; minimal/low/medium -> thinking on
  with `medium_effort=true`; high/xhigh -> thinking on, `medium_effort=false`;
  explicit chat_template_kwargs win, and `preserve_thinking` translates to
  `truncate_history_thinking=!preserve_thinking`. Tool calls parse the template's
  Qwen3-Coder XML form (the `tool_call_tags()` tags) and the vocabulary's
  bracketed `kDory2ToolCalls` NAME `kDory2Args` `{json}` form (the markers of
  `core/markers.h`, kDory2ToolCalls is one special token, id 9), both
  in one turn in text order, with streaming hold-back at either opener
  (`parse_dory2_tool_calls`, `tests/test_toolcall.cpp`) and a lazy tool-call
  grammar covering both (`generate_dory2_tool_grammar`, `LlamaToolGrammar`; the
  `--tool-grammar` lever stays off and refused on the runs tier). Renderer
  material and gateway token mode stay off for this dialect (the gateway parser
  knows the Qwen form only, as for Gemma 4/Inkling/Muse Glimmer). Cell-level
  evidence: `tests/test_chat_render.cpp` (goldens rendered from the template file),
  `tests/test_reasoning.cpp`, `tests/test_toolcall.cpp`, `tests/test_toolgrammar.cpp`,
  `tests/test_admission.cpp`, `tests/test_dory2.cpp`; no card row.

- **Nanbeige 4.3-3B** (`nanbeige`, Nanbeige4.3-3B, admitted 2026-12-26 at tier `runs`
  until the card gate TQ #470; contrib/llama.cpp patch 0618; `src/core/nanbeige.h`).
  `code`, read from the GGUF's metadata: 22 physical blocks, 3072 wide, 48 query heads over
  8 KV heads, key length 128, vocabulary 166,144, and the 22 blocks run `nanbeige.num_loops`
  (2 in the shipped file) passes over the same weights, each pass with its own KV slot
  (`cache_layer_idx = loop_idx * block_count + layer_idx`, `code`: the pin's
  `src/models/nanbeige.cpp` against the model's `modeling_nanbeige.py`). The engine expands
  `n_layer_all = block_count * num_loops` before it allocates, so `llama_model_n_layer` reports
  the executed count (44 at 2 loops) and admission matches the physical 22
  (`llama_model_n_layer_physical`, patch 0616's override), as for dory2 and inkling2_loop; a load
  whose built layers are not `block_count` / `block_count * num_loops` is refused
  (`nanbeige_check_loaded`, never a quiet unlooped serve at half the KV). `output_norm` lands at
  the end of every loop when `nanbeige.skip_loop_final_norm` is false or absent, and once after
  the last loop when true; `tests/test_nanbeige.cpp` checks both routes, the multi-step KV decode
  and the tied output against a reference implementation of the same graph on synthetic
  all-f32 fixtures (`tools/nanbeige-fixture.py`). `/props` `nanbeige` carries `loops`,
  `physical_blocks`, `kv_cache_layers` and `skip_loop_final_norm` (`code`,
  `tests/test_nanbeige.cpp`, `tests/test_props.cpp`, `tests/test_admission.cpp`; card rows owed,
  TQ #470; the BF16/Q4_K_M/Q6_K/Q8_0 files are on data at
  `/rpool/models/gguf/nanbeige4.3-3b/`).

| service | model | architecture | served file | card |
|---|---|---|---|---|
| agent | Qwen3.8-27B | `qwen35`, 64 layers (48 GDN + 16 attention), dense, MTP layer | Q4_K_M GGUF | B60, production |
| coder | Qwen3.6-27B-A3B-Coder | `qwen35moe`, 40 layers (30 + 10), 184 experts (the 35B pruned), MTP layer | a searched per-layer quant mix (`c5f495ac-shq8`, 14.6 GB, `docs/llama-engine.md`) | A770, production |
| Flash-Next | Qwen3.8-Flash-Next | `qwen4exp`, 48 layers (36 GDN + 12 sparse attention), 512 experts, top-10 + shared, n-gram embedding table | ISTA-DASLab's IQ3_S GGUF since 2026-10-20 (GSQ-RCO; IQ3_XXS was the default from 2026-10-15 to then, IQ2_XS is the faster option), the MTP layer from a separate GGUF built from the checkpoint | B70 + host RAM since 1.8.x (B60 before) |
| writer | Cydonia 24B v4.3 (Mistral Small 3.2) | `llama`, 40 attention layers | imatrix Q4_K_M | B60, on demand |

Geometry is `code` (the GGUFs' metadata); Flash-Next's 36 + 12 split and its
sparse attention are also Strata's `paper` §2.

The cards (`measured-here` unless marked):

| | Arc A770 (16 GiB) | Arc Pro B60 (24,480 MiB) |
|---|---|---|
| silicon | ACM-G10 (DG2-512), PCI `8086:56a0`, Xe-HPG: subgroup 8 or 16 by kernel, 128 GRF, no 2D block loads | Xe2 (BMG), PCI `8086:e211`: subgroup 16, 2D block loads, 160 compute units |
| arcint device | `GPU.1` | `GPU.0` |
| OpenCL platform (`GGML_OPENCL_DEVICES`) | `1:0` | `0:0` |
| host link | PCIe 3.0 x4 behind the chipset, 1.8 GB/s H2D | PCIe 4.0 x8, 13.9-14.3 GB/s H2D from pinned memory |
| random-read ceiling | 414-418 GB/s (nominal 560, `paper`) | 453 GB/s (nominal 456, `paper`) |

- The xe kernel driver only; OpenCL through Intel's compute runtime is the
  route arcint serves on, on both cards. SYCL also works under xe: Strata's SYCL
  engine ran on the B60 through Level Zero (2026-10-06, `measured-here`), with the Level
  Zero loader 1.34 because Debian's 1.20.6 segfaults every SYCL program under oneAPI 2026.1.
  llama.cpp's SYCL on its OpenCL adapter gave 249 / 14.2 t/s on the dense 27B at 1k against
  Vulkan's 126 / 7.8 on the B60 (2026-09, `measured-here`). On the A770, stock llama.cpp SYCL with Level Zero V2: `memcpy` verified to 3 GiB, Llama 2
7B Q4_0 1457.24 / 73.66 t/s (fp16, flash attention), the answers right, no wedge (2026-11-05, `measured-here`).
  RETRACTED (operator, 2026-11-05): "SYCL aborts under xe (a memcpy abort)". The first design
  wrote "SYCL runtimes older than the xe transition abort on memcpy"; later copies dropped the
  condition, no test of a current runtime backed it, and it helped send arcint to OpenVINO first.
- The two generations are two OpenCL platforms in Intel's runtime; a
  two-card process gives each its own context (`contrib/llama.cpp` 0023).
- The dev host is an 8-core / 16-thread AVX2 CPU (Zen 3, no AVX-512) with
  52 GiB of RAM in the serving container and an NVMe store
  (`measured-here`); the host's RAM goes to 96 GB (operator, planned
  2026-10-15).
  Host RAM bounds Flash-Next: its non-resident experts sit in a host bank
  (28.72 GiB for IQ3_XXS at the unit's slots, 20.32 GiB for IQ2_XS, ~39 GiB
  for UD-Q3_K_XL).

## 3. Architecture

```
         ┌──────────────────────────────────────────────────┐
         │ HTTP server (cpp-httplib thread pool)            │
         │  /v1/chat/completions  /v1/completions           │
         │  /v1/models  /health  /props                     │
         └────────────────────────┬─────────────────────────┘
                                  │ request objects, routed by `model`
         ┌────────────────────────▼─────────────────────────┐
         │ lanes: one slot pool per named lane, its context │
         │ cap, --queue-timeout, the §3.8 400               │
         └────────────────────────┬─────────────────────────┘
                                  │ step combiner (both lanes in one decode)
   ┌──────────────────────────────▼─────────────────────────────────┐
   │ LlamaBackend (src/exec/backend_llama.cpp)                      │
   │  chat template (minja) · tool calls · reasoning split          │
   │  sampler (src/core/sampler.cpp) · verify walk (verify_walk.h)  │
   │  MTP drafter (llama_spec.cpp) · context checkpoints per lane   │
   └──────────────────────────────┬─────────────────────────────────┘
                                  │ libllama C API
   ┌──────────────────────────────▼─────────────────────────────────┐
   │ llama.cpp 74e7f44 + contrib/llama.cpp/patches, 407 files       │
   │  model, tokenizer, unified KV with a window per lane,          │
   │  recurrent state with per-token snapshots,                     │
   │  expert cache: VRAM slots + USM host bank + CPU misses         │
   │  ggml-opencl: Intel K-quant/IQ/attention/GDN kernels           │
   └────────────────────────────────────────────────────────────────┘
```

### 3.1 Model files

- **The GGUF as published**, one file or the first shard of a split file
  (`--gguf FILE`). Tokenizer and chat template come from the GGUF; arcint
  renders the template with minja and derives the user-message delimiter by
  rendering it twice (`docs/llama-engine.md`, checkpoints).
- **No allowlist** (`decision`, operator, 2026-10-15): the OpenVINO era's
  compiled-in registry of artifact hashes is retired with that engine. What
  is admitted is decided by the GGUF's architecture (§2); what is served is
  stated on `/props` (the file, its architecture, the context, the KV types,
  MTP, the build).
- **The MTP layer.** The dense 27B and the coder carry it in their GGUF.
  Flash-Next's GGUFs do not: `tools/flash_next_mtp_gguf.sh` builds an
  MTP-only GGUF from the checkpoint's 31 `mtp.*` tensors (the head at Q4_K
  since 0.7.12: +1.5 % decode, 156 MiB less VRAM, `measured-here`), loaded
  with `--llama-mtp-gguf` as a second model on the card.
- **The expert profile** that fills Flash-Next's cache at load is Strata's
  decode profile (`--llama-expert-profile`, Strata's `data/expert-profile.bin`,
  MIT).

### 3.2 Kernels: the patch series

`contrib/llama.cpp/patches` holds 407 patch files against the pin: 0001-0096
folded into 12 (`0000-01` to `0000-12`; `FOLDED.md` there resolves the old
numbers, which stay as labels in the record) and 0097-0586 one by one, their
measurements, KL, red cases and reviews in `contrib/llama.cpp/README.md` (a
section a patch, a range section a merge's series; `measured-here` throughout).
The table below names the mechanisms of the folded series by their old labels;
`docs/concepts.md` reads the whole catalogue by mechanism (both backends, SYCL and
OpenCL), `docs/fusionator.md` the trace-to-fusion workflow and the SYCL fusion
catalogue, `docs/benchmarks.md` the measured numbers, `docs/models.md` the
supported models. By what they change:

| area | patches | what |
|---|---|---|
| K-quant products | 0001, 0009, 0011-0014 | integer-dot matvec for 1-4 columns, few-column XMX for verify rows, the fp16/int8 DPAS GEMMs with 2D block loads, tiles from a genetic search |
| low-bit and IQ types | 0002, 0022, 0030, 0034, 0035, 0053, 0054 | IQ2_XS/IQ2_S/IQ2_XXS/IQ3/IQ4/Q2_0 in planes, cheaper sign and codebook decode |
| gated delta-net | 0003, 0050, 0051 | the GDN kernel, rollback snapshots written into the recurrent cache, gating in the kernel |
| attention | 0007, 0008, 0015-0020, 0028, 0037-0041, 0045, 0048, 0074 | split decode attention, XMX prompt attention, quantized KV (q8_0, q8_0:q4_0), GQA verify attention, head size 128, the key split by wave, the q/k norm + weight + interleaved M-RoPE in one kernel (off) |
| MoE | 0006, 0033, 0043 | tokens as the DPAS A operand, the B60 tile, the cache's GEMM threshold |
| expert cache | 0021, 0024, 0042, 0046, 0056, 0063, 0075 | VRAM slots and a USM bank, per device, non-blocking admission on its own queue, the misses on the CPU (Strata's multi-token rows for every expert type of the served GGUFs since 0063), the miss rows' prefetch and page touch (off; the premise is not Strata's) |
| prefill bank stream | 0032, 0044 | each bank tensor copied whole into a VRAM ring ahead of its GEMM, from 256 tokens |
| decode launches and inputs | 0004, 0005, 0027, 0047, 0049 | small ops, few-row F32, fewer launches, inputs staged in a USM ring with one wait a split |
| lanes and devices | 0023, 0025, 0026, 0029 | one OpenCL context per platform, a KV cell window per lane, per-sequence attention windows |
| graph and buffers | 0010, 0036, 0052 | MTP masked rows, Q8_0 GET_ROWS, compute buffers reserved for N cells |
| image generation | 0057-0060 | the fused `ROPE_APPLY` op (CPU and OpenCL) for sd.cpp's DiTs; `CONV_3D` (Qwen-Image's Wan VAE) and `LEAKY_RELU` (the ESRGAN upscaler) on OpenCL, neither in a language graph; the Q8_0 GEMM on the XMX units, on the B60 (it also takes the language models' Q8_0 weights in batches of 16 or more, which in the served GGUFs are only MTP draft heads) |
| speech | 0062 | `libmtmd`'s Qwen3-TTS acoustic decoder decodes the frames it is given instead of a padded 72-frame window (`tools/mtmd` only; no language graph builds it) |
| device hygiene | 0077 | a sampled VRAM page-table alias tripwire (a whole slice a slot tensor at the cache init, 16 blocks a bank-ring allocation at the first bank-stream prefill), warn-and-proceed; a named deviation from Strata's full 64 KiB scan, its price and full-scan alternative in the README; exact/tripwire |
| driver workarounds | 0079 | DG2 under LEO refuses an `IMAGE1D_BUFFER` above 16,384 texels at creation; the default driver and the B60 are permissive |

Every switch the series reads is classified in `docs/switches.md`
(operational, tuning, opt-in alternative, off switch, red case, diagnostic).

### 3.3 Memory

- **Attention KV** is llama.cpp's cache. Types per side with
  `--llama-kv K[:V]`: f16 (default), q8_0, or q8_0:q4_0, on the Intel
  attention kernels of 0015; any other pair is refused, because it has no
  kernel and would dequantize K and V on every call, and 4:4 is refused
  because it moves the dense 27B's top-1 agreement by 1.2 points, past the
  answer-level bar (`measured-here`). A quantized V forces flash attention
  on.
- **Recurrent state.** One GDN state per lane, with per-token snapshots for
  the verify (`n_rs_seq` = the draft count): a rejected draft is rolled back
  by choosing the snapshot, and since 0050 the snapshots are written into
  the recurrent cache, with no copy back (`code`, `measured-here`).
- **Compute buffers.** `--llama-reserve-cells N` (0052) reserves them for N
  cache cells instead of the whole context and cuts deeper prompt chunks to
  fit; on Flash-Next at 131,072 tokens it buys +10-13 % decode
  (`measured-here`).
- **VRAM is sized by measurement, not by an admission model.** Each unit's
  context, KV types and expert-slot budget were set from the peak VRAM and
  GTT at the deepest prompt the unit admits, needle answered (§7). A thin
  post-load margin is not enough: under xe a request that allocates past the
  card evicts the process's buffers to host memory and they stay there
  (Flash-Next 24 tokens in 49 s, `measured-here`, 2026-10-11). Peaks: the
  agent 24,311 MiB of 24,480 at 138k, Flash-Next 23,787, the coder 15,971 of
  16,384 (`measured-here`, 0.7.12).

### 3.4 Reuse, and the correctness rule

**Mechanism.** A lane reuses the prefix it holds. A hybrid model's recurrent
state cannot be cut back to an earlier token, so each lane keeps **context
checkpoints** of that state in host memory, llama.cpp server's mechanism
(`tools/server/server-context.cpp` at the pin, `code`): at the start of the
batch that begins the last user message, at a user message more than
`--llama-checkpoint-step` (8,192) tokens past the newest checkpoint, and
4 + n_ubatch and 4 tokens before the prompt's end; at most `--llama-checkpoints` (32) a lane; restore from the
newest at or below the shared prefix, the attention KV trimmed there. A
thinking turn's follow-up or an edited message resumes instead of
re-prefilling: 38.75 -> 0.61 s on a 24.3k-token conversation (dense 27B,
B60, MTP 5, `measured-here`). There is no prefix cache shared between lanes
(`decision`, operator, 2026-10-15) and none kept across a restart (§8).

`--llama-swa-window` sizes the sliding-window layers to the model's window
(`swa_full = false`) instead of the whole context; those cells are the part a
trim cannot roll back, so the checkpoint carries the SWA window too. A cut is
taken only when the attention cache's retained history reaches the next
query's window (patch 0153 exposes that position); otherwise the lane resumes
from the newest checkpoint, or clears and re-prefills. The rule is
`src/core/swa_window.h`, off by default (§7.1, `measured-here` CPU).

**The correctness rule** (`decision`, operator, 2026-10-01; this replaced an
earlier byte-identity invariant; precedent, `paper`: Strata's expert cache
changes the top-1 pick at 2-5 % of positions at equal perplexity,
`~/src/Strata-ref/bench/results/2026-09-27-cache-parity/README.md`):

1. **Correctness is judged at the answer.** The bar for any equivalence or
   quality gate is the answer-level bar in `CLAUDE.md`: the answers stay
   right (facts, the needle, the task battery); the candidate's mean KL
   against the reference is at most **0.03 nats** worse than the baseline
   arm's on the same card and window; argmax agreement drops by at most
   **1 point**. The tolerances are the operator's to change. Bit-identical
   *output* across configurations, placements, timing or request history is
   not required anywhere.
2. **Integrity checks on copied data stay exact**: expert slots and bank
   entries, restored checkpoints and states.
3. **Deterministic replay is a cheap default, not a law.** The same request
   sequence giving the same output is kept where it costs nothing (it makes
   measurements comparable) and may be dropped by a mechanism that buys
   measured speed (non-blocking cache admission, the CPU's share of the
   misses).
4. **Checkpoints may load together with an adaptive expert cache**, as in
   the references: Flash-Next resumes from a checkpoint while its cache
   follows the conversation. A restored continuation is held to the
   answer-level bar.
5. The byte-equality cells in §5 stay as **tripwires**: a red one on a
   change that passes the answer-level bar is reported, not a veto.
6. **Comparing rows across batch sizes has a floor, and it is the model's.**
   A verify pass (MTP, a speculative drafter, a resumed tail) runs its rows
   in a batch of n > 1 while plain decode runs n = 1; the two take different
   kernels (one-query attention and matvec against multi-row attention and
   GEMM) and accumulate in a different order, on the CPU and on OpenCL alike
   (`code`). On Inkling 2 Mini (CPU, IQ4_NL, Q8_0 head, F16 KV; 2026-11-25,
   `measured-here`): n = 1 against n = 6 moved the logits by at most 3.41 /
   2.91 with mean KL 4.0e-4 / 2.3e-3 (602- / 200-token prompts, one argmax
   flip each at a margin under 0.01), while n = 3 against n = 6 was
   bit-identical. Nudging one activation of layer 0 by one ulp at n = 1 gave
   the same size and row pattern (max |d| 5.2 / 7.8, mean KL 5.1e-4 /
   1.45e-3), carried through the KV and convolution state and amplified by a
   single MoE routing change. Against a long-double reference the n = 1
   attention was the more exact path (RMS error 5.0e-4 against 2.0e-3).
   It is rounding, not a defect. **The rule:** a comparison between verify
   rows and plain n = 1 decode is held to the answer-level bar, never to a
   bound tighter than this floor (mean KL about 4e-4 to 1.5e-3, max |d| 3 to
   8 on this model); a bit-exact comparison is made only against a reference
   that runs the same batch sizes and boundaries.

What holds today, measured: a resumed turn against a full re-prefill with
the same batch breaks gives the same text (193/193 and 209/209 characters);
against a re-prefill with other batch breaks the text moves and the answers
stay right (`measured-here`, 2026-10-05, `docs/llama-engine.md`). Both
mutants (state not loaded; an older checkpoint's state under a newer one's
count) fail that test.

### 3.5 Speculative decoding

- **The model's own MTP head** (`--llama-mtp N`) drafts up to N tokens; the
  target verifies them in one decode, and arcint's sampler walks the verified
  rows in order, keeping the draft while it agrees, so every emitted token is
  the target's own pick at its row, greedy or seeded sampled
  (`src/exec/verify_walk.h`, a pure function with its own tests). The text is
  not byte for byte the plain loop's: the target's numbers depend on how many
  rows a verify carries (`measured-here`, the B60, 2026-10-16: plain and
  MTP 5 give different texts at 212,992 tokens, the acceptance task 8/10 and
  10/10); the answer-level bar is the gate (§3.4). The drafter
  is the single-head case of llama.cpp's `draft-mtp` rebuilt on libllama
  (`src/exec/llama_spec.cpp`): llama.cpp's common library would compile a
  second cpp-httplib into the binary (`code`).
- Draft 0 comes from the catch-up batch, as Strata's does (0010).
  `--llama-mtp-min-p P` stops drafting at a token the head gives less than P
  (Strata's `--spec-min-p`); `--llama-mtp-vocab FILE` drafts from a subset of
  the vocabulary; the logits rows are bounded to 1 + N per lane.
- Served: the agent 5 drafts, the coder 4, Flash-Next 3 with the stop at 0.5
  (Strata's setting: 37.9 against Strata's 37.8 t/s on Strata's request,
  2026-10-14, `measured-here`).
- **A DFlash2 drafter** (`--llama-dflash-gguf FILE`, `--llama-dflash N`)
  drafts in place of the MTP head, one drafter a context: llama.cpp's
  `draft-dflash` rebuilt on libllama (`src/exec/llama_dflash.cpp`, `code`).
  A five-layer drafter keeps the target's layer inputs as K/V in a
  2,048-position window, injected after every target decode; one drafter
  pass drafts a block of N, and its selector's lattice is walked greedily
  (`src/exec/dflash_walk.h`, pure, with its own tests). The verify walk and
  the recurrent rollback are the MTP path's: every emitted token is the
  target's own pick, though the target's picks depend on how many rows a
  verify carries, so the text is not the plain loop's. A checkpoint carries
  the drafter's window, as llama.cpp's server's does; a prefill injects only the rows the window and the
  checkpoints need (the operator's call, beyond the reference). Since 1.9.6
  the drafter reads the target's layer inputs where the target produced them,
  device to device, with the host copies as the fallback and as the bit-for-bit
  reference of the check (§8.5); a decode whose rows its window never reaches
  asks for no layer inputs at all. Built and opt-in; measured in §8.5.

### 3.6 Sampling

Greedy, temperature, top-k, top-p, min-p, repetition, presence and frequency
penalties, host-side (`src/core/sampler.cpp`). Penalties apply before the
greedy decision. min-p follows llama.cpp (`llama_sampler_min_p_apply`,
`code`): it keeps p >= min_p · p_max on the logits before temperature, after
top-p. Seeded; an unseeded request gets a logged seed. Defaults chain request
> operator flags (`--temp`, `--top-p`, `--top-k`, `--min-p`,
`--repetition-penalty`, `--presence-penalty`, `--chat-template-kwarg
enable_thinking=BOOL`; `--chat-template-kwarg KEY=VALUE` is the same default for any
other chat_template_kwargs key, request first, `/props` `chat_template_kwargs_default`)
> the model card's row in the GGUF (`general.sampling.*`,
§8.8) > a provisional row for a GGUF without one; `/props` reports values and
provenance: `operator`, `card` or `provisional` (`code`).

### 3.7 Tokenizer, templates, tool calls

- Tokenizer and chat template come from the GGUF. `--chat-template-file PATH`
  replaces the template text (llama.cpp's flag; the file is read and parsed at
  start, a bad one stops the start, there is no fallback to the embedded text);
  `/props` `chat_template_caps.template_source` says `gguf`, `file` or
  `chatml-fallback`.
- Incremental detokenisation never splits a UTF-8 code point across SSE
  chunks; stop strings and token ids; `usage` in every response (`code`,
  unit-tested).
- **Reasoning.** When the rendered prompt ends inside the Qwen think block,
  everything before the first bare think closer goes to `reasoning_content`;
  `enable_thinking` and `reasoning_effort` are honoured: the level reaches a
  template that reads the variable, passed through where the template quotes
  it and rewritten only where it cannot take it (minimal -> low, high -> xhigh,
  xhigh -> high); `/props` publishes the levels as `reasoning_effort_levels`
  (`code`).
- **`force_nonempty_content`** (`chat_template_kwargs`, the request's or the unit
  default of `--chat-template-kwarg`; `code`, `promote_reasoning_to_content` in
  `src/core/chat.cpp`, after vLLM's Nemotron-V3 reasoning parser, main
  1479deb0392f). The trigger is the JSON boolean `true`; a unit default of
  anything else fails at start. Non-streaming (chat and Responses,
  `finish_chat_generation`): after the reasoning split, empty or blank content
  with reasoning text takes the reasoning as the content, before the tool-call
  parse. Streaming: only a think block that never closed is promoted, at the end
  of the turn, and the promoted text is sent as content as it is, with no
  tool-call parse (the reference's `finalize_generation` appends it to the
  delta's content and runs no tool parser; operator, 2026-11-11: a call quoted
  inside a thinking block that was cut must not come back as a call). So the
  two paths differ on a call written inside a block that never closed, as they
  do in the reference: the non-streaming result parses it, the stream sends the
  markup as text with the generation's own finish reason. Blank
  reasoning (empty or ASCII whitespace only) is never promoted, on any path. On the
  Responses stream the reasoning item is closed before the message item is added
  (as on the closed-block path), and token mode is exempt; a promoted turn that
  did not end with Stop (`max_output_tokens` reached inside the block) is
  [reasoning `incomplete`, message `incomplete`], in that order. Recorded
  differences from the reference:
  no swap when the reasoning is blank; blankness is tested on ASCII whitespace
  (space, \t \n \r \v \f), so text that is only a non-ASCII space (U+00A0,
  U+3000) counts as text where the reference's `str.strip()` reads it as blank
  (`code`, `text_is_blank`; no test pins it); the old blank content is
  dropped, not kept as reasoning; `reasoning_tokens` is counted before the swap
  and stays, so a non-streaming Responses resource can report reasoning tokens
  with no reasoning item; the non-streaming content has its edge newlines
  stripped by the split while the stream sends the reasoning as streamed; the
  `enable_thinking is False` trigger is not built, because a non-thinking prompt
  that ends in a closed think block already starts in content (`ThinkStart::Closed`).
  Enforced by `tests/test_force_content.cpp` and the `responses_force_nonempty_content_*`
  cases of `tests/test_responses.cpp`; the item order and statuses of the cut
  promoted turn by `responses_force_nonempty_content_stream_promoted_turn_cut_by_length_is_two_incomplete_items`,
  a by-design pin (green on the code as it stands).
- **Tool calls.** The models' native format is parsed into OpenAI
  `tool_calls`; requests without `tools` get raw text. A template that
  iterates arguments as a mapping is handed the parsed object; minja
  polyfills stay off (`code`).
- **Chat dialects.** The think tags and the call form a model is parsed with
  are one setting per loaded model, `ChatDialect` (`src/core/dialect.h`; set
  once at load from the admitted model, carried by every request): Qwen (every
  model admitted before Gemma 4, Granite 4.2 included), Extended (the Mistral
  family's extra think pairs) and Gemma 4 (its thought channel, and its call
  form: a marker pair around the word call, the function name and a
  brace-delimited key:value list with a string-delimiter token around string
  values; `code`, parsed by `parse_tool_calls`). A dialect honours only its own
  tags: a Gemma 4 answer that starts with the Qwen pair stays content, and the
  Qwen models never see the channel (`code`: `tests/test_gemma4.cpp`). Under
  Gemma 4, assistant tool calls are replayed into the template as objects (its
  template renders an object in its own form, a JSON string with the braces cut
  off), `--tool-grammar` is refused at start and per request, and the gateway
  renderer material is not built, so token mode is off on that unit (`code`).
- **Cancellation.** A dropped connection and a stop signal (SIGTERM/SIGINT)
  abort at the next token or batch boundary (a prefill steps by `--prefill-chunk`) and free the lane (`code`; gated
  by the concurrency suite, §5). The boundary checks the process's stop flag
  and the request's socket with a zero-timeout peek — no byte is written and
  nothing blocks (`code`: the prefill writes nothing for long stretches and a
  tool call is buffered to the turn's end, so a write could learn the close
  too late by minutes). A streamed request then sends nothing more; a
  non-streamed one answers a stop signal with a 503 error body and builds no
  body for a gone client (the server's empty status line fails harmlessly), and a half-buffered tool call is never
  returned as raw content (`code`: unit-tested on the stub backend). The slot
  line names the cause (`aborted: stop signal` / `aborted: client gone`), and
  an aborted prefill reports the tokens it actually prefilled, not the whole
  prompt (`code`).
- **What does not cancel.** Speech synthesis (TTS) and transcription hold the
  backend mutex for the whole request and are not cancellable yet (`code`:
  `generate_speech` takes the context mutex once and the seam carries no probe;
  transcription is the separate `arcint-stt` unit). A dropped client or a stop
  signal during either is waited out; the stop still ends every text request
  at its next boundary.

### 3.8 Context-overflow policy

A prompt or continuation that exceeds the context is **rejected with HTTP
400** and a JSON body with `prompt_tokens`, `n_ctx` and `overflow`. No
server-side truncation, context shift or sliding window: a server-side
history edit changes what the model saw and breaks prefix reuse, and a GDN
state cannot un-see a token, so any shift is an approximation. History
management is the client's job. With named lanes the 400 quotes the lane's
own context. This invariant is unamended (`decision`, operator; `code`: the
400 and its numbers are unit-tested).

### 3.9 MoE expert execution

The coder's 184 experts are all resident on the A770. Flash-Next's 512
experts a layer are not: with `--llama-cpu-moe 48` their weights load into
host memory and the **expert cache** (0021, after Strata) serves them:

| piece | what it does | where | evidence |
|---|---|---|---|
| slots | the hot experts in VRAM, sized in bytes (`--llama-expert-cache MIB`), filled in the profile's rank order | 0021, 0024 (one cache per card) | `measured-here` |
| bank | every other expert in USM host memory the card reads by pointer: a decode miss is read over the link in place, as Strata's kernels read its pinned mirror | 0021 | `measured-here` |
| adapt | swaps from decayed usage counts on Strata's constants (`LLAMA_EXPERT_CACHE_{ADAPT_EVERY,MAX_SWAPS,MIN_GAIN,MIN_USAGE,DECAY}`), on their own queue right behind a graph, the victim to a spare bank entry (non-blocking admission) | 0042, 0046 | `measured-here` (verify input copies 2.6-6.0 -> 0.94 ms) |
| policy | Strata's rule. Infernix's LFRU was built as 0055 and measured +1.6 % on the gate set, -2.1 % on six other prompts, not a general gain; dropped in 0.8.1 (operator, 2026-10-16) | — | `measured-here` |
| CPU misses | up to 64 missed (token, expert) pairs of a decode layer (16 before 0063; 64 covers every miss of a verify window) computed on the CPU from the bank with Strata's multi-token AVX2 rows (IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL, Q2_0) while the card computes the hits and reads the other misses (`LLAMA_EXPERT_CACHE_CPU_MISSES=1`, 8 threads) | 0056, 0063 | `measured-here` (0056: decode +15.2 % on six answers, KL +0.0028; 0063: IQ3_XXS 33.9 -> 37.9 t/s, KL 0.2191 -> 0.2178) |
| prefill | the bank stream: from 256 tokens a ubatch each bank tensor is copied whole on a copy queue into a VRAM ring ahead of its GEMM (`GGML_OPENCL_BANK_STREAM=1`); below, a GEMM gathers its routed bank experts; below 64 tokens the cache's matvec path | 0032, 0043, 0044 | `measured-here` (the 20k needle 408 -> 645 t/s in 0.7.3; 690 in 0.7.12) |
| n-gram table | the 27 GiB embedding table read lazily (`MADV_RANDOM`, a graph's rows prefetched together) | arcint, 0.7.5 | `measured-here` (2.0-7.7 -> 0.3-0.6 ms a verify) |

Two facts every expert-cache measurement must state: the slot budget and
the profile, and whether the bank's pages were warm (a repeated prompt hides
the page cache: an IQ3_XXS "28 t/s" was warm pages, 4-5 t/s from ZFS,
`measured-here`). Serve Flash-Next from the NVMe, not from the ZFS pool.

### 3.10 Lanes and two cards

- **Named lanes** (`--served-model-name A,B --lane-ctx CA,CB`) — **known-broken,
  refused at the start.** The mode's unified KV pool answers the *same* wrong
  text for every prompt (patch 0119's slot collision, measured on the CPU
  backend; the known-issue entry is `CHANGELOG.md` 1.9.4 and `README.md`
  "Known limits"), so `src/config.cpp` refuses `--lane-ctx` at the start rather
  than serving it, and the numbers in this bullet are the runs made **before**
  the defect was found — not a description of what this build serves. As
  designed: one process, one copy of the weights, a context per lane, one
  unified KV pool in which each lane attends over its own window of cells
  (0026, 0029). With both lanes decoding, a step combiner drafts for both in
  one MTP loop and verifies both in one `llama_decode` (0028): 21.6 + 21.7 t/s
  against 15.9 + 15.8 taking turns (dense agent, MTP 5, `measured-here`).
  Recurrent state and checkpoints stay per lane. Flash-Next's indexed memory
  refuses windows. The production agent runs one lane: the two-lane test drive
  of 2026-10-08 ended because a lane slowed with the other's pool fill before
  0026 (`docs/campaigns/lanes-agent-subagent.md` (on tag `qfndev-history`)).
- **Two cards** (`--device GPU.0,GPU.1 --llama-layer-split K`): layers
  [0, K) on the first card, [K, n_layer) and the output head on the second,
  each card with its own KV, recurrent state and expert cache
  (`--llama-expert-cache A,B`), after Strata's layer split. Flash-Next at
  131,072 tokens: 21.7 t/s split at layer 36 against 19.8 on the B60 alone
  (`measured-here`, 0.7.0; `docs/campaigns/layer-split-two-cards.md` (on tag `qfndev-history`)). Not
  a production configuration.

### 3.11 The image service

Text-to-image is not served by arcint's process. It is stable-diffusion.cpp
(`f0aac52`, MIT) in upstream mode, its own `sd-server`, compiled against the
same llama.cpp tree with the same series (`contrib/sdcpp/build-sdcpp.sh`),
packaged as `arcint-imggen` and run as one unit a model on the B60 on
demand (`Conflicts=` with the card's language units; the 1.1.1 units also
with each other). Two reasons for the
separate binary: sd.cpp compiles ggml with `GGML_MAX_NAME=160`, which
changes `ggml_tensor`'s layout against libllama's 64, and sd.cpp already is
the reference implementation of the models, their text encoders, samplers
and VAEs (`docs/milestone-1.1.0.md`, D2 and D5). arcint supplies the
kernels (0057-0060, and the series' attention and GEMMs), two sd.cpp
patches (the upstream-mode RoPE guard; `/health` and `/props`), the unit's
flags and the gate: `tools/imggen_gate.py`, per-step latent previews and
the final image against a CPU reference, comparative against a baseline
arm or, where none exists, a per-model floor on the final image, with
parameter parity enforced and per-model tolerances (D6). The record is
`docs/imggen.md`, the 1.1.1 models' `docs/milestone-1.1.1.md`, the units'
contract `docs/imggen-service.md`.

## 4. Serving surface

| endpoint | contract |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible; SSE and non-stream; `chat_template_kwargs.enable_thinking`, `reasoning_effort`; `tools` |
| `POST /v1/completions` | raw completion; accepts token-id prompts |
| `POST /v1/embeddings` | OpenAI-compatible, `--embedding` only (without it: llama.cpp server's 501); `input` a string, a list, token ids or a content list; `encoding_format` `float`/`base64`; a request's own `embd_normalize`; `docs/embedding-service.md` |
| `POST /embeddings` | llama-server-compatible: `content`, a bare array answer, one vector a token with pooling `none` |
| `GET /v1/models` | one entry per served name with the context it is **running with** (§4.2), and with `--embedding` the vector width and the pooling |
| `GET /health` | model, loaded, slots free/total, queue depth; per lane with named lanes |
| `GET /props` | the served file and architecture, context, KV types, MTP state, sampler defaults and provenance, build info, the embeddings mode with `n_embd` and the pooling, `downgrades` (paths other than the one a weight's type promises, since the process started) |
| `POST /tokenize` | llama-server-compatible: `content` → ids, `with_pieces` → `{id, piece}` (a piece that is not valid UTF-8 on its own is its array of byte values); a chat or Responses body → `{tokens, count}`, the prompt the request would decode, through the same prepare path |
| `POST /detokenize` | llama-server-compatible: `tokens` → `content`, special tokens rendered as text |
| `GET /metrics` | with `--metrics`: counters, among them the decode's `arcint_logits_rows_pulled_total`, `arcint_logits_rows_device_total` and `arcint_logits_steps_total` (§8.7) |

`usage.completion_tokens_details` carries `accepted_prediction_tokens` /
`rejected_prediction_tokens`. Console output goes to stderr, one greppable
line per event (`lgc  load:`, `llama:`, `http:`, `slot N: prefill … |
decode …`, `expert cache:` per request); `-v`, `-vv`. The stub backend
(`--stub`) serves the whole surface without a model for the device-free
suites.

### 4.1 Lanes

`--parallel N` equal lanes, or named lanes (§3.10), up to 4. A lane is one
sequence's state: its KV cells, its recurrent state, its checkpoints, its MTP
draft state. Each lane has its own slot pool: a request for a busy lane
waits up to `--queue-timeout S` (the units set 30) and then gets a 503 with
the lane's free count; it never takes another lane.

### 4.2 The name, and the context, are contracts with a proxy

- `--served-model-name NAME` sets the id on `/v1/models`, `/props` and in
  responses. With one name, any `model` value is served and `/props`
  publishes `enforces_model_field: false`.
- The `/v1/models` entry carries `n_ctx` (what this process runs with),
  `n_ctx_train`, `quant` and `lanes`, because a discovering proxy reads
  context only from there (`code`; learned by breaking a proxy).
- [Amended 2026-10-07, operator.] Named lanes (`--served-model-name A,B
  --lane-ctx CA,CB`) make the `model` field binding: a lane's name picks
  that lane. An empty name and the GGUF's canonical id go to the first lane,
  and an unknown name gets a 404. `/health` adds a `lanes` array with each
  lane's free count; `/v1/models` carries one entry per lane name with that
  lane's `n_ctx`; `/props` reports `enforces_model_field: true`.

### 4.3 Admission

The context is configuration: `--n-ctx` (default the smaller of 32,768 and the trained context), or `--lane-ctx`
per lane. Whether it fits is decided once, by measurement at the deepest
admitted prompt (§3.3), not per request. A request is refused only by §3.8
(400) or by a full lane after `--queue-timeout` (503).

### 4.4 The command line

`--engine llama --gguf FILE` selects the engine and the file (`--engine` is
kept for the units' compatibility; `llama` is its only value, and `ov` is
refused with a pointer to the `openvino-history` tag). The engine's flags
are `--llama-*`; `arcint --help` and `llm.txt` list them. The units in
`contrib/systemd/` carry the production flags.

## 5. Testing and acceptance

**The bar** is the answer-level bar of §3.4 / `CLAUDE.md`, per phase: a
change that measurably improves prefill or decode and does not regress the
other beyond the run-to-run spread is adopted if it passes the answer-level
bar (`decision`, operator, 2026-10-01). Byte-equality cells are tripwires:
reported, not a veto.

- **The acceptance task (Prüfstand)**: a Lua CSV parser to RFC 4180, ten
  cases, scored by executing the candidate. It has no fixed passing score: it
  is an answer task of the gate against the last release below (`decision`,
  operator, 2026-12-10; from 2026-10-15 until then the bar was 9/10 at
  temperature 0 through the deployed package). The greedy run through the
  deployed package stays as a report: two different programs can both score
  10/10, and a greedy score is one trajectory (a batch layout can flip one
  case; the sampled task separates configurations, `docs/llama-engine.md`).
- **Facts and needles**: every served check asks the capital of France and
  finds a needle at depth (20k for Flash-Next, 55k and 138k for the agent,
  41k for the coder).
- **KL as served** against a reference on the CPU or a higher quant
  (`llama-perplexity -lm mmap --no-repack`, `-ub 4` where the expert cache
  is on; the batch must exercise the changed path), baseline arm and
  candidate on the same card and window.
- **Answers against the last release** (`decision`, operator, 2026-12-10): the
  release gate, the candidate against the last release's binary on the same
  card in the same window. (1) The KL along the decode path as served
  decides, by the answer-level bar: at most 0.03 nats and at most 1 point of
  argmax agreement worse than the last release's own repeat. (2) Each answer
  task runs 10 times an arm, interleaved, at the served sampling; an answer's
  best code block is scored; the candidate fails only when its perfect runs
  are significantly fewer (one-sided Fisher's exact test, p < 0.05: 2 of 10
  against 7 of 10 fails, 3 against 7 does not). It replaces a fixed score on
  sampled runs: at Qwen4-35B-A3B's 5 perfect runs in 10 (`measured-here`),
  "three runs, all perfect" fails the last release itself seven times in
  eight. (2) is decided in the tree, not in a job directory:
  `tests/acceptance/answers.py` reads the two arms' runs, checks the reading
  (10 an arm, one shared seed a run, distinct seeds across runs, interleaved,
  no third arm) and prints the exact test and
  `ANSWERS PASS|FAIL|UNMEASURABLE`; the release checklist carries the
  command and the exit codes, and `docs/decisions/2026-12-10-answer-quality-release-gate.md`
  carries the decision, its primary-record gap (no record of that date
  exists; the rule is stated from a later paraphrase) and what FAIL means.
  Only the default invocation is the gate (10 runs an arm, 10 cases,
  p < 0.05); another shape needs `--experiment` and says so, and every
  outcome that is not a decision prints `ANSWERS UNMEASURABLE` and exits 2.
  Making the runs is the operator's harness (`docs/design-pruefstand-cell.md`),
  so the `pruefstand` cells stay reports: one greedy trajectory per cell (no
  paired second arm) cannot carry a paired test.
- **Speed against the last release** (`decision`, operator, 2026-10-16):
  the release candidate and the last release's binary served alternately in
  one window (old/new/old/new, the units' flags); the candidate may not be
  slower beyond that window's spread. Until 0.8.1 the gate was an absolute
  floor per service (the last pre-tag numbers minus a two-run spread of
  0.0-0.4 %); 0.8.1's pre-tag check showed the dev host drifting more than
  that in a day (0.8.0's own binary 0.3 % below its prefill floors and 1 %
  below its decode floors the afternoon after a cold start, `measured-here`),
  so the floors in the `*-served` cells (1.0.0's numbers, §7.1) are now a
  report, not a veto. The gate is `tests/acceptance/ab.py` (old, new, old,
  new; per metric the old arm's within-arm spread is the allowance, never
  below a floor of 0.5 %, and the candidate fails when its own spread
  exceeds the old arm's by more than that floor (operator, 2026-10-16: a
  noisy candidate does not widen its own allowance); an answer failure in
  any run fails it; the answer bytes are compared and reported). Decode
  rates are read on the majority answer (operator, 2026-10-25, 1.2.6): every
  decode answer of the served check runs to its token cap, so a run whose
  answer differs is another workload (its draft acceptance differs under
  speculation), not a speed sample of the same one; 1.2.5's first Flash-Next
  window failed on the spread of one such run (`measured-here`). The gate
  reads the runs whose answer has the majority md5 across both arms and lists
  the others with their tokens, acceptance and rate; with fewer than two such
  runs in an arm, or a tie, every run is gated. Prefill prompts are fixed and
  read as before. The bound: a candidate that gives another answer in up to
  half its runs has those runs' rates listed but not gated; a majority of
  other answers falls back to every run.
- **Equivalence suite** (`tests/equivalence/run.sh`, on a card, `--engine
  llama --gguf`): two greedy runs, a lane's reused prefix against a fresh
  process (warm against cold), a checkpoint resume against a full
  re-prefill, MTP on against off, one lane against two. Answers right in
  every arm is the gate; byte equality is the tripwire.
- **Concurrency suite** (`tests/concurrency/run.py`): no cross-lane bleed
  in both start orders, both lanes used, the 404 for an unknown lane name,
  cancellation, the 503 with the lane's numbers after the queue timeout.
  Verified red before green.
- **Op suites**: `test-backend-ops` on both cards for each op family the
  series touches (MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT, GATED_DELTA_NET,
  SSM_CONV, GET_ROWS, CPY, SET_ROWS, TOP_K, FILL, RMS_NORM, SOFT_MAX), and
  each patch's red case (`contrib/llama.cpp/README.md`). A wrong backend
  name skips every case and prints OK: check the case count.
- **Unit tests** (`ctest -L unit`, device-free, stub build): config and the
  refusals, the verify walk, lanes and the step combiner's rules, chat
  rendering and tool calls, the HTTP round trip (`tests/roundtrip.sh`), lane
  stress, the acceptance enumeration's consistency. Warning-clean under
  `-Wall -Wextra -Wpedantic -Werror`.
- **Sanitizers**: ASan + UBSan, no-recover, on x86_64.
- **A test must be able to fail**: the red case runs first.

### 5.1 The test ladder: what runs when

| class | cadence | card time | members |
|---|---|---|---|
| Unit tests | every commit | seconds to minutes | `ctest -L unit` in the stub build; the op suites and red case of any patch that changes |
| Milestone gates | once per increment | one card window | KL as served, the op suites, and the served check of the service the change touches, one process per configuration |
| Acceptance | once per release, before the tag | about an hour per card | <!-- BEGIN GENERATED by tools/acceptance_manifest.py; verify with its check mode -->`agent-equivalence` gates the answers right in every arm: two greedy runs, a lane's reused prefix against a fresh process, a checkpoint resume against a full re-prefill, MTP on against off, one lane against two (reports byte equality of each pair (tripwire, §3.4 point 5)); `coder-equivalence` gates the answers right in every arm: two greedy runs, a lane's reused prefix against a fresh process, a checkpoint resume against a full re-prefill, MTP on against off, one lane against two (reports byte equality of each pair (tripwire, §3.4 point 5)); `agent-concurrency` gates no cross-lane bleed in both start orders, both lanes used, the 404 for an unknown lane name, cancellation, the 503 with the lane's numbers after the queue timeout (references: not yet filled); `coder-concurrency` gates no cross-lane bleed in both start orders, both lanes used, the 404 for an unknown lane name, cancellation, the 503 with the lane's numbers after the queue timeout (references: not yet filled); `agent-served` gates Paris and the needle right; prefill at both depths reported against the release floor (the last pre-tag numbers; the speed gate is the same-window A/B against the last release, §5) (reports peak VRAM and GTT) (references: prefill-55k 708.65 t/s (report, not a veto: lower-is-worse than 708.5 t/s is printed REGRESSED, the gate is the A/B); prefill-138k 498.45 t/s (report, not a veto: lower-is-worse than 498.3 t/s is printed REGRESSED, the gate is the A/B)); `coder-served` gates Paris and the needle right; decode on each answer reported against the release floor (the speed gate is the same-window A/B, §5) (reports peak VRAM and GTT) (references: decode-a 51.05 t/s (report, not a veto: lower-is-worse than 50.9 t/s is printed REGRESSED, the gate is the A/B); decode-b 47.45 t/s (report, not a veto: lower-is-worse than 47.3 t/s is printed REGRESSED, the gate is the A/B); decode-c 43.95 t/s (report, not a veto: lower-is-worse than 43.8 t/s is printed REGRESSED, the gate is the A/B); prefill-41k 724.25 t/s (report, not a veto: lower-is-worse than 723.5 t/s is printed REGRESSED, the gate is the A/B)); `flashnext-served` gates Paris and the needle right; prefill at 20k and decode reported against the release floor (the speed gate is the same-window A/B, §5) (reports peak VRAM and GTT) (references: prefill-20k 617.17 t/s (report, not a veto: lower-is-worse than 615.8 t/s is printed REGRESSED, the gate is the A/B); decode 35.27 t/s (report, not a veto: lower-is-worse than 35.0 t/s is printed REGRESSED, the gate is the A/B)); `sanitizers` gates zero sanitizer reports (reports the stub build (no card): unit, roundtrip, stress); `package-build` gates the package build succeeds, is version-stamped, and its ggml-cpu is native (AVX2); a post-deploy smoke run and a fresh container follow the install, outside this cell; `pruefstand` gates nothing: one greedy score on the coder through the deployed package, reported. One greedy run has no paired arms, so this cell reports and is not a gate; the answer-quality gate is tests/acceptance/answers.py on the answer tasks against the last release, 10 runs an arm, interleaved (§5, docs/decisions/2026-12-10-answer-quality-release-gate.md) (references: score 9 points (report, not a veto: lower-is-worse than 9 points is printed REGRESSED, the gate is the A/B)); `pruefstand-agent` gates nothing: one greedy score on the agent through the deployed package, reported. One greedy run has no paired arms, so this cell reports and is not a gate; the answer-quality gate is tests/acceptance/answers.py on the answer tasks against the last release, 10 runs an arm, interleaved (§5, docs/decisions/2026-12-10-answer-quality-release-gate.md) (references: score 10 points (report, not a veto: lower-is-worse than 9 points is printed REGRESSED, the gate is the A/B)) <!-- END GENERATED by tools/acceptance_manifest.py --> |

The release procedure around it (pre-tag served check, second-model review,
the package built and checked, a fresh container) is
`docs/release-checklist.md`. The unit ladder runs on the exact tree before
every tag.

### 5.2 Operating facts that prevent damage

- **Card identity by PCI id**, never by DRM number: DRM numbering is
  inverted against arcint's `GPU.N` (`docs/sop-card-window.md`). `GPU.0` =
  B60, `GPU.1` = A770.
- **The cards are full while the production units run.** Stop the owning
  unit for a window and restore it after; two processes on one card under
  xe produce GPU faults (job timeouts, resets), not slow sharing. Wedged
  tests ignore SIGTERM: kill by pid with SIGKILL and verify the card with a
  real completion.
- **A wedged xe card** (GuC job timeouts, an oops in the xe scheduler, a
  process stuck in `dma_fence_default_wait`) has only been recovered by a
  host reboot, and **rebooting the dev host is the operator's call**, every
  time (`decision`). Read the host's captured kernel log first. A
  copy-engine CAT error after an out-of-bounds probe is recovered by killing
  the stuck process (`measured-here`).
- **The B60's first job after a long idle can wedge**: run legs back to
  back, or hold the device's runtime power on.
- **Forecast host memory before any launch**: visible + driver-side
  (`drm-resident-*` in fdinfo) + page cache / ZFS ARC (absent from
  `MemAvailable`) + pinned memory (the expert bank is pinned USM) + the
  fence.
- **VRAM**: size the peak at the deepest prompt, not the post-load free
  (§3.3); sample fdinfo's `resident-vram0` against `resident-gtt` during a
  leg.
- **The A770's GT clock is pinned at 2000 MHz** (operator, 2026-09-27):
  any clock A/B states the pin.
- **One fresh process per measurement cell**; a fresh process's first
  request compiles kernels: label first against warm.
- **Different prompts per repeated answer** (a repeated prompt hides page
  cache and expert-cache warmth), and the depth, card, KV types and flags of
  every number.
- **Verify the artifact carries the change**: the binary's sha in every leg
  header; `dpkg -V arcint` for a package leg; the package's ggml-cpu must
  carry AVX2 (`build-deb.sh` checks `ggml_vec_dot_q4_K_q8_K` for `%ymm`).
- **One measurement: at most 2 hours**, forecast from a bounded leg; above
  it, the row is "to be determined" (`decision`, operator).
- Profiles taken at a past-0 chunk overstate every node share.

## 6. Why one engine, and why this one

The OpenVINO engine came first (0.1-0.5.4): OpenVINO's GPU plugin emitted
good Xe code and arcint built the serving layer around it. The libllama
engine (0.5.5, 2026-10-03) replaced it service by service, on measurement
(`measured-here`):

- **The dense agent** (0.5.6): decode with MTP about twice the OpenVINO
  service's (47 against 24.6 t/s on the acceptance prompt); prefill at depth
  since caught up and passed it (695 t/s at 55k, 492 at 138k in 0.7.12,
  against the OpenVINO service's 852 at 16k and 377.5 at 71.7k).
- **The coder** (2026-10-05): a searched GGUF that fits 98,304 tokens with
  MTP on the 16 GiB card and passes the answer-level bar.
- **Flash-Next** (0.6.0): the OpenVINO engine's best full-depth decode was
  6.5 t/s with 63 t/s prefill at 20k (the CPU tier computing 64 % of the
  routed experts); the libllama engine with the expert cache decodes 43.4 and
  prefills 690 t/s at 20k (0.7.12).
- **No export step**: the GGUF as published, against a per-model IR export,
  a template IR for GGUF weights, and the plugin patch series 0003-0077 on
  a pinned OpenVINO nightly.

From 2026-10-05 nothing in production ran OpenVINO, and the operator retired
it on 2026-10-15 after this document was rewritten (charter item A6). What
the OpenVINO era measured and established (the paged executor, the exact
prefix cache, admission by measured reservation, the plugin's MoE tier, the
GGUF repack) is at the tag `openvino-history`.

## 7. State of play

### 7.0 Milestones

| line | content | state |
|---|---|---|
| 0.1-0.5.4 | the OpenVINO engine: paged KV, prefix cache, MTP, two lanes, the K-quant plugin series, Flash-Next's serving shape and expert tier (shipped beside the libllama engine until 0.7.12) | retired; `openvino-history` |
| 0.5.5-0.5.12 | the libllama engine: Intel kernels 0001-0020, MTP drafting, quantized KV, context checkpoints; the agent (0.5.6), the writer (0.5.8) and the coder (2026-10-05) on it | done |
| 0.6.0-0.6.x | Flash-Next on the libllama engine: the expert cache, the IQ kernels, its MTP layer | done |
| 0.7.0-0.7.12 | named lanes and the step combiner, two cards by layers, the bank stream, decode launches, GDN snapshots, the CPU misses, the pin moved to `3e4dfa8` | done; 0.7.12 released 2026-10-15 |
| 0.8.0 | the OpenVINO engine and `marfrit-openvino` retired; this document; the suites on the libllama engine; IQ3_XXS as a Flash-Next option | released 2026-10-15 |
| 0.8.1 | the llama.cpp series' opt-in alternatives removed (0031, 0055 dropped); the pin move's red cases and KL arms (C3) | released 2026-10-16 |
| 1.0.0 | feature complete, almost no gains by obvious changes (charter `docs/milestone-1.0.0.md`, met); DFlash2 opt-in; the release speed gate as a same-window A/B | released 2026-10-16 |
| 1.1.0 | image generation (charter `docs/milestone-1.1.0.md`): Z-Image Turbo through sd.cpp's `sd-server` on arcint's ggml, patches 0057 and 0058, the `arcint-imggen` package | released 2026-10-18 |
| 1.1.1 | more image models (charter `docs/milestone-1.1.1.md`): Qwen-Image (German lettering), FLUX.2 klein with editing, ESRGAN upscaling; patches 0059 and 0060; the gate's per-model tolerances | released 2026-10-18 |

The table is complete to 1.1.1; every release after it is in `CHANGELOG.md` with
its runtime dependency, its card rows and its known issues. Every open lever or
defect is a campaign in `docs/campaigns/`.

### 7.1 Current numbers

#### The 1.9.6 release gate (2026-12-21)

1.9.6 is gated by the same-window A/B of §5, not by a fresh absolute table.
One model at a time, the candidate's package and 1.9.5's package are served
alternately in one card window on the units' own flags; the KL arm runs
`llama-perplexity` over a CPU-f32 reference capture, both arms capturing at the
reference's own geometry (read from the file's header): Qwen4-35B-A3B at 2,735
tokens and one chunk, Inkling 2 Mini at 4,096 tokens and one chunk, the same
corpus and the same token ids on both sides. The references were captured on
64-bit ARM hosts and both arms run x86-64, so the absolute KL against the
reference carries one common offset; the deciding figure is the candidate
against the 1.9.5 twin, both x86-64 in the same window, where that offset
cancels. The answers run ten times an arm, interleaved, one shared seed a run,
decided by `tests/acceptance/answers.py`; the speed arm reads the majority
answer's runs (`tests/acceptance/ab.py`, both §5). `measured-here`.

| model | gate | figure |
|---|---|---|
| Qwen4-35B-A3B Q4_K_M, B70 | KL along the decode path as served, candidate against the 1.9.5 twin | mean KL **+0.0000 nats**, against the window's own repeatability floor of 0.0167 nats |
| Inkling 2 Mini, B60 | the same | mean KL **+0.0000 nats**, floor 0.0112 nats |
| both | answers against 1.9.5, 10 runs an arm interleaved | **PASS**, one-sided Fisher p < 0.05 |
| both | speed, old/new/old/new in one window | **PASS**: every answer's md5 identical in both arms; Qwen4-35B-A3B decodes 42.7 and 40.7 t/s, Inkling 2 Mini 42.6-42.8 and 40.6-40.8, prefill inside the allowance |
| both | the three prefill levers against the all-off arm (their own prefill arm) | mean KL **0.0000 nats**, argmax agreement **1.0000**, greedy answers byte-identical (sha256 `957215f808c5b89a…` and `176b51a2480419f1…`) |

The candidate is KL-identical to 1.9.5: 1.9.6 changes the prompt graph and the
switch defaults, not the answers, and the one place it would have changed them
(the exact few-column product) is the opt-in rather than the default (§7.3).

**The levers 1.9.6 ships.** Nine decode levers of the series' laminar decode
pipeline ship **on as a set**, in the modes the proof arm carried (`TOPK_NIB`,
`ROUTER_TAIL1` and `KQ_RED_TAIL1` at 2, the other six at 1); each keeps its
environment variable as its off switch (`=0`). The three prefill levers ship
on, measurement-gated, on the proof above: `CVT_FUSE` 7 (bits 1, 2 and 4 —
swiglu, mul, silu), `F32MM_BM` 1 with `F32MM_GATE1` 1, `HC_NORM_ROW` 1, each
with `=0` as its kill switch. The switches the release audit moved ship at the
value the measurement supports: `FEWQ_EXACT` 0, `MV_Q8_FLAT_MC` 0,
`CONCAT_SMALL_MAX` 16,384 elements, `MV_Q8_ROWSPLIT_MC` 0, `GDN_RS_INTEL` off,
`FUSE_QK_NORM_ROPE` off (the card A/B established no gain either way). Every
switch row is in `docs/switches.md`; the decisions and the proofs are in
`docs/decisions/`.

#### The last full served table: 1.1.0's pre-tag check (2026-10-18)

1.1.0's pre-tag check: the release package, the units' flags, the served
check of each service (`tests/acceptance/cells/served_check.py`) through the
release gate `tests/acceptance/ab.py`: the package and 1.0.0's binary
alternated in one window, two runs each (Flash-Next three), the model on
the NVMe, `measured-here`, 2026-10-18 (the IQ2_XS row: 0.8.0's, 2026-10-15).
Decode is a 300-token answer; prefill excludes nothing (cold lanes).
Flash-Next asks the needle right after the capital. Every metric equal to
1.0.0's within the gate's allowance (the old arm's spread, at least 0.5 %)
or faster: the agent's prefill +1.9 / +1.3 % and Flash-Next's +3.7 %, from
0058 taking their MTP heads' Q8_0 weights in the prompt pass. Every answer
the same bytes in every run of both arms. Flash-Next's first, two-round
A/B failed on the decode spread alone (33.9 / 35.2 against 34.2 / 35.3);
the low runs occur in both binaries; the three-round A/B passed and the
release was tagged on it (`decision`, operator, 2026-10-18). The dev host
drifts by up to 0.3 % (prefill) and 1 % (decode) over a day (§5).

| service | card | configuration | prefill | decode | answers |
|---|---|---|---|---|---|
| agent | B60 | Q4_K_M, 245,760 ctx, q8_0:q4_0 KV, MTP 5 | 708.7 / 708.6 t/s at 54,895 tokens, 498.4 / 498.5 at 138,028 | not in the pre-tag check | Paris, the needle at 138k, the task 10/10 |
| coder | A770 | `c5f495ac-shq8`, 98,304 ctx, q8_0:q4_0 KV, MTP 4 | 724.0 / 724.5 t/s at 40,841 tokens | 51.1 / 47.5 / 43.9 and 51.0 / 47.4 / 44.0 t/s on three answers | Paris, the needle, the task 9/10 |
| Flash-Next (1.1.0 pre-tag; B60, IQ3_XXS) | B60 + host | IQ3_XXS, 131,072 ctx, q8_0 KV, 12,000 MiB of slots (7,208 slots), bank 28.72 GiB, MTP 3 with min-p 0.5, Q4_K draft head, the bank stream, the CPU misses | 617.2 / 617.6 / 616.7 t/s at 20,045 tokens | 35.4 / 35.2 / 35.2 t/s | Paris, the needle |
| images | B60 | Z-Image Turbo Q8_0, Qwen3-4B Q8_0, `ae.safetensors`; 1024², 8 steps, the unit's flags (§3.11) | | 2.14 s a step, the VAE 6.33 s, peak 13,373 MiB | the image gate PASS, 42.59 dB against the CPU reference |
| Flash-Next, IQ2_XS option (1.1.0 pre-tag) | B60 + host | IQ2_XS, 13,400 MiB of slots (9,724), bank 20.32 GiB, the rest as above | 665.8 / 665.4 t/s | 42.2 / 42.3 t/s | Paris, the needle |

The agent's decode, not in the release gate: 38.9 / 25.6 / 16.6 / 13.5 t/s
at 4k / 55k / 130k / 200k prompt tokens, 59.2 on a code answer and 33.0 on
prose (MTP 5 at 212,992 tokens, the 1.0.0 series, `measured-here`,
2026-10-16, `docs/campaigns/dflash2-agent.md` on tag `qfndev-history`; the
unit runs 245,760). The
writer: 25.2 t/s short, 18.2 at 16k
(0.5.8).

**Against the reference**: Strata's SYCL port on the same B60 decodes 37.8
t/s on its own request and prefills 620 t/s at the 20k needle
(`measured-here`, 2026-10-14); arcint 43.8-44.0 and 690 on the same
request and needle with the CPU misses (charter B3).

**Quality**: Flash-Next's default since 2026-10-20, IQ3_S, has KL 0.127 nats and top-1 92.1 %
against unsloth's Q8_0 as served (§7.2). The previous default IQ3_XXS has KL 0.218 nats and top-1
89.7 % against unsloth's Q8_0 (16 x 512), IQ2_XS 0.294 / 87.1 %; both are
outside the answer-level bar, a shortfall the operator accepted (A2,
2026-10-15), and IQ3_XXS became the default for its accuracy the same day.
The other quants are options (§7.2). The dense agent's q8_0:q4_0 KV: KL 0.005652 /
97.30 % against the CPU reference; the coder's searched quant: 0.02367 /
95.43 % against Q8_0 (`measured-here`, `docs/llama-engine.md`).

**A window-sized SWA cache** (`--llama-swa-window`, 1.8.1; opt-in,
`measured-here` CPU, 2026-11-22, the recipe host's 8-core build with
`-DGGML_OPENCL=OFF`, patch 0153): the KV the load logs, true vs false, at
f16 — Inkling 2 Mini (8 global + 40 SWA cache layers) 8k 1,536 -> 496 MiB,
32k 6,144 -> 1,264, 131k 24,576 -> 4,336 (5.7x; q8_0:q4_0 9,984 -> 1,762);
Dory1.0-4B `per_loop` (24 + 72) 8k 3,072 -> 1,200, 32k 12,288 -> 3,504,
131k 49,152 -> 12,720 (the last by arithmetic; q8_0:q4_0 at 131k 19,968 ->
5,168); Gemma 4 E4B (4 + 20) 8k 448 -> 168, 32k 1,792 -> 552, 131k 7,168 ->
2,088. A full-window checkpoint: Inkling 163.7 MiB at f16 (40 layers), Dory
`per_loop` 288.0, Dory `last_loop` 108.0, Gemma 20.0; the part is the window,
not the base cache. Prefix reuse on the probe (`tools/swa_ckpt_probe.cpp`):
Inkling append-only 0 / edited 0.001496 same top; Dory `per_loop` 0 / 0.011592
same top; Gemma 0 / 0.022537 same top; the trim-only arm leaves a window hole —
Inkling not reachable (its recurrent refusal has `n_rs_seq` 0), Dory 5.887903,
Gemma 22.814130, top token differs there. Dory `last_loop` is refused with the
flag: its prefill depends on chunk boundaries (floor 0.026827 on the same
prompt in another batch shape); `per_loop` takes the switch. Off by default: at
the library's full-size SWA cache prefix reuse is exact without the window rule.
At 16,384 depth on the same CPU, llama-bench one repetition each (`measured-here`):
Gemma 4 E4B pp16384 48.33 -> 61.56 t/s and tg64 8.67 -> 12.56 with the window (+27 %,
+45 %: its SWA layers over 16k masked keys); Inkling pp16384 18.79 -> 19.87 and tg16
7.34 -> 7.94, no separable effect in a 16-token weight-bound CPU decode (the card has
it: 30.4/31.9 at depth 16,384 against 20.5 q8_0 / 24.3 f16 served full-size).

### 7.2 Flash-Next quant options

IQ3_S is the default since 2026-10-20 (`decision`, operator, 2026-10-20: "IQ3_S
is the new Qwen Flash-Next model", after his rule: the better quant if it
reaches 20 t/s on 1.2.1); IQ3_XXS was, from 2026-10-15, for its accuracy, and
IQ2_XS before; the others stay available as on-demand configurations
on the same endpoint (`decision`, operator, 2026-10-15; `docs/llama-engine.md`,
"Flash-Next quant options"):

| GGUF | KL / top-1 against unsloth's Q8_0 on the CPU (16 x 512) | host bank | state |
|---|---|---|---|
| ISTA-DASLab IQ2_XS | 0.294 / 87.1 % | 20.32 GiB at 13,400 MiB of slots | the faster option, from the Flash-Next unit with its own `--gguf` and slot budget: 665.6 t/s at the 20k needle, 42.3 t/s |
| ISTA-DASLab IQ3_XXS | 0.218 / 89.7 % (served) | 28.72 GiB at 12,000 MiB of slots | the default until 2026-10-20, the rollback (38.0 t/s on 1.2.1; `arcint-flashnext`): 595.1 t/s at the 20k needle, 34.5-35.6 t/s on the hash-table answer (0.8.0), 30.6-37.5 t/s on six answers with the CPU misses; their KL cost +0.0044 nats against the misses off on the served reference capture (8 x 512, ubatch 4: 0.2910 / 0.2866), a different window from this column's (`measured-here`, 2026-10-15) |
| ISTA-DASLab IQ3_S | 0.127 / 92.1 % (served, 1.2.1) | 36.06 GiB at 11,600 MiB of slots | **the default since 2026-10-20** (`arcint-flashnext`; operator's rule: the better quant if >= 20 t/s on 1.2.1): 33.3 t/s on six answers, 535 t/s at the 20k needle, VRAM peak 23,478 MiB; shard 2 (the n-gram table) is IQ3_XXS's, byte-identical (`measured-here`) |
| unsloth UD-Q3_K_XL | 0.100 / 93.3 % (served 0.107 / 92.7 %) | 40.29 GiB at 9,000 MiB of slots | 16.7 t/s at best on 1.2.1, below the operator's 20 t/s line (`measured-here`, 2026-10-19) |

### 7.3 Retractions

A mechanism that was narrated and not measured is retracted on the record
when it falls, rather than edited away (`CLAUDE.md`). The retracted text
lives in git history and in the campaign documents; this document carries
the corrected fact. Two that shaped the work: a repeated prompt's warm page
cache was once read as a 28 t/s IQ3_XXS decode (4-5 t/s from ZFS); and every
package from 0.5.5 to 0.7.11 shipped an SSE-only ggml-cpu (the recipe's
`SOURCE_DATE_EPOCH` turned `GGML_NATIVE` off), found in 0.7.12 when the
CPU misses made it cost 7.7 %.

Four more fell in 1.9.6, each decided by the row it had never been given:

- **"The exact few-column product is the safe default" — refuted, and in the
  pro-exactness direction.** `GGML_OPENCL_FEWQ_EXACT=1` shipped on the
  mechanism argument that the int8 few-column product is the lossy one and
  the f32-activation path is not. With the row that decides it, the exact path
  reads **1.02 points below** 1.9.5 in argmax agreement at 8 columns (95.10 %
  against 96.12 %, bar 1.0) at a mean KL of 0.0162 against 0.0161 nats; at 3
  columns it is inside (95.76 % against 95.54 %, 0.0161 against 0.0165), and
  the served acceptance answer moved under it. `=0` is bit-identical to 1.9.5
  at both column counts (`measured-here`, the B70, Qwen4-35B-A3B Q4_K_M, 1,367
  rows). The `-b 1` KL the default had been argued on never reached the
  2..16-column shape. `=1` is the opt-in.
- **"A lever that never launched in the trace, or whose CHECK row was cut, has
  no exactness evidence" — retracted as a precision claim.** In the audit
  before 1.9.6, coverage gaps of one instrumentation pass (six audited
  decode switches that never launched in the graphs that were read, one check
  mode recorded as cut) were written into the record as reasons of exactness.
  The same window's own captures were byte-identical with all eighteen levers
  on (the same logit md5 at both batch sizes, both models), and the set was
  later measured byte-identical at the answer with KL +0.0000 nats and +3.44 %
  decode. A gap in what was instrumented is not a divergence; the record now
  says which of the two it is, and the opposite reading — that an unmeasured
  switch was a measured loss — cost a release cycle a 3.3 % decode regression
  (111.1-111.8 against 107.8-108.0 t/s, six interleaved runs an arm) before it
  was reversed.
- **"The three prefill levers' speed was never run, and a prefill lever must
  prove itself on the decode path" — retracted, both halves.** The prefill
  wall rows existed: -23.6 / -22.2 / -6.2 ms of device time on a 4,096-token
  prefill graph for the conversion fusion, the hc row block and the router
  tile, each with its byte compare at 0 differing and the prompt text md5
  identical in all six arms (`measured-here`). And the rule that held the
  three off had been written for the decode path, which a prompt-side fusion
  cannot move; 1.9.6 admits a prefill proof (byte-exact CHECK rows on the
  shipped tree, KL against the all-off arm, argmax agreement, a byte-identical
  answer set) and ships the three on it.
- **"The flat few-column product is a gain" — retracted: it was never measured
  as one.** `MV_Q8_FLAT_MC` shipped at 8 without a served speed row; its own
  lane measured it slower than the flat kernel a column alone (an injected
  8,192 x 260 product 26.9 -> 37.2 us, MUL_MAT 11,030 -> 11,163 us a step), and
  it changes the numerics of the products it takes. It ships 0, behind its own
  switch; a served speed row is what re-opens it.

## 8. Open items, against the references

Each item names the reference to follow and the measured starting point.

### 8.1 The soak (charter C2): dropped

Not a 1.0 criterion (operator, 2026-10-16). What a soak would have tested:

Several days of the three services under real use on both cards, logged:
no wedge, no eviction, no restart. The record has the B60's wedge after a
long idle, xe eviction at thin VRAM margins and copy-engine resets, each
recovered, none soaked.

The operator's reason: a week of the dev host for a test of rare events.
What a soak would find comes from time and request count, not chance, and
can be checked in hours (optional, not a gate): a few thousand requests in
a loop with the process's RSS, VRAM and GTT sampled for drift; a long idle
followed by a request (the B60's wedge); the same on Flash-Next after a
unit switch.

### 8.2 Upstream work that meets the series

The pin move's step 3 (every patch's red case and the KL arms on the new
base) was done in 0.8.1 (`contrib/llama.cpp/README.md`, "Moving the pin").
Upstream's open work that meets the series (`docs/campaigns/research-upstream-llama-2026-10.md` (on tag `qfndev-history`)):
the OpenCL backend split into per-op files (#29354, the natural shape for
upstreaming), #30345 (supersedes 0010), #26631 (MUL_MAT_ID id -1), #30539
(OpenCL declining tensors above the device's largest allocation: check
before a move past it).

### 8.3 Flash-Next's quant options

- **IQ3_XXS**: the default from 2026-10-15 until 2026-10-20, and the rollback
  option since (§7.2). Its 18 IQ4_NL down projections made the CPU misses
  fault before 0.8.0 (the slow path read the split IQ4_NL bank as GGUF blocks;
  fixed in 0056, `measured-here`). Owed:
  its slot budget searched finer than the two points measured (12,000 MiB
  serves, 13,400 thrashed).
- **UD-Q3_K_XL**: served at 235 t/s prefill and 12-13 t/s decode without
  MTP before the bank stream and the CPU misses (2026-10-06); re-measure on
  the 96 GB host.

### 8.4 Conversation state across a restart

- **Reference.** Strata parks conversations (GDN state, PLE tails, KV) and
  reuses them on token equality (`include/strata/core/conversation_cache.hpp`,
  `conversation_snapshot.hpp`); FreeToken snapshots recurrent state at
  tool-call anchors (`python/freetoken/scheduler/cache.py:151`).
- **arcint now**: in-process context checkpoints are built and
  shipped (§3.4); what stays open in the `kv-checkpoint-restore` campaign is
  keeping them across a restart.

### 8.5 DFlash2 on the agent

llama.cpp at the pin carries DFlash and DFlash2 drafting (`draft-dflash`,
`src/models/dflash.cpp`, `code`). On the OpenVINO engine DFlash2 decoded
44.8 against MTP's 33.0 t/s at short depth (`measured-here`, 2026-09). The
reference's own server at the pin, on the B60 (`measured-here`, 2026-10-16,
32,768 tokens, greedy): the Q4_K drafter at 7 drafts decoded +52 % on code,
+40 % on prose and +16-23 % at a 4k context over MTP 5, with the same
answer bytes. **State: built and opt-in (2026-10-16)** (`measured-here`,
2026-10-16, the B60, the agent's Q4_K_M at 212,992 tokens, the Q4_K
drafter, draft ubatch 64, against MTP 5 in the same build): +27 % on a code
answer, -5 % prose, -8 % at 4k, -2 % at 55k, -33 % at 130k, -36 % at 200k; the reference's own server loses past ~60k too
(+30 % at 4k, +15 % at 58k, -26 % at 135k, its drafts accepted 37 -> 16 %),
so the loss past ~60k is the reference's too. Below it the reference gains
(+30 % at 4k, +15 % at 58k) and the port does not (-8 %, -2 %): that gap is
open, not attributed. Every draft passes the target's verify (red builds:
drafts kept without the target's verdict change every answer, a drafter
that drafts nothing gives plain's bytes). At 212,992 tokens its acceptance
task scored 0/10, twice the same bytes, where MTP 5 and MTP 7 scored 10/10
and plain decoding 8/10 in the same build (at 32,768 tokens DFlash2 scored
10/10). The target's greedy text depends on how many rows each verify
carries (red build 5, `measured-here`), but MTP 7's verifies carry 8 rows
too, so the row count alone does not explain the 0/10; where the verifies
fall in the text differs between the drafters. Not attributed further
(open). Opt-in: the agent unit keeps MTP 5 at 245,760 tokens (operator,
2026-10-16). The legs are `tests/dflash/legs.sh`
(`docs/campaigns/dflash2-agent.md`, on tag `qfndev-history`).

**What 1.9.6 adds, and what it leaves open.** The drafter now reads the
target's layer inputs where the target produced them: the target keeps its
enabled layer inputs in a device buffer and the injection batch names their rows
there, so on a card no row of them crosses the host. The host extraction stays
as the fallback (a tap list that does not ascend — the buffer holds the layers
in ascending id order — or a drafter whose backends cannot read the buffer) and
as the check's reference: `ARCINT_DFLASH_FEAT_DEV=0` is the host path,
`ARCINT_DFLASH_FEAT_DEV_CHECK=1` runs both and compares every injected row bit
for bit (`measured-here`, the B70: 184 rows compared, 0 mismatches,
host-versus-device greedy bytes identical over 420 bytes; a red row that
reverses the host rows is caught, 46 of 49 rows). DFlash2 also stops extracting
the prompt rows its plan leaves out. A missing precondition is a warning with a
refusal count, never a silent fallback, and the device buffer is counted as
context in the memory breakdown (about 80 MiB at a batch of 2,048). A drafter's
rounds now appear in the MTP window trace (`ARCINT_MTP_TRACE` is the only
condition), and `LLAMA_DECODE_TIMING=1` reports a drafter's context apart from
its target's. **Still open, unchanged by that**: where the port falls behind the
reference below ~60k (-8 % at 4k and -2 % at 55k against +30 % and +15 %), and
the 0/10 acceptance at 212,992 where MTP scored 10/10 — neither attributed.

### 8.6 Levers priced below 2 % (charter B1)

Priced by a ceiling and not built (`measured-here`, 2026-10-15): the GDN
conv stage fused (vllm-xpu-kernels; ~1.1 % of the agent's decode, ~1.4 % of
the coder's); the activation quantization folded into its producers
(OpenVINO's post-op fusion; at most ~1.4 % of a round); Infernix's global
expert pool (+0.4 points of hits, ~0.5 %); the rest of the decode kernel
count (~13 % of a Flash-Next round, many small fusions, none obvious alone).

### 8.7 Interface (charters A7, C4)

Stable within 1.x (charter C4, operator, 2026-10-16): the HTTP surface, the
command-line flags and the operational switches (`docs/switches.md`, the
class a unit file may set); tuning, off-switch, red-case and diagnostic
switches may change without notice. 1.0.0 adds `/props`'s `dflash` block
(`requested`, `enabled`, `drafts`: the drafter's own draft count,
`--llama-dflash` capped by its trained block). 0.8.0 changed the surface:
the OpenVINO engine's flags were refused by name from then on, `/props` and
`/health` lost its fields (the reservation, the prefix cache, the paged-KV
block), `/props` gained `model.architecture`, `quant` named the GGUF's file
type, `kv_dtype` reported `--llama-kv` (it had read "f16" whatever the flag
said), and the 503 bodies lost `reservation` and `kv_blocks_free`.

1.9.6 changes four things a unit or a client sees: `--lane-ctx` is refused at
the start (§3.10); the request's decode line carries `rows pulled N of M steps
(K from the card)` and `/metrics` carries the three counters behind it;
`ARCINT_DFLASH_FEAT_DEV` (on, `0` the host path) and
`ARCINT_DFLASH_FEAT_DEV_CHECK` are new switches, and a line that names a
drafter's feature source prints at WARN without `-v`; `ARCINT_MTP_TRACE` is now
the single condition for a drafter's per-round record.

### 8.8 Other open items

- **The B60's run-to-run determinism** on this engine is not measured; the
  OpenVINO path's GDN state output was not bit-identical on the B60 (0.136
  nats mean between identical forwards) and was on the A770.
- **xe page faults** with compute-engine resets logged in windows where
  `test-backend-ops` ran (2026-10-03); a full `MUL_MAT`/`MUL_MAT_ID` run
  reproduced none; not attributed.
- **The direct-submission fault**: the kernel-side ring-ordering fix
  (`drm/xe` "Order ring writes before ring tail updates") on the dev host is
  the operator's decision.
- **Multimodal input**, an Anthropic Messages adapter and a local CLI: the
  non-goal is **void for 1.2.0** (`decision`, operator, 2026-10-18,
  milestone D1): vision
  input, speech to text and text to speech with enrolled-voice cloning are
  1.2.0's scope, on demand units on one card, the OpenAI `image_url` and
  `/v1/audio/*` shapes (`docs/milestone-1.2.0.md`, `docs/speech-service.md`).
  The request parser takes `image_url` parts when a multimodal projector is
  loaded and rejects every other non-text part as before. An Anthropic
  Messages adapter and a local CLI stay uncommitted. Image *output* has been
  in scope since 1.1.0 (`decision`, operator, 2026-10-18; §3.11).
- **Sampler defaults and checkpoints, decided by the operator** (2026-11-06,
  `code`): (a) the row an unset request starts from is the model card's, the
  GGUF's `general.sampling.temp`, `.top_p` and `.top_k`, for every admitted
  model. A card that names no top_k sets no limit and one that names no penalty
  asks for none; a GGUF with no such key keeps the provisional row (Llama 2 7B).
  A unit that passes no flags moves to its card. The Flash-Next and TTS units stay
  on the row they have served at, 0.7 / 0.8 / 20 with a repetition penalty of 1.05,
  by their own flags (operator, 2026-11-07). Their cards' rows are 1.0 / 0.95 / 20
  and 0.9 / 1.0 / 50, both with no penalty. Flash-Next's costs drafts (`measured-here`,
  the B60, 24 prompts, A-B-B-A): 0.0332, 0.0339 tokens a ms on the served row,
  0.0330, 0.0323 on the card's, -2.7 %. The TTS card's row is not measured. The agent, the
  coder and the writer pass their own flags and did not move, nor do their samples. (b)
  `--llama-checkpoints N` above 0 on a model that is neither hybrid nor recurrent
  is refused at start, because it could not do what it says; the default of 32
  is not a request and is logged as no checkpoints.

### 8.9 Closed in 1.9.6 (kept as record)

Each of these was open against the record before 1.9.6. Each is closed by a
measurement or a decision, and the number stays here because it is what the
decision rests on; what was wrong stays in §7.3.

- **The few-column exact default** (`GGML_OPENCL_FEWQ_EXACT`). Closed: it ships
  0, and `=0` is bit-identical to 1.9.5 at 8 and at 3 columns; the opt-in `=1`
  reads 1.02 points below in argmax agreement at 8 columns (95.10 % against
  96.12 %, bar 1.0) at mean KL 0.0162 against 0.0161 nats (`measured-here`, the
  B70, Qwen4-35B-A3B Q4_K_M, 1,367 rows).
- **The three prefill levers** (`CVT_FUSE`, `F32MM_BM` with `F32MM_GATE1`,
  `HC_NORM_ROW`). Closed: they ship on, measurement-gated, on a prefill-on/off
  arm that passed all three on both served models — 0 differing CHECK rows,
  mean KL 0.0000 nats against the all-off arm, argmax agreement 1.0000,
  byte-identical greedy answers. The proof shape that admits a prompt-side
  fusion is §7.3's third retraction.
- **The flat few-column product's default** (`MV_Q8_FLAT_MC`). Closed: it ships
  0, behind its own switch; the lane's negative row is §7.3's fourth entry, and
  a served speed row is the only thing that re-opens it.
- **The nine decode levers' modes.** Closed: they ship in the modes the proof
  arm carried, not at a uniform 1 — `TOPK_NIB`, `ROUTER_TAIL1` and
  `KQ_RED_TAIL1` at 2, the other six at 1 — and the switch-default cell pins
  exactly those values.

### 8.10 Open after 1.9.6, named by its release audit

- **`LLAMA_SAMPLER_FAST_TOPK`** is exact (the same entries and the same order
  of equal logits as the partial sort, with a device-free cell) and ships off.
  The +1.9 % / +1.85 % behind it was measured on the fork's stack, not on ours:
  the card A/B is owed, one window, greedy and a tool-call request, `=0`
  against `=1`.
- **The device-argmax lever answers one output row.** A speculative verify asks
  for K+1 rows, so it does not enter the shortcut and the full
  `n_outputs * n_vocab` copy survives inside the verify loop. Widening the
  shortcut needs a kernel and a fold change; §8.7's decode line is where the
  rows read are visible meanwhile.
- **`MV_Q8_ROWSPLIT_MC`** is off for want of a served speed row, while its
  output is token-identical to the reference kernel a column. If a served row
  for the flat product with the rowsplit form behind it ever lands, this is the
  first candidate to re-open.
- **The patch record still names defaults the tree no longer ships** (0568's
  mode values together with `FUSE_QK_NORM_ROPE` on, 0580's concat limit and
  `GDN_RS_INTEL`, 0581's rowsplit, 0582's `FEWQ_EXACT`). The tree ships the
  corrected values and `docs/switches.md` carries them; the patch record's prose
  is a text-only correction that is owed, in `contrib/llama.cpp/README.md`, so
  no patch text and no apply-check impact.
