<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/arcint-dark.svg">
    <img src="docs/logo/arcint-light.svg" alt="arcint logo: an arc over a small neural network" width="440">
  </picture>
</p>

# arcint

An inference server for Intel Arc Pro B70 and B60 (Battlemage): OpenAI-compatible endpoints for a
short list of models. The 32 GB B70 serves the 512-expert Qwen3.8-Flash-Next at its full 262,144-token
context with an expert cache in host RAM (decode 53.8 / 34.9 / 24.6 / 15.9 t/s at 4k / 65k / 131k / 261k
tokens; the needle found at 104k). The 24 GB B60 serves the dense Qwen3.8-27B and Thinking
Machines' Inkling 2 Mini (1.8.0 to 1.8.4 and again from 1.9.1; 1.9.0 refused it at load; see "Known limits"). Since 1.1.0 arcint also does text-to-image: Z-Image Turbo, Qwen-Image (lettering,
German included), FLUX.2 klein with image editing, and an ESRGAN upscaler; since 1.2.0 voice and vision:
image input to the chat endpoint, speech to text, and German text to speech that clones enrolled voices.

The Arc A770 is retired: the hardware is no longer available, so no release gate runs on it after 1.7.0.
Its numbers in this file are historical (last measured with 1.7.0); its last recorded state is
[docs/a770-reference.md](docs/a770-reference.md).

arcint runs GGUF files through libllama (llama.cpp at a pinned commit) with
ggml's OpenCL backend and a published series of Intel kernels
([contrib/llama.cpp/patches](contrib/llama.cpp/patches)): K-quant and
i-quant matrix products on the XMX units, the gated delta-net, decode and
prompt attention, quantized KV, an expert cache for mixture-of-experts models
larger than the card. Around it arcint owns the serving layer: the HTTP
surface, chat templates, tool calls and reasoning, the sampler, named lanes,
speculative decoding with the model's own MTP head, and context checkpoints
so a follow-up or an edited message resumes instead of re-reading the
conversation.

Images come from [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s
own `sd-server`, built against the same patched ggml tree, so the diffusion
transformer runs on the same Intel kernels; two patches of the series were
written for it (0057, a fused RoPE; 0058, the q8_0 GEMM on the XMX units),
two more for the 1.1.1 models (0059, the 3D convolution of Qwen-Image's
VAE; 0060, the upscaler's leaky ReLU).
It is its own package and unit, `arcint-imggen` ([contrib/sdcpp](contrib/sdcpp),
[docs/imggen.md](docs/imggen.md)).

Voice and vision (1.2.0, [docs/speech-service.md](docs/speech-service.md),
[docs/milestone-1.2.0.md](docs/milestone-1.2.0.md)) are three on-demand
units on the B60. Image input and speech synthesis run in arcint's own binary
through llama.cpp's `libmtmd`: OpenAI `image_url` parts on
`/v1/chat/completions` with a multimodal projector (`--mmproj`), and
`/v1/audio/speech` with Qwen3-TTS (`--tts`), whose voices are enrolled on the
server: the API names a voice and never takes a reference recording. Speech
to text is [whisper.cpp](https://github.com/ggml-org/whisper.cpp)'s own
server built against the same patched ggml, its own package `arcint-stt`
([contrib/whisper](contrib/whisper)).

Embeddings are served by the same binary with `--embedding`
([docs/embedding-service.md](docs/embedding-service.md)): `POST /v1/embeddings`
in the OpenAI shape and `POST /embeddings` in llama.cpp's own, the pooling
(`--pooling`) and the norm (`--embd-normalize`) properties of the context the
mode creates and a request's own `embd_normalize` a per-call override. The
route refuses what it cannot serve as asked — a `mean`- or `cls`-pooled input
longer than the micro-batch, a media part this route has no projector for —
rather than answering a vector for a different input.

For mixture-of-experts serving beyond the card's memory arcint follows the
expert engines [Strata](https://github.com/Niko1221/Strata)
and [FreeToken](https://github.com/FlashML-org/FreeToken)
([docs/campaigns/research-reference-audit.md](docs/campaigns/research-reference-audit.md)).

[DESIGN.md](DESIGN.md) is the architecture, the rules and the state of play;
[llm.txt](llm.txt) the machine-readable summary;
[docs/llama-engine.md](docs/llama-engine.md) the engine's record, mechanism by
mechanism.
[docs/concepts.md](docs/concepts.md) the concept catalogue: the engine ideas for Intel
Arc inference by mechanism, with the measured effect, the code location and what
was tried and not adopted.

**History.** Until 0.7.12 arcint also had an OpenVINO engine, on a patched
OpenVINO runtime. Its first design wrote SYCL off as broken under the xe
driver; that came from a note about runtimes older than the xe transition and
was wrong (see "Why not just use ..." below). The engine was retired in 0.8.0;
its design and record are at the tag
[`openvino-history`](https://github.com/marfrit/arcint/tree/openvino-history)
([docs/history.md](docs/history.md)).

## arcint measured the llama-bench way

The A770 rows in this section and the next are historical (card retired,
last measured with release 1.7.0); the B60 rows are current.

The numbers here are native builds on Debian trixie with Intel's compute
runtime 26.27.39122.11 (IGC 2.38.2) and Linux 7.0.14 with an out-of-tree xe
module, whose only change on the submission path against stable v7.0.14 is
upstream 9f83c94469ff ("drm/xe: Order ring writes before ring tail updates", in
mainline from v7.2): a write barrier before the ring tail is published, a
correctness fix that costs a little time if anything. The container image ships Fedora 43's runtime 26.18 and an x86-64-v3 build; with
`llama-bench` on a B70 it decodes 0.5-2 % slower than the native build
([docs/docker.md](docs/docker.md), "The GPU runtime").

llama.cpp's community GPU tables ([Vulkan](https://github.com/ggml-org/llama.cpp/discussions/10879),
[SYCL](https://github.com/ggml-org/llama.cpp/discussions/23313)) compare cards on one
file, Llama 2 7B at Q4_0: every layer on the card, 512 tokens of prefill (pp512), 128
tokens of decode (tg128), 5 repetitions. [tools/llama_scoreboard.py](tools/llama_scoreboard.py)
gives arcint the same run, and it refuses a file with another sha256.

| Card | Engine | Flash attention | pp512 t/s | tg128 t/s |
|---|---|---|---|---|
| Arc A770 16 GB (retired, 1.7.0) | **arcint's series, llama-bench** | on | **2816.12 ± 2.12** | **70.60 ± 0.03** |
| | **arcint, served** | on | **2611.39 ± 1.09** | **70.45 ± 0.03** |
| | SYCL fp16, here | on | 1457.24 ± 4.00 | 73.66 ± 0.02 |
| | SYCL fp16, here | off | 1876.79 ± 10.29 | 68.72 ± 0.02 |
| | SYCL fp32, here | on | 771.97 ± 1.75 | 73.06 ± 0.03 |
| | SYCL fp32, here | off | 859.88 ± 1.66 | 68.71 ± 0.05 |
| | Vulkan, here | on | 1123.84 ± 2.00 | 46.90 ± 0.01 |
| | Vulkan, here | off | 1089.27 ± 1.17 | 46.11 ± 0.01 |
| Arc Pro B60 24 GB | **arcint's series, llama-bench** | on | **4413.44 ± 7.98** | **81.86 ± 0.14** |
| | **arcint, served** | on | **3986.35 ± 3.09** | **80.72 ± 0.01** |
| | SYCL fp16, here | on | 933.23 ± 0.42 | 84.32 ± 0.08 |
| | SYCL fp16, here | off | 1891.17 ± 2.77 | 79.98 ± 0.13 |
| | SYCL fp32, here | on | 668.42 ± 0.11 | 84.30 ± 0.08 |
| | SYCL fp32, here | off | 572.10 ± 0.16 | 80.22 ± 0.14 |
| | Vulkan, here | on | 726.81 ± 0.38 | 68.06 ± 0.01 |
| | Vulkan, here | off | 729.87 ± 0.70 | 65.25 ± 0.01 |

The arcint rows are `measured-here` on 1.5.3 (2026-11-06, f16 KV, MTP off, the A770's GT clock pinned at 2000 MHz): llama-bench itself built on
arcint's llama.cpp series, and arcint's own server through the tool above. The rows marked "here" are `measured-here` too: stock llama-bench at the same
llama.cpp pin (3e4dfa8, no arcint patches), oneAPI 2026.1.1, Level Zero V2, the same card, host and clock. The Vulkan rows are stock llama.cpp at master 45b6604b2 on Mesa 25.0.7 (the pin within 0.5 %); the A770's Vulkan decode is below the 53 t/s reported in the Vulkan thread on another host, and its clock here was held at 2000 MHz.

The series' prefill rows are int8 DPAS on this weight type, patch 0099: a mean KL of 0.00105 nats against the CPU reference over whole chunks, 0.00043 one token a ubatch, 8 fact questions right. Against stock SYCL's best prefill (fp16 without flash attention), the series leads by 50 % on the A770 (historical) and 133 % on the B60. Against its best decode (fp16 with flash attention), it trails
by 4.2 % and 2.9 %. SYCL's legacy Level Zero adapter is a little faster at decode on the B60 (85.96 t/s, a 5.0 % gap) and slower on the A770 (58.93 t/s, historical). Other cards are in the
threads: an Arc Pro B70 under Vulkan reports 4570.29 / 112.89, and no B70 row is measured here.

**IPEX-LLM**, Intel's fork, reports higher rows in the same threads, so it was run here too (`measured-here`, the newest published wheel, 2.7.0b20260110, in a container on the same host, xe). Its prefill: 2825.67 on the B60 and 2603.55 on the A770 (historical), at a mean KL of 0.016 nats against the CPU reference, inside the answer-level bar; it led the series' 1.5.2 rows, and pricing that lead found patch 0099. Its decode, on this host: the B60 without flash attention decodes at 80.54 with right answers, while with flash attention (B60) or on the A770 at all, one-token decode came out wrong: KL 6.7 nats or infinite, wrong or gibberish answers, whatever the t/s says. Other builds and machines may differ. It also refuses the hybrid models arcint serves (`unknown model architecture`). What was learned from it: [research-concept-mining/ipex-llm](docs/campaigns/research-concept-mining/ipex-llm/README.md) (on the `qfndev` branch).

**The same run, not the same program.** arcint serves the rows through its own path (HTTP,
slot, sampler), which is what a client gets. A warm-up prefill and generation go uncounted.
Each prefill is a new prompt of 512 random token ids and a run the prompt cache helped is
refused. Each generation starts from one token and runs 128 tokens greedy with `ignore_eos`.
The rates come from the engine's `/metrics` counters around each request, so HTTP time is not
in them, and a request that stopped short is refused. The context is 4,096 tokens where llama-bench
uses prompt + generation, 640 here; arcint's row is the same at both (1952.47 / 63.59 and 1954.62 / 63.57, before patch 0097).
Serving costs a flat 14-17 ms a request against llama-bench on the same series (at 512, 1,024 and 4,096 tokens, both files below), and decode nothing.

    python3 tools/llama_scoreboard.py --arcint /usr/bin/arcint \
        --model llama-2-7b.Q4_0.gguf --card "Arc Pro B60=24 GB=GPU.0"

**What moved the rows.** Two patches. Dense Q4_0 is a type none of the served models use, and it ran on upstream's float kernels:
patch 0096 puts it on the Intel integer-dot matvec and the XMX GEMM. Decode attention then cost more than the dense product it replaces at
small depth: one sub-group walked 128 keys a split at any depth, and patch 0097 makes the split follow the KV's length.

| Card | pp512 start -> 0096 | tg128 start -> 0096 -> 0097 |
|---|---|---|
| Arc A770 (retired, 1.7.0) | 362.73 -> 1956.15 (5.4x) | 39.48 -> 63.56 -> 70.22 (+78 %) |
| Arc Pro B60 | 425.57 -> 2332.94 (5.5x) | 76.24 -> 75.77 -> 80.70 (+6 %) |

0097 reaches served models too: the production KV (q8_0:q4_0) on Llama 2 goes 54.89 -> 66.06 on the A770 (historical) and 68.63 -> 78.87 on the B60, and the coder's numbers are under "Numbers by release".
The answers held: on both cards the mean KL against a CPU reference over 16 x 512 tokens is 0.00043 nats with each patch on and off, and all 8 fact questions come back right in every arm.

**The coder's own file on the A770** (historical, the card is retired; `measured-here`, llama-bench shape, f16 KV, MTP off, 3 repetitions, before 0097; flash attention on, off in brackets):

| Engine | pp512 t/s | tg128 t/s |
|---|---|---|
| arcint, served | 1144.74 ± 5.84 | 54.25 ± 0.01 |
| llama-bench on arcint's OpenCL series | 1461.22 ± 4.77 (1433.00) | 54.65 ± 0.02 (58.98) |
| stock SYCL fp32 | 696.06 ± 3.74 (692.11) | 55.30 ± 0.02 (57.42) |
| stock SYCL fp16 | 493.41 ± 1.36 (492.50) | 54.70 ± 0.06 (57.40) |

The series prefills this file at 2.1x stock SYCL. With 0097 the series under llama-bench decodes it at 58.65 with flash attention. The served row's prefill includes the context checkpoint that lets a
follow-up resume instead of re-reading: 66-76 ms each, one or two a prompt, on hybrid models only, flat in the prompt's length (445 ms at 512 tokens with it, 369 without; 3,129 and 2,992 at 4,096). So
512 tokens overstate it: at 41k the served coder prefills at 784 t/s. Which SYCL build is faster also depends on the file.

**Other files on the B60** (`--any-model`, `measured-here`, f16 KV, MTP off):

| File | arcint, served | stock SYCL fp16, flash attention | stock SYCL fp16, without |
|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 2331.85 ± 29.54 / 84.94 ± 0.16 | 1334.12 ± 3.59 / 83.41 ± 0.12 | 1330.41 ± 5.50 / 83.40 ± 0.10 |
| Qwen3.8-27B Q4_K_M | 843.70 ± 5.02 / 19.90 ± 0.04 | 613.93 ± 0.11 / 20.82 ± 0.01 | 638.73 ± 0.35 / 20.83 ± 0.01 |

Each row is the same file on the same card (3 repetitions). arcint leads the 35B on both numbers and the 27B on prefill, and trails the 27B's decode by 4.4 %. The services run faster than this on decode:
MTP is off here, and on 1.5.1 the agent decodes 48.4 t/s with it (CHANGELOG).

## Loop guard for small models

Small and mixture-of-experts coder models sometimes think themselves into a
loop: the same line, or the same check with one number changed, comes back
inside the think block until the token cap, and the turn ends without an
answer. 1.2.3 adds a loop guard, **off by default** (`--loop-guard
off|detect|nudge|slap|ladder`, the request field `loop_guard`; `/props`
reports it under `sampler_defaults.loop_guard`). 1.2.4 adds the door rung,
`door` and `ladder-nodoor` with it.

**The ladder.** The detector reads only the reasoning, one line at a time (a
line ends at a newline; it is stripped, and only lines longer than 20
characters count). Over the newest 200 such lines (`--loop-guard-window`) it
keeps the share of lines that repeat an earlier one, either word for word or
nearly: a character-3-gram Jaccard of at least 0.8 against one of the last 400
distinct lines (`--loop-guard-match near`, the default; `exact` counts
identical lines only). At a share of 0.8 (`--loop-guard-threshold`) the loop is
detected, once per crossing, with hysteresis at 0.7. Then, rung by rung:
- **nudge**: one fixed sentence ("I am repeating myself. I will decide now
  and write the final answer.") goes into the reasoning as if the model had
  written it, once;
- **slap**: if 40 more counted lines (`--loop-guard-grace`) still loop, the
  think block's closer is forced as the next token, by its token id, and the
  model answers;
- **abort**: if the answer itself loops after a slap, the turn ends with
  `finish_reason` `loop`.

The request field switches the guard for that request even where the
operator left the flag off, as `think_eog_mask` and `tool_grammar` do, so a
client can opt in. The nudge's tokens count as generated ones, so a presence
or repetition penalty treats them as the model's own words for the rest of
the turn. With speculative decoding a forced token ends the verify walk at
its position and the drafts behind it are dropped. The response carries a `loop_guard`
object (detections, nudges, slaps, aborts) when the ladder moved, and the
decode line in the log counts the same.

**The door rung (1.2.4).** Before the nudge, a model that has decided
but cannot stop can close the block itself. At detection the sampler masks the
vocabulary's multi-newline tokens: every id whose decoded piece consists only
of newline characters and has two or more of them, while the think block is
open; the single-newline token stays legal. Nothing is injected and no token
is forced: the model draws normally and closes by its own draw, or the ladder
goes on. The order is detect → door → nudge → slap → abort: the door opens
at detection, stays open through the nudge and the slap, and is gone when the
block closes. `--loop-guard door` is the mask alone (never nudge or slap),
`ladder` includes the door, `ladder-nodoor` is 1.2.3's ladder exactly (the
nudge at detection, no mask), so one binary can compare both;
`--loop-guard-door-grace` (default 20) is the counted lines after detection
before the nudge, and `/props` reports it. Once the door is open the ladder
decides at two budget points, the door grace (the nudge) and the grace after
it (the slap), counted in lines rather than in repeat share. A share still at
or above the low mark (the threshold minus 0.1) at a point nudges, then slaps;
a share below the low mark means the model recovered, and the door lifts its
masks instead (latched, with no nudge or slap), so a recovered turn keeps its
reasoning. After a lift a renewed loop follows `ladder-nodoor`'s rule. A
budget point reached by 64-token stretches, with no counted line, judges
recovery on a token repeat share: the share of 8-token grams in the stretch
that occurred earlier within the last 2,048 generated ids, recovered when it
is below the low mark. A `door`-mode mask that never gets a close lifts itself
after the door and slap graces so the turn goes on as with the switch off.
After a turn in which the door opened, the answer is watched too, so a looping
answer ends the turn on `loop` from a clean detector window at the block's
close, and restating a line or two of the reasoning once stays normal. While
the door is open and the block is open, the turn-ending ids are also masked
(never the closer, and not under `ignore_eos`), so the model cannot end the
turn inside the open block, and `door_eog_masked` counts the draws that
removed one. The response's `loop_guard` object
counts `self_closes` (the block closed by the model's own draw while the mask
was open, not by a slap) and `door_masked` (draws at which the mask was active
and a masked token sat in the row's candidate set).

**The door on the card** (`measured-here`, October 2026, the coder at its
model card's thinking settings, seed 1, 64k-token cap). On the 9 tasks that
had hit the cap in the screening, with the door in the ladder all 7 looping
runs ended fully correct; all 7 closed by the model's own draw, 5 by the door
alone within seconds of opening and 2 after the nudge, and no forced token was
needed in the whole round. The same set without the door needed the slap 4
times.

**How it was tested** (`measured-here`, October 2026). The coder (Qwen3.6-27B-A3B,
then on the A770, now retired) was given 30 competitive-programming tasks published after its
training cutoff, AtCoder Beginner Contest 475 to 480, problems A to E. Each
answer was compiled and judged in a sandbox without network against an
independent reference solution plus brute-force and generated tests. The
coder ran at its model card's thinking settings with a 64k-token cap. First a
screening without the guard, then the guard on the tasks that hit the cap,
then the guard on the tasks that did not (the false-positive run). The line
rule was chosen offline beforehand, over 42 recorded reasoning texts: exact
matching missed a loop that counts upward in words, and masking the numbers
instead put a clean enumeration over the threshold, so near matching it is.

- **Screening:** 19 tasks fully correct, 2 answered partly wrong, 9 ended at
  the cap without an answer: 8 of them in a loop, 1 in long but genuine
  thinking. Loops hit easy tasks as well as hard ones.
- **The guard on the 9 cap runs:** all 9 end fully correct. 4 loops closed
  after the nudge alone, 4 needed the slap, and 1 task did not loop on that
  run.
- **The false-positive run:** all 21 other tasks, 19 fully correct. One wrong
  answer had no guard event (the coder varies from run to run; it was correct
  in the screening). Two of these tasks looped this time, and the guard caught
  both: the nudge fixed one; on the other the answer after the slap looped as
  well (its code comments re-checked one contradiction again and again), and
  the abort ended the turn without a program, where the screening, without
  the guard, had answered partly wrong. An earlier build triggered twice on
  code drafts written out several times (short indented lines passed the
  length bar unstripped); stripping the lines first fixed both.

**What it does not heal.** The guard ends loops; it does not make a wrong
algorithm right. An answer given after a full reasoning is set by that
reasoning: re-sampling only the answers of the two partly wrong tasks (ten
seeds in each of three sampling rows) gave one of them right 30 of 30 times,
its reasoning was right and the screening's miss was bad luck in the answer,
and the other wrong 30 of 30 times in the same way, because the algorithm in
its reasoning was wrong. Of the two kinds of loop, "done but cannot stop" (the model has decided
and keeps confirming it) and "stuck" (one sub-question asked again and
again), the stuck kind gets an answer only because the close is forced, and
not always: when the answer loops too, the abort ends it cleanly with
`finish_reason` `loop`, but it does not produce a program. And
it is a small-model tool: the dense Qwen3.8-27B agent did not loop on any of
the 11 tasks the coder failed, and answered all 11 correctly.

One observation from the probes: in a done-but-cannot-stop loop the model
would close the think block with near certainty after a single newline, but
keeps choosing a double newline instead, and the loop goes on; in a stuck loop
it never comes close to closing. Prior art: vLLM's ThinkingLoopBreaker
(token-cycle detection, then the reasoning end forced) is an open pull
request; llama.cpp's issue for a line-based detector went stale.

## Models

| service | model | served file | card | context |
|---|---|---|---|---|
| agent | Qwen3.8-27B (`qwen35`, dense, 64 layers, MTP layer) | Q4_K_M GGUF | Arc Pro B60 | 245,760 tokens, q8_0:q4_0 KV, MTP 5 |
| coder (historical) | Qwen3.6-27B-A3B-Coder (`qwen35moe`, 184 experts, MTP layer) | a searched per-layer quant mix (14.6 GB) | Arc A770, retired; last run with 1.7.0 | 98,304 tokens, q8_0:q4_0 KV, MTP 4 |
| Flash-Next | Qwen3.8-Flash-Next (`qwen4exp`, 125B-A6B, 512 experts, n-gram table) | ISTA-DASLab's IQ3_S GGUF since 2026-10-20 (IQ3_XXS and IQ2_XS as the faster options) through an expert cache: the hot experts in VRAM, the rest in host RAM, read over the link or computed on the CPU; its MTP layer from the checkpoint | Arc Pro B70 + host RAM (the B60 at 131,072 tokens before 1.8.x) | 262,144 tokens, q8_0 KV, MTP 3 |
| Inkling | Inkling 2 Mini (26.4B total / 3.4B active MoE); 1.8.0 to 1.8.4 and from 1.9.1 (1.9.0 refused it at load) | IQ4_NL GGUF from ggml-org's conversion | Arc Pro B60 and B70 (the 1.8.0 rows; the later switches' served rows are on the B60, their op twins on both cards) | see "Inkling 2 Mini" below |
| writer | Cydonia 24B v4.3 (Mistral Small 3.2, `llama`) | imatrix Q4_K_M | Arc Pro B60, on demand | 98,304 tokens, q8_0 KV |
| images | Z-Image Turbo (6B DiT) with the Qwen3-4B-Instruct-2507 encoder and the FLUX autoencoder | Q8_0 GGUFs, `ae.safetensors` | Arc Pro B60, on demand | 1024x1024, 8 steps |
| images, lettering | Qwen-Image (20B MMDiT) with the Qwen2.5-VL-7B encoder and the Wan VAE | Q4_K_M GGUFs | Arc Pro B60, on demand | 1024x1024, 20 steps |
| images, editing | FLUX.2 klein 4B with the Qwen3-4B encoder and its own VAE; ESRGAN 4x on every image unit | Q8_0 GGUFs | Arc Pro B60, on demand | 1024x1024, 4 steps; `/v1/images/edits` |
| vision | Qwen2.5-VL-7B-Instruct (`qwen2vl`) with its vision projector | Q4_K_M GGUF + Q8_0 mmproj | Arc Pro B60, on demand | 32,768 tokens, q8_0:q4_0 KV; `image_url` data URIs |
| speech out | Qwen3-TTS-12Hz-1.7B-Base (`qwen3tts`) with its audio-generation projector (speaker encoder, code predictor, acoustic decoder) | Q8_0 GGUF + Q8_0 mmproj with the code head and embedding at f16 | backbone on the Arc Pro B60, the projector on the CPU; on demand | German; enrolled voices only |
| speech in | Whisper large-v3-turbo (whisper.cpp) | whisper.cpp's `.bin` | Arc Pro B60, on demand | German first; `/v1/audio/transcriptions` |

The engine admits these architectures (`qwen35`, `qwen35moe`, `qwen4exp`,
`llama` at the Mistral Small 24B and Llama 2 7B geometries, `qwen2vl` for vision, `gemma4` at
the E4B geometry, `granite` at the 8B geometry, `dory` at the 1.0-4B geometry, `inkling2_loop` at the Inkling 2
Mini geometry (24 physical blocks x 2304, 24/8 heads; 1.9.0 refused `inkling2` and `inkling2_loop` at load, 1.9.1 admits them again), and under `--tts`
`qwen3tts`). Since 1.8.1 it admits a model in three tiers (DESIGN §2, `src/core/admission.cpp`):
**optimized for** (Inkling 2 Mini, the Qwen3.8 27B agent, Qwen3.8-Flash-Next), **verified** (the Qwen3.6 coder,
Dory1.0-4B, Llama 2 7B, Qwen3-TTS under `--tts`, Qwen2.5-VL-7B) and **runs**: anything else libllama loads that
passes the spill guard, Gemma 4 E4B, Granite 4.2 8B and Mistral Small 3.2 24B (the writer) included. A "runs"
model starts with a warning counting its downgrades; it gets no token mode and no renderer material,
`--tool-grammar` is refused, and without a chat template its chat routes answer 400. Before 1.8.1 a model outside
the table was refused at load, and Gemma, Granite and Mistral Small had the full surface. Gemma 4 E4B and Granite 4.2 8B
were admitted 2026-11-06 from their files' metadata and templates (`code`); Dory1.0-4B (a looped
nGPT, with `--llama-dory-loops` and `--llama-dory-kv`; since then also the opt-in
`--llama-dory-max-loops`, a loop count per request) on 2026-11-07; Inkling 2 Mini on 2026-11-22,
served on the B60 (DESIGN §2).
Flash-Next's other files are on-demand options on the same endpoint: IQ2_XS,
faster and less exact, and UD-Q3_K_XL, inside the KL bar once the host has
the RAM for its bank (DESIGN §7.2).

## Inkling 2 Mini (1.8.0)

**arcint 1.9.1 serves Inkling 2 again** (1.9.0 refused it at load; 1.9.1's known items are in "Known limits").
This section describes the 1.8.x series, where it was measured; the 1.9.1 rows are in the CHANGELOG.

Thinking Machines' Inkling 2 Mini is a
mixture-of-experts model with 26.4B parameters in total and 3.4B active per
token. Its core is 12 blocks run three times, attention carries a
relative-position bias, and the context is 1M tokens. arcint serves the GGUF
from ggml-org's conversion; IQ4_NL weights are used here. It runs on the Arc
Pro B60 and B70 with flash attention that carries the model's relative bias and
sinks inside the OpenCL kernels.

`measured-here`, one Arc Pro B60 at a 165 W power cap (the B70 row: one Arc Pro B70 at 220 W), IQ4_NL weights,
llama-bench, two repetitions. pp512 is a prompt of 512 tokens, tg128 is 128
generated tokens, measured at a context depth of 0, 4,096 and 32,768 tokens.

| Engine | pp512 t/s at depth 0 / 4,096 / 32,768 | tg128 t/s at depth 0 / 4,096 / 32,768 |
|---|---|---|
| arcint 1.8.0 (OpenCL), flash attention on, B60 | 429.1 / 397.4 / 337.5 | 36.6 / 33.7 / 29.9 |
| arcint 1.8.0 (OpenCL), flash attention on, B70 (220 W cap) | 671.9 / 640.6 / 561.4 | 45.3 / 41.6 / 39.0 |
| arcint at first light (the port and the flash-attention bias, before the speed work) | 183.9 / 177.5 / 164.1 | 24.0 / 22.6 / 20.8 |
| mainline llama.cpp, Vulkan backend, same tool and card | 33.3 / 32.3 / 30.1 | 8.3 / 10.1 / 10.2 |

The llama-bench rows run with window-sized sliding-window caches (llama-bench sets
`swa_full = false`); the 1.8.0 server keeps the full-size cache, which lets the sliding-window
layers attend over every cached key, so its decode at depth is lower: after a 15,790-token
prompt on the B60, 20.5 t/s with q8_0 KV and 24.3 with f16 (`measured-here`), against the
bench's 30.4 / 31.9 at 16,384. Since 1.8.1, `--llama-swa-window` gives the server the window-sized cache, with
checkpoints for prefix reuse: after the same 15,790-token prompt on the B60 (q8_0 KV) decode is 30.5 t/s instead of
20.6, and 262,144 cells fit on the one card (needles at 120k and 250k found).

### What 1.8.1 adds for Inkling 2 Mini

On by default (`measured-here`, B60 at 165 W, IQ4_NL): the decode's Q8_0 expert products on the int8 dot, split-K
for one-column matvecs of few rows, and the three norm clips as one op (0156-0158; tg +6.4 % at depth 0, 36.59 ->
38.93 t/s, +5.8 % at 4,096); the sigmoid router as one launch (0159); the prefill's Q8_0 experts on the int8 DPAS
tile (0167-0169; pp4096 at ub 512 410.6 -> 522.4 t/s) and the depth mix's small F32 products on their own kernels
(0170-0180; 522.5 -> 628.2).

Opt-in, environment switches of the OpenCL backend, prompt batches only (decode is unchanged), Inkling only, measured
on the B60 (llama-bench pp4096, each row on top of the previous where stated):

| switch | what | measured |
|---|---|---|
| `GGML_OPENCL_KQ_MM_ID_I8=1` | the int8 DPAS expert tile for the IQ4_NL experts | ub 512 628.2 -> 676.6 |
| `GGML_OPENCL_KQ_MM_ID_I8_WIDE=1` | that tile (and the Q8_0 prompt tile) at a 512-column band | ub 1024 712.1 -> 765.7 (I8 on) |
| `GGML_OPENCL_CPY_TRANSPOSE=1` | the bias table's and the depth-mix stacks' transposing copies as a tiled transpose | ub 1024 763.6 -> 816.1; q8_0 KV 763.5 -> 816.3 |
| `GGML_OPENCL_FA_PORT` | the prompt attention as one kernel after trellis-serve's `fa::Kern` (f16 or q8_0 K/V read in place) | q8_0 KV, ub 1024: 817.2 -> 945.8 |
| `GGML_OPENCL_DEPTH_MIX` | the depth mix as one op | q8_0 KV, ub 1024: 816.4 -> 979.2 |
| `FA_PORT` and `DEPTH_MIX` together | the two savings add | q8_0 KV, ub 1024: 816.6 -> **1,171.4**; f16 KV 815.9 -> 1,215.7 |

They keep the answers: KL against the CPU reference within about 0.0001 nats of the arm without them (0.00011 at most, both switches: 0.002571 against 0.002464; inside the one-ulp noise arms), the paired FA-port
measure at q8_0 inside one-ulp noise (0.002083 against 0.002069 nats), the task battery 8/8 with the depth mix on and
off. Served once at an Inkling unit's own flags (262,144 cells, `--llama-swa-window`, q8_0 KV, ub 1,024, the
400a7dd1 fixture, I8 + WIDE + CPY_TRANSPOSE on): prefill 764.3 t/s without the two, 908.0 with the depth mix, 874.5
with the port, 1,067.5 with both; decode 35.3-35.4 in every arm; the answer right. Recommended on Xe2 cards for
Inkling (tested on the B60, not on the B70; other Xe2 cards untested): all five. With the code defaults that
landed after 1.8.4 (in effect from 1.9.1; 1.9.0 refused Inkling 2), with nothing set, Inkling 2 Mini runs `GGML_OPENCL_FA_PORT`, `GGML_OPENCL_FA_PORT_SPLIT` and `GGML_OPENCL_DEPTH_MIX` on,
`GGML_OPENCL_LOOP_CONTROL` at `f32`, and the sliding-window layers on the window-sized cache of `--llama-swa-window`
(`--no-llama-swa-window` keeps the full-size cache); `0` or `off` turns a switch off. The other three stay opt-in.
`GGML_OPENCL_FUSE_CONV_ADD` unset reads `tail` for every model the backend loads (below). Serve Inkling fully offloaded (see "Known limits").

Two more switches for Inkling on Xe2 landed after 1.8.4, opt-in (`docs/switches.md` has both
rows). `GGML_OPENCL_KQ_MM_ID_I8_2D=1` runs a prompt batch's expert products on the 2D-block int8 GEMM: on the B60
uncapped (the default limit, 200 W), prefill at 32k 1,048 -> 1,098 t/s (+4.6 %, two pairs), decode level, KL against the CPU reference the same
on and off; a two-lane check is owed before it can become a default. `GGML_OPENCL_FUSE_CONV_ADD` (unset reads
`tail`, since 0288) adds the short convolution's residual, the scale behind it and, where the layer adds the result to
its stream right after, that add in the conv kernel's store: the fused form is bit-equal to the chain it replaces in
the card's twin cases, KL the same on and off; `1` keeps the residual add alone and `0` or `off` turns the fusion off.

At q8_0 or q4_0 K/V on OpenCL, 1.8.1 and 1.8.2 kept no context checkpoints for Inkling (a restore did not write the
sliding-window cells back): a follow-up that changed earlier text re-read its prompt (about 1,067 t/s at the unit's
settings). Patch 0209 writes them, and a build whose llama.cpp tree carries it keeps checkpoints at every K/V type; a
build against a tree without 0209 keeps the refusal and says so at load.

The B70 gives the same answers (mean KL against the CPU reference identical to the B60's, the
acceptance task 10/10 at effort low) and is 57-66 % faster on the prompt, 23-30 % on generation,
which fits Inkling's decode being bound by the number of small kernel launches more than by
memory bandwidth (an inference).

Against Vulkan on the B60, arcint is 11-13x faster on the prompt and
2.9-4.4x on generation. The speed work after first light: small copy kernels
for the model's tiny concatenations (0147), the depth mix as one stack (0148),
the strided sigmoid (0149) that keeps the expert activation on the card
instead of one CPU round trip per expert layer, and the expert activation as one
fused op (0150). With q8_0 KV the needle is found at 64,000 and 120,000 tokens
(the B70 at 131,072 cells); the mean KL against the CPU reference at 32,768
tokens is 0.006.

Answers: the acceptance task (a Lua CSV parser to RFC 4180, scored by
executing the candidate code) passes 10/10 at reasoning effort low and at
medium; the capital of France comes back as Paris; tool calls work. The
model's reasoning depth is set with `reasoning_effort`; its chat template
ignores `enable_thinking`.

### Tool calls under `--tool-grammar` (1.8.3)

`--tool-grammar` (or the request field `tool_grammar`) constrains Inkling 2 Mini's call form; 1.8.0-1.8.2 refused it
for this model. The grammar follows mainline llama.cpp's `common/parsers/inkling.cpp` (commit 690b87d8): it is lazy,
triggered by the assistant header followed by a character other than `<` (mainline's `<\|message_model\|>([^<])`;
arcint skips whitespace first, `<\|message_model\|>\s*([^<\s])`, since the parser trims it from the name), so a
thinking or text block is not a call; from the tool name on, the block is one of the request's tools,
`{"name":<that name>,"args":<a JSON object>}` and `<|end_message|>`, with more calls after it when
`parallel_tool_calls` allows. It is stricter than mainline: a JSON string admits no raw control byte (0x00-0x1F;
`\t`, `\n` and the other escapes are legal) and no lone surrogate escape, where mainline's string rule admits a raw
TAB, which is the failure behind this change (a correctly framed bash call whose heredoc held tab-indented C,
returned as raw content, twice on a served unit, `measured-here`); and `args` must be an object. The arguments are
not checked against the tools' schemas, as in mainline. The grammar stays dormant while the model thinks: arcint
hands it no token while the thinking block is open, so a call the model spells while thinking cannot trigger it,
with `--think-eog-mask` on or off. That is the operator's constraint: on the coder `--think-eog-mask` stays off,
because the mask together with a dormant grammar inside the think block gave endless turns there. A prompt whose
last tokens are the header (an Inkling 1 template) is refused for the grammar, before the prefill, since the
think-block tracker would not see that header. The model's end-of-generation token `<|content_model_end_sampling|>`
is the GGUF's eos and eot id (ggml-org's IQ4_NL file), so a completed call can end the turn. A block the parser
rejects is still returned as raw content, and the log line names the reason and the failing byte, without the
model's text: `tools: <|message_model|> block rejected: JSON parse error: ... (at byte N of the block); returned as
raw content`. On the card (B60, served, `measured-here`): the tab heredoc, the call-syntax reasoning with the
thinking mask off and on, two calls in one turn and the forced reject with its reason line all pass, and decode with
the grammar on equals off.

Known limits: the grammar is dormant in the **first** thinking block of a turn only. A later thinking block (after a
text block, or right after the first) reaches the trigger, so a call the model spells there starts the grammar
inside the reasoning (mainline feeds every block). This is counted rather than changed: such a trigger logs one line
(`the tool-call grammar triggered after a later thinking block opened in this turn`) and adds `grammar after a later
think block 1` to the request's decode line. While no call has started, the trigger searches everything the turn has
written outside its first thinking block on every token (libllama's lazy grammar; mainline the same): a device-free
timing of that loop (`tools/inkling_trigger_cost.cpp`, `measured-here` on the recipe host's CPU, g++ -O3) gives 67 us a token after 2,000 tokens of answer and 530 us
after 16,000, against about 30 ms a token of decode.

## Numbers by release

The A770 and coder figures below are historical (card retired, last measured with 1.7.0 or earlier); the B60 figures were measured on the B60.

Patch 0097 against the deployed build (2026-11-05, `measured-here`, one window): the coder (A770, historical) on its deployed flags, MTP on, 12 answers a run, 74.65 -> 82.78 t/s (+10.9 %), a verify step
26.2 -> 24.1 ms, draft acceptance 72.9 -> 71.9 %; the release A/B's decode 53.70 / 51.50 / 47.40 -> 58.70 / 59.65 / 55.90; the task at 10/10 three times. The agent is equal, 47.71 -> 47.76 t/s, because its verify rows take another
kernel; the needle right at 254,970 tokens in 725 s, peak 24,190 of 24,480 MiB; prefill, the writer and the vision service unchanged, with the same answers. Flash-Next's A/B is red on its variance rule, accepted (operator, 2026-11-05): 32.97 -> 33.33 t/s with a spread of 10.8 % against 5.5 %: its answers
differ in every run, and draft acceptance moved between 64 and 74 % with them.

The night ladder of 2026-11-05 (`measured-here`, the build 31e021e4, 1.5.0 + patches 0095 and 0096 +
the reasoning-effort rework, alternated with 1.5.0's binary in one window): the agent's prefill +1.6 % at
55k (707.2 t/s) and +1.1 % at 138k (500.0), same answers; the needle right at 254,970 tokens in 725 s, peak 24,133
of 24,480 MiB; Flash-Next passes at 537.7 t/s prefill and 32.67 t/s decode; the coder (A770, historical) 783.9 t/s at 41k (+0.8 %) and the
task at 10/10 three times; the writer's decode +4.9 %, the vision service's +7.4 %.

One cell of that ladder is red and accepted (operator, 2026-11-05): the coder's `decode-b`, 53.75 -> 51.50 t/s. Patch
0095 computes the KV rotations as a Walsh-Hadamard transform, which moves their rounding. That answer's text moved with
it and drew fewer accepted drafts (39.2 -> 33.7 %) while its verify step got faster (34.7 -> 32.5 ms); `decode-a` and
`decode-c` gained 2.3 and 2.6 %. Over 12 answers a run, two rounds an arm, with the patch off and on: the coder 72.0 -> 74.9 t/s
(+4.0 %), acceptance 72.30 -> 72.35 %; the agent 46.3 -> 47.5 t/s (+2.7 %), acceptance 47.1 -> 46.7 %. KL
against a CPU reference stays inside the answer-level bar: 0.0049 -> 0.0041 nats in prefill, 0.00686 -> 0.00687 in decode.

1.2.2 and 1.2.3 (2026-10-23/24, `measured-here`, the pre-tag packages): coder,
agent and Flash-Next equal to the previous release in the same-window A/B with
the new switches off; the acceptance task 5/5 at 10/10 greedy on the coder and
the agent, and the coder with its 1.2.3 flags (loop guard, non-thinking row)
30/30 at 10/10 at temperature 0.7.

1.2.1 (2026-10-20, `measured-here`, the pre-tag package, the B60): Flash-Next
IQ3_XXS decodes 38.1 t/s on six answers (1.2.0: 33.9), prefill 622 t/s at
20k, KL 0.217 against Q8_0, the answers right; the other services as below.

1.2.0's release check (2026-10-19, `measured-here`, the pre-tag packages,
`docs/milestone-1.2.0.md` §9.11): the agent and the coder alternated with
1.1.1's binary are equal to it (709.4 / 498.9 t/s at 55k / 138k on the B60;
51.1 / 47.6 / 44.1 t/s decode and 725 t/s at 41k on the A770, historical), with the same
answers byte for byte and the task at 10/10 and 9/10. The new services on the
B60: vision 9/9 on the content check; speech out at 1.12× real time (182.96
s of audio in 163.84 s) with a round-trip word error rate of 0.026 on 46
German sentences; speech in at a word error rate of 0.055 on 12 FLEURS
German clips, equal to the CPU.

1.1.0's pre-tag check (2026-10-18): the release package with each unit's
flags, alternated with 1.0.0's binary in one window (two runs each,
Flash-Next three), the model on the NVMe, `measured-here` on the named card;
the IQ2_XS row is 0.8.0's. "task" is the acceptance task: a
Lua CSV parser to RFC 4180, ten named cases, the candidate code executed, one
point per case, at temperature 0.

| service | card | prefill | decode | answers |
|---|---|---|---|---|
| agent | B60 | 708.7 t/s at 54,895 tokens, 498.5 at 138,028 | not in this check (38.9 / 25.6 / 16.6 / 13.5 t/s at 4k / 55k / 130k / 200k, 2026-10-16, the DFlash2 campaign's MTP 5 arm at 212,992 ctx) | the needle at 138k; task 10/10 |
| coder | A770 (retired, historical) | 724.3 t/s at 40,841 tokens | 51.1 / 47.5 / 44.0 t/s on three 300-token answers | the needle; task 9/10 |
| Flash-Next, IQ3_XXS | B60 + 28.7 GiB host bank | 617.2 t/s at 20,045 tokens (asked right after the capital) | 35.2-35.4 t/s | the needle |
| images, Z-Image Turbo | B60 | | 1024x1024, 8 steps: 2.14 s a step, the VAE 6.12 s, ~23.4 s a request (1.1.1-1 package, 2026-10-23); was 6.3 s / ~23.5 s on 2026-10-18; 512x512: 0.48 s a step | the image gate against a CPU reference: 42.6 dB |
| Flash-Next, IQ2_XS option | B60 + 20.3 GiB host bank | 665.6 t/s, the same protocol | 42.3 t/s | the needle |

Every speed is equal to 1.0.0's in the same window or faster (the release
gate, `tests/acceptance/ab.py`): the agent's and Flash-Next's prefill gained
1-4 % from patch 0058, which runs their MTP heads' Q8_0 weights on the XMX
units in the prompt pass. sd.cpp's own Vulkan backend on the same card takes
7.64 s a 1024² step; the dev host drifts by up to 0.3 % on prefill and
1 % on decode over a day, so numbers from different windows differ by that
much.

Strata's own engine (its SYCL port) on the same B60: 620 t/s at the 20k
needle and 37.8 t/s decode on its own request, where arcint decodes
43.8-44.0 (`measured-here`, 2026-10-14/15).

Quality: KL against a Q8_0 or CPU reference, 16 x 512 tokens. The agent's
q8_0:q4_0 KV 0.0057 nats; the coder's searched quant (A770, historical) 0.0237, inside the
answer-level bar against its Q4_K_M; Flash-Next IQ3_XXS 0.218 nats, top-1
89.7 % (IQ2_XS 0.294, 87.1 %), an accepted shortfall (UD-Q3_K_XL: 0.100, 93.3 %).

## Building

C++20, CMake >= 3.20, no network at build time (`third_party/` holds
cpp-httplib, nlohmann/json and minja).

The device-free build serves the HTTP surface from a stub and is what the
unit tests run against:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure -L unit
    ./build/arcint --stub --port 8090 -v

A serving build needs a llama.cpp tree at the pinned commit (`74e7f44`) with
`contrib/llama.cpp/patches` applied, and the OpenCL headers and ICD loader:

    <arcint>/contrib/llama.cpp/apply-series.sh <llama.cpp>
    cmake -S . -B build-ll -DARCINT_LLAMA=ON -DARCINT_LLAMA_DIR=<llama.cpp> \
          -DCMAKE_BUILD_TYPE=Release -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF \
          -DARCINT_GIT_SHA=$(git rev-parse --short=12 HEAD)
    cmake --build build-ll -j"$(nproc)"

Pass `-DARCINT_GIT_SHA` whenever the tree has no `.git`; without it
`--version` and `/props` report `unknown`. `-DARCINT_WERROR=ON` is the
warning-clean build CI uses. [DEVELOPMENT.md](DEVELOPMENT.md) has the test
ladder.

A build that should serve TLS adds `-DARCINT_TLS=ON` (it finds and links
OpenSSL) and takes `--tls-cert`/`--tls-key`. The default build refuses those
flags and links no OpenSSL, so the Debian package's dependencies do not
change.

**The GPU runtime on a fresh host.** Debian trixie ships no Intel compute
runtime in any component; install Intel's release `.deb`s from
[intel/compute-runtime](https://github.com/intel/compute-runtime/releases)
with the IGC and gmmlib versions its release notes name, plus `ocl-icd`.
Every number here was measured on compute-runtime 26.27.39122.11 with IGC
2.38.2, under the xe kernel driver.

**Packaging.** `contrib/packaging/arcint/build-deb.sh` builds the Debian
package from the release tarball and the llama.cpp pin, with ggml-cpu built
native (and checked for AVX2); `contrib/packaging/arcint-imggen/build-deb.sh`
builds the image service's package (`arcint-sd-server`, `arcint-sd-cli`)
from the same tarball, the pin and stable-diffusion.cpp's tarball at
`f0aac52`. **Containers:** `docker/Dockerfile.arcint`
and `.github/workflows/build-toolbox.yml`; see [docs/docker.md](docs/docker.md).

## Running

    arcint --engine llama --gguf Qwen3.8-27B-Q4_K_M.gguf --device GPU.0 \
        --host 0.0.0.0 --port 8087 --served-model-name qwen3.8-agent \
        --n-ctx 245760 --llama-kv q8_0:q4_0 --llama-mtp 5 --queue-timeout 30

`--device GPU.N` is the N-th GPU in OpenCL's enumeration, or a substring of
the device name. The units in [contrib/systemd](contrib/systemd) carry each
service's production flags, Flash-Next's expert cache included
([docs/llama-engine.md](docs/llama-engine.md), "Flash-Next").

- A prompt longer than the context is refused with HTTP 400 and the
  numbers; arcint never truncates or shifts a conversation (DESIGN §3.8).
- Named lanes (`--served-model-name A,B --lane-ctx CA,CB`) would serve two
  names with their own contexts from one copy of the weights, with the
  request's `model` field picking the lane. The mode produces wrong output
  (the known issue, see below) and 1.9.6 refuses `--lane-ctx` at the start:
  do not use it; one context (`--n-ctx`) or equal lanes (`--parallel N`).
- Speculative decoding drafts with the model's own MTP head. A DFlash2
  drafter is opt-in (`--llama-dflash-gguf`, [docs/llama-engine.md](docs/llama-engine.md)):
  on the dense agent it is faster on short code answers, slower on prose
  and at every measured depth (-8 % at 4k to -36 % at 200k), it costs VRAM, and at 212,992 tokens its
  acceptance task scored 0/10 (MTP 10/10, not attributed), so the agent's
  unit keeps MTP.
  Inkling 2 Mini's own DSpark drafter is opt-in the same way (`--llama-dflash-gguf`
  with its converted drafter, `--llama-dflash-shortlist K`, absent: K = 512): on the
  Arc Pro B60 at 165 W, width 3, it decodes faster than DSpark off by 16.9 % at depth 0,
  21.4 % at 32k and 13.6 % at 77k with K = 256 (the reference's value), and by 27.9 % at
  32k and 15.8 % at 77k with K = 512 (the default; 52.68 against K = 256's 51.26 t/s at
  depth 0). Uncapped (2026-11-29, K = 512, 6 pairs a depth): 27.8 % at depth 0 and 21.7 %
  at 32k, with the 32k prompt pass 5.1 % slower than DSpark off.
- One process holds its card's VRAM for its whole lifetime: whatever else
  was serving that card has to stop first.
- **One card per model on a host with several GPUs.** arcint never splits a
  model on its own (only `--llama-layer-split` does): since 1.8.0 it loads on one card, the one `--device` names, or GPU.0
  if none is given. In arcint only `--device` or `ZE_AFFINITY_MASK` choose the
  card; `GGML_OPENCL_DEVICE(S)` don't. When more than one GPU is visible and
  `--device` was not given, it logs "N GPU devices are visible (...); none
  chosen with --device: loading on GPU.0 (name)". llama.cpp's own tools
  (`llama-bench`, `llama-server`) and arcint before 1.8.0 split a model's
  layers over every visible card, a cross-card hop per layer (on two B70s a
  user measured Inkling 2 Mini's decode 5x slower than on one); for those
  tools, `GGML_OPENCL_DEVICE=0` pins one device.
- **The spill guard (new default in 1.8.1).** At start arcint adds up what the model will hold on the card
  (libllama's weights, context and compute buffers, the expert cache's slots and banks, a draft head, the
  process's other device bytes, other clients on the card) plus a 422 MiB growth margin, against the xe driver's
  figure for the card (B60 24,480 MiB, B70 32,656 MiB). A start that does not fit is refused with every part named
  and the `--n-ctx` (or `--llama-expert-cache`) that would fit; `--llama-allow-spill <GiB>` allows such a
  start only when the spill it needs (what it misses the card by) is inside the budget and the host can cover
  that budget (MemAvailable minus the budget keeps a 2 GiB floor for the host; a spill is xe's shmem, outside
  the process's RSS and cgroup), with a warning that names the figures. `/props` carries the accounting (`device_memory`). Without the xe figure (an i915 host, a
  build without `drm/xe_drm.h`) the guard falls back to OpenCL's global memory size, which on the B60 (23,256 MiB) is
  below what a full 24 GB unit uses, and the refusal says that the fallback's figure was used.
- **`--llama-swa-window`** (default on for Inkling 2 Mini, off for every other model; `--no-llama-swa-window`
  keeps the library's full-size cache) gives a model with sliding-window attention a window-sized cache for those layers
  (`n_swa + n_ubatch` cells) instead of one sized to the whole context: Inkling 2 Mini at 131,072 cells and f16 drops
  from 24,576 to 4,336 MiB of sliding-window cache. The cache cannot then be cut back to an arbitrary prefix; the
  context checkpoints carry the window, and a follow-up that changes earlier text resumes from the newest checkpoint
  below the change (or re-prefills). Each full Inkling window checkpoint is 163.7 MiB of host memory at f16. Dory's
  `--llama-dory-kv last_loop` is refused with it.
- **Request fields.** `cache_prompt: false` evaluates that request's prompt
  in full (no prefix reuse, no checkpoint resume); the KV it leaves is kept
  for later requests that allow reuse; the default is `true`, as in
  llama-server. `n_predict` (at least 1; -1, llama.cpp's default, means unset) is an alias of
  `max_tokens`, and
  `arcint: {timings: true}` returns the timings on `/v1/completions` too.
  Fields this build does not serve (1.8.0 ignored all of them silently): at a
  non-default value, those whose silent loss would change the answer the client
  expects are refused with HTTP 400 naming the field and the reason —
  `min_tokens`, a non-empty `cache_salt`, `prompt_logprobs`, `logit_bias`
  (object or array form), a non-empty `grammar` or `json_schema`, `best_of`
  other than 1, `use_beam_search`, `bad_words`, `allowed_token_ids`,
  `truncate_prompt_tokens` other than -1, `n_predict: 0`,
  `include_stop_str_in_output: true`, `skip_special_tokens: false`,
  `chat_format`. The others are accepted and ignored, with one warning per
  field per process: `response_format` other than `{type: text}` (JSON mode is
  not enforced; the answer is the model's own text, and `--tool-grammar`
  constrains tool calls only), `logprobs`/`top_logprobs`/`n_probs`, `min_keep`,
  `samplers`, `typical_p`, `mirostat`, `dynatemp_*`, `xtc_probability`, `tfs_z`,
  `top_n_sigma`, `dry_multiplier`, `return_tokens`, `return_progress`,
  `timings_per_token`, `response_fields`, `spaces_between_special_tokens`.
  Default values are accepted silently (`grammar: ""`, `json_schema: {}`,
  `samplers: []`, `top_n_sigma: -1.0` included). The list, each field's
  disposition and its reason live in one table (`src/core/chat.cpp`,
  `kRequestFieldRefusals`).
- **No authentication by default, permissive CORS, no TLS.** `--api-key`
  (or `--api-key-file PATH`) adds a bearer token on every route but `/health`
  (GET/HEAD only) — `/props`, `/metrics` and `/slots` included, an unknown path too, and
  the check runs before the request body is read. A 401 names the scheme
  (`WWW-Authenticate: Bearer`); a CORS preflight (an OPTIONS with
  `Access-Control-Request-Method`) is answered without the key. An empty or
  newline-only key file, a key with a control character or DEL, or one that
  starts or ends with a space is a boot error; a group- or world-readable key
  file warns. The server keeps only the key's sha256 digest in its long-lived
  state. `--api-key` is
  visible to local users in `ps`, so deployments use `--api-key-file`.
  `/health` stays open and reveals the served model id. A `-DARCINT_TLS=ON`
  build adds `--tls-cert`/`--tls-key`. Built for a LAN or a reverse proxy.
- **Request ids.** Every response carries `X-Request-Id`: the caller's value
  when it is 1..128 characters of `[A-Za-z0-9._:-]`, otherwise a generated
  `req-` plus 16 lowercase hex characters. A value that is not usable is
  replaced, never refused, and never echoed or logged. The same id appears as
  `rid=<id>` on arcint's log lines for that request — the http line, the
  refusals, the prefill/decode summary and its abort — so a gateway's line and
  arcint's line for one request can be matched. Request and response bodies, the
  Responses objects and `/metrics` are unchanged.
- `--metrics` serves `GET /metrics` in the Prometheus text format (request,
  token, prefill/decode, cache-hit, draft counters, the logits rows pulled and
  the decisions the card's argmax answered, and per-lane queue/slot gauges); a request with `arcint: {timings: true}` gets the
  per-response timings back on Chat Completions and Responses.
- `--slots` serves `GET /slots`: one entry per slot with `id`, `lane`, `n_ctx`,
  `is_processing`, `n_cache` (the KV cells that slot's sequence holds) and, for
  a busy slot, `id_task` — the `X-Request-Id` of the request it is serving.
  State only, never content: llama-server's `/slots` also dumps the prompt
  (detokenized), the generated text and the sampling parameters of what runs, and
  arcint serves other people's prompts, so this route names none of those. Off
  by default (without the flag the route does not exist), behind `--api-key`
  like every other route, and `/props` lists it only when it is served.
- **Responses continuations** (`previous_response_id`) are built from the model's own token ids: a stored turn
  keeps the ids of the prompt it served and of every token it emitted, and the next turn serves those ids and
  tokenizes only the rest of its render, so a sampled split the tokenizer would not produce does not cost the
  prefix cache. The turn is tokenized whole as before when a piece of the stored turn lost its id (a stop
  sequence cut a token), when `truncation: "auto"` dropped a reasoning block, or when the new render does not
  start with the stored prompt and the emitted text (one INFO line a process for each of the three reasons). The
  request field `arcint.return_output_ids` (boolean) adds `arcint.output_ids_stored` to the terminal resource, and
  with `true` also `arcint.output_ids` (`null` when the ids are not complete); without it every body is unchanged, token counts of a spliced continuation aside (`input_tokens` / `cached_tokens` may differ).
  The ids count against `--responses-store-bytes`.
- `chat_template_kwargs.preserve_thinking` (Chat Completions) and
  `arcint.preserve_thinking` (Responses) keep every assistant turn's thinking,
  not only the turns after the last user query, so a steering message does not
  drop a running tool loop's reasoning; absent renders exactly as before.
  `chat_template_kwargs` is a passthrough to the template (llama-server's
  dialect): `enable_thinking` and `preserve_thinking` are type-checked, every
  other key reaches the template unchanged and is not refused.
  `--chat-template-kwarg KEY=VALUE` (repeatable) sets a unit default for any
  key: VALUE is JSON when it parses as JSON (`true`, `3`, `"text"`), else the
  bare text is a string; `null`, a reserved context name (`messages`, `tools`,
  `bos_token`, ...), a non-boolean `preserve_thinking` and a repeated key fail
  at startup. `reasoning_effort=LEVEL` (none,
  off, minimal, low, medium, high, xhigh) is a level, not a passthrough value:
  a request that states its own, by the top-level `reasoning_effort`, the
  Responses `reasoning.effort` or `chat_template_kwargs.reasoning_effort`,
  keeps it; the default goes through the mapping a request's level gets, and
  for a request that states neither a level nor the thinking switch it also
  sets the switch: `none` and `off` turn thinking off, every other level turns
  it on (on a template that does not think by default, a non-off unit level
  therefore makes every silent request a thinking turn, as a request's own
  top-level `reasoning_effort` or Responses `reasoning.effort` does; a level a
  request sends inside `chat_template_kwargs` sets no switch). It must agree with `enable_thinking=BOOL` when both are given
  (a start failure otherwise).
  `/v1/responses` has no `chat_template_kwargs` field, so a Responses client
  cannot turn a unit default off. **Token mode:** a gateway that renders
  the prompt itself must apply `/props` `chat_template_kwargs_default` when a
  default names a key the template reads (the same holds for the thinking
  default, `enable_thinking`), or its prompt hash differs from the engine's
  and the turn answers 409. A `reasoning_effort` default is not a raw kwarg:
  the engine applies it as the request's own top-level `reasoning_effort` when
  the request states no level by any route (top-level `reasoning_effort`,
  Responses `reasoning.effort`, or the kwarg), so it goes through the
  template's level mapping and sets the thinking switch; the gateway must apply
  it the same way, as a top-level level, or its prompt hash differs and the
  turn answers 409. `/props` `chat_template_kwargs_default` lists the level as
  configured, not as mapped.
  A request that carries the key keeps its own value (`false`
  included); the defaults apply on every route that prepares a chat turn (chat,
  Responses, the chat form of `/tokenize`) and `/props`
  `chat_template_kwargs_default` lists them.
  `chat_template_kwargs.force_nonempty_content: true` (a request's, or the unit
  default) is acted on by the server, as vLLM's Nemotron-V3 reasoning parser
  does (NVIDIA's Dory1.0-4B card asks agents to send it; the model's template
  ignores the name): non-streaming, an empty or blank answer after the
  reasoning split takes the reasoning text as the content (the tool-call parse
  then sees it, and no `reasoning_content` is sent for it); streaming, a think
  block that never closed sends the whole reasoning text once as a `content`
  delta before the final chunk (the reasoning deltas stay); the stream does not
  tool-parse the promoted text, as the reference's stream does not, so call
  markup the model wrote inside a thinking block that was cut stays text and is
  never a `tool_calls` delta. Reasoning that is
  blank (empty or ASCII whitespace only) is never promoted, on any path; a
  non-ASCII space such as U+00A0 counts as text, where the reference's
  `str.strip()` reads it as blank. Only the JSON
  boolean `true` triggers, and a unit default of `force_nonempty_content` must be
  `true` or `false` (anything else fails at start). Chat and Responses routes; the Responses stream in
  token mode is exempt. `/props`'
  `chat_template_caps` reports `supports_preserve_reasoning` (the template
  renders reasoning_content at all) and `supports_preserve_thinking` (it reads
  the switch).
- `--chat-template-file PATH` replaces the GGUF's embedded chat template with
  the jinja text of PATH, as llama.cpp's flag of the same name: the rendering,
  the capability scan (`/props` `chat_template_caps`) and the renderer material
  all read the file. It is read and parsed at start; a missing, empty or
  unparsable file stops the start, and there is no fallback to the embedded
  template. `chat_template_caps.template_source` is `gguf`, `file` or
  `chatml-fallback`. Not with `--stub`.
- `POST /tokenize` and `POST /detokenize` are llama-server-compatible:
  `/tokenize` takes `{content, add_special?, with_pieces?, model?}` and
  returns `{tokens}` (or `{id, piece}` objects with `with_pieces`; a piece
  that is not valid UTF-8 on its own is its array of byte values). `content`
  must be a string: llama-server's mixed array of strings and token ids is a
  400 here. With a chat or Responses body it returns `{tokens, count}`, the
  prompt tokens the same request would decode, counted through the request's
  own prepare path; an image part is refused (the projector counts tokens this
  route does not run). `/detokenize` takes `{tokens}` and returns `{content}`,
  special tokens as text. Both are behind the same key as every other route. A
  prompt the lane
  would refuse is refused by `/tokenize` too, with the count in the error
  body's `prompt_tokens`; llama-server's `parse_special` is accepted and
  ignored (specials are always parsed), and a count over a continuation does
  not evict the referenced stored response — it is a lookup, so it refreshes
  that entry's LRU rank like any other read.

## Known limits (1.9.4)

- **A serve's greedy ids move against 1.9.3's; the answer set does not** (`measured-here`). At temperature 0 the ids
  differ from 1.9.3's on 7 of 7 comparison prompts, the first difference after 45 to 230 tokens.
  `GGML_OPENCL_MV_Q8_ROWSPLIT=0` alone brings 1.9.3's ids back on 7 of 7 and no sampler switch accounts for the
  difference (`ARCINT_GREEDY_DEVICE=0`, `ARCINT_LOGITS_INPLACE=0`, `ARCINT_ARGMAX_SIMD=0` and
  `LLAMA_SAMPLER_FAST_TOPK=0`, each on its own, leave it), so it is the q8_0 row-split rounding of 0488 and 0512,
  intended numerics. At temperature 0 the answers did not move: 4 of 4 answers, the needle found at 100k and
  120k, the CSV task 10 of 10 in 3 of 3 runs; at the unit's own sampling (temperature 1.0, top-p 0.95,
  top-k 20) ten seeded answer runs over 1234..1243 score 7 runs at 10 of 10 against 1.9.3's 6
  (one-sided Fisher p=0.825), mean 8.20 against 8.00 cases a run -- not significantly worse. **Known
  issue:** named lanes (`--lane-ctx`, which turn on llama.cpp unified KV) produce wrong output on this
  and earlier builds (measured on the CPU backend: identical garbage across prompts); do not use
  `--lane-ctx`. From 1.9.6 the flag is refused at the start, with that reason. The defect is patch
  0119's slot collision, older than 1.9.3's series, so 1.9.3 and
  earlier show it too. Default starts (`--parallel`/single lane) are unaffected.
  `GGML_OPENCL_MV_Q8_ROWSPLIT=0`.
- **Inkling 2 is served again in 1.9.1** (1.9.0 refused it at load; patch 0365 gives the indexed attention op one
  bias: KL against the CPU base 0.0053 nats at 2k where the 1.8.x production build reads 0.0083, on the Arc Pro B70
  and the B60). Known items (`measured-here`, the CHANGELOG's 1.9.1 section has the rows): at temperature 0 the CSV
  task reads 0 of 10 at 16,000 tokens where the 1.8.x production build reads 10 of 10, while with the model card's
  sampling, how the unit serves it, 5 of 5 runs read 10 of 10 on both; at effort none Inkling reasons past a
  4,000-token budget (give the acceptance task 16,000). 1.9.1's decode loss of 8.1 % was one greedy cell: at the card's
  sampling 1.9.1 was 2.9 % behind the 1.8.x build, and a verify step takes 4.1 % less time in 1.9.2. 1.9.1's two
  decode DOWNGRADE lines (`MUL_MAT f32 k=16`, `SSM_CONV_ADD chain not-adjacent`) are gone in 1.9.2.
- **Qwen4-35B-A3B's prompt path does not repeat itself to the bit on the B70** (`measured-here`, 1.9.1 to 1.9.3 alike):
  a mean KL of about 0.003 nats between two runs of one text, with no loss of the text's likelihood.
- **GPT-OSS 20B (Q5_0)** answers right and logs six DOWNGRADE lines (the dense products of a prompt have no XMX
  kernel yet); the CHANGELOG's 1.9.3 section names them.
- Inkling 2 DSpark (the report in GitHub #11; not measured here): "Inkling 2 DSpark: the unsloth
  dspark-Inkling-2-Mini-Q8_0 drafter keeps its markov/joint weights in NVFP4; on OpenCL that lookup runs on the CPU
  and the drafter is slower than none. Convert the drafter with tools/inkling2_dspark_to_gguf.py (F32 markov
  weights) instead. (GitHub #11)"
- **Accepted in 1.9.0, still open in 1.9.3** (`measured-here`, the 1.9.0 release census in the CHANGELOG): the
  Qwen3.8-27B agent's prefill -2.5 % at 4k and -1.9 % at 32k against 1.8.4, for +18.1 % decode at 4k; Qwen3.8-Flash-Next's
  prefill at 32k -20.6 % against the 1.8.4 line, located in the MTP head's prompt-time work (with MTP off the release
  prefills 32k at the earlier level).
- **Intel compute runtime 26.35** (the operator's wording): "With Intel compute runtime 26.35 the driver holds
  about 341 MiB more device memory than with 26.27. For Inkling 2 Mini with DSpark on a 24 GiB card, use --n-ctx
  260608, or runtime 26.27; the spill guard refuses and names the size."
- **A build against a llama.cpp tree without patch 0209 keeps no context checkpoints for a sliding-window cache at
  q8_0 / q4_0 K/V on OpenCL** (1.8.1's refusal; a release applies the whole series and is not affected): a follow-up
  that changes earlier text re-reads its prompt there. The load log and `/props` `checkpoints` say so.
- The q8_0 / q4_0 split conversion has no weights-only rule yet (open since 1.8.1): a whole-tensor write into a
  non-weights q8_0 / q4_0 tensor converts it to the split layout. Since 1.8.4 (patch 0231) a checkpoint restore into
  such a tensor is written into its two planes, where 1.8.3 dropped it with a WARN; a range that is not whole
  blocks is refused with a WARN (`REFUSE_ALIGN`), and so is a partial write that would convert a tensor (0230). No
  served path makes such a write (code reading). The IQ4_NL split set keeps a stale-entry exposure the two
  others no longer have (a follow-up).
- **DSpark with several lanes needs named lanes** (`--lane-ctx`), and 1.9.4's known issue makes named lanes
  unusable (wrong output on this and earlier builds, patch 0119), so a DSpark serve runs one lane. Without
  `--lane-ctx` the default shortlist path returns the drafted ids of one draft decode; with several lanes that
  decode can be split into ubatches, the ids come back for the last one only, and a lane that lost its block's
  ids drafts nothing that step, without a log line. One lane is not affected. The answers stay right (every
  draft is verified); the cost is speed.
- DSpark is measured on the Arc Pro B60 with Inkling 2 Mini only (at 165 W; uncapped at depth 0 and 32k only);
  its injection product at 9-15 rows runs on the few-column kernels since 1.9.0 (0400); its KL gate against the CPU base is owed, and the fallback for a drafter the shortlist does not
  serve has never executed anywhere (no drafter on record is one the gate declines); only its rule is
  unit-tested. `GGML_OPENCL_FA_DEC27` is measured on the Arc Pro B60 only, on the dense 27B hybrid at q8_0 K /
  q4_0 V only.
- **Inkling 2 Mini needs every layer on the card.** A partial offload (`-ngl` below the layer count) faulted in a
  test at `-ngl 12`: the depth-mix state store is written from every layer, and a CPU layer's copy into the card's
  buffer fails (measured on the development tree; by code also in 1.8.0). arcint's units load every layer.
- The opt-in Inkling prefill switches are measured on the B60 only.
- `GGML_OPENCL_ARGMAX=0` is gone in 1.9.0 (patch 0240 left the series: upstream's OpenCL ARGMAX takes the node), so
  no switch keeps ARGMAX on the CPU.
- No KL reference against a CPU base is on record for Qwen4-35B-A3B and Qwen3.8-Flash-Next on the 1.9.x tree; their
  gate is the answers, the needle and the acceptance task. f32 weights at 16 and more columns still take the
  generic path: on Flash-Next the prompt-only DOWNGRADE key `f32 k=2560 cols=16+` (the MTP head's router), about
  1.1 % of a 4k prefill and 1.4 % of a 32k one (`measured-here`, extrapolated linearly from 17 columns).
- 1.9.0's open op-suite cases are closed in 1.9.1 (0356, 0364, 0366-0368) and 1.9.3 (f16 SCALE).
- `GGML_OPENCL_FA_PORT_PROBE`, `GGML_OPENCL_FA_PORT_RED`, `GGML_OPENCL_CPY_TRANSPOSE_RED` and
  `GGML_OPENCL_DEPTH_MIX_OPTS` are debug arms (the probe and the reds give wrong answers by design); none acts
  unless its feature's switch is on. Never set them on a serving unit.
- `GGML_OPENCL_FA_BIAS_GQA_FAIL=1` is a debug arm too (patch 0212): it makes the relative-bias GQA decode
  variant's build fail on purpose, to prove the fallback to the split kernel. Never set it on a serving unit.
- llama.cpp's own tools from this tree (`llama-bench`, `llama-server`) split a model over every visible card by
  layer; pin one with `GGML_OPENCL_DEVICE=0`. `-sm row` fails on the OpenCL backend ("does not support split
  buffers") and `-sm tensor` is not implemented upstream for `inkling2_loop`: run one model per card.
- Every ggml tensor is 64 bytes larger than in 1.8.0 (`GGML_MAX_SRC` 20, `GGML_MAX_OP_PARAMS` 80): tools and
  libraries built against this tree's headers must be rebuilt from it, RPC servers and clients together.
- A Qwen4exp GGUF without `attention.recurrent_layers` and `full_attention_interval` fails to load (1.8.0 assumed
  an interval of 4).

## Scope

- **Models**: the table above, in the three admission tiers (DESIGN §2): `optimized for`, `verified`, and `runs` — any architecture or size libllama loads that passes the spill guard, with no promise and a start warning.
- **Cards**: the Intel Arc Pro B70 (32 GB, Xe2, BMG-G31) and B60 (24 GB, Xe2, BMG-G21), under the xe
  kernel driver; `--device B70` / `--device B60` pick a card by name.
  One card per process, or two by layers for one model
  (`--llama-layer-split`, DESIGN §3.10). The Arc A770 (16 GiB, Xe-HPG,
  Alchemist) is **retired** (hardware no longer available): it was gated through 1.7.0, and nothing
  runs on it now. Its paths
  stay in the series untested; its numbers are historical, last measured
  with 1.7.0 ([docs/a770-reference.md](docs/a770-reference.md)).
- **Images**: text-to-image and editing through `arcint-imggen` (sd.cpp's
  `sd-server`, a separate binary and process): Z-Image Turbo, Qwen-Image and
  FLUX.2 klein, one unit each, one at a time on the card
  ([docs/imggen-service.md](docs/imggen-service.md)).
- **Not goals**: a web UI or dashboard (console and HTTP JSON only), a model
  zoo, training or quantization tooling, multimodal input beyond the vision service's `image_url` data URIs,
  Windows.

## Why not just use …

- **llama.cpp's own server** on Arc: its OpenCL backend is tuned for Adreno
  (the dense 27B prefilled 71 t/s and decoded 10.3 t/s on the B60, against
  695 and the MTP decode above with the series). That is the backend arcint
  builds on: it carries its kernels as patches against upstream and keeps
  llama.cpp's model code, its KV and its checkpoint mechanism.
- **SYCL** works under the xe driver on both cards, and llama.cpp's SYCL backend is under active development
  upstream. It is a real alternative: on Llama 2 it decodes 4-5 % faster than arcint's series on both cards (the A770 figure historical), and it decodes the 27B 4.4 % faster on the B60, while the series leads
  prefill on both (10.5 % and 31 %) and prefills the coder's file at 2.1x (the tables above). `measured-here` (2026-11-05, A770 historical): on the A770, USM `memcpy`
  verified up to 3 GiB and a kernel, through Level Zero V2, legacy Level Zero and OpenCL; on both cards, llama-bench on V2 and the legacy adapter; the answers right (KL 0.00043 nats against the
  CPU reference, the 8 fact questions); no wedge. Strata's SYCL engine ran through Level Zero on the B60 too (2026-10-06), the numbers under "Numbers by release". One trap on Debian trixie: oneAPI 2026.1
  segfaults in every SYCL program with the distribution's Level Zero loader (`libze1`
  1.20.6), and loader 1.34 fixes it (`measured-here`).
- **Vulkan** depends on the card. On the A770 (historical) and the B60 it trails SYCL and the series here (the table above, Mesa 25.0.7, and on the B60
  126 / 7.8 t/s on the dense 27B at 1k against SYCL's 249 / 14.2, 2026-09-07, `measured-here`); a B70 reports 4570.29 / 112.89. On Inkling 2 Mini, arcint is 11-13x faster than Vulkan on the prompt and 2.9-4.4x on generation, same card (see "Inkling 2 Mini").
- **OpenVINO**: arcint's first engine (0.1-0.7.12). Its GPU plugin emits good
  Xe code, but the services needed an IR export per model and a GPU-plugin
  patch series on a pinned nightly, and the libllama engine overtook it on
  every service (DESIGN §6).
- **vLLM** has an Intel path: Intel's `llm-scaler-vllm` image and `vllm-xpu-kernels`,
  one of arcint's design references. Reported on a B70 for the dense 27B (`paper`, not run
  here on these cards): stock, MTP off, 26.4 t/s decode and about 1,670 t/s prefill at 8k and 1,173 at
  110k (arcint on the B60: 707 at 55k, 500 at 138k); with EXL3 weights and MTP, 63-91 t/s decode.
  arcint serves GGUF files and has an expert cache for models larger than the card.

[CHANGELOG.md](CHANGELOG.md) lists what each release changed and what it
depends on.
