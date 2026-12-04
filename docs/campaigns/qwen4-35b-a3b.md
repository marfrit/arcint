# qwen4-35b-a3b — Qwen4-35B-A3B through the `qwen4exp` graph on one Arc card

**Open 2026-12-04.** Upstream makes the artifact loadable at `74e7f44`
(#33626, 2026-12-03); the pin `3e4dfa8` predates it. Nothing has been run
here yet.

## Charter

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is the production
35B-total / 3B-active member of the Qwen4 family: 40 layers on the same
Gated DeltaNet + Qwen Sparse Attention + MoE skeleton as Qwen3.8-Flash-Next,
256 experts top-8 plus one shared at width 512, a 20B-parameter n-gram (PLE)
table at layer 2, one MTP layer, and a 248,320-token vocabulary. Its GGUF
keeps `general.architecture = qwen4exp` (#33626 maps `Qwen4Moe*` onto the
existing graph), so what changes is geometry, the tokenizer (`qwen4` pre-type,
`ignore_merges`), the converter's accepted HF class names, the chat template,
and the admission tier — not the graph family.

This campaign owns: the base move or backport that makes a `Qwen4Moe*`
checkpoint convert and a 40-layer file load; the correctness, memory and
admission gates for serving it on an Arc Pro B60/B70; and the expert-tile and
PLE-residency measurements the geometry owes. It does not own the dense
`qwen4exp` path ([qwen4exp-dense](qwen4exp-dense.md)), Flash-Next's served
configuration ([flash-next-llama-engine](flash-next-llama-engine.md)), or the
vision tower (an mmproj route of its own, not built here).

## Reference to follow

| reference | mechanism | how arcint compares | class |
|---|---|---|---|
| llama.cpp #33626, commit `74e7f44` (2026-12-03) | the model is released: `Qwen4Moe*` maps to `qwen4exp`; the 40-layer type; the dense `n_expert == 0` arm; `tokenizer.ggml.pre = "qwen4"` with `ignore_merges`; the converter's `tokenizer-compat/` fallback and `qwen4` hash; `FFN_GATE/UP/DOWN` in the `qwen4exp` tensor list; the compact `<think>` parser; the Qwen4 template; `reasoning_effort: "off"` | absent at the pin; see "Current state". The dense arm overlaps arcint's 0161, which is broader; do not replace 0161 with it | `code` |
| llama.cpp #32483, commit `ad9d9e8` (2026-11-17) | an FP8 PLE table is read as bytes, its scalar scale kept, and applied after the gather with `ggml_scale`; the scale tensor must be F32 | absent at the pin; needed only when the source is FP8 | `code` |
| llama.cpp #32476 (2026-11-17) | conversion of the block-scaled FP8 PLE shards and the per-tensor scale | absent at the pin; needed only when converting an FP8 source | `code` |
| llama.cpp #27742 / #29751 (at the pin) | the base `qwen4exp` graph: GDN, QSA + indexer cache, hyper-connections, PLE gather, MoE with the gated shared expert | present and served as Flash-Next | `code` |
| the checkpoint's `config.json` (fetched 2026-12-04) | the exact geometry: `text_config`, `layer_types`, `ple_*`, `mtp`, `vision_config` | the source of every expected load field below | `code` |
| the model card | 35B total / 3B active, 20B n-gram embedding, 1M context, Qwen3-VL vision encoder | sizes to check against the GGUF's actual tensor bytes | `paper` |
| upstream `tests/test-chat.cpp` at `74e7f44` | the compact `<think>` render and the `{"low","high","xhigh"}` effort levels | arcint has its own reasoning-effort mapper; the template's levels and "off" must be checked against it | `code` |

## Gate

For the checkpoint and quant that will be served, on the card it will serve on
(the Arc Pro B60 at 165 W first; the B70 if that is the target):

- **G1, load and convert (red-first).** A build without the 40-layer, tokenizer
  and converter hunks rejects the artifact or mis-tokenizes it; the build with
  them converts, loads, and logs 40 layers, 256 experts, top-8, 30 linear + 10
  full-attention layers, one PLE layer, vocabulary 248,320. The red is recorded
  first.
- **G2, the answer-level bar** (`CLAUDE.md`): the capital, a needle, and the
  task battery right; mean KL of the OpenCL run against the CPU reference at
  most 0.03 nats worse than the baseline arm's, top-1 down by at most one
  point.
- **G3, Flash-Next unchanged** (only if the pin moves): 0165's frozen check on
  the real Flash-Next GGUF, its CPU arm: mean KLD 0, same top p 100 %.
- **G4, memory.** The spill guard's breakdown at the served context, against
  the card after the first request; the PLE table's residency (card or pinned
  host USM) named; the expert cache's hit rate at the served window.
- **G5, speed** recorded per phase beside the dense agent and Flash-Next on the
  same card and window; it gates nothing until a baseline row exists.
- **G6, admission.** The tier for this geometry is the operator's call once
  G2 and G4 have rows; the default before that is "runs".

## Current state

The pin predates the three upstream commits. A source read of the applied tree
on 2026-12-04 (`code`) finds:

- `src/models/qwen4exp.cpp`: `case 48` only; no `n_expert == 0` dense arm; no
  `per_layer_tok_embd_s` scale tensor; `n_ff_exp` divides by `n_expert_used`
  unguarded.
- `src/llama-vocab.cpp`: `tokenizer_pre == "qwen35"` is handled; `"qwen4"` is
  not, and `ignore_merges` is not set for it.
- `conversion/qwen4exp.py`: registers `Qwen4ExpFor*` only; no `Qwen4MoeFor*` /
  `Qwen4For*`; no `tokenizer-compat/` fallback; no `qwen4` hash; the
  compression-ratio vector treats only `full_attention` as non-zero.
- `gguf-py/gguf/constants.py`: the `QWEN4EXP` tensor list has no
  `FFN_GATE`/`FFN_UP`/`FFN_DOWN`.
- `common/parsers/qwen3-coder.cpp`: the compact `<think>` form is not
  recognised; the Qwen4 template and `reasoning_effort: "off"` are absent.

Geometry from the checkpoint's `config.json` (`code`; the load must reproduce
it):

| field | value |
|---|---|
| HF class / arch | `Qwen4MoeForConditionalGeneration`, `model_type qwen4_moe`; GGUF arch `qwen4exp` |
| layers | 40; `full_attention_interval` 4; explicit `layer_types` (30 linear, 10 full) |
| hidden / heads | 2048; 16 Q / 2 KV at 256; partial rotary 0.25; RoPE θ 1e7 |
| linear attention | 16 key heads / 32 value heads at 128; conv kernel 4 |
| indexer (QSA) | 4 Q / 1 KV at 128; budget 2,048; compress ratio 4 |
| MoE | 256 experts, top-8, expert width 512; shared width 512 |
| PLE | `ple_layer_ids` [2] (1-based); n-gram size 3; 8 heads per n-gram; row width 2,048; conv kernel 4; vocab base 10,000,000; 128 shards |
| MTP | 1 layer, full attention, RoPE θ 1e7 |
| vocab / context | 248,320; 1,048,576 |
| vision | Qwen3-VL ViT, depth 27, hidden 1,152, out 2,048 (separate mmproj; out of scope) |
| ties | `tie_word_embeddings` false |

Sizes (`inferred` from the config, to be replaced by the GGUF's tensor bytes):
the PLE table is 10M rows x 2,048 at the table's dtype — 40.96 GB at BF16,
about half at Q8_0 and a quarter at Q4_K; the expert bodies are
40 x 256 x 3 x 2,048 x 512 = 32.2B parameters, about 1.0B of them routed per
token (40 x 8 x 3 x 2,048 x 512) plus the shared 0.13B. The card cannot hold
the whole file; the expert cache and a host PLE bank are the mechanisms, as
for Flash-Next (whose PLE table was 26.82 GiB pinned host USM).

Admission (`code`, `src/core/admission.cpp:69-71`, `:94-95`): the
"optimized for" gate requires Flash-Next's 48 layers, `n_embd` 2560, 24 / 2
heads at 256 and vocabulary 248,320. A 40-layer / 2,048 / 16:2 file fails it
and is "runs": no token mode, `--tool-grammar` refused, chat only with a
template. G6 decides whether that changes.

## Where it lives

- Upstream at `74e7f44`: `src/models/qwen4exp.cpp` (`:169` the 40-layer type,
  `:220-222` the F32 scale check, `:229` the guarded expert width, `:301` the
  dense arm, `:1434` the PLE scale), `src/llama-vocab.cpp` (the `qwen4`
  pre-type), `conversion/qwen4exp.py` and `conversion/__init__.py`,
  `gguf-py/gguf/constants.py`, `common/parsers/qwen3-coder.cpp`,
  `tools/server/server-common.cpp`, `models/templates/Qwen4-35B-A3B.jinja`,
  `tests/test-chat.cpp`.
- arcint: `src/core/admission.cpp` (`is_qwen4exp_flash`, `admit_model`);
  `src/core/chat.cpp` / `src/core/chat.h` (reasoning effort, thinking);
  `contrib/llama.cpp/` (the pin and the series; the executor brief names the
  files and the port order).
- Related: [qwen4exp-dense](qwen4exp-dense.md) (the dense graph path),
  [flash-next-llama-engine](flash-next-llama-engine.md) (the served
  `qwen4exp` reference and PLE bank), [admission-tiers](admission-tiers.md)
  (the tier machinery), [int8-dpas-prompt-experts](int8-dpas-prompt-experts.md)
  and [gqa-small-t-decode](gqa-small-t-decode.md) (the expert and attention
  shapes owed at 512 / 2,048 / 16:2).
- Execution: [qwen4-35b-a3b-handover](qwen4-35b-a3b-handover.md).
