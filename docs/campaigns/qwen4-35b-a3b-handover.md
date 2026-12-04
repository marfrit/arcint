# qwen4-35b-a3b — executor brief (2026-12-04)

Companion to [qwen4-35b-a3b](qwen4-35b-a3b.md). This file is written so a
fresh session with no network can execute the campaign: it names the exact
upstream delta, where it lands, the order, the red for each step, and the
stop conditions. Every claim carries an evidence class; where a hunk is
quoted, the class is `code` (the commit at `74e7f44`).

Branch: the campaign document lives on `qwen4exp-dense` (off `origin/qfndev`,
where `docs/campaigns` lives). Code lands on `development` or a feature
branch off it, because the llama series there is the applied one (its highest
patch is 0296; `qfndev`'s directory stops at 0152). Reserve patch numbers
**0301-0310** for this campaign before starting work (CONTRIBUTING: disjoint
ranges, assigned first).

## 0. The artifact

`Qwen/Qwen4-35B-A3B`, class `Qwen4MoeForConditionalGeneration`, model type
`qwen4_moe`. The GGUF arch is `qwen4exp`. Exact geometry from the
checkpoint's `config.json` (`code`, fetched 2026-12-04):

```
num_hidden_layers 40        hidden_size 2048
num_attention_heads 16      num_key_value_heads 2      head_dim 256
full_attention_interval 4   layer_types: 30 x linear_attention, 10 x full_attention
linear_num_key_heads 16     linear_num_value_heads 32  linear_{key,value}_head_dim 128
linear_conv_kernel_dim 4
indexer_n_heads 4           indexer_kv_heads 1         indexer_head_dim 128
indexer_budget 2048         indexer_compress_ratio 4
num_experts 256             num_experts_per_tok 8      moe_intermediate_size 512
shared_expert_intermediate_size 512
ple_layer_ids [2]           ngram_size 3               heads_per_ngram 8
ple_embed_dim 2048          ple_conv_kernel_size 4
ngram_vocab_size_base 10000000   split_ngram_parts 128
make_ngram_vocab_size_divisible_by 512
mtp_num_hidden_layers 1     mtp.layer_types ["full_attention"]   rope_theta 1e7
max_position_embeddings 1048576   vocab_size 248320
partial_rotary_factor 0.25  tie_word_embeddings false
vision: Qwen3-VL ViT depth 27 hidden 1152 out_hidden_size 2048
```

Expected load fields (verify, do not assume the log's wording): arch
`qwen4exp`; 40 layers; `n_embd` 2048; 16 Q / 2 KV at 256; 256 experts top-8;
expert and shared width 512; 30 linear + 10 full-attention layers; PLE layer
index 1 (0-based, from `ple_layer_ids` [2]); vocabulary 248,320; context
1,048,576; one MTP layer. If any of these is wrong, stop: the file or the
converter is wrong, not the card.

## 1. Choose the base (T0)

The pin `3e4dfa8` (2026-10-15) predates the release. Two legal paths; pick one
and write the choice in the campaign's Current state before touching code.

**Path A — move the pin (recommended; a release decision, charter C3).**
Target `74e7f44` (2026-12-03) or a later master that still contains it. The
range also carries #32483 (`ad9d9e8`) and #32476. Cost: the move from
`3e4dfa8` is about seven weeks, so the series is a host-side port, not a
re-apply; `contrib/llama.cpp/README.md` "Moving the pin" is the procedure
(step 1 the tarball sha and Dockerfile args, step 2 port each patch and
regenerate, step 3 each patch's red and KL arms, step 4 the three services,
step 5 the release). Do not skip step 3. The reward: the model code,
converter, tokenizer, template and parser arrive upstream and need no
arcint patch.

**Path B — backport onto `3e4dfa8` (only if the pin move is not authorized).**
Port the #33626 hunks (nine files below) and, only for an FP8 source, #32483's
PLE scale tensor plus #32476. Because the pin's `qwen4exp.cpp` already has the
surrounding functions (same layout read on 2026-12-04), the hunks apply; the
`n_expert == 0` arm overlaps arcint's 0161, so port only the 40-layer type,
the `std::max` guard, the F32 scale check and the `ggml_scale` here, and leave
0161's broader dense rule in place. Record the debt: the backport is dropped
at the next pin move.

Stop if neither is authorized by the operator. Do not "just try it" on a
production pin.

## 2. The upstream delta, file by file

All paths are relative to the llama.cpp tree at `74e7f44`.

### 2.1 `src/models/qwen4exp.cpp` (`code`)

- `:169` add `case 40: type = LLM_TYPE_35B_A3B; break;` beside `case 48`.
- `:220-222` after creating `per_layer_tok_embd_s`, require F32:
  `if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) throw ... must be F32`.
- `:229` guard the fallback expert width: `n_ff / std::max<int64_t>(n_expert_used, 1)`
  (a dense layer has `n_expert_used == 0`; without this it divides by zero).
- `:301` the dense arm: when `n_expert == 0`, create `FFN_GATE/UP/DOWN` and
  return before any router/expert tensor. 0161 already has the equivalent
  rule for `qwen4exp` on `development`; do not duplicate it. What 0161 may not
  have is the 40-layer type and the guarded width.
- `:1434` the PLE scale is `ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale)`,
  not `ggml_mul` with the tensor; the scalar is read once after load in
  `src/llama-model.cpp` and stored in `src/llama-model.h`
  (`float per_layer_tok_embd_scale = 1.0f;`). This is #32483; needed only for
  an FP8 PLE source.

Note: the whole dense arm is irrelevant to A3B (256 experts). Port it only so
a dense `Qwen4For` checkpoint behaves; A3B itself exercises the MoE branch.

### 2.2 `src/llama-vocab.cpp` (`code`)

Add before the `stablelm2` branch:

```cpp
} else if (tokenizer_pre == "qwen4") {
    pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
    ignore_merges = true;
    clean_spaces = false;
}
```

Without this the GGUF's `tokenizer.ggml.pre = "qwen4"` is unknown and the
tokenizer falls back to another pre-type; the symptom is wrong token ids, not
a load error. This is a G1 red: tokenize a fixed string on the pre-hunk build
and on the post-hunk build and compare ids.

### 2.3 `conversion/qwen4exp.py` (`code`)

- Register the class names in **both** `@ModelBase.register` decorators:
  `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM`,
  `Qwen4MoeForConditionalGeneration`, `Qwen4MoeForCausalLM`,
  `Qwen4ForConditionalGeneration`, `Qwen4ForCausalLM`.
- Add `set_vocab`: if the root has no `tokenizer.json` but
  `tokenizer-compat/tokenizer.json` exists, load the vocab from the subdir and
  restore `self.dir_model`.
- Add `get_vocab_base_pre`: call the base; if it returns `qwen35` and the
  `tokenizer.json` has `model.ignore_merges`, return `qwen4`.
- `set_gguf_parameters`:
  `attention_compress_ratios = [0 if layer_types[i] == "linear_attention" else ratio ...]`
  (the old form only recognised `full_attention`, silently zeroing any other
  label); `ple_layers = [i - 1 for i in hp.get("ple_layer_ids") or []]`.
- The vision model's decorator registers `Qwen4MoeForConditionalGeneration`
  too. Vision is out of scope here; do not wire mmproj.

### 2.4 `conversion/__init__.py` (`code`)

Add the four text classes to the `qwen4exp` text map and the two
conditional-generation classes to the `qwen4exp` vision map. Without the
text map, `convert_hf_to_gguf.py` refuses the checkpoint with "unknown model
class".

### 2.5 `gguf-py/gguf/constants.py` (`code`)

Add `FFN_GATE`, `FFN_UP`, `FFN_DOWN` to the `QWEN4EXP` tensor list. Needed
only for the dense arm; port with #33626 so the list is not split.

### 2.6 `common/parsers/qwen3-coder.cpp` (`code`; reference only)

The compact reasoning form is `"<think>" + reasoning + "</think>" + content`
with no separators, unlike Qwen3.5's `"<think>\n...\n</think>\n\n"`. The
upstream change probes the template with thinking off and, if it renders
`<think></think>`, uses the compact end tags and adds the
`<|im_start|>tool\n` delimiter. **arcint does not link libcommon for chat
parsing** (`CMakeLists.txt:158`), so this hunk is not consumed directly. The
behaviours to reproduce in arcint are:
- the template itself (2.8) supplies the delimiter; do not hardcode it;
- arcint's response split must strip a compact `</think>` with no newline
  (check `src/core/chat.cpp` / the reasoning split; add a test if it keys on
  the Qwen3.5 newline form);
- the think-block mask in `src/core/sampler.cpp` keys on token ids, so it
  should already survive the compact form; verify with a served turn.

### 2.7 `tools/server/server-common.cpp` (`code`; reference only)

`reasoning_effort: "off"` disables thinking, like `"none"`. arcint's own
server maps `reasoning_effort` in `src/core/chat.cpp`
(`effective_reasoning_effort`) and accepts `chat_template_kwargs.enable_thinking`.
Verify that `"off"` reaches the template as a disabling value and add the
mapping plus a `test_chat_render` case if it does not. The template's levels
are `{"low","high","xhigh"}` (upstream `tests/test-chat.cpp:9893`).

### 2.8 `models/templates/Qwen4-35B-A3B.jinja` (`code`)

Take the file verbatim. It is the template the GGUF must carry in
`tokenizer.chat_template`; arcint reads the template from the GGUF, so do not
add a copy to arcint. Verify the converted GGUF's metadata equals this file's
rendering for: a plain user turn, a turn with `enable_thinking=false`, and a
tool call/result pair with `<|im_start|>tool\n`.

## 3. Tasks, in order

Each task: do, acceptance (green), red, evidence, stop. Record the class
(`measured-here`, `code`, `paper`, or `inferred`) in the campaign the moment
it is known.

**T1 — base.** Path A port or Path B backport, then build the subproject.
Green: `contrib/llama.cpp/apply-series.sh` applies cleanly (A), or the
backport patches 0301-0303 apply (B); the engine builds. Red: the pre-change
base fails the model load. Evidence: the pin/commit, patch numbers, build
result. Stop: any patch's own red fails after the port.

**T2 — convert or obtain the GGUF.** Either convert the BF16 checkpoint with
`convert_hf_to_gguf.py` (plus the MTP build, see `tools/flash_next_mtp_gguf.sh`
for the pattern), or use a published GGUF. Green: conversion registers
`Qwen4Moe*`, finds `tokenizer-compat/tokenizer.json`, writes
`tokenizer.ggml.pre = "qwen4"`, and the tensor list includes the PLE shards.
Red: the pre-hunk converter refuses the class. Evidence: the command, the
model sha, the tensor count, the metadata keys. Stop: the checkpoint's
`architectures` is not one of the six registered names.

**T3 — load.** `llama-cli`/`llama-perplexity` on the CPU first. Green: the
load fields in section 0 match. Red: the 48-layer-only build reports an
unknown type or asserts. Evidence: the log excerpt (fields only). Stop: a
tensor shape mismatch — that is a converter defect, fix it before touching the
card.

**T4 — tokenizer and chat.** Tokenize a fixed multilingual string and compare
ids; render the three template cases. Green: ids identical between conversion
and the template's `apply_chat_template(tokenize=True)`; compact
`<think></think>` and the tool delimiter render as the file. Red: the pre-hunk
vocab yields different ids. Evidence: the id lists and the rendered strings.
Stop: the checkpoint ships no `tokenizer-compat/` and the root
`tokenizer.json` is absent — report, do not invent a vocab.

**T5 — CPU correctness.** `llama-perplexity` over a fixed text and the answer
battery on the CPU. Green: the answers right; PPL recorded. Red: none needed
here beyond T3. Evidence: PPL, answers. This is the reference for G2.

**T6 — card load and answer bar.** On the B60 at 165 W (B70 if targeted):
`llama-cli` first, then the served route. Green: G2 (facts, needle, task
battery; mean KL within +0.03 nats of the baseline CPU arm; top-1 at most one
point down). Red: a build without 2.2 mis-tokenizes and misses the bar.
Evidence: card, power, context, quant, KL, top-1, answers. Stop: the spill
guard refuses the start — go to T7, do not raise the context.

**T7 — memory and residency.** Read the GGUF's actual PLE tensor bytes; run
the spill guard breakdown at the served context. Green: G4 (fits, PLE
residency named as card or pinned host USM, expert-cache hit rate recorded).
Evidence: bytes, residency, hit rate, peak. Stop: the card plus host cannot
hold the file at the target context — bring the measured deficit to the
operator with the quant/context each side costs.

**T8 — expert shapes.** Run `test-backend-ops` at the A3B widths (expert 512,
hidden 2048, 8 routes) for the Q8_0/int8 DPAS tile and the `MUL_MAT_ID`
grouped paths; the Flash-Next rows were measured at 640/2560. Green: the
cases pass and a served prefill/decode row is recorded. Evidence: case
counts, timings, card. Stop: an unsupported shape — record it; it is a
separate kernel lever, not this campaign's blocker.

**T9 — admission.** With G2 and G4 rows, put the tier question to the
operator: keep "runs", or extend `is_qwen4exp_flash` with a 40-layer /
2,048 / 16:2 branch. Do not change the gate before the measurements exist.
Green: the decision recorded. Evidence: the `admit_model` rows and the
operator's date.

## 4. Recording

- Campaign status: rewrite the few lines in `qwen4-35b-a3b.md`, not an
  appended log.
- `docs/campaigns/README.md`: the Open row already added; update its state.
- `contrib/llama.cpp/README.md`: a section per new patch (Path B), or the
  "Moving the pin" entry (Path A).
- `DESIGN.md` §7: a line when the state of play moves (a served `qwen4exp`
  A3B, or an admission tier change).
- `CHANGELOG.md`: on close.

## 5. Do not

- Do not fold this into [qwen4exp-dense](qwen4exp-dense.md): that campaign's
  lever is the dense graph path; this one is a MoE release at a new geometry.
- Do not rewrite 0161 with #33626's narrower dense arm; 0161 is broader and
  already on `development`.
- Do not claim bit-identical output across configurations; the bar is at the
  answer (`CLAUDE.md`).
- Do not put host names, user names, addresses, local paths or session ids in
  any commit, patch or document. Reference paths such as `~/src/Strata-ref`
  are the documented convention and are allowed.
- Do not move the pin to make a patch apply; the pin moves only as C3.
- Do not wire the vision tower here; it is a separate mmproj route.
