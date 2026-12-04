# qwen4exp-dense — a dense Qwen4 27B through the `qwen4exp` graph, ready before its checkpoint

**Open, blocked on the real checkpoint.** The plumbing (0161-0165) is on `development` since 1.8.1 and on for
every `qwen4exp` load; it is proven on a synthetic fixture only, since no dense Qwen4 weights exist.

## Charter

Qwen3.8-Flash-Next's model card calls it "an experimental preview of the architecture that will underpin Qwen4"
(`model_type qwen4_exp`; quoted in the patch README's 0161 section, `paper`), so `qwen4exp` is the graph a dense
Qwen4 27B will be served through. Until 1.8.0 that graph was MoE-only: every layer built a router and expert
tensors, `GGML_ASSERT(ffn_gate_inp != nullptr)` rejected a layer without them, and the GDN/QSA schedule defaulted to
3:1 (`code`, below).

This campaign owns the path from a dense `qwen4_exp` checkpoint to a served model on one Arc card: the per-layer
MoE/dense rule, dense FFN tensors, full-attention layers without QSA indexer tensors, the schedule from metadata,
the converter, the fixture that stands in for the weights, and the gate the real checkpoint has to pass. Flash-Next's
MoE path is [flash-next-llama-engine](flash-next-llama-engine.md)'s; this campaign owns only the check that it
stays unchanged. The real checkpoint decides the layer count, the schedule and the MTP layout.

## Reference to follow

| reference | mechanism | how arcint compares | class |
|---|---|---|---|
| llama.cpp, the pin (`3e4dfa8`): `src/models/qwen4exp.cpp:148-156`, `:1143` | the schedule from `attention.recurrent_layers`, else every `full_attention_interval`-th layer with 4 as the default; every layer asserted MoE | 0161 requires the interval when the layer list is absent and drops the assert for layers without a router | `code` |
| the pin: `src/models/llama4.cpp:62`, `src/models/ernie4-5-moe.cpp:64`; `conversion/k2_horizon.py:34-44` | a layer is MoE iff `(il + 1) % step == 0` (Ernie: after a dense lead); the K2 converter reads `mlp_only_layers` as a leading prefix and writes `decoder_sparse_step` as `moe_every_n_layers` | 0161 takes the same step rule and reuses `moe_every_n_layers`; `mlp_only_layers` is a per-layer bool vector, any set of layers, not a prefix | `code` |
| FreeToken (`ba31db2`) `python/freetoken/models/flint/config.py:24-28`, `flint/gguf.py:107-112` | dense MLP layers only as a leading prefix, `decoder_sparse_step` 1, otherwise refused; a dense layer maps `gate_up_proj` / `down_proj`, an MoE layer the router | the same tensor split; arcint accepts any per-layer set | `code` |
| Infernix (`b741710c`) `src/models/qwen4_exp/config.cpp:130-143`, `:18-28`, `:216-218` | `num_experts`, `num_experts_per_tok` and the expert widths are required members and must be positive: a dense `qwen4_exp` config is refused | no dense path in the reference | `code` |
| Strata (`5f0ae5b5`) `include/strata/artifact/model_family.hpp:3-6`, `:13-15` | `qwen4exp` is Flash-Next and its fine-tunes; a search of its source for `mlp_only_layers` / `decoder_sparse_step` finds nothing | no dense path in the reference | `code` (a search) |
| NInfer (`64d10fbf`) `src/models/qwen4_exp/config.cpp:74` | `num_experts`, `num_experts_per_tok` and the expert widths are read as positive dimensions: a dense `qwen4_exp` config is refused | no dense path in the reference | `code` |
| vLLM's reading of the config ("MoE iff not in `mlp_only_layers`, `num_experts > 0` and `(il+1) % decoder_sparse_step == 0`") | the rule 0161 implements, as the patch README and its code comment name it | the same rule | `paper` (the patch README); its source is not read for this document |
| transformers `models/qwen4_exp/configuration_qwen4_exp.py` (fetched 2026-11-23) | the outer config is vision+text, the text fields under `text_config`; GDN defaults 16 / 32 heads | 0162 reads `config.json` raw and merges `text_config`, so the real 16 / 48 is kept | `code` per the patch README's 0162 section; not re-read here |

## Gate

For the real checkpoint, on the card it will serve on, at the quant it will be served at:
- **Converts and loads.** `convert_hf_to_gguf.py` runs end to end on the checkpoint; the load log's dense / MoE
  counts and its "no QSA indexer tensors" lines match the config.
- **The answer-level bar** (`CLAUDE.md`): the capital, a needle, the task battery right; mean KL of the OpenCL run
  against the CPU backend's reference within 0.03 nats of the baseline arm's, top-1 down by at most 1 point.
- **Flash-Next unchanged.** 0165's check on the real Flash-Next GGUF, its CPU arm: mean KLD 0, same top p 100 %.
- **Memory.** The spill guard's breakdown at the served context, against the card after the first request.
- **Speed** is recorded per phase beside the dense Qwen3.8-27B on the same card; it gates nothing until a baseline
  exists.

## Current state

The patches on `development` (`code` unless a row says otherwise):

| patch | what |
|---|---|
| 0161 | the per-layer rule from `{arch}.mlp_only_layers` (a bool vector, the MTP block padded) and `{arch}.moe_every_n_layers` (absent = 1, 0 refused); dense layers load `ffn_gate` / `ffn_up` / `ffn_down`, and the dense branch is taken only when `ffn_gate_inp` is absent, so an MoE GGUF builds today's graph; a full-attention layer with none of the four indexer tensors runs dense attention (1-3 of 4 is an error), and the indexer cache is allocated only for layers that carry one; `full_attention_interval` required when `attention.recurrent_layers` is absent |
| 0162 | the converter: a dense config (`num_experts` 0 or absent) keeps the arch name `qwen4exp`; writes the two keys, maps `mlp.gate_proj` / `up_proj` / `down_proj`; a checkpoint without MTP converts (trunk only); the GDN geometry from `text_config`; the FFN width is the config's `intermediate_size` (14336 and 17408 are both published, nothing is baked in) |
| 0163 | a numpy fixture (no transformers model classes, no remote code) at scaled-down published ratios: hidden 512, heads 12 : 2 at 32, HC 4 streams, GDN 2 : 6 at 32, QSA on two layers, one full-attention layer without indexer tensors, a dense SwiGLU MLP on six layers; `--mtp` and `--no-qsa` variants; its check script and the converter compare |
| 0164 | `test-backend-ops` cases at the published 27B shapes: HC 4 x 5120 rank 640, QSA 24 / 4 heads at 256 over 2,048 cells, GDN 16 / 48 at 128, the dense FFN at 14336 and 17408 |
| 0165 | the frozen check for Flash-Next's MoE path: a synthetic `qwen4exp` MoE model, the old build's logits against the new build's |

Evidence (`measured-here`, the patch README's 0161-0165 sections and the 1.8.1 CHANGELOG entry):
- **CPU, the fixture** (`llama-perplexity -c 128 -b 16 -t 2`): red on the pre-0161 build (an integer divide by
  `expert_used = 0`), green after it; PPL 292.9699 mixed, 297.9606 without QSA, 292.9699 for the MTP variant's trunk;
  `llama-cli --spec-type draft-mtp` builds and runs the in-model MTP graph.
- **The converter** (a CPU host with torch, transformers 5.17): both variants match the fixture's GGUF, 123 tensors
  and 31 keys plain, 151 and 32 with MTP, every name and shape equal and every value within 1e-5; the V-head
  reorder holds at ratio 3 (16 / 48) and keeps the old permutation at ratio 2.
- **The card** (the Arc Pro B60 at 165 W, OpenCL): the 0164 cases `HC_MIX` 2/2, `GATED_DELTA_NET` 21/21,
  `FLASH_ATTN_EXT` 26/26, the FFN `MUL_MAT` groups 21/21 and 2/2, nothing unsupported; the fixture's logits against
  the CPU's mean KLD 0.000137 (same top p 97.18 %) at the default batch and 0.000133 at `-ub 1`, without QSA
  0.000001 and 0.000000.
- **Flash-Next frozen**: the synthetic MoE model, pre-0161 against the tree on the CPU, mean KLD 0.000000, same top
  p 100.000 %, PPL 126.5492 both. The real Flash-Next file in the 1.8.1 release gate (the Arc Pro B70 at 220 W, its
  served flags): three greedy answers identical to 1.8.0's.

### Open

- **The real checkpoint**: the Gate above, from conversion to the served answers. No dense Qwen4 weights exist
  (the patch README's 0163 section).
- **The real Flash-Next GGUF's CPU arm of 0165** (its KL): owed (the patch README's 0161 and 0165 sections).
- **Admission.** `admit_model` puts a `qwen4exp` file in "optimized for" only at Flash-Next's geometry (48 layers,
  `n_embd` 2560, 24 / 2 heads at 256, vocabulary 248,320); any other `qwen4exp` file, a dense 27B at the published hidden 5120
  included, is "runs": no token mode, `--tool-grammar` refused, chat only with a template
  (`src/core/admission.cpp:69-71`, `:94-95`, `code`). The tier for the real model is the operator's call once it
  has measurements.
- **Known limit** (README, "Known limits (1.8.4)"): a `qwen4exp` GGUF without `attention.recurrent_layers` and
  `full_attention_interval` fails to load; 1.8.0 assumed an interval of 4 (`code`, 0161).
- **vLLM's model file at source**: the rule is cited from the patch README; reading it (and its handling of a dense
  MTP block) is owed before the real checkpoint's conversion.
- **Qwen4-35B-A3B is a different campaign.** The release is MoE (256 experts), not the dense path:
  [qwen4-35b-a3b](qwen4-35b-a3b.md).

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0161`-`0165`, each with its section in
  `contrib/llama.cpp/README.md`; the 1.8.1 CHANGELOG entry "Dense Qwen4 27B plumbing in the llama engine".
- In the applied tree: `src/models/qwen4exp.cpp` (the rule, the dense branch, the indexer fallback),
  `src/llama-hparams.h` (`is_mlp_only_impl`, `is_dense_mlp_impl`), `src/llama-arch.cpp`, `conversion/qwen4exp.py`,
  `conversion/qwen.py`, `tests/test-backend-ops.cpp`; `tools/qwen4-dense-fixture.py`,
  `tools/qwen4-dense-fixture-check.sh`, `tools/qwen4-dense-fixture-compare.py`, `tools/qwen4-v-reorder-check.py`,
  `tools/qwen4exp-moe-frozen-check.sh`.
- arcint: `src/core/admission.cpp` (`is_qwen4exp_flash`, `admit_model`).
- Related: [flash-next-llama-engine](flash-next-llama-engine.md), [admission-tiers](admission-tiers.md),
  [qwen4-35b-a3b](qwen4-35b-a3b.md).
