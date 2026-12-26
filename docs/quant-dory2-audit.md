# Dory 2.0 quantization precision audit (TQ #453 CPU prep, arcint 2.0.0)

Date: 2026-12-26. Scope: does `llama-quantize` protect the tensors Dory 2.0
steers its loops and recurrent state by, at the three release targets
(`q8_0`, `q6_k`, `q4_k_m`)? Evidence classes per the mandate: `code` = read
in the pinned tree (`contrib/llama.cpp`, pin `74e7f44` plus the 434-patch
series), `measured-here` = read off a real artifact in this repo's history.

## 1. The shipped file (measured-here)

`/models/gguf/dory2.0-4b/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` on
the card host (read-only header read, 2026-12-26): GGUF v3, `general.file_type = 32`
(`LLAMA_FTYPE_MOSTLY_BF16`), **774 tensors: 468 BF16 + 306 F32**. Relevant
hyperparams: `dory2.num_loops = 4`, `layer_pattern = M-M-M*-…` (14 input /
24 recurrent / 14 output layers of 52), `loop_conditioning.hidden_size = 256`,
`ssm.time_step_rank = 96`, `ssm.householder_count = 3`, `ssm.group_count = 8`,
`recurrent_kv_cache_mode = per_loop`.

## 2. What `llama-quantize` does with them (code)

`llama-quantize` decides per tensor in `src/llama-quant.cpp`:

1. `tensor_allows_quantization` (line 288): only tensors with `n_dims >= 2`
   whose name ends in `weight` are candidates; `*_norm.weight`, `ssm_conv1d`
   (the Mamba/Kimi rule, line 353) and the arch-specific exclusion lists are
   kept at source type. **The arch-specific list has inkling2, zaya1, limite,
   hy_v4_flash, … and no dory2 entry.**
2. `llama_tensor_get_type` (line 786): `--tensor-type REGEX=TYPE` overrides
   (`tensor_type_override_for`, `std::regex_search`, line 208) beat everything
   except shape compatibility; otherwise `llama_tensor_get_type_impl`
   (line 517) applies the ftype/category bumps. **The arch floors in
   `get_type_impl` are `GLM5_NEXT`, `RAON1_MINI`, `MUSE_SPARK`, `FALCON` —
   none is dory2, and dory2 is not an upstream arch at all (patch 0615
   adds it).** `grep -c dory src/llama-quant.cpp` = 0 at the pin; of the
   patches that touch `llama-quant.cpp`, only `0108-dory-looped-ngpt` does,
   and its hunk is a counter fix for dory1's mixed recipe, not a precision
   rule. 0615 (dory2) does not touch `llama-quant.cpp`.
3. `tensor_type_fallback` (line 487): rescues only shapes whose `ne[0]` is
   not divisible by the target type's block size. **Every sensitive Dory 2.0
   tensor below has `ne[0]` ∈ {3072, 256, 512} — divisible by 32 and 256 —
   so no tensor is rescued by shape.**
4. Defaults (`llama_ftype_get_default_type`, line 3156): `q8_0` → `Q8_0`,
   `q6_k` → `Q6_K`, `q4_k_m` → `Q4_K` (plus the impl's bumps: some `attn_v`
   and `ffn_down` rows to `Q6_K` at `q4_k_m`, `output.weight` floored to
   `Q6_K`, sub-3-bit ftypes only for the IQ2/IQ3 paths).

**Finding: for a Dory 2.0 BF16 file, plain `llama-quantize` keeps at source
precision only the 1-D tensors and `ssm_conv1d.weight`, and quantizes every
loop-control and recurrent-state matrix to the file's type.** The generic
protections that do apply (code + measured-here, per-tensor):

| tensors (count × dims) | plain `llama-quantize` |
|---|---|
| all `*.bias`, `attn_norm`/`ssm_norm`/`output_norm`/`loop_entry_norm.weight`, `ssm_a` (23 × 96), `state_alpha.weight` (3072), `ssm_dt.bias` — 1-D | kept F32 (n_dims < 2 rule; `state_alpha.weight` is 1-D) |
| `blk.N.ssm_conv1d.weight` (23 × 4×11264) | kept F32 (conv1d rule) |
| `output.weight`, `token_embd.weight` (3072×131072) | floored: `output.weight` → Q6_K at q4_k_m; both take the file type at q8_0/q6_k |
| `blk.N.loop_{gate,gamma,beta}.weight` (38 × 256×3072), `loop_adapter_{up,down}.weight` (38 × 3072×256), `loop_adapter_gate.weight` (38 × 256×256) | **quantized to the file type** |
| `loop_cond_{up,down}.weight` (512×256, 256×256), `loop_entry_{gamma,beta}.weight`, `loop_exit_gate.weight`, `loop_input_mix.weight` (256×3072), `state_update.weight` (3072×3072) | **quantized to the file type** |
| `blk.N.ssm_{alpha,beta,out}.weight` (23 × 3072×96, 3072×288, 3072×3072) | **quantized to the file type** |
| `blk.N.attn_{q,k,v,gate,output}.weight`, `blk.N.ffn_{up,down}.weight` | quantized to the file type (standard transformer practice; only the generic bumps above) |

The bolded set is ~409 M parameters (counted from the header): the loop
tensors ~155 M, `state_update` 9.4 M, `ssm_alpha` 6.8 M, `ssm_beta` 20.3 M,
`ssm_out` 217.1 M. These are exactly the tensors the loop controller and the
GDN state path read (patch 0615's registrations, confirmed against the GGUF's
KV block): quantization error there compounds across loops and tokens, and
`q4_k_m` is the riskiest target.

## 3. Disposition (code + measured-here)

- **No llama.cpp patch is added.** The repo's precedent for looped arches is
  a patch guard (0134 inkling2, 0407/0415 qwen4exp/qwen35), but the same
  effect is reachable through flags `llama-quantize` already ships:
  `--tensor-type REGEX=TYPE` (one per tensor family) is a supported,
  documented CLI path, and `--pure`/`--output-tensor-type`/
  `--token-embedding-type` exist for the rest. Per the contract, the clean
  CLI flag is preferred; a patch would fork the quantizer for one arch.
- **`tools/quantize_dory2.sh` is the release-prep quant helper.** It wraps
  `llama-quantize` with the three anchored keep patterns (loop family,
  `state_update`, `ssm_{alpha,beta,out}`) at `f16` for `q8_0`/`q6_k`/`q4_k_m`,
  supports `--drop-keep` to release a family (e.g. `ssm_out`, the 217 M bulk)
  once the KL gate says it does not need the precision, and re-reads both
  files' tensor headers afterwards to fail if a kept tensor did not land at
  the keep type or a pattern matched nothing (a renamed tensor would
  silently keep the default type). Verified against the shipped file's names
  (measured-here, section 1).
- The keep set costs ~818 MB at F16 (vs ~230 MB at Q4_K, ~434 MB at Q8_0) on
  the 4B file — measured-here arithmetic from the header counts.

## 4. Open for #453 / the card window (TBD until measured)

- Whether the keep set is *necessary* at each target is a KL question, not a
  code question: the card-window harness (`tools/verify_2_0_0_card_window.py`,
  TQ #465) runs the KL/logit-parity legs vs the BF16 reference across
  `k = 1, 2, 4` and `per_loop`/`last_loop`. If a quantized arm passes the
  0.03-nats bar without the keep set, `--drop-keep` releases it and the
  release notes record the measured margin.
- `iwolucion` quantization (the optional #453 extra) is a different
  toolchain and out of scope for this helper.