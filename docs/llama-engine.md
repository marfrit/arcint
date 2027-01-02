# The `libllama` Engine

`arcint` serves GGUF models through `libllama` (`llama.cpp` pinned at `74e7f44` with
`contrib/llama.cpp/patches` applied, 497 patches) on ggml's **SYCL backend** for **Intel Arc
Pro B70 (32 GB)** and **B60 (24 GB)** (Battlemage / Xe2). The OpenCL backend stays in-tree
for the runner-up models still moving over.

## Kernel Series (`contrib/llama.cpp/patches`)

Upstream `ggml-opencl` targets Adreno (~10x slower on Arc), and stock `ggml-sycl` lacks the
Xe2 DPAS MoE arms, the quantized-KV DPAS flash attention and the fused GDN/Inkling-2
kernels. The patch series adds both Intel backends' hot paths:

- **SYCL (`0700`–`0783`):** Xe2 ESIMD INT8 DPAS GEMMs for dense and routed MoE
  (`MUL_MAT_ID`) weights — `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `Q8_0`,
  `Q4_0`; DPAS quantized-KV flash attention (F16, `q8_0`, `q8_0:q4_0`, wide prefill tiles);
  oneDNN FA and GEMM arms with a quantized-KV staging cap; Inkling-2 dedicated ops (`SITU`,
  `NORM_CLIP`, `DEPTH_MIX`, `LOOP_CONTROL`, `DYN_CONV`, `CONV_STATE_STORE`); GDN replay;
  im2col `KW=4` dilated fast path; the 27-entry fusion catalogue and its laminar fusions
  (`docs/fusionator.md`); on-device greedy verify walk (`0751`); DFlash2 grouped causal conv
  (`0780`); multi-column F32 matvec for `1 <= N <= 8` (`0783`).
- **OpenCL (`0000-01` .. `0625`):** integer-dot matvecs, fp16 & int8 XMX DPAS GEMMs with Xe2
  2D block loads (K-quants, IQ2_XS/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL, Q4_0/Q8_0/Q5_0, NVFP4,
  MXFP4, skinny F32), few-column (2–16 col) verify kernels, depth-scaled decode & prompt
  DPAS flash attention, quantized KV (`q8_0`, `q8_0:q4_0`), GQA staged verify, head-512 FA
  (Gemma 4), relative-bias & sinks FA (`GGML_OPENCL_FA_PORT` for Inkling 2 Mini),
  GatedDeltaNet with rollback snapshots and replay, fused MoE top-k router, tokens-as-DPAS-A
  expert GEMMs, route-packed 2D-block int8 MoE tiles, laminar decode/prefill fusions,
  `DOWNGRADE` reporting at load.
- **Correctness rule:** every kernel/lever is gated against the CPU reference at mean KL
  <= 0.03 nats worse than the baseline arm (typically <= 0.005) and release answer quality
  (`docs/decisions/2026-12-10-answer-quality-release-gate.md`). Audited levers ship off
  unless proven (`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`,
  `docs/switches.md`); a proven lever ships on and a failed one is deleted.

## Host-RAM Expert Cache (Flash-Next & Large MoEs)

Models whose experts exceed VRAM (such as the 512-expert `Qwen3.8-Flash-Next`) split across
card and host memory:

- **Flags:** `--llama-cpu-moe N` (layers whose experts stay off-card),
  `--llama-expert-cache MIB[,MIB]` (VRAM slot budget), `--llama-reserve-cells N` (KV headroom
  reserved before sizing slots), `--llama-expert-profile FILE` (warm-start ranking).
- **Bank & swaps:** cold experts live in a pinned USM host bank (ensure
  `/sys/module/ttm/parameters/pages_limit` covers the bank). Hot experts live in VRAM slots;
  non-blocking swaps run off the compute queue, and residency tables update in one write per
  adapt step.
- **Decode & prefill switches:** `LLAMA_EXPERT_CACHE_CPU_MISSES=1` runs the first missed
  experts on CPU threads (doorbell tier) in parallel with GPU hits; `GGML_OPENCL_BANK_STREAM=1`
  streams bank tensors on a second queue during prefill; `LLAMA_SLOT_LOAN_MIB` enables prefill
  slot loans. The SYCL host-RAM MoE expert-cache USM registry + async DMA hooks are the open
  Flash-Next SYCL Wave A work.
- **Multi-card layer split (`--llama-layer-split K`):** contiguous layer split across two GPUs
  with one expert cache per card; `--llama-mtp-card N` pins the MTP head. Not recommended for
  models that fit on one card.

## Speculative Decoding

The SOP is DFlash2 first, then native MTP / the model's own drafter, plain last — each with
`T=0` parity, `0` downgrades, `0` check mismatches and a spill-guard fit at production
`--n-ctx` (`AGENTS.md`).

### Built-in MTP (`--llama-mtp N`)

Drafts `N` tokens per step from the model's own MTP head (or an external head file via
`--llama-mtp-gguf FILE`, optionally narrowed with `--llama-mtp-vocab FILE`).
- `--llama-mtp-min-p P`: stops drafting early when draft confidence falls below `P` (e.g.
  `0.5` on Flash-Next).
- `--llama-mtp-depth-max N` (default `0`, off): disables drafting once a slot's context
  exceeds `N` tokens, where verify cost outweighs acceptance.
- Runs on the KV-only MTP path with few-column verify kernels (`0000-10`, `0588`).

### DFlash2 (`--llama-dflash-gguf FILE --llama-dflash N`)

Block-diffusion drafter (`--llama-dflash N`, `--llama-dflash-min-p P`,
`--llama-dflash-ubatch N`, default `64`). Reads target layer features from device memory
(`ARCINT_DFLASH_FEAT_DEV`, default on; `=0` uses host copies), includes an acceptance
watchdog (8 greedy / 64 sampled zero-accept rounds -> reset, disabled after 3 resets), and on
SYCL runs the fused grouped causal conv (`GGML_SYCL_DFLASH2_CONV`, default on, `0780`) and
the device lattice walk (`ARCINT_DFLASH_WALK=1`, `0775`). The greedy verify round can be
reduced on the card (`ARCINT_VERIFY_WALK_DEV`, `0751`) and its rows read as the top-k pairs
(`ARCINT_SPEC_TOPK`, `0588`).

### DSpark (`--llama-dflash-gguf FILE` with Inkling 2 Mini's Drafter)

Opt-in drafter for Inkling 2 Mini (`--llama-dflash-kv f16|q8_0|q8_0:q4_0`,
`--llama-dflash-shortlist K`, default `512`). Adds +22–28% decode speed on B60. Convert
Unsloth's NVFP4 Markov drafter with `tools/inkling2_dspark_to_gguf.py` (F32 Markov weights)
for fast lookup.

### Neutrino-2 FV51 & EAGLE-3 v2 (`--llama-dflash-gguf FILE`)

Neutrino-2 (`FermionResearch/Neutrino-2`, ~4.6 GiB) and its optional 131 MiB EAGLE-3 v2 NF4
draft head (`FermionResearch/Neutrino-2-Draft`) are repacked losslessly from `FV51MAC1` /
`FEAG3M01` into native `arcint` GGUFs with `tools/convert_neutrino2_to_gguf.py` and
`tools/convert_neutrino2_draft_to_gguf.py`. See [docs/neutrino2-howto.md](neutrino2-howto.md)
for the step-by-step recipe.

## Quantized KV, SWA Windows & Context Checkpoints

- **Quantized KV (`--llama-kv K[:V]`):** supports `f16`, `q8_0`, and asymmetric `q8_0:q4_0`
  (e.g. 245,760 tokens on B60 for Qwen3.8-27B at 0.0057 nats KL vs Q8_0). On SYCL the DPAS
  FA kernel reads `q8_0` K with `q4_0` V directly (`0744`, `0720`).
- **Sliding-window KV (`--llama-swa-window` / `--no-llama-swa-window`):** sizes SWA layers to
  `n_swa + n_ubatch` instead of full context (default on for Inkling 2 Mini; opt-in for other
  SWA models such as Muse Glimmer 1.5, allowing 128k on B60 and 1M on B70). Refused with
  `--llama-dory-kv last_loop`.
- **Context checkpoints (`--llama-checkpoints N`, default `32`; `--llama-checkpoint-step T`,
  default `8192`):** snapshots recurrent (GDN / SWA) state in host RAM at regular intervals
  so follow-up or edited turns resume from the nearest checkpoint instead of re-prefilling
  from token 0. Refused on models without recurrent state.
- **Experimental paged KV streaming:** `LLAMA_KV_STREAM_UNSAFE=1` +
  `--llama-kv-resident MiB` + `GGML_OPENCL_FA_PAGED_OVERLAP=1` streams KV pages from USM host
  memory per attention layer.

## Lanes, Auth, Metrics & TLS

- **Lanes:** use single-lane `--n-ctx` or equal `--parallel N`. Named lanes (`--lane-ctx`,
  unified KV) are refused at start due to patch `0119`'s slot-collision defect.
- **Access control:** `--api-key-file PATH` (or `--api-key KEY` for testing) enforces
  `Authorization: Bearer` before reading request bodies on every route except `GET/HEAD
  /health` and CORS preflights; only the SHA-256 digest is retained in memory.
- **Observability:** `--metrics` serves Prometheus `GET /metrics`; `--slots` serves
  content-free `GET /slots`; `arcint: {timings: true}` returns per-request timings; every
  response carries `X-Request-Id` (`rid=<id>` in logs).
- **TLS:** builds configured with `-DARCINT_TLS=ON` accept `--tls-cert` and `--tls-key`
  (default builds omit OpenSSL).
