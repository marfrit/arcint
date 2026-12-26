# `arcint` Concept Catalogue

Compact index of the kernel and engine techniques implemented in `arcint` and `contrib/llama.cpp/patches`, plus notable experiments tried and rejected. Detailed switch semantics and proof records live in [`docs/switches.md`](switches.md) and [`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`](decisions/2026-12-18-audited-levers-off-unless-proven.md).

## Adopted Mechanisms

### 1. Quantized Matrix Products (Intel XMX DPAS & Integer Dot)
- **Integer-dot matvecs & fp16/int8 XMX DPAS GEMMs** (`0000-01`, `0099`, `0115`–`0117`): K-quant (`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`), `Q4_0`/`Q8_0`, and IQ types using Xe2 2D block loads, packed fp16 decode, and per-256 activation int8 DPAS (`Q4_K` never requantizes `Q5_K`/`Q6_K` to int8 — see `docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`).
- **Few-column verify products** (`0000-01`, `0115`, `0400`, `0401`): 2–16 column kernels so speculative verification reads weights once instead of repeating 1-column matvecs.
- **Low-bit, codebook & FP4 types** (`0000-02`, `0599`, `0601`–`0604`): planar weight layouts, SWAR byte decode, local-memory pre-shifted codebooks, multiply-spread decode, NVFP4 `GET_ROWS`/GEMM/int8-DPAS, MXFP4 GEMM, and F32-via-f16/K-sliced tiles (`0110`, `0596`).
- **Tile autotuning** (`tools/kq_tune/`): GA/exhaustive search over `TM`/`WG`/`AT`/`KSYNC` with drift normalization.

### 2. MoE Routing & Expert GEMMs
- **Tokens-as-DPAS-A & subgroup top-k router** (`0000-09`): weight rows map to lanes and tokens to the matrix tile; router executes in one subgroup per token.
- **Int8 DPAS expert tiles** (`0000-09`, `0190`, `0267`, `0592`, `0594`, `0595`, `0604`): narrow, 512-column wide, and route-packed 2D-block int8 MoE tiles for `IQ4_NL`, `IQ3_S`, `Q8_0`, `Q4_K`, and `Q4_0`.

### 3. Host-RAM Expert Cache & Prefill Streaming
- **USM host bank + VRAM slot cache** (`0000-03`, `0000-11`, inspired by Strata & FreeToken): cold experts live in pinned USM host memory, hot experts in VRAM slots; non-blocking two-step swaps run off the compute queue; residency updates in one write per adapt step; profiles save/restore via `--llama-expert-profile`.
- **Doorbell CPU misses & bank streaming** (`0000-03`, `0000-08`): AVX2 CPU threads compute the first missed experts concurrently with GPU hits (`LLAMA_EXPERT_CACHE_CPU_MISSES=1`); prefill streams bank tensors on a second queue (`GGML_OPENCL_BANK_STREAM=1`) and can temporarily borrow VRAM slots (`LLAMA_SLOT_LOAN_MIB`).

### 4. Attention at Depth
- **Depth-scaled split-K decode & DPAS prompt FA** (`0000-04`, `0097`, `0098`): splits keys across work-groups proportional to KV length; quantized `q8_0`/`q4_0` KV supported directly or via blockwise f16 conversion; head-512 FA for Gemma 4 (`0106`) and `FA_DPAS_64=x2` for GPT-OSS.
- **Inkling FA port & depth mix** (`0133`–`0226`, `0365`, inspired by `trellis-serve`): relative-position bias and sinks inside OpenCL prompt/decode FA (`GGML_OPENCL_FA_PORT`, `GGML_OPENCL_FA_PORT_SPLIT`) plus single-op depth mix (`GGML_OPENCL_DEPTH_MIX`).
- **Experimental paged KV streaming** (`0119`–`0132`): keeps a fixed KV page pool in VRAM and overlaps USM host page transfers on a second queue (`LLAMA_KV_STREAM_UNSAFE=1`, `GGML_OPENCL_FA_PAGED_OVERLAP=1`).

### 5. Recurrent State, Fusions & Launch Trimming
- **GatedDeltaNet & hyper-connections** (`0000-07`, `0442`, `0518`–`0571`, `0598`): chunk-pipelined GDN kernels, in-cache rollback snapshots, GDN replay, fused RoPE, conv+add tail fusion (`GGML_OPENCL_FUSE_CONV_ADD`), and laminar decode/prefill fusions (`CVT_FUSE`, `HC_NORM_ROW`, `F32MM_BM`, pooled indexer, grouped GDN glue).
- **Host/device sync & concurrency** (`0000-06`, `0488`–`0517`, `0583`, `0590`, `0591`): batched input copies, device-side greedy argmax + in-place logits (`ARCINT_GREEDY_DEVICE`, `ARCINT_LOGITS_INPLACE`), opt-in async tensor/sampled-ID reads, and per-device serialized OpenCL context (`docs/decisions/2026-12-19-opencl-one-context-many-threads.md`).

### 6. Speculative Decoding, Serving Hygiene & Companion Engines
- **Speculation** (`src/exec/llama_spec.cpp`, `llama_dflash.cpp`, `llama_dspark.cpp`, `0000-10`, `0588`, `0600`): KV-only MTP drafting with `min_p` and depth cutoffs, DFlash2 with device-resident features and opt-in device lattice walk, Inkling DSpark shortlist drafter, and acceptance watchdog.
- **Serving & admission** (`src/core/`): three admission tiers, `DOWNGRADE` load diagnostics (`0100`), `xe` VRAM spill guard, SWA window sizing + quantized-KV checkpoints (`0209`), loop guard (`detect -> door -> nudge -> slap -> abort`), strict request validation, feyntalk token mode, and Responses token-ID continuation splicing.
- **Looped architectures** (`0108`, `0114`, `0118`, `0406`–`0428`, `0597`): Dory nGPT looped blocks (SLM SLERP, per-request loop budget) and looped Qwen (`qwen35_loop`, `--llama-qwen35-loop-passes`).
- **Images & speech** (`0000-05`, `contrib/sdcpp/`, `contrib/whisper/`): fused RoPE, Q8_0 XMX, 3D conv, leaky ReLU, hybrid CPU/GPU Qwen3-TTS with `codeheadf16` mmproj, and OpenCL `whisper-server`.

## Notable Experiments Tried and Not Adopted

- **Shared-memory decoded weight tile (`load_tiles_q4_K`):** 46–59% slower on B60 than per-subgroup decode due to barrier/occupancy overhead.
- **Reordering DPAS accumulation chains (`0041`):** stayed within KL bar (`0.0057` vs `0.0060`) but flipped greedy coding answers from `10/10` to `2/10`; rejected by answer gate.
- **Fused Q/K RMS-norm + M-RoPE (`0074`):** no decode win on OpenCL (half of lanes idle behind two barriers); kept off.
- **OpenCL s8×s8 int8 QKᵀ over q8_0 KV (`0088`/`0089`):** 9–37% slower at 115k depth due to per-call Q quantization into SLM; kept off.
- **Grouped verify expert matvec (`0031`) & per-layer LFRU cache (`0055`):** regressed served decode on narrow verify windows / raised swap churn 1.5–2x; dropped.
- **Global input staging for CPU-island copies (`0078`):** regressed Flash-Next decode by 2.2%; dropped.
- **DFlash2 as default on dense Qwen3.8-27B:** slower than MTP 5 past short code prompts (-8% at 4k to -36% at 200k) and failed acceptance at 213k; kept opt-in.
- **Level-Zero-backed OpenCL (LEO):** no gain on B60 (-0.1 to -0.3% prefill); default OpenCL runtime retained.
