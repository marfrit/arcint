# `arcint` Concept Catalogue

Compact index of the kernel and engine techniques implemented in `arcint` and
`contrib/llama.cpp/patches`, plus notable experiments tried and rejected. Detailed switch
semantics and proof records live in [`docs/switches.md`](switches.md) and
[`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`](decisions/2026-12-18-audited-levers-off-unless-proven.md);
the Fusionator trace-to-fusion workflow is [`docs/fusionator.md`](fusionator.md).

The series carries two backends: **SYCL** (`0700`–`0783`) is the primary Battlemage backend,
**OpenCL** (`0000-01` .. `0625`) stays for runner-up models.

## Adopted Mechanisms

### 1. Quantized Matrix Products (Intel XMX DPAS & Integer Dot)
- **Integer-dot matvecs & fp16/int8 XMX DPAS GEMMs** (`0000-01`, `0099`, `0115`–`0117`): K-quant (`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`), `Q4_0`/`Q8_0`, and IQ types using Xe2 2D block loads, packed fp16 decode, and per-256 activation int8 DPAS (`Q4_K` never requantizes `Q5_K`/`Q6_K` to int8 — see `docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`).
- **SYCL ESIMD INT8 DPAS arms** (`0703`, `0704`, `0745`, `0746`, `0767`, `0772`, `0774`, `0782`): Xe2 ESIMD dense and routed-MoE GEMMs for `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `Q8_0`, `Q4_0`; online-dequant XMX arms; eager weight reorder (`0767`) with a unified reorder mirror (`0774`).
- **Few-column verify products** (`0000-01`, `0115`, `0400`, `0401`, `0783`): 2–16 column kernels so speculative verification reads weights once instead of repeating 1-column matvecs; on SYCL the laminar multi-column F32 matvec covers `1 <= N <= 8` (`0783`).
- **Low-bit, codebook & FP4 types** (`0000-02`, `0599`, `0601`–`0604`): planar weight layouts, SWAR byte decode, local-memory pre-shifted codebooks, multiply-spread decode, NVFP4 `GET_ROWS`/GEMM/int8-DPAS, MXFP4 GEMM, and F32-via-f16/K-sliced tiles (`0110`, `0596`).
- **Tile autotuning** (`tools/kq_tune/`): GA/exhaustive search over `TM`/`WG`/`AT`/`KSYNC` with drift normalization.

### 2. MoE Routing & Expert GEMMs
- **Tokens-as-DPAS-A & subgroup top-k router** (`0000-09`): weight rows map to lanes and tokens to the matrix tile; router executes in one subgroup per token.
- **Int8 DPAS expert tiles** (`0000-09`, `0190`, `0267`, `0592`, `0594`, `0595`, `0604`, `0782`): narrow, 512-column wide, and route-packed 2D-block int8 MoE tiles for `IQ4_NL`, `IQ3_S`, `Q8_0`, `Q4_K`, and `Q4_0`; on SYCL the same families behind the ESIMD arms.
- **MoE combine fusion** (`0763`): the expert-output reduction chain (`MUL` + `K_exp` VIEWs + `K_exp-1` ADDs) as one launch, with the byte-range guard fixed in `0763`.

### 3. Host-RAM Expert Cache & Prefill Streaming
- **USM host bank + VRAM slot cache** (`0000-03`, `0000-11`): cold experts live in pinned USM host memory, hot experts in VRAM slots; non-blocking two-step swaps run off the compute queue; residency updates in one write per adapt step; profiles save/restore via `--llama-expert-profile`.
- **Doorbell CPU misses & bank streaming** (`0000-03`, `0000-08`): AVX2 CPU threads compute the first missed experts concurrently with GPU hits (`LLAMA_EXPERT_CACHE_CPU_MISSES=1`); prefill streams bank tensors on a second queue (`GGML_OPENCL_BANK_STREAM=1`) and can temporarily borrow VRAM slots (`LLAMA_SLOT_LOAN_MIB`).
- **SYCL host-RAM MoE cache** (open work): USM registry + async DMA hooks for the Flash-Next SYCL Wave A.

### 4. Attention at Depth
- **Depth-scaled split-K decode & DPAS prompt FA** (`0000-04`, `0097`, `0098`): splits keys across work-groups proportional to KV length; quantized `q8_0`/`q4_0` KV supported directly or via blockwise f16 conversion; head-512 FA for Gemma 4 (`0106`) and `FA_DPAS_64=x2` for GPT-OSS.
- **SYCL DPAS flash attention** (`0702`, `0708`, `0709`, `0720`, `0744`, `0747`, `0754`, `0757`, `0764`): oneDNN FA with a quantized-KV staging cap and a `K>=256` threshold; TILE FA reading `q8_0`/`q4_0` K/V in-kernel; DPAS FA decode reading `q8_0` K with `q4_0` V; wide prefill tile (`NR16 = 4`, `KG = 2`) kept inside the 128-register file; bounded `kv_rows` gather.
- **Inkling FA port & depth mix** (`0133`–`0226`, `0365`, `0710`): relative-position bias and sinks inside prompt/decode FA (`GGML_OPENCL_FA_PORT`, `GGML_OPENCL_FA_PORT_SPLIT`) plus single-op depth mix (`GGML_OPENCL_DEPTH_MIX`); the SYCL twins are the dedicated ops of `0710`.
- **Experimental paged KV streaming** (`0119`–`0132`): keeps a fixed KV page pool in VRAM and overlaps USM host page transfers on a second queue (`LLAMA_KV_STREAM_UNSAFE=1`, `GGML_OPENCL_FA_PAGED_OVERLAP=1`).

### 5. Recurrent State, Fusions & Launch Trimming
- **GatedDeltaNet & hyper-connections** (`0000-07`, `0442`, `0518`–`0571`, `0598`, `0740`, `0773`): chunk-pipelined GDN kernels, in-cache rollback snapshots, GDN replay, fused RoPE, conv+add tail fusion (`GGML_OPENCL_FUSE_CONV_ADD`), and laminar decode/prefill fusions (`CVT_FUSE`, `HC_NORM_ROW`, `F32MM_BM`, pooled indexer, grouped GDN glue); on SYCL the GDN replay kernel (`0740`), the rows-form decline (`0741`) and the SLM2 FMA-folded wave-adaptive prefill (`0773`).
- **SYCL laminar fusions & the catalogue** (`0766`, `0768`, `0776`, `0778`, `0779`): `unary_scale` / `scale_mul` elementwise decode fusions, `mm_f32_k16_sub_bias` SLM fusion, `silu_dmmv_q8_0`, `dmmv_q8_0_scale`, `dot_sigmoid_mul_add`, `rms_norm_mul_sigmoid_mul`, `row_sum_norm_scale` — all declared in the 27-entry catalogue (`docs/fusionator.md`).
- **Host/device sync & concurrency** (`0000-06`, `0488`–`0517`, `0583`, `0590`, `0591`, `0751`, `0752`): batched input copies, device-side greedy argmax + in-place logits (`ARCINT_GREEDY_DEVICE`, `ARCINT_LOGITS_INPLACE`), opt-in async tensor/sampled-ID reads, per-device serialized OpenCL context (`docs/decisions/2026-12-19-opencl-one-context-many-threads.md`), and the SYCL on-device verify walk (`0751`) with the graph replay counters (`0752`).
- **ISA hygiene** (`0761`, `0770`, `0771`): private-VRAM-array elimination in `depth_mix`, `gdn_rpl`, `topk-moe`, `ssm_conv`, `lightning-indexer`, and the micro-op fixes of the memory-bound prefill/decode fast paths.

### 6. Speculative Decoding, Serving Hygiene & Companion Engines
- **Speculation** (`src/exec/llama_spec.cpp`, `llama_dflash.cpp`, `llama_dspark.cpp`, `0000-10`, `0588`, `0600`, `0613`, `0751`, `0775`, `0780`): KV-only MTP drafting with `min_p` and depth cutoffs, DFlash2 with device-resident features, on-device lattice walk, fused 16-lane grouped causal conv, Inkling DSpark shortlist drafter, and an acceptance watchdog.
- **Serving & admission** (`src/core/`): three admission tiers, `DOWNGRADE` load diagnostics (`0100`), `xe` VRAM spill guard, SWA window sizing + quantized-KV checkpoints (`0209`), loop guard (`detect -> door -> nudge -> slap -> abort`), strict request validation, feyntalk token mode, and Responses token-ID continuation splicing.
- **Looped architectures** (`0108`, `0114`, `0118`, `0406`–`0428`, `0597`, `0615`, `0618`): Dory nGPT looped blocks (SLM SLERP, per-request loop budget), looped Qwen (`qwen35_loop`, `--llama-qwen35-loop-passes`), Dory 2.0's dynamic loop count and `rs_replay` GDP rollback, and the Nanbeige looped transformer.
- **Images & speech** (`0000-05`, `contrib/sdcpp/`, `contrib/whisper/`): fused RoPE, Q8_0 XMX, 3D conv, leaky ReLU, hybrid CPU/GPU Qwen3-TTS with `codeheadf16` mmproj, and OpenCL `whisper-server`.

## Notable Experiments Tried and Not Adopted

- **Shared-memory decoded weight tile (`load_tiles_q4_K`):** 46–59% slower on B60 than per-subgroup decode due to barrier/occupancy overhead.
- **Reordering DPAS accumulation chains (`0041`):** stayed within KL bar (`0.0057` vs `0.0060`) but flipped greedy coding answers from `10/10` to `2/10`; rejected by the answer gate.
- **Fused Q/K RMS-norm + M-RoPE (`0074`):** no decode win on OpenCL (half of lanes idle behind two barriers); kept off.
- **OpenCL s8×s8 int8 QKᵀ over q8_0 KV (`0088`/`0089`):** 9–37% slower at 115k depth due to per-call Q quantization into SLM; kept off.
- **Grouped verify expert matvec (`0031`) & per-layer LFRU cache (`0055`):** regressed served decode on narrow verify windows / raised swap churn 1.5–2x; dropped.
- **Global input staging for CPU-island copies (`0078`):** regressed Flash-Next decode by 2.2%; dropped.
- **DFlash2 as default on dense Qwen3.8-27B:** slower than MTP 5 past short code prompts (-8% at 4k to -36% at 200k) and failed acceptance at 213k; kept opt-in.
- **Level-Zero-backed OpenCL (LEO):** no gain on B60 (-0.1 to -0.3% prefill); the default OpenCL runtime retained.
