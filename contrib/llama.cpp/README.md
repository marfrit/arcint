# Patches Carried Against Pinned `llama.cpp`

`arcint` builds against upstream `llama.cpp` pinned at **`74e7f44650e264c311e777cd894e24f9847dc050`** (`74e7f44`) with the **497** patches in [`patches/`](patches/) applied in byte order:

```bash
contrib/llama.cpp/apply-series.sh <llama.cpp>
```

Each patch carries its own detailed rationale, switches, and verification record in its commit header (`git log` / `head -n 40 patches/<file>`). For the full environment-switch catalogue and proof policy, see [`docs/switches.md`](../../docs/switches.md) and [`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`](../../docs/decisions/2026-12-18-audited-levers-off-unless-proven.md).

## Series Overview

### Folded Base (`0000-01` .. `0000-12`, 12 patches)

Original patches `0001`–`0096` were folded by topic; see [`patches/FOLDED.md`](patches/FOLDED.md) for the exact old-number mapping.

| Patch | Subsystem |
|---|---|
| `0000-01-kquant-integer-dpas.patch` | Intel integer-dot matvecs, fp16/int8 XMX DPAS GEMMs, 2D block loads (Xe2), searched tile shapes |
| `0000-02-lowbit-iq-types.patch` | IQ2_XS / IQ3_XXS / IQ4_XS / IQ4_NL / Q4_0 / Q8_0 kernels, SWAR decode, local codebooks, XMX Q8_0 GEMM |
| `0000-03-expert-cache-and-bank.patch` | Host-RAM USM expert bank, VRAM slot cache, non-blocking swaps, bank streaming, CPU-miss doorbell |
| `0000-04-attention-at-depth.patch` | Decode & prompt DPAS flash attention, quantized KV (`q8_0`/`q4_0`), GQA staged & int8 QK |
| `0000-05-image-speech-and-transform-ops.patch` | 3D conv, leaky ReLU, Qwen3-TTS valid frames, FWHT Hadamard KV rotation |
| `0000-06-graph-launches-and-transfers.patch` | Multi-device context handling, input-copy batching, uniform workgroups, decode launch trimming |
| `0000-07-gdn-and-fusions.patch` | GatedDeltaNet kernels, snapshots, replay, fused RoPE, QK-norm+RoPE, hyper-connection ops |
| `0000-08-kv-windows-and-slot-loan.patch` | KV cell windows, per-sequence attention, reserved cells, prefill slot loan (`llama_context_slot_loan_*`) |
| `0000-09-moe-routing-gemm-tiles.patch` | MoE tokens-as-DPAS-A, subgroup top-k router, int8 DPAS MoE prompt tiles |
| `0000-10-mtp-and-speculation.patch` | Masked nextn rows, MTP KV-only fast path, fast top-k, round-trip trimming |
| `0000-11-expert-cache-diagnostics.patch` | Expert route tracing, cache save/profile, USM alias pages |
| `0000-12-tests.patch` | `test-backend-ops` and host unit test additions for the base series |

### Incremental Series (`0097` .. `0625`, 428 patches)

| Range | Count | Focus |
|---|---:|---|
| `0097`–`0118` | 22 | Depth-scaled FA splits, dense Q4_0/Q8_0/Q3_K/Q2_K XMX & few-column kernels, `DOWNGRADE` reporting, Gemma 4 head-512 FA, Dory looped nGPT & dynamic loop count |
| `0119`–`0132` | 65 | Experimental paged KV host-streaming pool (`LLAMA_KV_STREAM_UNSAFE=1`, `GGML_OPENCL_FA_PAGED_OVERLAP=1`), GQA verify 9–64 rows, GDN replay fixes |
| `0133`–`0239` | 87 | Inkling 2 Mini (`inkling2_loop`, relative-bias & sinks FA, depth-mix stack, FA port, DSpark drafter), SWA window checkpoints for quantized KV (`0209`), split-plane write guards (`0230`/`0231`), `GGML_MAX_SRC=20` / `GGML_MAX_OP_PARAMS=80` |
| `0240`–`0355` | 46 | Route-packed 2D-block int8 MoE GEMM, conv+add tail fusion (`GGML_OPENCL_FUSE_CONV_ADD`), port fixes for pin `74e7f44` |
| `0356`–`0449` | 55 | Inkling indexed-bias fix (`0365`), 9–15 column few-col kernels (`0400`/`0401`), looped Qwen (`qwen35_loop`, `--loop-passes`), GPT-OSS Q5_0 experts & routing fusions, copy-kernel coordinate fixes |
| `0450`–`0517` | 52 | GPT-OSS prompt/decode speedups (`GGML_OPENCL_FA_DPAS_64`), Qwen4-35B-A3B decode (queued logits/argmax on device, Q8 row-split, adjacent product fusions) |
| `0518`–`0589` | 70 | Laminar decode & prefill fusions (`CVT_FUSE`, `HC_NORM_ROW`, `F32MM_BM`, pooled indexer, grouped GDN glue), per-device OpenCL context lock (`0583`), 0119 paged-slot guard (`0587`), speculative verify top-k (`0588`) |
| `0590`–`0625` | 31 | Async `get_tensor_async` & sampled-ID reads (`0590`/`0591`), Q4_K int8 expert tile & unrolled matvec (`0592`/`0593`), IQ3_S wide & 2D expert tiles (`0594`/`0595`), F32 K=2560 tile (`0596`), SLM nGPT SLERP (`0597`), HC decode fusions (`0598`), NVFP4 `GET_ROWS`/GEMM/int8-DPAS (`0599`/`0601`/`0602`), on-device DFlash walk (`0600`), MXFP4 GEMM (`0603`), Q4_0 int8 expert GEMM (`0604`), arcwell NVMe→VRAM P2P expert fill (`0605`), on-device greedy verify reduction (`0606`), masked argmax fold (`0612`), fused 16-lane DFlash2 grouped causal conv (`0613`), rectangular GDN states (`0614`), Dory 2.0 arch + dynamic loops (`0615`), Neutrino-2 FV51 quant types & ops (`0616`), Neutrino-2 `inkling2_loop` loader (`0617`), nanbeige looped arch (`0618`), rect-GDN Intel Xe2 kernels & sin/cos unary (`0619`), Neutrino-2 FV51 Intel Xe2 OpenCL kernels (`0620`), Neutrino-2 EAGLE-3 v2 NF4 draft head (`0621`), Dory 2.0 `rs_replay` GDP rollback for self-speculative loop decoding (`0622`), Neutrino-2 OpenCL SLM codebook/tile/activation staging + route-packed `BM=8` multi-token trellis kernels (`0623`), Neutrino-2 FV51 `cb65k` L2 LUT + SG16 XMX INT8 DPAS trellis/repack + `BM=8`/DPAS NF + F16 `LOOP_CONTROL` (`0624`), Neutrino-2 FV51 INT8 DPAS NF + K-split MoE/LM cache + SG16 coalesced rotation + interleaved `moe_combine` fusion + EAGLE-3 v2 GPU tensor placement (`0625`) |

### Incremental Series (`0700` .. `0783`, 54 patches)

| Range | Count | Focus |
|---|---:|---|
| `0700`–`0722` | 13 | Intel SYCL backend, opt-in ftrace hooks, oneDNN FA thresholds, XMX/ESIMD dense GEMM arms, sycl downgrade lines, Inkling-2 fusions & ops, TILE FA quantized-KV |
| `0730`–`0759` | 20 | Fusionator trace & calibration (`0730`/`0731`), GDN replay & decline, DPAS FA wide prefill tile, on-device verify walk (`0751`) & graph counters (`0752`) & broadcast f32 MUL_MAT (`0753`), deterministic GEMM (`0748`), top-k mask & ordered (`0749`/`0750`) |
| `0760`–`0783` | 21 | B70 prefill XMX (`0758`) & ISA fixes (`0761`), laminar & decode fusions, 0766/0768 unlock (`0776`), im2col KW=4 fast path (`0777`), Qwen4 decode dmmv fusions (`0778`), GDN output norm+gate & router norm+scale (`0779`), SYCL laminar multi-column F32 matvec for 1 <= N <= 8 (MoE router + shared-expert gate) + `dot_sigmoid_mul_add` extension to N=2..8 (`0783`) |

## Reference Drafts & Attribution

- [`drafts/`](drafts/) holds `#ifdef *_DRAFT_REFERENCE`-guarded reference kernels, design notes, and pre-integration drafts (indexed by [`drafts/README.md`](drafts/README.md), checked by `drafts-index`).
- `patch-attribution-baseline.txt` is the frozen baseline for `tools/patch_attribution_lint.py` (every post-baseline patch must carry a valid `Co-Authored-By:` trailer).

## Moving the Pin

Moving `LLAMA_COMMIT` is a standalone release task, never an ad-hoc fix for a single patch:

1. Update `LLAMA_COMMIT` and `LLAMA_TARBALL_SHA256` together in `contrib/packaging/arcint/build-deb.sh` and `docker/Dockerfile.arcint` (the container build verifies both match).
2. Port patches in order onto the new commit, regenerating each patch cleanly so `apply-series.sh` applies with zero fuzz (`test_patch_series_order.py`).
3. Re-run `test-backend-ops` on Battlemage across every touched op family (`MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `SSM_CONV`, `GET_ROWS`, `CPY`, `SET_ROWS`, `TOP_K`, `FILL`, `RMS_NORM`, `SOFT_MAX`) and verify KL <= 0.03 nats against CPU reference.
4. Run the served acceptance gate against the previous release (`docs/decisions/2026-12-10-answer-quality-release-gate.md`, `tests/acceptance/`).
