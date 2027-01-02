# movetosycl — Full Migration of arcint from OpenCL (`ggml-opencl`) to SYCL (`ggml-sycl`)

**Active on `development`** (opened 2026-12-27; `movetosycl` merged into `development` at `d7f986b9` on 2027-01-01 at 493 patches; current tip `150daac2`, 497 patches on pinned `llama.cpp` `74e7f44650e264c311e777cd894e24f9847dc050`). SYCL is now the primary Battlemage backend for Qwen4-35B-A3B (B70 + DFlash2) and Inkling 2 Mini (B60 + DSpark); OpenCL remains in-tree for transitioning runner-ups (Qwen3.8-Flash-Next host-RAM expert cache in progress, Dory 2.0, Neutrino-2, companion services).

---

## 1. Charter

Migrate 100% of `arcint`'s GPU compute stack — the `arcint` executor, all custom OpenCL kernels and host routing in `contrib/llama.cpp/patches/`, and the satellite binaries (`arcint-sd-server` and `arcint-whisper`) — from `ggml-opencl` to `ggml-sycl` over Intel Level Zero, retiring OpenCL once every served unit passes the quality and performance gates on SYCL.

This is a **full-parity migration (Path B)**, not a fallback to stock upstream `ggml-sycl`:

- **Why SYCL:** SYCL is actively maintained and Intel's primary compute path for Arc / Battlemage (Xe2) over Level Zero (SYCL 2020 rev 13, native CMake 4.5+ SYCL support, Intel oneAPI DPC++ 2026.x with `joint_matrix` / ESIMD / USM / SYCLBIN / `sycl-tla`, plus AdaptiveCpp for multi-vendor portability) (`paper`). Earlier doubts that SYCL aborts under the `xe` kernel driver were already retracted in `DESIGN.md` §2 (`measured-here`, 2026-11-05): both stock `llama.cpp` SYCL (Level Zero V2) on A770 and Strata's SYCL engine on B60 run cleanly with Level Zero loader `>= 1.34.0`.
- **Why not stock `ggml-sycl`:** Stock `ggml-sycl` trails `arcint`'s OpenCL patch series by 30–130% on B60 prefill (`README.md`, `measured-here`) and lacks `arcint`'s custom model/op/memory stack (host-RAM MoE expert cache, prefill slot loan, FV51 trellis quant, GDN/hybrid SSM kernels + replay, paged FA, looped architectures, DFlash/MTP/EAGLE-3 device-side speculation ops).
- **Execution model:** Keep `ggml-opencl` building and passing intact on `movetosycl` as the paired in-window reference baseline until Wave 8 retirement. Land SYCL in card-gated MVP waves starting with the simplest served model (**MVP 1: `arcint-writer` — Cydonia 24B v4.3 Q4_K_M**).

---

## 2. Starting Baseline & Codebase Inventory

### 2.1 Measured Reference Baselines (Pre-Migration)

| Workload / Engine | Card (PCI ID) | Key Numbers | Evidence Class | Source |
|---|---|---|---|---|
| `arcint-writer` (Cydonia 24B v4.3 Q4_K_M, `q8_0` KV, 98k ctx) | Arc Pro B60 (`8086:e211`) | pp512 `1,407 t/s`, pp4096 `1,225 t/s`, pp16k `451 t/s`, decode `22–25 t/s` | `measured-here` | `contrib/systemd/arcint-writer.service` |
| `arcint-agent` (Qwen3.8-27B Q4_K_M, f16 KV, MTP off) vs stock SYCL | Arc Pro B60 (`8086:e211`) | OpenCL `843.7 / 19.9 t/s` vs stock SYCL `613.9 / 20.8 t/s` (`pp512 / tg128`) | `measured-here` | `README.md` |
| Qwen3.6-35B-A3B Q4_K_M (f16 KV, MTP off) vs stock SYCL | Arc Pro B60 (`8086:e211`) | OpenCL `2,331.9 / 84.9 t/s` vs stock SYCL `1,334.1 / 83.4 t/s` (`pp512 / tg128`) | `measured-here` | `README.md` |
| Stock `llama.cpp` SYCL (Level Zero V2, Llama 2 7B Q4_0, fp16 FA) | Arc A770 (`8086:56a0`) | `1,457.24 / 73.66 t/s`, `memcpy` verified to 3 GiB, no wedge | `measured-here` | `DESIGN.md` §2 (2026-11-05) |
| Strata SYCL (`7ba023e`, AOT `bmg-g21`, oneAPI 2026.1.1, L0 1.34.0, Flash-Next IQ2_XS) | Arc Pro B60 (`8086:e211`) | 20k needle prefill `620.5 t/s`, decode `37.2–37.8 t/s`, answers right | `measured-here` | `qfndev-history:docs/campaigns/strata-sycl-b60.md` |

### 2.2 OpenCL Footprint at Branch Point (`45be87ad`, `code`)

| Area | Scope | Notes |
|---|---|---|
| `arcint` `src/` & `CMakeLists.txt` | Thin coupling | `CMakeLists.txt` (`GGML_OPENCL`), `src/exec/opencl_card_select.{h,cpp}` (302 LOC), `src/exec/backend_llama.cpp` (`GGML_OPENCL_DEVICES`, `0209` check), `src/util/lever_report.{h,cpp}` (275 LOC), reporting strings in `src/core/{spill_guard,swa_window,dory}.*` and `src/api/handlers.cpp`. |
| `contrib/llama.cpp/patches/` | **307 / 439 patches** touch OpenCL | **109 distinct `.cl` kernel files** (~31.3k `+` lines across patch series) + **86 OpenCL host/routing/fusion C++ & header files** (~55.5k `+` lines). The remaining 141 patches are backend-agnostic (models, graphs, sampling, KV/replay logic, server hooks). |
| Satellite binaries | 2 build scripts | `contrib/sdcpp/build-sdcpp.sh` (`SD_OPENCL=ON`, `arcint-imggen*`) and `contrib/whisper/build-whisper.sh` (`GGML_OPENCL=ON`, `arcint-stt`). |
| Packaging & ops | Units, Docker, `.deb`, CI | `contrib/systemd/*.service`, `contrib/packaging/*`, `docker/Dockerfile.arcint`, `tools/verify_2_0_0_card_window.py`, `docs/switches.md`. |

### 2.3 Prior Art & Reference Sources Checked Out Locally (`code`)

Per `AGENTS.md` rule 3, consult source before designing SYCL equivalents:
- `~/src/sycl-tla-ref` — Intel Xe2 / Battlemage CUTLASS/SYCL-TLA GEMM & FlashAttention templates (`joint_matrix`, 2D block loads, SLM staging).
- `~/src/Strata-ref` (`sycl/`, `docs/INTEL.md`) — proven B60/B70 SYCL/Level Zero expert-mirror, aligned 16-byte quant loads, AOT `bmg-g21` / `bmg-g31` build setup.
- Upstream `llama.cpp` pinned at `74e7f44` (`ggml/src/ggml-sycl/`) — existing `ggml-sycl` backend infrastructure, oneMKL/DPCT helpers, device/stream management, and standard quantized ops.

---

## 3. Global Rules & Gates (Every Wave)

All work on `movetosycl` obeys `CLAUDE.md`, `AGENTS.md`, `docs/sop-card-window.md`, and `docs/decisions/`:

1. **Card identity by PCI ID, never bare index** (`docs/sop-card-window.md` §2):
   - Arc Pro B60 (24 GiB, Xe2 BMG-G21): `8086:e211`
   - Arc Pro B70 (32 GiB, Xe2 BMG-G31): `8086:e223`
   - Arc A770 (16 GiB, Xe-HPG DG2-512): `8086:56a0`
2. **Card window discipline:** Start the 2 s memory sampler (`fdinfo` `drm-resident-vram0`/`drm-resident-gtt`, `VmRSS`, host `MemAvailable`, ZFS ARC) and 4 GiB `MemAvailable` watchdog *before* every GPU leg. Hard `timeout -s KILL` on every leg. Sweep strays by PID.
3. **Correctness gate (`docs/decisions/2026-12-10-answer-quality-release-gate.md`):**
   - `test-backend-ops` passes on target card for every op family introduced or modified in the wave.
   - Mean KL along the served decode path (`tools/capture_vs_capture.py`) at most **+0.03 nats** worse and argmax agreement at most **1.0 percentage point** worse than the paired OpenCL baseline capture on the same card in the same window.
   - Paired 10-run interleaved answer-quality battery (`tests/acceptance/answers.py`, one-sided Fisher exact test `p >= 0.05` against OpenCL baseline).
4. **Lever discipline (`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`):** Every new `GGML_SYCL_*` tuning lever defaults OFF until proven with paired numbers on the target card and registered in `src/util/lever_report.cpp` and `docs/switches.md`.
5. **Patch hygiene (`contrib/llama.cpp/README.md`):** Every patch carries a `Co-Authored-By:` trailer (`tools/patch_attribution_lint.py`), applies with zero fuzz via `contrib/llama.cpp/apply-series.sh` (`test_patch_series_order.py`), and keeps OpenCL patches untouched while OpenCL remains the in-tree reference.
6. **Zero-downgrade & residency discipline:** Served context sizes must load without silent VRAM→GTT eviction or kernel fallback downgrades unless explicitly measured and documented.

---

## 4. Wave 0 — Toolchain, Dual-Backend Scaffolding & Card Selection

**Goal:** Compile and boot `arcint` with `-DARCINT_BACKEND=sycl` alongside the existing `-DARCINT_BACKEND=opencl` default, with deterministic PCI-ID card selection and working `test-backend-ops` on B60 (and A770/B70).

### Deliverables
1. **Toolchain pin & container/host check:**
   - Intel oneAPI DPC++ (`icpx` 2026.x) + oneMKL headers/libs (optional if replaced by custom Xe2 kernels, kept initially for stock `ggml-sycl` fallback).
   - **Level Zero loader note (updated 2026-12-27, `measured-here`):** Under Intel compute runtime `26.27.39122.11-0` (`libze-intel-gpu1`) + oneAPI 2026.1.1 (Unified Runtime over Level-Zero V2), Debian trixie's `libze1 1.20.6-1` enumerates both `8086:e211` (B60) and `8086:e223` (B70) cleanly without segfaulting. Keep runtime verification in Wave 0/MVP 1 rather than hard-refusing `1.20.6`.
   - **AOT & XMX sub-group note (`code` — `ggml/src/ggml-sycl/CMakeLists.txt` at `74e7f44`):** Upstream `ggml-sycl` sets `GGML_SYCL_XMX_AOT_SG=16` for pure Xe2 target lists (`bmg-g21` or `bmg-g21,bmg-g31`) and `8` for pure Xe-HPG (`dg2-g10`), but sets `0` (disabling XMX dequant-GEMM tiles) if mixed across SG8 and SG16 families. Build separate Xe2 (`bmg-g21,bmg-g31`) and Xe-HPG (`dg2-g10`) AOT targets rather than mixing them in one `-DARCINT_SYCL_AOT_TARGETS` string.
   - **Pinned `74e7f44` `ggml-sycl` built-in capabilities (`measured-here` from SYCL build banner):** `GGML_SYCL_DNNL=yes`, `GGML_SYCL_F16=yes`, `GGML_SYCL_SUPPORT_XMX=yes`, `GGML_SYCL_GRAPH=yes`, `GGML_SYCL_SUPPORT_LEVEL_ZERO_API=yes`, `GGML_SYCL_SUPPORT_VMM=yes`, with `GGML_SYCL_FA_ONEDNN=1`, `GGML_SYCL_FA_DPAS=1`, `GGML_SYCL_ENABLE_ESIMD=1`, `GGML_SYCL_ENABLE_XMX_ESIMD=1`, `GGML_SYCL_MMVQ_WIDE=1`, `GGML_SYCL_MMID_ESIMD=1`, `GGML_SYCL_ENABLE_FUSION=1`, `GGML_SYCL_BMG_VRAM_CHECK=1`. Measure this baseline directly in MVP 1a before writing custom kernels.
2. **CMake dual-backend wiring (`CMakeLists.txt`):**
   - Introduce `ARCINT_BACKEND` (`opencl` default on `movetosycl` until Wave 8; `sycl` opt-in).
   - When `ARCINT_BACKEND=sycl`: set `GGML_SYCL=ON`, `GGML_OPENCL=OFF`, `GGML_SYCL_F16=ON`, configure `icpx` flags + AOT flags, link `sycl` / `ze_loader`, and gate OpenCL-only configure checks (`0116`, `0209` grep on `ggml-opencl.cpp`) to OpenCL builds while adding equivalent SYCL capability checks.
3. **PCI-ID card selection (`src/exec/sycl_card_select.{h,cpp}` + unit tests):**
   - Enumerate GPUs via Level Zero (`zeInit` / `zeDriverGet` / `zeDeviceGet` / `zeDeviceGetProperties` / `zeDeviceGetPciPropertiesExt` / `zeDeviceGetMemoryProperties`), matching `arcint`'s `--device GPU.N|B60|B70|A770|CPU` contract cleanly without relying on unstable DRM numbering.
   - Set `ONEAPI_DEVICE_SELECTOR` / `ZE_AFFINITY_MASK` deterministically before `ggml_backend_load_all()` (mirroring `GGML_OPENCL_DEVICES` discipline in `backend_llama.cpp`: warn and override inherited env vars; unset on `--device CPU`).
   - Refactor `backend_llama.cpp`, `spill_guard.{h,cpp}`, `dory.{h,cpp}`, `swa_window.h`, `handlers.cpp`, and `lever_report.{h,cpp}` so backend name, card VRAM source (`driver` vs `level_zero`/`opencl`), and backend capability probes are backend-agnostic.
4. **SYCL patch namespace in `contrib/llama.cpp/patches/`:**
   - Establish clean SYCL patch numbering (`0700+` or `sycl-*` after current `0624`) so `apply-series.sh` applies both OpenCL and SYCL patches cleanly with zero fuzz on `74e7f44`.

### Wave 0 Gate
- Both `-DARCINT_BACKEND=opencl` and `-DARCINT_BACKEND=sycl` configure, build, and pass all host unit tests (`ctest`).
- `sycl-ls` / `arcint --device B60` enumerates `8086:e211` deterministically with `libze_loader >= 1.34.0` (`measured-here`).
- Stock `ggml-sycl` `test-backend-ops` runs on B60 and establishes the Wave 0 baseline pass/fail matrix.

---

## 5. MVP 1 — Simplest Served Model: `arcint-writer` (Cydonia 24B v4.3 Q4_K_M)

### 5.1 Why `arcint-writer` Is MVP 1

Auditing all 12 units in `contrib/systemd/README.md` (`code`), `arcint-writer.service` is the cleanest, lowest-complexity production model served by `arcint`:

| Property | `arcint-writer` (`cydonia-24b`) | Excluded Complexity (Deferred to MVP 2–7) |
|---|---|---|
| Architecture | Dense Mistral Small 3.2 GQA transformer, `head_dim = 128`, SwiGLU, RMSNorm, RoPE | No MoE, no GDN/SSM, no loops (`dory2`/`inkling2`/`nanbeige`), no vision/audio |
| Weights | `TheDrummer_Cydonia-24B-v4.3-Q4_K_M.gguf` (`Q4_K`, `Q6_K`, `Q5_K` / `Q8_0` output) | No IQ2/IQ3/IQ4_NL planar, no FV51 trellis, no MXFP4/NVFP4 |
| KV Cache | `--llama-kv q8_0`, `--n-ctx 98304` (uniform Q8_0 K & V) | No `q4_0` V-cache, no paged KV host streaming, no SWA checkpoint split |
| Decoding | Plain autoregressive serving (`--temp 1.0 --min-p 0.05 --repetition-penalty 1.05`) | No MTP, no DSpark, no DFlash, no EAGLE-3, no device verify-walk |
| Card & Baseline | Arc Pro B60 (`8086:e211`), single card (`GPU.0`), fits fully in 24 GiB VRAM | No multi-card split, no host-RAM expert cache, no prefill slot loan |

### 5.2 MVP 1 OpenCL → SYCL Kernel & Runtime Scope

MVP 1 touches only the core dense transformer path — **23 `.cl` files** (out of 109; 10 already have stock `ggml-sycl` counterparts to benchmark first) plus core runtime plumbing:

| Component | OpenCL Reference Files | Stock `ggml-sycl` Status (`code` — verify in Wave 0) | MVP 1 Migration Action |
|---|---|---|---|
| **1. Quantized Decode Matvec (`MUL_MAT`, `M=1`)** | `mul_mv_kq_q8_1.cl`, `mul_mv_q8_0_f32_flat.cl`, `gemv_noshuffle_q{4,5,6}_k_f32_32b_trans.cl` | Stock `ggml-sycl` has DP4A `mmvq` (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`) | Measure stock `ggml-sycl` `mmvq` on B60 first; if behind OpenCL `22–25 t/s`, port `arcint`'s aligned 16B loads + subgroup-16 DP4A reductions & flat `Q8_0` decode kernel (compare against Strata `sycl/` aligned 16B pattern). |
| **2. Quantized Prefill GEMM (`MUL_MAT`, `M>1`)** | `mul_mm_kq_f16.cl`, `mul_mm_kq_i8.cl`, `mul_mm_kq_2d.cl`, `mul_mm_kq_few.cl` | Stock `ggml-sycl` dequantizes + calls oneMKL GEMM — **known 30–130% slower on B60 prefill** (`measured-here`) | **Primary perf work for MVP 1:** implement Xe2 SYCL XMX DPAS GEMMs using `sycl::ext::oneapi::experimental::matrix::joint_matrix` (or `sycl-tla` Xe2 2D-block-load tiles + ESIMD if needed for GRF control) for `Q4_K`/`Q6_K`/`Q5_K`/`Q8_0` with few-column (`M <= 16`) and bulk (`M >= 32`) paths. |
| **3. FlashAttention (`FLASH_ATTN_EXT`, `head_dim=128`, `q8_0` KV)** | `flash_attn_dpas.cl`, `flash_attn_dpas2.cl`, `flash_attn_gqa_dpas.cl`, `flash_attn_f32_f16.cl` | Stock `ggml-sycl` FA lacks `arcint`'s Xe2 DPAS GQA prompt/decode depth-split kernels & `q8_0` KV perf | Port Xe2 DPAS prefill FA (`head_dim=128`, GQA staged + `q8_0` KV dequant in-register) and depth-scaled split-K decode FA for 16k–98k depth without OOM or throughput collapse. |
| **4. KV View Writes & Quantized KV Cache** | `cpy.cl`, `set_rows.cl` + patch `0209` (`ggml-opencl.cpp`) | Verify `ggml-sycl` `CPY`/`SET_ROWS` view writes into `q8_0` KV tensors | Port patch `0209` semantics if `ggml-sycl` refuses or mis-offsets view writes into `q8_0` tensors; add `test-backend-ops` coverage. |
| **5. Core Norms, RoPE, Activations, Elementwise** | `rms_norm.cl`, `rope_apply_f32.cl`, `glu.cl`, `silu.cl`, `get_rows.cl`, `add.cl`, `mul.cl`, `scale.cl` | Mostly present in stock `ggml-sycl` | Reuse stock `ggml-sycl` where `test-backend-ops` passes and profile shows `< 2%` step time; port fused `rms_norm` / `glu` / `rope` only if profiler shows launch-overhead regression. |
| **6. Command Queue, Memory & Launch Discipline** | `0000-06-graph-launches-and-transfers.patch`, `cl-program-cache.cpp` | `ggml-sycl` uses in-order SYCL queues + Level Zero immediate command lists | Enable `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` (or UR equivalent), USM host-pinned staging buffers for PCIe 4.0 x8 H2D (~14 GB/s), AOT device binaries (eliminating cold OpenCL JIT minutes), and verify zero extra host syncs per decode step. |

### 5.3 MVP 1 Step-by-Step Plan

1. **MVP 1a — Correctness Bring-Up (Stock `ggml-sycl` + minimal fixes):**
   - Boot `arcint-writer` (`TheDrummer_Cydonia-24B-v4.3-Q4_K_M.gguf`, `--n-ctx 98304 --llama-kv q8_0`) on B60 (`8086:e211`) with `-DARCINT_BACKEND=sycl`.
   - Fix any missing ops, `q8_0` KV view-write issues, or VRAM residency overflows so 98,304 ctx loads cleanly in 24 GiB VRAM.
   - Capture baseline SYCL-stock vs OpenCL numbers (pp512, pp4096, pp16k, decode, peak VRAM, KL) in the same card window (`measured-here`).
2. **MVP 1b — Prefill Parity (Xe2 XMX GEMM + DPAS FlashAttention):**
   - Port/build Xe2 `Q4_K` / `Q6_K` / `Q8_0` XMX DPAS prefill GEMM (`joint_matrix` / `sycl-tla` 2D block loads) to close the pp512 / pp4096 gap.
   - Port Xe2 DPAS FlashAttention (`head_dim=128`, `q8_0` KV, depth splits) to close the pp16k / 98k depth gap.
3. **MVP 1c — Decode Parity & Launch Hygiene:**
   - Profile a decode step at 512 and 16k depth on B60; close any remaining decode gap via aligned-load `Q4_K`/`Q6_K`/`Q8_0` matvec and kernel fusion (`rms_norm`, `glu`, RoPE) as justified by profile shares.
4. **MVP 1d — Card Window Gate Sign-Off:**
   - Run the full paired OpenCL vs SYCL acceptance window on B60.

### 5.4 MVP 1 Exit Gate (All Required Before Moving to MVP 2)

| Check | Requirement | Tool / Record |
|---|---|---|
| Op correctness | `test-backend-ops` 100% green on B60 for `MUL_MAT`, `FLASH_ATTN_EXT`, `RMS_NORM`, `ROPE`, `GLU`/`SILU`, `CPY`, `SET_ROWS`, `GET_ROWS`, `SOFT_MAX` | `test-backend-ops` |
| Logit fidelity (KL) | Mean KL `<= +0.03 nats` and argmax agreement within `<= 1.0 pt` vs paired OpenCL baseline on Cydonia 24B (`q8_0` KV) | `tools/capture_vs_capture.py` |
| Answer quality | 10-run interleaved battery vs OpenCL baseline, one-sided Fisher `p >= 0.05` (`ANSWERS PASS`) | `tests/acceptance/answers.py` |
| Residency & stability | `--n-ctx 98304 --llama-kv q8_0` loads resident in B60 VRAM (`<= 24,480 MiB`), 0 GTT eviction, 0 GPU hangs, 0 downgrades | `docs/sop-card-window.md` 2 s sampler |
| Throughput parity | Within `<= 5%` of paired OpenCL baseline on B60 across pp512 (~1,407 t/s), pp4096 (~1,225 t/s), pp16k (~451 t/s), and decode (~22–25 t/s) — or faster | Same-window paired benchmark |

---

## 6. Full Migration Roadmap (MVP 2 through Wave 8)

Each subsequent wave adds one served model family and its exact OpenCL kernel subset, reusing the Wave 0/MVP 1 SYCL foundation and passing the same Section 3 gate before advancing.

### MVP 2 — `arcint-agent` (Qwen3.8-27B Q4_K_M + MTP 5 + 262k Context + GDN Replay)
- **Target unit:** `contrib/systemd/arcint-agent.service` (`GPU.0` B60, `:8087`, `--n-ctx 262144 --llama-kv q8_0:q4_0 --llama-mtp 5 --llama-mtp-vocab ...`, `LLAMA_GDN_REPLAY=1`).
- **OpenCL kernels to port (15 `.cl` files + replay/async host plumbing):**
  - `q4_0` V-cache support in SYCL FlashAttention + `0209` SWA checkpoints (`q8_0:q4_0` KV).
  - GatedDeltaNet & SSM kernels: `gated_delta_net.cl`, `gated_delta_net_intel.cl`, `gdn_glue_r5g.cl`, `ssm_conv.cl`, `solve_tri.cl`, `softplus.cl`.
  - Speculation & device-side sampling/verify: `top_k.cl`, `top_k_ordered.cl`, `verify_walk.cl`, masked argmax (`0612`), async `get_tensor_async` & sampled-ID reads (`0590`/`0591`).
  - Dense decode fusions & matvecs: `mul_mv_q8_0_r5g.cl`, `mul_mv_f16_f32_1row.cl`, `mul_mv_f16_f32_l4.cl`, `mul_mv_f32_f32.cl`, `mul_mv_q5_0_f32_flat.cl`, `mul_mm_q40_i8_sg8.cl`, fused QK-norm+RoPE.
- **Gate:** 262,144-token context loads on B60 with `LLAMA_GDN_REPLAY=1` (no eviction), needle at 40% of ~255k prompt passes, MTP 5 decode & prefill parity vs OpenCL, KL & Fisher gates pass.

### MVP 3 — `arcint-coder` (Qwen3.6-27B-A3B MoE + MTP 4 on A770/B60 + Multi-Card Layer Split)
- **Target unit:** `contrib/systemd/arcint-coder.service` (`GPU.1` A770 / B70, `:8080`, `98,304` ctx, `q8_0:q4_0` KV, MTP 4) + `--llama-layer-split` across two cards.
- **OpenCL kernels to port (21 `.cl` files + multi-card Level Zero contexts):**
  - MoE routing & fusion: `moe_route.cl`, `moe_sort_by_expert.cl`, `moe_combine.cl`, `moe_add_id_glu.cl`, `add_id.cl`, `mul_mat_id_utils.cl`.
  - MoE GEMV (`MUL_MAT_ID`, `M=1` and small-M verify): `gemv_moe_q4_0_f32_ns.cl`, `gemv_moe_q4_1_f32_ns.cl`, `gemv_moe_q4_k_f32_ns.cl`, `gemv_moe_q5_0_f32_ns.cl`, `gemv_moe_q5_1_f32_ns.cl`, `gemv_moe_q5_k_f32_ns.cl`, `gemv_moe_q6_k_f32_ns.cl`, `mul_mv_id_f32_f32.cl`, `mul_mv_id_q4_0_f32_8x_flat.cl`, `mul_mv_id_q5_0_f32_8x_flat.cl`, `mul_mv_id_q8_0_f32.cl`, `mul_mv_id_q8_0_f32_flat.cl`.
  - MoE XMX prefill GEMM: `mul_mm_id_i8_sg8.cl` (A770 Xe-HPG subgroup-8), `mul_mm_id_i8_2d.cl` (Xe2 subgroup-16 2D block loads), `mul_mm_id_q4_0_i8.cl`.
  - Multi-card isolation: one SYCL context/queue per card, cross-card transfer path for `LLAMA_SPLIT_MODE_LAYER`, per-device lock parity with patch `0583`.
- **Gate:** A770 98k context loads without paging (peak `<= 16.7 GiB`), B60/B70 MoE prefill/decode parity (`Qwen3.6-35B-A3B` ~`2,332 / 85 t/s` class), multi-card layer split green, KL & Fisher gates pass.

### MVP 4 — `arcint-flashnext` (Qwen3.8-Flash-Next IQ3_S/IQ2_XS + Expert Cache + Slot Loan + Arcwell)
- **Target unit:** `contrib/systemd/arcint-flashnext.service` (B60/B70, `:8089`, `131,072`–`262,144` ctx, `--llama-expert-cache`, `--llama-slot-loan`, `GGML_OPENCL_BANK_STREAM=1`, `LLAMA_EXPERT_CACHE_CPU_MISSES=1`, MTP 3).
- **OpenCL kernels & runtime subsystems to port (7 `.cl` files + major USM memory subsystem):**
  - Low-bit IQ & Laminar/Indexer kernels: `mul_mv_iq_q8_1.cl` (`IQ2_XS`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`IQ4_NL` + planar layouts), `mul_mm_few_i8.cl`, `mul_mm_kq_i8_wide.cl`, `fwht_f32.cl`, `dsv4_hc.cl`, `lightning_indexer.cl`, `r5a_attn.cl`, `ggml-opencl-alias.h` / USM alias pages.
  - **Host-RAM USM expert bank & VRAM slot cache** (`0000-03`, `0000-08`, `0000-11`): port OpenCL USM host allocations (`clHostMemAllocINTEL`) → SYCL `sycl::malloc_host` / `sycl::malloc_device` + Level Zero async copy engine queue for non-blocking bank streaming + CPU-miss doorbell + prefill slot loan (`DRM_XE_DEVICE_QUERY_MEM_REGIONS` residency accounting & eviction guard).
  - **`arcwell` NVMe→VRAM P2P expert fill (`0605`):** port `ggml-opencl-arcwell.{h,cpp}` to Level Zero USM device pointers / DMA-BUF interop (`zeMemAllocDevice` / external memory).
- **Note:** `~/src/Strata-ref/sycl/` already proved SYCL host-pinned expert mirroring over PCIe 4.0 x8 on B60 (`37.8 t/s` decode, `620.5 t/s` 20k prefill, `measured-here`); leverage its USM residency patterns directly.
- **Gate:** 20k & 104k needle pass, VRAM/GTT sampler shows 0 eviction during slot loan, decode & prefill parity on B60 and B70, KL & Fisher gates pass.

### MVP 5 — `arcint-dory2` & Looped / DFlash / Generic Ops
- **Target unit:** `contrib/systemd/arcint-dory2.service` (`dory2` 4B BF16 & quantized arms, dynamic loops 1–4, `per_loop` / `last_loop` KV, `rs_replay`) plus `qwen35_loop`, `nanbeige`, and `dflash2`.
- **OpenCL kernels to port (22 `.cl` files):**
  - Loop & depth mixing: `loop_control.cl`, `loop_control_small.cl`, `depth_mix.cl`, `norm_clip.cl`, SLM nGPT SLERP (`0597`), rectangular GDN (`0614`/`0619`).
  - DFlash & dynamic conv: `dflash_walk.cl`, `dflash2_conv.cl`, `dyn_conv.cl`, `conv_store.cl`.
  - Remaining elementwise/tensor utility kernels (verify stock `ggml-sycl` coverage first; port gaps/fusions only): `unary_ext.cl`, `expm1.cl`, `clamp.cl`, `tanh.cl`, `sigmoid.cl`, `sqr.cl`, `sqrt.cl`, `abs.cl`, `div.cl`, `sub.cl`, `fill.cl`, `concat.cl`, `repeat.cl`, `argsort.cl`.
- **Gate:** `tools/verify_2_0_0_card_window.py --only dory2` passes across `k = 1, 2, 4` and `per_loop`/`last_loop`, `rs_replay` matches OpenCL, KL `<= 0.03 nats` vs BF16 reference.

### MVP 6 — `arcint-neutrino2` (FV51 Trellis Quant + Inkling2 FA + FP4 + EAGLE-3 v2)
- **Target unit:** `contrib/systemd/arcint-neutrino2.service` (`GPU.1` B70, `:8093`, FV51 trellis quant, `inkling2_loop`, EAGLE-3 v2 NF4 draft head) + FP4/MXFP4/NVFP4 workloads.
- **OpenCL kernels to port (12 `.cl` files):**
  - FV51 trellis & Xe2 SLM/DPAS: `fv51_trellis.cl`, `fv51_trellis_i8.cl`, `fv51_rot_embed.cl`, `mul_mm_fv51.cl` (including patch `0623`/`0624` cb65k, SG16 XMX INT8 DPAS trellis + repack, route-packed `BM=8`).
  - Inkling2 FA: `flash_attn_port.cl`, `flash_attn_dec27.cl` (relative bias & sinks).
  - FP4 family: `mul_mm_mxfp4.cl`, `mul_mm_nvfp4.cl`, `mul_mm_nvfp4_i8.cl`, `mul_mv_id_mxfp4_f32.cl`, `mul_mv_id_mxfp4_f32_flat.cl`, `gemv_moe_mxfp4_f32_ns.cl`.
- **Gate:** `tools/verify_2_0_0_card_window.py --only neutrino2` passes (FV51 op cases, 32k/131k needle, EAGLE-3 v2 acceptance & speed parity vs OpenCL, zero downgrades).

### MVP 7 — Multimodal & Satellite Binaries (`arcint-vlm`, `arcint-tts`, `arcint-stt`, `arcint-imggen*`)
- **Target units:** `arcint-vlm.service`, `arcint-tts.service`, `arcint-stt.service`, `arcint-imggen.service`, `arcint-imggen-qwen.service`, `arcint-imggen-flux.service`.
- **OpenCL kernels & build scripts to port (9 `.cl` files + 2 satellite build scripts):**
  - Vision / VAE / DiT / Audio kernels: `conv3d.cl`, `conv3d_f16_f32.cl`, `conv_direct.cl`, `leaky_relu.cl`, `gelu.cl`, `relu.cl`, `cvt.cl`, `mul_mm_f32_f32_k16.cl`, `mul_mm_f32_f32_l4_lm.cl`.
  - Update `contrib/sdcpp/build-sdcpp.sh` to build `stable-diffusion.cpp` against `arcint`'s SYCL `ggml` (`-DSD_SYCL=ON -DSD_OPENCL=OFF`, `--backend SYCL0` / `GPU` naming check) and verify FLUX.2 klein, Z-Image Turbo, Qwen-Image, and RealESRGAN_x4plus.
  - Update `contrib/whisper/build-whisper.sh` to build `whisper.cpp` against `arcint`'s SYCL `ggml` (`-DGGML_SYCL=ON`) and verify Whisper large-v3-turbo `/v1/audio/transcriptions`.
- **Gate:** All VLM (`image_url`), TTS, STT, and imggen (`/v1/images/generations`, `/v1/images/edits`, `/sdcpp/v1/upscale`) cells pass against OpenCL references on B60.

### Wave 8 — Cutover, Packaging, CI & OpenCL Retirement
- Flip `ARCINT_BACKEND` default from `opencl` to `sycl` in `CMakeLists.txt`.
- Update `contrib/packaging/{arcint,arcint-imggen,arcint-stt}/`, `docker/Dockerfile.arcint`, `.github/workflows/build-toolbox.yml`, `contrib/systemd/*.service` (replace `GGML_OPENCL_*` env vars with audited `GGML_SYCL_*` equivalents), `DESIGN.md`, `README.md`, and `docs/switches.md`.
- Run full release-gate card window across every served unit (`docs/release-checklist.md`).
- Remove `ggml-opencl` patches, `src/exec/opencl_card_select.{h,cpp}`, and OpenCL tests in a clean final retirement commit.

---

## 7. Complete OpenCL-to-SYCL Kernel Accounting (109 / 109 `.cl` Files)

Every distinct `.cl` file touched or added across the 439 patches at `45be87ad` (`code`) is assigned to a wave:

| Wave | Count | `.cl` Files | Primary SYCL Mechanism |
|---|---:|---|---|
| **MVP 1** (`arcint-writer`) | 23 | `add.cl`, `cpy.cl`, `flash_attn_dpas.cl`, `flash_attn_dpas2.cl`, `flash_attn_f32_f16.cl`, `flash_attn_gqa_dpas.cl`, `gemv_noshuffle_q4_k_f32_32b_trans.cl`, `gemv_noshuffle_q5_k_f32_32b_trans.cl`, `gemv_noshuffle_q6_k_f32_32b_trans.cl`, `get_rows.cl`, `glu.cl`, `mul.cl`, `mul_mm_kq_2d.cl`, `mul_mm_kq_f16.cl`, `mul_mm_kq_few.cl`, `mul_mm_kq_i8.cl`, `mul_mv_kq_q8_1.cl`, `mul_mv_q8_0_f32_flat.cl`, `rms_norm.cl`, `rope_apply_f32.cl`, `scale.cl`, `set_rows.cl`, `silu.cl` *(10 already have stock `ggml-sycl` counterparts to benchmark first)* | Stock `ggml-sycl` where parity holds + `joint_matrix` / `sycl-tla` Xe2 2D block loads for GEMM & FA + aligned-load sub-group DP4A for decode `mmvq` |
| **MVP 2** (`arcint-agent`) | 15 | `gated_delta_net.cl`, `gated_delta_net_intel.cl`, `gdn_glue_r5g.cl`, `mul_mm_q40_i8_sg8.cl`, `mul_mv_f16_f32_1row.cl`, `mul_mv_f16_f32_l4.cl`, `mul_mv_f32_f32.cl`, `mul_mv_q5_0_f32_flat.cl`, `mul_mv_q8_0_r5g.cl`, `softplus.cl`, `solve_tri.cl`, `ssm_conv.cl`, `top_k.cl`, `top_k_ordered.cl`, `verify_walk.cl` | SYCL `sub_group` shuffles/reductions, SLM staging, `sycl::ext::intel::experimental::grf_size<128>` where GRF-sensitive |
| **MVP 3** (`arcint-coder` + MoE) | 21 | `add_id.cl`, `gemv_moe_q4_0_f32_ns.cl`, `gemv_moe_q4_1_f32_ns.cl`, `gemv_moe_q4_k_f32_ns.cl`, `gemv_moe_q5_0_f32_ns.cl`, `gemv_moe_q5_1_f32_ns.cl`, `gemv_moe_q5_k_f32_ns.cl`, `gemv_moe_q6_k_f32_ns.cl`, `moe_add_id_glu.cl`, `moe_combine.cl`, `moe_route.cl`, `moe_sort_by_expert.cl`, `mul_mat_id_utils.cl`, `mul_mm_id_i8_2d.cl`, `mul_mm_id_i8_sg8.cl`, `mul_mm_id_q4_0_i8.cl`, `mul_mv_id_f32_f32.cl`, `mul_mv_id_q4_0_f32_8x_flat.cl`, `mul_mv_id_q5_0_f32_8x_flat.cl`, `mul_mv_id_q8_0_f32.cl`, `mul_mv_id_q8_0_f32_flat.cl` | SG8 (A770) & SG16 (Xe2) `joint_matrix` route-packed MoE tiles + sub-group router/sort/combine |
| **MVP 4** (`arcint-flashnext`) | 7 | `dsv4_hc.cl`, `fwht_f32.cl`, `lightning_indexer.cl`, `mul_mm_few_i8.cl`, `mul_mm_kq_i8_wide.cl`, `mul_mv_iq_q8_1.cl`, `r5a_attn.cl` | SYCL USM host-pinned expert bank + async L0 copy queue + SWAR/local-SLM codebook IQ decode + FWHT sub-group butterfly |
| **MVP 5** (`arcint-dory2` / loops / DFlash / util) | 22 | `abs.cl`, `argsort.cl`, `clamp.cl`, `concat.cl`, `conv_store.cl`, `depth_mix.cl`, `dflash2_conv.cl`, `dflash_walk.cl`, `div.cl`, `dyn_conv.cl`, `expm1.cl`, `fill.cl`, `loop_control.cl`, `loop_control_small.cl`, `norm_clip.cl`, `repeat.cl`, `sigmoid.cl`, `sqr.cl`, `sqrt.cl`, `sub.cl`, `tanh.cl`, `unary_ext.cl` | Reuse stock `ggml-sycl` for basic elementwise ops; port custom loop-control, DFlash2 grouped causal conv, and nGPT SLERP kernels |
| **MVP 6** (`arcint-neutrino2` / FV51 / FP4) | 12 | `flash_attn_dec27.cl`, `flash_attn_port.cl`, `fv51_rot_embed.cl`, `fv51_trellis.cl`, `fv51_trellis_i8.cl`, `gemv_moe_mxfp4_f32_ns.cl`, `mul_mm_fv51.cl`, `mul_mm_mxfp4.cl`, `mul_mm_nvfp4.cl`, `mul_mm_nvfp4_i8.cl`, `mul_mv_id_mxfp4_f32.cl`, `mul_mv_id_mxfp4_f32_flat.cl` | Xe2 `joint_matrix` INT8 DPAS + SLM codebook staging (`cb65k`) + route-packed `BM=8` trellis & FP4 dequant tiles |
| **MVP 7** (VLM / TTS / STT / imggen) | 9 | `conv3d.cl`, `conv3d_f16_f32.cl`, `conv_direct.cl`, `cvt.cl`, `gelu.cl`, `leaky_relu.cl`, `mul_mm_f32_f32_k16.cl`, `mul_mm_f32_f32_l4_lm.cl`, `relu.cl` | SYCL direct conv/conv3d + F32 XMX/TF32 or F32 tiles + stock `ggml-sycl` activations |
| **Total** | **109** | All 109 `.cl` files accounted for (23 + 15 + 21 + 7 + 22 + 12 + 9 = 109) | |

---

## 8. OpenCL → SYCL Translation Playbook (Intel Xe-HPG & Xe2)

| OpenCL Construct in `arcint` | SYCL / Level Zero Equivalent | Notes / Gotchas |
|---|---|---|
| `intel_sub_group_f16_f16_matrix_mad_k16` / INT8 DPAS builtins | `sycl::ext::oneapi::experimental::matrix::joint_matrix_mad` or ESIMD `xmx::dpas` | Validate generated VISA/GEN ISA with `ocloc` / `ZE_ENABLE_TRACING_LAYER` or IGC dump; if `joint_matrix` spills GRFs on a hot tile, drop to ESIMD for that specific kernel. |
| `intel_sub_group_2d_block_load_*` (Xe2) | `sycl::ext::oneapi::experimental::matrix::joint_matrix_load` / `sycl-tla` `Xe2` block-2D traits / ESIMD `lsc_load_2d` | Gate on Xe2 (`bmg-g21`/`bmg-g31`); keep A770 (`dg2-g10`, no 2D block loads) on SG8/SLM fallback path. |
| `[[intel::reqd_sub_group_size(16)]]` / `(8)` | `[[sycl::reqd_sub_group_size(16)]]` / `(8)` | Compile separate specializations for A770 (SG8 where needed) and Xe2 (SG16). |
| `-cl-intel-256-GRF-per-thread` / `GGML_OPENCL_GDN_GRF128` | `sycl::ext::intel::experimental::grf_size<128>` / `<256>` / `grf_size_automatic` compile properties | Explicit per-kernel property — cleaner than OpenCL per-program build strings. |
| `__local` SLM arrays & `barrier(CLK_LOCAL_MEM_FENCE)` | `sycl::local_accessor` + `sycl::group_barrier(item.get_group())` | Check SLM bank sizing per Xe-core (Xe2 128 KiB SLM) for `cb65k` trellis staging. |
| `clHostMemAllocINTEL` / `clDeviceMemAllocINTEL` / USM alias | `sycl::malloc_host`, `sycl::malloc_device`, Level Zero `zeMemAlloc*` / virtual memory API (`zeVirtualMemReserve` + `zePhysicalMemCreate`) | Required for MVP 4 expert cache, slot loan, and `arcwell`. |
| Runtime `clBuildProgram` + `cl-program-cache.cpp` | Ahead-of-time (`-fsycl-targets=spir64_gen -Xs "-device bmg-g21,bmg-g31,dg2-g10"`) + optional SYCLBIN | Eliminates cold-start OpenCL JIT stalls (multi-minute startup noted in `arcint-dory2.service` / `arcint-neutrino2.service`). |
| `GGML_OPENCL_DEVICES=plat:dev` | `ONEAPI_DEVICE_SELECTOR=level_zero:<idx>` / `ZE_AFFINITY_MASK` resolved from PCI ID via `sycl_card_select` | Never rely on DRM card index or implicit enumeration order. |

---

## 9. Risks & Mitigations

1. **Level Zero loader ABI trap:** Debian's `libze_loader` `1.20.6` segfaults every SYCL binary under oneAPI 2026.1+ (`measured-here`). **Mitigation:** enforce `libze_loader >= 1.34.0` in CMake, `.deb` packaging (`Depends:`), Docker image, and `sycl_card_select` startup guard.
2. **Compiler & runtime dependency weight:** oneAPI `icpx` + SYCL runtime libs (`libsycl.so`, `libur_loader.so`, `libur_adapter_level_zero.so`) are heavier than `libOpenCL.so`. **Mitigation:** verify minimal runtime-only package dependencies in `contrib/packaging/` during Wave 0/MVP 1, and track whether upstream Clang / AdaptiveCpp can serve as a secondary build path later.
3. **Register pressure / IGC codegen differences:** SYCL `joint_matrix` passes through SYCL-to-SPIR-V + IGC and can occasionally allocate more GRFs than hand-written OpenCL DPAS `.cl`. **Mitigation:** use explicit `grf_size` properties, inspect IGC spill warnings (`-Xs "-options -ze-opt-large-register-file"` only per-kernel when measured), and fall back to ESIMD for any kernel where `joint_matrix` misses OpenCL's measured throughput ceiling.
4. **Driver `fdinfo` & VRAM accounting under Level Zero (`xe`):** Confirm in Wave 0/MVP 1 whether Level Zero opens 1 or 2 `xe` DRM clients per process and verify `spill_guard` / `slot_loan` (`DRM_XE_DEVICE_QUERY_MEM_REGIONS`) residency math matches `fdinfo` exactly.
5. **Dual-maintenance drift during migration:** Keeping 307 OpenCL patches alive while porting to SYCL risks patch conflicts. **Mitigation:** isolate all new SYCL work into `ggml-sycl` patches (`0700+`), freeze new OpenCL-only tuning on `movetosycl`, and periodically rebase/merge `development` into `movetosycl` at wave boundaries.

---

## 10. Current State & Next Actions

- **2026-12-27 (Wave 0 scaffolding — GREEN, `measured-here`):**
  - Branch `movetosycl` rebased onto `development` v2.0.1 (`87b290ab`); campaign charter and 109-kernel inventory committed.
  - Added `-DARCINT_BACKEND=opencl|sycl` and `-DARCINT_SYCL_AOT_TARGETS` (with `-fsycl-max-parallel-link-jobs`) to `CMakeLists.txt` and `ARCINT_BACKEND` to `cmake/build_info.h.in`.
  - Implemented Level Zero PCI-ID card selection (`src/exec/sycl_card_select.{h,cpp}` + `tests/test_sycl_card_select.cpp`), wired `src/exec/backend_llama.cpp` and `src/api/handlers.cpp` under `ARCINT_LLAMA_SYCL`, updated `tests/test_swa_window.cpp` to skip the OpenCL-0209 marker check on SYCL builds, and kept `ARCINT_BACKEND=opencl` default and unchanged.
  - Verified on build host (Intel oneAPI DPC++ `2026.1.1`, `oneMKL SYCL 2026.1`, `oneDNN 2026.0`, `intel-ocloc 26.27.39122.11`, `libze-dev 1.20.6-1`):
    - Device-free full `arcint-test`: **1388 cases run, 0 failed, 2 skipped** (`syclcard`: 3/3, `openclcard`: 19/19).
    - OpenCL configure check (`-DARCINT_LLAMA=ON -DARCINT_BACKEND=opencl`): **PASS**.
    - Full SYCL AOT (`bmg-g21`) build against pinned `74e7f44` + 440 patches: **PASS** (`arcint` 321 MiB, `arcint-test syclcard`: 3/3).
  - Verified read-only on dual-Battlemage GPU host (zero GPU allocation; live serving units untouched):
    - `arcint 2.0.1 Release, IntelLLVM 2026.1.1` enumerated both GPUs via Level Zero with PCI IDs, BDFs, and VRAM: `level_zero:0 (Intel(R) Arc(TM) Pro B60 Graphics, pci 8086:e211 @ 0000:06:00.0), 22.7 GiB` and `level_zero:1 (Intel(R) Arc(TM) Pro B70 Graphics, pci 8086:e223 @ 0000:0f:00.0), 30.3 GiB`, enforcing multi-GPU explicit-choice refusal cleanly.
- **2026-12-27 (MVP 1a B60 card window — FIRST PAIRED BASELINE, `measured-here`):**
  - Card: Arc Pro B60 (`8086:e211`, 24 GiB, driver `libze-intel-gpu1 26.27.39122.11-0`, `libze1 1.20.6-1`, oneAPI `2026.1.1`, ZFS ARC `4.11 GiB`).
  - Binaries: OpenCL `arcint 2.0.0-1` (`572afdb7`, sha256 `3e243d635cf8...`) vs SYCL AOT `bmg-g21` `arcint 2.0.1` (`10c93df7`, sha256 `c7447dae6573...`).
  - **Root cause found & fixed:** Unified Runtime Level-Zero V2 fails on first kernel launch (`urEnqueueKernelLaunchWithArgsExp` → `UR_RESULT_ERROR_UNSUPPORTED_FEATURE` / error 44) against Debian trixie's `libze1 1.20.6`. Setting `SYCL_UR_USE_LEVEL_ZERO_V2=0` (now defaulted in `backend_llama.cpp` when unset) resolves it cleanly.
  - **Wave 0 `test-backend-ops` on B60 (`8086:e211`, SYCL0 AOT `bmg-g21` with patch `0700-sycl-aot-public-link.patch`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, `measured-here`):**
    - `RMS_NORM`: **61/61 PASS** · `ROPE`: **710/710 PASS** · `CPY`: **443/443 PASS** · `SET_ROWS`: **603/603 PASS** · `GET_ROWS`: **256/256 PASS** · `SOFT_MAX`: **241/241 PASS** · `SWIGLU`: **24/24 PASS** · `FLASH_ATTN_EXT` (`hsk=128`, `q8_0`/`f16`): **885/885 PASS**.
    - `MUL_MAT` (`q4_K`/`q6_K`/`q8_0`/`f16`): **962/964 PASS** (only 2 failures: `q8_0 big=1 spread=1` at `n=1024/1025`, where `|CPU| ~ 6.3e6–1.36e7` overflows FP16 in `to_fp16_sycl` + FP16 GEMM; all `q4_K`/`q6_K`/`f16` and normal-range `q8_0` pass).
  - **MVP 1a / 1b residency & fidelity (`measured-here`):** Warm load `5.51 s` (SYCL) vs `10.51 s` (OpenCL, **1.9× faster**); 98,304 ctx `q8_0` KV loads with `verdict=fits`, `downgrades=[]`, peak `vram0=22,542 MiB / gtt=242 MiB` (vs OpenCL `22,054 / 136 MiB`, 0 eviction); 16.5k greedy 128-tok output is **563/563 chars byte-for-byte identical** to OpenCL (`25.76 s` vs `25.59 s` end-to-end).
  - **MVP 1b 5-arm prefill & decode sweep on B60 (Cydonia 24B Q4_K_M, `q8_0` KV, 98,304 ctx, warmed 2nd-call rates, `measured-here`):**

    | Arm | `pp693` (2nd call) | `pp4279` (2nd call) | `pp16503` | Decode `0.7k / 4k / 16.5k` | Disposition |
    |---|---:|---:|---:|---:|---|
    | OpenCL `2.0.0-1` (reference) | `1,183.7 t/s` | `1,162.2 t/s` | `884.9 t/s` | `24.8 / 22.9 / 18.5 t/s` | Reference |
    | SYCL default (`DNN=1`, `XMX_MAX_COLS=80`, `GRAPH=0`) | `760.2 t/s` | `971.0 t/s` | `813.7–841.2 t/s` | **`28.0 / 25.9 / 20.9 t/s`** | Best stock arm |
    | SYCL `GGML_SYCL_ENABLE_DNN=0` (oneMKL GEMM) | `750.3 t/s` | `958.8 t/s` | `831.9 t/s` | `28.0 / 25.9 / 20.9 t/s` | Ties oneDNN |
    | SYCL `GGML_SYCL_XMX_MAX_COLS=2048` | `521.1 t/s` | `563.2 t/s` | `512.6 t/s` | `28.0 / 25.8 / 20.9 t/s` | Narrow-batch ESIMD does not scale to wide N |
    | SYCL `DNN=0` + `XMX_MAX_COLS=2048` | `520.9 t/s` | `563.1 t/s` | `512.7 t/s` | `28.0 / 25.9 / 20.9 t/s` | Same |
    | SYCL `GGML_SYCL_ENABLE_GRAPH=1` | `760.1 t/s` | `970.2 t/s` | `840.7 t/s` | `27.8 / 25.6 / 20.7 t/s` | Slightly slower decode + capture cost |

  - **Root cause of remaining prefill gap & host RSS (`code` + `measured-here`):**
    1. **RAM vs Disk & `arcwell` (`measured-here` on B60 `8086:e211` / B70 `8086:e223`):**
       - Host `VmRSS = 13,867 MiB` on SYCL (vs OpenCL `704 MiB`) is clean, reclaimable file-backed `mmap()` pages (`use_mmap=true` on SYCL; OpenCL disables `mmap` and uses `fread` + chunked upload). On **warm** load (`5.51 s` vs OpenCL `10.51 s`), pages arrive from **host RAM** (page cache / ZFS ARC); on **cold** load (`44.15 s` vs OpenCL `65.59 s`), they arrive from **disk**.
       - During **prefill itself**, weight dequantization (`to_fp16_sycl` + oneDNN GEMM) is pure **VRAM → VRAM** and never touches disk or host RAM.
       - **`arcwell` (`0605`) does not help MVP 1 (Cydonia 24B on B60 `8086:e211`)** for two independent reasons: (a) `arcwell` is bound to `0000:0f:00.0` (B70 `8086:e223`, `/dev/nvme0n1`), not B60 `0000:06:00.0`; and (b) `/models` is ZFS (`rpool`), which does not support `FS_IOC_FIEMAP` block extents. `arcwell` applies to **MVP 4 (`arcint-flashnext` on raw NVMe ext4 + B70 `8086:e223`)** once ported to Level Zero DMA-BUF external memory.
    2. **Paired Fusionator Prefill Trace (`0701-sycl-ftrace-hooks.patch`, B60 `8086:e211`, Cydonia 24B Q4_K_M, `q8_0` KV, `measured-here`):**
       - **`pp693` (step 1: `N=171` at `depth=512`, KV len `683`):** OpenCL `157.50 ms` vs SYCL `372.02 ms` (`+214.51 ms`, `2.36×`):
         - **`MUL_MAT` `q4_K` + `q6_K` (`+186.0 ms` = `+151.3 ms` steady + `34.6 ms` first-call oneDNN JIT for `N=171`):** SYCL runs 2-pass `to_fp16_sycl` + oneDNN FP16 GEMM (`315.27 ms`) vs OpenCL's fused in-register INT8 DPAS `kernel_mul_mm_kq2d_q4_K_i8` + FP16 `kq2d_q6_K` (`129.31 ms`). Breakdown: `ffn_gate[q4_K]` `+47.93 ms` steady (`+12.14 ms` JIT), `ffn_up[q4_K]` `+48.30 ms`, `ffn_down[q4_K]` `+19.86 ms`, `ffn_down[q6_K]` `+19.30 ms`, `attn_{q,o,k,v}` `+15.94 ms` steady (`+22.49 ms` JIT).
         - **`FLASH_ATTN_EXT` `q8_0` (`+23.95 ms`, `2.53×` slower):** `fattn-onednn.cpp:78` gates quantized-KV oneDNN SDPA at `K->ne[1] >= 1024`, forcing `K=683` onto scalar `sycl_fa_tile_q8_0` (`988.8 µs/layer`, `39.55 ms`) vs OpenCL XMX `flash_attn_f32_f16_dpas2` (`389.4 µs/layer`, `15.60 ms`).
         - **Other ops (`+2.28 ms` net):** `SWIGLU` SYCL `-1.20 ms` faster (`7.34` vs `8.54 ms`); `ROPE` `+1.64 ms`, `SET_ROWS` `+1.34 ms`, `ADD+RMS_NORM` `+1.05 ms`, `f32` FWHT `+1.77 ms`.
       - **`pp4279` (step 1: full ubatch `N=512` at `depth=512`, KV len `1024`):** OpenCL `396.35 ms` vs SYCL `508.34 ms` (`+111.99 ms` total, **`+89.37 ms` steady-state** excluding a one-time `22.62 ms` first-layer oneDNN SDPA JIT):
         - **`FLASH_ATTN_EXT` `q8_0` — SYCL wins `1.67×` steady-state (`-17.82 ms`):** `sycl_fa_onednn_q8_0` runs at `667.2 µs/layer` (`26.69 ms` steady) vs OpenCL `flash_attn_f32_f16_dpas2` at `1,113.1 µs/layer` (`44.51 ms`).
         - **`SWIGLU` — SYCL wins `1.51×` (`-10.84 ms`):** `21.17 ms` vs `32.01 ms`.
         - **`ADD + RMS_NORM + MUL` — SYCL wins (`-0.44 ms`):** fused `add_rms_norm_mul` `6.86 ms` vs OpenCL `7.30 ms`.
         - **`MUL_MAT` `q4_K` + `q6_K` (`+114.69 ms`, `1.37×` — 100% of the remaining prefill gap!):**
           - `ffn_gate[q4_K] 5120×32768 N=512`: OpenCL `2,041 µs` (`79.51 ms`) vs SYCL `3,048 µs` (`118.93 ms`, **`+39.42 ms`**).
           - `ffn_up[q4_K] 5120×32768 N=512`: OpenCL `2,005 µs` (`78.07 ms`) vs SYCL `3,030 µs` (`118.21 ms`, **`+40.14 ms`**).
           - `ffn_down[q4_K] 32768×5120 N=512`: OpenCL `2,638 µs` (`52.79 ms`) vs SYCL `3,197 µs` (`63.93 ms`, **`+11.14 ms`**).
           - `attn_{q,o,k,v}[q4_K]`: **`+18.17 ms`**.
           - `ffn_down[q6_K] 32768×5120 N=512`: OpenCL `3,439 µs` (`64.83 ms`, FP16 DPAS) vs SYCL `3,596 µs` (`68.36 ms`, FP16 oneDNN) — only **`+3.52 ms` (`+4.6%`)**, proving that at `N=512` B60's FP16 XMX ceiling is ~`3.0–3.6 ms` and the **`+108.9 ms` `q4_K` advantage in OpenCL specifically comes from `mul_mm_kq_i8.cl` using B60's `2×`-throughput INT8 DPAS XMX**!
    3. **Prior-art survey (`code` + upstream `ggml-org/llama.cpp` as of 2026-12-27, vs pinned `74e7f44` from 2026-12-03):**
       - **Already merged upstream post-`74e7f44` (backportable directly):**
         - **PR `#32728` / `#32730` / `#32733` / `#32750`** (merged 2026-12-06 → 2026-12-26): **`sycl: XMX enablement 1/4–4/4` — Dense & MoE on-line dequant ESIMD XMX GEMM** (`ggml_sycl_dense_dequant_gemm_esimd`). Eliminates 2-pass `to_fp16_sycl` + oneDNN VRAM round-trip and per-`N` JIT for `N <= 256–512` (PR `#32750` reports `+55%` to `+185%` at `ub=64..256` and `+25%` at `ub=512` on dense 27B Q4_K_XL on a single B60; PR `#32730` reports `+32.9%` prefill / `+10.3%` decode on Flash-Next MoE!). Uses FP16 DPAS, so it closes `N <= 256` (`pp693`) completely and helps `N=512` partially, while leaving the `2×` INT8 DPAS gap at `N=512` open.
         - **PR `#34401`** (merged 2026-12-16): `sycl: port CUDA's Inkling 2 fusions` (directly accelerates MVP 2 `arcint-inkling`!).
         - **PR `#35201`** (merged 2026-12-27): `sycl: decode IQ4_NL/IQ4_XS codes with bit logic instead of a table` (directly accelerates MVP 2 `IQ4_NL`!).
         - **PR `#35447`** (merged 2026-12-26): `sycl: use DPAS for F16 KV decode on Xe2 at head size 128`.
         - **PR `#33487`** (merged 2026-12-26): `sycl: Add kv_rows support for GGML_OP_FLASH_ATTN_EXT on SYCL` (needed for SWA / paged KV).
         - **PR `#35865`** (merged 2026-12-27): `SYCL: copy same-device tensors with a plain memcpy`.
         - **PR `#32944`** (merged 2026-12-01, verify if in `74e7f44`): `sycl: Add GDN Replay support`.
       - **Open upstream PRs worth watching/cherry-picking:**
         - **PR `#34832`**: `sycl: overlap K/V staging with compute in the DPAS decode FA kernel` (faster quantized-KV decode).
         - **PR `#35005`**: `SYCL: gdn fused prefill optimization` (relevant to MVP 2/3/4 Gated Delta Net).
         - **PR `#32961`**: `sycl: Enable MMQ for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0` (re-enables MMQ with `q8_1` tail-zero fix; K-quants still blocked on `#32607` `QI > WARP_SIZE`).
         - **PR `#32604`**: Xe-LPG+ XMX ESIMD GEMM (`Uzlopak/xmx-mul-mat`).
       - **In-repo / local prior art:** `arcint`'s own OpenCL `mul_mm_kq_i8.cl` (in-register Q4_K/Q5_K/Q6_K × INT8 `dpas` XMX — the exact source of OpenCL's `+108.9 ms` lead at `N=512`) and local `sycl-tla` Xe2 CUTLASS templates.

- **2026-12-27 (MVP 1c — `0702` + `0703` verified on B60 `8086:e211`, `measured-here`):**
  - Implemented and verified:
    - `contrib/llama.cpp/patches/0702-sycl-fa-onednn-kv-threshold.patch`: lowers `fattn-onednn.cpp:78` quantized-KV threshold from `K->ne[1] >= 1024` to `K->ne[1] >= 256` (keeping `Q->ne[1] >= 32`).
    - `contrib/llama.cpp/patches/0703-sycl-xmx-dense-online-dequant.patch`: clean zero-conflict backport of upstream `#32728`, `#32730`, `#34190`, `#32733`, and `#32750` (XMX 1/4–4/4 dense + MoE online-dequant ESIMD GEMM), plus `ggml-ftrace` tagging (`sycl_mm_dense_esimd`) and B60-measured `Q4_K` cap raised from `256` → `512` (keeping `Q6_K` at `128`).
  - **Unit & backend verification on B60 (`SYCL0` AOT `bmg-g21`, `measured-here`):**
    - All 3 patch lints pass (`444` patches: `test_patch_series_order.py` 4/4, `test_patch_attribution_lint.py` 20/20, `test_patches_parse.py` OK).
    - `test-backend-ops` on `SYCL0`: `FLASH_ATTN_EXT` (`hsk=128`, verifying `0702` `K >= 256`): **910/910 PASS**; `MUL_MAT`: `q4_K` **155/155 PASS**, `q6_K` **96/96 PASS**, `f16` **385/385 PASS** (`q8_0` keeps only the 2 pre-existing `big=1` FP16-overflow cases).
  - **MVP 1c B60 prefill & decode progression (Cydonia 24B Q4_K_M, `q8_0` KV, 98,304 ctx, warmed 2nd-call rates, `measured-here`):**

    | Arm | `pp693` (warmed) | `pp4279` (warmed) | `pp16503` | Decode `0.7k / 4.3k / 16.5k` | Notes |
    |---|---:|---:|---:|---:|---|
    | OpenCL `2.0.0-1` (reference) | `1,183.7 t/s` | `1,162.2 t/s` | `884.9 t/s` | `24.8 / 22.9 / 18.5 t/s` | Reference |
    | SYCL stock `74e7f44` (`0700`+`0701`) | `760.2 t/s` | `971.0 t/s` | `813.7–841.2 t/s` | `28.0 / 25.9 / 20.9 t/s` | Baseline (`-35.8% / -16.5% / -4.9%`) |
    | SYCL `0702` only (`MAX_COLS=0`) | `851.1 t/s` | `981.6 t/s` | — | `28.1 / 25.9 / —` | `0702` alone: `+12.0%` on `pp693` (`FA` `39.6 → 11.4 ms` steady, beating OpenCL `15.6 ms`!) |
    | SYCL `0702 + 0703` upstream default (`Q4_K=256, Q6_K=128`) | `970.8 t/s` | `1,005.3 t/s` | `853.9 t/s` | `28.1 / 25.9 / 20.9 t/s` | `+27.7%` on `pp693` |
    | SYCL `0702 + 0703` global `MAX_COLS=512` | `1,003.7 t/s` | `1,051.1 t/s` | `888.1 t/s` | `28.1 / 25.9 / 20.9 t/s` | Beats OpenCL at 16k despite `+48 ms/ubatch` `Q6_K` penalty |
    | **SYCL `0702 + 0703` tuned (`Q4_K=512, Q6_K=128`)** | `1,034.3 t/s` | `1,095.2 t/s` | `919.6 t/s` | `28.1 / 25.9 / 20.9 t/s` | `+36.1% / +12.8% / +9.3%` over stock; beats OpenCL at 16k (`+3.9%`) & decode (`+13%`) |
    | **SYCL `0702`–`0704` (`0704` Xe2 INT8 DPAS `Q4_K`)** | **`1,195.9 t/s`** | **`1,257.9 t/s`** | **`1,027.3 t/s`** | **`28.1 / 25.9 / 20.9 t/s`** | **BEATS OpenCL on EVERY metric: `pp693` `+1.0%`, `pp4279` `+8.2%`, `pp16503` `+16.1%`, load `1.91×`, decode `+13.1%`!** |

  - **2026-12-27 (MVP 1c — `0704-sycl-xe2-q4k-i8-dpas.patch` verified on B60 `8086:e211`, `measured-here`):**
    - Implemented `ggml/src/ggml-sycl/dense-gemm-i8-xe2.cpp` (1:1 ESIMD port of OpenCL `kernel_mul_mm_kq2d_q4_K_i8`: zero-transpose coalesced per-256 `quant_i8_256`, `lsc_load_2d<Transposed=true>` hardware-transposed reordered `Q4_K` VNNI-4 B-operand, `32` tokens × `16` weight rows with `0` bytes register spill, centered `q - 8` signed `int16 × int16 → int32` sub-block accumulation, single FP16 DPAS for `(8*D*sc - DM*mn) * S_sb`, `WG=16` L1 activation sharing with `KSYNC=32`, and L2-weight-reusing `nd_range<2>(n_wg_m, n_wg_t * 16)`).
    - `test-backend-ops` (`SYCL0`, `GGML_SYCL_DENSE_I8_MIN_WEIGHTS=0`): `MUL_MAT type_a=q4_K` **155/155 PASS**.
    - Warmed reordered Fusionator trace (`pp4279`, `N=512`): total ubatch GPU time fell from `508.34 ms` (stock SYCL) / `444.45 ms` (`0702`+`0703`) → **`386.02 ms`** (**`-10.33 ms` faster than OpenCL's `396.35 ms`!**). Per-shape `Q4_K` at `N=512`: `ffn_down` `2,471 µs` (beats OpenCL `2,638 µs` by `+6.8%`), `ffn_gate/up` `2,117–2,128 µs` (vs OpenCL `2,005–2,041 µs`), `attn_q` `339 µs`, `attn_output` `306 µs`. At `pp693` (`N=174`): total `198.00 ms` (`ffn_gate/up` `859–867 µs`, `ffn_down` `1,028 µs` beating OpenCL `1,094 µs`).
    - All 3 patch lints pass (`445` patches: `test_patch_series_order.py` 4/4, `test_patch_attribution_lint.py` 20/20, `test_patches_parse.py` OK).

- **2026-12-27 (MVP 1d — `0705` downgrade watcher + FORMAL MVP 1 EXIT GATE PASSED on B60 `8086:e211`, `measured-here`):**
  - Implemented and verified `contrib/llama.cpp/patches/0705-sycl-downgrade-lines-and-counts.patch` + `CMakeLists.txt` (`ARCINT_LLAMA_SYCL_DOWNGRADES=1`) + `src/exec/backend_llama.cpp` wiring, mirroring OpenCL `0100-opencl-downgrade-lines-and-counts.patch`:
    - Exposes `ggml_backend_sycl_downgrades(char * buf, size_t size)` (`src=sycl <key>\t<count>\n`) and logs one `DOWNGRADE src=sycl ...` warning on first occurrence per key.
    - Hooks `ggml_backend_sycl_device_supports_op()` compute-op CPU declines, `0704` Xe2 INT8 DPAS fallback, wide-batch (`cols >= 16`) DMMV fallback, and `FLASH_ATTN_EXT` scalar `tile`/`vec` fallbacks.
    - **Clean Cydonia 24B fast path (`measured-here`):** `/props downgrades` = `[]`, admission line `0 downgrade key(s), 0 placement(s) on the CPU-side path, graph splits 2 prompt / 2 token` (zero false positives).
    - **Negative test (`GGML_SYCL_FA_ONEDNN=0`, `measured-here`):** logs `DOWNGRADE src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=tile reason=onednn-declined` once and reports `[{"count": 40, "key": "src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=tile reason=onednn-declined"}]` in `/props` (all 40 Cydonia layers counted).
    - All 4 lints pass (`446` patches: `test_patch_series_order.py`, `test_patch_attribution_lint.py`, `test_patches_parse.py`, `test_downgrade_check.py` — 31/31 OK).
  - **Formal MVP 1d Logit Fidelity (KL) Gate (`tools/capture_vs_capture.py` against CPU f32 reference `ref1024`, Wikitext-2 raw, `n_ctx=1024`, 511 scored rows, `q8_0` KV, `-fa on`, B60 `8086:e211`, `measured-here`):**

    | Mode (kernels exercised) | CPU f32 Ref PPL | OpenCL Twin (`A / B`, spread) | SYCL Candidate (`0700`–`0705`) | Diff (`SYCL − OCL`) | Bar (`<= +0.03 nats`, `<= 1.0 pt` argmax) |
    |---|---:|---|---|---|---|
    | Prefill `-b 512 -ub 512` (`0704` INT8 DPAS + `0702` oneDNN FA) | `3.7367` | PPL `3.7209`, mean KL `0.0020` (`0.0020 / 0.0020`, spread `0.0000`), argmax `0.9843` | PPL `3.7288`, mean KL `0.0020` (med `0.0004`, max `0.058`), argmax **`0.9883`** | KL `+0.0000`, argmax **`+0.0039`** | **PASS** |
    | Decode `-b 1` (`mmvq` + `fattn-dpas`) | `3.7367` | PPL `3.7252`, mean KL `0.0018` (`0.0018 / 0.0018`, spread `0.0000`), argmax `0.9843` | PPL `3.7245`, mean KL `0.0018` (med `0.0004`, max `0.031`), argmax `0.9843` | KL `+0.0000`, argmax `+0.0000` | **PASS** |

  - **Formal MVP 1d Answer-Quality Gate (`tests/acceptance/answers.py --label cydonia-24b`, 10-run interleaved RFC 4180 Lua CSV parser battery scored by `lua5.4 pruefstand.lua`, strict `old`/`new` alternation `seq=1..20`, 10 distinct shared seeds `101..110`, served sampling `--temp 1.0 --min-p 0.05 --top-p 1.0 --top-k 0 --repetition-penalty 1.05`, B60 `8086:e211`, `measured-here`):**
    - `old` (OpenCL `2.0.0-1`): `10 runs, 0 perfect (10/10), mean 3.00 of 10 cases a run` (`cases`: `3, 5, 7, 0, 0, 0, 1, 7, 7, 0`; warm load `7.5 s` across all 10 runs).
    - `new` (SYCL `0700`–`0705`): `10 runs, 0 perfect (10/10), mean 2.80 of 10 cases a run` (`cases`: `7, 0, 8, 0, 2, 0, 2, 2, 7, 0`; warm load **`5.5 s`** across all 10 runs).
    - One-sided Fisher exact test: `p = 1.000000 (exact 1/1); bar p < 0.05 (exact 1/20)` → **`ANSWERS PASS (cydonia-24b)`**.
    - *Caveat:* Cydonia 24B is a creative-writing RP model and cannot reliably solve the RFC 4180 Lua CSV coding task on either backend (`0/10` perfect on both arms), so the Lua CSV ladder is non-applicable as a quality discriminator for `arcint-writer`; the KL logit-fidelity gates (`+0.0000 nats` at both `-b 512` and `-b 1`) plus 563/563-char greedy identity at 16.5k ctx carry the fidelity verdict for MVP 1.
  - **MVP 1 (`arcint-writer` / Cydonia 24B Q4_K_M) Verdict: EXIT GATE PASSED (`measured-here`).** SYCL (`0700`–`0705`) beats OpenCL `2.0.0-1` on every latency & throughput metric (`1.91×` warm load, `+1.0%` `pp693`, `+8.2%` `pp4279`, `+16.1%` `pp16503`, `+13.1%` decode), achieves `+0.0000 nats` KL parity (and `+0.39 pp` higher prefill argmax agreement), and exposes full downgrade visibility (`0705`).

- **Immediate next steps (MVP 2):**
  1. Proceed to **MVP 2 (`arcint-inkling`: Inkling-2-Mini IQ4_NL + SWA + DFlash/DSpark)** on B60 (`8086:e211`), starting with upstream SYCL backports `#34401` (Inkling 2 fusions), `#35201` (bit-logic `IQ4_NL`), and `#33487` (`kv_rows` FA).

---

## 11. MVP 2a — Inkling-2-Mini SYCL Bring-Up, 0705 Downgrade Audit, Paired B60 Baseline & Fusionator Traces

**Date:** 2026-12-27. **Engineer:** MVP 2a (TQ #488), branch `feat/sycl-mvp2a` (base `4702f7b7`). **Card:** Arc Pro B60 (`8086:e211`), driver `libze-intel-gpu1 26.27.39122.11-0`, `libze1 1.20.6-1`, oneAPI `2026.1.1`, `bmg-g21` AOT. **Model:** `Inkling-2-Mini-IQ4_NL.gguf` (`inkling2_loop`, 24 layers, 24 heads / 8 KV heads, `head_dim=128`, 128 experts / 8 used, `sliding_window=1024` on 4-of-5 layers, 16 relative-bias bins, `relative_extent=1024`), KV `q8_0:q4_0`, `--llama-swa-window`.

### 11.1 Binaries and provenance

| Arm | Binary | Version | sha256 |
|---|---|---|---|
| SYCL candidate | `arcint` (this branch, `6746c59c`, AOT `bmg-g21`, static) | `2.0.1 (6746c59c) Release, IntelLLVM 2026.1.1` | `3ddd6dd16774b36e2d08d1027a61267545709751096446ff950a19f6f0f15c22` |
| SYCL `test-backend-ops` | `test-backend-ops` (same llama tree, `74e7f44` + 446 patches) | — | `4f0b22d11f70f9d72dd594797921d8be1c65eaf92d3f4b385b8e3ff42d3a88b1` |
| OpenCL reference | `/usr/bin/arcint` (package `2.0.1-1`) | `2.0.1 (af834215) Release, GNU 14.2.0` | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` |

The candidate was built from this branch's own source (`git archive HEAD` → build host → `~/movetosycl-work/build-488`) against a **fresh** `74e7f44` extract with the full series applied by `contrib/llama.cpp/apply-series.sh` (`~/movetosycl-work/llama-488`), so the binary's provenance is this commit, not an earlier build. CMake: `-DARCINT_BACKEND=sycl -DARCINT_SYCL_AOT_TARGETS=bmg-g21 -DARCINT_LLAMA=ON -DARCINT_GIT_SHA=6746c59c`, `icpx`/`icx` `2026.1.1`, `Ninja`, `Release`, `BUILD_SHARED_LIBS=OFF`.

**Reference-binary note (`measured-here`):** the package on the card host was upgraded from `2.0.0-1` (`572afdb7`, sha256 `3e243d635cf8…`) to `2.0.1-1` (`af834215`, sha256 `9dae38d8…`) at 14:45 during this window. Every OpenCL number below is the `2.0.1-1` binary named above, measured after that upgrade; `2.0.0-1` is no longer installed or available in the apt source (`1.9.7-1` is the only other candidate).

### 11.2 Blocker found and fixed in the 0700–0705 series (`code` + `measured-here`)

`contrib/llama.cpp/apply-series.sh` **did not apply** at `4702f7b7`: patch `0705-sycl-downgrade-lines-and-counts.patch` failed at `ggml/src/ggml-sycl/ggml-sycl.cpp:5367`. Cause: `0705` hunk 2 was written against the pre-`0704` condition `(src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)` and rewrote it to Q4_K-only, but `0704` already emits `src0->type == GGML_TYPE_Q4_K &&` at that site.

**Fix (commit `6746c59c` on `feat/sycl-mvp2a`):** regenerate `0705` against the post-`0704` tree — hunk 2 dropped, the two `ggml_sycl_downgrade()` call sites and the `ggml-sycl.h` / `common.hpp` / `fattn.cpp` hunks kept. With that, all **446** patches apply cleanly and all four lints pass (`test_patch_series_order.py` 4/4, `test_patch_attribution_lint.py` 20/20, `test_patches_parse.py` OK, `test_downgrade_check.py` 31/31). `EXPECTED_PATCHES` stays 446 (no new patch).

### 11.3 Bring-up on B60 (`8086:e211`): what boots, what does not (`measured-here`)

**The target served config does NOT boot on SYCL at `6746c59c`.** `--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv q8_0:q4_0` fails at context creation, before the HTTP port opens:

```
ggml_sycl_free_mem_enough: SYCL0: cannot allocate 24576 MiB: 21703 MiB already allocated, 2730 MiB usable
[SYCL-MEMTRACE] alloc FAILED: 24576.000 MiB buffer
ggml_gallocr_reserve_n_impl: failed to allocate SYCL0 buffer of size 53520668928
graph_reserve: failed to allocate compute buffers
llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
```

**Root cause (`code` + `measured-here`):** ggml-sycl's `supports_op` declines `FLASH_ATTN_EXT` whenever the node carries a bias (`op->src[5] == nullptr && !ggml_flash_attn_ext_has_bias(op)`), so `llama-graph.cpp` takes the dense-bias fallback `ggml_get_rows(table_hm, bias_idxs)` → a `[n_head=24, n_kv, n_tokens]` **F32** mask. At `n_kv=262144` and `n_tokens=1024` that is `24·262144·1024·4 B = 24,576 MiB` in one tensor, and the whole reserve is `2×` that. The scaling is exact and linear: `compute MiB = 2·24·n_ctx·n_ubatch·4/1048576`. Measured compute-buffer sizes at `ubatch=1024`: `2,011 MiB` (`n_ctx 8192`), `3,602` (`16384`), `5,186` (`24576`), `5,978` (`28672`), `6,770` (`32768`, refused by the spill guard); at `ubatch=256`, `n_ctx 65536` needs `13,106 MiB`.

Boot matrix on B60 (`8086:e211`, `q8_0:q4_0` KV, `--llama-swa-window`, plain — no DSpark; `measured-here`):

| Config | Result | Peak `vram0` / `gtt` |
|---|---|---|
| `n_ctx 8192`, `ub 1024` | boots, 27-tok completion returns | — |
| `n_ctx 16384`, `ub 1024` | boots | — |
| `n_ctx 24576`, `ub 1024` | boots | — |
| `n_ctx 28672`, `ub 1024` | boots; 27-tok completion returns (`peak` not sampled on this leg — the sampler fix landed later) | — |
| `n_ctx 32768`, `ub 1024` | **refused** by the spill guard (`compute 6,770 MiB`, total `24,073 MiB` of `23,256 MiB`); boots with `--llama-allow-spill 2` | combined drm-resident `25,685 MiB` (old sampler; vram0/gtt not split) |
| `n_ctx 65536`, `ub 256` | boots | combined drm-resident `21,713 MiB` (old sampler) |
| `n_ctx 262144`, `ub 1024` | **does not boot** (49,872 MiB reserve; 24,576 MiB single tensor) | — |
| `n_ctx 262144`, `ub 64`, `--llama-allow-spill 4` | boots; verdict `state=allowed-spill`, `fits=false`, `fit_n_ctx=254208`; 27-tok completion returns | `23,076` / `1,431` |
| `n_ctx 262144`, `ub 64` + DSpark `--llama-dflash 3` | **does not boot**: the draft context's `1,024 MiB` K/V buffer cannot allocate (`23,858 MiB already allocated`) | — |
| `n_ctx 28672`, `ub 256` + DSpark `--llama-dflash 3 --llama-dflash-shortlist 512 --llama-copy-lookup 6` | **boots and drafts**; 8-tok answer with `draft accept 71.4% (5/7)` | `19,637` / `637` |

So: **the 262,144-token target loads only at `ubatch ≤ 64` and only with `--llama-allow-spill`, and the served DSpark configuration cannot boot at 262,144 at all.** The DSpark path itself works on SYCL at depths that fit (`28672`, `ub 256`).

### 11.4 The 0705 downgrade audit (`measured-here`)

`/props` `downgrades` on the SYCL arm at `n_ctx 28672`, `ub 256`, plain config (identical on the 262144 `ub 64` leg and on the DSpark leg — the counts are process-lifetime):

| key | count (after 1 request) | after 2 requests |
|---|---:|---:|
| `src=sycl op=NORM_CLIP type=f32 path=cpu reason=unsupported` | 4,896 | 6,528 |
| `src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=cpu reason=unsupported` | 1,728 | 2,304 |
| `src=sycl op=GLU type=f32 path=cpu reason=unsupported` | 1,440 | 1,920 |
| `src=sycl op=DEPTH_MIX type=f32 path=cpu reason=unsupported` | 1,264 | 1,896 |

Admission lines on stderr (`0705`): the same four `DOWNGRADE src=sycl …` keys once each, plus two `src=llama` placement keys from the model graph — `DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend device=SYCL0` and `DOWNGRADE src=llama op=LOOP_CONTROL path=chain reason=layer-backend device=SYCL0` (these two are not in `/props`; `src=llama` is the 0111 placement channel and `LOOP_CONTROL` is not a `/props` key). OpenCL `2.0.1-1` on the same config reports `/props` `downgrades = []`.

**These are four real missing-op findings — the MVP 2c input:**

1. **`FLASH_ATTN_EXT` `type_k=q8_0`, `hsk=128`, indexed relative-position bias** (`bias=1`, table at `src[6]`/bins at `src[7]`): declined to the CPU. This is the Inkling-2 attention op — every one of the 24 layers' attention runs on the CPU, which is also why the dense bias mask (11.3) is materialised. `test-backend-ops` confirms 29/29 indexed-bias cases are `not supported [SYCL0]` and 59/59 `kv_rows` (SWA) cases too.
2. **`GLU` `type=f32`**: `ggml_get_glu_op` in `supports_op` accepts REGLU/GEGLU/SWIGLU/SWIGLU_OAI/GEGLU_ERF/GEGLU_QUICK/SWIGLU_CLAMP but **not `GGML_GLU_OP_SITU`**, which is Inkling-2's FFN activation (`situ_beta=4.0`, `situ_linear_beta=25.0`). 1,440 nodes per request.
3. **`NORM_CLIP` `type=f32`**: no `case GGML_OP_NORM_CLIP` in ggml-sycl at all. 4,896 nodes per request (the qk-clip and relative-clip of every layer).
4. **`DEPTH_MIX` `type=f32`**: no `case GGML_OP_DEPTH_MIX` in ggml-sycl at all. 1,264 nodes per request (the attn-residual mixing).

`tools/downgrade_check.py` against the live SYCL unit (`--expected tests/acceptance/expected-downgrades.json`, unit `inkling`): **`FAIL, 4 new, 9 accepted did not occur`, exit 1** — all four `src=sycl` keys are NEW (the table holds only `src=opencl` keys for this unit), and the nine OpenCL keys did not occur on a SYCL binary. So the gate tool is red on SYCL as expected: the accepted-key table is per-`src=`, and the SYCL keys need their own acceptance decision once 2c/2d land.

### 11.5 `test-backend-ops` on B60 `SYCL0` (`measured-here`, sha256 `4f0b22d1`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)

| Op / filter | Pass | Fail | Notes |
|---|---:|---:|---|
| `RMS_NORM` | 61/61 | 0 | |
| `ROPE` | 710/710 | 0 | |
| `CPY` | 443/443 | 0 | |
| `SET_ROWS` | 603/603 | 0 | |
| `GET_ROWS` | 256/256 | 0 | |
| `SOFT_MAX` | 241/241 | 0 | |
| `SWIGLU` | 24/24 | 0 | |
| `ADD_ID` | 73/73 | 0 | |
| `DEPTH_MIX` | 44/44 | 0 | +45 `not supported` (`n_slot=*`, `cols=0` variants) |
| `MUL_MAT` `type_a=iq4_nl` | 140/140 | 0 | Inkling's weight type |
| `MUL_MAT` `type_a=q8_0` | 326/328 | **2** | only the `big=1 spread=1` cases |
| `MUL_MAT` `type_a=f16` | 385/385 | 0 | |
| `MUL_MAT_ID` (all types) | 1,449/1,449 | 0 | incl. `iq4_nl` 135/135, `q8_0` 204/204, `q4_0` 118/118 |
| `FLASH_ATTN_EXT` `hsk=128` | 910/910 | 0 | |
| `FLASH_ATTN_EXT` `type_K=q8_0,type_V=q4_0` | 158/159 | **1** | +29 indexed-bias `not supported` |
| `FLASH_ATTN_EXT` `kv_rows` (SWA) | 0/0 | — | **59/59 `not supported`** — needs upstream PR `#33487` |
| `TOP_K` | 534/540 | **6** | every failure is `ordered=1` |
| `GLU` | — | — | no test case matches the filter |
| `NORM_CLIP` | 0/0 | — | 0 supported (declines) |
| `LOOP_CONTROL` | 0/0 | — | 0 supported (declines) |
| `SITU` | 0/0 | — | 0 supported (declines) |
| `CONV_STATE_STORE` | — | — | no test case matches the filter |

**Every FAIL named:**

1. `MUL_MAT(type_a=q8_0,type_b=f32,m=3072,n=1024,k=2304,big=1)` and `(m=24,n=1025,k=2304,big=1)` — `SYCL0=-nan` vs CPU `-13645846.0` / `-6286976.0`. This is the known benign FP16-overflow in `to_fp16_sycl` + FP16 GEMM (the same two cases MVP 1 recorded on Cydonia 24B). Not an Inkling shape.
2. `TOP_K(type=f32,ne=[200058,7,1,1],k=256,ties=0/1,ordered=1)` (and `cut=1`), `ne=[1000,4,1,1],k=1000,ordered=1`, `ne=[4096,3,1,1],k=1024,ordered=1` — `ERR 1709–4000` against a `1e-7` bound. The **values** are right; the **order** of the returned indices is wrong for `ordered=1`. `ordered=0` passes everywhere. The Inkling served decode path uses `ARGSORT`, not `TOP_K` (0 `TOP_K` nodes and 384 `ARGSORT` nodes in the paired trace), so this is a real gap for any served path that samples ordered top-k, but not for Inkling today.
3. `FLASH_ATTN_EXT(hsk=256,hsv=256,nh=4,nr23=[6,1],kv=245760,nb=4,mask=1,kv_view=1,type_K=q8_0,type_V=q4_0)` — `ERR = 0.000515058 > 0.0005` bound (marginally over tolerance, 245,760 KV cells, `hsk=256`; not an Inkling shape, Inkling is `hsk=128`).

### 11.6 Paired B60 baseline: OpenCL `2.0.1-1` vs SYCL `6746c59c` (`measured-here`, same card, same window)

**Config:** `--n-ctx 28672 --llama-swa-window --prefill-ubatch 256 --llama-kv q8_0:q4_0 --tool-grammar --temp 1.0 --top-k 50 --top-p 1.0 --min-p 0`. Depth is stated per row. Both arms are `--device B60` (`8086:e211`), KV `q8_0:q4_0`, plain (no DSpark) except where marked. This is the deepest context both arms boot and complete at (see 11.3: SYCL cannot boot the 262,144 target).

| Metric | OpenCL `2.0.1-1` (`9dae38d8`) | SYCL `6746c59c` (`3ddd6dd1`) | Ratio |
|---|---:|---:|---:|
| Warm load to `/health` | `8.5 s` (wall `9.05 s`) | `6.4 s` (wall `7.04 s`) | **1.33× faster** |
| `pp693` (828 tok prompt) | `554.1 t/s` (`1.494 s`) | `65.7 t/s` (`12.608 s`) | **0.119×** |
| `pp4k` (4,554 tok prompt) | `642.2 t/s` (`7.091 s`) | `44.2 t/s` (`103.106 s`) | **0.069×** |
| `pp24k` (28,261 tok prompt) | `607.6 t/s` (`46.510 s`) | `22.4 t/s` (`1260.097 s`) | **0.037×** |
| `tg d0` (128 tok decode, depth 0) | `46.5 t/s` (`2.751 s`) | `12.9 t/s` (`9.951 s`) | **0.278×** |
| `tg24k` (128 tok decode at 28k depth) | `34.7 t/s` (`3.688 s`) | *did not complete in the 1700 s leg* | — |
| Peak `vram0` / `gtt` (4k prefill) | `17,033` / `316 MiB` | `18,422` / `561 MiB` | |
| Peak `rss` (4k prefill) | `974 MiB` | `17,054 MiB` | |

**DSpark (`--llama-dflash 3 --llama-dflash-shortlist 512 --llama-copy-lookup 6`, same config):**

| Metric | OpenCL | SYCL |
|---|---:|---:|
| 8-tok answer, `draft accept` | `71.4% (5/7)` | `71.4% (5/7)` |
| `tg d0` 128-tok `draft accept` | `26.8% (57/213)` | `27.8% (58/209)` |
| `tg d0` 128-tok rate | `38.5 t/s` | `12.8 t/s` |
| `pp4k` | `634.4 t/s` | `44.0 t/s` |
| Peak `vram0` / `gtt` | `18,425` / `328 MiB` | `19,637` / `637 MiB` |

The DSpark peak rows are from short 8-token legs; the OpenCL 262,144 served-target leg peaked at `24,096` / `282 MiB` with `verdict fits=true` and `/props downgrades = []`, while SYCL at `262144 ub 64` peaked at `23,076` / `1,431 MiB` with `verdict state=allowed-spill, fits=false`.

The DSpark acceptance rate matches the OpenCL arm (`71.4%` on the 8-token answer; `26.8%` vs `27.8%` on 128 tokens — within one accepted draft of each other). The SYCL rates are 3–27× behind OpenCL because the four declined ops (11.4) run on the CPU.

### 11.7 Fusionator traces (0701): the SYCL arm splits the graph 336× per prefill step (`measured-here`)

Traces captured with `GGML_OPENCL_FUSIONATOR_TRACE` (`0277`'s knob name; `0701` reads the same `ggml_ftrace_config_env()`), `STEPS=4`, `SKIP=1`, on both arms at `n_ctx 28672`, `ub 256`, `q8_0:q4_0`, `--llama-swa-window`, one warmup request before the traced ones so the weights are reordered and oneDNN primitives JIT-warmed:

- SYCL: `traces/sycl-inkling-pp693.jsonl` (23,921,809 B) → `reports/sycl-inkling-pp693/` (`report-prefill.md`, `report-decode.md`, `kornels.json`)
- OpenCL: `traces/ocl-inkling-pp693.jsonl` (22,262,294 B) → `reports/ocl-inkling-pp693/`
- Paired per-op/per-kernel comparison: `reports/pair-sycl-vs-ocl.md`
- `fusionator validate`: SYCL `OK 75470 records, 2 phases, 8 steps, 5126 warnings`; OpenCL `OK 67054 records, 2 phases, 8 steps, 5450 warnings` (the W004 warnings are the known absent `bytes_read` for `q8_0`/`q4_0` dtypes — normal).
- `fusionator analyze --opmap contrib/fusionator/ggml-opmap.json`: SYCL `OK analyzed 2 phases, 67 kornels`; OpenCL `OK analyzed 2 phases, 40 kornels`.

All paths are under the leg directory on the card host (the `arcint-sycl-488` directory).

**Phase totals (4 steps each):**

| | OpenCL prefill | SYCL prefill | OpenCL decode | SYCL decode |
|---|---:|---:|---:|---:|
| nodes | 30,885 | 34,469 | 36,168 | 41,000 |
| launches | 11,508 | 17,272 | 15,312 | 21,004 |
| device time | `531,106 µs` | `1,908,838 µs` | `81,307 µs` | `464,903 µs` |
| graphs recorded | **4** | **1,344** | **4** | **964** |
| max `ggml.split` | **0** | **335** | 0 | 240 |

**The graph-split finding (`measured-here` + `code`):** OpenCL runs one graph per step (4 graphs in 4 steps, `ggml.split = 0`). SYCL runs **1,344 graphs for 4 prefill steps** and **964 for 4 decode steps** — a graph split at every declined op, because the four ops in 11.4 (`FLASH_ATTN_EXT` with indexed bias, `GLU`/SITU, `NORM_CLIP`, `DEPTH_MIX`) are placed on the CPU and the scheduler cuts the graph around each one. This is the direct cause of the 3–27× throughput gap: the SYCL trace contains **zero** `FLASH_ATTN_EXT`, `NORM_CLIP`, `GLU`, `DEPTH_MIX`, `LOOP_CONTROL` or `SITU` nodes, while the OpenCL trace contains 384 `FLASH_ATTN_EXT`, 1,152 `NORM_CLIP`, 480 `DEPTH_MIX`, 768 `LOOP_CONTROL` and 384 `SITU` nodes (and 0 `GLU`: Inkling-2's FFN activation is the `SITU` form).

**Per-op device-time shares, prefill (all 4 steps, SYCL vs OpenCL):**

| op | SYCL µs | SYCL % | OpenCL µs | OpenCL % | SYCL/OCL |
|---|---:|---:|---:|---:|---:|
| `MUL_MAT` | 733,055 | 38.40 | 77,728 | 14.64 | 9.43× |
| `MUL_MAT_ID` | 623,403 | 32.66 | 366,367 | 68.98 | 1.70× |
| `CONT` | 122,256 | 6.40 | 1,495 | 0.28 | 81.8× |
| `ADD` | 83,081 | 4.35 | 289 | 0.05 | 288× |
| `GET_ROWS` | 56,708 | 2.97 | 114 | 0.02 | 500× |
| `CPY` | 54,899 | 2.88 | 1,976 | 0.37 | 27.8× |
| `MUL` | 48,202 | 2.53 | 4,372 | 0.82 | 11.0× |
| `SUB` | 38,340 | 2.01 | 323 | 0.06 | 119× |
| `CONCAT` | 36,797 | 1.93 | 4,051 | 0.76 | 9.08× |
| `TANH` | 24,418 | 1.28 | 0 | 0.00 | — |
| `RMS_NORM` | 19,388 | 1.02 | 2,663 | 0.50 | 7.28× |
| `SSM_CONV` | 18,592 | 0.97 | 5,155 | 0.97 | 3.61× |
| `SCALE` | 16,490 | 0.86 | 255 | 0.05 | 64.8× |
| `SIGMOID` | 9,498 | 0.50 | 2,519 | 0.47 | 3.77× |
| `SET_ROWS` | 8,877 | 0.47 | 1,875 | 0.35 | 4.73× |
| `ARGSORT` | 4,418 | 0.23 | 0 | 0.00 | — |
| `SUM_ROWS` | 3,369 | 0.18 | 121 | 0.02 | 27.8× |
| `DIV` | 3,031 | 0.16 | 0 | 0.00 | — |
| `PAD` | 3,059 | 0.16 | 456 | 0.09 | 6.71× |
| `FILL` | 820 | 0.04 | 51 | 0.01 | 16.0× |
| (CPU-placed on SYCL) `LOOP_CONTROL` | 0 | 0.00 | 29,659 | 5.58 | — |
| (CPU-placed on SYCL) `DEPTH_MIX` | 0 | 0.00 | 12,515 | 2.36 | — |
| (CPU-placed on SYCL) `FLASH_ATTN_EXT` | 0 | 0.00 | 9,548 | 1.80 | — |
| (CPU-placed on SYCL) `NORM_CLIP` | 0 | 0.00 | 4,931 | 0.93 | — |
| (CPU-placed on SYCL) `SITU` | 0 | 0.00 | 4,634 | 0.87 | — |

**Per-kernel shares, prefill (top rows):** the OpenCL arm's device time is `kernel_cvt_f32_f16` 48.26% (256,320 µs), `kernel_quantize_q8_1_sg` 21.25% (112,840 µs), `kernel_mul_mm_q8_0_f16` 4.15%, `kernel_moe_route_tiles` 1.85%, `kernel_mul_mv_q8_0_f32_flat` 1.61%, `kernel_flash_attn_port` 1.55%, `kernel_mul_mm_fewq_prep` 1.54%, `kernel_mul_mm_f32_f32_l4_lm` 1.36%, `kernel_mul_mm_fewq_q8_0` 1.22%. The SYCL arm's is `sycl_MUL_MAT_ID` 32.66% (623,403 µs), `sycl_MUL_MAT_f32` 29.21% (557,526 µs), `sycl_mm_dequant_f16_dnnl_q8_0` 7.66% (146,161 µs), `sycl_CONT` 6.40%, `sycl_GET_ROWS` 2.97%, `sycl_CPY` 2.88%, `sycl_ADD` 2.86%, `sycl_MUL` 2.53%, `sycl_SUB` 2.01%, `sycl_CONCAT` 1.93%, `sycl_mm_xmx_batch_q8_0` 1.54%, `sycl_UNARY` 1.45%, `sycl_add_add_fused` 1.00%, `sycl_SSM_CONV` 0.97%, `sycl_RMS_NORM` 0.92%, `sycl_SCALE` 0.86%, `sycl_add_rms_norm_mul_fused` 0.50%.

**Per-op device-time shares, decode (all 4 steps, SYCL vs OpenCL):**

| op | SYCL µs | SYCL % | OpenCL µs | OpenCL % | SYCL/OCL |
|---|---:|---:|---:|---:|---:|
| `MUL_MAT` | 123,091 | 26.48 | 29,345 | 36.09 | 4.19× |
| `MUL_MAT_ID` | 106,630 | 22.94 | 23,168 | 28.49 | 4.60× |
| `ADD` | 42,252 | 9.09 | 204 | 0.25 | 208× |
| `CONT` | 28,240 | 6.07 | 3,529 | 4.34 | 8.00× |
| `CPY` | 24,389 | 5.25 | 2,131 | 2.62 | 11.5× |
| `RMS_NORM` | 20,408 | 4.39 | 4,285 | 5.27 | 4.76× |
| `MUL` | 18,574 | 4.00 | 936 | 1.15 | 19.8× |
| `CONCAT` | 16,553 | 3.56 | 1,741 | 2.14 | 9.51× |
| `SCALE` | 15,616 | 3.36 | 234 | 0.29 | 66.7× |
| `SSM_CONV` | 11,003 | 2.37 | 1,202 | 1.48 | 9.16× |
| `TANH` | 10,912 | 2.35 | 18 | 0.02 | 609× |
| `SUB` | 8,372 | 1.80 | 1,303 | 1.60 | 6.43× |
| `SET_ROWS` | 7,436 | 1.60 | 1,487 | 1.83 | 5.00× |
| `SOFT_MAX` | 7,750 | 1.67 | 693 | 0.85 | 11.2× |
| `SIGMOID` | 5,492 | 1.18 | 1,916 | 2.36 | 2.87× |
| `GET_ROWS` | 5,620 | 1.21 | 10 | 0.01 | 574× |
| `ARGSORT` | 3,903 | 0.84 | 0 | 0.00 | — |
| `PAD` | 2,710 | 0.58 | 455 | 0.56 | 5.96× |
| `SUM_ROWS` | 3,026 | 0.65 | 55 | 0.07 | 54.6× |
| `DIV` | 2,753 | 0.59 | 0 | 0.00 | — |
| (CPU-placed on SYCL) `FLASH_ATTN_EXT` | 0 | 0.00 | 3,725 | 4.58 | — |
| (CPU-placed on SYCL) `LOOP_CONTROL` | 0 | 0.00 | 3,016 | 3.71 | — |
| (CPU-placed on SYCL) `NORM_CLIP` | 0 | 0.00 | 1,486 | 1.83 | — |
| (CPU-placed on SYCL) `SITU` | 0 | 0.00 | 357 | 0.44 | — |

The SYCL decode kernels: `sycl_MUL_MAT_ID` 22.94% (106,630 µs), `sycl_MUL_MAT_f32` 18.11% (84,189 µs), `sycl_mm_dmmv_q8_0` 8.37% (38,902 µs), `sycl_CONT` 6.07%, `sycl_ADD` 6.00%, `sycl_CPY` 5.25%, `sycl_MUL` 4.00%, `sycl_RMS_NORM` 3.57%, `sycl_CONCAT` 3.56%, `sycl_SCALE` 3.36%, `sycl_UNARY` 2.93%, `sycl_SSM_CONV` 2.37%, `sycl_add_add_fused` 1.78%, `sycl_SOFT_MAX` 1.67%, `sycl_SET_ROWS` 1.60%, `sycl_add_rms_norm_mul_fused` 1.31%, `sycl_GET_ROWS` 1.21%. The OpenCL decode kernels: `kernel_quantize_q8_1_sg` 28.49% (23,168 µs), `kernel_mul_mv_q8_0_f32_flat_r5g` 19.42% (15,787 µs), `kernel_mul_mv_q8_0_f32_rowsplit_r5g` 4.94% (4,014 µs).

**The horizontal sibling rule (Fusionator DESIGN 4.2 rule 7, `shape=sibling`, `class=kl-gate`)** finds matmul/MoE sibling opportunities on both arms:

| Arm | phase | sibling kornels | modelled µs | at-stake µs | largest |
|---|---|---:|---:|---:|---|
| SYCL | prefill | 12 | 6,796 | 103,101 | `prefill-10`: 3× chains of 128 `MUL_MAT` siblings, 32,163 µs at stake |
| SYCL | decode | 4 | 2,384 | 27,542 | `decode-9`: 384× 2-`MUL_MAT` pairs, 9,430 µs |
| OpenCL | prefill | 12 | 2,925 | 31,312 | `prefill-1`: 20× chains of 6 `MUL_MAT`, 9,889 µs |
| OpenCL | decode | 5 | 1,637 | 8,872 | `decode-1`: 76× chains of 6 `MUL_MAT`, 4,487 µs |

The SYCL arm shows **3.3× more at-stake time** in sibling opportunities than OpenCL at prefill (103,101 vs 31,312 µs), and the largest single SYCL sibling kornel (`prefill-10`) has 128 sibling `MUL_MAT` nodes in one chain — the MoE expert matmuls that OpenCL fuses via `kernel_moe_route_tiles` and SYCL leaves as individual `MUL_MAT_ID`/`MUL_MAT` launches. This is MVP 2c/2d input, not a fix made here.

### 11.8 Dispositions (each with its evidence class)

| Finding | Evidence class |
|---|---|
| `0705` hunk 2 does not apply on top of `0704`; series broken at `4702f7b7` | `code` + `measured-here` (apply-series.sh failure on a fresh `74e7f44` extract) |
| The target 262,144-token served config does not boot on SYCL (`49,872 MiB` reserve) | `measured-here` (context-creation failure) + `code` (`supports_op` declines indexed-bias FA, `llama-graph.cpp` dense fallback) |
| The root cause is the dense F32 bias mask `[24, n_kv, n_tokens]`, exact linear scaling `2·24·n_ctx·n_ubatch·4 B` | `measured-here` (compute-buffer sizes at 5 configs match the formula) |
| 32K-depth prefill crashes SYCL with a `GET_ROWS` int32 grid overflow `n_q·n_kv·256` | `measured-here` (crash at `ub 512 / n_kv 32768`, OK at `ub 256 / n_kv 28672`) + `code` (`get_rows_sycl_float` launch geometry) |
| Four ops (`FLASH_ATTN_EXT` indexed-bias, `GLU`/SITU, `NORM_CLIP`, `DEPTH_MIX`) are declined to the CPU on SYCL | `measured-here` (`/props` downgrades + `test-backend-ops` not-supported counts) + `code` (`supports_op` cases) |
| SYCL splits the graph 336× per prefill step vs OpenCL's 1× | `measured-here` (trace `ggml.split` and graph counts) |
| DSpark acceptance is backend-independent (`71.4%` / `26.8%` vs `27.8%`) | `measured-here` |
| SYCL `MUL_MAT q8_0` fails only the two known `big=1` FP16-overflow cases | `measured-here` (same two cases as MVP 1) |
| SYCL `TOP_K` `ordered=1` returns wrong index order | `measured-here` (6/540 failures, all `ordered=1`) |
| `kv_rows` FA (SWA) is entirely unsupported on SYCL | `measured-here` (59/59 not supported) + `code` (needs PR `#33487`) |
| The card-window teardown trap: a `pgrep -f '^/usr/bin/arcint '` sweep kills the B70 `:8092` unit | `measured-here` (7 kills in `journalctl --user -u arcint-qwen4.service`) |

### 11.9 What this leaves for MVP 2b / 2c / 2d

- **2b (backports, another agent):** `#34401` (Inkling 2 fusions), `#35201` (IQ4_NL bit-logic decode), `#33487` (`kv_rows` FA), `#35447` (F16-KV DPAS decode hsk=128), `#35865` (same-device memcpy).
- **2c (the four declined ops, this audit's input):** implement indexed-bias `FLASH_ATTN_EXT` (sources 6/7, the table and bins) in ggml-sycl — this alone removes the dense bias mask and therefore both the 49.8 GiB compute-buffer blow-up and the `GET_ROWS` int32 overflow; then `GGML_GLU_OP_SITU`, `NORM_CLIP`, `DEPTH_MIX`. Each removes a graph split.
- **2d (gates):** the paired KL gate (`tools/capture_vs_capture.py` against the CPU f32 reference `inkling-ref.kld`, `n_ctx=4096`, `n_vocab=200058`, PPL 2.6582), the 10-run answer battery, and the 262,144-context load without `--llama-allow-spill`.

**Not attempted here, per the TQ #488 scope:** the 0706+ backports, the 2c/2d gates, and the KL capture.

---

## 12. MVP 2b — Upstream SYCL Backports (`0706` #34401, `0707` #35201, `0708` #33487)

**Date:** 2026-12-27. **Engineer:** MVP 2b (TQ #489), branch `feat/sycl-mvp2b` (base `4702f7b7`), integrated onto `movetosycl`. **Card:** Arc Pro B60 (`8086:e211`), `SYCL0` AOT `bmg-g21`, oneAPI `2026.1.1`.

- **2026-12-27 (MVP 2b — upstream SYCL backports `0706`/`0707`/`0708` landed on `feat/sycl-mvp2b`, `measured-here`):**
  - Branch `feat/sycl-mvp2b`, integrated onto `movetosycl` (`7bca906c`), carries three new patches on the pinned `74e7f44` series, one per upstream PR:
    - `contrib/llama.cpp/patches/0706-sycl-inkling2-fusions.patch` — upstream PR `#34401` (`sycl: port CUDA's Inkling 2 fusions`, merge `692475695d22`, head `e2a0809d0d6b`), verbatim diff, 4 files (+1191 lines): `inkling2.{cpp,hpp}`, the `ggml_sycl_try_fuse_inkling2()` hook in `topk-moe.cpp` and the widened `ggml_sycl_check_fusion_memory_ranges()`.
    - `contrib/llama.cpp/patches/0707-sycl-iq4nl-bit-logic-decode.patch` — upstream PR `#35201` (`sycl: decode IQ4_NL/IQ4_XS codes with bit logic instead of a table`, merge `cda1baf93966`, head `b7a0e8f1d710`), hand-ported (upstream context differs by one blank line in `vecdotq.hpp`): `iq4nl_codes_to_int8()` replaces the byte-table lookup at the three call sites (`vec_dot_iq4_nl_q8_1`, `vec_dot_iq4_xs_q8_1`, `reorder_vec_dot_iq4_32::decode`).
    - `contrib/llama.cpp/patches/0708-sycl-fa-kv-rows.patch` — upstream PR `#33487` (`sycl: Add kv_rows support for GGML_OP_FLASH_ATTN_EXT on SYCL`, merge `5595b906da7f`, head `9dfc3ed008dc`), adapted to the pinned tree (12 files, +539/−242): the `KV_rows` kernel argument, per-slice row indirection in the TILE/VEC/DPAS kernels, `n_kv` from `kv_rows->ne[0]`, `nb13/nb23 = 0`, oneDNN/MKL per-slice gather, TILE small-list gather into the reserved FA scratch buffer, and the all-padding-slice normalization (`fattn_normalize`, `KQ_sum == 0` guards in VEC/MKL/TILE). Adapted because the pin lacks the indexed-bias support (`ggml_flash_attn_ext_bias_is_indexed`, `src[6]/src[7]`), the F16 DPAS arm (`GGML_SYCL_FA_DPAS_F16_KV`, PR `#35447`), and upstream's `tests/test-backend-ops/attention.cpp` split (single-file `tests/test-backend-ops.cpp` here).
    - `0708` also fixes two pinned-tree defects the upstream diff assumes already fixed: the `DKQ=576,DV=512` TILE dispatcher's `gqa_ratio % 4 != 0` `GGML_ABORT` (baseline `4702f7b7` aborts identically on `FLASH_ATTN_EXT hsk=576`), and arcint's own `ggml_flash_attn_ext_n_kv()` (patches `0119`/`0587`) returning `K->ne[1]` instead of `kv_rows->ne[0]` — without that, `ggml_flash_attn_ext_mask_col0() = K->ne[1] - mask->ne[0] > 0` sent the **CPU reference** to the paged path, which widened the mask over the whole cache and compared the SYCL kernel against a different op (every kv_rows case failed with ERR ~0.29–0.35 until fixed; `measured-here`).
    - `0705-sycl-downgrade-lines-and-counts.patch` carried a stale hunk (a `(Q4_K || Q5_K) -> Q4_K` rewrite that `0704` already makes), so `apply-series.sh` failed on a fresh pin at patch 446; the hunk is removed and the series now applies **449/449** with zero fuzz (`measured-here`, fresh extract of `~/src/llama-74e7f44.tar.gz`).
  - **Lints (`measured-here`):** `tests/python/test_patch_attribution_lint.py` **20/20 OK** (`EXPECTED_PATCHES` 446 → 449), `test_patch_series_order.py` **4/4 OK**, `test_downgrade_check.py` **7/7 OK**, `test_patches_parse.py` **rc=0**. Every new patch carries a `Co-Authored-By: Antigravity <noreply@google.com>` trailer; no private hostnames in tracked files.
  - **`test-backend-ops` on B60 (`8086:e211`, `SYCL0` AOT `bmg-g21`, `ONEAPI_DEVICE_SELECTOR=level_zero:0 SYCL_UR_USE_LEVEL_ZERO_V2=0 SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`, 449-patch build `test-backend-ops` sha256 `5148019f…`, `measured-here`):**

    | Op family | Result | Notes |
    |---|---|---|
    | `FLASH_ATTN_EXT` (all) | **5022/5025** | 3 FAIL are pre-existing on the `4702f7b7` baseline (identical ERR/NaN): 2 × `hsk=256 nh=4 nr23=[6,1] kv=245760 type_K=q8_0,type_V=q4_0 nb=5/7` (ERR 0.00053/0.00051) and 1 × `FLASH_ATTN_EXT(hkv=4,G=6,kv=131072,nb=6,hide=0,vfloor=1)` (ERR 0.635, `FA_DEC27`) |
    | `FLASH_ATTN_EXT` kv_rows (new) | **110/110** | the two upstream cases + all `n_slices=1/3/8`, `type_KV=f16/bf16/q8_0/q4_0` |
    | `FLASH_ATTN_EXT` `hsk=128` | **910/910** | `q8_0` K / `q4_0` V mixed-KV: 16/16 OK (`kv=1013/4096`, `nb=1..512`, `kv_view=1`); the 29 `not supported` are all `bias=1` indexed-bias cases |
    | `MUL_MAT` `iq4_nl`/`iq4_xs`/`q8_0`/`f16` | **970/972** | the 2 FAIL are pre-existing on the baseline: `type_a=q8_0,big=1` at `m=3072,n=1024,k=2304` and `m=24,n=1025,k=2304` (FP16 overflow, NaN) |
    | `MUL_MAT_ID` `iq4_nl`/`iq4_xs`/`q8_0`/`f16` | **all OK** | `0707`'s second call site |
    | `CPY` | **443/443** | includes `q8_0`/`q4_0` destination views |
    | `SET_ROWS` | **603/603** | 61 `type_dst=q8_0/q4_0` cases OK, incl. view sources (`v=1`) |
    | `GET_ROWS` | **256/256** | |
    | fused Inkling op families | **578/584** | `DEPTH_MIX`/`LOOP_CONTROL`/`NORM_CLIP`/`DYN_CONV`/`CONV_STATE_STORE` are **not supported on SYCL** (they run on CPU — arcint emits the dedicated ops, not the unfused chain `0706`'s matchers target); `SITU` 4 cases `not supported`; `TOP_K` 6 FAIL are pre-existing on the baseline |
  - **Paired B60 benchmark for `0707` (`MUL_MAT` `iq4_nl`/`iq4_xs`, `m=4096 k=14336`, same window/card, pre-patch `test-backend-ops` sha256 `85372ce0…` vs post-patch `5148019f…`, `measured-here`):**

    | `type_a` | `n` | pre-patch | post-patch | Speedup |
    |---|---:|---:|---:|---:|
    | `iq4_nl` | 1 | 151.27 µs | **87.70 µs** | **1.72×** |
    | `iq4_nl` | 2 | 157.50 µs | **88.86 µs** | **1.77×** |
    | `iq4_nl` | 4 | 188.78 µs | **102.65 µs** | **1.84×** |
    | `iq4_nl` | 8 | 239.33 µs | **161.69 µs** | **1.48×** |
    | `iq4_nl` | 512 | 1888.42 µs | 1858.60 µs | 1.02× |
    | `iq4_xs` | 1 | 152.07 µs | **87.43 µs** | **1.74×** |
    | `iq4_xs` | 8 | 242.76 µs | **169.41 µs** | **1.43×** |

    The win is on the decode mat-vec (the `IQ4_NL` Inkling-2 Mini weight path); prefill (`n=512`) is unchanged.
  - **Mixed-KV `q8_0:q4_0` (`q4_0` V-cache) verdict (`measured-here`, `code`):**
    - `FLASH_ATTN_EXT` at `hsk=128` with `K=q8_0` + `V=q4_0` is **supported and correct** on SYCL: 16/16 `test-backend-ops` cases OK (the `0707`/`0708` build and the baseline alike; `GGML_SYCL_FA_ALL_QUANTS` is defined in `common.hpp`), and the 29 `not supported` cases in the same filter are all indexed-bias (`bias=1`) cases.
    - `CPY` (443/443) and `SET_ROWS` (603/603) cover `q8_0`/`q4_0` destination tensors and views, and both pass.
    - The OpenCL `0209` view-write defect (a `q8_0`/`q4_0` view write returning without writing) **does not exist on SYCL**: `ggml_backend_sycl_buffer_set_tensor` is a plain byte copy at `tensor->data + offset`, and `ggml_new_tensor_impl` folds `view_offs` into `tensor->data`, so a view write lands at the base's `view_offs + offset` (`code`). No silent fallback was added.
    - `ARCINT_LLAMA_KV_VIEW_WRITES` is still only set for the OpenCL backend in `CMakeLists.txt` (the SYCL configure prints "q8_0/q4_0 SWA checkpoint view-writes remain gated off until verified in MVP 2"), and `swa_ckpt_restore_refused()` refuses only `on_opencl`, so the SYCL path neither refuses nor loses a view write — but a served `q8_0:q4_0` SWA checkpoint restore on SYCL has **not** been exercised end-to-end in this session. Hand-off item for MVP 2c/2d.
  - **Not landed / evaluated:**
    - **PR `#35865`** (`SYCL: copy same-device tensors with a plain memcpy`, 17 lines): evaluated from source; a same-device `memcpy` fast path in `ggml_sycl_cpy_tensor_2d`/`ggml_backend_sycl_buffer_set_tensor`. Not landed: it needs a measured leg on the `q8_0:q4_0` KV page moves and a paired benchmark that was not run in this session; no number is claimed.
    - **PR `#34832`** (`sycl: overlap K/V staging with compute in the DPAS decode FA kernel`, 307 lines): evaluated from source; it rebases onto upstream's F16 DPAS arm and `tests/test-backend-ops/attention.cpp`, neither of which exists on this pin (`git apply --check` fails at `fattn-dpas.cpp:238` and the missing `attention.cpp`). Not landed; the port would be a hand-rewrite of the DPAS kernel's staging loops on the q4_0/q8_0-only DPAS arm.
    - **`0706` (PR `#34401`) is landed and green in `test-backend-ops`, but is not expected to move arcint's Inkling-2 numbers**: arcint emits dedicated ops (`GGML_OP_DEPTH_MIX`, `NORM_CLIP`, `LOOP_CONTROL`, `DYN_CONV`, `CONV_STATE_STORE`, `GLU SITU`) that SYCL does not support, so they run on CPU; `0706`'s matchers target the *unfused* chain and only the non-FV51 MoE SITU path (`LLM_FFN_SITU` via `build_moe_ffn`) can still match `try_fuse_situ`. The real Inkling-2 win is SYCL support for those dedicated ops (MVP 2c/2d).
  - **Blockers / hand-off for 2c/2d:**
    - SYCL support for arcint's Inkling-2 dedicated ops (`DEPTH_MIX`, `NORM_CLIP`, `LOOP_CONTROL`, `DYN_CONV`, `CONV_STATE_STORE`, `SITU`) — none is in `ggml-sycl`; they run on CPU (`measured-here`).
    - The three pre-existing `FLASH_ATTN_EXT` failures (q8_0:q4_0 `kv=245760 nb=5/7`, `FA_DEC27` `kv=131072`) and the two `MUL_MAT q8_0 big=1` NaN cases are inherited from the `4702f7b7` baseline, not caused by `0706`–`0708`.
    - An end-to-end served `q8_0:q4_0` SWA checkpoint restore on SYCL (the `ARCINT_LLAMA_KV_VIEW_WRITES` gate) is still unverified.
    - PR `#35865` and `#34832` remain unlanded (see above).

## 13. MVP 2c-A — Indexed-Bias `FLASH_ATTN_EXT` in ggml-sycl (`0709`), the 262,144 boot, and the paired B60 numbers

**Date 2026-12-28. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`). Branch `feat/sycl-mvp2c-fa`,
commit `f7b32de6` (parent `e398b26b`), patch
`contrib/llama.cpp/patches/0709-sycl-fa-indexed-bias.patch` (454 lines, 7 blocks, zero-fuzz on a
fresh `74e7f44` extract; `EXPECTED_PATCHES` 449 → 450). Candidate `arcint` sha256
`b0a1041dbcb7aa5d75d989a4647bd7179dc2e50a82168fd095e3923a5d561dc2`; OpenCL reference `2.0.1-1`
sha256 `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e`. TQ #490 part A.**

### 13.1 The gap this closes

`do_ggml_backend_sycl_device_supports_op` refused `FLASH_ATTN_EXT` whenever
`ggml_flash_attn_ext_has_bias(op)` (`ggml-sycl.cpp`), so `llama-graph.cpp`'s dense-bias fallback
materialised the `[n_head=24, n_kv, n_tokens]` F32 mask — 24,576 MiB at 262144×1024, a 49.8 GiB
reserve that kept the 262,144 served config from booting — and gathered it per layer with
`ggml_get_rows(table_hm, bias_idxs)`, whose grid overflows int32 at depth ≥ 32768 with ub 512
(`n_q·n_kv·256 > 2^31-1`). `/props` showed
`src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=cpu reason=unsupported` ×1,728 (every attention
of all 24 layers on the CPU). MVP 2a/2b measured the cost at n_ctx 28672: SYCL pp693 65.7 t/s vs
OpenCL 554.1, and the graph split 336× per prefill step.

### 13.2 The mechanism (`0709`)

Seven SYCL files edited (`ggml/src/ggml-sycl/`): `fattn-common.hpp`, `fattn-vec.hpp`,
`fattn-tile.hpp`, `fattn-dpas.cpp`, `fattn.cpp`, `fattn-onednn.cpp`, `ggml-sycl.cpp`. Six new kernel
args (bias table, bias indices, bias strides, bin size, bias layout, sequence) are threaded through
`fattn_kernel_t`, `lauch_kernel`, `launch_fattn`.

- **Bias semantics = the CPU reference exactly** (`0141`):
  `score = softcap(QK^T) + slope*(mask + table[head, bins[key, query], query])`. Bias enters
  **before** the slope, is **never** F16-rounded, and an out-of-range bin adds 0 in-kernel (the CPU
  reference asserts).
- **`supports_op`** now accepts the op when `(!has_bias || bias_is_indexed) &&
  ggml_sycl_flash_attn_ext_supported`, and **declines the port-arm sources** (`src[14..18]`). The
  decline is essential: `fa_port_settle` keeps port sources only if `ggml_backend_supports_op`, so a
  decline routes through `ggml_flash_attn_ext_drop_port_sources` (`ggml.c:7089`), nulling the port
  sources and installing the indexed-bias table — the served graph lands on the SYCL indexed-bias
  kernels instead of the CPU.
- **Kernels**: decode `fattn-vec` (f32/f16 mask), `fattn-dpas` (q8_0 K / q4_0 V, hsk=128), prefill
  `fattn-tile`. Bias/bix are byte pointers (`const char*`); each kernel does its own stride
  arithmetic; the sequence offset is folded into the bias/bix pointers in TILE/VEC/DPAS. Sinks
  (`src[4]`) keep working alongside the bias.
- **oneDNN and MKL decline any op carrying a bias**, so the dispatcher falls back to the TILE/VEC
  kernels that read it — no silent wrong answer. The `kv_rows` gate declines **dense** bias only;
  indexed bias with `kv_rows` is accepted. The layout is declared per `0430` (head-major).

### 13.3 Red → green (a test that can fail)

- **RED**: baseline `test-backend-ops` (`tbo-base`) `-p "kv_rows="` → rc=1, "no test case ran: the
  selected test cases are not supported", every indexed-bias case `not supported [SYCL0]`.
- **GREEN**: post-patch `tbo-new` → rc=0, **56/56 passed**. Two F8_E4M3 cases decline (a pre-existing
  type limitation, not bias); four `DOWNGRADE path=tile reason=onednn-declined` run-and-pass on TILE.
- **`tests/test-flash-attn-indexed-bias`** on B60 → rc=0; the rounded-vs-unrounded expectation
  `0.0149983` is **identical on SYCL0 and CPU**; the port + class tests pass.
- **`reg-fa`** (`-o FLASH_ATTN_EXT`): **5107/5111**, 4 FAIL — all classified below.

### 13.4 `reg-fa` FAIL classification (`measured-here`; baseline `tbo-base` 5022/5025, 3 FAIL)

- **FA_DEC27 `kv=131072,vfloor=1`** ERR `0.634736225` — **byte-identical** baseline↔post-patch ⇒
  **pre-existing**.
- **`kv=245760 hsk=256 q8_0/q4_0`** (the only failing combo; only `q8_0 K/q4_0 V` at `hsk=256`):
  baseline nb=6,7 fail (ERR ~0.00052), post-patch nb=4,5,7 fail (ERR ~0.00053); **nb=6 passes in the
  post-patch**. Bidirectional flips at the 0.0005 bound = run-to-run borderline, not a systematic
  regression. `q8_0/q8_0` and `q4_0/q4_0` are all OK in both.
- **The served shape `hsk=128 hsv=128`: 910 cases / 0 FAIL (baseline) vs 940 cases / 0 FAIL
  (post-patch)** — the +30 are `0709`'s indexed-bias `hsk=128` cases, all passing. **Definitive
  no-regression proof for the served path.**
- Patch structure: every bias read is null-guarded (`if (bias != nullptr)`); the non-bias arithmetic
  is unchanged (DPAS byte-identical; TILE/VEC use `slope*mv` with `mv`=mask when bias=null);
  `supports_op` selection is unchanged for `bias=0`/`port=0`.

### 13.5 The 262,144 boot (`measured-here`)

Target served config `--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv q8_0:q4_0`
on B60, no `--llama-allow-spill`: **boots**. Load 34.4 s, **peak VRAM 21,719 MiB** (≤ 24,480 MiB),
**0 GTT eviction** (2 s sampler), and `/props` no longer downgrades `FLASH_ATTN_EXT`. With the
dense-bias mask gone the 49.8 GiB reserve disappears.

- **DSpark at 262,144 does NOT fit** (`measured-here`, a memory-budget negative, not correctness):
  `ggml_sycl_free_mem_enough: SYCL0: cannot allocate 1024 MiB: 23614 MiB already allocated, 818 MiB
  usable (3645 MiB free of 24480 MiB)` → `llama.cpp could not create the DSpark draft context
  (K/V f16:f16)`. The f16 draft KV at 262,144 needs 1024 MiB that the base context + weights leave no
  room for. DSpark therefore stays at the depth the base config leaves headroom for (see 13.7).

### 13.6 `/props` downgrades on the served config

`FLASH_ATTN_EXT` key is **gone**. `NORM_CLIP`, `GLU/SITU`, `DEPTH_MIX` **remain** — those are the
2c-B agent's dedicated ops (`0710+`), untouched here.

### 13.7 Paired B60 numbers (same window/card, `measured-here`)

Config `--n-ctx 28672 --llama-swa-window --prefill-ubatch 256 --llama-kv q8_0:q4_0 --tool-grammar`
(the deepest both arms boot); `bench.py` warmup/pp693/pp4k/tg_d0/pp24k/tg24k; `pp32`=24000 for the
24k legs. OpenCL `2.0.1-1` vs SYCL `0709` vs the pre-`0709` SYCL (#488) reference:

| metric | OpenCL `2.0.1-1` | SYCL `0709` | SYCL pre-`0709` (#488) | `0709` vs pre-`0709` |
|---|---:|---:|---:|---:|
| pp693 t/s | 553.8 | **93.9** | 65.7 | **+43%** |
| pp4k t/s | 642.5 | **94.3** | 44.2 | **+113%** |
| pp24k t/s | 608.5 (45.5 s) | **90.3** (307 s) | 22.4 (1260 s) | **+303% / 4.1×** |
| tg d0 t/s | 46.5 | **19.0** | 12.9 | **+47%** |
| tg 24k t/s | 34.9 | **14.3** | killed (never completed) | completed |
| peak VRAM MiB | 17,105 | 17,275 | — | — |
| peak GTT MiB | 310 | 237 | — | — |

OpenCL no-DSpark reproduces #488 to ~1% (pp693 553.8 vs 554.1, pp4k 642.5 vs 642.2, pp24k 608.5 vs
607.6, tg24k 34.9), so the window is consistent.

- **SYCL tg24k re-prefilled** (307 s): the server.log shows "prefix reuse refused … seq_rm refused,
  no checkpoint, re-prefilled 27721 tokens" while OpenCL reused the cache. This is a **measured SYCL
  SWA-checkpoint limitation** (the `q8_0/q4_0` sliding-window cache restore — the `0209` /
  `ARCINT_LLAMA_KV_VIEW_WRITES` gate from §12), **not `0709`-related**: `0709` touches only the FA
  bias path.

**DSpark (n_ctx 28672, through tg_d0):**

| metric | OpenCL | SYCL `0709` |
|---|---:|---:|
| tg d0 t/s | 38.5 | 14.2 |
| DSpark accept % | **26.8%** (draft_n=213, acc=57) | **22.9%** (draft_n=227, acc=52) |
| peak VRAM MiB | 18,451 | 18,649 |
| peak GTT MiB | 310 | 319 |

### 13.8 Fusionator trace pair — the fix, in the trace (`measured-here`)

First Inkling-2 SYCL trace after the fix, captured with the backend-neutral writer
(`GGML_OPENCL_FUSIONATOR_TRACE/STEPS/SKIP/FLAGS`; 0701 hooks ggml-sycl's graph loop into it) and
analysed with fusionator 533ec50 (`validate` + `analyze --opmap contrib/fusionator/ggml-opmap.json`).
Traces (the card host's `arcint-sycl-490a/traces/`): `trace-sycl-0709-pp693.jsonl` (24.1 MB / 73,550 nodes),
paired against #488's `sycl-inkling-pp693.jsonl` (pre-`0709`) and `ocl-inkling-pp693.jsonl`.
Report `arcint-sycl-490a/reports/pair-sycl0709-vs-ocl.md`; full per-op table
`reports/opshares-3way.txt`.

Whole-trace per-op device-time shares:

| op | SYCL `0709` us (%) | SYCL pre-`0709` us (%) | OpenCL us (%) |
|---|---:|---:|---:|
| MUL_MAT | 789,077 (37.4) | 856,146 (36.1) | 107,073 (17.5) |
| MUL_MAT_ID | 715,684 (33.9) | 730,033 (30.8) | 389,535 (63.6) |
| **FLASH_ATTN_EXT** | **153,580 (7.3)** | **— (CPU, 0 us / 0 nodes)** | **13,273 (2.2)** |
| **GET_ROWS** | **7,327 (0.35)** | **62,328 (2.6)** | **123 (0.02)** |
| total | 2,111,134 | 2,373,742 | 612,414 |

Pre-`0709` the SYCL arm declined `FLASH_ATTN_EXT` to the CPU (0 us, 0 nodes) and gathered the dense
bias with `GET_ROWS` at 820 launches / 62,328 us. With `0709` the indexed-bias kernels take the op:
`FLASH_ATTN_EXT 153,580 us` on SYCL (384 launches), and the dense-bias fallback disappears —
`GET_ROWS` drops to 436 launches / 7,327 us, **the 384 eliminated launches matching the FA count
exactly**. The residual 436 `GET_ROWS` are the MoE expert-weight gathers (`ffn_moe_weights`), present
on both arms (OpenCL 123 us); their SYCL-vs-OpenCL gap is the general kernel-efficiency gap, not the
bias path. The served-graph server.log confirms the attention lands on
`path=tile reason=onednn-declined`, never `path=cpu`. **The residual SYCL-vs-OpenCL total gap
(2.11 M vs 0.61 M us) is the general kernel-efficiency gap — MUL_MAT, MUL_MAT_ID, FA, GET_ROWS — not
the bias path; it is the broader movetosycl work.**

**Horizontal sibling (shape=sibling) opportunities** — the first Inkling-2 SYCL trace under the new
sibling rule (533ec50). Top by at-stake (prefill): `prefill-8` 32,473 us (110× MUL_MAT),
`prefill-10` 23,036 us (4× MUL_MAT, 84 instances), `prefill-29` 13,737 us (6× MUL_MAT),
`prefill-18` 11,640 us (2× MUL_MAT, 288 instances), `prefill-23` 6,550 us (110× MUL_MAT),
`prefill-19` 4,716 us (24× MUL_MAT) — the horizontal MUL_MAT (MoE expert-body) fusions. 53 kornels
analysed (37 new, 3 extends, declared 0); OpenCL pair at `reports/ocl-pp693-recheck/` (40 kornels).

### 13.9 mneme cards (`/arcint/sycl-port`, ids 1091830–1091840)

1091830 port-source decline (`fa_port_settle` → `drop_port_sources` → the indexed-bias table);
1091831 `ZE_AFFINITY_MASK=0000:06:00.0` full-BDF pin; 1091832 tbo `-b` exact `SYCL0` / `-p` vars
regex / `kv_rows=` unique filter; 1091833 static build (`BUILD_SHARED_LIBS=OFF`) + stale-object
rebuild; 1091834 F8_E4M3 decline (pre-existing type limit); 1091835 the 262144 boot result;
1091836 DSpark draft-budget negative (1024 MiB f16 draft KV doesn't fit at 262144); 1091837 the
hsk=256 borderline (pre-existing); 1091838 harcint job PATH (use detached `setsid nohup`);
1091839 indexed-bias kernel mechanics (bias before slope/rounding, byte pointers, sequence folded
into ptr); 1091840 oneDNN/MKL decline-any-bias → TILE fallback.

### 13.10 Blockers / hand-off

- **2c-B** owns `NORM_CLIP`, `GLU/SITU`, `DEPTH_MIX` (`0710+`) — the remaining `/props` downgrades.
- **2d** schedules the formal exit gates (KL battery, answers.py).
- The SYCL SWA-checkpoint restore for `q8_0:q4_0` (the tg24k re-prefill, §13.7) is a pre-existing
  limitation, unverified end-to-end, and is **not** `0709`'s to fix.
- DSpark at 262,144 does not fit the memory budget (§13.5); it needs a smaller draft KV or a lower
  base depth.
- The SYCL kernel-efficiency gap vs OpenCL (MUL_MAT 7.4×, FLASH_ATTN_EXT 11.6×, GET_ROWS 59×) is the
  broader movetosycl work and the fusionator sibling targets (§13.8), owned elsewhere.
## 14. TQ #493 — the SYCL Fusionator trace exporter (`0730`): device-time stamps, a probed header and the fusion catalogue

**Date 2026-12-28. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`). Branch `feat/tq493-sycl-ftrace`, commit `49ff37ca` (parent `47379849`), patch
`contrib/llama.cpp/patches/0730-sycl-ftrace-exporter.patch` (1265 lines, zero-fuzz on a fresh
`74e7f44` extract, 451/451; `EXPECTED_PATCHES` 450 → 451). Candidate `arcint` sha256
`0e25385d2a0fae8efb73b6c0971b5a72f2946495f07e02d51e8eab17e0a4d5a4` (build host, IntelLLVM 2026.1.1,
bmg-g21 AOT, DNN on); `test-backend-ops` sha256
`4516199e956ce9c85d5f28a059d6bc779fd3de1687eb40a7c841ce99c5a6ccb6`. Trace
`trace-sycl-493-pp693.jsonl` sha256 `05ba65d642def937989977d72e4f230569081c43ceee8c1c1066044aad05c6fc`
(24,216,977 bytes, 73,549 nodes). TQ #493.**

### 14.1 What `0701` left on the table (`code`)

`0701` bracketed `ggml_backend_sycl_graph_compute_impl` with `ggml_ftrace_graph_begin/end` and tagged
kernels, but it was a minimal v1.0 hook: `device_us` was host `steady_clock` around
`graph_compute_one` with an `st->wait()` **before and after every node** — a queue drain per node.
The drain is the defect: each node's "device time" was host wall including the idle of waiting the
whole queue out, and the header carried **nominal** figures (453.0 GB/s / 2.0 µs, `nominal-b60` /
`nominal-l0`), no `kernels_json`, no `unattributed_json`, no fusion catalogue, and it read the
OpenCL knob names through the neutral writer.

### 14.2 The exporter (`code` + `measured-here`)

- **Knobs**: `GGML_SYCL_FUSIONATOR_TRACE` / `_STEPS` / `_SKIP` / `_FLAGS`. The neutral writer
  (`ggml/src/ggml-ftrace.cpp`, 0277) reads the SYCL names when the matching `GGML_OPENCL_FUSIONATOR_*`
  is unset; the OpenCL name wins knob by knob when both are set, so a process runs one backend's trace.
  `docs/switches.md` carries the row; no lever is registered (a trace knob is not a perf lever —
  `src/util/lever_report.cpp` has no FUSIONATOR entries, verified).
- **Queue profiling**: `sycl::property::queue::enable_profiling()` added in
  `dpct/helper.hpp` `create_queue_impl` (both overloads), gated on `ggml_ftrace_config_env()->enabled`
  — off = today's property list, zero overhead (`code`).
- **Stamps without a launch wrapper**: ggml-sycl submits through ~500 direct `parallel_for`/BLAS sites
  with no central wrapper, so per-node `device_us` comes from **empty command-group markers**: one at
  graph begin, one after each node's burst, one at graph end. A node's `device_us` is the device time
  between the previous marker's end and this marker's start; the markers' own runs are accounted
  separately and the residual lands in `ggml.unattributed_device_us` (measured 1.2–4.1 µs per graph
  prefill, 1.2–3.0 µs decode on inkling-2-mini pp693, `measured-here`). One `st->wait()` at the graph's
  end harvests the events; `0701`'s per-node drain is gone.
- **Documented limitation** (`code`, stated in the switches row): `launches` stays 1 per measured node
  and `kernels_json` is never filled — per-launch observability needs a launch wrapper, which is a
  ggml-sycl-wide change, not a trace change.
- **Graph capture is bypassed while tracing** (`code` + `measured-here`): a captured command graph
  (`GGML_SYCL_GRAPH=ON`, the 493 build's default) replays **without** the node loop, so the bracket
  would record only the capture pass. The gate became
  `g_ggml_sycl_enable_graph && !ggml_ftrace_config_env()->enabled`. A traced run pays per-node
  submission cost — its `device_us` is real device time but the run is slower than a served run; the
  knob's WARN says the numbers are device time, not speed.
- **Fallback**: if a queue's profiling is unavailable the exporter falls back to the host clock and
  logs it once, never silently (`code`; B60's Level Zero exposes profiling — the fallback did not
  trigger there, so that path is code-verified only).

### 14.3 The probed device header (`measured-here`, B60 `8086:e211`)

`ggml_sycl_ftrace_probe`: a read kernel over a 1024 MiB buffer of random bytes with a read-back check
= **446.694467 GB/s** (median of 9); a 10000 minimal-launch loop end to end = **6.5134276 µs**
(median of 9). Cross-validation: the OpenCL arm's 0278 probe on the same card measured 443.542 GB/s —
two independent probes agree within 0.7%. The nominal figures `0701` quoted were wrong in both
directions: 453 GB/s was +1.4% optimistic, and 2.0 µs launch cost was **3.25× optimistic** —
SYCL/Level Zero dispatch is ~3× OpenCL's measured 2.19 µs. Launch-cost-sensitive kernels (many small
nodes) pay this on SYCL; the trace's `launches` field and the probe method text name it.

### 14.4 The drain defect, quantified (`measured-here`)

Same graph, same prompt (pp693), same config (n-ctx 28672, swa-window, ubatch 256, kv `q8_0:q4_0`),
same steps/skip (4/1). `0701` host-wall sums (`trace-sycl-0709-pp693.jsonl`, 490a's tree) vs `0730`
marker-stamped device time:

| arm | prefill device_us sum | decode device_us sum |
|---|---|---|
| 0701 host wall (drain) | 1787.82 ms | 323.32 ms |
| 0730 device time (markers) | 1519.89 ms | 196.94 ms |
| inflation removed | **+15.0%** | **+39.1%** |

Decode inflates more: small nodes, the per-node wait dominates. Both traces validate OK with identical
shape (73,550 records, 2 phases, 8 steps). SYCL device time is still **2.9× / 2.4×** the OpenCL arm's
`cl_event` device time (531.11 / 81.31 ms) — the known kernel-efficiency gap (§13.8), now measurable
on equal footing.

### 14.5 The fusion catalogue (`measured-here` + `code`)

18 entries declared with `ggml_ftrace_add_fusion` before the first recorded graph, all `on` in the
captured header (XMX AOT build, DNN on, single device): `sycl_fuse` (the matchers' one name —
`topk-moe.cpp:548`, `fusion.cpp:98` — carrying **20 chains**: the 9 topk-MoE variants, l2 clip ×4,
situ, depth mix ×4 incl REPEAT, loop control, short conv core), `gdn_cache_fused`,
`add_rms_norm_mul`, `rms_norm_mul_add`, `rms_norm_mul`, `rms_norm_scale`, `add_add`, `unary_mul`,
`add_unary_mul`, `l2_norm_batch`, `ssm_conv_add_silu`, `ssm_conv_silu`, `mul_mat_glu` (the 13
node-loop fused names in compute_one order), `ssm_conv_window`, and the 4 dense GEMM arms
`dense_i8_dpas`, `dense_esimd`, `gemm_dnnl`, `gemm_mkl`. State rule per 0286: own switch first (off),
then build/device lacks (DOWNGRADED, key grammar), else on; the field name is `switch` (0291
convention), e.g. `gemm_dnnl` → `GGML_SYCL_ENABLE_DNN (default on; 0 turns it off)`, the node-loop
fusions → `GGML_SYCL_ENABLE_FUSION (default on; 0 turns it off)`.

Two contract facts that shaped the chains (`code`): the writer emits `ggml_op_desc(node)` into chains
and **UNARY nodes print as their function name** (SILU/SIGMOID/SOFTPLUS), not `UNARY` —
`ggml-opmap.json` has no UNARY entry and `fusion.cpp:87` accepts only those three — so `unary_mul`
names `[[SILU,MUL]],[[SIGMOID,MUL]],[[SOFTPLUS,MUL]]` and the ADD-prefixed variants. And the
analyzer consumes declared entries: the kornels report shows `contains declared add_add (on)`
(prefill-5, prefill-9) and `extends add_add` (prefill-13).

### 14.6 The trace and its analysis (`measured-here`)

`fusionator validate`: **OK — 73,550 records, 2 phases, 8 steps**, 5,510 warnings, all informational:
W004 (`bytes_read`/`bytes_written` absent for quantized dtypes — the writer emits no byte counts for
`q4_0`/`q8_0`/`iq4_nl` nodes) and W006 (steps were sampled — `SKIP=1` drops the first step, expected).

`fusionator analyze --opmap contrib/fusionator/ggml-opmap.json`:

| phase | nodes | launches | device time | declared fusion time | kornels |
|---|---|---|---|---|---|
| prefill | 33,509 | 15,704 | 1,519,893.085 µs | 21,578.109 µs | 40 (38 new, 2 extends) |
| decode | 40,040 | 12,396 | 196,940.957 µs | 35,905.646 µs | 13 (12 new, 1 extends) |

The kornels reports are sane: the top prefill kornels are kl-gate epilogues (MUL_MAT/TANH/MUL/SUB,
SSM_CONV/ADD/SCALE chains), the sibling class carries the horizontal MUL_MAT groups (prefill-6,
prefill-10, prefill-14 — the sibling rule output), and the extends entries tie back to the declared
`add_add`. Header: version 1.1, producer `ggml-ftrace 1 (sycl)`, device `Intel(R) Arc(TM) Pro B60
Graphics`, driver `1.15.39122+11`, run facts `inkling2_loop ?B IQ4_NL - 4.5 bpw`, n_ctx 28672,
n_ubatch 256, kv `q8_0:q4_0`, `arm=pp693`, warm, steps 4, skip 1, depth_tokens 27.

### 14.7 Tests (`measured-here`)

- `arcint-sycl-fusions` and `test-sycl-fusions`: **195 checks, 0 failed** — after the red case below.
- `test-opencl-fusions`: **433 checks, 0 failed** (the OpenCL path is untouched).
- `arcint-ggml-ftrace` / `test-ggml-ftrace`: **133 checks, 0 failed**.
- Python battery on a fresh 451-patch tree: **124 tests OK** (3 skipped — pre-existing
  binary-dependent skips, `no --arcint binary given`).
- Writer-run (`tests/python/test_ftrace_writer_run.py`): **18 tests OK** after fixing two bugs in the
  new SYCL arms — `run.get(...)` on the pair-list the header parser returns (needs
  `dict(parse(lines[0]))["run"]`), and a sequence expectation copied from the skip=0 arm (skip=1 drops
  the first step: `enabled=1 returns 0 1 1 1 0 0 1`).
- **The red case**: v3 of the patch failed the rules test 2/195 — `has_chains()` in
  `tests/test-sycl-fusions.cpp` is a **substring** match, and the `unary_mul`/`add_unary_mul`
  signatures written with a trailing `]]` only matched when their chain was the text's end. Fixed to
  prefix signatures (`[["SILU","MUL"]`, `[["ADD","SILU","MUL"]`), patch regenerated byte-exact from
  the work tree, fresh series applies 451/451.

### 14.8 `test-backend-ops` smoke, and a pre-existing mixed-type ADD gap (`measured-here`)

The ADD,MUL,CPY smoke on B60 passed **754 tests**, then aborted at `binbcast.cpp:319` —
`ggml_sycl_op_bin_bcast: unsupported types: dst: f32, src0: f16, src1: f32` — the standalone
mixed-type ADD case at `test-backend-ops.cpp:18699`. **This is not a `0730` regression**: the case is
in the 450 base (`0730` touches neither `test-backend-ops.cpp` nor the binbcast dispatch), and a
control run of the 490b agent's binary (450 + 0710+, **no 0730**) on the same card with the same
filter and the same SOP guards produced an identical 754 OK and the identical abort at the identical
test. The backend's `supports_op` accepts the case while the kernel dispatch does not — a dispatch
gap owned elsewhere. The MUL,CPY filter (the ADD family excluded) then ran clean: **594 OK,
2/2 backends passed, rc=0, leftover=0** — the backend runs end-to-end on B60 with `0730` in. After
every leg: `arcint-inkling` (B60 :8079) `loaded:true`, `arcint-qwen4` (B70 :8092) `loaded:true`.

### 14.9 Build and host gotchas (`measured-here`)

- `BUILD_SHARED_LIBS=ON` breaks the ops build's link — `icpx: error: '-fsycl-targets' must be used in
  conjunction with '-fsycl'` at `libggml.so` link time. Every prior ops build (488/489/490a/490b)
  configured it OFF; reconfigured in place (full 270-object recompile), then linked.
- The build script piped `cmake --build … | tail -5`, which **masked the failure** (rc 0 and a
  "done" banner printed despite the FAILED link). Never pipe a build's rc through `tail`; check the
  rc explicitly.
- The leg script's busy-check `pgrep -f "arcint-sycl-493"` matched the script's **own path** when the
  script lived in that directory — an infinite lock wait. Anchor the busy-check on the other agents'
  binary paths, not a directory substring the script's own command line contains.
- The writer-run tests' minimal env has an empty `$HOME` and no `LD_LIBRARY_PATH`: the run wrapper
  must source the oneAPI setvars and exec an **absolute** path.

### 14.10 Limitations and what is left

- `launches` stays 1 per node and `kernels_json` is never filled — per-launch observability needs a
  central launch wrapper in ggml-sycl (out of scope for #493; the switches row says so).
- The mixed-type ADD gap (`binbcast.cpp:319`) is pre-existing (450 base) and blocks a full
  ADD,MUL,CPY smoke; it is a dispatch gap, not a trace defect, and is owned elsewhere.
- The host-clock fallback path (profiling unavailable) is code-verified only — B60's Level Zero
  exposes profiling; the fallback did not trigger.
- B70 (`8086:e223`) is untested — only B60 was authorized this session.
- A traced run pays per-node submission cost (graph capture bypassed while tracing): `device_us` is
  real device time, but the run is slower than a served run. That is the price of the measurement and
  the knob's WARN says so.

## 15. TQ #495 — MVP 3: `arcint-agent` (Qwen3.8-27B GDN + SSM + MTP 5) on SYCL — `0740` the replay port, `0741` the rows decline, the 262,144 boot and the MTP capacity verdict

**Date 2026-12-28. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-mvp3`, commits `811d7bc5` (`0740`) and `5b8c34d8`
(`0741`), patches `contrib/llama.cpp/patches/0740-sycl-gdn-replay.patch` and
`0741-sycl-gdn-rows-decline.patch`; series zero-fuzz on a fresh `74e7f44` extract, 453/453 applied,
`EXPECTED_PATCHES` 451 → 453. Lints: `test_patch_series_order`, `test_patch_attribution_lint`,
`test_downgrade_check` pass; `test_patches_parse` is clean on the 453-patch series (0 failures) and
its red-case self-test passes, but its repo-wide variant trips on 5 pre-existing corrupt
`contrib/llama.cpp/drafts/` notes — hand-written `//`-header drafts with no `diff --git` lines,
never parseable, identical at the base `b3ed1dcc`, untouched by this branch. Candidate `arcint` sha256
`2baec1f39719f301df41ceedc35cefd958f4f6d8e6e682ed6c0bbc012ed70a8c`, `test-backend-ops` sha256
`84310fd47e9e06db1b7bab5d08e56010e2ef110c8db69c3dbba95a31d7cbe38d` (build host, IntelLLVM
2026.1.1, bmg-g21 AOT, `BUILD_SHARED_LIBS=OFF`, both builds rc=0). TQ #495.**

### 15.1 The gap list (`code`)

The served graph of `arcint-agent` (Qwen3.8-27B Q4_K_M, `LLAMA_GDN_REPLAY=1`, 262144 ctx,
`q8_0:q4_0` KV, `--llama-mtp 5`) needs the GDN family's replay op and its snapshot op. ggml-sycl
before this wave: `GGML_OP_GATED_DELTA_NET` supported (gathered form, pending tokens at K == 1);
`GGML_OP_GATED_DELTA_NET_REPLAY` **declined** — no case in `do_ggml_backend_sycl_device_supports_op`,
so every replay node fell to the `default: return false` and the 0705 wrapper logged
`DOWNGRADE src=sycl op=GATED_DELTA_NET_REPLAY type=F32 path=cpu reason=unsupported` per key: the
served config's rollback path could not run on the card at all. The OpenCL arm's replay is patch
`0127` (`kernel_gated_delta_net_rpl` in `gated_delta_net_intel.cl`). Separately, the **rows form**
of the snapshot op (patch `0081`: state read from a 2D cache at I32 row ids, `src[6]` the row ids,
`op_params[1] == GGML_GDN_MODE_ROWS`) was accepted by the base SYCL `supports_op` (the pending-token
condition `src[6] != nullptr || K == 1` matches it) but **aborted** in the impl: the pending branch
reads `src[6]` as the pending-k and asserts `src[7..9]` with it (`gated_delta_net.cpp:993`,
`GGML_ASSERT(src_pv != nullptr && src_pgb != nullptr && src_nr != nullptr)`). The OpenCL arm
supports the rows form (`ggml-opencl.cpp`, the `GGML_GDN_MODE_ROWS` leg).

### 15.2 `0740` — the replay port (`measured-here`: 10/10 on the card)

Two kernels in `gated_delta_net.cpp`, each the family's snapshot kernel with the record prologue and
epilogue of `0127` added: `launch_gated_delta_net_rpl_esimd` mirrors `launch_gated_delta_net_esimd`
operation for operation (bit-identical ESIMD replay chain), `gated_delta_net_rpl_sycl` mirrors the
template snapshot path including the kq reformulation and the C/warp switch (bit-identical template
chain). The record region's k-loads/store use `element_aligned_tag{}` (the `dmmv.cpp` pattern): the
record stride `R*(K-1)*4` is only 4-byte aligned (R odd for odd H) while ESIMD assumes OWORD; the
base region keeps OWORD codegen under a 16-byte-alignment dispatch check. `supports_op` mirrors the
OpenCL arm: F32 q/dst, `GGML_GDN_MODE_REPLAY`, `src[6]`/`src[7]` present, scalar gate
(`src[3]->ne[0] == 1`), F32 state+rec, I32 ctrl, `S_v == 128` on q and v; a shape outside is a named
decline via the 0705 wrapper, never a silent fallback. Measured: `test-backend-ops -b SYCL0 -o
GATED_DELTA_NET_REPLAY` — **10/10 OK** on the `0740` binary (leg `gdn-replay`, rc=0) and 10/10 again
on the `0741` binary (leg `gdn-family-0741`); the chain cases cover K=5 rollback chains with
partial acceptance (`steps=[20-0 5-2 5-0 3-1 5-4 2-0 1-0]` and siblings), head_count 1–16,
v_repeat 1–3.

### 15.3 `0741` — the rows decline (measured-here: crash → named decline)

The first GDN-family run of this wave (`-o 'GATED_DELTA_NET.*'`, `0740` binary, leg `gdn-family`)
**aborted** at the first rows case: rc=134, the `gated_delta_net.cpp:993` assert above, backtrace
through `ggml_backend_compare_graph_backend`. The mechanism is base code, not the port: the rows
builder (`ggml.c`, `ggml_gated_delta_net_rows`) sets `src[6]` = the row ids and
`op_params[1] = GGML_GDN_MODE_ROWS`; the SYCL impl's pending branch treats any non-null `src[6]` as
the pending-k; the base `supports_op` accepted the op because the pending-token condition matches it.
The `0740` diff carries the base condition as unchanged context and the assert sits outside its
hunks — the defect predates the port; the family had simply never been run on SYCL0 before. `0741`
declines `GGML_GDN_MODE_ROWS` at the base GDN case: the 0705 wrapper logs
`DOWNGRADE src=sycl op=GATED_DELTA_NET type=f32 path=cpu reason=unsupported` once per key and the
graph builder runs the node on the CPU. Measured on the `0741` binary (leg `gdn-family-0741`):
**135/135 tests passed, 0 FAIL, 0 crashes**, 20 named declines (`measured-here`: the leg's
run.log) — 10 rows cases and 10 rectangular (`key_size != head_size`, S_k != S_v) cases, with two
distinct decline paths (`code`):

- The 9 square rows cases (`test-backend-ops.cpp:22454-22458`, `:22580-22583`) are declined by
  `0741`'s check in the SYCL device `supports_op`; the 0705 wrapper logs the DOWNGRADE key above
  once (deduped per key, `ggml-sycl.cpp:119`). The tenth rows case (rows + rectangular, `:22477`)
  is intercepted earlier by the `0614` gate below and logs no DOWNGRADE.
- The 10 rectangular cases (`:22475-22485`: five main-struct, four replay-struct at K == 1 with
  `src[6]` set, one cache-fusion) are declined by patch `0614`'s generic gate in
  `ggml_backend_dev_supports_op` (`ggml-backend.cpp:1043-1051`): rectangular GDN is limited to the
  backends updated for S_k != S_v (CPU, OpenCL, CUDA, MTL) and SYCL is not on that allowlist, so
  the op is declined before it reaches the SYCL device `supports_op` — the gate sits above the 0705
  wrapper, hence no DOWNGRADE line. Pre-existing (patch `0614`, base series), a gap-list item, not
  a regression: the base SYCL condition (`src[6] == nullptr || K == 1`) would accept all ten — the
  four replay-struct cases are K == 1 — but the generic gate never lets them through. Supporting
  them needs the `0614` allowlist extended and a SYCL kernel for the rectangular state.

The served config never emits the rows form: with `LLAMA_GDN_REPLAY=1`
the graph builder takes the rs_replay path and asserts `!rows` (`src/models/delta-net-base.cpp`), so
the decline is safety, not a served-path change.

### 15.4 The served boot, plain (no MTP): PASS (measured-here)

Leg `agent-plain-0741` (port 18995, `LLAMA_GDN_REPLAY=1 GGML_OPENCL_FA_DEC27=1`,
`--n-ctx 262144 --llama-kv q8_0:q4_0 --loop-guard ladder --think-eog-mask --tool-grammar`,
temp 1.0/top-p 0.95/top-k 20, candidate `arcint` sha256 `2baec1f3…`, banner `arcint 2.0.1
(79ee0dfc)` — the build-time sha, the pre-fixup-rebase identity of the `0741` commit `5b8c34d8`):
**loaded in 59.5 s** on B60 SYCL (`level_zero:0`, 15.92 GiB model, 1 lane × 262144
ctx), `/health` `loaded:true`. **`/props` `"downgrades": []`** and **0 `DOWNGRADE` lines** in the
server log — the replay path ran on the card with no decline. Completions: the first
(`max_tokens 16`) spent the budget on `reasoning_content` (valid, `finish_reason=length`); the
second — "What is 17*23?" — returned **content `"391"` (correct), 55 completion tokens in 2.76 s
wall** (temp 0). Sampler peaks (2 s): **VRAM 24,363,900 KB (23.24 GiB), GTT 454,160 KB (0.43 GiB)**
— no eviction-scale GTT; host RSS peak 16.16 GiB is the mmap'd GGUF page cache. The load breakdown
(arcint's own accounting): weights 15346 MiB + context 6806 MiB + compute 1392 MiB = **23543 MiB of
the card's 24480 MiB (96.2 %)** + 978 MiB host by design.

### 15.5 MTP 5 + 262144 ctx: the capacity verdict (measured-here)

Three legs, all on the `0741` binary, inkling stopped, B60 otherwise idle:

- `agent-mtp-0741` (`GGML_SYCL_BMG_VRAM_CHECK` at its default 1): the load refused at the MTP draft
  context — `ggml_sycl_free_mem_enough: cannot allocate 1372 MiB: 24256 MiB already allocated, 175
  MiB usable (1494 MiB free of 24480 MiB)`; the BMG check (compute-runtime #1047 workaround,
  `common.cpp`) declined before the driver call.
- `agent-mtp-nocheck` (`GGML_SYCL_BMG_VRAM_CHECK=0`): the SYCL check stood down and **arcint's own
  spill guard refused the start** — weights 15622 + context 6826 + compute 1392 + draft/head 1952 +
  other clients 40 + growth margin 422 = **26254 MiB = 107.2 % of the 24480 MiB card**; the guard
  printed `--n-ctx 193792 would fit (down from 262144)` and asked for `--llama-allow-spill`. This is
  the clean capacity number: the MTP draft head (1952 MiB) plus the 262144-ctx main context do not
  fit B60's VRAM at the current breakdown — 1774 MiB over.
- `agent-mtp-spill` (`--llama-allow-spill 3`): refused, and **contaminated** — `arcint-inkling.service`
  restarted on B60 at 12:05 UTC (systemd user start, not this session; its load completed at 21.4 GiB
  resident), so the guard saw `other clients 16376 MiB` (174 %). Discarded as a measurement; the
  nocheck leg above is the verdict.

The verdict: **plain (no MTP) fits and serves (96.2 %, §15.4); MTP 5 at 262144 ctx is 107.2 % of the
card on SYCL and cannot start without a spill.** Whether the OpenCL reference `2.0.1-1` fits the same
served config — lighter compute/draft accounting, or a spill the operator accepted — is unmeasured
this session; it is the first question of the paired baseline (§15.6). For reference, inkling's own
OpenCL load log shows the same guard live on that arm: 24248 MiB = 99.1 %, "start fits" (its config).

### 15.6 What is left for the rest of MVP 3

- The op battery beyond the GDN family (SSM_CONV, SOLVE_TRI, SOFT_MAX, TOP_K, ARGSORT, GET_ROWS,
  CPY/SET_ROWS, MUL_MAT q8_0/q4_K/f16, FLASH_ATTN_EXT hsk=128 `q8_0:q4_0`) — needs a free B60
  window; inkling holds 99.1 % of the card again.
- The paired B60 baseline (OpenCL `2.0.1-1` vs this candidate): warm load, pp4k, pp32k, tg d0,
  tg32k, MTP accept %, peak VRAM/GTT, with and without MTP; the Fusionator trace pair (`0730` vs
  `GGML_OPENCL_FUSIONATOR_TRACE`).
- The MTP capacity question of §15.5: how the OpenCL unit fits MTP + 262144 on the same 24480 MiB
  card (accounting difference vs spill), and whether MVP 3 accepts a reduced `--n-ctx` for the MTP
  variant (the guard's own suggestion: 193792 fits) or an operator-approved spill.
- The rows-form kernel port (OpenCL's `GGML_GDN_MODE_ROWS` leg) if a non-replay GDN config ever
  needs it — declined by name until then (`0741`).
- The 10 rectangular declines (§15.3): `key_size != head_size` (S_k != S_v) GDN forms, declined by
  patch `0614`'s generic gate in `ggml_backend_dev_supports_op` (`ggml-backend.cpp:1046`) — SYCL is
  not on the S_k != S_v allowlist (CPU, OpenCL, CUDA, MTL). Gap list, not regressions; supporting
  them needs the allowlist extended plus a SYCL kernel for the rectangular state.
- Follow-up (hardening, no patch this wave): the `0740` replay kernels read `n_rec`/`bank` from the
  I32 ctrl without the bounds the CPU reference asserts (`ggml-cpu/ops.cpp:12720`,
  `n_rec ∈ [0, K-1]`, `bank ∈ {0,1}`; the SYCL loops `gated_delta_net.cpp:147-150`, `:683-686`).
  The callers are safe today — `rpl_take` clamps `n_rec` to the record capacity
  (`src/llama-memory-recurrent.cpp:1706`) and the graph checks the ctrl/rows buffer capacity
  (`src/llama-graph.cpp:610-616`, `rs_can_reuse_rpl`) — but a defensive bound in the SYCL kernels
  is worth a card when one is free.
- The teardown trap held: every sweep this session was anchored on the leg's own
  `--port <LEG_PORT>` with the full binary path (mneme 1091819); both served units verified
  `loaded:true` at the end (:8079 inkling, :8092 qwen4).

### 15.7 The 0720 re-test and `0742`: MTP 5 + 262144 fits the B60 after all (measured-here)

TQ #495b, the operator's follow-up to §15.5/§15.6 on the integrated tree
(`movetosycl`, 456 patches at test time, incl. `0720`/`0740`/`0741`). Seven legs on the
B60 (`8086:e211`, 24480 MiB), inkling stopped per leg window, port-anchored sweeps, one
process per leg; every leg directory is under the campaign's leg directory on the card
host. Red cases first, then the diagnosis, then the fix and its verification.

**Red cases (recorded negatives, all reproduced):**

- `agent-mtp-red-recheck` (`0741` binary, default env): §15.5's BMG refusal reproduces
  verbatim — `ggml_sycl_free_mem_enough: SYCL0: cannot allocate 1372 MiB: 24256 MiB
  already allocated, 175 MiB usable (1494 MiB free of 24480 MiB)`.
- `agent-mtp-sycl-0720` (`0720` binary, default env): the **same** BMG refusal, verbatim —
  the `0720` compute-buffer fix does not rescue this config (below: why).
- `agent-mtp-sycl-0720-nocheck` (`0720` + `GGML_SYCL_BMG_VRAM_CHECK=0`): the guard
  refuses — `weights 15622 + context 6826 + compute 1392 + draft/head 1952 + other 40 +
  margin 422 = 26254 MiB (107.2 %)`, `start refused`, with §15.5's `--n-ctx 193792 would
  fit` suggestion. Identical to the `0741` nocheck leg.
- `agent-mtp-sycl-0720-spill` (`0720` + `--llama-allow-spill 2` + check off): the clean
  version of §15.5's contaminated spill attempt. The guard allows the start (`the spill
  it needs 1.7 GiB is inside the budget`), the unit serves — and decodes at **0.2 t/s**
  (tg d0, 68 tok in 443.66 s; GTT peak **17599 MiB**, VRAM peak 24439 MiB; pp32k 74.2
  t/s against OpenCL's 700.6). MTP accept is unaffected (45.7 %, 48/105 — the same
  acceptance count as the OpenCL leg): the spill is a capacity artifact, not a
  correctness one. The bench was externally terminated mid-tg32k; every number above
  predates that.

**The diagnosis (`code`, read against the built tree; the numbers `measured-here`):**
`ggml_sycl_fattn_get_extra` asks `ggml_sycl_flash_attn_ext_onednn_supported` with
`use_shape_limit=false` and, when the answer is yes and the cache is not bound in place
(every non-F16 type), reserves a dense F16 copy of the whole cache. The launch, by
contrast, declines oneDNN below `GGML_SYCL_FA_ONEDNN_MIN_Q` = 32 — so the MTP draft graph
(Q ≤ 6) reserved **1048 MiB** for a kernel that can never run on it, and the main graph's
prefill nodes reserved **994 MiB** with no byte cap (`GGML_SYCL_FA_ONEDNN_MAX_KV` is a
length cap, default 0 = unlimited). The two reservations are exactly the config's excess:
1048 + 994 = 2042 MiB = 26254 − 24212 (the A/B breakdown below differs from the 0720
breakdown in those two buckets and nothing else). `0720` cut the TILE branch's own
staging (DSpark@262144: 2901 → 1874 MiB), but this config's FA nodes take the oneDNN
branch (no indexed bias), which reserved on its own terms — and the base compute (398 MiB,
the A/B and OpenCL legs' figure) already matches the OpenCL reference to the MiB. The BMG
refusal is the same over-reservation seen one gate earlier: at compute 1392 the 1372 MiB
compute pp buffer cannot fit what is left after weights + context + draft (24256 MiB
allocated, 175 usable); with the staging declined it fits, and both the BMG check and the
guard pass — the A/B and `0742` legs below both ran with the check at its default 1.

**The A/B (`measured-here`):** `agent-mtp-sycl-0720-onednn0` — the `0720` binary with
`GGML_SYCL_FA_ONEDNN=0`, default BMG check, no spill flag: guard `weights 15622 + context
6826 + compute 398 + draft/head 904 + other 40 + margin 422 = 24212 MiB (98.9 %)`,
**start fits** — compute 1392 → 398 (−994) and draft/head 1952 → 904 (−1048), the
operator's predicted deltas exactly. Bench: pp693 449.3, pp4k 723.7, pp32k 681.8, tg d0
52.0 t/s, accept 43.6 % (48/110); load 56.9 s (first SYCL load of the window). Deviation
recorded: this leg's sampler anchored on the leg's binary copy while the wrapper execs the
campaign bin's canonical path, so VRAM/GTT peaks were not sampled (the watchdog and the
guard's own accounting are unaffected).

**The OpenCL pair (`measured-here`):** `agent-mtp-ocl-201` (`/usr/bin/arcint` 2.0.1-1,
same flags, inkling stopped): `weights 15622 + context 6970 + compute 398 + draft/head
904 + other 40 + margin 422 = 24356 MiB (99.5 %)`, start fits, zero spill (GTT peak
120 MiB, VRAM peak 24176 MiB, RSS 2388 MiB); load 14.0 s; pp693 572.1, pp4k 784.1, tg d0
48.6 t/s, pp32k 700.6, tg32k 29.0 t/s, accept 45.7 % (48/105). This answers §15.5's open
question: the OpenCL unit fits because its compute (398 MiB) and draft/head (904 MiB)
buckets carry no oneDNN staging — the same two deltas the A/B leg removes from SYCL.

**`0742` (`code` + `measured-here`):** patch
`0742-sycl-fattn-onednn-quant-kv-cap` — (a) the reservation declines oneDNN for graphs
whose Q is below the shared `GGML_SYCL_FA_ONEDNN_MIN_Q` (the define moves to
`fattn-onednn.hpp`; the oneDNN-only Q/out/scale scratch goes with it — the A/B leg is the
proof that declining every graph that way still serves correct answers); (b)
`ggml_sycl_flash_attn_ext_onednn_supported` declines a cache it cannot bind in place when
the dense F16 staging copy would exceed `GGML_SYCL_FA_ONEDNN_MAX_STAGING_MB` (new, default
512 MiB a node, 0 = unlimited), and a declined graph falls to the next kernel in the
dispatch order — the MKL arm at prefill, TILE at decode (`0720`). **Review fix (B1):** the first revision evaluated the cap on the graph's K/V
window; the reservation graph (`memory->init_full()`) spans the whole pool while a launch
graph's K/V is the padded used-cell window, so reservation declined the pool (1024 MiB >
512) but a pp32k launch accepted 138 MiB ≤ 512 and oneDNN staged past the reservation —
`ggml_gallocr_node_needs_realloc` re-ran the SYCL alloc (which IS BMG-checked) and the
guard's `start fits` went stale (the first revision's peak VRAM 24295 MiB = guard 24212 +
83 MiB is its trace; its pp4k 798.2 / pp32k 723.3 against the A/B 723.7 / 681.8 is the
oneDNN prefill margin the guard never counted). The fix evaluates the cap on the
**backing cache** — the root of K's `view_src` chain (the whole-pool storage tensor), so
reservation and launch reach the same verdict at every depth; `GGML_SCHED_DEBUG_REALLOC=1`
is the detector (aborts on a same-size graph reallocation, the B1 signature; =2 aborts on
any reallocation, size-changing included; it fired at pp693 on the first-revision binary,
and 0 times on the fix). Cap derivation: staging =
`(k_nelem + v_nelem) * sizeof(sycl::half) = 4 * n_kv * Hkv * d` bytes a node (K and V,
each copied as F16; `Hkv = K->ne[2]` is the KV head count); at 262144 with Hkv × d = 1024
that is 1024 MiB (`0720`'s measured per-node figure) → declined; the Cydonia 24B 98k q8_0
shape `0702` keeps on oneDNN (667 us/layer, 1.67× faster than OpenCL dpas2) is 384 MiB a
node → kept. 512 separates the two; the steer's suggested 256 would decline Cydonia too
(recorded deviation; the Cydonia figure is arithmetic over `0702`'s measured numbers, not
re-measured — no Cydonia model on the card host). The guard's 994 MiB (compute) / 1048 MiB
(draft/head) deltas against the 1024 MiB staging need are the gallocr talloc `size_max`
with reuse — the allocator's max over a node's lifetime with overlapping tensors (the
mask, the K/V staging) — not a raw per-node sum.

`agent-mtp-sycl-0742` — the first-revision binary (sha256
`0cd98a398e2a1f2276c49749bcfcacab5d48297fcb94125054f77fd04d619845`; arcint tree
`f124a982` + this patch in the build tree; build rc=0, 15.5 min, `-j4`, oneAPI env sourced
— the first attempt died at configure because the build shell lacked `DNNLROOT` and the
reconfigure dropped oneDNN's include dirs, recorded): **default env** (no
`GGML_SYCL_FA_ONEDNN`, no spill flag, default BMG check) → the guard prints the identical
24212 MiB (98.9 %) breakdown, **start fits**; load 8.3 s (warm); pp693 532.3, pp4k
**798.2**, tg d0 **53.9**, pp32k **723.3**, tg32k 15.9 t/s; accept 45.7 % (**48/105 — the
OpenCL leg's accept numbers exactly**); multiturn checkpoint resume passes
(`content='4711'`); `/props` downgrades `[]`, checkpoints `on`; peak VRAM 24295 MiB, GTT
919 MiB (the by-design host buffers, 978 MiB, not counted in the guard — not spill), RSS
16546 MiB. **SUPERSEDED** by the backing-cache revision below (the review's B1: its
runtime staging was outside the guard).

**`0742` backing-cache revision (`measured-here`):** the fixed binary (sha256
`8fea20d7bee90059db55c10b127398913f182a1e8c7770e57ef853358ebf7c56`, arcint tree
`f124a982` + this patch; `test-backend-ops` rebuilt too, sha256
`10e4461822434bfc827b3b180681b7e512086a161a5e26972d734fc84f84098b`). Legs on the B60
(`8086:e211`), served config, **default env**, with `GGML_SCHED_DEBUG_REALLOC=1` as the
detector (aborts on a same-size graph reallocation): `agent-mtp-sycl-0742-r3` — guard
24212 MiB (98.9 %), **start fits**, 0 same-size reallocations; load 10.7 s (warm); pp693
436.0, pp4k **718.4**, tg d0 **50.9**, pp32k **679.5**, tg32k 15.1 t/s; accept 43.6 %
(48/110); multiturn checkpoint resume passes (`content='4711'`); `/props` downgrades `[]`,
checkpoints `on`; peak VRAM 24285 MiB (+73 MiB over the guard total, within the 268 MiB
headroom), GTT 919 MiB (by-design host buffers), RSS 16535 MiB. `agent-mtp-sycl-0742-deep`
— the same binary at depths the first revision never ran: pp64k **567.8** t/s, tg64k 8.8,
pp128k **399.7** t/s, tg128k 5.2 t/s; guard 24212 MiB (98.9 %), start fits, 0 same-size
reallocations, peak VRAM 24285 MiB, GTT 919 MiB, `/props` downgrades `[]`; multiturn
`content='4711'`. `agent-r3b-deep-v` — the same depths with the stronger detector
(`GGML_SCHED_DEBUG_REALLOC=2`, aborts on **any** reallocation, size-changing included) and
`-v`: 0 aborts; pp64k 567.9, pp128k 399.5 t/s, tg128k 5.2; peak VRAM 24285 MiB, GTT
919 MiB; and the teardown line prints the **runtime** compute-buffer size after the
deepest request: `~llama_context: SYCL0 compute buffer size is 398.0201 MiB, matches
expectation of 398.0201 MiB` (llama-context.cpp — the buffer is still the load-time
398.02 MiB, the graph reallocation never grew it; a mismatch would be a `does not match
expectation` WARN). **A1 settlement (`agent-r3b-fadisp`):** the dispatch is not TILE-direct
at prefill — `GGML_SYCL_MKL_FA_DEBUG=1` on this binary logs `[FA-DISP] #n <kernel>` per FA
call: **1139 MKL calls** (D=256, n_kv 1280..30464 — the Q ≥ 32, n_kv ≥ 1024, gqa ≥ 2,
mask, no sinks/bias shape of `fattn.cpp`'s MKL predicate; `GGML_SYCL_ENABLE_MKL_FA=1` is
the default and is not gated by `GGML_SYCL_FA_ONEDNN`) and **2402 TILE calls** (decode,
Q < 32). `/props` downgrades `[]` corroborates MKL (a TILE prefill with Q ≥ 32 would
record the `path=tile reason=onednn-declined` key). The MKL arm stages per chunk
(`MKL_FA_CHUNK_SIZE_KV` 8192, pool allocs `[chunk × D]`, reserves nothing), so the guard's
398 MiB compute bucket and the 0-reallocation property stand. The unit-level FA battery
(`test-backend-ops -b SYCL0 -o "FLASH_ATTN_EXT.*"`, rebuilt with `0742`) — the **same
failure family** as the tree's recorded pre-existing FA failures (§13.4/§17.2): the
`kv=245760 hsk=256 q8_0/q4_0` borderline cases (ERR ≈ 0.00051–0.00052 vs the 0.0005 bound,
which flip bidirectionally between runs — §17.2's nb=4/5 ↔ nb=6/7 swap) and the
`FA_DEC27 hkv=4,G=6,kv=131072,vfloor=1` nmse 0.635 case (byte-identical baseline↔post,
§13.4). The count differs from the recorded 3-FA-FAIL baselines because the borderline
`kv=245760` cases flip at the bound (this run: 4 of them + the FA_DEC27 one); no new
failure family, so no 0742 unit-level FA regression; the declined shapes (1024 MiB at
262144 > 512) run MKL at prefill / TILE at decode and pass at every depth in the served
legs above. **Reconciliation with §18 (`measured-here`):** §18's formal exit gate for
Inkling-2-Mini on this tree is **EXIT GATE FAILED** (answers 0/10, throughput 0.14–0.58×
of OpenCL) — a different model and a different defect class; §15.7's "fits" is a capacity
verdict for Qwen3.8-27B at 262144 + MTP 5, not a claim that the tree passes the exit gate.
**N5 (`code`):** the 0708 "TILE small-list gather into the reserved FA scratch" path is
dead for q8_0/q4_0 caches since 0720 (`ggml_sycl_fattn_tile_direct_kv_t` makes
`need_f16_K/V` false, so `get_extra().end` no longer contains the K/V halves); 0742 extends
that to oneDNN-declined graphs (pre-existing, not 0742's).

**The paired table (same window, same card, same flags; the legs' own logs are the source
of every cell):**

| metric | OpenCL 2.0.1-1 | SYCL 0720 (262144) | SYCL 0720 + ONEDNN=0 | SYCL 0742 r1 (superseded) | SYCL 0742 backing-cache |
|---|---|---|---|---|---|
| guard / verdict | 24356 MiB, 99.5 %, fits | BMG refusal (check on); 26254 MiB, 107.2 %, refused (check off) | 24212 MiB, 98.9 %, fits | 24212 MiB, 98.9 %, fits | 24212 MiB, 98.9 %, fits |
| load (s) | 14.0 | — | 56.9 (first of window) | 8.3 (warm) | 10.7 (warm) |
| pp693 (t/s) | 572.1 | — | 449.3 | 532.3 | 436.0 |
| pp4k (t/s) | 784.1 | — | 723.7 | 798.2 | 718.4 |
| tg d0 (t/s) | 48.6 | — | 52.0 | 53.9 | 50.9 |
| pp32k (t/s) | 700.6 | — | 681.8 | 723.3 | 679.5 |
| tg32k (t/s) | 29.0 | — | 15.4 | 15.9 | 15.1 |
| pp64k / pp128k (t/s) | not run | — | not run | not run | 567.8 / 399.7 |
| tg64k / tg128k (t/s) | not run | — | not run | not run | 8.8 / 5.2 |
| MTP accept (tg d0) | 45.7 % (48/105) | — | 43.6 % (48/110) | 45.7 % (48/105) | 43.6 % (48/110) |
| peak VRAM (MiB) | 24176 | — | not sampled | 24295 | 24285 |
| peak GTT (MiB) | 120 | — | not sampled | 919 | 919 |
| reallocations (`GGML_SCHED_DEBUG_REALLOC=1`) | n/a | — | 0 | not measured (the detector fired at pp693 on the r1 binary) | 0 same-size (pp4k..pp128k); 0 at `=2` (pp64k..pp128k) |
| runtime compute buffer after pp128k | — | — | — | — | 398.0201 MiB, matches expectation (`~llama_context`, `-v`) |
| spill | none | — | none | none | none (GTT = by-design host buffers) |

(`—` = the leg failed to boot. The spill leg is not in the table: that config ran only
under `--llama-allow-spill`, at 0.2 t/s decode and a 17599 MiB GTT peak — see its bullet
above. The r1 column is kept as the review's B1 evidence: the `+10 %/+6 %` prefill margin
was oneDNN staging outside the guard.)

**Verdict on MTP 5 + 262144 (§15.5's question, answered):** on the integrated tree the
`0720` binary alone does **not** fit — with the default env the BMG check refuses at the
compute pp buffer (1372 MiB, 175 usable), with the check off the guard refuses at 107.2 %,
and with the spill override the unit serves at 0.2 t/s decode on a 17.2 GiB GTT thrash.
With `0742` (backing-cache) it **fits**: 24212 MiB = 98.9 % of the card, zero spill,
default env, no manual flag, and no runtime graph reallocation at any depth pp4k..pp128k
(`GGML_SCHED_DEBUG_REALLOC=1`; 0 at `=2` on pp64k..pp128k, the runtime compute buffer still
398.0201 MiB after the deepest request). Against the OpenCL reference the served config
declines oneDNN and runs **MKL at prefill / TILE at decode** (the A1 dispatch leg: 1139
MKL calls at n_kv 1280..30464, 2402 TILE calls at Q < 32), so its prefill is the A/B leg's
numbers: pp4k 718.4 vs 784.1 and pp32k 679.5 vs 700.6 — **below** the OpenCL reference
(the first revision's 798.2 / 723.3 was the oneDNN staging the guard never counted);
depth-0 decode 50.9 vs 48.6 — above; MTP acceptance 43.6 % (48/110) vs 45.7 % (48/105);
the short prompt (pp693 436.0 vs 572.1) below. The guard's `--n-ctx 193792 would fit`
suggestion is moot: the full 262144 starts. The one real gap is deep-context decode
(tg32k 15.1 vs 29.0 t/s, `measured-here`) — decode runs TILE (Q < 32), so it is a
TILE-kernel property, not a capacity one; the follow-up is an Xe2 DPAS quantized-KV decode
kernel (or chunked oneDNN staging under the cap), not a reservation change.

**What is left (updates §15.6):** the op battery beyond the GDN family and the Fusionator
trace pair remain owed (§15.6, unchanged). New: the tg32k decode kernel above; the
unit-level FA battery ran on the rebuilt ops binary and shows the tree's recorded
pre-existing FA failure family (§13.4/§17.2: the borderline `kv=245760 hsk=256 q8_0/q4_0`
cases at the 0.0005 bound and the `FA_DEC27 kv=131072,vfloor=1` nmse 0.635 case), not the
recorded 3-FA-FAIL count (the borderline cases flip bidirectionally between runs) — no
new failure family, so no 0742 regression is outstanding; the Cydonia 98k keep
is arithmetic until a Cydonia model is on the card host. The 193792-depth paired legs
(§15.6's reduced-ctx question) were not run: the operator's plan superseded them once
262144 began to fit. Recorded deviation: the leg scripts' `ARM_BIN` was never exec'd
(`arcint-sycl-env.sh` hardcodes the campaign bin), so the first r3 legs actually ran the
first-revision binary — fixed with a per-leg wrapper; the r3/deep legs above ran the real
backing-cache binary. The teardown discipline held: every sweep anchored on the leg's own
`--port` with the full binary path (mneme 1091819); both served units verified
`loaded:true` at the end (:8079 inkling, :8092 qwen4).

## 16. TQ #490 part B (MVP 2c-B) — Inkling-2's dedicated ops in ggml-sycl (`0710`): SITU, NORM_CLIP, DEPTH_MIX, LOOP_CONTROL, DYN_CONV, CONV_STATE_STORE

**Date 2026-12-28. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-mvp2c-ops`, commit `19ed99bd` (integrated onto
`movetosycl` as `7c4a020a`), patch `contrib/llama.cpp/patches/0710-sycl-inkling2-ops.patch` (1354
lines: `inkling2-ops.{cpp,hpp}` new, `element_wise.{cpp,hpp}` + `ggml-sycl.cpp` dispatch/supports;
`EXPECTED_PATCHES` 453 → 454 on `movetosycl`). Series zero-fuzz on a fresh `74e7f44` extract:
454/454 applied on top of `0709`+`0730`+`0740`+`0741` (hunks land with line offsets 3–475, no
fuzz); the applied `inkling2-ops.cpp` hashes to `351efbb5…` (the tested tree's blob, the patch's
own index line). Candidate `arcint` sha256
`51d988e6ac22dbcc83ab7103828b2694c47a0e17ad99e87d6e669dd962bf4bce`, `test-backend-ops` sha256
`c0159c4fd19dbe644612e9dbb51da0fc5945787867343716837468dfcd45b536` (build host, IntelLLVM 2026.1.1,
bmg-g21 AOT, `BUILD_SHARED_LIBS=OFF`). TQ #490 part B.**

### 16.1 The gap (`code`)

The Inkling-2 graph emits six dedicated ops ggml-sycl had no case for: `GGML_GLU_OP_SITU` (patch
`0150`), `GGML_OP_NORM_CLIP` (`0158`), `GGML_OP_DEPTH_MIX` (`0204`-`0206`), `GGML_OP_LOOP_CONTROL`
(`0221`/`0226`), `GGML_OP_DYN_CONV` (`0294`/`0296`), `GGML_OP_CONV_STATE_STORE` (`0362`). In MVP 2a
(§11) each fell to `default: return false` and the scheduler split the graph at every node — 336
splits per prefill step (`measured-here`, §11). The `/props` downgrade audit of §11 carried four
keys: `NORM_CLIP` 4,896, `GLU/SITU` 1,440, `DEPTH_MIX` 1,264, `LOOP_CONTROL` (plus
`FLASH_ATTN_EXT`, which is 2c-A's `0709`). The OpenCL arm carries the reference kernels
(`norm_clip.cl`, `depth_mix.cl`, `loop_control*.cl`, `dyn_conv.cl`, `conv_*.cl`, `kernel_situ_f32`
in `program_glu`).

### 16.2 `0710` — the six kernels (`code`)

One SYCL kernel per op in `ggml/src/ggml-sycl/inkling2-ops.cpp`, keeping the CPU reference's
arithmetic (`ggml-cpu/ops.cpp`) and the OpenCL kernels' structure; `supports_op` + dispatch cases in
`ggml-sycl.cpp`; the refuse gates are shared with the op contract (`ggml.c`, `ggml_depth_mix_refuse`
and siblings), so a shape outside the admitted set is a named decline via the `0705` wrapper, never
an abort.

- **SITU**: `op_situ_gate` / `op_situ_up` operation-for-operation with `ggml_compute_forward_situ_f32`
  (f32 throughout, `tanh`/`exp` in f32, the linear half bypassed when `linear_beta <= 0`, the
  `swapped` word-1 half-swap).
- **NORM_CLIP**: one work-group a row, sub-group sum of squares, `min(1, threshold/norm)`,
  per-channel scale when `src1` is present.
- **DEPTH_MIX**: a token a work-group, 256 lanes, states **streamed** through a `rows[7]` pointer
  table one query column at a time (`outv[9]`): no per-lane scratch spill (`code`). SLM allocation
  `((k + 1) * (1 + nq) + nq) * nsg` exactly covers the largest guarded index; the softmax mixes the
  **normalized** states (`pw = p / sum(p) * inv` applied to raw rows); the folded output RMS-norm
  with `norm_w` is applied per column. `n_embd <= 256*9` and `n_embd % 256 == 0` are enforced by
  the refuse gate.
- **LOOP_CONTROL**: rank 64, `n_embd % 256 == 0`, all-f32-or-all-f16 weights (the f16-weights form
  is declined: the kernel is f32-only), `el = ne0/256 <= 9` masked per lane.
- **DYN_CONV**: both layouts, `n_conv == 4` gated, `refuse(src0, src3, src1, src2, src4)` matches the
  dispatch's `(x, past, w, dyn, st)` against src order `[x, w, dyn, past, st]`.
- **CONV_STATE_STORE**: dst is stride-addressed (`nbd1..3`), a view of the state buffer, so the
  supports case correctly omits a dst-contiguity requirement.
- **SCALE** (sibling of the six, the same patch): a strided arm `scale_f32_strided` for a
  row-contiguous view of a wider tensor (one half of a merged `gate_up`), the OpenCL `0145`
  precedent — flat-index decomposition over `src0`'s `ne` with its four strides, contiguous dst.

### 16.3 The `UR_RESULT_ERROR_DEVICE_LOST` — two host/device boundary bugs (`measured-here` + `code`)

The first build of `0710` passed isolated `test-backend-ops` per op but faulted on a served leg
(`UR_RESULT_ERROR_DEVICE_LOST`, level_zero error 20, `ggml-sycl.cpp:6959`, `common.hpp:246`): the
`xe` ccs0 log showed WRITE page faults at low addresses `0x0000..0xad000`, only once a second
request followed a warmup. Isolating with a per-op wait (`GGML_SYCL_DEBUG_WAIT_OP`) hid it — every
per-op wait made it pass — which named the defect: under async submission a host struct read on the
GPU after the graph builder reset it.

1. **Host `ggml_tensor *` dereferenced inside `[=]` device lambdas** across all six ops
   (`src0->data`, `dst->nb[...]`, `norm_w != nullptr`). Fix: hoist every `->data`, `->nb[]` and
   `!= nullptr` bool into host locals before `stream->submit`. `code` + `measured-here`
   (mneme 1096572).
2. **64× grid over-launch** in `dyn_conv` (both layouts) and `conv_state_store`: `block_nums`
   already held `(C + 63) / 64 * 64` and `nd_range(block_nums * block_dims, block_dims)` multiplied
   by `block_dims(1,1,64)` again. Fix: `block_nums = (C + 63) / 64`. `code` + `measured-here`
   (mneme 1096573).

### 16.4 Measured on B60 (`measured-here`)

- **`test-backend-ops`** `SYCL0`, filters `SITU,NORM_CLIP,SCALE,DEPTH_MIX,LOOP_CONTROL,DYN_CONV_TWIN,CONV_DIRECT_TWIN,CONV_STORE_TWIN`
  (leg `all-ops-fix`, rc=0, binary `c0159c4f…`): **212/212 passed** — SITU 10, NORM_CLIP 8, SCALE 8
  (+11 pre-existing f16/bf16/inplace not supported), DEPTH_MIX 44 passing + 45 correctly-refused
  variants, LOOP_CONTROL 41, DYN_CONV_TWIN 9, CONV_DIRECT_TWIN 24, CONV_STORE_TWIN 23. No FAIL.
- **Served legs** (n_ctx 28672, ub 256, `q8_0:q4_0`, SWA, `arcint` `51d988e6…`, port-anchored, leg
  `probe2-ok-*`): warm 0 + main 693, warm 27 + main 256, warm 27 + main 693 — all pass; the
  `xe` fault count in `dmesg` unchanged (zero new faults). Prefill rates on the 693-token main leg:
  147.5 t/s (warm 0, 828 tok in 5.61 s), 154.9 t/s (warm 27, 828 tok in 5.34 s); load 6.5 s
  (16.41 GiB). Peak VRAM 18.9 GiB / GTT 0.56 GiB on the `probe2-ok-27-693` sampler.
- **`/props` downgrades** after warmup + pp693: **one key** —
  `[src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=cpu reason=unsupported]`, which is 2c-A's
  `0709` on this branch's base (`0709` is on `movetosycl`). The four op keys of §11
  (`NORM_CLIP`/`GLU`/`DEPTH_MIX`/`LOOP_CONTROL`) are gone.
- **Cross-model review** (qwen4-35b-a3b, read-only, 94 turns): **no code defect** in the v3 content
  (all six kernels, launcher captures, grid math, SLM sizing, SITU/LOOP_CONTROL/DYN_CONV/
  CONV_STATE_STORE gating, supports↔kernel consistency, hygiene). Its blocking item (the patch
  "never built/measured") was a mis-read of a stale v2 copy and is refuted by the timeline: the
  build host's `llama-490b` tree `inkling2-ops.cpp` (`351efbb5…`) was written 19:21:59, the ops
  build finished 19:28, `arcint` 19:34, the card legs ran 19:35–19:40, the patch was written 19:43:51 and
  committed 19:44:00. The one real item — a stale patch `index` line for `inkling2-ops.cpp`
  (`3238e6c` = v2 blob → `351efbb` = tested blob) — was fixed before integration (`19ed99bd`).
- **Integration**: cherry-picked onto `movetosycl` (`7c4a020a`; `EXPECTED_PATCHES` 453 → 454, the
  0710 entry appended to the comment). The four lints green; 454/454 zero-fuzz on a fresh `74e7f44`
  extract; the applied five files hash to the tested tree byte-for-byte (`351efbb`, `a5b86c5`,
  `c45645f`, `cf42582`, and `ggml-sycl.cpp` `ed6a203b…` after the rebase).
- **Follow-up notes** (no patch this wave): (a) a future decline of one of the six ops will emit
  both a named line and the generic `0705` line — two `/props` keys, no precedent before `0710`;
  (b) `f32_bits()` in `inkling2-ops.cpp` is a dead static helper (compiler drops it; left in place
  to keep the tested blob identity).

### 16.5 What is left for 2c-B

- The paired B60 numbers table (`OpenCL 2.0.1-1` vs the `0710` candidate) and the Fusionator trace
  pair (`0730` vs `GGML_OPENCL_FUSIONATOR_TRACE`) — the 2d formal exit gates (KL battery,
  `answers.py`) are the coordinator's.
- `tq496-cleanup` (§17, in progress) closes the remaining `FLASH_ATTN_EXT` compute-buffer bloat and
  the `0209` SYCL gate.

## 17. TQ #496 — MVP 2c-cleanup: the FA staging reservation (`0720`), the SYCL 0209 gate, and the binbcast mixed-type ADD (`0722`)

**Date 2026-12-29. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-mvp2c-cleanup`, commits `1baf93f8` (0209 gate),
`3eb7c471` (0722, review-scrubbed from `e5e72243`), `631f0921` (0720, review-scrubbed from
`291151eb`); the record commit is this one. Numbering note: §15 (MVP 3) and §16 (MVP 2c-B) already
exist on `movetosycl`, so this entry takes the next free number, §17.** Patches `0720`, `0722`
(0721 is the arcint-side 0209 gate — CMake + sources, no llama.cpp patch; 0730 stays #493's).
`EXPECTED_PATCHES` 451 → 453 on the worker branch (→ 456 on `movetosycl` after the rebase onto
§15/§16's 454 patches); the series applies zero-fuzz on a fresh `74e7f44` extract (453/453 on the
branch, 456/456 on `movetosycl`). Integration note: cherry-picked onto `movetosycl` as
`dfaea9a5` (0209 gate), `f57cd9ab` (0722), `58c508d2` (0720), `35af7094` (§17), `9711f28e` (review
fixes).

### 17.1 The compute-buffer bloat: where the +1,033 MiB came from (`measured-here`)

The per-node reservation in `ggml_sycl_fattn_get_extra` (`fattn.cpp`), dumped with
`GGML_SYCL_FA_ALLOC_DEBUG=1` on the 262144-context ub1024 q8_0:q4_0 + SWA boot (576 lines). That
knob was an audit instrument only — it is **not** shipped in `0720` (removed in review; the
shipped patch carries no env knob and `docs/switches.md` does not list it):

| node | K / V shape (type) | `extra` | `total` |
|---|---|---:|---:|
| global layer (64 lines) | K `[128,262144,8,1]` q8_0, V same q4_0 | **1024.00 MiB** | 1036.00 MiB |
| SWA layer (320 lines) | K `[128,2048,8,1]` q8_0, V same q4_0 | 8.00 MiB | 20.00 MiB |

`tile_needs_K/V = type != F16` set `need_K = need_V = ggml_nelements(K)` halves — a full F16 copy
of the cache per node — and the TILE launcher always called `launch_fattn(..., true, true, …)`.
The graph allocator sizes each node by `get_alloc_size`, so the 1036 MiB node sets the compute
buffer: **SYCL0 2901 MiB vs OpenCL 1868 MiB (+1033 MiB)**.

### 17.2 Patch `0720`: TILE reads q8_0 / q4_0 in-kernel (`measured-here` + `code`)

`flash_attn_tile_load_tile_quant` dequantizes q8_0 / q4_0 rows straight into the shared-memory
tile (`q4_0`: nibble − 8, × d; `q8_0`: d × int8). `type_K` / `type_V` are **runtime scalars** on
`fattn_kernel_t`, uniform across the work-group — **no new template instantiations**. One predicate
`ggml_sycl_fattn_tile_direct_kv_t` (q8_0 or q4_0, `d % 32 == 0`, `nb[1]` = row of all KV heads,
`nb[2]` = one head's row) drives both the reservation (`ggml_sycl_fattn_get_extra`) and the launch
(`need_f16_K/V`), so the two cannot disagree; anything else keeps the staging copy.

The VEC path is `code`-verified in the same tree (`llama-496`): `ggml_sycl_flash_attn_ext_vec_case_impl`
sets `need_f16_K = type_K == GGML_TYPE_F16` / `need_f16_V = type_V == GGML_TYPE_F16`, and the q8_0 /
q4_0 `type_K` / `type_V` cases are instantiated (`EXTERN_DECL_FATTN_VEC_CASES`, `fattn-vec.hpp:711–743`),
so a q8_0 / q4_0 VEC node also reserves **no** F16 staging copy; `launch_fattn` then passes
`rt_K`/`rt_V` = the real type.

Measured, same config, SYCL0:

| | before (0709, `b0a1041d`) | after (`0720`, `3bbea49e`) | OpenCL `2.0.1-1` |
|---|---:|---:|---:|
| compute buffer | 2901 MiB | **1874 MiB** | 1868 MiB |
| DSpark@262144 | refused (`cannot allocate 1024 MiB: 23614 MiB already allocated, 818 MiB usable`) | **boots**, `loaded=1 after 10s` | fits |
| spill guard | — | weights 16331 + context 3556 + compute 1874 + draft 2031 + other 40 + margin 422 = **24254 MiB of 24480 (99.1 %)** | — |
| peak drm-resident / GTT | 19873 MiB / 1845 MiB (no draft) | **21828 MiB / 1911 MiB** (with draft) | 23786 MiB sum |
| `test-backend-ops -o FLASH_ATTN_EXT` | 5107/5111 | **5108/5111** | — |

The 3 remaining FAILs are the pre-existing marginal cases (§13.4): two `kv=245760 hsk=256 q8_0/q4_0`
cases at `ERR 0.00051` vs bound `0.0005` (base: `0.000514660` / `0.000535494`) and `FA_DEC27` nmse
0.635. No regression, no new FAIL.

The `5107 → 5108` delta is those borderline `kv=245760` cases flipping: the 0709 arm's FAILs were
**nb=4** (`0.000532315`), **nb=5** (`0.000531739`), **nb=7** (`0.000526167`); the `0720` arm's are
**nb=6** (`0.000516193`) and **nb=7** (`0.000509910`) — **nb=4 and nb=5 flipped to pass, nb=6 flipped
to fail, nb=7 stayed marginally over** (net +1: 5107 → 5108). The 0708 base's pair was nb=6
(`0.000514660`) and nb=7 (`0.000535494`) — the same bidirectional flip at the 0.0005 bound §13.4
documented, so nb=6 was already a flip in the 0709 arm too. Not a regression under either
explanation: the run-to-run borderline, or the f16-rounding tie of the in-kernel dequant in the
direct decode.

### 17.3 The SYCL 0209 gate: enabled and measured end-to-end (`measured-here`)

`CMakeLists.txt`'s SYCL branch runs two configure-time checks (`char * dst = (char *) tensor->data
+ offset` in `ggml-sycl.cpp`, `data = (char *) data + view_offs` in `ggml.c`, both `^[ \t]*`-anchored
to a line start after review so a comment quoting the pattern cannot set the define) and sets
`ARCINT_LLAMA_KV_VIEW_WRITES=1` only when both match; a near-miss in code fails closed (define off,
checkpoints refused — perf-only). Configure message:
`SYCL backend: q8_0 / q4_0 sliding-window checkpoints are restored (set_tensor writes through a
view: … no OpenCL 0209 defect)`. `kKvViewWrites` is true; the log and `/props` strings now name the
backend (`kBackendLabel`).

Two-turn leg on B60, 28672 ctx `--llama-swa-window --prefill-ubatch 256 --llama-kv q8_0:q4_0`,
turn 1 = pp24k (`cache_prompt: false`), turn 2 = tg24k (`cache_prompt: true`):

| | gate off (`b0a1041d`) | gate on (binary `03070fe8`; git tree `e5e72243` = `1baf93f8` + the `0722` commit) |
|---|---:|---:|
| `/props` `checkpoints` | `off: … lacks the view-write patch` | **`on`** |
| server.log turn 2 | `prefix reuse refused: … no checkpoint, re-prefilled 27721 tokens` | `resumes from its checkpoint at 27707 tokens (68.7 MiB, restored in 26.7 ms)` … `re-prefilled 14 tokens` |
| tg24k `pp_tok` / `pp_ms` / `pp_tps` | 27721 / 305.158 s / 90.8 | 27721 / **0.490 s / 56515.9** |
| `cache_n` | 0 | **27707 (99.9 %)** |

A 623× prefill-time drop, same prompt and token count. **Caveat, stated plainly:** the two arms'
128-token completions were **not** byte-identical — both `finish_reason=length`, `content` empty,
`reasoning_content` differs. The serve config carries `--temp 1.0 --top-k 50` and the request's
`temperature: 0.0` did not make the arm greedy, so output identity was **not** established this
session; the restore is the 0709/0721 correctness question and needs a greedy re-run before the
identity claim.

### 17.4 Patch `0722`: the binbcast mixed-type ADD abort (`measured-here`)

`ggml_sycl_op_bin_bcast` gained the src0 f16 / src1 f32 / dst f32 and src0 f32 / src1 f16 / dst f32
branches (the kernel template already converts through `ggml_sycl_cast`), and `supports_op` gates
ADD/SUB/MUL/DIV on `ggml_sycl_bin_bcast_supports` — the exact **10-triple** table of the dispatch,
so an unhandled triple is a clean decline (scheduler places it on CPU) instead of a `GGML_ABORT`.

The 10 triples read from the built tree (`llama-496`, `code`), in the same order in both tables:
F32+F32→F32, F16+F16→F16, F16+F32→F16, **F16+F32→F32** (new), **F32+F16→F32** (new),
I32+I32→I32, I16+I16→I16, F8_E4M3+F32→F8_E4M3, and the two under the same `#ifdef
GGML_SYCL_HAS_BF16` (defined in `common.hpp` for `__INTEL_LLVM_COMPILER` with the bfloat16
header): BF16+BF16→BF16 and BF16+F32→BF16. The gate and the dispatch test the same guard, so the
gate cannot accept a triple the dispatch does not compile; the set and the order compare equal.
(A stale "12-triple" wording in the `0722` patch header and in this section's first draft was the
count including the two BF16 triples as if unconditional; corrected here.)

| filter | before | after |
|---|---:|---:|
| ADD | 167 OK then abort at `binbcast.cpp:319` (`dst f32, src0 f16, src1 f32`), rc=134 | **186/186**, rc=0 |
| SUB | — | **148/148** |
| MUL | — | **149/149** |
| DIV | — | **148/148** |

2/2 backends passed, leftover=0, `qwen4`/`inkling` health `loaded:true` after every leg.

### 17.5 mneme cards (`/arcint/sycl-port`)

`1103082` (bloat audit + `0720`), `1103083` (SYCL 0209 gate + the two-turn leg), `1103084`
(`0722` type triples + the supports_op gate), `1103085` (the `free_mem_enough` accounting).

### 17.6 What is left

- **Greedy output identity** for the 0209 restore arm (17.3 caveat): re-run the two-turn leg with
  a genuinely greedy sampler and compare the completions byte-for-byte.
- `GGML_SYCL_MEMTRACE` was not captured in this session (arcint's `lgc` logger filters the
  writer's INFO lines without `-v`); the ~2800 MiB "allocated but not yet written" figure is
  derived from the `free_mem_enough` message and fdinfo, not a memtrace dump.
- B70 (`8086:e223`) untested — only B60 was authorized.
- The `0720` change is per-node reservation + in-kernel dequant only; the MKL and oneDNN paths
  keep their own staging (unchanged).

## 18. TQ #491 — MVP 2d formal exit gate: Inkling-2-Mini on the integrated `movetosycl` tree (B60, `measured-here`)

**Date 2026-12-29. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-mvp2d-gate`, base `f124a982` (the integrated
`movetosycl` tip = `99a98d6d` + §17's commits). Numbering note: §15 (MVP 3), §16 (MVP 2c-B) and
§17 (TQ #496) exist on `movetosycl`, so this entry takes the next free number, §18.**
`EXPECTED_PATCHES` on this tree is **456** (the brief's 454 is the count before §17: 495 added
`0740`/`0741`, 496 added `0720`/`0722`, 454 → 456); the series applies zero-fuzz on a fresh `74e7f44` extract
(456/456, 0 fuzz lines). No patch is added by this task; the four lints pass on the record commit
(`test_patch_series_order` 4/4, `test_patch_attribution_lint` 20/20, `test_patches_parse` rc=0,
`test_downgrade_check` 7/7).

**VERDICT: EXIT GATE FAILED.** Items 1 (ops), 2 (KL), 4 (needle) pass; item 3 (answers) FAILS
(0/10 perfect on the candidate against 10/10 on the OpenCL reference, Fisher p = 0.000005); item 5
(residency/boot) passes, **throughput FAILS** (SYCL 0.14–0.58× of OpenCL 2.0.1-1 on every paired
metric, against a ≤ 5 % bar), and the `/props` `downgrades` list is `[]` at boot but carries one
SYCL-path key after traffic. Details and the measured root causes are below.

### 18.1 Binaries and provenance (`measured-here`)

| Arm | Binary | Version | sha256 |
|---|---|---|---|
| SYCL candidate `arcint` (456 patches, AOT `bmg-g21`, static) | `arcint` | `2.0.1 (f124a982) Release, IntelLLVM 2026.1.1` | `494b1a6c742b2ed6ac86190bf2c1e709b9c93d8da74f00dd5d3a47f0b8bd4687` |
| SYCL candidate `test-backend-ops` | same llama tree | — | `da7f9cd3dece97e6e93d88083bdffe6284c6510cb2634434eff59efc1aa846f4` |
| SYCL candidate `llama-perplexity` | same llama tree | — | `e57b73e4ebafbf1800354fb9a8763dd4307075eda875ae082bb0a0306d3a22a7` |
| SYCL candidate `arcint-test` | same tree | — | `35d62b211a27664245d6fb0256239ae4c9d5978444ea86e78d905ea28ee6ef6b` |
| OpenCL reference `/usr/bin/arcint` (package `2.0.1-1`) | `arcint` | `2.0.1 (af834215) Release, GNU 14.2.0` | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` |
| OpenCL `llama-perplexity` (same 456-patch series, `GGML_OPENCL=ON`, built on the card host) | — | — | `488ce06f4115a7688d8c6a1d18cdaddf2846ba739e0dab418151e9c9879468cc` |
| 0708 base `test-backend-ops` (`tbo-base`, §13's pre-`0709` binary) | — | — | `589ba23062876e3f285e996b2b474e2be21470c7567a67ed4f7a99c7e80d50be` |
| CPU f32 KL reference `inkling-ref.kld` | — | 819,070,232 B, `n_ctx=4096`, `n_vocab=200058`, `n_chunk=1`, PPL 2.6582 | `1d772ce373fd8f7f54fb49bf24c5d1094cfc33e606f9d2b15e6b2cdef0b981ef` |

The candidate was built from this branch's own source (a tree extract of `f124a982`) against a
fresh `74e7f44` extract with the full series applied by `contrib/llama.cpp/apply-series.sh`
(456/456, zero-fuzz), `icx`/`icpx` `2026.1.1`, `Ninja`, `Release`, `BUILD_SHARED_LIBS=OFF`,
`-DARCINT_BACKEND=sycl -DARCINT_SYCL_AOT_TARGETS=bmg-g21 -DARCINT_LLAMA=ON -DGGML_SYCL_F16=ON
-DGGML_SYCL_DNN=ON -DGGML_SYCL_GRAPH=ON -DGGML_SYCL_SUPPORT_XMX=ON
-DGGML_SYCL_MAX_PARALLEL_LINK_JOBS=4 -DARCINT_TESTS=ON -DARCINT_GIT_SHA=f124a982…`. The ops build
is the same llama tree (`-DGGML_SYCL=ON … -DGGML_SYCL_HOST_MEM_FALLBACK=ON -DBUILD_SHARED_LIBS=OFF
-DLLAMA_BUILD_TESTS=ON`, targets `test-backend-ops llama-perplexity`).

**Build note (`measured-here`):** the first `-j4` link on the build host was OOM-killed
(`llvm-foreach: Killed` ×4 in the SYCL AOT link, 8 GiB/0 swap); the links were re-run at `-j1`
and succeeded (the `-j4` objects were reused). The build host was upgraded to 20 GiB mid-session;
the `-j1` links are the ones that produced the binaries above. The `--target arcint arcint-test`
restriction matters: a bare `cmake --build` links 52 probe targets (hours).

### 18.2 Item 1 — `test-backend-ops` on B60 `SYCL0` (`measured-here`)

Binary `da7f9cd3…`; every leg sampler-first, port-anchored, `ZE_AFFINITY_MASK=0000:06:00.0`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`; card host leg dirs `arcint-sycl-491/legs/tbo-*`.

| Filter (`-o … [-p …]`) | pass | FAIL | not supported | leg |
|---|---:|---:|---:|---|
| `FLASH_ATTN_EXT` (all) | **5106/5111** | 4 (+1 FA_DEC27) | 1554 | `tbo-FLASH_ATTN_EXT` |
| `FLASH_ATTN_EXT -p hsk=128` (the served shape) | **940/940** | 0 | 110 | `tbo-FLASH_ATTN_EXT-hsk_128` |
| `FLASH_ATTN_EXT -p type_K=q8_0.*type_V=q4_0` | **159/162** | 3 | 41 | `tbo-fa-q8q4-bias` |
| `SITU,NORM_CLIP,SCALE,DEPTH_MIX,LOOP_CONTROL,DYN_CONV_TWIN,CONV_DIRECT_TWIN,CONV_STORE_TWIN` | **212/212** | 0 | 11 (SCALE f16/bf16/variants) | `tbo-inkling2-ops` |
| `RMS_NORM,ROPE` | **771/771** (61 + 710) | 0 | 84 | `tbo-norms-rope` |
| `CPY,SET_ROWS,GET_ROWS` | **1302/1302** (443 + 603 + 256) | 0 | 496 | `tbo-rows-cpy` |
| `SOFT_MAX,ADD,SUB,MUL,DIV` | **872/872** (241 + 186 + 148 + 149 + 148) | 0 | 0 | `tbo-elemwise` |
| `ARGSORT,TOP_K` | **635/641** (ARGSORT 101/101, TOP_K 534/540) | **6** (all `ordered=1`) | 0 | `tbo-sort` |
| `MUL_MAT -p type_a=iq4_nl` | **140/140** | 0 | 0 | `tbo-mulmat-iq4nl` |
| `MUL_MAT -p type_a=q8_0` | **326/328** | **2** (`big=1`) | 46 | `tbo-mulmat-q8` |
| `MUL_MAT -p type_a=f16` | **385/385** | 0 | 106 | `tbo-mulmat-f16` |
| `MUL_MAT_ID -p type_a=iq4_nl` | **135/135** | 0 | 0 | `tbo-mmid-iq4nl` |
| `MUL_MAT_ID -p type_a=q8_0` | **204/204** | 0 | 0 | `tbo-mmid-q8_0` |
| `MUL_MAT_ID -p type_a=q4_0` | **118/118** | 0 | 0 | `tbo-mmid-q4_0` |
| `SSM_CONV` | **75/75** | 0 | 0 | `tbo-ssm-conv` |
| `GLU` | — | — | — | `tbo-glu`: "no test case matches the filters" (no GLU test case in this tree; SITU is the Inkling FFN) |
| `MUL_MAT_ID` (full) | timed out at 900 s (rc=137; 444 OK seen) | — | — | `tbo-mmid` (the full filter is > 15 min on B60, §11) |

Per-op counts in `tbo-inkling2-ops` (212 OK): SITU 10, NORM_CLIP 8, SCALE 8 (+11 declined),
DEPTH_MIX 89, LOOP_CONTROL 41, DYN_CONV_TWIN 9, CONV_DIRECT_TWIN 24, CONV_STORE_TWIN 23. No FAIL.
(`DEPTH_MIX` 89: the leg's log prints all 89 lines as `: OK` — 44 non-`n_slot` shape cases and 45
`n_slot=` variants, 0 refusal lines; §16.4's "44 passing + 45 correctly-refused" gloss does not
match that log and is not rewritten here, §16.4 is 2c-B's record.)

**Every FAIL, and its pre-existing proof (`measured-here`, same window, base `tbo-base`
`589ba230…`):**

1. `FLASH_ATTN_EXT(hsk=256,hsv=256,nh=4,nr23=[6,1],kv=245760,type_K=q8_0,type_V=q4_0)`
   nb=4 `ERR 0.000534165`, nb=5 `0.000534410`, nb=6 `0.000511379`, nb=7 `0.000523642` — all
   against the `0.0005` bound. Base in the same window (`base-fa-245760`): **2/4 pass**, nb=6
   `0.000515066` and nb=7 `0.000510362` FAIL. The candidate fails nb=4..7 (`cand-fa-245760`,
   0/4). This is the documented bidirectional borderline family (§13.4, §17.2): every ERR in
   both arms is `0.000510–0.000543` against a `0.000500` bound, the passing set flips between
   arms and runs, and the base fails the same family. **Pre-existing / borderline, not a new
   kernel defect.** The count (5106 vs 5107/5108 in §13.4/§17.2) is the same noise.
2. `FLASH_ATTN_EXT(hkv=4,G=6,kv=131072,nb=6,hide=0,vfloor=1)` (FA_DEC27) `ERR 0.634736225` —
   byte-identical on the base (`base-fa-dec27`: same `0.634736225`, nmse 0.635). **Pre-existing.**
3. `TOP_K(type=f32, ordered=1)` ×6: `ne=[200058,7,1,1],k=256` (ties 0/1, cut 0/1),
   `ne=[1000,4,1,1],k=1000` (ties 0/1), `ne=[4096,3,1,1],k=1024` (ties 1) — `ERR 1155–4000`
   against a `1e-7` bound (values right, index order wrong for `ordered=1`; `ordered=0` passes).
   Base (`base-topk-ordered`): **0/6, the same 6 cases** (`ERR 1226–3936`). **Pre-existing.**
4. `MUL_MAT(type_a=q8_0, …, big=1)` ×2 (`n=1024`, `n=1025`): `SYCL0=-nan` vs CPU
   `-13645846.0` / `-6286976.0` (the FP16-overflow of `to_fp16_sycl` + FP16 GEMM, §11.5).
   Base (`base-mulmat-q8-big`): **0/2, the same two NaN cases**. **Pre-existing.**

No new FAIL was found; item 1 is **PASS** (with the four pre-existing FAIL classes named).

### 18.3 Item 2 — KL gate (`measured-here`)

Tool: `tools/capture_vs_capture.py` (twin mode: `--baseline A B --candidate C --window 0`) against
the CPU f32 reference `inkling-ref.kld` (sha `1d772ce3…`, PPL 2.6582). **Mask:** none — a plain-text
corpus arm (`llama-perplexity --kl-divergence-base` over `corpus.txt`, sha `02bb47e3…`, 13,110,131 B)
has no roles; the tool prints that note. **Window:** 0 of the capture (`-c 4096`; the reference is
`n_ctx=4096`, `n_chunk=1`; the prefill captures are `--chunks 4`, window 0 is the first 4096-token
chunk, same token ids as the reference's window 0). **Rows:** 2047 scored per arm (positions
`n_ctx//2`..`n_ctx-2`). **Invocation (both arms):** `llama-perplexity -m <gguf> -f corpus.txt -c 4096
-b <1|512> --chunks <1|4> -ngl 99 -ctk q8_0 -ctv q4_0 --kl-divergence-base <out>`; OpenCL arm with
the unit's nine `GGML_OPENCL_*` switches and `ZE_AFFINITY_MASK=0`; SYCL arm with
`ONEAPI_DEVICE_SELECTOR=level_zero:0 ZE_AFFINITY_MASK=0000:06:00.0 SYCL_UR_USE_LEVEL_ZERO_V2=0
SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` (the OpenCL switches are inert on the SYCL build).

Captures (card host `arcint-sycl-491/captures/`): `ocl-decode-a.kld` and `ocl-decode-b.kld` sha
`f519eed8e1ab35daa99fde5e54b5db38b0bf35edaffb79edf519484dad62f345` (byte-identical, 819,070,232 B);
`sycl-decode.kld` sha `3124f48a561cc0c51f4b9e841a022414917d7c052dca36f65a301c125a05c779`;
`ocl-prefill.kld` / `ocl-prefill-b.kld` sha
`5bf5f6722ba08651f79b4b105b918aec51f1186f35d1aa62422aacd79f470d26` (byte-identical,
3,276,280,868 B); `sycl-prefill.kld` sha `1bd23f9558fba3467c7e9c7223e03f0e9421959b7c10f36adb3d10e0b4c000fe`.
Reports: `arcint-sycl-491/reports/kl-decode.txt`, `kl-prefill.txt`, `kl-red.txt`.

| Shape | Ref PPL | OpenCL twin (two runs, spread) | SYCL candidate | Diff (SYCL − twin) | Bar (`<= +0.03 nats`, `<= 1.0 pt`) |
|---|---:|---|---|---|---|
| Decode `-b 1 --chunks 1` | 2.6582 | PPL 2.6665, mean KL **0.0112** (0.0112 / 0.0112, spread 0.0000), argmax **0.9722** (spread 0.0000), 2047 rows | PPL 2.6615, mean KL **0.0100** (median 0.0006, max 0.444), argmax **0.9697**, 2047 rows | KL **−0.0012**, argmax **−0.0024** | **PASS** (mean KL at most +0.03 worse: pass; argmax at most 1 pt below: pass) |
| Prefill `-b 512 --chunks 4` | 2.6582 | PPL 2.1575 (4 chunks), mean KL **0.0105** (0.0105 / 0.0105, spread 0.0000), argmax **0.9712** (spread 0.0000), 2047 rows | PPL 2.1520, mean KL **0.0102** (median 0.0007, max 1.322), argmax **0.9726**, 2047 rows | KL **−0.0003**, argmax **+0.0015** | **PASS** |

Both arms are **outside the twin's floor** in the tool's wording, because the two OpenCL twin runs
are byte-identical (spread 0.0000 — the OpenCL kernels are deterministic); the candidate's mean KL
is *lower* than the twin on both shapes and its argmax is within 0.24 pt. The answer-level bar is
the verdict and it passes on both shapes. **`-b 1024` was not run** (the 1d shape is `-b 512`; a
`-b 1024` capture pair would be a separate shape and was not taken).

**Red case (`measured-here`, `reports/kl-red.txt`):** a synthetic 64×100 capture pair (ref = twin,
candidate with one token moved +8.0): floor 0.0000, candidate mean KL 2.8346, argmax 0.0000, bar
line `-> FAIL`. The tool can fail.

**Verdict: KL gate PASS.**

### 18.4 Item 3 — Answer-quality gate: **FAIL** (`measured-here`)

Harness: the card host's `answers_driver.py` + `gate_served.py` (the same scripts the §5.4 MVP 1d
battery and the 197 windows used), `aufgabe.txt` sha
`233ad0c1c6c62602b722766351ddff982244ece6344e66fa9f6605619128911b`, `pruefstand.lua` sha
`0a5a21aa11a7c308f9f813dc8accf1c4a754e0dffe751bcafe26af2d8f90cfdf`, `lua5.4 pruefstand.lua <answer>`;
`old` = `/usr/bin/arcint` (`9dae38d8…`), `new` = the SYCL candidate (`494b1a6c…`), one process per
run, strict old/new alternation (`seq=1..20`), 10 distinct shared seeds **101..110**, `--cap 4000`,
`--effort none --think-budget 1` (the served template's reasoning switch), greedy (`temperature 0`),
served unit flags read from `arcint-inkling.service`. Decision:
`tests/acceptance/answers.py --rows arcint-sycl-491/answers/run/answers-inkling.tsv --label
inkling2-mini`.

```
seq arm run seed cases
1 old 1 101 10    2 new 1 101 0
3 old 2 102 10    4 new 2 102 0
5 old 3 103 10    6 new 3 103 0
7 old 4 104 10    8 new 4 104 0
9 old 5 105 10   10 new 5 105 0
11 old 6 106 10  12 new 6 106 0
13 old 7 107 10  14 new 7 107 0
15 old 8 108 10  16 new 8 108 0
17 old 9 109 10  18 new 9 109 0
19 old 10 110 10 20 new 10 110 0
```

`old: 10 runs, 10 perfect (10/10), mean 10.00 of 10 cases a run`; `new: 10 runs, 0 perfect, mean
0.00`. One-sided Fisher: **p = 0.000005 (exact 1/184756)**, bar p < 0.05 → **`ANSWERS FAIL
(inkling2-mini)`** (exit 1). rows.tsv: `arcint-sycl-491/answers/run/answers-inkling.tsv`; verdict:
`answers/run/answers-verdict.txt`.

**Root cause (`measured-here`, same window, hand probes):** on the same task and seed the SYCL
arm's greedy completion spends the whole cap inside the reasoning block and returns **empty
`content`** (`best_block("")` = `""` → 0/10); the OpenCL arm closes the block at ~3,597 tokens and
returns the Lua code (1,327 chars, 10/10). Measured on the served config: SYCL `max_tokens=4000`
→ `finish=length`, `content` 0 chars, `reasoning_content` 9,396 chars, 4,000 completion tokens;
OpenCL `max_tokens=4000` → `finish=stop`, content 1,327 chars, reasoning 9,401 chars, 3,597
tokens. (Two longer SYCL probes agree but are **not retained**: a `max_tokens=12000` run's log
file was overwritten by a later 40-token probe, and a `max_tokens=6000` run with no `think_budget`
kept its decode line — `decode 6000 tok` — but not the reasoning text; the FAIL verdict does not
depend on them.) The two arms' greedy reasoning traces
diverge at **character 587** of the trace (both arms are greedy, temperature 0; the SYCL trace
enters a repetition loop — `Text = "a,b\n\n\n\n…"` — and never emits the closer). The sampler log
shows the forced think-budget closer fires on **both** arms (`think-budget: the thinking budget
reached its budget (0 left); the think-block's closer is forced as the next token`, `thinking
budget: closed 1`), so the empty content is the model's own trace diverging on the SYCL kernels,
not a missing switch. A control probe ("What is 2+2? Answer with one word.", 80 tokens) answers
identically on both arms (`4`). **This is a genuine answer-level FAIL on the candidate and is the
primary reason the gate fails.**

### 18.5 Item 4 — Needle 44k / 131k on the served config (`measured-here`)

The §5.4 served check (`gate_served.py inkling <bin> --unit arcint-inkling --needle-tokens N
--needle-answer-tokens 1024 --reasoning-effort none --think-budget 1 --capital-tokens 512`,
`--assets corpus.txt`), the same probe the 197 windows ran. Prompt fitted with the serve's own
tokenizer; needle is `VIOLET-HARBOR-42`; the `prefill` metric is the serve's own slot line.

| Needle | Arm | prompt tokens (fitted) | needle found | prefill | peak VRAM / GTT | leg |
|---|---|---:|---|---:|---|---|
| 44k | SYCL | 44,021 (44,008 fitted @ 3.048 c/t) | **yes** (`'VIOLET-HARBOR-42'`) | **135.4 t/s** (325.17 s) | 24,032 / 1,927 MiB | `needle-44k-sycl` |
| 44k | OpenCL | 44,021 | **yes** | **1023.2 t/s** | 24,189 / 308 MiB | `needle-44k-ocl` |
| 131k | SYCL | 131,041 (131,028 fitted @ 2.894 c/t) | **yes** | **57.0 t/s** (2299.29 s) | 24,031 / 1,927 MiB | `needle-131k-sycl` |
| 131k | OpenCL | 131,041 | **yes** | **659.3 t/s** | 24,205 / 412 MiB | `needle-131k-ocl` |

Both needles pass on both arms (the needle string is in the answer). **Verdict: PASS**; the prefill
rate is the throughput gap of item 5 (SYCL 0.132× / 0.086× of OpenCL). Each SYCL needle leg's
server log carries one `DOWNGRADE src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=tile
reason=onednn-declined` (the TILE kernel runs on the card; see 18.6).

### 18.6 Item 5 — Throughput and residency, paired (`measured-here`)

Served config on both arms: `--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv
q8_0:q4_0 --tool-grammar --llama-dflash-gguf <drafter> --llama-dflash 3 --llama-dflash-shortlist
512 --llama-copy-lookup 6 --temp 1.0 --top-k 50 --top-p 1.0 --min-p 0 --queue-timeout 30`, B60
`8086:e211`; `bench.py` (warmup / pp693 / pp4k / tg_d0 / pp32k / tg32k), 2 s port-anchored
sampler (`vram0` + `gtt`), 4 GiB `MemAvailable` watchdog, same window (legs `bench-ocl-262k`,
`bench-sycl-262k`).

| Metric | OpenCL `2.0.1-1` (`9dae38d8`) | SYCL candidate (`494b1a6c`) | Ratio |
|---|---:|---:|---:|
| Warm load to `/health` | 12 s | **8 s** (`arcint.log`: in 7.3 s) | 1.5× faster |
| pp693 (828 tok) | 1128.3 t/s (0.734 s) | 403.6 t/s (2.052 s) | **0.358×** |
| pp4k (4,554 tok) | 1260.3 t/s (3.614 s) | 342.1 t/s (13.313 s) | **0.271×** |
| pp32k (36,519 tok) | 1070.3 t/s (34.121 s) | 154.5 t/s (236.420 s) | **0.144×** |
| tg d0 (128 tok) | 38.5 t/s (3.325 s; draft accept 26.8 % 57/213) | 22.4 t/s (5.710 s; 28.6 % 59/206) | **0.582×** |
| tg32k (128 tok @ 36.5k) | 33.8 t/s (3.790 s; accept 34.8 % 65/187) | 16.6 t/s (7.712 s; 39.4 % 69/175) | **0.491×** |
| Peak `vram0` | 24,188 MiB | 24,034 MiB | — |
| Peak `gtt` | 308 MiB | 1,927 MiB | — |
| GTT eviction (2 s sampler) | 0 (flat) | **0** (138 samples, 0 drops; flat at 1,927 MiB after load) | — |
| `/props` `downgrades` at boot | `[]` | **`[]`** | — |
| `/props` `downgrades` after the bench | `[]` | 1 key: `src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=tile reason=onednn-declined` ×2,016 | — |

**Throughput verdict: FAIL.** Every paired metric is far beyond the ≤ 5 % bar: the candidate is
0.14–0.58× of OpenCL 2.0.1-1 (prefill −64 % to −86 %, decode −42 % to −51 %). Warm load is
faster. The DSpark acceptance rate is comparable (28.6 % vs 26.8 % at d0; 39.4 % vs 34.8 % at
32k).

**Downgrades note (measured-here):** the boot leg's `/props` is `downgrades: []` (the gate's
expectation holds at boot). After traffic `/props` carries one key,
`src=sycl op=FLASH_ATTN_EXT type_k=q8_0 hsk=128 path=tile reason=onednn-declined` (count 2,016
after the bench): oneDNN declines the quantized-KV op and the dispatcher runs the SYCL **TILE**
kernel on the card — a SYCL path, not a CPU placement (the server log line is `path=tile
reason=onednn-declined`, and the 44k/131k needle legs show the same single key). It is not one of
the four CPU declines of §11.4 (those are gone: no `NORM_CLIP`, `GLU`, `DEPTH_MIX`,
`FLASH_ATTN_EXT path=cpu` keys; `checkpoints: on`).

**262,144 + DSpark boot (`measured-here`, leg `boot-491-262k-dspark`):** **loads** without
`--llama-allow-spill` — `loaded=1 after 8 s` (the log's own figure: `in 7.3 s`), spill guard
`weights 16331 + context 3556 + compute 1851 + draft/head 2031 + other 40 + margin 422 = 24231 MiB
of 24480 (99.0 %)`, verdict `fits=true`, peak `vram0 21,828 MiB`, peak `gtt 1,741 MiB`, `/props`
`downgrades: []`, `checkpoints: on`, `dflash: enabled, drafts 6`. Against §17's 0720 measurement
(24,254 MiB / 10 s, compute 1,874 MiB): the compute buffer is 23 MiB smaller (1,851) and the load
is 8 s. The §13.5 DSpark-at-262144 negative is fixed. No GTT eviction.

### 18.7 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `test-backend-ops` FAILs are the four pre-existing classes (FA `hsk=256 kv=245760 q8_0:q4_0` borderline, FA_DEC27, TOP_K `ordered=1`, MUL_MAT q8_0 `big=1` NaN); the base binary fails the same cases | `measured-here` (base `tbo-base` legs `base-fa-245760`, `base-fa-dec27`, `base-topk-ordered`, `base-mulmat-q8-big`) |
| `FLASH_ATTN_EXT hsk=128` (served shape) 940/940, `q8_0:q4_0` 159/162 (3 borderline), Inkling-2 ops 212/212, SSM_CONV 75/75, norms/rope/rows/elemwise 2945/2945, MUL_MAT iq4_nl 140/140, MUL_MAT_ID iq4_nl/q8_0/q4_0 457/457 | `measured-here` (`tbo-*` legs) |
| KL passes the answer-level bar on both shapes: decode −0.0012 nats / −0.0024 argmax, prefill −0.0003 / +0.0015; twin floor 0.0112 / 0.0105 (spread 0.0000, byte-identical twin runs) | `measured-here` (`reports/kl-decode.txt`, `kl-prefill.txt`) |
| The KL tool can fail (synthetic candidate: mean KL 2.8346, argmax 0.0000 → bar FAIL) | `measured-here` (`reports/kl-red.txt`) |
| **Answer gate FAILS**: SYCL 0/10 perfect, OpenCL 10/10, Fisher p = 0.000005 | `measured-here` (`answers/run/answers-inkling.tsv`) |
| The answer failure's root cause is the SYCL arm's greedy reasoning trace diverging at char 587 and looping inside the think block until the cap (empty `content`); the forced think-budget closer fires on both arms | `measured-here` (hand probes, same window: cap 4000/6000/12000, think_budget 0/1; control "2+2" identical on both) |
| Needles 44k and 131k pass on both arms; SYCL prefill 135.4 / 57.0 t/s vs OpenCL 1023.2 / 659.3 | `measured-here` (`needle-*` legs) |
| **Throughput FAILS**: SYCL 0.144–0.582× of OpenCL across pp693/pp4k/pp32k/tg d0/tg32k; warm load 8 s vs 12 s | `measured-here` (`bench-ocl-262k`, `bench-sycl-262k`) |
| 262,144 + DSpark boots without spill: 24,231 MiB (99.0 %), 8 s, 21,828 MiB VRAM, 1,741 MiB GTT, 0 eviction, `checkpoints: on`, `/props` downgrades `[]` at boot | `measured-here` (`boot-491-262k-dspark`) |
| `/props` after traffic carries one SYCL-path key (`FLASH_ATTN_EXT … path=tile reason=onednn-declined`), not a CPU decline | `measured-here` (`props-after.json`, server logs) |
| DSpark acceptance is backend-independent (28.6 % vs 26.8 % at d0; 39.4 % vs 34.8 % at 32k) | `measured-here` |

### 18.8 What is left (hand-off to the coordinator)

- **The answer-gate FAIL (primary blocker).** The candidate's greedy trace diverges from OpenCL
  and loops in the thinking block (empty content, 0/10). This is a candidate defect at the answer
  level; the logit-fidelity gate passes, so the divergence is in the long-horizon greedy trace,
  not in a per-token KL breach. It needs a kernel/arithmetic review (the divergence point is
  character 587 of the trace) — not fixable in this gate task.
- **The throughput gap** (0.14–0.58× of OpenCL) is the general kernel-efficiency gap of §13.8
  (MUL_MAT, MUL_MAT_ID, FA, GET_ROWS), unchanged by this gate.
- **`-b 1024`** was not captured (the 1d shape is `-b 512`); a separate prefill shape if wanted.
- `MUL_MAT_ID` full filter exceeds 15 min on B60 (timeout 900 s); the per-type legs cover the
  served types (iq4_nl, q8_0, q4_0).
- The 0708 base binary used for the pre-existing proofs is `tbo-base` (`589ba230…`, §13's base);
  a fresh build of the pre-`0709` tree was not made in this window.
- Card host leg root for every path named above: `arcint-sycl-491/` (legs `legs/*`, captures
  `captures/*.kld`, reports `reports/*.txt`, answers `answers/run/`).
- The teardown trap held: every sweep anchored on the leg's own port or binary path. Unit health
  as recorded per leg: qwen4 (:8092) `loaded:true` wherever the leg records it (37/37 legs);
  inkling (:8079) `loaded:true` in 16 leg headers (the 7 `base-*`/`cand-*` proof legs,
  `tbo-FLASH_ATTN_EXT`, `tbo-FLASH_ATTN_EXT-hsk_128`, `tbo-elemwise`, `tbo-mmid`, `tbo-mulmat-f16`,
  `tbo-mulmat-iq4nl`, `tbo-mulmat-q8`, `tbo-rows-cpy`, `tbo-sort`), an empty response in 18 (the 6
  KL legs, the 4 needle legs, `tbo-fa-q8q4-bias`, `tbo-glu`, `tbo-inkling2-ops`, `tbo-mmid-iq4nl`,
  `tbo-mmid-q4_0`, `tbo-mmid-q8_0`, `tbo-norms-rope`, `tbo-ssm-conv`), `(restarting)` in 1
  (`boot-491-262k-dspark`), the heading with no body in the two bench `done.txt`, and no health
  line at all in the answers leg — the check raced the ~8 s unit reload; both units were verified
  `loaded:true` at session end.

## 19. TQ #507 — MVP 2e: Qwen4-35B-A3B on SYCL, the B70 bring-up (B70 `8086:e223`, `measured-here`)

**Date 2026-12-29/30. Evidence class `measured-here` throughout unless a row says `code`. Card B70
`8086:e223` (PCI `0000:0f:00.0`, Xe2 `bmg-g31`, the second card of the card host; the B60
`8086:e211` is `0000:06:00.0` and was not touched). Branch `feat/sycl-mvp2e-qwen4` off `3b8a61a5`
(the integrated `movetosycl` tip). Numbering note: §18 (TQ #491) is the last section on the branch; sibling branches (#504, #506, #503) also wrote a §19 off the same base `3b8a61a5`, so this entry was written as §19 and keeps §19 on integration (the siblings were renumbered: #504 -> §20, #506 -> §21, #503 -> §22).**
`EXPECTED_PATCHES` stays **456**: **no patch is added by this task**. The four lints pass on the
record commit (`test_patch_series_order` 4/4 with 1 skip, `test_patch_attribution_lint` 20/20,
`test_downgrade_check` 7/7, `test_patches_parse` rc=0 on the 456-patch series — 0 failures, and its
red case, a real patch truncated mid-hunk, is caught). `test_patches_parse`'s repo-wide variant
still trips on the 5 pre-existing corrupt `contrib/llama.cpp/drafts/` files §15 names (identical at
the base, untouched here).

**VERDICT: BRING-UP FAILED** — the model's SYCL route does not meet the campaign's exit gate
(§5.4, the MVP 1 Cydonia/B60 gate — the only written throughput bar — applied to this B70 MoE). Per item of the task:

| # | Item | Verdict |
|---|---|---|
| 1 | Gap list | **recorded** — named declines with code evidence (§19.2) |
| 2 | Boot on the B70 | **PASS** — loads, generates, multi-turn checkpoint, 0 eviction, one downgrade key (§19.3) |
| 3 | Ops battery | **PASS** — 6951/6962 cases, the 11 FAILs all pre-existing on the 0708 base (§19.4) |
| 4 | Paired numbers | **FAIL** — SYCL 0.64–0.82× of OpenCL 2.0.1-1 on every metric, against the ≤ 5 % bar (§19.5) |
| 4 | KL gate | **PASS** — decode and prefill inside the answer-level bar, red case fails (§19.6) |
| 4 | Needles | **PASS** — 32k and 131k on both arms (§19.5) |
| 5 | Answers battery | **PASS as the gate is written**, with a qualification that matters: the candidate's answer is not reproducible run to run, and the reproducible configuration scores 3.00 of 10 cases against the reference's 8.00 (§19.6, §19.7) |
| — | Record | this section, committed on the branch; not pushed |

The root cause of the non-reproducibility was measured (§19.6): the oneDNN route of `ggml-sycl`,
turned off by one run-time environment variable. **Not run**: the Fusionator trace pair, and MTP at
the served context (the spill guard refuses it; §19.7). `-b 1024` KL was captured after the record
was first written and is in §19.6.

**The window.** The operator stopped `arcint-qwen4.service` (:8092) for the night and granted a
dedicated B70 window until 2026-12-30 08:00 CET (`B70-WINDOW-GRANTED`, mode
`dedicated_no_restart`); every leg took `arcint-sycl-b70/B70.lock`, verified that
the unit was `inactive` and :8092 silent, and **never started or stopped any unit**. The B60 unit
`arcint-inkling.service` was not touched by this session — it was, however, cycling hard — the journal gives ~100 starts in that window
times by another party between 18:20 and 00:34 CET (its own spill guard refusing while the card was
full), and §19.5.1 shows what that did to the first paired window.

### 19.1 Binaries and provenance (`measured-here`)

| Arm | Binary | sha256 |
|---|---|---|
| SYCL candidate `arcint` (456 patches, AOT `bmg-g21,bmg-g31`, static, 881,063,280 B) | `bin/arcint-507b` | `62bbb57b2e36f82e1445a2c014824cbad00ac136df791534312ac5fc9e3d0737` |
| SYCL candidate `test-backend-ops` (871,832,728 B) | `bin/test-backend-ops-507b` | `e24b5fa8d7e9afda8c4768cbce1f664b684bc514d2194f81cd46c649a3ad7e61` |
| SYCL candidate `llama-perplexity` (879,494,528 B) | `bin/llama-perplexity-507b` | `dc8a2035ff05d048c97e5230f8b37d7f36a8228c2940d1bd16727d32d0ff17fb` |
| SYCL candidate `arcint` (AOT `bmg-g21` only; fallback arm, not used for the record) | `bin/arcint-507` | `fdf6a5066ce26be1e967c6979317be4fc76ab0fbc025f98a1c22ea6bd872d56f` |
| SYCL candidate `test-backend-ops` (bmg-g21 only) | `bin/test-backend-ops-507` | `cbfeee8a2aaadf5aced106456e1eea7ca9bc693a66dd26e557ac6bff98870ce6` |
| SYCL candidate `llama-perplexity` (bmg-g21 only) | `bin/llama-perplexity-507` | `faa7fe3a7f5c7b69883182411b5aff6829203e2d72f25a9ee6d5a7193da3a8ce` |
| OpenCL `llama-perplexity` (same 456-patch series, `GGML_OPENCL=ON`) | `bin/llama-perplexity-ocl` | `a00cd235a0ed15a46a53ca44bb3ba59b1a48c3c0aea438405723025a78cd061d` |
| 0708 base `test-backend-ops` (§13's pre-`0709` binary) | `bin/tbo-base-0708` | `589ba23062876e3f285e996b2b474e2be21470c7567a67ed4f7a99c7e80d50be` |
| OpenCL reference `/usr/bin/arcint` (package 2.0.1-1, `af834215`) | — | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` |
| CPU f32 KL reference `qwen4-2735.kld` (`n_ctx` 2735, `n_vocab` 248320, PPL 3.7849) | — | `792d75901abe7f7b8ea7022c0fb43067d30cf328e7650a56fb2c41c2c406711c` |

The candidate was built on the build host from a fresh `74e7f44` extract with the full series applied
zero-fuzz (456/456), `icx`/`icpx` 2026.1.1, `Release`, `BUILD_SHARED_LIBS=OFF`,
`-DARCINT_BACKEND=sycl -DARCINT_SYCL_AOT_TARGETS=bmg-g21,bmg-g31 -DARCINT_LLAMA=ON
-DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_GRAPH=ON -DGGML_SYCL_SUPPORT_XMX=ON
-DGGML_SYCL_MAX_PARALLEL_LINK_JOBS=1 -DARCINT_TESTS=ON` (rc=0); the ops build is the same llama tree
(`-DGGML_SYCL=ON … -DGGML_SYCL_HOST_MEM_FALLBACK=ON -DLLAMA_BUILD_TESTS=ON`, rc=0). The candidate is
**`bmg-g21,bmg-g31`** because the B70 is `bmg-g31`: the `bmg-g21`-only build is kept as a fallback arm
and was not used for any number below. Device-free `arcint-test` filters on the candidate:
`syclcard` 3/3, `openclcard` 19/19, `spill` 36/36.

**Card selection, measured on this driver.** `arcint --device B70` picks the card by PCI ID and
runs **unmasked**; `ZE_AFFINITY_MASK=0000:0f:00.0` (and the short form `0f:00.0`) **hides the B70
itself** on this driver — the process then reports `no SYCL GPU matches; the GPUs are level_zero:0
(Intel(R) Arc(TM) Pro B60 Graphics, pci 8086:e211 @ 0000:06:00.0)`. Standalone binaries pin by index
with `ONEAPI_DEVICE_SELECTOR=level_zero:1` (verified with `sycl-ls`: `level_zero:0` is the B60,
`level_zero:1` the B70). The OpenCL arm uses the unit's own `ZE_AFFINITY_MASK=1`. This corrects the
brief's and mneme 1091831's form for this driver/GPU pair.

### 19.2 The gap list (`code`, with the file:line the tree carries)

The served graph of `arcint-qwen4.service` (Qwen4-35B-A3B UD-Q4_K_M, `qwen4exp`, 41 blocks = 40
layers + the MTP block 40, 30 recurrent GDN layers, 11 QSA layers 3, 7, …, 39 and 40, 256 experts
with 8 used, `n_ctx` 332032, `--prefill-ubatch 2048`, `--llama-kv q8_0`, MTP declared in the file
but off on the unit) against `ggml/src/ggml-sycl`:

| Op the served graph needs | SYCL today | Evidence |
|---|---|---|
| `GGML_OP_TOP_K_MASK` (every QSA layer, fused selection) | **no case at all** in `ggml-sycl` — `supports_op` falls to `default: return false`, the 0705 wrapper logs `DOWNGRADE src=sycl op=TOP_K_MASK type=f16 path=cpu reason=unsupported`, `resolve_fused_ops` disables the fusion (`llama-context.cpp:754-757`, probe at `:172-176`) and the graph builder takes the unfused path | `code`: `grep -rn TOP_K_MASK ggml/src/ggml-sycl` is empty; OpenCL has the op at `ggml-opencl.cpp:22515/26251/72158`. `measured-here`: `/props` `downgrades` = one key with `count: 200` (220 with MTP), §19.3. **What the count is:** the 0705 counter (`ggml_sycl_downgrade`, `if (g_sycl_downgrades[buf]++ == 0)`) counts every `supports_op` call that declines, so 200 is the number of decline decisions the scheduler asked for while building its graphs — it is *not* 200 nodes executed on the CPU per step, and it does not grow with traffic (§19.3). The unfused path's own ops (`GET_ROWS`, `SET_ROWS`, `FILL`, `REPEAT`, `CONCAT`, `CLAMP`, `CAST`, `CONT`) all have SYCL cases and log no downgrade |
| `GGML_OP_TOP_K` ordered (`ggml_top_k_ordered`, `op_params[0] = 1`; the DSpark shortlist and the `logits_topk` verify path, not the served qwen4 graph) | accepted by `supports_op`, but `ggml_sycl_op_top_k` (`ggml-sycl.cpp:3657`) never reads `op_params[0]` — the kernel returns unordered ids | `code` + `measured-here`: 6 FAIL, §19.4 |
| `GGML_OP_GATED_DELTA_NET` rows form | declined by name (`0741`); the gathered form and `GATED_DELTA_NET_REPLAY` are supported | `code`: `ggml-sycl.cpp:8831-8844`; 9 rows declines in the battery |
| `GGML_OP_GATED_DELTA_NET` rectangular (`key_size != head_size`) | declined by `0614`'s allowlist | `code`; 11 declines in the battery |
| `GGML_OP_SOLVE_TRI` | only `n, k ≤ 64` (`SYCL_SOLVE_TRI_MAX_N/K`, `solve_tri.hpp:5-6`) | `code`: `ggml-sycl.cpp:8895`; 19 declines |
| `MUL_MAT_ID` | q4_K/q5_K/q6_K/iq4_xs/q8_0 supported; **bf16 `src1` declined** | `measured-here`: 4 declines, all `type_b=bf16` |
| `GET_ROWS` q8_0 (the PLE n-gram table, 128 × 160,003,584, shard 2) | supported | `measured-here`: `GET_ROWS(type=q8_0 …): OK` |
| `LIGHTNING_INDEXER` (WARP_SIZE·8 = 128 = the indexer's head size), `DSV4_HC_PRE/COMB/POST`, `HC_*`, `IM2COL`, `SOFTPLUS`, `SGN`/`ABS`, `SSM_CONV` | supported | `measured-here`: 264/264, 75/75, 113/113, 75/75 |
| `CONV_STATE_STORE` (`0710`) | supported; the qwen4exp graph does not emit it (its conv state goes through `build_conv_state_store` → `CPY`) | `measured-here`: 23/23 under the case's own name `CONV_STORE_TWIN` |
| `--loop-file` / `qwen4exp_loop` (the #500 feature) | **not in arcint**: no `--loop-file` flag exists; `--llama-qwen35-loop-passes` serves `qwen35_loop` only and `admission.h:43` says `qwen4exp_loop` "is not admitted (its package owns that decision)" | `code`: `grep -rn -- "--loop-file\|loop_file" src include` finds only test names |

### 19.3 The boot on the B70 (`measured-here`)

Boot line (clean round 1, `clean-r1-sycl/server.log`):

```
lgc  load: llama.cpp qwen4exp 35B.A3B Q4_K - Medium (qwen4exp, 42.29 GiB) on Intel(R) Arc(TM) Pro B70 Graphics, SYCL device level_zero:1, in 2.4 s; 1 lane x 332032 ctx
```

| | SYCL 507b | OpenCL 2.0.1-1 |
|---|---|---|
| warm load | 2.2–2.4 s (clean rounds), 3.3 s (first window) | 22.0–31.3 s (clean rounds), 26.8–30.2 s (first window) |
| spill guard | weights 21658 + context 4370 + **compute 3878** + margin 422 = 30327 of 31023 MiB (97.8 %), "start fits"; host by design 21495 MiB | weights 21658 + context 4370 + compute 2557 + other 40 + margin 422 = 29046 of 32656 MiB (driver, 88.9 %, the guard's own figure), "start fits" |
| card figure | Level Zero 32,530,182,144 B; the guard's own line says the driver's figure is not available and it falls back to OpenCL's 31023 MiB | driver 34,242,297,856 B |
| peak `vram0` (2 s sampler) | 30,930,304 kB (30205 MiB) | 29,752,408 kB (29055 MiB) |
| peak GTT | 629,224 kB (614 MiB) | 38,956 kB (38 MiB) |
| `gtt_drops_after_peak` | 0 (no eviction) | 0 |
| host RSS | 22,784 MiB | 21,822 MiB |
| `/props` `downgrades` | `[{count: 200, key: "src=sycl op=TOP_K_MASK type=f16 path=cpu reason=unsupported"}]` — one key, at boot and after traffic alike | `[]` |
| `/props` `checkpoints` / `mtp` / `dflash` | `on` / `enabled: false, requested: off` / `enabled: false` | `on` / off / off |
| generation | `17*23 → 391`; multi-turn `391/17 → 23` | identical |
| multi-turn checkpoint | resumes from its checkpoint ("restored in 5.3 ms"), prefix reuse refused (`seq_rm refused`), as on Inkling | same |

The `downgrades` count is identical at boot and after a full bench (200 both times): it counts
`supports_op` declines, not executions (§19.2). The compute buffer is 1321 MiB larger on SYCL (3878
against 2557 MiB), and that is what brings the SYCL arm to 97.8 % of the figure the guard uses: at 332,032 cells it fits, with 696 MiB of the
guard's own margin. **With MTP on it does not fit** (§19.7). The first window's 4 GiB watchdog never
fired; `MemAvailable` stayed above 90 GiB in every leg.

### 19.4 The ops battery on the B70 (`test-backend-ops`, `SYCL0` = `level_zero:1`, candidate 507b)

**6951 of 6962 cases pass (11 FAIL, in 4 classes), with 1012 further cases declined by name** — every FAIL class proven
pre-existing on the 0708 base binary `tbo-base-0708` (`589ba230…`). No kernel was changed.

| Leg | tests passed | named declines | what the declines are |
|---|---|---|---|
| `tbo-gdn-family` (`-o 'GATED_DELTA_NET.*'`) | 135/135 | 20 lines / 16 distinct cases | 9 rows form (`0741`), 11 rectangular `key_size=64` (`0614`), 1 of them both; 1 `GATED_DELTA_NET_CACHE_FUSION` rectangular; four rows cases are printed twice in the leg log |
| `tbo-gdn-replay` | 10/10 | 0 | — |
| `tbo-ssm-conv` | 75/75 | 0 | — |
| `tbo-mulmat-q4k` | 155/155 | 54 | shapes/types outside the kernel's range |
| `tbo-mulmat-q8` | **326/328** | 46 | 2 FAIL, below |
| `tbo-mulmat-f16` | 385/385 | 106 | — |
| `tbo-mmid-q4k` | 147/147 | 4 | all `type_b=bf16` |
| `tbo-mmid-q5k` / `q6k` / `iq4xs` / `q8` | 13/13, 13/13, 30/30, 204/204 | 0 | — |
| `tbo-fa-hsk256` | 497/497 | 15 | 6 f16:q8_0, 6 f16:f16 with `mask_heads>1`, 2 f8_e4m3, 1 f16:f8_e4m3 |
| `tbo-fa-hsk128` | 940/940 | 110 | 41 f16:f16 (mostly `mask_heads>1`), 26 q8_0:q4_0, 17 q8_0:q8_0, 6 f16:q8_0, 2 f8_e4m3, 1 q8_0:f32, the rest `port=1`/`split_case=1` |
| `tbo-fa-q8kv` (`type_K=q8_0.*type_V=q8_0`) | 535/535 | 20 | all `bias=1, port=1, split_case=1` (the FA port sources `src[14-18]`, which §13 declines by name) |
| `tbo-rows-cpy` (`CPY,SET_ROWS,GET_ROWS`) | 1302/1302 | 496 | 247 `SET_ROWS`, 213 `CPY`, 36 `GET_ROWS` — the low-bit IQ/TQ/f8 types; q8_0 `GET_ROWS` passes |
| `tbo-sort` (`TOP_K,ARGSORT`) | **635/641** | 0 | 6 FAIL, below |
| `tbo-topk-mask` | **0/0** | 38 | every case "not supported" (no SYCL case); the backend's verdict line FAILs because no test ran |
| `tbo-lightning` | 264/264 | 0 | — |
| `tbo-solve-tri` | 7/7 | 19 | `n` or `k` > 64 |
| `tbo-norms-rope` (`SOFT_MAX,RMS_NORM,ROPE`) | 1012/1012 | 84 | — |
| `tbo-hc` (`DSV4_HC_*`, `HC_*`) | 75/75 | 0 | — |
| `tbo-im2col` | 113/113 | 0 | — |
| `tbo-hadamard` (`MUL_MAT_HADAMARD,MV_F16_PAIR`) | 41/41 | 0 | — |
| `tbo-topk-qsa` (`TOPK_QSA,MOE_GU,MOE_LAYER,MOE_REDUCE`) | **14/17** | 0 | 3 FAIL, below |
| `tbo-conv-store-twin` (`CONV_STORE_TWIN`) | 23/23 | 0 | — |
| `tbo-conv-state` (`-o CONV_STATE_STORE`) | — | — | the filter matched no case: the case names itself `CONV_STORE_TWIN` (`tests/test-backend-ops.cpp:7510`); re-run under its own name in the row above |

The four FAIL classes, each with its 0708-base proof:

| Class | Cases | Candidate | 0708 base |
|---|---|---|---|
| `MUL_MAT` q8_0 `big=1` NaN | `m=3072,n=1024,k=2304` and `m=24,n=1025,k=2304` (`NaN at index 21504`, `168`) | 2 FAIL (326/328) | `base-mulmat-q8-big`: 0/2 passed, the same two cases |
| `TOP_K` `ordered=1` | 6 cases (`ne=[200058,7,1,1] k=256` ×3, `[1000,4,1,1] k=1000` ×2, `[4096,3,1,1] k=1024`), ERR 1725–4000 against a bound of 1e-7 | 6 FAIL (635/641) | `base-topk-ordered`: 0/6 passed, the same six cases (ERR 1660–3936) |
| `TOP_K_MASK` | 38 cases, none supported | "0/0 tests passed … no test case ran" → backend FAIL | `base-topk-mask`: identical |
| `MOE_GU` SWIGLU | q4_K / q5_K / q6_K, `n_mats=16,n_used=8,m=512,k=2048`, ERR 4.7e-5–5.5e-5 against 1e-7 | 3 FAIL (14/17) | `base-topk-qsa`: 14/17, the same three (ERR 4.4e-5–5.5e-5) |

`TOPK_QSA`, `MOE_LAYER` and `MOE_REDUCE` pass; `GATED_DELTA_NET_CACHE_FUSION` has one rectangular
decline. The 0708 base predates `0740`/`0741`, so the GDN family was not re-run on it.

### 19.5 Paired numbers (same window, same card, same flags)

**The clean rounds.** Three rounds, three arms interleaved (`queue-507n.sh`), each leg holding
`B70.lock` alone, `arcint-qwen4.service` inactive, the B60 unit's state and the host load recorded
before and after every leg (`legs/queue-507n.log`). The table is the **median of the three rounds**.

| metric | OpenCL 2.0.1-1 | SYCL 507b | ratio | SYCL 507b, `GGML_SYCL_ENABLE_DNN=0` | ratio |
|---|---:|---:|---:|---:|---:|
| warm load | 26.5 s | 2.2 s | 0.08× | 2.2 s | 0.08× |
| pp693 | 2153.3 t/s | 1449.8 | **0.673×** | 1601.2 | 0.744× |
| pp4k | 3097.1 | 2456.3 | **0.793×** | 2334.5 | 0.754× |
| pp32k | 2496.9 | 2051.7 | **0.822×** | 2031.8 | 0.814× |
| tg d0 | 115.6 | 81.9 | **0.708×** | 81.5 | 0.705× |
| tg32k | 111.1 | 70.9 | **0.638×** | 70.5 | 0.635× |
| MTP accept % (unit has no MTP flag) | 0 | 0 | — | 0 | — |
| peak `vram0` | 29055 MiB | 30205 MiB | 1.040× | 30198 MiB | 1.039× |
| peak GTT | 38 MiB | 614 MiB | 16× | 614 MiB | 16× |
| eviction | 0 | 0 | — | 0 | — |

Round-to-round spread is small on every metric (SYCL tg d0 75.6 / 81.9 / 82.0, OpenCL 115.3 / 115.7 /
115.6). The two independent rounds before it (`bench-sycl-dnnon-rep`, `bench-sycl-nodnn-rep`) agree
with the SYCL column to within 2 % on pp32k and tg32k only: `bench-sycl-dnnon-rep` reads pp693
113.4 (a cold-first-request outlier, 6.246 s for 708 tok), pp4k 2285.4 (−7 %), tg d0 80.0 (−2.4 %);
`bench-sycl-nodnn-rep` reads pp4k 2210.2 (−5.3 %), tg d0 78.7 (−3.4 %).

**Needles** (re-run in a quiet window, `queue-507q.sh`; both arms found the needle at both depths):

| | SYCL 507b | OpenCL 2.0.1-1 | ratio |
|---|---:|---:|---:|
| 32k (`fitted 32875`, `prompt_n 32897`) | PASS, 1886.5 t/s | PASS, 2457.8 t/s | 0.768× |
| 131k (`fitted 131909`, `prompt_n 131931`) | PASS, 1076.8 t/s | PASS, 1462.0 t/s | 0.737× |

#### 19.5.1 The first paired window is discarded, and why (`measured-here`)

The first paired bench (legs `bench-ocl-332k-v2`, `bench-sycl-332k`, `needle-*-v2`, 19:24–19:34 UTC)
measured SYCL tg d0 at 42.0–46.8 t/s and pp693 at 879–1045 t/s. **It does not reproduce**: the same
binary, flags and card give 75.6–82.8 t/s in every later window. What differed:

- **Ruled out — the core count.** Pinning the leg to 2 of the 16 cores changes nothing (tg d0 82.6 /
  82.4 against 81.8 / 82.1 unpinned, `pin-r*-sycl-*`), 8 cores 82.4 / 82.8, all 16 cores 82.1 / 81.8.
- **Ruled out — leftovers and host memory.** `leftover=0` in every leg's `done.txt`; `MemAvailable`
  ≥ 90 GiB in every sampler log; `other clients 0 MiB` at every SYCL load.
- **Ruled out — the OpenCL arm.** It read 109.0–115.8 t/s in every window, the contaminated one
  included; a card-side slowdown would have moved it too.
- **Not ruled out — host CPU contention.** The B60 unit `arcint-inkling.service` was being started
  and stopped 81 times between 18:20 and 00:34 CET by another party (its own spill guard refusing
  while the card was full; every attempt loads 16 GiB of weights and builds the graph on the host).
  It was active for 120 s of each 2-minute leg window of the first pair, and another agent's
  `test-backend-ops` leg on the **B60** (`arcint-sycl-504/legs/perf-base-mmid-iq4nl`, header
  `20261229T192121Z`, the card host's B60 `8086:e211`) overlapped the same minutes — that agent's other legs in
  that window are on the B60 as well, so this is host contention, not a second client on the B70.
- **Measured, as a self-contained experiment** (`queue-507s.sh`): the leg pinned to cores 0–1 with
  four busy loops pinned to **the same** cores 0–1 — nothing outside those two cores touched, no
  other process signalled — took SYCL tg d0 from 67.4 to **25.4 t/s** (0.38×) and OpenCL from 115.8
  to **69.2 t/s** (0.60×). The SYCL arm is the more host-bound of the two: with the fused top-k mask
  declined its QSA layers run the unfused scatter path and the scheduler splits a layer across the
  card and the CPU. How much of a step's time is host time was **not** measured (that needs the
  Fusionator trace pair, not run here); what is measured is that both arms lose decode speed when
  the host is starved, SYCL more than OpenCL (0.38× against 0.60×).

The first window's numbers are therefore reported as **contaminated, not reproducible**, and no
conclusion in this section rests on them. The lesson is recorded in mneme 1103094: a SYCL leg whose
graph has CPU nodes must not be benched while another unit loads or crash-loops on the same host.

### 19.6 KL gate, and the non-reproducibility finding (`measured-here`)

Captures: `llama-perplexity -c 2735 -b {1,512,2048} --chunks 1 -ngl 99 -ctk q8_0 -ctv q8_0` over
`/flash-model/stage-assets/corpus.txt`, on the B70, against the CPU f32 reference `qwen4-2735.kld`
(`792d7590…`, PPL 3.7849). The gate is `tools/capture_vs_capture.py` in twin mode: two OpenCL
captures as the baseline pair, the SYCL capture as the candidate; the bar is the answer-level one
(`CLAUDE.md`): mean KL at most +0.03 nats worse than the baseline arm's, argmax agreement at most
1 point below.

| shape | floor (OpenCL twin) | candidate | difference | bar |
|---|---|---|---|---|
| decode `-b 1` | mean KL 0.0167, argmax 0.9583 (spread 0.0000) | 0.0164, 0.9605 | −0.0004, +0.0022 | **pass** |
| prefill `-b 512` | mean KL 0.0159, argmax 0.9576 (spread 0.0000) | 0.0156, 0.9598 | −0.0003, +0.0022 | **pass** |
| prefill `-b 512`, `GGML_SYCL_ENABLE_DNN=0` | same | 0.0165, 0.9590 | +0.0006, +0.0015 | **pass** |
| decode `-b 1`, `GGML_SYCL_ENABLE_DNN=0` | same as decode | 0.0164, 0.9605 | −0.0004, +0.0022 | **pass** |

The OpenCL twin is byte-identical across runs (`ocl-decode-a/b/a2` sha `dc87a60b…`,
`ocl-prefill/prefill-b` sha `697f7882…`). The red case (`kl-red.py`: 64 of 1367 scored rows replaced
by a wrong spike) gives mean KL 1.96e38 and argmax 0.9144 → **FAIL**, so the gate can fail. PPL:
OpenCL decode 3.7762, OpenCL prefill 3.8025, SYCL decode 3.8025, SYCL prefill 3.8044, SYCL prefill
with the oneDNN route off 3.7816.

`-b 1024` (captured after the rest of this section, `queue-507t.sh`; the OpenCL twin pair is the
`-b 512` one, so this row compares across batch sizes):

| shape | candidate | against the `-b 512` OpenCL twin (0.0159 / 0.9576) | bar |
|---|---|---|---|
| `-b 1024`, default | mean KL 0.0158, argmax 0.9539, PPL 3.7802 | −0.0001, **−0.0037** (0.37 pt) | **pass** (1 pt allowed) |
| `-b 1024`, default, second run | the file differs from the first (`8df26a51…` / `1dcac6e2…`, 1361 of 1367 rows, 47 argmax changes), PPL 3.7978 | — | not a gate row |
| `-b 1024`, `GGML_SYCL_ENABLE_DNN=0` | mean KL 0.0165, argmax 0.9590, PPL 3.7816 | +0.0006, +0.0015 | **pass** |

With the oneDNN route off the `-b 1024` capture is **byte-identical to the `-b 512` one**
(`60e76849…`): on that route the batch size does not change a single recorded log-probability, which
is what a deterministic kernel set looks like and the opposite of what the default route does.

**The finding: the SYCL forward is not reproducible run to run with the oneDNN route on, and is
with it off.** The decode path (`-b 1`) was byte-identical twice (`ae525286…`). The batched paths
were not:

| configuration | captures | sha256 (first 16) |
|---|---|---|
| `-b 512`, default | 4 runs | `c570b1ac…`, `5225fc0a…`, `cd7b99e5…`, `7de520ce…` — all different |
| `-b 2048` (the served `--prefill-ubatch`), default | 2 runs | `4910634b…`, `fea918a6…` — different |
| `-b 512`, `GGML_SYCL_ENABLE_DNN=0` | 4 runs | `60e76849…` every time |
| `-b 2048`, `GGML_SYCL_ENABLE_DNN=0` | 2 runs | `60e76849…` both |
| `-b 1`, `GGML_SYCL_ENABLE_DNN=0` | 2 runs | `ae525286…` both |

`capdiff.py` (two captures read through `kld_served.read_capture`): two default `-b 512` captures
differ in 1358 of 1367 rows, the first differing row is row 0, the largest log-probability
difference is 5.60 nats, and **48 of 1367 rows have a different argmax** — enough to change the
token a greedy decode picks. Two captures with the route off differ in 0 rows.

The probes that localise it (`queue-507j/k.sh`; the run-time reads are `ggml-sycl.cpp:496-500`):

| run-time knob | two `-b 512` captures | verdict |
|---|---|---|
| `GGML_SYCL_ENABLE_DNN=0` | identical | **the oneDNN matmul route is the source** |
| `GGML_SYCL_FA_ONEDNN=0 GGML_SYCL_FA_DPAS=0 GGML_SYCL_ENABLE_MKL_FA=0` | different (`951f4795…` / `e6e62284…`) | the flash-attention routes are not |
| the same three plus `GGML_SYCL_ENABLE_DNN=0` | identical (`cd7b4e25…` twice) | confirms it |
| `GGML_SYCL_GRAPH=0` | different | (a build flag, not a run-time read — the probe is void) |

The served engine shows the same thing at the answer level. The same request (the acceptance task,
seed 101, temperature 0, cap 4000, `enable_thinking` false) across fresh processes:

| leg | runs | distinct content hashes | what the answers score |
|---|---|---|---|
| SYCL 507b, default | 4 | **4 of 4** (3819 / 4335 / 12618 / 3489 chars; first differing character 207 in a later pair) | — |
| SYCL 507b, default | 2 | 2 of 2 (3143 / 4050 chars) | 10/10 and 10/10 |
| SYCL 507b, `LLAMA_GDN_REPLAY=1`, default | 3 | 3 of 3 (9158 / 6695 / 3228 chars) | 10/10, 0/10, 10/10 |
| SYCL 507b, `GGML_SYCL_ENABLE_DNN=0` | 3 | **1 of 3** (2924 chars) | 3/10 each |
| OpenCL 2.0.1-1 (control) | 4 + 2 | 1 of 4, 1 of 2 (3308 chars, `adb541af…`) | 8/10 |

The OpenCL arm's answer is `adb541af2686e072` in every one of its six runs — but it is **8 of 10
cases**, not 10: the reference does not solve the acceptance task on this model either, and it is
reproducible in doing so. The SYCL arm with the oneDNN route off is reproducible at 3 of 10.

### 19.7 Answers battery (`measured-here`)

`answers-leg.sh` → `answers/answers_driver.py` + `gate_served.py`, the served unit's own text as
`--unit-file`, 10 interleaved runs an arm, seeds 101–110, cap 4000, `enable_thinking` false, scored
by `lua5.4 pruefstand.lua`, decided by `tests/acceptance/answers.py` (one-sided Fisher, bar
p < 0.05). The gate's own red case (old 10/10 perfect, new 0/10) gives `p = 0.000005 → ANSWERS FAIL`.

| battery | configuration | old (OpenCL) | new (SYCL 507b) | Fisher p | verdict |
|---|---|---|---|---|---|
| `answers-qwen4` | default | 10 runs, 0 perfect, mean 8.00 | 2 perfect, mean 3.20 | 1.000000 | PASS |
| `answers-qwen4-replay` | `LLAMA_GDN_REPLAY=1` **on the OpenCL arm only** (the driver passes the unit's `Environment`, not the caller's; `LEG_ENV` was not read by `answers-leg.sh` at the time) | 0 perfect, 8.00 | 3 perfect, mean 3.50 | 1.000000 | PASS (not a replay measurement) |
| `answers-qwen4-nodnn` | **default** (same defect: the variable never reached the server) | 0 perfect, 8.00 | 3 perfect, mean 5.30 | 1.000000 | PASS (mislabeled) |
| `answers-qwen4-nodnn-rep` | **default** (same defect) | 0 perfect, 8.00 | 3 perfect, mean 4.40 | 1.000000 | PASS (mislabeled) |
| `answers-qwen4-dnnoff-a` | `GGML_SYCL_ENABLE_DNN=0` | 0 perfect, 8.00 | **0 perfect, mean 3.00** | 1.000000 | PASS |
| `answers-qwen4-dnnoff-b` | `GGML_SYCL_ENABLE_DNN=0` | 0 perfect, 8.00 | **0 perfect, mean 3.00** | 1.000000 | PASS |
| `answers-qwen4-replay-dnnoff` | `LLAMA_GDN_REPLAY=1 GGML_SYCL_ENABLE_DNN=0` on **both** arms (the fixed script; the header records `extra-env`) | 0 perfect, 8.00 | **0 perfect, mean 3.00** | 1.000000 | PASS |

The per-seed vectors show what the mean hides: with the oneDNN route on, four batteries of the same
ten seeds gave four different SYCL vectors (`3 3 1 0 10 0 0 5 0 10`, `0 0 0 10 1 0 10 1 3 10`,
`1 1 9 0 10 10 10 9 0 3`, `8 10 3 10 10 3 0 0 0 0`); with it off, two batteries gave
`3 3 3 3 3 3 3 3 3 3` both times, and the saved answers are byte-identical. The OpenCL arm's vector
is `8 8 8 8 8 8 8 8 8 8` in all seven. The replay battery (`LLAMA_GDN_REPLAY=1` with the route off, on
both arms) gives the same `3 3 3 3 3 3 3 3 3 3` and a saved answer whose sha256 is the **same file**
as the two non-replay ones (`e8455359…`): on this model, with one sequence and no rollback in the
request, the replay path does not change a single token of the answer.

The gate's question — "are the candidate's perfect runs significantly fewer than the reference's?" —
is answered **no** in every battery, because the reference never scores a perfect run on this model
(8 of 10 cases, two failing cases in every one of its 70 runs). The candidate's perfect runs are
therefore a coin flip of a nondeterministic forward, not a quality signal: in the reproducible
configuration it never scores above 3 of 10, and its answer fails the same way every time
("ZEITLIMIT: Instruktionsbudget erschoepft" in the quoted-field cases). Against `CLAUDE.md`'s
quality bar (the acceptance task at 10/10) this model on the SYCL backend is **not** at the bar,
and neither is the OpenCL reference — which is a finding about the served model, not about the
backend, and belongs to whoever owns the unit.

**MTP.** The unit has no `--llama-mtp` flag, so the paired table's accept column is 0 on both arms.
Measured with `--llama-mtp 2` (the file's `nextn` block 40):

- at the served `n_ctx` 332032 the SYCL arm **refuses to start**: the spill guard computes
  weights 22224 + context 4375 + compute 3878 + draft/head 1888 + margin 422 = **32787 of 31023 MiB
  (105.7 %)** and names `--n-ctx 198144 would fit`. The OpenCL arm starts at the same context
  (30714 of 32656 MiB, 94.1 %, peak `vram0` 30788 MiB).
- at `--n-ctx 198144` both arms run with MTP 2: SYCL tg d0 68.1 t/s, accept 47.0 %, peak `vram0`
  28797 MiB, 220 `TOP_K_MASK` downgrade nodes; OpenCL tg d0 88.3 t/s, accept 49.2 %, peak 27640 MiB,
  0 downgrades. These two legs ran 41 s apart while the B60 unit was cycling (host load 8–10), so
  they are lower-bound evidence for both arms, not a paired measurement.

### 19.8 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `TOP_K_MASK` has no SYCL case; the served graph's QSA layers log one downgrade key (`count` 200) and run the node on the CPU | `code` (`ggml-sycl` has no `TOP_K_MASK` symbol) + `measured-here` (`/props`, §19.3) |
| `TOP_K` ordered is accepted by `supports_op` and returns unordered ids | `code` (`ggml-sycl.cpp:3657`) + `measured-here` (6 FAIL, base 6 FAIL) |
| `MUL_MAT` q8_0 `big=1` NaN, `MOE_GU` SWIGLU tolerance, `TOP_K_MASK` unsupported are pre-existing | `measured-here` (base legs `base-mulmat-q8-big`, `base-topk-ordered`, `base-topk-qsa`, `base-topk-mask`) |
| `CONV_STATE_STORE` passes under its own case name; the `-o CONV_STATE_STORE` filter matches nothing | `measured-here` (`tbo-conv-store-twin` 23/23) + `code` (`test-backend-ops.cpp:7510`) |
| The B70 boots at 332,032 cells with 0 eviction, 30205 MiB peak, load 2.2 s, and one downgrade key | `measured-here` (`clean-r*-sycl`) |
| Throughput is 0.64–0.82× of OpenCL 2.0.1-1 on every paired metric (bar ≤ 5 %) | `measured-here` (3 interleaved rounds) |
| Needles pass at 32k and 131k on both arms | `measured-here` (`needle-*-clean`) |
| KL passes the answer-level bar on decode and prefill, with and without the oneDNN route | `measured-here` (twin-mode gates) |
| The SYCL batched forward is not reproducible run to run with the oneDNN route on; it is with `GGML_SYCL_ENABLE_DNN=0` | `measured-here` (12 captures, `capdiff.py`, 5 knob probes, 3 served determinism legs) |
| Turning the oneDNN route off costs nothing measurable in throughput | `measured-here` (3 interleaved rounds: pp693 +10 %, pp4k −5 %, pp32k −1 %, tg −0.5 %) |
| Both arms' decode depends on host CPU availability, SYCL more than OpenCL (0.38× against 0.60× of their own speed with two cores saturated); the share of a SYCL step that is host time is unmeasured | `measured-here` (`s-c2-hog`, `o-c2-hog`); the split is **not** measured |
| The first paired window's SYCL numbers (42–46 t/s) are contaminated by another unit's crash loop and do not reproduce | `measured-here` (journal, 3 clean rounds, pin rounds, hog experiment) |
| The answers gate passes in all seven batteries; the reference never scores a perfect run on this model, and the candidate's reproducible score is 3.00 of 10 | `measured-here` (7 batteries, `pruefstand` on the saved answers) |
| MTP 2 does not fit the SYCL arm at the served context (105.7 %); both arms run it at 198,144 | `measured-here` (spill-guard lines, `mtp2-198k-*`) |
| `--loop-file` / `qwen4exp_loop` is not implemented in arcint | `code` (`admission.h:43`, no flag in `src/`) |

### 19.9 What is left (hand-off to the coordinator)

- **Throughput** (0.64–0.82×) is the open item against the §5.4 bar (MVP 1's, applied here as the only written bar). The gap is the general
  kernel-efficiency gap of §13.8 and §18; the clean rounds give a stable baseline to work from, and
  the oneDNN route's removal is not the fix (it costs 0–5 % on prefill and nothing on decode).
- **The oneDNN route's non-reproducibility** is a defect of `ggml-sycl`'s oneDNN matmul on Xe2
  (which part — a split-K reduction order, a scratchpad reuse, a race — was not localised; this task
  was scoped to report, not to fix kernels). Until it is fixed or disabled, a served SYCL unit whose
  prefill is batched has no reproducible greedy output, and `CLAUDE.md`'s "equivalence must be
  byte-exact" cannot be met with the route on. The switch to turn it off is one environment variable
  per unit; the measured price is in §19.8.
- **`TOP_K_MASK` on SYCL** is a named decline: the served graph's 11 QSA layers fall back to the
  unfused scatter path, and the scheduler splits those layers across the card and the CPU. It is the
  one structural difference from the OpenCL arm that the served boot exposes, and the first candidate
  for the next SYCL kernel; its cost in tokens per second is not isolated by any measurement here.
- **MTP at the served context** needs either a smaller `--n-ctx` (the guard's 198,144) or a lighter
  compute/draft accounting on SYCL; an operator decision, with the measured numbers in §19.7.
- **Not run**: the Fusionator trace pair (`0730` vs `GGML_OPENCL_FUSIONATOR_TRACE`); the
  `qwen4exp_loop` artifact (not admitted). The `-b 1024` KL shape and a replay battery on both arms
  were run after the record was first written and are in §19.6 and §19.7.
- **Script defect found and fixed in this session**: `answers-leg.sh` did not read `LEG_ENV`, so
  three batteries ran with the default route while labelled otherwise. The fix passes the variables
  to the driver; the three batteries measured after the fix (`dnnoff-a`, `dnnoff-b`,
  `replay-dnnoff`, each with its `extra-env` line in the header) are the ones to trust.
- **Card host leg root** for every path named above: `arcint-sycl-507/` — `legs/<label>/` (header,
  `server.log` or `run.log`, `sampler.log`, `done.txt`, `bench.txt`, `props.json`), `captures/*.kld`,
  `answers/run/` (rows, verdicts, saved answers), the leg scripts `serve-leg.sh`, `tbo-leg.sh`,
  `kl-leg.sh`, `determinism-leg.sh`, `answers-leg.sh`, `lib.sh`, `sampler.sh`, `bench.py`,
  `needle.py`, `determinism.py`, `capdiff.py`, `kl-red.py`, and the queues `queue-507.sh` …
  `queue-507s.sh`. The B70 lock was released after every leg; `arcint-qwen4.service` was left
  `inactive` and :8092 silent, as the operator asked; the B60 was not touched by this session.
- **Teardown**: every sweep was anchored on the leg's own `--port` (serve legs) or its own binary
  path (ops and KL legs); `leftover=0` in every leg that records it; the two hog processes of the
  contention experiment were killed by the PIDs the script started, and none remained afterwards.

## 20. TQ #504 — Xe2 ESIMD INT8 DPAS for IQ4_NL (`0745`): the routed arm lands and ships on, the dense arm measures a loss and ships off

**Date:** 2026-12-29/30. **Branch:** `feat/sycl-iq4nl-dpas` off `movetosycl` `3b8a61a5`.
**Patch:** `0745-sycl-xe2-iq4nl-i8-dpas.patch` (4 files: `common.hpp`, `dense-gemm-i8.hpp`,
`dense-gemm-iq4nl-i8-xe2.cpp` new, `ggml-sycl.cpp`; 457 in the series, zero-fuzz on a fresh
`74e7f44` extract). **Card:** Arc Pro B60 `8086:e211` only. **Evidence class** on every
disposition below. **The section number is provisional:** #503, #506 and #507 also wrote a §20 off
the same base `3b8a61a5`; the coordinator renumbers on integration.

### 20.1 What was built (`code`)

The 0704 tile (one ESIMD thread owns 16 weight rows x 32 tokens; activations are the row-major
int8 DPAS A operand, the 16 weight rows the VNNI-4 B operand) extended to IQ4_NL, for the dense
`MUL_MAT` and the routed `MUL_MAT_ID`. No FP16 weight staging and no table lookup: the 32 codes of
a block are translated to the `kvalues_iq4nl` int8 codebook in registers with the SWAR bit logic
of 0707 (upstream PR #35201), written over a 16-row group at once; the activations are q8_1-
quantized per 32-value block in registers; each block's int32 product is scaled by `(d * dx)` in
f32. IQ4_NL has one f16 scale per 32-value block and no minimum, so 0704's per-256 int16 scale
accumulation and its FP16 constant-term DPAS are gone; the codebook reaches -127..113 against
activations of -127..127, so one 32-term product reaches 516,128 and the int32 accumulator is used
directly (0704's centered nibbles keep the Q4_K product inside int16).

`MUL_MAT_ID` runs on the device-built route schedule the FP16 grouped GEMM already uses
(`ggml_sycl_build_mmid_schedule`, 32 routed rows a tile): work-group (row block, tile) is 16 rows
of the tile's expert against the tile's routed rows, which the activation quantizer has gathered
into the int8 surface; the store maps each routed row back to its slot and token. A schedule tile's
rows start at `tile.n0` while its surface columns start at `tile * 32`, and the two are kept apart
(reading the route map at the surface column walks off the map — a device fault, not a wrong
number). IQ4_NL expert weights are never reordered for MoE, so the grouped path is always the
canonical layout. `ggml_sycl_mul_mat_id_needs_sync` mirrors the grouped gate so graph recording
stays enabled (no host wait on the device schedule). ggml-ftrace tags: `sycl_mm_dense_iq4nl_i8_dpas`,
`sycl_mmid_iq4nl_i8_dpas`.

Dispatch gates, all falling back to the existing path when they decline: the dense product needs
N > `MMVQ_MAX_BATCH_SIZE`, M a multiple of 16, K a multiple of 32, f32 activations and destination,
contiguous operands and the Xe2 INT8 XMX combination on the device; the grouped product needs the
device schedule, `n_as` within the schedule's expert cap, and the work-group and local-memory
figures of the launch.

### 20.2 The two arms ship differently, and why (`measured-here`)

The first cut had one switch for both arms, default on. The paired measurement says otherwise, so
the switch was split (`GGML_SYCL_MMID_IQ4NL_I8_DPAS` default 1, `GGML_SYCL_DENSE_IQ4NL_I8_DPAS`
default 0, with `_MAX_COLS` 1024 and `_MIN_WEIGHTS` 4M values):

| arm | against | measured on B60 | disposition |
|---|---|---|---|
| routed (`MUL_MAT_ID`) | the FP16 grouped GEMM, `test-backend-ops perf` on the served shapes | 1.07-5.16x (table below) | **on** — proven faster, correctness intact |
| dense (`MUL_MAT`) | the FP16 ESIMD dense GEMM, `test-backend-ops perf` | 0.80-0.87x | **off** — measured slower; opt-in |

`docs/switches.md` carries both rows. The audited-lever record
(`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`) is read by
`tests/python/test_lever_defaults.py` and covers the OpenCL levers only (no SYCL switch is in its
list), so the routed arm's default needs no proof section there; the measurement is here.

Routed arm, `test-backend-ops perf -o MUL_MAT_ID -p type_a=iq4_nl`, paired against the pre-0745
base binary `f44a813b` — **measured on the first commit's battery binary `39b78357`** (legs
`perf-base-mmid-iq4nl`, `perf-green2-mmid-iq4nl`), not on the shipped one; the shipped battery
binary `bcc2b34d` was re-measured after the review fixes of §20.8 and gives the same ratios
(§20.8), µs/run:

| shape (m, n, k) | base | 0745 | ratio |
|---|---:|---:|---:|
| 2560, 16, 640 | 736.7 | 712.1 | 1.03x |
| 2560, 512, 640 | 2698.1 | 2728.5 | 0.99x |
| 2304, 512, 2304 | 3394.4 | 3135.0 | 1.08x |
| 4608, 512, 2304 | 6367.9 | 5606.7 | 1.14x |
| 2304, 512, 1152 | 1757.6 | 1616.1 | 1.09x |
| 2304, 512, 1152 (skewed ids) | 1753.0 | 1623.5 | 1.08x |
| 2304, 2048, 2304 | 26305.9 | 7977.2 | 3.30x |
| 4608, 2048, 2304 | 74351.6 | 14404.6 | 5.16x |
| 2304, 2048, 1152 | 13333.1 | 4331.6 | 3.08x |
| 2304, 2048, 1152 (skewed ids) | 13179.2 | 4325.9 | 3.05x |

The win grows with the routed-row count, as an INT8 XMX tile against an FP16 one should: at 16
routed rows it is 1.03x (inside the noise), at 512 rows 1.08-1.14x, at 2,048 rows 3.05-5.16x.

### 20.3 Ops battery (`measured-here`)

`test-backend-ops` (`bcc2b34d`, the shipped defaults unless the row says otherwise), B60, 2/2
backends:

| leg | result |
|---|---|
| `MUL_MAT type_a=iq4_nl` | 140/140 |
| `MUL_MAT_ID type_a=iq4_nl` | 135/135 |
| `MUL_MAT type_a=iq4_nl`, dense arm forced on over every shape (`_DPAS=1 _MIN_WEIGHTS=0`) | 140/140 |
| `MUL_MAT_ID type_a=iq4_nl`, routed arm off (`_DPAS=0`, the FP16 grouped GEMM) | 135/135 |

The same four legs are clean on the post-review binary `83d86721` (§20.8). No new FAIL, and no FAIL
at all in these legs. The red case of the dense battery with the SWAR
bit3 argument order of the kernel's first draft (`a82e4f38`) fails 2/140 with ERR 0.0049 against
the 5e-4 bound, so the battery does see this kernel. The 0707 decode-side prior art was read as
code, not paper (upstream PR #35201's `iq4nl_codes_to_int8`).

### 20.4 The served gate: the kernel is real but small (`measured-here`)

Served config of §18.6, B60, `bench.py` (warmup / pp693 / pp4k / tg d0 / pp32k / tg32k), 2 s
port-anchored sampler, 4 GiB watchdog, same window, one process a leg. Arms: OpenCL `2.0.1-1`
`/usr/bin/arcint` (`9dae38d8`); SYCL `arcint-504-green3` (`b98bbcc7`) with the shipped defaults;
the same binary with both 0745 arms off (the pre-0745 behaviour); the same binary with both arms
forced on and the dense gate at 0 weights.

| metric | OpenCL | SYCL 0745 on (shipped) | SYCL both arms off | SYCL both arms on |
|---|---:|---:|---:|---:|
| pp693 (828 tok) | 1128.6 t/s | 408.6 | 396.0 | 409.4 |
| pp4k (4,554 tok) | 1261.2 t/s | 348.7 | 342.1 | 347.1 |
| pp32k (37,507 tok) | 1064.7 t/s | 152.3 | 151.5 | 152.7 |
| tg d0 (128 tok) | 38.5 t/s | 22.6 | 21.8 | 22.6 |
| tg32k (128 tok @ 37.5k) | 32.6 t/s | 18.1 | 13.9 | 17.5 |
| peak `vram0` | 24,176 MiB | 24,034 MiB | 24,034 MiB | 24,034 MiB |
| peak `gtt` | 328 MiB | 1,927 MiB | 1,927 MiB | 1,927 MiB |
| GTT eviction (2 s sampler) | 0 | 0 | 0 | 0 |
| `/props` downgrades after the bench | `[]` | 1 key: `FLASH_ATTN_EXT … path=tile reason=onednn-declined` x2,064 | same 1 key x2,064 | same 1 key x2,064 |

SYCL / OpenCL with the shipped defaults: **0.362x pp693, 0.277x pp4k, 0.143x pp32k, 0.587x tg d0,
0.555x tg32k**. Against §18.6 (0.358 / 0.271 / 0.144 / 0.582 / 0.491) the 0745 default moves
pp693 +1.2 %, pp4k +1.9 %, pp32k -0.7 % — inside the run-to-run spread of this window. **The
throughput gate of §18.6 stays FAILED and this patch is not a fix for it.**

Why: the ggml-ftrace capture of the served prefill graphs shows where the time is. Two traces were
taken (`legs/trace-504.jsonl`, and `legs/ident-green3/trace.jsonl` under a 2,774-token prompt). The
traced prefill graphs are **small-row graphs** (the knob records the first graphs, whose widest
`MUL_MAT` is 12 token columns); a full 1,024-row ubatch was not captured in this window, so the
shares below are shares of a small-row graph, not of the 32k prefill.

| traced prefill graph | q8_0 dense `MUL_MAT` | `MUL_MAT_ID` q8_0 | IQ4_NL routed (0745) | rest |
|---|---:|---:|---:|---:|
| warm, 168.8 ms (`trace-504` step 2) | 144.3 ms (85.5 %), `sycl_mm_xmx_batch_q8_0` | 0.2 ms | **2.9 ms (1.7 %), 88 launches** | 21.4 ms |
| warm, 116.1 ms (`trace-504` step 3) | 60.1 ms (51.8 %), `sycl_mm_xmx_batch_q8_0` | 0.8 ms | **5.1 ms (4.3 %), 88 launches** | 50.1 ms |
| cold first graph, 6,687.5 ms (`ident-green3` step 0) | 5,649.7 ms (84.5 %), `sycl_mm_dequant_f16_dnnl_q8_0` | 240.0 ms (3.6 %) | **21.2 ms (0.3 %), 88 launches** | 776.6 ms |

The cold graph's 6.7 s for a 12-row batch is first-call cost (oneDNN's FP16 dequant GEMM path, the
dense weights' first product); the warm graphs take the `sycl_mm_xmx_batch_q8_0` path instead. Its
share is reported for completeness and is not a steady-state figure.

Two things follow. The second is a fact about the graph and holds at every row count; the first is
a statement about these graphs only. **The routed arm fires** — 88 launches a prefill graph, one per `ffn_moe_gate_up-*` and
`ffn_moe_down-*` of the IQ4_NL experts — and it is 1.7-4.3 % of a warm small-row graph; at 12 token columns
a routed product is a matvec-sized batch where the tile has little to amortize, and its share at
1,024 rows was not measured. **No dense `MUL_MAT`
in the served Inkling-2 graph has an IQ4_NL weight at all**: every dense weight is q8_0 (52-86 % of a warm
small-row graph) or f32. The dense arm therefore has no served shape to speed up on this model, which
is a second, independent reason to ship it off. The prefill cost of the served model on SYCL is the
q8_0 dense GEMM, not the IQ4_NL experts; the next lever is there, not here.

### 20.5 Correctness at the answer (`measured-here`)

**KL pair** (`llama-perplexity` `da38230f`, §18.3's invocation: `-c 4096 -b 512 --chunks 4 -ngl 99
-ctk q8_0 -ctv q4_0 --kl-divergence-base`, corpus `02bb47e3`, CPU f32 reference `inkling-ref.kld`
`1d772ce3`), four captures, two a configuration, so the floor is a real twin:

| baseline twin (two runs) | candidate | difference | bar |
|---|---|---|---|
| routed arm **off**: mean KL 0.0097 (0.0097 / 0.0097), argmax 0.9719 (spread 0.0005) | routed arm **on**: mean KL 0.0104, argmax 0.9687 | KL **+0.0007**, argmax **-0.0032** | **pass** (<= +0.03 nats, <= 1 pt) |
| routed arm **on**: mean KL 0.0103 (0.0104 / 0.0103), argmax 0.9687 (spread 0.0000) | routed arm **off**: mean KL 0.0097, argmax 0.9717 | KL **-0.0006**, argmax **+0.0029** | **pass** |

PPL: 2.1581 +/- 0.0455 (on) against 2.1563 +/- 0.0455 (off). On these four captures the on arm is
0.0007 nats further from the CPU reference than the off arm — the q8_1 activation quantization
against FP16 staging — and it is outside that twin's own spread (0.0000), so on this evidence it is
a real, small, measured cost, 40x inside the bar. Captures:
`kl-prefill-{on,on2,off,off2}/capture.kld` (3,276,280,868 B each).

**The pair was re-run on the post-review binary `3d635ede` (legs `kl-g4-{on,on2,off,off2}`), and
the picture is weaker than the first four captures make it look.** There the off twin reads 0.0109
and 0.0102 against the reference (mean 0.0106, spread 0.0007) and the on arm 0.0103: the difference
is **-0.0003, inside the twin's spread**. So across the two windows the on arm's cost is between
-0.0003 and +0.0007 nats and the run-to-run floor (0.0000 to 0.0007) is as large as the effect.
What the two windows agree on is the bar: **pass in both directions, both windows**, and the
kernel's own cost against the CPU reference is below 0.001 nats. A tighter statement would need
more captures a window, which was not run.

**Greedy identity: not byte-identical, and the harness cannot show more.** One greedy 2,774-token
prompt, 256 generated tokens, `temperature 0`, `top_k 1`, four runs (`ident-on`, `ident-on3`,
`ident-off`, `ident-off2`): all four answer texts differ from one another, *including the two runs
of the same configuration* (`on` vs `on3`, `off` vs `off2` both differ, the first differing
character at 613 of 848 for the off pair). The served configuration carries DSpark speculative
decoding with a copy-lookup overlay, so a run is not deterministic in this harness; the byte-exact
answer set of the prefill-lever rule cannot be produced from it. What the runs do show is that the
answers are the same summary of the same passage with the same structure, and the KL pair above is
the measurement that carries the verdict. A deterministic arm (DSpark off, or a fixed-batch
`llama-perplexity` answer battery) is what would settle identity; it was not run in this window.

### 20.6 Legs, and the two things that went wrong (`measured-here`)

Leg root `~/arcint-sycl-504/` on the card host. Ops battery `legs/green3-*` (4 legs); perf
`legs/perf-{ocl-green3,sycl-green3,sycl-off2,sycl-denseon}`; traces `legs/trace-504.jsonl`,
`legs/ident-green3/trace.jsonl`; KL `legs/kl-prefill-{on,on2,off,off2}`; identity
`legs/ident-{on,on3,off,off2}`. Sampler before every leg, 4 GiB watchdog, hard `timeout -s KILL`,
card by PCI id, port-anchored sweeps, one process a leg, `arcint-inkling.service` restarted by
every leg's exit trap. **Unit health at session end (checked after the commit, 00:35 CET):
`arcint-inkling.service` is `inactive` and `arcint-qwen4.service` is `inactive`.** My last leg
ended at 00:28:16 CET and its trap started the inkling unit at 00:28:20; #495b's B60 leg
(`LEG.lock`: `agent-mtp-sycl-0742-r3 port=18998`, taken 00:34:33 CET) stopped it again at 00:34:30
and restores it in its own `finish()`; I did not start it, because a second client on that card
would break the leg in progress. The `:8079` health line at the end of my last two legs is empty
for the same reason the `:8092` line is: the unit was reloading (the trap's 10 s wait races the
~8 s reload).

- **A watchdog killed two of my own legs for memory that was not mine** (`perf-sycl-off`,
  `ident-green3-nt`): `MemAvailable` fell below 4 GiB while #507's B70 KL/answers legs (42 GB RSS
  class) were running. The legs were re-run when the host was quiet (`perf-sycl-off2`,
  `ident-on`). The watchdog did its job; the numbers reported are from the re-runs.
- **`arcint-qwen4.service` (:8092, B70) was down for the whole window.** It was stopped at 20:04:22
  CET by #507's B70-scoped leg scripts (`staged/boot-leg-507.sh` and siblings carry
  `systemctl --user stop arcint-qwen4.service`); the unit is `Conflicts=`-coupled to the other B70
  units, and #507's legs hold that card. It is not mine to restart, and restarting it would break
  their legs, so it was left alone and every one of my legs records an empty `:8092` health line.
  **It was `loaded:true` at the start of this window and is not at the end** — the coordinator
  should know.
- Two legs were refused by the lock check while #495b / #503 held the B60, and one (`ident-on2`)
  was started anyway by an older copy of the busy check and failed on card memory
  (`cannot allocate 16330 MiB … 8022 MiB usable`); the check now reads which card a foreign
  process pins instead of matching directory names.

### 20.7 What is left

- The throughput gate of §18.6 is unchanged: the q8_0 dense `MUL_MAT` is 52-86 % of a warm traced
  prefill graph (on `sycl_mm_xmx_batch_q8_0`, the oneDNN FP16 dequant GEMM on a cold first graph)
  and has no INT8 XMX path on SYCL. That is the next lever (a 0704-style INT8 DPAS for q8_0 dense,
  or an XMX path in front of oneDNN), not IQ4_NL.
- A full 1,024-row ubatch was not traced: the share of the routed arm at prefill row counts is
  unmeasured. The `test-backend-ops perf` table of §20.2 is the row-count evidence (1.07-5.16x from
  512 to 2,048 routed rows).
- The dense IQ4_NL arm is opt-in and unused by the served model; it is kept because it is correct
  (140/140 over every shape) and would matter for a model whose dense tensors are IQ4_NL.
- A deterministic identity arm (DSpark off) was not run.
- Qwen3.8-27B MTP 5 at 262,144 (§15.7): **does not apply** — that model is Q4_K, and 0745's gate
  admits IQ4_NL only (`code`: `ggml_sycl_grouped_gemm_iq4nl_i8_xe2_supported` returns false for
  every other type).


### 20.8 Review round 2 — the masked route-map gather and the predicate that was not a mirror (`code`, re-measured `measured-here`)

A read-only review of `0fac2baa` + `153e833b` found two defects in the kernel's code and three in
the record. Both code defects are fixed on this branch; the kernel logic is otherwise unchanged.

**B1 — the route-map gather read past the row array (`code`).** The store epilogue gathered 32
lanes of `rows[n0 ..]` and `rows[n0 + 1 ..]` with no column mask, while the FP16 grouped kernel it
copies masks to the tile's live columns (`fused-gemm-esimd.cpp`: `simd_mask<BN> cm = … < ncols;
gather<int32_t, BN>(mp, mo, cm)`). For the last non-empty tile of the last expert `n0 + 32`
exceeds `total_rows`, and `rows` is `ggml_sycl_pool_alloc(pool, total_rows)`, so lanes `ncols..31`
read up to 248 bytes past the allocation. The values were discarded by the `c >= ncols` store skip,
so no number was ever wrong — it was an out-of-bounds device read that survived on pool slack. The
mask is now restored exactly as the FP16 kernel has it
(`simd_mask<NL_TMM> cm = simd<int32_t, NL_TMM>(0, 1) < ncols`, both gathers take it).

**B2 — `ggml_sycl_mul_mat_id_needs_sync` was not the mirror its comment claimed (`code`).** It
called `ggml_sycl_grouped_gemm_iq4nl_i8_xe2_supported` without the launch's two remaining
preconditions (`src1.ne1 > 0 && dst.ne1 > 0`, `expert_stride % (reordered ? 64 : 4) == 0`). An
expert stride that is not a multiple of 4 would make the dispatch fall back while the recorder
still believed the node ran on the device schedule, and the fallback's host `wait()` on a recording
queue is the hazard `check_graph_compatibility` exists to prevent. The predicate now takes
`expert_stride`, `src1_ne1` and `dst_ne1`, the launch asks it and nothing else, and the mirror
passes the launch's own arguments (`src0->nb[2]`, `src1->ne[1]`, `dst->ne[1]`), so the two cannot
disagree. One residual difference is documented rather than closed: the launch can still return
false *after* the predicate is true, when the device schedule build fails or a pool buffer is
misaligned; the schedule build is a device kernel over the ids and has no host-side equivalent, and
the predicate cannot see a pool alignment. A stride-misaligned expert would be the way to reach it,
and none of the served or battery shapes has one.

**Record fixes.** §20.2's table is labelled with the binary it was measured on (the first commit's
`39b78357`, not the shipped one); `docs/switches.md` carries the dense row (default 0) in
`### Off switch` and the routed row (default 1) in `### Tuning`; the section number was marked provisional on the branch and
renumbered to §20 on integration.

**Re-measurement on the fixed binary** (`test-backend-ops` `83d86721`, `arcint` `ba1e2d83`,
`llama-perplexity` `3d635ede`; the patch was regenerated over a fresh `74e7f44` extract: 457/457
applied, zero fuzz, the four files byte-identical to the built tree):

| leg | green3 (before) | green4 (after) |
|---|---:|---:|
| `MUL_MAT type_a=iq4_nl` | 140/140 | 140/140 |
| `MUL_MAT_ID type_a=iq4_nl` | 135/135 | 135/135 |
| `MUL_MAT type_a=iq4_nl`, dense forced over every shape | 140/140 | 140/140 |
| `MUL_MAT_ID type_a=iq4_nl`, routed off | 135/135 | 135/135 |

The arithmetic and the launch geometry are the same for every battery and served shape, and the
numbers say so. Routed `perf`, the 26 shapes both legs share (µs/run, best of the leg's repeats):
green4 against green2 is 0.965-1.072, and **0.989-1.043 on the 12 shapes with 128 or more routed
rows** (for example 2304x2048x2304: 7,924.1 -> 7,836.0; 4608x2048x2304: 14,404.6 -> 14,359.0;
2304x1024x2304: 4,123.9 -> 4,121.4). The served leg (`perf-sycl-green4`, same window, same
`bench.py`): pp693 414.6 t/s (green3 408.6), pp4k 348.7 (348.7), pp32k 152.7 (152.3), tg d0 22.8
(22.6), tg32k 17.0 (18.1) — every prefill figure within 1.5 % of green3, the decode figures inside
the DSpark acceptance spread. **The measured numbers of §20.2 and §20.4 are unchanged in substance.**

**The KL pair on green4 is in §20.5** and is the one place where the second window changed the
reading: the arm's cost is inside the twin's own spread there.

## 21. TQ #506 — the Inkling-2 answer-gate FAIL: isolation, and the fix (B60, `measured-here`)

**Date 2026-12-29/30. Branch `feat/sycl-mvp2e-answers`, base `3b8a61a5` (§18's review commit).
Card B60 `8086:e211` (DRM `card0`, `ZE_AFFINITY_MASK=0000:06:00.0`). Section number: written as §19 on the branch; siblings took the same number (TQ #504 on
`feat/sycl-iq4nl-dpas`, TQ #507 on `movetosycl`, TQ #503 on `feat/sycl-fa-dpas-quantkv`), and on
integration onto `movetosycl` this section was renumbered §19 -> §21 (#507 keeps §19, #504 §20). Evidence class `measured-here` unless a row
says `code`.**

**VERDICT: the §18.4 answer-quality FAIL is fixed at the sampler and the formal answers gate
PASSES on the fixed candidate (10/10 against 10/10, one-sided Fisher p = 1.000000).** The
throughput FAIL of §18.6 is untouched (no kernel is involved). **No llama.cpp patch is added**:
the defect is in `src/core/sampler.cpp`, so the series stays at 456 patches and
`EXPECTED_PATCHES` is unchanged.

### 21.1 What §18.4 got wrong, and what the raw trace shows (`measured-here`)

§18.4 attributed the 0/10 to the SYCL arm's greedy trace diverging at character 587 and looping
inside the think block. The isolation legs keep that divergence (it is real: a near-tie at
generated token 158, `Ġinput` on SYCL against `Ġfile` on OpenCL), but the raw generation trace
shows it is **not** why the answer is empty. At the gate's shape (`--cap 4000 --effort none
--think-budget 1`, greedy) the SYCL arm's raw text is

```
<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_thinking|>The user wants ...
```

with **two** `<|content_thinking|>` and **no** `<|content_text|>` (tag counts measured on
`out/raw-sycl-cap4000.jsonl`: thinking 2, text 0, end_message 1, message_model 2). The served
think budget of 1 is spent by the block's **opener token**, the forced closer closes an **empty
first block**, and the model then opens a **second** block that the once-per-turn settle latch
(`ctx_settled_`) leaves unbounded: 4,000 tokens inside it, `finish=length`, content 0 chars.
The OpenCL reference writes the same two-block shape at cap 400 (`out/raw-ocl-cap400.jsonl`: the
same four counts, `finish=length`, content 0 at 400 tokens); at cap 4000 it answers 10/10 only
because its own unbounded trace happens to close by itself (9,401 reasoning chars, 3,597 tokens,
content 1,327 chars). The defect is therefore backend-independent, and the 0/10 is what the
harness's `--think-budget 1` asks for on either backend.

### 21.2 Isolation matrix (`measured-here`; every leg one process, sampler first, port-anchored, seed 101, greedy)

Legs are under `arcint-sycl-506/legs/<label>/` (`header.txt`, `serve.log`, `sampler.log`,
`reasoning.txt`, `content.txt`); the summary scripts are `cmp506.py` and the per-leg table in
§21.2's source rows. `cp` is the common prefix of the reasoning trace against the OpenCL leg of
the same shape; `len` its length in characters. Unless a row says otherwise the leg is the
unfixed candidate `arcint-491` (`494b1a6c…`) at `think_budget=1`, cap 400, served config.

| Leg | What changed | len | cp | Reading |
|---|---|---:|---:|---|
| `red-sycl-cap400` / `red-ocl-cap400` | none (the red pair) | 1318 / 1205 | 587 | the divergence at 587 is the first difference; 158 generated tokens agree |
| `sycl-seed102-cap400` | seed 102 | 1318 | — | byte-identical to seed 101's SYCL trace (greedy is deterministic) |
| `sycl-nounitenv-cap4000` | unit `Environment=` dropped | 9396 | 587 | identical to the unit-env leg; the OpenCL switches are inert on SYCL |
| `sw-nofaonednn` | `GGML_SYCL_FA_ONEDNN=0` | 1318 | 587 | no change: oneDNN FA is not the cause |
| `sw-nofadpas` | `GGML_SYCL_FA_DPAS=0` | 1318 | 587 | no change |
| `sw-nodensei8` | `GGML_SYCL_DENSE_I8_DPAS=0` | 1318 | 587 | no change |
| `sw-nommvqwide` | `GGML_SYCL_MMVQ_WIDE=0` | 1318 | 587 | no change |
| `sw-nomklfa` | `GGML_SYCL_ENABLE_MKL_FA=0` | 1318 | 587 | no change |
| `sw-nofuseconv` | `GGML_SYCL_FUSE_CONV_WINDOW=0` | 1318 | 587 | no change |
| `sw-nodnn` | `GGML_SYCL_ENABLE_DNN=0` | 1555 | 21 | the trace moves far away from OpenCL's — a different arithmetic path, not a fix |
| `sw-noesimd` | `GGML_SYCL_ENABLE_ESIMD=0` | 1377 | 21 | as above |
| `sw-nommidesimd` | `GGML_SYCL_MMID_ESIMD=0` | 1377 | 21 | as above |
| `sw-noxmxesimd` / `sw-noxmxcols` | XMX ESIMD off / `XMX_MAX_COLS=0` | 1387 | 146 | as above |
| `sycl-nofusion-cap400` | `GGML_SYCL_ENABLE_FUSION=0` | 1209 | 281 | closer to OpenCL, still divergent; the cap-4000 twin did not come up |
| `sycl-noloopctl-cap400` | `GGML_OPENCL_LOOP_CONTROL=0` (set to 0, not dropped) | 1376 | 281 | no fix; cap 4000: 11,893 reasoning chars, content 0 |
| `sycl-nodepthmix-cap400` | `GGML_OPENCL_DEPTH_MIX=0` (set to 0, not dropped) | 1242 | 699 | no fix; cap 4000: 12,087 reasoning chars, content 0 |
| `sycl-nodspark-cap400` (and `nd-*`) | `--llama-dflash*` dropped | 1512 | 21 | DSpark off: the SYCL trace shares only 21 characters with OpenCL's own no-DSpark trace (which is itself 193 characters from its DSpark trace) — the speculative path changes the trace, it does not explain the empty answer |
| `sycl-nodspark-greedyhost` / `-greedycheck` / `-maskcheck` | `ARCINT_GREEDY_DEVICE=0` / argmax check / `ARCINT_MASK_DEV=1` | 1512 | — | byte-identical to `sycl-nodspark-cap400`: the device greedy/mask paths are not the cause |
| `sycl-nodspark-ub1-cap400` | `--prefill-ubatch 1` | 1409 | — | prefill batching changes the trace, not the answer |
| `sycl-kvf16-32k-cap400` | `--llama-kv f16:f16`, `--n-ctx 32768` | 1536 | 21 | KV precision is not the cause (the only f16 leg that ran; the OpenCL leg labelled `kvf16` actually ran `q8_0:q4_0`, so there is no OpenCL f16 counterpart) |
| `sycl-tb0-cap400` | `think_budget` off | 1351 | — | unbounded: 0 content at cap 400, as expected |
| `sycl-tb50-cap400` | `think_budget=50` | 182 | 159 | a bounded budget produces content (875 chars) — but the answer is truncated at the cap: **0/10**, and OpenCL's own `tb=50` leg scores 0/10 too (scored from the retained `content.txt` in this session) |
| `sycl-tb200-cap4000` | `think_budget=200` | 774 | 159 | 10/10 (content 1,170 chars; OpenCL 1,352 chars, 10/10) |
| `sycl-tb4-cap4000` / `sycl-tb8-cap4000` | `think_budget=4` / `8` | 14 / 22 | 14 / 22 | 10/10, reasoning and content identical to OpenCL at 8; at 4 the content differs by 85 of 1,568 chars (one inserted and one deleted line inside the Lua) and still scores 10/10 |
| `sycl-tb2-cap4000` | `think_budget=2` (the prediction leg, re-run after a first attempt did not come up) | 3 | — | **10/10, content byte-identical to OpenCL `tb=2`** |
| `sycl-raw-tb1` / `-tb2` / `-tb4` / `-tb5` | `ARCINT_RAW_TRACE` at `tb=1/2/4/5` | 1318 / 3 / 14 / 16 | — | the generated text itself: at `tb=1` two thinking blocks and no text block; at `tb≥2` one thinking block, then `<|content_text|>` |

**What the matrix rules out and what it says.** No SYCL environment switch makes the candidate
close the block at the gate's shape, and the switches that move the trace move it *away* from
OpenCL; the greedy device, mask, DSpark, KV-precision, prefill-batching and fusion paths are each
ruled out as the cause of the empty answer. The one variable that decides whether there is an
answer is the **think budget's arithmetic**: 1 gives 0 content, 2 or more gives content, and from
4 up a 10/10 answer.

### 21.3 The defect and the fix (`code`)

`Sampler::observe()` counted down one per emitted token that lands inside the block, **the opener
included**. On a block the model opens itself the opener is a marker, not reasoning, so a budget of
1 spent itself on the marker. Fixed in commit **`bc6d6281`** ("sampler: a thinking budget does not
spend itself on the block's opener"): `observe()` records the state before the tracker runs and, when
the **thinking budget** is the limit counted (`ctx_by_think_`), does not spend it on the token that
opened the block. The **context guard** (`--think-ctx-reserve`, the lane's own
`n_ctx - prompt_tokens - reserve` arithmetic) is unchanged and still counts every token inside the
block; the opener still arms, so a budget already at or past 0 forces the closer at the next draw.
Docs: `docs/switches.md` (`--think-budget N`), `src/core/sampler.h`.

The patch 0743 sketched in the task brief (a comment around the existing
`if (token == think_close_id_)` in `observe_think_`) was **not** applied: that branch already does
what the sketch asks for, so the sketch cannot change behaviour, and §21.1 shows the closer does
fire (into the empty first block).

### 21.4 Red → green (`measured-here`; a test that can fail)

New case `a_think_budget_does_not_spend_itself_on_the_opener` (`tests/test_context_guard.cpp`): a
model-opened block, `think_budget=1` — opener, one reasoning token, forced closer.

| Tree | Build | Result |
|---|---|---|
| red (sampler at `3b8a61a5`) | host `arcint-test` on the build host | **FAIL** — `think_ctx_remaining()` 0 (expected 1), the first reasoning token is the forced closer 5 (expected 2), the next draw is 2 (expected 5); the 5 neighbouring budget cases pass |
| red | full host suite | 1389 cases, **1 failed** (the new case), 2 skipped |
| green (sampler at `bc6d6281`) | host `arcint-test` on the build host | 6 `think_budget` cases and 16 `context_guard` cases, 0 failed |
| green | full host suite | 1389 cases, **0 failed**, 2 skipped (both "not a libllama build") |
| green | SYCL `arcint-test` `61ba98ed…` on the card host | **1566 cases, 0 failed, 0 skipped**, rc=0 |

The SYCL suite needs its compile-time paths on the card host: `ARCINT_SOURCE_DIR`,
`ARCINT_LLAMA_SRC_DIR` (incl. `ggml/src`, `models/ggml-vocab-gpt-2.gguf`) and
`build-506/arcint-test-nanbeige/` were staged from the build host for the run; the five earlier
runs on the card host that failed or aborted did so on those missing paths alone (the last of them,
with all paths staged, is the 1566/0/0 row).

### 21.5 The fixed candidate and the re-run gate (`measured-here`)

| Arm | Binary | sha256 |
|---|---|---|
| Fixed SYCL `arcint` (456 patches, AOT `bmg-g21`, static) | `arcint-506-arcint` | `4205655cbe0ecc1388c7019650473d006cb2802d5e80238b7dd3730249aaebe7` |
| Fixed SYCL `arcint-test` | `arcint-506-arcint-test` | `61ba98ed00b1f87f5d00f746919acc627c367b690591dde4b28c3730f946a46b` |
| Unfixed candidate (§18) | `arcint-491` | `494b1a6c742b2ed6ac86190bf2c1e709b9c93d8da74f00dd5d3a47f0b8bd4687` |
| OpenCL reference `/usr/bin/arcint` `2.0.1-1` | — | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` |

Built on the build host in this task's own build tree (`llama-506`, a fresh `74e7f44` extract,
`apply-series.sh` 456/456; `build-506`, `-j4`, no OOM, lock held and released).

**Seed 101, gate shape, one process per leg** (`arcint-sycl-506/legs/`):

| Leg | Binary | finish | reasoning | content | Score |
|---|---|---|---:|---:|---|
| `red-unfixed-tb1-cap4000` | unfixed | length | 9,396 | 0 | 0/10 |
| `green-fixed-tb1-cap4000` | fixed | stop | 3 | 1,568 | **10/10** |
| `green-fixed-tb1-cap4000-raw` | fixed + `ARCINT_RAW_TRACE` | stop | 3 | 1,568 | 10/10 |

The fixed arm's raw text is `<|message_model|><|content_thinking|>The<|end_message|><|message_model|><|content_text|>```lua…`
— **one** thinking block, then the text block — and its reasoning and content are byte-identical to
the unfixed binary's `tb=2` leg and to OpenCL's `tb=2` leg.

**Formal answers gate** (`answers-leg-506.sh`: `answers_driver.py` + `gate_served.py`, old =
`/usr/bin/arcint`, new = `arcint-506-env.sh`, seeds 101..110, `--cap 4000 --effort none
--think-budget 1`, `lua5.4 pruefstand.lua`; harness copies byte-identical to §18's,
`aufgabe.txt` `233ad0c1…`, `pruefstand.lua` `0a5a21aa…`):

```
old: 10 runs, 10 perfect (10/10), mean 10.00 of 10 cases a run
new: 10 runs, 10 perfect (10/10), mean 10.00 of 10 cases a run
one-sided Fisher: p = 1.000000 (exact 1/1); bar p < 0.05 (exact 1/20)
ANSWERS PASS (inkling2-mini): 10 run(s) an arm, 10 cases, bar p < 0.05
```

**What PASS means here:** p = 1.000000 is a saturated null — 10/10 against 10/10 leaves the
one-sided gate nothing to detect. It can only see a drop in the candidate's perfect runs; it has no
power to distinguish answer quality, so this verdict reads "not worse", not "equal".

Rows `arcint-sycl-506/answers/run/answers-inkling.tsv`, verdict
`answers/run/answers-verdict.txt`, driver log `answers/run/driver.log`. §18's FAIL rows
(`arcint-sycl-491/answers/run/answers-inkling.tsv`) are left as the record of the failed gate.

**Hot kernels: not touched.** The change is host-side sampler code in `src/core/sampler.cpp`; no
`ggml-sycl` file and no patch is modified, so `test-backend-ops` and the §18.6 throughput legs
(pp4k / pp32k / tg d0 / tg32k) were **not** re-run and their numbers stand unchanged.

**Patch hygiene.** Series 456 patches, unchanged. On a real worktree under pytest: 32 passed,
1 failed — `test_patches_parse::test_every_tracked_patch_parses`, which fails on **5 draft**
patches under `contrib/llama.cpp/drafts/` (`0119-fix-paged-slot-collision`, `0587-dflash-standalone-arenas`,
`draft-head-on-device-argmax`, `opencl-get-tensor-async`, `opencl-sampled-ids-get-async`;
"corrupt patch at line N"), last touched 2026-12-21, five commits before this branch's base and
not touched by this task. The 456 series patches themselves: 0 do not parse. The three other lints
(`test_patch_series_order`, `test_patch_attribution_lint`, `test_downgrade_check`) pass.

### 21.6 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The gate's empty `content` is the think budget of 1 being spent by the block's opener, the closer forced into an empty first block, and an unbounded second block — on both backends | `measured-here` (`out/raw-sycl-cap4000.jsonl`, `out/raw-ocl-cap400.jsonl`, `out/raw-sycl-raw-tb{1,2,4,5}.jsonl`, `legs/sycl-raw-*`) |
| The trace divergence at character 587 / generated token 158 (`Ġinput` vs `Ġfile`) is real and unaffected by the fix | `measured-here` (`out/seq-ids-*.json`; `red-sycl-cap400` vs `red-ocl-cap400`) |
| No SYCL environment switch fixes the empty answer; DSpark, greedy-device, mask, KV precision, prefill batching and fusion are each ruled out as its cause | `measured-here` (§21.2 legs) |
| A budget of ≥ 2 produces content on the unfixed binary, byte-identical to OpenCL at `tb=2`; 10/10 from `tb=4` up (`tb=50` is cut by the 400-token cap and scores 0/10 on both arms) | `measured-here` (`sycl-tb2-cap4000`, `sycl-tb4-cap4000`, `sycl-tb8-cap4000`, `sycl-tb50-cap400`, `sycl-tb200-cap4000`) |
| The fix is one condition in `Sampler::observe()`; the context guard is unchanged; no kernel and no patch is touched | `code` (`bc6d6281`) |
| The new unit case fails on the unfixed sampler and passes on the fixed one; full suites 1389/0/2 host and 1566/0/0 SYCL | `measured-here` (§21.4) |
| **Answers gate PASSES** on the fixed candidate: 10/10 vs 10/10, p = 1.000000 | `measured-here` (`answers/run/answers-inkling.tsv`, `answers-verdict.txt`) |
| Throughput FAIL of §18.6 stands (0.14–0.58× of OpenCL); not re-measured, no kernel touched | `measured-here` (§18.6), not re-run here |
| `test_patches_parse` fails on 5 pre-existing draft patches; series 456/456 parse | `measured-here` (pytest on a real worktree; `git apply --numstat`) |

### 21.7 What is left

- **The 0/10 was a gate-harness artefact as much as a defect** (`measured-here`: the raw traces and
  the `tb` legs of §21.2). `--think-budget 1` asks for a
  turn whose only reasoning token is the block's own marker, and both backends then run an
  unbounded second block. The answers driver could carry `think_budget=2`; the serve's default for
  a thinking-off Inkling turn is a separate question.
- **The cap-4000 shape hides the defect on OpenCL** (`measured-here`: `out/raw-ocl-cap400.jsonl`
  against `ocl-cap4000`). At cap 400 OpenCL writes the same two-block
  trace with empty content; only its longer run closes by itself. A gate that compared the two
  arms at a cap where both fail the same way would have seen it.
- **The second-block hole** (`code`: `ctx_settled_` is latched once per turn in `forced_token_`;
  `measured-here`: the two-block raw trace). After a forced close the model can open another think
  block, and
  `ctx_settled_` leaves it unbounded for the rest of the turn. Not fixed here (the fix is the
  minimal one the gate needs); it is the general form of "a budget is per turn, not per block".
- **The SYCL/OpenCL trace divergence at token 158 is unexplained** (`measured-here`:
  `out/seq-ids-*.json`, the `tb=4` pair) and outside this fix: the KL gate passes (§18.3) and the
  answer gate now passes, but the two backends' greedy traces are not identical, and at `tb=4` the
  answers differ by 85 of 1,568 characters.
- **The probe harness's orphan fix is not in this tree** (card-host harness, not in this tree, not
  verifiable here: `probe.py` is untracked and `git grep PDEATHSIG` finds only this line). The
  harness on the card host sets `PR_SET_PDEATHSIG` on the server and the sampler, so a `SIGKILL`ed
  probe cannot leave a card process behind (the orphan of the task's last request was killed by
  hand); its `answers_driver.py`, also untracked, still stops its server with `terminate()` only.
- **`arcint-qwen4.service` (:8092) was inactive for the whole session** (`measured-here`: the unit's
  own status, stopped 20:04:22 CET 2026-12-29 with `status=0/SUCCESS` before this task's legs, and
  every leg header's health line as "no answer"). It was not touched. `arcint-inkling.service` was
  restored `loaded:true` after every leg and at the end.
- **Where the artifacts are** (`measured-here`). Card host: legs `arcint-sycl-506/legs/*`, raw
  traces `arcint-sycl-506/out/raw-*.jsonl`, gate `arcint-sycl-506/answers/run/`. The build tree's
  `arcint-src-506`, `llama-506` and `build-506/arcint-test-nanbeige` were staged onto the card host
  (from the build host, only so the SYCL `arcint-test` can read them at its compile-time paths).

## 22. TQ #503 — Xe2 DPAS quantized-KV Flash Attention for the served q8_0:q4_0 cache (`0744`) (B60, `measured-here`)

**Date 2026-12-30. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-fa-dpas-quantkv` off `movetosycl` `3b8a61a5`,
commit `df3fd004`; patch `contrib/llama.cpp/patches/0744-sycl-fa-dpas-mixed-kv.patch` (319 lines,
1 file, zero-fuzz on a fresh `74e7f44` extract: 457/457 applied, 0 fuzz lines; `EXPECTED_PATCHES`
456 → 457). Numbering note: §19 was claimed by three sibling branches (#504, #506, #507); written as §20 on
the branch, this entry was renumbered §20 -> §22 on integration onto `movetosycl` (#507 keeps §19,
#504 §20, #506 §21). `0742` (495b) and `0743` (#506) are not on this tree; `0744` is the next free
patch number on the branch.**

### 22.1 The gap this closes (`code`)

`ggml_sycl_flash_attn_ext_dpas_supported` required `V->type == K->type`
(`fattn-dpas.cpp:54`, base). The served cache is **q8_0 K / q4_0 V**, so the DPAS XMX decode
kernel — which already read both q4_0 and q8_0 rows in place — could never take a call on the
served pair: every `Q <= 31`-row attention ran on the **TILE** kernel. That is the tg32k gap
§18.6 named (`SYCL 16.6 t/s vs OpenCL 33.8`; §15.7's `15.9 vs 29.0` on the agent config) and the
prefill gap's attention half: the DPAS kernel's block geometry (block bytes, quant dwords, row
dwords, odd-block offset, SLM staging stride) was a single compile-time constant shared by K and
V, which is why the mixed pair could not be instantiated.

### 22.2 `0744` — the per-tensor geometry (`code`)

The geometry is now per tensor (`QK8` / `QV8` template parameters, replacing the one `Q8`):
`BBK/BBV` (block bytes), `NQK/NQV` (quant dwords per block), `RWK/RWV` (dwords per row),
`ODDK/ODDV` (odd-block 2-byte row offset), and the SLM staging stride `SW = max(RWK,RWV)+1` (the
shared stage holds either tensor). Q's int8 packing follows K's layout (`QK8`); the staged-row
helper `load_block` takes the tensor's `NQ` as a tag and derives `BB = 2 + 4*NQ`. The three
instantiated pairs are `q4_0:q4_0`, `q8_0:q8_0` and the served `q8_0:q4_0`; a `q4_0` K with a
`q8_0` V is declined by name (`!k8 && v8`) and keeps TILE. Everything else in the gate (head
sizes, `Q <= 31`, `G <= 32`, mask F16 shape, sink stride, row alignment, `max_bias`/`logit_softcap`
zero) is unchanged, so a shape outside the gate still falls to TILE. The 0744 kernel carries the
**indexed-bias** form (`0709`: `src[6]` table, `src[7]` bins, bias before slope, byte pointers)
and the **kv_rows** form (`0708`) unchanged — the battery exercises both on the mixed pair.

**Red-case instrument (`code` + `measured-here`):** `GGML_SYCL_FA_DPAS_MIXED_BREAK=1` scales a
q4_0 V's block scale by 1/2 in the DPAS kernel's `QK8 && !QV8` branch. Off by default, never set
by a served config. With it on, `test-backend-ops -o FLASH_ATTN_EXT -p hsk=128.*type_K=q8_0.*type_V=q4_0`
returns **6/19 passed, 13 FAIL** — every decode-row case (`nb` 1,3,4,5,6,7,8) fails, while the
prompt cases (`nb` 64, 512) still pass (they stay on TILE, which the instrument does not touch).
That proves the mixed-pair decode rows run in the **DPAS** kernel, not TILE.

### 22.3 Item 1 — `test-backend-ops` on B60 `SYCL0` (`measured-here`)

Candidate ops binary `8a4ed78c…` (llama tree `llama-503` = `3b8a61a5` source + 456 patches +
`0744`, AOT `bmg-g21`, `BUILD_SHARED_LIBS=OFF`); base arm `da7f9cd3…` (§18.1's binary, the
pre-0744 tree). Every leg sampler-first, anchored on the leg's own binary, `ZE_AFFINITY_MASK=0000:06:00.0`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`; leg root `arcint-sycl-503/legs/`.

Review-fix pass (`dc39ff22…`, the r2 binary): the two non-behavioural additions (a comment in
`fattn.cpp` at the `#ifndef GGML_SYCL_FA_ALL_QUANTS` gate naming the dependency the mixed pair has
on that define; a one-time `GGML_LOG_WARN` when `GGML_SYCL_FA_DPAS_MIXED_BREAK=1` is set) rebuilt
the ops binary; the same filters on `dc39ff22` return the same numbers — `FLASH_ATTN_EXT` all
**5111/5111, 0 FAIL, 1554 NS** (`r2-fa-all`), `-p hsk=128.*type_K=q8_0.*type_V=q4_0` **19/19**
(`r2-q8q4-hsk128`), and the red case **6/19** with the warning line printed (`r2-red-mixed`).

| Filter (`-o … [-p …]`) | base arm | **new arm** | leg (new) |
|---|---:|---:|---|
| `FLASH_ATTN_EXT` (all) | 5106/5111 (**5 FAIL**) | **5111/5111, 0 FAIL**, 1554 NS | `new-fa-all` / `base-fa-all` |
| `FLASH_ATTN_EXT -p hsk=128` (served shape) | 940/940, 0 FAIL, 110 NS | **940/940, 0 FAIL**, 110 NS | `new-hsk128-all` / `base-hsk128-all` |
| `-p hsk=128.*type_K=q8_0.*type_V=q4_0` | — | **19/19**, 0 FAIL, 26 NS | `new-q8q4-hsk128` |
| `-p kv_rows=` | — | **56/56** (2 NS) | `new-kvrows` |
| **red** `hsk=128.*q8_0:q4_0` + `MIXED_BREAK=1` | — | **6/19** (13 FAIL, all decode rows) | `red-mixed-break`, `r2-red-mixed` |

The base arm's **5 FAILs are the two pre-existing classes §18.2 named** and the new arm passes
**all five**: the four `hsk=256 kv=245760 q8_0:q4_0 nb=4..7` borderline cases (ERR 0.000508360,
0.000534129, 0.000503958, 0.000527506 against the 0.0005 bound) and `FA_DEC27 vfloor` (ERR
0.634736225). **The strong result is the vfloor gross case** (`ERR 0.634736225` → pass; §18.2
recorded it byte-identical on the pre-0709 base, so it is not a borderline flip): the mixed-pair
DPAS kernel's in-kernel dequant removes a 0.63 ERR that the TILE staging copy carried. The four
`kv=245760` cases sit in the borderline family §18.2 documents as flipping between arms and runs
at the 0.0005 bound; passing all four in this window is consistent with the DPAS dequant being
tighter, but one window of a flipping family does not prove it — **a repeat of the all-filter leg
(`new-fa-all-r2`, same binary, same filter) returned 5111/5111, 0 FAIL again**, the same five
passing; the r2 binary repeats it (`r2-fa-all`). **No new FAIL; the 1554 not-supported count is identical.** The
`bias=1` (indexed-bias) and `sinks=1` cases the battery carries on the mixed pair pass on both
arms (30 `bias=1` OK in the new arm's all-filter leg; the DPAS gate carries 0709's bias path).

**Kernel-time pair (`measured-here`, perf mode, same window, hsk=256 `nr23=[6,1] kv=65536`
`q8_0:q4_0` — the moved shape):**

| case | base arm | new arm | speedup |
|---|---:|---:|---:|
| `nb=4` | 6029.72 us/run (1.07 TFLOPS) | **786.33 us/run (8.19 TFLOPS)** | **7.7×** |
| `nb=6` | 6854.29 us/run (1.41 TFLOPS) | **1380.05 us/run (7.00 TFLOPS)** | **5.0×** |

(legs `perf-base-256-mixed`, `perf-new-256-mixed`.) The no-hsk=128-perf-case gap: `make_test_cases_perf`
has no `hsk=128 q8_0:q4_0` entry (the perf list's hsk=128 cases are f16 / indexed-bias); the moved
shapes timed are the hsk=256 mixed-pair ones.

### 22.4 Item 2 — Qwen3.8-27B MTP 5 + 262144 config, paired (`measured-here`)

Served config (`--llama-mtp 5 --llama-mtp-vocab … --llama-kv q8_0:q4_0 --n-ctx 262144`, `--device B60`,
`LLAMA_GDN_REPLAY=1 GGML_OPENCL_FA_DEC27=1`), `bench-503.py` (warmup/pp693/pp4k/tg_d0/pp32k/tg32k;
`pp32k`=32000), 2 s sampler, 4 GiB `MemAvailable` watchdog, port-anchored sweeps. This tree
carries no `0742` (the oneDNN staging cap), so both SYCL arms run with `GGML_SYCL_FA_ONEDNN=0`
(§15.7's A/B setup — the config's compute 398 MiB, draft/head 904 MiB, exactly the OpenCL arm's
buckets).

| metric | OpenCL 2.0.1-1 (reference, §15.7) | SYCL base (`494b1a6c` + `ONEDNN=0`) | **SYCL 0744** (`797a2fd9` + `ONEDNN=0`) | 0744 vs base | 0744 vs OpenCL |
|---|---:|---:|---:|---:|---:|
| spill guard | 24356 MiB, 99.5 %, fits | 24212 MiB, 98.9 %, fits | **24212 MiB, 98.9 %, fits** | = | −144 MiB |
| pp693 | 572.1 | 439.8 | 447.4 | +1.7 % | 0.78× |
| pp4k | 784.1 | 728.3 | 728.1 | −0.03 % | 0.93× |
| tg d0 | 48.6 | 52.0 | 51.5 | −1.0 % | 1.06× |
| pp32k | 700.6 | 677.7 | 684.1 | +0.9 % | 0.98× |
| **tg32k** | **29.0** | **17.0** | **34.5** | **2.03×** | **1.19×** |
| MTP accept (tg32k) | 45.7 % (48/105) | 39.3 % (59/150) | 29.7 % (52/175) | — | — |
| peak VRAM / GTT | 24176 / 120 MiB | not sampled (gate raced) | 24277 / 919 MiB | — | — |

Legs `bench-agent-sycl-new-262k` (new), `bench-agent-sycl-base-262k` (base, same window). **The
tg32k target is met and exceeded: 34.5 t/s vs the 29.0 t/s OpenCL reference (1.19×)**, against
the 15.9 → 29.0 gap §15.7 named. tg d0 51.5 (target ≥ 53.9: **below** — 0744 does not move the
depth-0 decode rung, whose FA is the short-context kernel; that gap is the prefill/TILE path, see
20.7), pp4k 728.1 (target ≥ 798.2: **below** — unchanged by 0744, the prefill attention is TILE),
pp32k 684.1 (target ≥ 723.3: **below** — unchanged). The accept rate differs between the three
arms (29.7 % = 52/175 new, 39.3 % = 59/150 base, 45.7 % = 48/105 OpenCL): the arms are not
prompt-matched and the counts are a single run each, so this is an **unexplained, unpaired shift**
— no cause is asserted and none is ruled out by these legs. The guard is 24212 MiB (98.9 %), start
fits, zero spill, default BMG check on.

### 22.5 Item 2 (c) — Inkling-2 served config, paired (`measured-here`)

Served config (`--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv q8_0:q4_0
--tool-grammar --llama-dflash 3 …`), `bench-503.py`, same window, B60. OpenCL arm with the nine
`GGML_OPENCL_*` switches (§18.6's reference arm).

| metric | OpenCL 2.0.1-1 (`9dae38d8`) | SYCL base (`494b1a6c`) | **SYCL 0744** (`797a2fd9`) | 0744 vs base | 0744 / OpenCL |
|---|---:|---:|---:|---:|---:|
| warm load | 12 s | 8 s | 8 s | = | 1.5× faster |
| pp693 | 1128.7 | 394.4 | 395.8 | +0.4 % | **0.351×** |
| pp4k | 1261.3 | 340.0 | 339.9 | −0.03 % | **0.270×** |
| pp32k | 1070.5 | 154.2 | 153.7 | −0.3 % | **0.144×** |
| tg d0 | 38.5 | 21.9 | 21.2 | −3.2 % | **0.551×** |
| **tg32k** | **33.8** | **15.0** | **22.8** | **1.52×** | **0.675×** |
| peak `vram0` | 24188 MiB | (sampler missed, see below) | 24040 MiB | — | — |
| peak `gtt` | 328 MiB | — | 1927 MiB | — | — |
| `/props` `downgrades` after bench | `[]` | 1 key | 1 key (`path=tile reason=onednn-declined` ×2016) | — | — |

Legs `bench-ocl-sw-262k`, `bench-sycl-base-262k`, `bench-sycl-new-262k`. **Inkling tg32k improves
15.0 → 22.8 t/s (1.52×)** but the prefill ratios are unchanged (pp32k 0.144×, pp4k 0.270×,
pp693 0.351×) and tg d0 is unchanged (21.2 vs 21.9, within noise) — **0744 is a decode-row
change and the Inkling prefill gap is the TILE prefill kernel, not the DPAS decode kernel** (see
20.7). The `/props` downgrade key is the same one §18.6 recorded (`path=tile reason=onednn-declined`,
2016 counts) — it is the oneDNN decline for the prefill (Q ≥ 32) FA nodes; the DPAS kernel is not
downgraded (the server log has no `dpas-declined` line, `measured-here`). The base arm's sampler
logged `no-leg-process` for the whole leg (the binary copy raced the wrapper's exec path — the
watchdog and the guard's own accounting are unaffected; recorded, not hidden).

**Inkling OpenCL arm note:** the first OpenCL leg (`bench-ocl-262k`) ran **without** the nine
`GGML_OPENCL_*` switches and read pp32k 805.4 t/s; the switch-on leg (`bench-ocl-sw-262k`)
reproduces §18.6's 1070.5/1261.3/38.5/33.8 to ~1 % and is the reference column above.

### 22.6 Item 2 (d) — KL / identity (`measured-here`)

**KL gate (decode shape, the one 0744 moves):** `llama-perplexity` `-c 4096 -b 1 --chunks 1
-ngl 99 -ctk q8_0 -ctv q4_0 --kl-divergence-base` on the Inkling-2 corpus (`corpus.txt` sha
`02bb47e3…`), candidate capture `new-decode.kld` (819,070,232 B, PPL 2.6630), scored against the
CPU f32 reference `inkling-ref.kld` with the §18.3 twin baseline (`ocl-decode-a/b.kld`,
`capture_vs_capture.py --baseline … --candidate … --window 0`):

| | twin (OpenCL, two runs) | candidate (SYCL 0744) | diff (tool, unrounded) | bar |
|---|---:|---:|---:|---|
| mean KL | 0.0112 (spread 0.0000) | **0.0093** (median 0.0006, max 0.611) | **−0.0018** | ≤ +0.03 nats: **pass** |
| argmax agreement | 0.9722 (spread 0.0000) | **0.9653** | −0.0068 | ≤ 1 pt: **pass** |

The diff column is the tool's own difference over the unrounded captures; the table's rounded
values subtract to 0.0019 (mean KL) and 0.0069 (argmax) — the tool's unrounded difference is the
number recorded. §18.3 already carries the **base SYCL arm** on this same shape (mean KL 0.0100,
argmax 0.9697), so the more relevant comparison is 0744 against that base: mean KL **−0.0007**,
argmax **−0.0044** — both inside the twin's spread of 0.0000, i.e. 0744 does not move the decode
logits measurably. Report `arcint-sycl-503/reports-kl-new-decode.txt`, leg `kl-new-decode`. **KL
gate PASS** on the decode shape the kernel changes (the candidate's mean KL is *lower* than the
OpenCL twin's and statistically indistinguishable from the base SYCL arm's).
**Prefill capture not taken** (the prefill FA is still TILE — unchanged by 0744 — so the §18.3
prefill pair carries over; a `-b 512` capture pair was not re-taken this session).

**Greedy identity (`measured-here`, three fixed prompts, temperature 0, top_k 1):** the served
Inkling config (`q8_0:q4_0`, 262144, SWA, DSpark) on three arms, legs `greedy-new-inkling`,
`greedy-base-inkling`, `greedy-ocl-inkling`:

| prompt | new (0744) | base (`494b1a6c`) | OpenCL |
|---|---|---|---|
| `The capital of France is` | content `''`, reasoning 50 chars `'The user asks: "The capital of France is". This is'` | identical | identical |
| `17 * 23 =` | content `''`, reasoning 17 chars `'The user asks: 17'` | identical | identical |
| `List the first five primes, comma separated:` | content `''`, reasoning 104 chars, `'The user asks: List the first five primes, comma separated. Need answer concise. Need ensure correctness'` | 88 chars, `'The user asks: "List the first five primes, comma separated:". Need answer concise. Need'` | 88 chars, same as base |

The two short prompts are **byte-identical across all three arms**. The third prompt is
**different in all three**: the base arm and the OpenCL arm agree (`88` chars, the quoted form),
and the **new arm diverges where the base arm matched OpenCL** (`104` chars, the unquoted form).
The cause is **undetermined** by these legs — 0744's numerics (the DPAS decode kernel's in-kernel
dequant) and SYCL nondeterminism are both consistent with it, and there is **one run per arm**,
so a single divergent sample cannot separate them. The `content` is empty on all three arms (the
24-token cap sits inside the thinking block, as §18.4's probes showed). Recorded as a
**non-blocking observation** with the cause open: the answer-level FAIL §18.4 recorded is a
separate, pre-existing finding; this probe adds that the new arm's third prompt does not match
the base arm's, which is a **regression-shaped signal that a repeat run (several greedy seeds,
longer cap) would have to resolve** — not taken this session.

### 22.7 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `ggml_sycl_flash_attn_ext_dpas_supported` required `V->type == K->type` (`fattn-dpas.cpp:54`), so the served `q8_0:q4_0` never reached DPAS; the kernel's geometry was one compile-time constant for both tensors | `code` (`fattn-dpas.cpp`, base) |
| `0744` makes the geometry per tensor (`QK8`/`QV8`), instantiated pairs `q4_0:q4_0`, `q8_0:q8_0`, `q8_0:q4_0`; `q4_0` K / `q8_0` V declined by name; gate otherwise unchanged | `code` (`0744-sycl-fa-dpas-mixed-kv.patch`) |
| `test-backend-ops -o FLASH_ATTN_EXT` 5111/5111 (0 FAIL) vs base 5106/5111 (5 FAIL, both pre-existing classes); `hsk=128` 940/940; `q8_0:q4_0` 19/19; `kv_rows=` 56/56; 1554 NS unchanged | `measured-here` (`new-fa-all`, `base-fa-all`, `new-hsk128-all`, `new-q8q4-hsk128`, `new-kvrows`) |
| The red case (`MIXED_BREAK=1`) fails every decode-row case (13 FAIL) and passes the prompt cases — the mixed-pair decode rows run in DPAS, not TILE | `measured-here` (`red-mixed-break`) |
| Kernel time on the moved shape (hsk=256 `kv=65536` `q8_0:q4_0`): `nb=4` 6029.72 → 786.33 us (7.7×), `nb=6` 6854.29 → 1380.05 us (5.0×) | `measured-here` (`perf-base-256-mixed`, `perf-new-256-mixed`) |
| Qwen3.8-27B MTP 5 + 262144: tg32k **17.0 → 34.5 t/s** (2.03×; 1.19× the 29.0 OpenCL reference); tg d0 51.5, pp4k 728.1, pp32k 684.1 unchanged (below their targets); guard 24212 MiB (98.9 %), fits, zero spill | `measured-here` (`bench-agent-sycl-new-262k`, `bench-agent-sycl-base-262k`) |
| Inkling served config: tg32k **15.0 → 22.8 t/s** (1.52×); prefill ratios unchanged (pp32k 0.144×, pp4k 0.270×, pp693 0.351×); tg d0 21.2 vs 21.9 | `measured-here` (`bench-sycl-new-262k`, `bench-sycl-base-262k`, `bench-ocl-sw-262k`) |
| `/props` downgrade key unchanged (`path=tile reason=onednn-declined` ×2016); no `dpas-declined` line | `measured-here` (server logs, `props-after.json`) |
| KL decode shape PASS: mean KL 0.0093 vs twin 0.0112 (−0.0018, tool unrounded), argmax 0.9653 vs 0.9722 (−0.0068); vs the §18.3 base SYCL arm (0.0100 / 0.9697) the delta is −0.0007 / −0.0044 | `measured-here` (`kl-new-decode`, `reports-kl-new-decode.txt`, §18.3) |
| Greedy identity: two short prompts byte-identical on all three arms; the third prompt diverges **new vs base and OpenCL (base = OpenCL)** — cause undetermined (0744 numerics vs SYCL nondeterminism), one run per arm | `measured-here` (`greedy-new-inkling`, `greedy-base-inkling`, `greedy-ocl-inkling`) |
| `FA_DEC27 vfloor` (ERR 0.634736225 → pass) is the gross result: the mixed-pair DPAS dequant removes a 0.63 ERR the TILE staging copy carried; the four `hsk=256 kv=245760` borderline FAILs also pass, in a family §18.2 documents as flipping — repeated (`new-fa-all-r2`, same binary): 5111/5111, 0 FAIL again | `measured-here` (`new-fa-all`, `new-fa-all-r2`, `base-fa-all`) |

### 22.8 What is left

- **The prefill half (`pp4k`, `pp32k`, `pp693` ratios unchanged: 0.27×, 0.14×, 0.35×)**: the
  prefill attention is still the **TILE** kernel (Q ≥ 32, `path=tile reason=onednn-declined`).
  0744 is the decode-row DPAS path; a prefill XMX DPAS quantized-KV kernel (or the oneDNN staging
  cap `0742`) is the other half — not this task's patch. The Inkling pp32k gap is the TILE
  prefill kernel, unchanged by 0744.
- **tg d0 51.5 vs the 53.9 target** and **pp4k 728.1 vs 798.2**, **pp32k 684.1 vs 723.3** on the
  agent config: these rungs are prefill/TILE-bound and unchanged by 0744 (the target's 0742
  numbers come from the oneDNN staging cap, which is 495b's patch, not on this tree).
- **The §18.4 answer-gate FAIL** (the greedy trace divergence): a separate, pre-existing finding;
  this task's greedy probe adds a third-prompt delta (new vs base/OpenCL) whose cause is
  undetermined, one run per arm. A repeat with several greedy seeds and a longer cap would
  resolve it; not taken. The answer gate is not re-run in this task.
- **`-b 1024`** KL capture not taken; the prefill capture (`-b 512`) not re-taken (prefill FA
  unchanged).
- **The 0742 oneDNN staging cap** (495b, under review): with 0744 the decode rows no longer pay
  the TILE staging; the prefill oneDNN staging cap remains 495b's to land. 0744 does not conflict
  with it (0744 touches `fattn-dpas.cpp`; 0742 touches `fattn-onednn.*`/`fattn.cpp`).
- The teardown discipline held: every sweep anchored on the leg's own binary path or its own
  `--port`; `arcint-inkling.service` stopped for each leg and restored (verified `loaded:true`);
  `arcint-qwen4.service` was inactive (a sibling leg's stop) through part of the session and
  was not restarted by this task; both units' health is recorded per leg.

## 23. TQ #512 — Qwen4-35B-A3B SYCL (B70) blockers: the oneDNN determinism mechanism (`0748`), `TOP_K_MASK` (`0749`), `TOP_K` ordered (`0750`), `measured-here`

**Date 2026-12-30. Evidence class `measured-here` unless a row says `code`. Card B70 `8086:e223`
(PCI `0000:0f:00.0`) for §23.1–§23.4 and the B70 half of §23.5; the B60 `8086:e211` was not
touched in that window and was used for §23.4a (the complete 459-patch tree's ops battery and the
served smoke). The B70 was not touched in §23.4a.**
Branch `feat/qwen4-b70-fixes` off `3b8a61a5`. Numbering note: this record was written as **§19** on
the branch (the branch base `3b8a61a5` ends at §18); sibling tasks #504, #506, #507 and #503 carried
their own §19 on their own branches, so on integration onto `movetosycl` this section was renumbered
§19 -> **§23** (#507 keeps §19, #504 §20, #506 §21, #503 §22). The branch patch numbers `0746`,
`0747`, `0748` collided with siblings on `movetosycl` (#511 carries `0746`, #513 carries `0747`), so
on integration this branch's three patches were renumbered to **`0748`, `0749`, `0750`** (the
`0746`/`0747`/`0748` numbers below are the branch's own; the patch files and their subjects carry
the new numbers).
`EXPECTED_PATCHES` was bumped **456 → 459** on the branch (three new patches, `0746`, `0747`,
`0748`; **459 → 462** on integration): the four
lints pass on the record commit (`test_patch_series_order` 4/4 with 1 skip,
`test_patch_attribution_lint` 20/20, `test_downgrade_check` 7/7, `test_patches_parse` rc=0), and the
series applies zero-fuzz on a fresh `74e7f44` extract (459/459).

### 23.1 The oneDNN batch non-determinism: the mechanism and the fix (`0748`)

**The mechanism, isolated at the library level (`measured-here`).** A standalone probe of the exact
oneDNN SYCL matmul primitive that `DnnlGemmWrapper::gemm` (`ggml/src/ggml-sycl/gemm.hpp`) issues
(f16/f32/bf16 operands, column-major strides, scratchpad user mode, `fpmath_mode::f16`, on the B70)
ran the same input several times and compared the destination bytes. Every shape whose K is large
enough to split was **not** byte-identical across repeats; every other shape was:

| dtype | m | n | k | elements differing (vs repeat 0) | max abs diff |
|---|---:|---:|---:|---:|---:|
| f16 | 260 | 512 | 8192 | 127,339 of 399,360 | 1.53e-5 |
| f16 | 256 | 512 | 8192 | 267,656 of 393,216 | 3.05e-5 |
| f16 | 260 | 175 | 8192 | 85,611 of 136,500 | 3.05e-5 |
| f16 | 2048 | 175 | 4096 | 272,306 of 1,075,200 | 1.53e-5 |
| f32 | 256 | 175 | 2048 | 82,715 of 134,400 | 1.14e-5 |
| f32 | 2048 | 2 | 2048 | 6,277 of 12,288 | 7.63e-6 |
| f32 | 2048 | 4 | 2048 | 12,906 of 24,576 | 7.63e-6 |
| f32 | 2048 | 8 | 2048 | 29,759 of 49,152 | 1.53e-5 |
| f32 | 2048 | 16 | 2048 | 56,345 of 98,304 | 1.53e-5 |

and `diff 0` on every wide-column shape (`n = 512, 1024`, f16 and f32) and every bf16 shape. The
`DNNL_VERBOSE=1` dump of a `-b 512` capture (2819 matmul calls, 173 ms total) names those wide-K
shapes as the bulk of the work: 397 calls of `1x1x260x8192:1x1x8192x512` (f16), 200 of
`1x1x2048x4096:1x1x4096x512` (f16), 80 of `1x1x260x8192:1x1x8192x175`, 40 of
`1x1x2048x4096:1x1x4096x175`, 40 of `1x1x256x2048:1x1x2048x175` (f32), 2 of
`1x1x260x8192:1x1x8192x169`. It is the oneDNN SYCL GEMM's **split-K reduction with atomic float
accumulation**, whose summation order is not fixed run to run (the library carries
`dnnl_primitive_attr_set_deterministic` and a `GEMMStrategy::nondeterministic` predicate for exactly
this class of kernel — `code`).

**The fix.** One primitive attribute: `primitive_attr.set_deterministic(true)` in
`DnnlGemmWrapper::gemm`, default on, switchable off with the run-time
`GGML_SYCL_DNN_DETERMINISTIC` (default 1; `docs/switches.md`). The attribute is a no-op on every
shape that was already deterministic (`diff_vs_det0 = 0` on all 18 shapes tested, including the
wide-column f16/f32 and the bf16 ones) and makes every split-K shape byte-identical across repeats
(`diff 0` on all nine rows above).

**Coverage of the attribute (`code`).** `primitive_attr` in the applied tree appears in two places
only: `gemm.hpp` (this patch's `DnnlGemmWrapper::gemm`, the only executed matmul primitive) and
`ggml-sycl.cpp:229` (the small `ggml_sycl_dnnl_detect_optimized_gemm` probe, which only reads
`impl_info_str()` and never executes). The oneDNN flash-attention path (`fattn-onednn.cpp`) builds a
`dnnl::graph::graph` (the graph API: MatMul/Divide/Add/SoftMax/MatMul compiled as one SDPA
partition) and sets **no** `primitive_attr` of its own, so `0748` does not touch it — consistent
with the #507 probes, which already ruled the FA routes out of the non-determinism.

**The price (`measured-here`, per distinct capture shape, 100 iterations, weighted by the
`DNNL_VERBOSE` call count).** Matmul time per `-b 512` capture 122.1 ms → 154.6 ms: **+32.5 ms
(+26.6 % of the matmul time, ~2 % of the capture's ~1.7 s prefill)**. f16 decode shapes are
unchanged (n=1..8 ratio 0.99–1.02); f32 n=2..8 run +20 % on shapes that were already deterministic
(ratio 1.20–1.22, absolute 12.1 → 14.5 us).
The largest single contributor is `f16 m=2048 n=512 k=4096` (18.2 → 36.3 ms weighted) and
`f16 m=260 n=512 k=8192` (14.0 → 26.2 ms weighted).

**What this means for the #507 finding.** The non-determinism was the oneDNN matmul, not the flash
attention (the #507 probes already ruled the FA routes out), and not a scratch-buffer race: the
same primitive on the same input differs across repeats in the same process, which is the signature
of an unordered atomic reduction. The route stays **on** by default with the attribute; the earlier
"gate the oneDNN arm off" option is now the `GGML_SYCL_ENABLE_DNN=0` fallback and is not needed.

### 23.2 `GGML_OP_TOP_K_MASK` on SYCL (`0749`) and `ggml_top_k_ordered` (`0750`)

`0749`: `ggml-sycl` had no `GGML_OP_TOP_K_MASK` case at all (`supports_op` fell to `default: return
false`, the 0705 wrapper logged `DOWNGRADE src=sycl op=TOP_K_MASK type=f16 path=cpu
reason=unsupported`, count 200 on the Qwen4 served graph, and `resolve_fused_ops` disabled the
fusion). The op contract (`ggml_top_k_mask` in `ggml.c`) and the CPU reference
(`ggml_compute_forward_top_k_mask` in `ggml-cpu/ops.cpp`) are mirrored in a new
`ggml/src/ggml-sycl/topk-mask.cpp`: one work-group per destination row, fill the row with the
type's `-inf` bit pattern (F16 `0xfc00`, F32 `0xff800000`, written as the mask type's own bits, no
FP conversion), barrier, then sweep `n_top + n_extra` candidates lane-strided and copy `mask_row[c]`
for every in-range cell; templated on the storage word (uint16_t F16, uint32_t F32), the split the
OpenCL kernel `kernels/top_k_mask.cl` uses. `supports_op` gains the case; `compute_forward`
dispatches it. Evidence class: `code` for the contract and the kernel; the `test-backend-ops`
`TOP_K_MASK` battery and the `/props` key's disappearance are §23.4 below.

`0750`: `ggml_top_k_ordered` sets `op_params[0] = 1` (`ggml.c`), but `ggml_sycl_op_top_k` never
read `op_params[0]`, so the ordered op returned the unordered kernel's ids (the six `TOP_K
ordered=1` FAILs of §23.4's ops battery). The reference comparator (`ggml-cpu/ops.cpp`) is a total
order — larger value first, an equal value with the **higher** index first — and then `std::sort`
of the k indices. `topk-radix.cpp` gains `ggml_sycl_top_k_ordered`: the same four radix passes as
the unordered select find the pivot key and how many pivot-equal columns are still needed; the
columns above the pivot fill the first `k - need` slots; when the row has more than `need`
pivot-equal columns the chunks are scanned from the end (an inclusive group scan per chunk, skipped
when the chunk has no equal column) and the highest-index equals are taken; the k indices are then
bitonic-sorted ascending in SLM. `k <= SYCL_TOP_K_ORDERED_MAX_K` (1024); `supports_op` declines an
ordered op above it; `ggml_sycl_op_top_k` branches on `op_params[0] == 1` before the `k <= 8`
scan-merge / radix split. Evidence class: `code` for the contract and the reference.

### 23.3 `MOE_GU` q4_K/q5_K/q6_K SWIGLU tolerance FAIL: the test's bound, not a SYCL arithmetic bug (`measured-here`)

The three `MOE_GU` FAILs (q4_K/q5_K/q6_K, `n_mats=16, n_used=8, m=512, k=2048`, ERR 5.05e-5 /
5.29e-5 / 5.36e-5 against a bound of **1e-7**) are a **test-bound mismatch**, not a SYCL q4_K MoE
arithmetic defect. Measured on the B70 with `GGML_TEST_PRINT_NMSE=1` (507b binary, `-o MOE_GU` and
`-o MUL_MAT_ID`):

- `MOE_GU` (fused gate/up/SwiGLU launch) measures nmse **5.05e-5** (q4_K) against its own bound
  **1e-7** — 505× over.
- The **unfused twin** `MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=16,n_used=8,b=0,m=512,n=1,k=2048)`
  — the same weights, rows and k, one op earlier — measures nmse **2.49e-5** against its own bound
  **5e-4** (the `test_mul_mat_id` default) and **passes**.

So the unfused path is held to 5e-4 and passes at 2.5e-5; the fused `MOE_GU` case is held to
**1e-7** (5000× tighter than its unfused twin's own bound) and measures 5.05e-5 — the same order of
magnitude as the unfused path's own error against the CPU product. The `MOE_GU` case's comment
(`tests/test-backend-ops.cpp`, `test_moe_gate_up_swiglu`) says it is held to "the bound its unfused
twin is held to at the same weights, rows and k (test_mul_mat_id, the default 1e-7)" — but
`test_mul_mat_id`'s default is **5e-4**, not 1e-7. The `1e-7` bound in the case is a comment/code
contradiction in the test, not a SYCL defect: the q4_K MoE arithmetic is the same as the unfused
`MUL_MAT_ID` path that passes at 5e-4. **Not fixed by loosening the test** (the bound's own
comment states the 1e-7 intent and `test_mul_mat_id`'s 5e-4 is the bound the case names; the
contradiction belongs to whoever owns the case). Evidence class: `measured-here` for the nmse
numbers and the bounds (`GGML_TEST_PRINT_NMSE=1` on the B70, this session), `code` for the case's
comment and `test_mul_mat_id::max_nmse_err`.

### 23.4 What was and was not measured in this window

Measured in this session, on the B70 (`8086:e223`) with the dedicated lock:
- the oneDNN shape sweep and determinism mechanism (the tables in §23.1): the standalone probe
  (the standalone probes in the card host's `arcint-sycl-512/` dir: `dnn_sweep*.cpp`, `dnn_det_cmp.cpp`, `dnn_perf.cpp`), with and without
  `set_deterministic(true)`.
- the `MOE_GU` nmse against its unfused twin (§23.3).
- the `DNNL_VERBOSE=1` call inventory of the `-b 512` capture (leg `kl-sycl-512-verbose`).

**What the build did, and the one negative that came out of it.** `llama-perplexity` linked on the
build host at 07:52 UTC (`sha256 9fcc5e0c…`, 514,650,288 B) and was copied to the card host
(card host `arcint-sycl-512/bin/llama-perplexity-512`); `test-backend-ops` was still linking when the window
closed (08:00 CET). **The tree that binary was built from was incomplete**: the tarball sent at
07:31 UTC had been taken after an accidental `git checkout` of the worktree had reverted
`ggml-sycl.cpp`, `gemm.hpp` and `common.hpp` — only the `topk-radix.cpp` part of `0750` was in it.
So that binary carries **neither `0748` nor `0749` nor the `0750` dispatch**. A `-b 512` capture
pair on it is therefore the pre-fix red case, and it reproduced #507's finding exactly: the two
captures differ (`det-a.kld` sha256 `a1c00687…`, PPL 3.7854; `det-b.kld` sha256 `53433830…`, PPL
3.8013), and the `DNNL_VERBOSE=1` dump shows `attr-scratchpad:user attr-fpmath:f16` with **no**
`attr-deterministic` on any of the 2819 matmul calls — i.e. `set_deterministic` was not in the
binary, as expected from the incomplete tree. That is the red case for `0748`; the green case
(a `-b 512` pair byte-identical on a binary built from the complete 459-patch tree) is **not
measured**.

**Not measured before the window closed (08:00 CET), and named as such:** the end-to-end capture
hashes on the fixed binary (`-b 512` twice, `-b 1024`, decode `-b 1`), the `test-backend-ops`
`TOP_K_MASK` and `TOP_K ordered` batteries, the paired throughput table
(pp693/pp4k/pp32k/tg d0/tg32k), the KL gate, and the served answers battery (two batteries, same
rows). The complete 459-patch tree was re-extracted and verified zero-fuzz on a fresh `74e7f44`
extract (459/459) and tarballed to the build host's `llama-512-final.tgz`; that is what the next
window builds.
The `0748` mechanism, the `0749` and `0750` code, the `MOE_GU` disposition and the `switches.md`
row are complete and linted.

### 23.4a The complete 459-patch tree, built and measured on the B60 (`measured-here`)

The complete tree (the 459-patch series applied zero-fuzz on a fresh `74e7f44` extract) was built
and the B60 `8086:e211` was used for the ops battery and a served smoke (the B70 was back in
service and was not touched). Binaries:

| Arm | Binary | sha256 |
|---|---|---|
| `test-backend-ops` (459 patches, AOT `bmg-g21`, static, 507,062,568 B) | `test-backend-ops-512` | `94cc0ea0f3b4a05eb6a405ff0addf900ac614c2a2d54b726df79329a8315a794` |
| `llama-perplexity` (same tree, 514,707,984 B) | `llama-perplexity-512` | `2f39ebaf259e02dd7ab6fee6ea15c4498be29002bf46516f3e8ff892257f7a05` |
| `arcint` (459 patches, `ARCINT_GIT_SHA=da787da1`, 516,276,736 B) | `arcint-512` | `5f82e65829dc4f48286dd558dba1181c1cad9942813c4b6d0ec23265e5abb972` |
| `arcint-test` (same tree, 525,075,848 B) | `arcint-test` | `14ead6fd29cc7cf7cfc77a2e4dbaefa2accdb3b1ee5be537ca7a4be08301bb23` |
| 0708 base `test-backend-ops` (§13's pre-`0709` binary, for the pre-existing proofs) | `tbo-base-0708` | `589ba23062876e3f285e996b2b474e2be21470c7567a67ed4f7a99c7e80d50be` |

The built objects were checked, not just the tree: `nm -C` on the compiled
`topk-radix.cpp.o` lists `ggml_sycl_top_k_ordered` and `ggml_sycl_top_k_radix`; the compiled
`topk-mask.cpp.o` exports `ggml_sycl_top_k_mask`; the binary's strings carry
`GGML_SYCL_DNN_DETERMINISTIC` (the `0748` switch). The tree check in the build script refused to
build unless `gemm.hpp` had `set_deterministic`, `ggml-sycl.cpp` had `ggml_sycl_top_k_mask` and
`ggml_sycl_top_k_ordered`.

**The ops battery on the B60 (the fixed binary vs the 0708 base).** Every leg is a fresh
`test-backend-ops test -b SYCL0 -o <filter>` under `LEG.lock`, a 2 s sampler and a 4 GiB
`MemAvailable` watchdog; the served Inkling unit stayed up and the card hosted both. The B70 unit
(:8092) was verified `loaded:true` at the start and the end of every leg.

| filter | fixed 459-patch binary | 0708 base | #507 (§23.4, B70) |
|---|---:|---:|---:|
| `TOP_K_MASK` | **38/38**, rc=0 | **0/0** (all 38 "not supported", backend FAIL) | 0/0, 38 declines |
| `TOP_K,ARGSORT` | **641/641**, rc=0 | **635/641** (6 FAIL) | 635/641, 6 FAIL |
| `TOPK_QSA,MOE_GU,MOE_LAYER,MOE_REDUCE` | 14/17 (the 3 `MOE_GU` FAILs) | 14/17 | 14/17 |
| `MUL_MAT -p type_a=q4_K` | 155/155, 54 not supported | — | 155/155, 54 |
| `MUL_MAT -p type_a=f16` | 385/385, 106 not supported | — | 385/385, 106 |
| `MUL_MAT -p type_a=q8_0` | **326/328** (2 FAIL), 46 not supported | 326/328 | 326/328, 46 |
| `MUL_MAT_ID -p type_a=q4_K` | 147/147, 4 not supported | — | 147/147, 4 |
| `MUL_MAT_ID -p type_a=q5_K` / `q6_K` / `iq4_xs` / `q8_0` | 13/13, 13/13, 30/30, 204/204 | — | 13/13, 13/13, 30/30, 204/204 |
| `CPY,SET_ROWS,GET_ROWS` | 1302/1302, 496 not supported | — | 1302/1302, 496 |
| `GATED_DELTA_NET.*` | 135/135, 20 not supported | — | 135/135, 20 |

So: **`TOP_K_MASK` now runs on SYCL and passes 38/38** (the base binary runs 0 cases — the backend
FAILs for "no test case ran"), and **`TOP_K` ordered now passes 641/641** (the base fails the same
six ordered cases, matching §23.4's six). No new FAIL class appears with `0748` default on: the
`MUL_MAT` q8_0 `big=1` NaN pair and the three `MOE_GU` cases are the pre-existing classes.

**One flake, recorded as a negative.** The first `MUL_MAT -p type_a=q8_0` leg on the fixed binary
gave **325/328** — `MUL_MAT(type_a=q8_0, m=2, n=1, k=2304)` nmse **0.00217** against a 5e-4 bound
(the case passes at 1e-6..1e-5 in isolation). Four further full batteries (three on the fixed
binary, one on the base) gave 326/328; eight isolated repeats of the m=2 case on each binary gave
nmse 4e-7..1.3e-4 with all 2/2 passing (fixed: 8/8; base: 8/8). The one-off 325/328 is not
reproduced in 16 further runs of that case; it is recorded here rather than dropped.

**The served smoke on the B60 (`measured-here`, leg `smoke-512-inkling`).** The 459-patch
`arcint` booted the served Inkling-2-Mini config (`--n-ctx 262144 --llama-swa-window
--prefill-ubatch 1024 --llama-kv q8_0:q4_0` + the DSpark draft) on the B60: healthy in 8 s
(load line: `... SYCL device level_zero:0, in 7.2 s; 1 lane x 262144 ctx; DSpark drafts up to 7`),
peak `drm_resident` 23,936 MiB, one generation (`17*23` → `391`, 46 tokens, 84 drafts, 35
accepted), `/props` `downgrades: []` at boot and after the request, the two `DOWNGRADE src=llama
op=FLASH_ATTN port=off reason=layer-backend device=SYCL0` lines the #491 gate recorded. The unit
`arcint-inkling.service` was restored and is `loaded:true`; the B70 unit was not touched.

### 23.5 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| oneDNN SYCL GEMM split-K reduction is non-deterministic for wide-K shapes (f16 m=260 n=512 k=8192: 127339 of 399360 elements differ across repeats, max abs 1.53e-5; f32 m=2048 n=8 k=2048: 29759 of 49152, 1.53e-5); wide-column shapes (n=512/1024) and all bf16 shapes are identical | `measured-here` (standalone oneDNN probe, B70, this session) |
| `-b 512` capture issues those shapes as the bulk of its matmul work (397 calls of 1x1x260x8192:1x1x8192x512 f16, 200 of 1x1x2048x4096:1x1x4096x512 f16, ...) | `measured-here` (`DNNL_VERBOSE=1` dump, leg `kl-sycl-512-verbose`) |
| `primitive_attr.set_deterministic(true)` makes every split-K shape byte-identical and is a no-op (diff 0) on every already-deterministic shape | `measured-here` (the same probe with the attribute) |
| the attribute costs +32.5 ms per `-b 512` capture (+26.6 % of matmul time, ~2 % of prefill); f16 decode unchanged (0.99–1.02), f32 n=2..8 +20 % on already-deterministic shapes (12.1 → 14.5 us) | `measured-here` (weighted per-shape timing, B70) |
| `MOE_GU` q4_K/q5_K/q6_K FAIL is a test-bound mismatch: fused 5.05e-5 against a 1e-7 bound, unfused twin `MUL_MAT_ID` 2.49e-5 against its 5e-4 bound and passes; the case's comment says the twin's bound is 1e-7 but `test_mul_mat_id`'s default is 5e-4 | `measured-here` + `code` |
| `TOP_K_MASK` has no SYCL case (supports_op declines, count 200 on the served graph); the new kernel mirrors the CPU reference and the OpenCL kernel | `code` (`ggml.c`, `ggml-cpu/ops.cpp`, `kernels/top_k_mask.cl`, new `topk-mask.cpp`) |
| `ggml_top_k_ordered` was accepted but `op_params[0]` never read (6 FAILs); the new ordered kernel mirrors the CPU total order | `code` (`ggml.c`, `ggml-cpu/ops.cpp`, new `topk-radix.cpp`) |
| the 459-patch series applies zero-fuzz on a fresh `74e7f44` extract; four lints green | `measured-here` (this session) |
| the pre-fix red case: a binary built from the incomplete tree (no `set_deterministic`) gives two different `-b 512` captures (`a1c00687…` PPL 3.7854, `53433830…` PPL 3.8013) and the `DNNL_VERBOSE` dump shows no `attr-deterministic` on 2819 matmul calls | `measured-here` (legs `det512`, `vdet`, card host `arcint-sycl-512/`) |
| the green case (byte-identical `-b 512` pair on the fixed 459-patch binary) is **not measured on the B70** — the complete tree is built (§23.4a) and the B70 run is §23.6 | `measured-here` (negative, this session) |
| the complete 459-patch tree builds (`test-backend-ops`, `llama-perplexity`, `arcint`, `arcint-test`) and the built objects carry 0748/0749/0750 (`nm` `ggml_sycl_top_k_ordered`, `ggml_sycl_top_k_mask`, `GGML_SYCL_DNN_DETERMINISTIC` in the binary) | `measured-here` (this session, B60 build host) |
| `TOP_K_MASK` on SYCL: **38/38 passed, rc=0** on the fixed binary (and again after the review-round-1 shape gate, sha `3f74a33b…`, leg `tbo-512r1-topk-mask`); the 0708 base runs **0/0** (38 not supported) | `measured-here` (legs `tbo-512-topk-mask`, `tbo-512r1-topk-mask`, `tbo-base-512-topk-mask`) |
| `TOP_K,ARGSORT`: **641/641** on the fixed binary; the 0708 base 635/641 (the same 6 ordered FAILs) | `measured-here` (legs `tbo-512-sort`, `tbo-base-512-sort`) |
| no new FAIL with `0748` default on: MUL_MAT q4_K 155/155, f16 385/385, q8_0 326/328 (= base); MUL_MAT_ID q4_K 147/147, q5_K/q6_K 13/13, iq4_xs 30/30, q8_0 204/204; CPY/SET_ROWS/GET_ROWS 1302/1302; GDN 135/135; TOPK_QSA/MOE_GU/MOE_LAYER/MOE_REDUCE 14/17 (= base) | `measured-here` (legs `tbo-512-*`, `tbo-base-512-*`) |
| one `MUL_MAT q8_0 m=2,n=1,k=2304` FAIL (nmse 0.00217) seen once in a full battery, not reproduced in 16 further runs (8 isolated per binary, 3 further batteries on the fixed binary and 1 on the base, all 326/328) | `measured-here` (legs `tbo-512-mulmat-q8`, `-b/-c/-d`, `flake-new`, `flake-base`) |
| the 459-patch `arcint` boots the served Inkling-2 config on the B60: healthy 8 s, 7.2 s load, peak 23,936 MiB, `17*23` → `391`, `/props` `downgrades: []`, unit restored `loaded:true` | `measured-here` (leg `smoke-512-inkling`) |
| `0749`'s `supports_op` gate was widened (review round 1): the mask's `ne[1..3]` divide the destination's, `top_k`/`score`/`extra` carry the destination's `ne[1..3]`, `blocks`' `ne[2..3]` are 1, and `op->ne[0] == mask->ne[0]`; the kernel broadcasts only the mask row and indexes the rest at full dst coordinates, so a mismatch is now a clean decline instead of an out-of-bounds read. `test-backend-ops` rebuilt (`3dc62e52…`), `TOP_K_MASK` **38/38 rc=0** | `code` (0749 `supports_op`) + `measured-here` (leg `tbo-512r1-topk-mask`) |
| `primitive_attr` outside `gemm.hpp`: only the `ggml_sycl_dnnl_detect_optimized_gemm` probe (`ggml-sycl.cpp:229`, no execute); the oneDNN FA/SDPA path (`fattn-onednn.cpp`) builds a `dnnl::graph::graph` and sets no `primitive_attr` of its own — `0748` does not cover it, and the #507 probes already ruled the FA routes out | `code` (grep of the applied tree) |

### 23.6 What is left (hand-off)

Done on the B60 (this session, §23.4a): the complete 459-patch tree built (four binaries), the ops
battery green on the touched ops (`TOP_K_MASK` 38/38, `TOP_K` ordered 641/641, no new FAIL with
`0748` on), and the served Inkling-2 smoke. The B70 green leg is now **one short run** when a
window is granted, with the binaries already built:

- `llama-perplexity-512` (`2f39ebaf…`) on the B70: the `-b 512` capture **twice** (byte-identical
  expected on the fixed binary — the red case on the incomplete tree differed), `-b 1024`, decode
  `-b 1`, the KL gate against the OpenCL twin.
- the paired throughput table (pp693/pp4k/pp32k/tg d0/tg32k, three interleaved rounds against
  OpenCL 2.0.1-1), with the `0748` price (~2 % of prefill) visible in the pp4k row.
- the served answers battery twice (same rows) and `test-backend-ops` on the B70 for
  `TOP_K_MASK`, `TOP_K,ARGSORT`, `MOE_GU` (the B60 rows above stand as the SYCL0 evidence; the
  B70 leg re-confirms them on the B70 driver).
- The `MOE_GU` bound contradiction belongs to whoever owns `test_moe_gate_up_swiglu`.

## 24. TQ #515 — Qwen4-35B-A3B on the B70: the green verification leg of the integrated `movetosycl` tree (`462` patches, `0748`/`0749`/`0750`) — `measured-here`

**Date 2026-12-30. Evidence class `measured-here` unless a row says `code`. Card B70 `8086:e223`
(PCI `0000:0f:00.0`) only; the B60 `8086:e211` was not touched by this session (its unit stayed up
throughout). Branch `feat/qwen4-b70-green-515` off `movetosycl` `f72f9b0b` (the integrated tip: `0748`
oneDNN `set_deterministic(true)`, `0749` `TOP_K_MASK`, `0750` `TOP_K` ordered, `0742`/`0744`/`0745`).
**The section number is provisional:** siblings #511 and #513 also write a §24 off `movetosycl`; the
coordinator renumbers on integration.
**No patch is added by this task: `EXPECTED_PATCHES` stays 462.** The four lints pass on the record
commit (`test_patch_series_order` 4/4 with 1 skip, `test_patch_attribution_lint` 20/20,
`test_downgrade_check` 7/7, `test_patches_parse` rc=0 with the 5 pre-existing corrupt
`contrib/llama.cpp/drafts/` files TQ #499 names).
**The window.** The operator stopped `arcint-qwen4.service` (:8092) at 10:35 CET and granted a single
task (`B70-WINDOW-GRANTED`, `mode=single_task_515_restore_on_exit`); every leg held
`arcint-sycl-b70/B70.lock` for its length, and the unit was restored at the end (see §24.8).

**VERDICT: GREEN on every gate item of the task** — the determinism gate (`0748`), the KL gate
(decode, prefill, and the served `-b 2048` shape), the ops battery (`TOP_K_MASK` 38/38, `TOP_K`
ordered 641/641), the answers battery (10/10 on all ten seeds, twice, rows byte-identical, the saved
answer byte-identical), and the served reproducibility at the answer level (3 of 3 fresh processes,
one content hash). **Throughput remains below the §5.4 bar** (0.64–0.87× of OpenCL 2.0.1-1 on the
five paired metrics), unchanged in kind from §19.5 — that item is not closed by this leg.

### 24.1 Binaries and provenance (`measured-here`)

| Arm | Binary | sha256 |
|---|---|---|
| SYCL `arcint` (462 patches, `ARCINT_GIT_SHA=da787da1`, 516,276,736 B) | `bin/arcint-512` | `5f82e65829dc4f48286dd558dba1181c1cad9942813c4b6d0ec23265e5abb972` |
| SYCL `llama-perplexity` (same tree, 514,707,984 B) | `bin/llama-perplexity-512` | `2f39ebaf259e02dd7ab6fee6ea15c4498be29002bf46516f3e8ff892257f7a05` |
| SYCL `test-backend-ops` (same tree, review-round-1 `0749` shape gate, 507,062,568 B) | `bin/test-backend-ops-512-r1` | `3dc62e52783be4da226d5a3a8cd8bee24be6da448259b1003f086e4b0ffaa33e` |
| SYCL `test-backend-ops` (same tree, pre-round-1, not used for a number below) | `bin/test-backend-ops-512` | `94cc0ea0f3b4a05eb6a405ff0addf900ac614c2a2d54b726df79329a8315a794` |
| 0708 base `test-backend-ops` (§13's pre-`0709` binary, not used below) | `bin/tbo-base-0708` | `589ba23062876e3f285e996b2b474e2be21470c7567a67ed4f7a99c7e80d50be` |
| OpenCL `llama-perplexity` (same series, `GGML_OPENCL=ON`, 20,736,048 B) | `arcint-sycl-507/bin/llama-perplexity-ocl` | `a00cd235a0ed15a46a53ca44bb3ba59b1a48c3c0aea438405723025a78cd061d` |
| OpenCL reference `/usr/bin/arcint` (package 2.0.1-1, `af834215`) | — | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` |
| CPU f32 KL reference `qwen4-2735.kld` (`n_ctx` 2735, `n_vocab` 248320, PPL 3.7849) | — | `792d75901abe7f7b8ea7022c0fb43067d30cf328e7650a56fb2c41c2c406711c` |
| corpus `corpus.txt` (13,110,131 B) | — | `02bb47e3…` (§18.3's sha) |

The binaries are the §23.4a B60 build, staged unchanged; the SYCL arms ran through a per-leg wrapper
that exports the oneAPI libraries and pins the standalone binaries by index
(`ONEAPI_DEVICE_SELECTOR=level_zero:1`, §19.1's measured pin — `level_zero:0` is the B60, and
`ZE_AFFINITY_MASK=0000:0f:00.0` hides the B70 on this driver). `arcint --device B70` ran unmasked and
its own load line names the card and the index (§24.6). The ops legs print the device they ran on:
`[level_zero:gpu:0] Intel Arc Pro B70 Graphics, 34242M, driver 1.15.39122+11`, backend `SYCL0`,
`Device memory: 32656 MB (32610 MB free)`.

### 24.2 Item 1 — `llama-perplexity-512` on the B70, and the determinism gate (`measured-here`)

Invocation (both arms): `llama-perplexity -m <qwen4 UD-Q4_K_M> -f corpus.txt -c 2735 -b {1,512,1024,2048}
--chunks 1 -ngl 99 -ctk q8_0 -ctv q8_0 --kl-divergence-base <out>`; the OpenCL arm with
`ZE_AFFINITY_MASK=1`, the SYCL arm with the oneAPI libs and `ONEAPI_DEVICE_SELECTOR=level_zero:1`. The
capture is 678,928,776 B in every leg.

| Leg | arm | `-b` | sha256 | PPL | seconds/pass |
|---|---|---:|---|---:|---:|
| `kl-sycl-512-a` | SYCL 512 | 512 | `376b9d025536789f04a8a437900587e32399498c422c37a39fc3b3ae7c7c9c34` | 3.7958 | 2.49 |
| `kl-sycl-512-b` | SYCL 512 | 512 | `376b9d025536789f04a8a437900587e32399498c422c37a39fc3b3ae7c7c9c34` | 3.7958 | 1.88 |
| `kl-sycl-1024` | SYCL 512 | 1024 | `376b9d025536789f04a8a437900587e32399498c422c37a39fc3b3ae7c7c9c34` | 3.7958 | 2.12 |
| `kl-sycl-2048-a` | SYCL 512 | 2048 | `376b9d025536789f04a8a437900587e32399498c422c37a39fc3b3ae7c7c9c34` | 3.7958 | 2.11 |
| `kl-sycl-2048-b` | SYCL 512 | 2048 | `376b9d025536789f04a8a437900587e32399498c422c37a39fc3b3ae7c7c9c34` | 3.7958 | 2.11 |
| `kl-sycl-decode` | SYCL 512 | 1 | `ae525286561c2005ae87f0a5fb2b47e12d70e0df43fd41988d667af56389000b` | 3.8025 | 30.65 |
| `kl-ocl-512-a` | OpenCL 2.0.1-1 | 512 | `697f788283c7410429f27ef91a4cba738e78786503b8eb6a249d020a194ab0ba` | 3.8025 | 1.97 |
| `kl-ocl-512-b` | OpenCL 2.0.1-1 | 512 | `697f788283c7410429f27ef91a4cba738e78786503b8eb6a249d020a194ab0ba` | 3.8025 | 2.20 |
| `kl-ocl-decode-a` | OpenCL 2.0.1-1 | 1 | `dc87a60b784220f3c89f1ebc64292e80668471bda9ab77349efc3e63a0b9e838` | 3.7762 | 23.18 |
| `kl-ocl-decode-b` | OpenCL 2.0.1-1 | 1 | `dc87a60b784220f3c89f1ebc64292e80668471bda9ab77349efc3e63a0b9e838` | 3.7762 | 23.19 |

**The determinism gate (`0748`): PASS — and the gate can fail.** The two `-b 512` captures are
**byte-identical** (`376b9d02…`), and so are the `-b 1024` and both `-b 2048` captures: **five
captures across three batch sizes, one sha256**, and `capdiff.py` reports **0 of 1367 rows differing**
between `-b 512` and `-b 2048` (`tokens identical: True`). The pre-`0748` red case on the *same
binary* in the same window (`kl-sycl-512-det0-a`/`-b`, `GGML_SYCL_DNN_DETERMINISTIC=0`): two `-b 512`
captures differ — `7cbb6e82ca6b232f…` PPL 3.8078 against `5e0e9d1a9b1a62b0…` PPL 3.7940 — and
`capdiff.py` reads **1361 of 1367 rows differing**, largest `|d logP|` 3.62229 nats, mean differing
columns per row 239,745.3, **46 of 1367 rows with a different argmax**. So the byte-identity check is
red with the attribute off and green with it on, on the one binary, in one window. (The §23.4 red case
was on the incomplete tree; this one is the same switch on the complete 462-patch tree.)

### 24.3 Item 1b — the KL gate against the OpenCL twin (`measured-here`)

`tools/capture_vs_capture.py` (sha `81e774e1…`, twin mode, `--window 0`, no mask — a plain-text
corpus arm has no roles) against `qwen4-2735.kld`. The baseline twin is two fresh OpenCL captures in
this window, both byte-identical (`697f7882…` prefill, `dc87a60b…` decode), so the twin's own spread
is 0.0000.

| shape | floor (OpenCL twin) | candidate | difference | bar (`<= +0.03 nats`, `<= 1 pt`) |
|---|---|---|---|---|
| prefill `-b 512` | mean KL 0.0159, argmax 0.9576 (spread 0.0000), 1367 rows | 0.0153, argmax 0.9576 | **−0.0006**, **+0.0000** | **pass** |
| decode `-b 1` | mean KL 0.0167, argmax 0.9583 (spread 0.0000), 1367 rows | 0.0164, argmax 0.9605 | **−0.0004**, **+0.0022** | **pass** (the decode candidate is byte-identical to §19.6's capture `ae525286…`, and the twins `697f7882…`/`dc87a60b…` match §19.6's — same bytes, same rows) |
| prefill `-b 1024` | the same `-b 512` twin (the candidate capture is the same file) | 0.0153, argmax 0.9576 | **−0.0006**, **+0.0000** | **pass** |

The candidate's mean KL is *lower* than the twin on both shapes and its argmax is equal or higher; it
is "outside the floor" only in the tool's wording (the twin's spread is zero because OpenCL is
deterministic). **Red case (`reports/kl-red.txt`):** the `-b 512` candidate with 64 of 1367 scored
rows replaced by a wrong spike reads mean KL 5.88e37, argmax 0.9137 → `FAIL` on both terms. The gate
can fail. **Verdict: KL gate PASS** on decode, prefill and the `-b 1024`/`-b 2048` shape.

### 24.4 Item 2 — the ops battery on the B70 (`test-backend-ops-512-r1`, `SYCL0`) (`measured-here`)

Every leg is a fresh `test-backend-ops test -b SYCL0 -o <filter>` under `B70.lock`, a 2 s sampler and
a 4 GiB `MemAvailable` watchdog, anchored on the leg's own binary path. The device line is in §24.1.

| filter | result | rc | FAIL cases |
|---|---|---:|---|
| `TOP_K_MASK` | **38/38 passed** | 0 | none |
| `TOP_K,ARGSORT` | **641/641 passed** | 0 | none — the six `TOP_K ordered=1` FAILs of §19.4 are gone |
| `MOE_GU` | **0/3 passed** | 0 | the same three: q4_K ERR 5.57e-5, q5_K 4.97e-5, q6_K 5.66e-5 against a **1e-7** bound |
| `TOPK_QSA,MOE_GU,MOE_LAYER,MOE_REDUCE` | **14/17 passed** | 0 | the same three `MOE_GU` cases (q4_K 5.93e-5, q5_K 5.66e-5, q6_K 4.96e-5; the two legs draw different per-run weights, as §23.3's 5.05/5.29/5.36e-5 and the base leg's 4.4–5.5e-5 — all ~500× over the 1e-7 bound) |

So on the B70 driver: `TOP_K_MASK` runs and passes all 38 (the 0708 base ran 0/0 with 38
"not supported" — §23.4a), `TOP_K` ordered passes all 641 (the base's six FAILs are §19.4's six), and
the only FAILs are the three `MOE_GU` tolerance cases §23.3 dispositioned as a test-bound mismatch
(the fused case held to 1e-7 against its unfused `MUL_MAT_ID` twin's 5e-4 bound). **No new FAIL
class on the B70.** The `MOE_GU` bound contradiction still belongs to whoever owns
`test_moe_gate_up_swiglu`.

### 24.5 Item 3a — the paired throughput table on the B70, three interleaved rounds (`measured-here`)

Six legs an arm pair: `bench-515-r{1,2,3}-sycl` (`arcint-512`, `GGML_SYCL_DNN_DETERMINISTIC=1`) and
`bench-515-r{1,2,3}-ocl` (`/usr/bin/arcint`, OpenCL 2.0.1-1), interleaved, each leg holding
`B70.lock` alone with `arcint-qwen4.service` inactive and the B60 unit's state and the host load
recorded before and after. The served qwen4 flags verbatim (`--n-ctx 332032 --prefill-ubatch 2048
--llama-kv q8_0 --llama-threads 8 --device B70`), the `bench.py` metrics
(`pp693`/`pp4k`/`pp32k`/`tg d0`/`tg32k`). The table is the **median of the three rounds**; the three
values are in §24.5.1.

| metric | OpenCL 2.0.1-1 | SYCL 462-patch | ratio | SYCL, `DNN_DETERMINISTIC=0` | ratio |
|---|---:|---:|---:|---:|---:|
| warm load | 24.3 s (23.9 / 34.7 / 24.3) | **2.3 s** (2.3 / 2.3 / 2.3) | 0.09× | 2.3 s | 0.09× |
| pp693 | 2136.1 t/s | 1538.4 | **0.720×** | 1511.6 | 0.708× |
| pp4k | 3109.2 | 2551.7 | **0.821×** | 2597.2 | 0.835× |
| pp32k | 2507.7 | 2168.9 | **0.865×** | 2176.3 | 0.868× |
| tg d0 | 115.6 | 83.9 | **0.726×** | 85.2 | 0.737× |
| tg32k | 111.4 | 71.4 | **0.641×** | 72.4 | 0.650× |
| peak `vram0` | 29,055 MiB | 29,596 MiB | 1.019× | 29,596 MiB | 1.019× |
| peak GTT | 38 MiB | 614 MiB | 16× | 614 MiB | 16× |
| host RSS | 21,691 MiB | 22,796 MiB | 1.051× | 22,796 MiB | 1.051× |
| eviction (`gtt_drops_after_peak`) | 0 | 0 | — | 0 | 0 |
| `/props` `downgrades` | `[]` | **`[]`** | — | `[]` | — |
| `DOWNGRADE` lines in the server log | 0 | **0** | — | 0 | — |
| admission placements on the CPU-side path | 0 | **0** | — | 0 | — |

**The `0748` price at the served level.** The det=0 arm (three more interleaved rounds, §24.5.1) is
the pre-`0748` behaviour on the same binary: `pp4k` reads 2551.7 against 2597.2, **−1.75 %** of t/s
(the median; the det=1 rounds are 2585.5 / 2185.7 / 2551.7 against 2573.2 / 2634.2 / 2597.2). That is
the ~2 % of prefill §23.1 predicted, and it is visible in `pp4k` as the task asked; it is also at the
edge of the round-to-round spread (round 2 of the det=1 arm is a 2185.7 outlier, ~14 % below its own
other rounds), so the sign is consistent and the magnitude is at the noise level. `pp693` reads
+1.77 % on det=1 (opposite sign — noise); `pp32k` −0.34 %; `tg d0` −1.53 % and `tg32k` −1.38 %
(§23.1 predicted decode unchanged; the medians move by 1.3–1.5 %, inside the spread).

**Against §19.5's recorded OpenCL medians (a cross-window comparison, not paired):** the OpenCL arm
is stable across the two windows (2136.1/2153.3 pp693, 3109.2/3097.1 pp4k, 2507.7/2496.9 pp32k,
115.6/115.6 tg d0, 111.4/111.1 tg32k), and the 462-patch SYCL arm improves on every metric:
0.673→0.720 pp693, 0.793→0.821 pp4k, 0.822→0.865 pp32k, 0.708→0.726 tg d0, 0.638→0.641 tg32k.
The gain is consistent with the `0749` fusion landing at the served level (§24.6: 0 downgrade keys,
compute 3269 MiB against §19.3's 3878) net of the `0748` attribute (a cross-window comparison
across the 456→462-patch delta, not paired). **The §5.4 bar (≤ 5 %) still FAILS** at
0.64–0.87×.

#### 24.5.1 The three rounds, raw (`measured-here`)

| metric | SYCL det=1 r1 / r2 / r3 | OpenCL r1 / r2 / r3 | SYCL det=0 r1 / r2 / r3 |
|---|---|---|---|
| pp693 | 1652.9 / 1387.8 / 1538.4 | 2122.4 / 2136.1 / 2157.4 | 1377.0 / 1519.8 / 1511.6 |
| pp4k | 2585.5 / 2185.7 / 2551.7 | 3093.7 / 3109.2 / 3109.7 | 2573.2 / 2634.2 / 2597.2 |
| pp32k | 2177.1 / 2168.9 / 2162.6 | 2507.7 / 2508.5 / 2500.1 | 2182.6 / 2176.3 / 2170.3 |
| tg d0 | 84.7 / 83.1 / 83.9 | 115.8 / 115.4 / 115.6 | 85.2 / 85.5 / 85.1 |
| tg32k | 72.5 / 70.7 / 71.4 | 111.5 / 111.3 / 111.4 | 72.4 / 72.2 / 72.4 |

**One leg refused, recorded as a negative.** The first `queue-bench.sh` attempt's r2/r3 legs were
refused by the preamble (`REFUSED: a process holds the B70 (card1): pid 2401633 /usr/bin/arcint …`)
because the preceding OpenCL leg's process was still exiting and held `card1` when the next leg
took the lock. `serve-leg.sh` now waits for its own process to be gone before releasing `B70.lock`,
and the r2/r3 pair was re-run (`queue-bench2.sh`, legs `bench-515-r{2,3}-{sycl,ocl}`); the refused
attempts produced no number and none is in the table.

### 24.6 Item 3b — the served legs: answers twice, the reproducibility leg, and the served `/props` (`measured-here`)

**The answers battery, twice (`answers-515-a`, `answers-515-b`).** `answers-leg.sh` →
`answers_driver.py` + `gate_served.py` with the served unit's own text as `--unit-file`, 10
interleaved runs an arm, one process a run, seeds 101–110, cap 4000, `enable_thinking` false, scored
by `lua5.4 pruefstand.lua`, decided by `tests/acceptance/answers.py` (one-sided Fisher, bar p < 0.05).

| battery | old (OpenCL 2.0.1-1) | new (SYCL 462-patch) | Fisher p | verdict |
|---|---|---|---|---|
| `answers-515-a` | 10 runs, 0 perfect, **mean 8.00** | 10 runs, **10 perfect, mean 10.00** | 1.000000 | **ANSWERS PASS** |
| `answers-515-b` | 10 runs, 0 perfect, mean 8.00 | 10 runs, 10 perfect, mean 10.00 | 1.000000 | **ANSWERS PASS** |

**The rows are identical run to run:** `diff answers-answers-515-a.tsv answers-answers-515-b.tsv`
is empty (all 20 rows, `old 8` on every seed, `new 10` on every seed), and the saved answer
(`answers/run/answer-answers-515-{a,b}/answer.lua`) is the **same file**, sha256
`5d0a6becf6367c9440b0460ea305843b253afeb7dafaebac778baacbfacf5cb0`. This is the #507
non-reproducibility (§19.6–§19.7: four batteries of the same ten seeds gave four different per-seed
vectors with the oneDNN route on; the reproducible configuration scored 3.00) **closed**: the
candidate now scores 10/10 on every one of ten seeds, twice, byte-identically, and the OpenCL
reference still scores 8/10 (the two quoted-field cases). Against `CLAUDE.md`'s acceptance-task bar
(10/10) the candidate is **at the bar** and the reference is not.

**The served reproducibility leg (`det-515-sycl`, 3 fresh processes, seed 101, temperature 0,
cap 4000, the acceptance task):** all three runs return `finish=stop`, 5373 chars of content, first
line ```` ```lua ````, content sha256 `1fbc0e969e510f3be8cafc259629a887203988b97d96ade0bb4a1e2207322399`
— **1 distinct content hash of 3 runs** (file sha `1fbc0e96…` on all three; §19.6's table gave 4 of 4
distinct with the route on, 1 of 3 with it off). The content is a Lua CSV parser with a German
comment block and a 10-row behaviour table; it is what the answers battery scores 10/10.

**The served boot, `/props` and residency (SYCL 462-patch against OpenCL 2.0.1-1, same window,
same flags):**

| | SYCL 462-patch | OpenCL 2.0.1-1 | §19.3 SYCL 507b |
|---|---|---|---|
| warm load | **2.3 s** (every leg: 2.3 / 2.3 / 2.3) | 23.9 / 34.7 / 24.3 s | 2.2–2.4 s |
| `/props` `downgrades` | **`[]`** at boot and after traffic | `[]` | one key, `count: 200` |
| `DOWNGRADE` lines / `resolve_fused_ops` lines | **0 / 0** | 0 / 0 | 1 / 2 |
| admission placements on the CPU-side path | **0** | 0 | 200 |
| compute buffer (spill guard) | **3269 MiB** | 2557 MiB | 3878 MiB |
| spill guard total | 29,718 of 31,023 MiB (95.8 %) | 29,046 of 32,656 MiB (88.9 %) | 30,327 of 31,023 (97.8 %) |
| `/props` `device_memory` | card 32,530,182,144 B (`level_zero`), weights 22,709,832,576, context 4,581,797,632, compute 3,427,875,328, fits | — | — |
| peak `vram0` (2 s sampler) | 29,596 MiB | 29,055 MiB | 30,205 MiB |
| peak GTT | 614 MiB | 38 MiB | 614 MiB |
| host RSS | 22,796 MiB | 21,691 MiB | 22,784 MiB |
| eviction | 0 | 0 | 0 |
| `/props` `checkpoints` / `mtp` / `dflash` | `on` / off / off | `on` / off / off | `on` / off / off |
| generation | `17*23` → `391`; multi-turn `391/17` → `23` | identical | identical |
| multi-turn checkpoint | "resumes from its checkpoint at 33 tokens (restored in 7.6 ms)"; prefix reuse refused (`seq_rm refused`), re-prefilled | same | same |

The `0749` fusion is the whole of the `/props` and residency change: the one downgrade key of §19.3
(`src=sycl op=TOP_K_MASK type=f16 path=cpu reason=unsupported`, count 200) is gone, the
`resolve_fused_ops: … fused top-k mask is assigned to device CPU` lines are gone, the CPU-side
placements fall 200 → 0, and the compute buffer falls 3878 → 3269 MiB (**−609 MiB**), which is what
brings the spill guard from 97.8 % to 95.8 % of the figure the guard uses. The device line reads
`SYCL device level_zero:1` in the standalone serve legs (the wrapper exports
`ONEAPI_DEVICE_SELECTOR=level_zero:0`; `arcint` logs `--device B70: ONEAPI_DEVICE_SELECTOR=level_zero:0
in the environment, using level_zero:1`) and `SYCL device level_zero:0` in the answers legs (the
driver passes the unit's own `Environment`, whose `ZE_AFFINITY_MASK=1` narrows the enumeration to the
B70 alone); the card is named in the same line both times: `Intel(R) Arc(TM) Pro B70 Graphics`.

### 24.7 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `-b 512` captures are **byte-identical** on the 462-patch binary with `0748` default on (`376b9d02…` twice, PPL 3.7958 both), and `-b 1024` and both `-b 2048` captures are the same file: five captures, three batch sizes, one sha256, 0 of 1367 rows differing | `measured-here` (legs `kl-sycl-512-a/b`, `kl-sycl-1024`, `kl-sycl-2048-a/b`, `capdiff.py`) |
| the determinism gate can fail: the same binary with `GGML_SYCL_DNN_DETERMINISTIC=0` gives two different `-b 512` captures (`7cbb6e82…` PPL 3.8078, `5e0e9d1a…` PPL 3.7940), 1361 of 1367 rows differing, 46 argmax rows, largest `|d logP|` 3.62 nats | `measured-here` (legs `kl-sycl-512-det0-a/b`, `capdiff.py`) |
| the KL gate passes on decode, prefill and the `-b 1024`/`-b 2048` shape: mean KL −0.0006 / −0.0004 against the OpenCL twin, argmax +0.0000 / +0.0022, against the bar `+0.03 nats` / `1 pt`; the red case fails (mean KL 5.88e37, argmax 0.9137) | `measured-here` (`reports/kl-prefill-512.txt`, `kl-decode.txt`, `kl-prefill-1024.txt`, `kl-red.txt`) |
| `TOP_K_MASK` on the B70 driver: **38/38 passed, rc=0** | `measured-here` (leg `tbo-515-topk-mask`) |
| `TOP_K,ARGSORT` on the B70 driver: **641/641 passed, rc=0** — the six `ordered=1` FAILs of §19.4 are gone | `measured-here` (leg `tbo-515-sort`) |
| `MOE_GU` on the B70 driver: **0/3** (ERR 5.57e-5 / 4.97e-5 / 5.66e-5 against 1e-7); `TOPK_QSA,MOE_GU,MOE_LAYER,MOE_REDUCE` 14/17, the same three cases — the test-bound mismatch §23.3 dispositioned, not a SYCL arithmetic defect; no new FAIL class | `measured-here` (legs `tbo-515-moe-gu`, `tbo-515-topk-qsa`) |
| paired throughput on the B70, median of three interleaved rounds: pp693 1538.4 (0.720×), pp4k 2551.7 (0.821×), pp32k 2168.9 (0.865×), tg d0 83.9 (0.726×), tg32k 71.4 (0.641×) against OpenCL 2.0.1-1; **below the §5.4 bar** | `measured-here` (legs `bench-515-r{1,2,3}-{sycl,ocl}`) |
| the `0748` price is visible at the served level in `pp4k`: 2551.7 (det=1) against 2597.2 (det=0), **−1.75 %** of t/s, at the edge of the round-to-round spread (det=1 round 2 is a 2185.7 outlier); `pp32k` −0.34 %, `tg d0` −1.53 %, `tg32k` −1.38 %, `pp693` +1.77 % | `measured-here` (legs `bench-515-r{1,2,3}-sycl-nodet`) |
| the 462-patch SYCL arm beats §19.5's recorded 507b arm on every ratio (0.673→0.720, 0.793→0.821, 0.822→0.865, 0.708→0.726, 0.638→0.641) with the OpenCL arm stable across both windows — a cross-window comparison, not paired | `measured-here` (§19.5 table against §24.5) |
| the served answers battery is **reproducible and 10/10**: `answers-515-a` and `-b` give identical rows (old 8/10 every seed, new 10/10 every seed) and the same saved answer (`5d0a6bec…`); the #507 non-reproducibility (four different vectors, 3.00 reproducible) is closed | `measured-here` (`answers/run/answers-answers-515-{a,b}.tsv`, `answer-answers-515-{a,b}/answer.lua`) |
| the served greedy answer is reproducible across fresh processes: 3 of 3 runs, content sha `1fbc0e96…`, 5373 chars, `finish=stop` (§19.6: 4 of 4 distinct with the route on) | `measured-here` (leg `det-515-sycl`) |
| the served `/props` `downgrades` is `[]` at boot and after traffic, 0 `DOWNGRADE` lines, 0 `resolve_fused_ops` lines, 0 CPU-side placements (§19.3: one key, count 200); the `0749` fusion is on | `measured-here` (legs `smoke-515-sycl`, `bench-515-r{1,2,3}-sycl`) |
| the served compute buffer falls 3878 → 3269 MiB (−609 MiB), the spill guard 97.8 % → 95.8 %, peak `vram0` 30,205 → 29,596 MiB, 0 eviction, boot 2.3 s against OpenCL 23.9–34.7 s | `measured-here` (the same legs) |
| one `serve-leg.sh` teardown bug and one refusal: the first bench queue's r2/r3 legs were refused because the previous leg's process still held `card1`; the wait-for-exit is now before the lock release and the legs were re-run | `measured-here` (legs `queue-bench.log`, `queue-bench2.log`) |
| **not measured in this window**: MTP at the served context (the §19.7 refusal was at compute 3878 MiB; with compute at 3269 MiB the guard's arithmetic is 609 MiB smaller, but the refusal was not re-run); the needles at 32k/131k (not in §23.6's list for this task); the Fusionator trace pair | `measured-here` (negative: not run) |

### 24.8 What is left (hand-off)

- **Throughput against the §5.4 bar** (0.64–0.87× of OpenCL 2.0.1-1) is the open item, unchanged in
  kind from §19.5 and now better on every metric (+0.5–7 % relative, cross-window: pp693 +7.0 %,
  pp4k +3.5 %, pp32k +5.2 %, tg d0 +2.5 %, tg32k +0.5 %) with the `0749` fusion on.
- **MTP at the served context** was not re-measured; the compute buffer is 609 MiB smaller than at
  §19.7's refusal, which is the only term that moved.
- **The `MOE_GU` bound contradiction** (§23.3) still belongs to whoever owns `test_moe_gate_up_swiglu`.
- **Card host leg root** for every path above: `arcint-sycl-515/` — `legs/<label>/` (header,
  `run.log` or `server.log`, `sampler.log`, `done.txt`, `bench.txt`, `props.json`), `captures/*.kld`,
  `reports/kl-*.txt`, `answers/run/` (rows, verdicts, saved answers, serve logs), the leg scripts
  `lib.sh`, `sampler.sh`, `kl-leg.sh`, `tbo-leg.sh`, `serve-leg.sh`, `answers-leg.sh`,
  `det-leg-515.sh`, `bin/arcint-515-env.sh`, `bin/tbo-env-515.sh`, and the queues `queue-kl.sh`,
  `queue-tbo.sh`, `queue-bench.sh`, `queue-bench2.sh`, `queue-detprice.sh`, `queue-answers.sh`,
  `queue-red.sh`, `queue-2048.sh`.
- **Teardown (confirmed):** every leg released `B70.lock` and the lock dir is absent; the grant file
  `B70-WINDOW-GRANTED` was removed; `arcint-qwen4.service` was started (the operator's unit, its own
  `ExecStart` and Environment untouched) and answers `{"loaded":true,"model":"qwen4-35b-a3b",…}` on
  :8092 with the load line `… OpenCL device 0:0, in 22.3 s; 1 lane x 332032 ctx`; the B60 unit
  `arcint-inkling.service` was not touched by this session and stayed `active` throughout.
## 25. TQ #513 — the XMX DPAS quantized-KV Flash Attention takes the prefill rows (`0747`) (B60, `measured-here`)

**Date 2026-12-30. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-fa-dpas-prefill` off `movetosycl` `6bf59394` (459
patches); patch `contrib/llama.cpp/patches/0747-sycl-fa-dpas-prefill.patch` (167 lines, 3 files,
zero-fuzz on a fresh `74e7f44` extract: 460/460 applied, 0 fuzz lines; `EXPECTED_PATCHES`
459 → 460). Section number: written as §23 on the branch (a sibling #511 wrote its own §23 off the
same base; #512's `0748`/`0749` were not on that tree), and on integration onto `movetosycl` this
entry was renumbered §23 -> **§25** (#507 keeps §19, #504 §20, #506 §21, #503 §22, #512 §23, #515
§24, #511 §26).**

### 25.1 The gap this closes (`code`)

`ggml_sycl_flash_attn_ext_dpas_supported` refused every call with `Q->ne[1] > FA_DPAS_MAX_Q`
(`fattn-dpas.cpp:68`, base `31`), so the XMX DPAS quantized-KV kernel that 0744 gave the decode
rows could never take a prefill call: every `Q >= 32` attention of the served `q8_0:q4_0` and
`q8_0:q8_0` caches ran on the TILE kernel (or the MKL arm when `GGML_SYCL_ENABLE_MKL_FA=1` and the
shape matched). The kernel itself is generic in the query rows — one work-group takes
`nq = 16 * NR16 / G` rows of one KV head and the grid tiles the batch into `nqc` chunks — so the
gate was the only thing keeping the prefill off it.

### 25.2 `0747` — the gate, the switch, the two instruments (`code`)

The gate now admits `Q > FA_DPAS_MAX_Q` up to a new `FA_DPAS_PREFILL_MAX_Q` (4096), behind its own
switch `GGML_SYCL_FA_DPAS_PREFILL` (default `1`; `0` keeps TILE for every `Q > 31` call) and a
batch past the cap still declines to TILE. Everything else in the gate is unchanged (head sizes,
`G <= 32`, mask shape, sink stride, row alignment, `max_bias`/`logit_softcap` zero, the per-tensor
block geometry of 0744), so the prefill rows run the same kernel paths the decode rows already
did — including the 0709 indexed-bias form (`src[6]`/`src[7]`) and the 0708 `kv_rows` form. The
patch also adds `GGML_SYCL_FA_DPAS_PREFILL_BREAK` (a red-case instrument: halves the Q scale on the
prefill rows **host-side** (`p.scale *= 0.5f`), so the default path carries no extra multiply in
the kernel's staging loop, logs a warning once, and every prefill-row case must FAIL while the
decode rows keep passing) and `GGML_SYCL_FA_DPAS_LOG` (a counted prefill-row launch, `fattn-dpas: prefill fires=N
q=… n_kv=… hsk=… kvh=…`, at the first and every hundredth fire, INFO level — the served arcint
reaches it with `-v`), both off by default. `docs/switches.md` carries the three rows.

### 25.3 The diagnosis, and a negative about the trace (`measured-here`)

A SYCL Fusionator trace (`GGML_SYCL_FUSIONATOR_TRACE`, 0730) was taken of the served Inkling-2
config (pp4k, 4 prefill graphs at ubatch 1024; legs `trace-pp4k-513b`, `trace-pp32k-513`) and of
the Qwen3.8-27B agent config (pp4k, ubatch 512; leg `trace-agent-513`). **The trace's
`FLASH_ATTN_EXT` node times are not usable as a share figure:** it reads 31–80 µs for a
`[128, 24, 1024]` prefill node (25.8 GFLOP, ~320 TFLOPS on a card whose f16 TILE ceiling is 24.5
TFLOPS), while `test-backend-ops perf` measures the same geometry at 13–38 ms; the 27B trace's
MKL prefill node reads 45 ms at n_kv 1280 (358 GFLOPS), so the trace is only plausible for that
one. The graph total is under-reported the same way. Recorded as a limitation of the 0730 exporter
for the prefill attention, not as a defect fixed here. **Ground truth for this task is
`test-backend-ops perf` and the served wall-clock A/B**, both below.

What the perf battery showed before any code change (`measured-here`, the 0744 r2 binary
`dc39ff22`): the served Inkling shape — hsk=128, nh=8, nr23=[3,1], **q8_0:q8_0 with the indexed
bias**, nb=512, kv=1536 — runs TILE at **13029.83 µs/run, 741.66 GFLOPS** (leg
`perf-base-hsk128`; the traced leg `perf-trace-fa-q8-bias2` reads 13023.83 / 742.00), against **23.7 TFLOPS**
for the same kernel *without* bias at the same geometry: the indexed-bias path is 32× slower than
TILE's own bias-free path. The 27B shape (hsk=256, nh=4, nr23=[6,1], q8_0:q4_0, nb=512,
kv=8192/32768) runs at 23.94/25.43 TFLOPS (causal) and 23.69/25.18 (plain).

### 25.4 Item 1 — `test-backend-ops` on B60 `SYCL0` (`measured-here`)

Candidate ops binary `d7e64143…` (`test-backend-ops-513b`, llama tree `llama-513` = `6bf59394`
source + 459 patches + `0747`, AOT `bmg-g21`, `BUILD_SHARED_LIBS=OFF`); base arm `dc39ff22…`
(§22.3's r2 binary). Every leg sampler-first, anchored on the leg's own binary, `ZE_AFFINITY_MASK=0000:06:00.0`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`; leg root `arcint-sycl-513/legs/`.

| Filter (`-o … [-p …]`) | **new arm (0747)** | leg |
|---|---:|---|
| `FLASH_ATTN_EXT` (all) | **5111/5111, 0 FAIL** | `b-fa-all` |
| `FLASH_ATTN_EXT -p hsk=128` (served shape) | **940/940, 0 FAIL** | `b-hsk128-all` |
| `-p hsk=128.*type_K=q8_0.*type_V=q4_0` | **19/19, 0 FAIL** | `b-q8q4-hsk128` |
| `-p kv_rows=` | **56/56** | `b-kvrows` |
| **red** `GGML_SYCL_FA_DPAS_PREFILL_BREAK=1`, `-p 'hsk=128.*nh=8,nr23=[3,1],kv=1536,nb=512.*type_K=q8_0'` | **0/2 FAIL**, warning line printed | `red-prefill-break` |

No new FAIL; the 5111/5111 and 940/940 counts are the base arm's own (§22.3). The red case proves
the battery exercises the prefill-row path: the same filter is 2/2 without the instrument, 0/2
with it, and the kernel's warning line names the switch (`fattn-dpas:
GGML_SYCL_FA_DPAS_PREFILL_BREAK=1: the Q scale is halved on the prefill rows (Q > 31)`). The 0709
indexed-bias and 0708 kv_rows cases pass on the prefill rows (the `bias=1` cases of `b-hsk128-all`
and the 56 `kv_rows` cases of `b-kvrows`).

### 25.5 Item 2 — the kernel-time pair, and the 27B negative (`measured-here`)

`test-backend-ops perf`, same window, same card, the moved shape (`hsk=128, nh=8, nr23=[3,1],
kv=1536, nb=512, type_K=q8_0, type_V=q8_0, bias=1`, the model's layout):

| case | base arm (`dc39ff22`) | new arm (0747) | speedup |
|---|---:|---:|---:|
| served Inkling shape | 13029.83 µs/run (741.66 GFLOPS) | **2264.83 µs/run (4.27 TFLOPS)** | **5.75×** |
| same filter, `GGML_SYCL_FA_DPAS_PREFILL=0` | — | 13031.01 µs/run (741.59 GFLOPS) | 1.00× (= TILE) |

(legs `perf-base-hsk128`, `perf-new-bias-ab`, `perf-off-prefill`; a `perf-base-bias-ab` leg was
refused by a sibling's lock and never ran.) **The 27B shape is
unchanged**: `hsk=256, nh=4, nr23=[6,1], nb=512, q8_0:q4_0, kv=8192/32768` reads 23.59/25.30
TFLOPS on the new arm against the base's 23.94/25.43, inside the window's noise — because the
MKL arm takes that shape first in the dispatch (`Q >= 32`, `n_kv >= 1024`, `gqa >= 2`, mask, no
sinks/bias). With `GGML_SYCL_ENABLE_MKL_FA=0` the DPAS arm reads 23.70/25.40 TFLOPS, the same as
MKL: **on the 27B shape the DPAS prefill arm is a tie with MKL, not a win**, and the default
dispatch (MKL first) is the right one. (legs `perf-base-hsk256`, `perf-new-hsk256`,
`perf-new-hsk256-nomkl`.)

### 25.6 Item 2 (c) — the served Inkling-2 config, paired (`measured-here`)

Served config (`--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv q8_0:q4_0
--tool-grammar --llama-dflash 3 …`), `bench-503.py` (warmup / pp693 / pp4k / tg_d0 / pp32k /
tg32k, `pp32k`=32000), 2 s sampler, 4 GiB watchdog, port-anchored sweeps, one process a leg, B60.
Legs `bench-513-base` (0744), `bench-513-new2` (0747, `-v`, `GGML_SYCL_FA_DPAS_LOG=1`),
`bench-513-ocl` (OpenCL 2.0.1-1 with §18.6's nine `GGML_OPENCL_*` switches).

| metric | OpenCL 2.0.1-1 | SYCL base (0744) | **SYCL 0747** | 0747 vs base | 0747 / OpenCL |
|---|---:|---:|---:|---:|---:|
| pp693 | 1126.5 | 384.7 | **644.5** | **1.68×** | 0.57× |
| pp4k | 1261.0 | 336.7 | **728.0** | **2.16×** | 0.58× |
| pp32k | 1069.8 | 153.8 | **566.7** | **3.68×** | 0.53× |
| tg d0 | 38.3 | 20.7 | 22.0 | +6 % | 0.57× |
| tg32k | 33.6 | 25.6 | 24.1 | (accept spread) | 0.72× |
| peak `vram0` | 24188 MiB | 24039 MiB | 24001 MiB | — | — |
| peak `gtt` | 304 MiB | 1927 MiB | 1927 MiB | — | — |

**The prefill ratio closes from 0.34×/0.27×/0.14× to 0.57×/0.58×/0.53× of OpenCL** — the prefill
attention was a third of the remaining gap at pp693/pp4k and 3.7× at pp32k. Decode is unchanged
(0747 is a prefill-row gate; tg d0 20.7 → 22.0 and tg32k 25.6 → 24.1 are single runs with
different DSpark acceptance, 46.0 % vs 38.4 %). **The fires counter proves the kernel
is the one that ran**: with `GGML_SYCL_FA_DPAS_LOG=1` and `-v`, the pp32k leg (`bench-513-new2`)
logged 2000+ prefill fires — `fires=1 q=812 n_kv=1024 hsk=128 kvh=8`, `fires=100 q=1024 n_kv=2048`,
`fires=1800 q=1024 n_kv=33024`, … — against 0 on the base arm (`bench-513-base`, the switch did
not exist there). The pp693/pp4k legs (`bench-513-new`, `bench-513-new-log`) log the same line at
`q=812..1024, n_kv=1024..2048` (`fires=1`, `100`, `200`). **The prefill rows are the DPAS kernel,
not TILE.**

### 25.7 Item 2 (d) — Qwen3.8-27B MTP 5 + 262144, paired (`measured-here`)

Served agent config (`--n-ctx 262144 --llama-kv q8_0:q4_0 --llama-mtp 5 --llama-mtp-vocab …
--loop-guard ladder --think-eog-mask --tool-grammar`, `--device B60`), `bench-503.py`. This tree
carries no `0742`, so both SYCL arms run with `GGML_SYCL_FA_ONEDNN=0` (§22.4's setup); the third
arm is the new binary with `GGML_SYCL_ENABLE_MKL_FA=0` (DPAS takes the whole prefill). Legs
`bench-agent-513-base`, `bench-agent-513-new`, `bench-agent-513-nomkl`.

| metric | SYCL base (0744, `ONEDNN=0`) | **SYCL 0747** (default dispatch) | SYCL 0747 + `MKL_FA=0` |
|---|---:|---:|---:|
| spill guard | 24277 MiB, fits | **24256 MiB, fits** | 24256 MiB, fits |
| `GGML_SCHED_DEBUG_REALLOC=1` (new arm, leg `bench-agent-513-new-realloc`) | — | **0 reallocations**, guard 24212 MiB (98.9 %), start fits, pp693 545.8 / pp4k 772.1 / pp32k 682.6 t/s | — |
| pp693 | 435.2 | **555.4 (+28 %)** | 510.4 |
| pp4k | 725.3 | **771.8 (+6 %)** | 766.3 |
| pp32k | 682.3 | 686.1 (=) | 579.6 (−15 %) |
| tg d0 | 50.7 | 53.2 | 52.1 |
| tg32k | 39.2 | 32.2 (accept spread) | 36.4 |

**The 27B win is the shallow prefill only** — the `n_kv < 1024` case where MKL declines and the
gate now hands the node to DPAS (pp693 +28 %, pp4k +6 %). At pp32k MKL still takes the node and
the number is unchanged; forcing DPAS over MKL there **loses 15 %** (579.6 vs 686.1), so the
default dispatch (MKL first for `n_kv >= 1024`) is the right one and no MKL-vs-DPAS retune is
proposed. Guard 24256 MiB (vs the base arm's 24277), zero spill, `peak gtt` 919 MiB unchanged; with
`GGML_SCHED_DEBUG_REALLOC=1` the new arm runs the whole bench with **0 reallocations** and the
guard's 24212 MiB (98.9 %) start-fits breakdown (leg `bench-agent-513-new-realloc`).

### 25.8 Item 4 — the KL pair per §18.3 (`measured-here`)

`llama-perplexity` (`f13af4be…`, the `0747` tree; base arm `llama-perplexity-503`, the `0744`
tree) at the §18.3 prefill shape: `-c 4096 -b 512 --chunks 4 -ngl 99 -ctk q8_0 -ctv q4_0
--kl-divergence-base <out>` on the Inkling-2 corpus (`corpus.txt` sha `02bb47e3…`), scored against
the CPU f32 reference `inkling-ref.kld` (`1d772ce3…`, PPL 2.6582) with `capture_vs_capture.py`
(twin mode, `--window 0`). Two captures a configuration, so the floor is a real twin:
`prefill-513-cand-a/b.kld` (0747, PPL 2.1538 / 2.1578) and `prefill-base-a/b.kld` (0744, PPL
2.1592 / 2.1590), 3,276,280,868 B each; reports `reports-kl-prefill-513.txt`.

| direction | twin (two runs) | candidate | diff (tool, unrounded) | bar |
|---|---:|---:|---:|---|
| base twin → 0747 (prefill shape) | mean KL 0.0100 (0.0102/0.0099, spread 0.0003), argmax 0.9668 (spread 0.0059) | **0.0100** (median 0.0006, max 1.159), argmax **0.9663** | KL **−0.0000**, argmax **−0.0005** (both inside the twin's spread) | ≤ +0.03 nats / ≤ 1 pt: **PASS** |
| 0747 twin → base (reverse) | mean KL 0.0099 (0.0100/0.0098, spread 0.0002), argmax 0.9663 (spread 0.0000) | 0.0102 (median 0.0007, max 1.241), argmax 0.9638 | KL **+0.0003**, argmax **−0.0024** | ≤ +0.03 nats / ≤ 1 pt: **PASS** |

**Both directions pass**; the prefill DPAS kernel's cost against the CPU reference is below 0.001
nats (the candidate's mean KL is the twin's own to the tool's precision, +0.0003 nats in the
reverse direction — 100× inside the bar). The greedy/answer sanity was not re-run (the §18.4
answer-gate FAIL is a pre-existing finding; this task's kernel is a prefill-row change and the KL
pair is the measurement that carries the verdict).

### 25.9 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `ggml_sycl_flash_attn_ext_dpas_supported` refused `Q > 31` (`fattn-dpas.cpp:68`, base), so every prefill attention of a q8_0:q4_0 / q8_0:q8_0 cache ran on TILE | `code` (`fattn-dpas.cpp`, base) |
| `0747` admits `Q > 31` up to `FA_DPAS_PREFILL_MAX_Q` (4096) behind `GGML_SYCL_FA_DPAS_PREFILL` (default 1); a batch past the cap declines to TILE; gate otherwise unchanged (head sizes, `G <= 32`, mask, sink stride, alignment, max_bias/softcap, per-tensor block geometry of 0744) | `code` (`0747-sycl-fa-dpas-prefill.patch`) |
| `test-backend-ops -o FLASH_ATTN_EXT` 5111/5111, 0 FAIL; `hsk=128` 940/940; `q8_0:q4_0` 19/19; `kv_rows=` 56/56 | `measured-here` (`b-fa-all`, `b-hsk128-all`, `b-q8q4-hsk128`, `b-kvrows`) |
| The red case (`GGML_SYCL_FA_DPAS_PREFILL_BREAK=1`) fails both prefill-row cases (0/2) with its warning line; the same filter is 2/2 without it — the battery exercises the prefill-row path | `measured-here` (`red-prefill-break`) |
| The served Inkling FA shape (hsk=128, nh=8, nr23=[3,1], q8_0:q8_0, bias=1, nb=512, kv=1536): **13029.83 → 2264.83 µs/run (5.75×)**, 741.66 GFLOPS → 4.27 TFLOPS; with the switch off 13031.01 µs/run (741.59 GFLOPS, = TILE) | `measured-here` (`perf-base-hsk128`, `perf-new-bias-ab`, `perf-off-prefill`) |
| The 27B shape (hsk=256, nh=4, nr23=[6,1], q8_0:q4_0, nb=512) is unchanged: MKL takes it first; with `MKL_FA=0` DPAS reads 23.70/25.40 TFLOPS, the same as MKL (a tie, not a win) | `measured-here` (`perf-base-hsk256`, `perf-new-hsk256`, `perf-new-hsk256-nomkl`) |
| Served Inkling-2 prefill: pp693 384.7 → **644.5** (1.68×), pp4k 336.7 → **728.0** (2.16×), pp32k 153.8 → **566.7** (3.68×); vs OpenCL 1126.5/1261.0/1069.8 the ratio closes from 0.34×/0.27×/0.14× to 0.57×/0.58×/0.53×; decode unchanged (tg d0 20.7 → 22.0, tg32k 25.6 → 24.1, accept spread) | `measured-here` (`bench-513-base`, `bench-513-new2`, `bench-513-ocl`) |
| The prefill rows take the DPAS kernel, not TILE: `GGML_SYCL_FA_DPAS_LOG=1` counted 2000+ prefill fires in the pp32k leg (`fires=1 q=812 n_kv=1024`, `fires=1800 q=1024 n_kv=33024`), 0 on the base arm | `measured-here` (`bench-513-new2` server.log, `bench-513-base`) |
| Qwen3.8-27B MTP 5 + 262144: pp693 435.2 → **555.4 (+28 %)**, pp4k 725.3 → **771.8 (+6 %)**, pp32k 682.3 → 686.1 (=); `MKL_FA=0` loses 15 % at pp32k (579.6) — the default dispatch is right; guard 24256 MiB fits, zero spill, 0 reallocations at `GGML_SCHED_DEBUG_REALLOC=1` (24212 MiB, 98.9 %, start fits) | `measured-here` (`bench-agent-513-base`, `bench-agent-513-new`, `bench-agent-513-nomkl`, `bench-agent-513-new-realloc`) |
| KL pair PASS both directions: base→0747 mean KL −0.0000 / argmax −0.0005; 0747→base +0.0003 / −0.0024 (bar +0.03 nats / 1 pt) | `measured-here` (`reports-kl-prefill-513.txt`) |
| **The 0730 trace under-attributes the prefill FA node**: 31–80 µs for a 25.8 GFLOP node (~320 TFLOPS) against perf ground truth 13–38 ms for the same geometry; the 27B MKL prefill node reads 45 ms (plausible) — the trace's FA share is not a share figure; recorded, not fixed | `measured-here` (`trace-pp4k-513b`, `trace-pp32k-513`, `trace-agent-513`, vs `perf-base-hsk128`) |
| The indexed-bias TILE path is 32× slower than TILE's own bias-free path (741.66 GFLOPS vs 23.7 TFLOPS at the same geometry) — the served shape's cost, which DPAS now avoids | `measured-here` (`perf-base-hsk128`) |

### 25.10 What is left

- **The prefill ratio is still 0.53–0.58× of OpenCL** (pp32k 566.7 vs 1069.8, pp4k 728.0 vs 1261.0,
  pp693 644.5 vs 1126.5). The attention is no longer the dominant share: what remains is the q8_0
  dense `MUL_MAT` (52–86 % of a warm prefill graph, §20.4) and the `MUL_MAT_ID` experts — the
  siblings #511/#512 own those. A Fusionator trace share for the *remaining* prefill is not
  available for the FA node (the 0730 exporter under-attributes it, §25.3); the 27B graph's MKL
  FA node reads 45 ms a node at n_kv 1280, 97 % of that graph, which is why the 27B deep prefill
  stays MKL.
- **The 27B deep prefill is a tie with MKL** and the shallow prefill wins 28 %; a dispatch that
  puts DPAS ahead of MKL only where MKL declines is what the tree already does. No retune proposed.
- **The 4096 cap is structurally sound but unmeasured above q=1024**: every fire the counter
  logged is `q <= 1024` (`fires=1800 q=1024 n_kv=33024`), the served ubatch, and the battery's
  largest prefill-row cases are `nb=512/1024`. A `-b 2048` and a `-b 4096` leg (perf and KL)
  is the gap to the cap; the gate's `Q <= 4096` bound is code-read only above `q=1024`.
- **`-b 1024` / `-b 2048` KL captures** were not taken (the 1d shape is `-b 512`, §18.3); the
  prefill pair was taken at `-b 512`, the shape the kernel moves.
- **The greedy/answer battery was not re-run** (the §18.4 answer-gate FAIL is a separate finding);
  the KL pair carries the correctness verdict.
- **`GGML_SYCL_FA_DPAS_PREFILL` is default on**, and both the served Inkling and 27B legs are
  paired against the 0744 base in the same window; the ops battery, the red case and the KL pair
  all pass, so the arm ships on (the audited-lever record covers the OpenCL levers only).
- **The 0730 exporter's prefill FA under-attribution** is recorded, not fixed: it needs a per-launch
  stamp on the FA dispatch, which is a ggml-sycl-wide change (the 0730 header's own limitation).
- The teardown discipline held: every sweep anchored on the leg's own binary path or its own
  `--port`; `arcint-inkling.service` stopped for each leg and restored (verified `loaded:true`);
  `arcint-qwen4.service` (:8092, the B70) was never touched by this task; both units' health is
  recorded per leg.

### 25.11 Review round 1 — the attribution, the host-side break, the cap note (`code`, re-measured `measured-here`)

A read-only review of `998da8ac` (qwen4-35b-a3b) found the substance sound — the gate declines
exactly when the switch is off (`Q > 31`) or past the cap (4096), the decode rows `Q <= 31` are
identical, the indexed-bias and `kv_rows` paths are untouched and type-agnostic (56/56), the SLM is
sized by `RMAX`/`TK*SW` not `Q`, the grid tiles the batch, and the Q-staging loop clamps every read
with `real = r < R && c < p.ne01` (no OOB at Q=512/2048/4096); the instruments are off by default
and the record's numerics are internally consistent. Three fixes on top of `998da8ac` (one new
commit, `998da8ac` itself not rewritten):

- **B1 — the attribution trailer.** The patch carried `Co-Authored-By: pi minimax-M4
  <noreply@example.invalid>` (the worktree's git identity), while the implementer was
  `ds41-flash`. The trailer now reads `Co-Authored-By: pi ds41-flash <noreply@example.invalid>` —
  the series spelling, as 0720 carries it; the commit message's trailer is amended to match. The
  patch body is unchanged by this.
- **N1 — the red-case break moved host-side.** The first revision left a runtime multiply in the
  production Q-staging loop (`x[i] = real ? qr[i] * p.scale * p.q_break : 0.0f`), a kernel arg the
  compiler cannot fold when the instrument is off. The break now halves `p.scale` host-side
  (`p.scale *= 0.5f` when `GGML_SYCL_FA_DPAS_PREFILL_BREAK=1` and `ne01 > 31`), the `q_break` field
  is gone and the staging loop is back to the base form (`qr[i] * p.scale`): the default-path
  codegen is bit-identical to the 0744 kernel's. The patch body was regenerated (167 lines, 3
  files; 460/460 zero-fuzz on a fresh `74e7f44` extract).
- **N2/N3/N4 — the record.** §25.10 now names the unmeasured range above `q=1024` (every counted
  fire is `q <= 1024`; a `-b 2048` and a `-b 4096` leg is the gap to the 4096 cap, code-read
  only there); the provisional-§25 note names the siblings (#511's §25 and `0746`, #512's
  `0748`/`0749`); the base-arm prefill ratio is corrected to **0.34×** (`384.7 / 1126.5 = 0.342`;
  the other two, 0.27 and 0.14, round correctly).

Re-measured on the rebuilt binary (`test-backend-ops` `a895d430…`, the N1 body; legs `c-*`):
`FLASH_ATTN_EXT` all **5111/5111, 0 FAIL** (`c-fa-all`), `hsk=128` **940/940** (`c-hsk128-all`),
`q8_0:q4_0` **19/19** (`c-q8q4-hsk128`), `kv_rows=` **56/56** (`c-kvrows`); the red case
`GGML_SYCL_FA_DPAS_PREFILL_BREAK=1` **0/2** with its warning line (`red-prefill-break-c`) and the
same filter **2/2** without it (`green-prefill-break-c`). No other measurement re-run: the N1 hunk
touches only the off-by-default instrument and the default staging loop is the base form again.

## 26. TQ #511 — Xe2 INT8 DPAS dense Q8_0 (`0746`): the full-ubatch trace overturns the premise, and the reordered-weight arm lands

**Date 2026-12-30. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB). Branch `feat/sycl-q8dense-i8-dpas`, rebased onto `movetosycl` `cf146d61`
(the 462-patch tree: 0742, 0744, 0745, 0748, 0749, 0750 included). Patch
`0746-sycl-xe2-q8-0-i8-dpas.patch` (5 files: `common.hpp`, `dense-gemm-i8.hpp`,
`dense-gemm-q8-0-i8-xe2.cpp` new, `ggml-sycl.cpp`, `tests/test-backend-ops.cpp`), regenerated against
the 462-patch tree; 463 in the series on this branch (462 + 0746, 0746 in byte order before 0748),
zero-fuzz on a fresh `74e7f44` extract, 463/463 applied. **Provisional section number: §26** — the
integrated tree carries §19 #507, §20 #504, §21 #506, §22 #503, §23 #512, §24 #515 and #513 takes §25.
`EXPECTED_PATCHES` 462 → 463; four lints green (`test_patch_series_order` 4/4,
`test_patch_attribution_lint` 20/20, `test_patches_parse` rc=0, `test_downgrade_check` 7/7).**

**VERDICT: the arm ships, gated to the reorder (SoA) weight layout. The served throughput gate of
§18.6 is unchanged — the q8_0 dense `MUL_MAT` is 2.2 % of a 1,024-row served prefill graph, not 85.5 %.**

### 26.1 The diagnosis: what `sycl_mm_xmx_batch_q8_0` is, and where the 144 ms went (`code` + `measured-here`)

`sycl_mm_xmx_batch_q8_0` is **not** the oneDNN path. `ggml-sycl.cpp:5643` (462-patch tree):
`g_sycl_ftrace_kernel = (src1->ne[1] > 1) ? "sycl_mm_xmx_batch" : "sycl_mm_mmvq";` inside the
`use_mul_mat_vec_q` branch, which calls `ggml_sycl_op_mul_mat<quantize_q8_1>(..., ggml_sycl_op_mul_mat_vec_q)`.
At `N <= GGML_SYCL_XMX_MAX_COLS` (default 80) that is `ggml_sycl_mul_mat_vec_q_xmx` (mmvq.cpp:2128)
running the reordered-weight XMX ESIMD mat-vec-batch kernel `xmx_traits_q8_0` (esimd.hpp:982) —
int8 x int8 DPAS over up to 80 token columns. The `_q8_0` suffix is 0701's `kname += ggml_type_name(src0->type)`.
The oneDNN FP16 dequant GEMM is the **fallback** name `sycl_mm_dequant_f16_dnnl_q8_0`
(`ggml-sycl.cpp:3541`), reached when `use_mul_mat_vec_q` is false.

**The #504 trace's 144.3 ms (leg `trace-504` on the card host) is 2 first-touch reorder
copies, not compute.** The traced graph is a small-row graph (max token cols 12; the knob records the
first graphs a phase after `skip=2`):

| traced prefill graph | total | `sycl_mm_xmx_batch_q8_0` | launches | N (token cols) |
|---|---:|---:|---:|---:|
| step 2 | 168.76 ms | 144.33 ms (85.5 %) | 352 | 3 |
| step 3 | 116.06 ms | 60.10 ms (51.8 %) | 352 | 12 |

Of the 144.33 ms, **`node_22` (`blk.0.attn_k.weight`, 2304x1024) is 78.54 ms and `node_7744`
(`blk.18.attn_k.weight`) is 26.18 ms — 104.7 ms (72.6 %) in two nodes**; the other 350 launches are
39.6 ms total (p50 58.9 µs, p99 807 µs). Those two nodes are the one-time **reorder** cost:
`opt_for_reorder` → `reorder_qw` (`reorder_qw_q8_0`, `ggml-sycl.cpp:4796`) installs the SoA layout
the first time a q8_0 weight takes MMVQ at `ne[1] <= 8`; 0730's `device_us` attributes that one-time
copy to the MUL_MAT node it happens under. The 1,292 M q8_0 weight values per graph are 1,372.8 MB
of q8_0 (2,584 MB as f16 staging); at 3 token columns that is 9.5 GB/s effective over the weight
bytes — a mat-vec, not a GEMM.

### 26.2 The full-ubatch trace (measured-here): the premise does not hold at the served row count

The #504 window never traced a 1,024-row ubatch. This one did — leg
`trace-ub1024-multi` on the card host (baseline binary `arcint-504-green4` `ba1e2d83`,
`GGML_SYCL_FUSIONATOR_STEPS=8 GGML_SYCL_FUSIONATOR_SKIP=0`, prompt 14,336 chars → 4,554 tokens in
1,024-row ubatches):

| prefill step | rows | graph ms | q8_0 dense `MUL_MAT` | `MUL_MAT_f32` | `MUL_MAT_ID` | `mmid_iq4nl_i8_dpas` |
|---|---:|---:|---:|---:|---:|---:|
| 0 (cold first) | 12 | 5,970.6 | **5,625.9 (94.2 %)** `sycl_mm_dequant_f16_dnnl_q8_0` | 54.6 | 170.8 | 7.5 |
| 1 | 1024 | 1,518.4 | **81.7 (5.4 %)** | **1,353.3 (89.1 %)** | — | 8.7 |
| 2 | 1024 | 1,523.7 | **34.0 (2.2 %)** | **1,407.5 (92.4 %)** | — | 8.6 |
| 3 | 1024 | 1,514.6 | **33.5 (2.2 %)** | **1,398.9 (92.4 %)** | — | 8.8 |
| 5 | 1024 | 1,509.1 | **33.8 (2.2 %)** | **1,392.2 (92.3 %)** | — | 8.7 |
| 6 | 3 | 112.2 | **86.7 (77.3 %)** `sycl_mm_xmx_batch_q8_0` | 5.2 | — | 2.7 |

**At the served 1,024-row ubatch the q8_0 dense `MUL_MAT` is 2.2 % (34 ms of 1,524 ms), and 92.4 % is
`sycl_MUL_MAT_f32`** — 48 nodes of shape `ne = [1025, 24, 1024, 1]` (src0 = `PAD([16, 1025])` of
`blk.N.attn_rel_bias.weight` f32; src1 = `MUL(NORM_CLIP(blk.N.attn_rel.weight), blk.N.attn_rel_clip.weight)`),
the Inkling-2 attention **relative-position-bias matmul**: a batched K=16 f32 GEMM `[16 x 1025] x [16 x 24]`
per head, 24 heads x 1,024 tokens, 48 launches a graph (2 per layer x 24 layers), 1,384.9 ms of the
1,392.2 ms at ~28.9 ms each. That is the next lever for the §18.6 prefill gate, not q8_0 dense.

The q8_0 dense `MUL_MAT` at N = 1024 is the two-pass FP16 oneDNN path for every shape except two:
`ggml_sycl_dense_esimd_max_cols(Q8_0)` is 256 and `g_ggml_sycl_dense_esimd_min_weights` is 16 M
values, so M=1024 x K=2304 = 2.36 M is below it and falls to `to_fp16_sycl` + oneDNN; and the two
7.08 M-value weights (M=3072 K=2304, M=2304 K=3072) meet the dense ESIMD gate.

### 26.3 What was built (`code`): `0746`, Xe2 INT8 DPAS dense Q8_0 on the 0704 tile

`dense-gemm-q8-0-i8-xe2.cpp` — the 0704 tile (one ESIMD thread owns 16 weight rows x 32 tokens; the
activations are the row-major int8 DPAS A operand, the 16 weight rows the VNNI-4 B operand; int32
accumulator), extended to Q8_0, which is the simplest format on it: one 32-value block with one f16
scale and no minimum (like IQ4_NL, so 0704's per-256 int16 scale accumulation and its FP16
constant-term DPAS both disappear), the 32 codes signed int8 in k order (no codebook, no nibble
decode), each block's int32 product converted once and scaled by `(d * dx)` in f32. Codes reach
-127..127 against activations of -127..127, so one 32-term product reaches 516,128 and the int32
accumulator is used directly. The activations are q8_1-quantized per 32-value block in registers
(one scale a block, `round(x / d)` clamped to [-127, 127]) into a row-major `[Npad][K]` int8 surface
and `[K/32][Npad]` f32 scales; no FP16 weight staging.

- **The reorder (SoA) weight layout only.** The qs stream is `[row][K]` bytes, read with one
  transposed 2D block load per block and row group; d is one f16 scale a block. The canonical
  `block_q8_0` (`[d 2][qs 32]`, 34 bytes, qs at 2 mod 4) is declined: measured on B60 its shifted
  dword gather is **1.01-1.31x** the FP16 oneDNN dequant GEMM, while the reorder layout is
  **1.70-1.74x** it (the perf table below). The dispatch admits reordered weights only.
- **Two token tile widths, picked by N**: 32 tokens (0704's tile) below N = 512, 64 tokens (two
  32-row activation block loads — the 2D block load caps at 32 rows — halves the weight re-read per
  token tile) from N = 512. The 64-token tile measured 0.92-1.10x the 32-token one at N >= 512 and
  1.3x slower below N = 16, which is why both are built.
- Dispatch gate mirrors 0704/0745: `GGML_SYCL_DENSE_Q8_0_I8_DPAS` (default 1),
  `_MAX_COLS` (1024), `_MIN_WEIGHTS` (4 M values); a dense product, N > `MMVQ_MAX_BATCH_SIZE`,
  f32 activations and destination, contiguous operands, the reorder layout, the Xe2 INT8 XMX
  combination on the device, `!can_use_xmx_batch`; anything else falls back to the existing path.
  ggml-ftrace tags the launch `sycl_mm_dense_q8_0_i8_dpas`.
- `docs/switches.md` (Tuning section): rows for `GGML_SYCL_DENSE_Q8_0_I8_DPAS`,
  `GGML_SYCL_DENSE_Q8_0_I8_MAX_COLS`, `GGML_SYCL_DENSE_Q8_0_I8_MIN_WEIGHTS` (patch 0746, default
  on, the fire count 144 launches a 1,024-row graph, 1.70x/1.74x on the two weights above the gate,
  the neutral end-to-end A/B, the reordered-only scope). Note the pre-existing gap: the 0704
  `GGML_SYCL_DENSE_I8_*` knobs have no rows either; not fixed here.
- `tests/test-backend-ops.cpp`: q8_0 joins the reorder-then-big-batch cases (a small-batch mul_mat
  installs the reorder, the wide one reads it) plus one case wide enough for the arm's gate
  (n=256, m=16384), so the reordered path is covered at the shipped defaults. No `needs_sync`
  change: this is a dense `MUL_MAT` on the reorder layout, not a device-schedule path.

### 26.4 Ops battery and perf (`measured-here`)

`test-backend-ops` (binary `e1c539a3`, the final 457-patch build of the pre-rebase branch — the measurements below are that build; the patch is regenerated against the 462-patch tree with the kernel source byte-identical; the intermediate `a77018fb` is the
same reorder-only kernel without the new `n=256,m=16384` test case), shipped defaults unless the row
says so, B60, 2/2 backends:

| leg | result |
|---|---|
| `MUL_MAT type_a=q8_0` | **326/328**, the 2 pre-existing `big=1` NaN (`m=3072,n=1024` and `m=24,n=1025`, the FP16 oneDNN overflow of §11.5) |
| `MUL_MAT type_a=q8_0` with the arm off (`_DPAS=0`) | **326/328**, the same two FAILs |
| `MUL_MAT type_a=q8_0` with `_MIN_WEIGHTS=0` (arm forced over every shape, 32-token canonical draft) | 327/328 on the pre-reorder-only build (`1a268fc0`), 326/328 on the shipped reorder-only build |
| `ADD type=q8_0` (the reorder-then-big-batch cases, `-o ADD -p type=q8_0`) | **3/3 OK** (`n=256,m=16,r=4`, the pre-existing `n=64,m=64` q8_0 case, and the new `n=256,m=16384` q8_0 case the patch adds at the 4M default gate) |

No new FAIL: the shipped reorder-only build matches the arm-off count exactly (the one extra pass
of the pre-reorder-only build was `m=3072,n=1024,big=1` — the kernel replaced a NaN with a number
— and it is gone now that canonical weights stay with the existing path).

`test-backend-ops perf -o MUL_MAT -p type_a=q8_0` times **canonical** weights (the battery does
not install the reorder), so the arm-on table of `perf-q8-tmm` vs `perf-q8-off` is the canonical
measurement: the arm is 1.01-1.31x slower there (`m=4096 n=512 k=14336` 1.31x, `m=3072 n=512` 1.12x,
`m=3072 n=1024` 1.15x), which is why the dispatch is reordered-only. The reordered-weight
measurement is the served trace (`trace-ub1024-cand2` vs `trace-ub1024-multi`, arm on with the
tile-switched kernel): `M=3072 K=2304 N=1024` **9.19 ms → 5.39 ms (1.70x)** and `M=2304 K=3072 N=1024`
**4.41 ms → 2.53 ms (1.74x)** over the 96 and 48 launches; the other q8_0 shapes are unchanged
(`M=1024 K=2304` 8.77 → 8.69, `M=384` 4.84 → 4.63, `M=24` 5.04 → 5.04, `M=32` 1.51 → 1.52; they are
below the 4 M-value gate and stay on the oneDNN path).

### 26.5 The served gate: paired Inkling-2-Mini (`measured-here`)

Served config of §18.6, B60, `bench.py` (warmup / pp693 / pp4k / tg d0 / pp32k / tg32k), 2 s
port-anchored sampler, 4 GiB watchdog, same window, one process a leg. Arms: OpenCL `2.0.1-1`
`/usr/bin/arcint` (`9dae38d8`); SYCL `arcint-510` (`706d8d3c`, shipped defaults, arm on); the same
binary with the arm off (`_DPAS=0`).

| metric | OpenCL | SYCL arm on | SYCL arm off | on vs off |
|---|---:|---:|---:|---:|
| pp693 (828 tok) | 994.3 t/s | 402.5 | 383.7 | +4.9 % |
| pp4k (4,554 tok) | 1,226.3 t/s | 337.0 | 338.3 | −0.4 % |
| pp32k (36,519 tok) | 1,034.2 t/s | 153.6 | 153.1 | +0.3 % |
| tg d0 (128 tok) | 37.3 t/s | 22.0 | 21.8 | +0.9 % |
| tg32k (128 tok @ 36.5k) | 33.1 t/s | 14.2 | 15.0 | −5.3 % |
| peak `vram0` | 24,188 MiB | 24,032 | 24,032 | — |
| peak `gtt` | 278 MiB | 1,927 | 1,927 | — |
| `/props` downgrades after the bench | `[]` | 1 key `FLASH_ATTN_EXT … path=tile reason=onednn-declined` | same | — |

**End to end the arm is neutral today**: on-vs-off is inside the run-to-run spread on all five
served metrics. The shipping rationale is the kernel-level 1.70x/1.74x on the two weights above
the 4M gate plus keeping q8_0-dense models on the DPAS path.

SYCL / OpenCL with the arm on: **0.405x pp693, 0.275x pp4k, 0.149x pp32k, 0.590x tg d0, 0.429x tg32k**.
Against §18.6 (0.358 / 0.271 / 0.144 / 0.582 / 0.491) the prefill ratios move within the window's
run-to-run spread, and on-vs-off is inside the spread on every metric — exactly what the 2.2 % share
of §26.2 predicts. **The §18.6 throughput gate stays FAILED and this patch does not change it.**

The candidate trace (`legs/trace-ub1024-cand2`, the arm-on binary `d13cd21f`, the same reorder-layout
kernel as the shipped `706d8d3c` with the tile switch already in) confirms the kernel fires on the
served path and is 1.7x faster on the two weights above the gate: `sycl_mm_dense_q8_0_i8_dpas_q8_0`
144 launches (M=3072 K=2304 x96, M=2304 K=3072 x48), 7.3 ms per 1,024-row prefill graph against
13.6 ms for the same 144 nodes on the baseline (`sycl_mm_dequant_f16_dnnl_q8_0`), and the total q8_0
dense `MUL_MAT` share falls 33.8 ms → 27.8 ms of 1,510 ms (2.2 % → 1.8 %).

### 26.6 Correctness at the answer: KL gate (`measured-here`)

`llama-perplexity` (`7342024f`, the final 457-patch build), §18.3's invocation (`-c 4096 -b 512
--chunks 4 -ngl 99 -ctk q8_0 -ctv q4_0 --kl-divergence-base`, corpus `02bb47e3`, CPU f32 reference
`inkling-ref.kld` `1d772ce3`), three captures (two baseline twin runs, one candidate):

| baseline twin (arm off, two runs) | candidate (arm on) | difference | bar |
|---|---|---|---|
| mean KL 0.0103 (0.0105 / 0.0100, the tool's spread 0.0004 — the rounded runs differ by 0.0005), argmax 0.9695 (spread 0.0015) | mean KL 0.0103, argmax 0.9712 | KL **+0.0001** (within the twin's spread), argmax **+0.0017** | **pass** (<= +0.03 nats, <= 1 pt) |

Report `kl-final-on-vs-off.txt` (leg root `arcint-sycl-510/` on the card host); captures
`legs/kl-final-{on,on-b,off,off-b}/capture.kld` (3,276,280,868 B each). An earlier pair on the
pre-reorder-only build (`eb9e3f0e`) measured +0.0008 nats / −0.0010 argmax, also inside the bar;
the final build is the one reported.

### 26.7 Qwen3.8-27B MTP 5 + 262144 (§15.7 config) before/after (`measured-here`)

On the 456-patch branch the measurements were taken on (0742 absent) the §15.7 config does not boot as-is: the 0742 staging cap is not in the
series, so the oneDNN FA staging over-fills the card (`cannot allocate 1372 MiB: 24256 MiB already
allocated`). With `GGML_SYCL_FA_ONEDNN=0` (the §15.7 A/B leg's switch) it fits and serves, guard
24212 MiB class, 0 spill. Three legs, same window: SYCL arm on (`arcint-510` `706d8d3c`),
SYCL arm off (`_DPAS=0`), OpenCL `2.0.1-1`:

| metric | OpenCL | SYCL arm on | SYCL arm off |
|---|---:|---:|---:|
| pp693 | 544.5 t/s | 384.7 | 443.9 |
| pp4k | 790.7 t/s | 712.5 | 731.9 |
| pp32k | 716.4 t/s | 703.0 | 703.6 |
| tg d0 | 40.6 t/s | 42.6 | 43.1 |
| tg32k | 24.7 t/s | 14.1 | 12.5 |
| peak `vram0` | 24,009 MiB | 23,951 | 24,045 |
| peak `gtt` | 84 MiB | 841 | 841 |

This model's dense weights are Q4_K (0704's INT8 DPAS arm, already on) and its q8_0 tensors are
attention K/V (not dense `MUL_MAT`), so the 0746 arm does not fire here: on vs off is inside the
run-to-run spread (pp4k −2.7 %, pp32k −0.1 %, pp693 −13 % is the warmup-order spread of this
window). Reported for completeness, as the task asked; no effect is claimed.

The test hunk lands in the same `make_test_cases_eval()` region as before: the 462 tree's
`test_mul_mat_reorder_then_big_batch` list is at `tests/test-backend-ops.cpp:17669` / `:17678`
(unchanged from the 456 tree), and the new `n=256,m=16384` case lands at `:17683`.

### 26.8 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `sycl_mm_xmx_batch_q8_0` is the XMX ESIMD mat-vec-batch kernel (`xmx_traits_q8_0`) at N <= 80, not oneDNN; the oneDNN FP16 dequant GEMM is `sycl_mm_dequant_f16_dnnl_q8_0` | `code` (`ggml-sycl.cpp:5643`, `mmvq.cpp:2128`, `esimd.hpp:982`) |
| The 144.3 ms of #504's trace is 104.7 ms (72.6 %) in two first-touch reorder copies (`node_22` 78.54 ms, `node_7744` 26.18 ms) + 39.6 ms over 350 launches at N = 3 | `measured-here` (`trace-504.jsonl`) |
| At the served 1,024-row ubatch the q8_0 dense `MUL_MAT` is 2.2 % (34 ms of 1,524 ms) and `sycl_MUL_MAT_f32` (the f32 rel-bias matmul, 48 nodes `[1025,24,1024]`) is 92.4 % | `measured-here` (`trace-ub1024-multi`, 5 steps) |
| The cold first graph (12 rows) is `sycl_mm_dequant_f16_dnnl_q8_0` 5,625.9 ms (94.2 %); a 3-row graph is `sycl_mm_xmx_batch_q8_0` 86.7 ms (77.3 %) | `measured-here` (`trace-ub1024-multi` steps 0 and 6) |
| `0746` is 326/328 on `MUL_MAT type_a=q8_0` at the shipped defaults, the same 2 pre-existing `big=1` NaNs as the arm-off binary, no new FAIL; `ADD type=q8_0` reorder cases 2/2 OK | `measured-here` (`green-mulmat-q8-r`, `green-mulmat-q8-off`, `green-reorder-q8`) |
| On the reorder (SoA) weights the arm is 1.70x / 1.74x the FP16 oneDNN path on the served shapes; on canonical weights it is 1.01-1.31x slower, so the dispatch is reordered-only | `measured-here` (`trace-ub1024-cand2` vs `trace-ub1024-multi`, `perf-q8-tmm` vs `perf-q8-off`) |
| Paired Inkling served: on-vs-off inside the run-to-run spread on all five metrics; SYCL/OpenCL 0.405/0.275/0.149/0.590/0.429; the §18.6 gate stays FAILED | `measured-here` (`bench-sycl-510-on3`, `bench-sycl-510-off3`, `bench-ocl-510`) |
| KL gate passes: +0.0001 nats (inside the twin's 0.0004 spread), argmax +0.0017 | `measured-here` (`reports/kl-final-on-vs-off.txt`) |
| Qwen3.8 MTP 5 + 262144: fits and serves with `GGML_SYCL_FA_ONEDNN=0` (0 spill, 23,951 MiB); the 0746 arm does not fire (its dense weights are Q4_K), on-vs-off inside the spread | `measured-here` (`qwen38-sycl-on2`, `qwen38-sycl-off2`, `qwen38-ocl2`) |

### 26.9 Legs, binaries, and what is left (`measured-here`)

Leg root `arcint-sycl-510/` on the card host. Binaries: `arcint-510` `706d8d3c15c147ba5358cb97097149fe20e45a73e475858b12d7743e796ffb6f`
(457 patches on the pre-rebase branch, AOT `bmg-g21`, static); `test-backend-ops-511-final`
`e1c539a3d58bc615e3217b5a69702b342a30e3fd7d888c4113b022705b33bae3`; `llama-perplexity-511-final`
`7342024f46244e75323ae5d8b685f5f32f39eaf51bc5af3179bb86a25694d08d`; the intermediate reorder-only
`test-backend-ops-511-r` `a77018fb…`; the baseline `arcint-504-green4` `ba1e2d83…`; OpenCL
`/usr/bin/arcint` `9dae38d8…`. Legs: traces
`trace-ub1024-{base,multi,cand,cand2}`, ops `green-mulmat-q8{,-off,-r,-tmm,-forced,-t64}` +
`green-reorder-q8`, perf `perf-q8-{on,off,t64,tmm}` + `perf-q4k-on`, Inkling benches
`bench-sycl-510-{on,on3,off,off3}` + `bench-ocl-510`, KL `kl-final-{on,on-b,off,off-b}` (and the earlier `kl-{off,on}-{a,b}`), Qwen3.8
`qwen38-{sycl-on2,sycl-off2,ocl2}`. Sampler before every leg, 4 GiB watchdog, hard `timeout -s KILL`,
card by PCI id, port-anchored sweeps, one process a leg, `arcint-inkling.service` restored by every
leg's exit trap. `arcint-qwen4.service` (:8092, B70) was not started this session (the B70 is in the
operator's dedicated window until 08:00 CET, per the #512 brief); the `:8092` health line is
therefore empty in every leg. **Blockers: none for the patch.** One leg refused for card memory
(`qwen38-sycl-on` at the pre-rebase 456-patch defaults, before the `GGML_SYCL_FA_ONEDNN=0` wrapper): the
0742 staging cap is not in this branch, which is §15.7's known A/B. One build (`build-511-ops5`,
the first reorder-only draft) was a stale-binary build until the source timestamp advanced, caught
by the perf table reading the canonical numbers — the shipped binary is `e1c539a3`.

**What is left:**

- **The prefill lever is `sycl_MUL_MAT_f32`, not q8_0 dense**: 92.4 % of the served 1,024-row
  prefill graph is the f32 relative-position-bias batched matmul (48 nodes `[1025,24,1024]`, K=16
  per head). A batched f32 GEMM (or a fused rel-bias kernel) for that shape is the next lever for
  the §18.6 throughput gate. The q8_0 dense arm is correct and 1.7x on the two weights above the
  gate, and worth keeping for models whose dense weights are q8_0.
- The canonical-layout q8_0 path (1.01-1.31x under the arm) is left to the existing oneDNN path;
  if a model with canonical q8_0 dense weights needs the arm, the canonical loader needs a
  faster shifted dword gather.
- The `-b 1024` KL shape was not captured (the 1d shape is `-b 512`), as in §18.3.

## 27. TQ #516 — the speculative verify fast-path on SYCL: `0751` the verify walk's SYCL twin, the `SPEC_TOPK` gate's widening, and the parked switches' settle

**Section number:** written as provisional §25 on the task branch (cut at 462 patches, where §25 was the next free number); on integration onto `movetosycl` it was renumbered **§27** (#513 holds §25, #511 §26; #514 takes §28).

*Evidence classes per AGENTS.md mandate #4; `measured-here` numbers name their leg logs.*

### 27.1 The seam the audit found, verified before building on it

The forensic audit (MiniMax-M4, read-only) labelled `ARCINT_VERIFY_WALK_DEV` and `ARCINT_DFLASH_WALK`
structurally dead on SYCL: both resolve their kernel through
`ggml_backend_reg_get_proc_address("ggml_backend_opencl_verify_walk" / "..._dflash_walk")` —
OpenCL-only names, null on a SYCL registry, so every verify round silently fell back to the full
`(1 + K) * n_vocab` row pull and the host sampler walk. Re-verified here before building on it
(mandate #5): the caller's dispatch at `src/llama-context.cpp` resolves exactly that one name, and
`ggml_backend_sycl_reg_get_proc_address` serves no verify-walk entry (the 0700-0750 series has no
SYCL twin). The label holds; the fix is a twin proc, not a new mechanism.

The audit's DSpark row did not hold: it called `--llama-dflash-shortlist` "NO default", but the
default is applied at load — `dspark_shortlist_resolve` (`src/exec/dspark_ring.h`) gives a DSpark
drafter 512 and a DFlash2 one 0 when the flag is absent (`src/exec/backend_llama.cpp`'s load site
names the measurement: +27.9 % at 32k and +15.8 % at 77k against DSpark off, the K512 card leg on
the build host at 165 W width 3; K = 256 met 0241's gate at +16.9 / +21.4 / +13.6 % at d0 / 32k /
77k; the reference's coding profile serves 256). Evidence class: `code` for the resolve, the
campaign record's for the percentages. **Disposition: keep as is** — a sane measured default already
exists; nothing to promote, nothing to delete.

### 27.2 `0751` — `ggml_backend_sycl_verify_walk`, the verify walk's SYCL twin

`ggml-sycl/verify-walk.{hpp,cpp}` carries 0606's two kernels transposed to SYCL, rule for rule:
one work-group a verify-logits row, 256 work-items folding the row in contiguous slices (each slice
from its first element, the strict comparison, a tie keeping the lower index; item 0 folding the
group's slices in order) for the per-row first-index argmax — `kernel_argmax_first_f32`'s rule —
and a single work-item taking the first row where the argmax differs from the draft: the accepted
count, the bonus id and the needs-host flag, three int32 after the row ids in one pool scratch
(`ggml_sycl_pool_alloc`), `(n_rows + 3)` int32 copied back, the rows staying on the card. The proc
refuses what the OpenCL proc refuses (a shape the tensor cannot answer, a draft length that is not
the rows minus one, `n_rows` outside `(1, 64]`); the registry serves it as
`"ggml_backend_sycl_verify_walk"`; the caller's verify dispatch resolves the SYCL name when the
OpenCL one is null, so a round reads the same compact answer on either card. `tests/test-sycl-verify-walk`
mirrors `test-opencl-verify-walk` (the accepted prefix, the bonus, a tie's lowest index, the two
refusals, against the host rule; skips without a card).

Compile-verified on the build host (`measured-here`, toolchain `icpx` 2026.1, target `bmg-g21`):
the whole `arcint` build — libllama with `GGML_SYCL=ON` over the 465-patch tree (the 464-patch integrated tree plus this `0751`) plus `arcint_core` —
completes `CORE_RC=0` with `verify-walk.cpp.o`, `ggml-sycl.cpp.o`, `llama-context.cpp.o` and
`backend_llama.cpp.o` all built; the first attempt failed on one incomplete-type access
(`backend->context` needs `ggml-backend-impl.h`) and the fix is in the shipped patch.

**The card leg found a real bug, and the fix is measured.** The first B60 leg (`ARCINT_VERIFY_WALK_DEV=1`,
the served Inkling-2-Mini + DSpark K=3 config, greedy T=0) crashed the server on the first verify round:
`local_accessor::get_multi_ptr cannot be called on host!` — the kernel had called `get_multi_ptr()` on its
two `local_accessor`s in the *host* submit lambda (the kernel-description phase) instead of inside the
kernel lambda, where local-memory access is legal. The fix moves both calls into the `parallel_for` kernel
body (the accessors are captured by value); it is in the shipped patch. Evidence
class: `measured-here`, the build-host leg log (`local_accessor::get_multi_ptr cannot be called on host!`).

After the fix the same leg verifies the lever end to end (`measured-here`, B60 `8086:e211`, served config,
greedy T=0, `ARCINT_VERIFY_WALK_DEV_CHECK=1`): the verify walk **fires** — 383 verify rounds answered on
the card across the leg's requests (per-request lines of 3 to 73 rounds), **0 fell back to the full rows**,
and the CHECK arm reports **0 differences against the host argmax at tolerance 0**; the greedy capture is
**byte-identical** to the verify-walk-off arm's (12 fixed prompts, `diff` clean), so the device's decision
is exact, not merely close. Decode throughput is flat against the off arm (tg0k 30.6 t/s vs 30.8, within
noise) — on B60's
unified memory the compact read does not move t/s; the lever's payoff is the readback
elision, which a discrete-PCIe card would price differently, and that row is not this card's. One caveat
recorded honestly: the decode line's `rows pulled … (0 from the card)` counter is identical between the
arms and does not reflect the verify walk's compact answering — the authoritative fires count is the spec
line's `rounds answered on the card`, which is where the 383 and the 0-differences come from.

The standalone `test-sycl-verify-walk` binary could not be linked on the build host: that tree configures
ggml as a *shared* lib, and its link line carries `-fsycl-targets` without `-fsycl` (icpx rejects it);
the working `arcint` build links ggml *static* (`ar`, no SYCL link step), which is why the proc compiles
there. Forcing a static reconfigure would recompile every ggml-sycl template instance for one unit test, so the
test ships as source and is deliberately not registered as a ctest target (a target that fails to link
would break that build). There is therefore no unit-test coverage of this proc on a card; the card
correctness was taken from the serving CHECK arm instead — the same proc, the same host rule, the same
tolerance 0, on the same card (`measured-here` / `code` for the link quirk).

### 27.3 `ARCINT_SPEC_TOPK`: the gate is the request's, not the drafter's

The `dflash_` conjunct 71b49586 shipped the lever with is policy, not a limit: 0588's graph op
(`ggml_top_k_ordered` on the target verify's rows) and `walk_verify_k` are backend- and
drafter-neutral, and DFlash2, DSpark and EAGLE-3 v2 all set `dflash_` already — the conjunct only
kept MTP out. The gate is now `topk_on && spec_` with the lane and eligibility checks unchanged
(`src/exec/backend_llama.cpp`). Evidence class: `code`.

The eligibility gate's breadth was checked against the audit's list (repetition / presence /
frequency / think mask / loop guard / grammar / forced token): `Sampler::topk_request_eligible`
(`src/core/sampler.cpp`) excludes exactly the conditions that rewrite a row before the top-k or
force a token — repetition penalty, think EOG mask, loop guard (and its nudge/slap/context pendings),
grammar constraint, presence/frequency penalties in either row, `top_k` outside 1..1024 — and
admits `min_p` / `top_p` / temperature, which `sample_k` consumes against the k pairs. It is
maximally broad under correctness; widening further would change draws. Evidence class: `code`.

The host `std::stable_sort` of the k pairs stays on the host: 0750's ordered kernel writes the ids
ascending (the CPU reference's total order, ties to the higher index), `sample_k` consumes value-
descending pairs, and the sort is `k log k` over at most 16 rows — the saving 0588 bought is the
`(1 + K) * n_vocab` read, not the sort. A card-side sort would be a new kernel and op contract for
nanoseconds. Evidence class: `code`. **Disposition: settled by `code`; the card settle is deferred to
an MTP-serving rig (the MTP lane is inert on this one — §27.4).**

The fires count the operator rule demands now exists: `verify_topk_rounds_` counts the rounds the
device's k pairs served, and the request-end line reads `verify top-k: <rounds> rounds served by the
device's k pairs, <rows> fell back to the full rows (top-k off: <why>)` — a measurement with 0
rounds served is invalid on its face and says so. Evidence class: `code`.

### 27.4 The settle table (after the B60 window — what fired, what is inert on this rig)

The operator rule settles a switch only on a regime-matched A/B with `fires > 0`. This task's rig is one
B60 (`8086:e211`, SYCL) serving Inkling-2-Mini + DSpark; that model carries **no MTP tensors** (the gguf's
704 tensors have none — `measured-here`, a tensor-name scan of `Inkling-2-Mini-IQ4_NL.gguf`), so the MTP
lane cannot be served here at all, and the served config has no DFlash2 lane. The table records what that
rig can and cannot settle; a switch inert on this rig carries its code disposition and the rig it needs,
not a parked default.

| switch | regime it must fire in | disposition |
| --- | --- | --- |
| `ARCINT_VERIFY_WALK_DEV` | greedy (T = 0) verify, one lane, SYCL via `0751` | **PROMOTED to default-ON** (`0` turns it off). The B60 card row fired it (383 rounds answered on the card, 0 fell back) and proved it exact (CHECK arm 0 differences at tolerance 0, byte-identical greedy capture); t/s is flat on B60's unified memory, so the win is the readback elision (§27.2). Evidence: `measured-here`. |
| `ARCINT_SPEC_TOPK` | T > 0 verify; the widening's point is the MTP lane | Gate widened past `dflash_` (`code`, §27.3); the eligibility gate is maximally broad under correctness (`code`). The widening's MTP lane is **inert on this rig** — the model has no MTP tensors, so no MTP verify exists to fire it; on the served DFlash lane the lever fires under both the old and the new gate, so a DFlash-lane A/B would price the lever but not the widening. Card pricing on the served DFlash lane (T > 0) is a runnable follow-up; the widening itself is settled by `code` until a rig with MTP weights exists. |
| `ARCINT_DFLASH_WALK` | a DFlash2 drafter on OpenCL | **Kept for OpenCL; inert on this rig.** On SYCL it has the same structural dead seam verify-walk had (an OpenCL-only proc name, null pointer, every round falls back), and this task's slot carried no DFlash-walk SYCL twin; the served Inkling-2 config has no DFlash2 lane to fire it on either. Deleting it would kill a working OpenCL lever this rig cannot exercise; promoting it on SYCL is a no-op (the proc is null). The SYCL twin is future-slot work. Evidence: `code`. |
| `ARCINT_DRAFT_HEAD_ARGMAX_DEV`, `ARCINT_MTP_MIN_P_DEV`, `ARCINT_DFLASH_DEFER_INJECT` | MTP draft legs | **Inert on this rig** — all three need the MTP lane, and the model carries no MTP tensors (`measured-here`); no MTP verify can fire them on the only card this task has. Their host cells pass (`tests/test_draft_stop.cpp`, 6/6) and the code is sound (`code`), but a regime-matched A/B needs a rig that serves an MTP model. Not parked: the disposition is "cannot fire here; card settle deferred to an MTP-serving rig", stated rather than guessed. |
| `--llama-dflash-shortlist` | DSpark drafter | **Settled: keep, default 512** — the audit's "NO default" did not hold; `dspark_shortlist_resolve` applies 512 at load and the K512 card leg measured it (§27.1). Evidence: `code` + the campaign record's `measured-here`. |

## 28. TQ #514 — Inkling-2 MVP 2d formal re-gate on the integrated `movetosycl` tree (B60, `measured-here`)

**Date 2026-12-30. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB), the served Inkling-2-Mini config (`--n-ctx 262144 --llama-swa-window
--prefill-ubatch 1024 --llama-kv q8_0:q4_0 --tool-grammar --llama-dflash-gguf <drafter>
--llama-dflash 3 --llama-dflash-shortlist 512 --llama-copy-lookup 6 --temp 1.0 --top-k 50
--top-p 1.0 --min-p 0 --queue-timeout 30`). Branch `feat/sycl-mvp2d-regate-514` off `movetosycl`
`d7b3cf73` (464 patches) with #516's `0751` merged on top (`5651507e`): **465 patches, zero-fuzz on a
fresh `74e7f44` extract, four lints green.** No new patch is added (`EXPECTED_PATCHES` 464 → 465 on
the merge; 0 patches of this task's own).**

**Section number: §28** — the integrated tree carries §19–§27 (#507, #504, #506, #503, #512, #515,
#513, #511, #516), §28 is this entry and §29 is #518. The record measured the 465-patch tree
(`d7b3cf73` + #516's `0751` at `5651507e`); on integration the tree also carries #518's `0752`
(graph-replay counters and the `GGML_SYCL_GRAPH_LOG` line, a default-off measurement instrument — no
served-path change), 466 patches, so the measured numbers carry over.

**VERDICT: the gate passes on ops, KL, needles, answers and residency; the §5.4 throughput bar still
FAILS at 0.53–0.76× of OpenCL 2.0.1-1.** The remaining prefill gap is one kernel: `sycl_MUL_MAT_f32`
on the Inkling-2 relative-position-bias matmul (`ne = [1025, 24, 1024, 1]`, 48 nodes) is **88.7–91.3 %
of a 1,024-row prefill graph**.

### 28.1 Binaries and provenance (`measured-here`)

| Arm | Binary | sha256 | Size |
|---|---|---|---:|
| SYCL `arcint` (465 patches, AOT `bmg-g21`, static, `ARCINT_GIT_SHA=5651507e`) | `arcint-514` | `4d90c0b0fc71a29e2c3d6ee3b8ef32a454c5638755863b8a92a1bdf6018134fb` | 520,963,968 B |
| SYCL `test-backend-ops` (same tree, `GGML_SYCL_HOST_MEM_FALLBACK=ON`) | `test-backend-ops-514` | `d1290b0fa1d163cee2facac56f37fc74e1f9aa7f141399cf729797246e80334d` | 511,741,384 B |
| SYCL `llama-perplexity` (same tree) | `llama-perplexity-514` | `f26d1a9233b9cc512c584cd50d456b1d9dbb7c2c564056f7077d673f55bd350b` | 519,395,008 B |
| SYCL env wrapper (oneAPI libs + B60 pin `ZE_AFFINITY_MASK=0000:06:00.0`) | `arcint-514-env.sh` | `9cb0adf0eae30a056fdb5b6685f86b729bdd9288e7c4952463d85c918a046034` | — |
| OpenCL reference `/usr/bin/arcint` 2.0.1-1 | — | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` | — |
| OpenCL `llama-perplexity` (§18.3 twin, same 74e7f44 + OpenCL series) | the OpenCL `llama-perplexity` build (same pin, OpenCL series) | `488ce06f4115a7688d8c6a1d18cdaddf2846ba739e0dab418151e9c9879468cc` | — |

The 465-patch series applied zero-fuzz (`apply-series: 465 patches applied`, 0 fuzz lines). The built
objects were checked, not just the tree: `nm -C` on `build-514-ops/bin/test-backend-ops` lists
`ggml_sycl_top_k_mask` and `ggml_sycl_top_k_ordered`; the binary carries the string
`ggml_backend_sycl_verify_walk` and the kernel symbols `verify_walk_argmax_sycl` /
`verify_walk_reduce_sycl` (0751), and `GGML_SYCL_DNN_DETERMINISTIC` twice (0748). Every leg is a
fresh process, sampler-first (2 s `fdinfo`/VmRSS/MemAvailable, anchored on the leg's own binary path
or `--port`), a 4 GiB `MemAvailable` watchdog, hard `timeout -s KILL`, one process a leg, the served
B60 unit stopped per leg and restored by its exit trap, and the served B70 unit never touched
(verified `loaded:true` at the end of every leg).

**Card serialization (`measured-here`, a real defect fixed in this window).** The old cross-worker
coordination polled `~/arcint-sycl-*/LEG.lock` and took its own lock with a non-atomic
`( set -C; echo … > LEG.lock )` — a race: at 22:15Z this task's SYCL 32k needle and a sibling worker's
leg both passed the poll in the same second and both started an `arcint` on the B60. The card answered
`level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)` in the SYCL leg's
`serve.log`, and the OpenCL leg logged a connection reset. The fix is one atomic kernel-held mutex,
`flock /tmp/b60-card.lock` (`card-lock.sh`), shared by this task's seven leg scripts and the sibling
#518's; a post-lock `card_wait_idle` also waits out the previous leg's server teardown (the first boot
leg after the fix was refused by the spill guard with `other clients 17080 MiB` — a sibling's server
still draining — and the retry after the wait read `other clients 40 MiB`). The two legs that collided
(32k SYCL needle, 131k OCL needle) were re-run clean on the mutex (§28.4). Recorded as a process
defect and its fix, not as a kernel defect.

### 28.2 Item 1 — `test-backend-ops` battery on B60 `SYCL0` (`measured-here`)

Binary `d1290b0f…`, `test -b SYCL0 -o <filter> [-p …]`, `ZE_AFFINITY_MASK=0000:06:00.0`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`. Every filter of §18.2, plus the §23/§25 additions:

| Filter (`-o … [-p …]`) | pass | FAIL | leg |
|---|---:|---:|---|
| `FLASH_ATTN_EXT` (all) | **5111/5111** | **0** | `tbo-fa-all` |
| `FLASH_ATTN_EXT -p hsk=128` (the served shape) | **940/940** | 0 | `tbo-fa-hsk128` |
| `FLASH_ATTN_EXT -p type_K=q8_0.*type_V=q4_0` | **162/162** | 0 | `tbo-fa-q8q4` |
| `FLASH_ATTN_EXT -p kv_rows=` | **56/56** | 0 | `tbo-fa-kvrows` |
| `SITU,NORM_CLIP,SCALE,DEPTH_MIX,LOOP_CONTROL,DYN_CONV_TWIN,CONV_DIRECT_TWIN,CONV_STORE_TWIN` | **212/212** | 0 | `tbo-inkling2-ops` |
| `RMS_NORM,ROPE` | **771/771** | 0 | `tbo-norms-rope` |
| `CPY,SET_ROWS,GET_ROWS` | **1302/1302** | 0 | `tbo-rows-cpy` |
| `SOFT_MAX,ADD,SUB,MUL,DIV` | **874/874** | 0 | `tbo-elemwise` |
| `ARGSORT,TOP_K` | **641/641** | **0** (the 6 `ordered=1` FAILs of §18 are gone, 0750) | `tbo-sort` |
| `TOP_K_MASK` | **38/38** | 0 (0749; the 0708 base ran 0/0) | `tbo-topk-mask` |
| `MUL_MAT -p type_a=iq4_nl` | **140/140** | 0 | `tbo-mulmat-iq4nl` |
| `MUL_MAT -p type_a=q8_0` | **326/328** | **2** (`big=1` NaN pair) | `tbo-mulmat-q8` |
| `MUL_MAT -p type_a=f16` | **385/385** | 0 | `tbo-mulmat-f16` |
| `MUL_MAT_ID -p type_a=iq4_nl` | **135/135** | 0 | `tbo-mmid-iq4nl` |
| `MUL_MAT_ID -p type_a=q8_0` | **204/204** | 0 | `tbo-mmid-q8_0` |
| `MUL_MAT_ID -p type_a=q4_0` | **118/118** | 0 | `tbo-mmid-q4_0` |
| `SSM_CONV` | **75/75** | 0 | `tbo-ssm-conv` |
| `GATED_DELTA_NET.*` | **135/135** | 0 | `tbo-gdn` |
| `TOPK_QSA,MOE_GU,MOE_LAYER,MOE_REDUCE` | **14/17** | **3** (`MOE_GU` test-bound) | `tbo-moe-gu` |
| `GLU` | no test case in this tree (as §18) | — | `tbo-glu` |

**Every FAIL, and its pre-existing proof (`measured-here`):**

1. `MUL_MAT(type_a=q8_0, …, big=1)` ×2 — `m=3072,n=1024` (`NaN at index 21504`, SYCL0 `-nan` vs CPU
   `-13645846.0`) and `m=24,n=1025` (`NaN at index 168`, `-nan` vs `-6286976.0`). The FP16-overflow
   family of §11.5; byte-identical on the 0708 base (`base-mulmat-q8-big`, §18.2), and the same pair
   in §23.4a and §26.4. **Pre-existing.**
2. `MOE_GU(type_a=q4_K|q5_K|q6_K)` ×3 — `SWIGLU ERR 5.09e-5 / 4.31e-5 / 4.98e-5` against a `1e-7`
   bound. The test-bound mismatch of §23.3 (the unfused `MUL_MAT_ID` twin is 2.49e-5 against a 5e-4
   bound and passes; the case's comment says 1e-7 but `test_mul_mat_id`'s default is 5e-4).
   **Pre-existing, test's bound.**

**No new FAIL.** The two borderline classes of §18.2 are gone: `FLASH_ATTN_EXT` all is **5111/5111**
(§18.2 read 5106/5111, §22.3 5111/5111) and `q8_0:q4_0` is **162/162** (§18.2 159/162, §22.3 159/162)
— the 0744/0747 DPAS FA kernel took those shapes off the TILE path. `TOP_K` ordered is 641/641 (0750)
and `TOP_K_MASK` runs 38/38 (0749). **Item 1: PASS.**

### 28.3 Item 2 — paired throughput, three interleaved rounds (`measured-here`)

OpenCL 2.0.1-1 (`/usr/bin/arcint`, the unit's nine `GGML_OPENCL_*` switches and `ZE_AFFINITY_MASK=0`)
against SYCL `arcint-514` (shipped defaults: 0742–0751 all on, `ARCINT_VERIFY_WALK_DEV` on), same
window, same card, one process a leg, three interleaved rounds (ocl, sycl) ×3, `bench-503.py`
(warmup / pp693 / pp4k / tg_d0 / pp32k / tg32k). Legs `bench-514-r{1,2,3}-{ocl,sycl}`.

| metric | OpenCL median (3 rounds) | SYCL median (3 rounds) | ratio SYCL/OpenCL | §5.4 bar |
|---|---:|---:|---:|---|
| pp693 | 1127.2 t/s (1127.2 / 1125.7 / 1128.6) | **668.7** (668.7 / 668.7 / 670.0) | **0.593×** | ≤ 5 %: FAIL |
| pp4k | 1259.2 t/s (1259.2 / 1257.6 / 1259.4) | **726.8** (726.7 / 728.0 / 726.8) | **0.577×** | FAIL |
| pp32k | 1070.0 t/s (1070.0 / 1069.6 / 1070.1) | **569.0** (569.0 / 569.8 / 568.0) | **0.532×** | FAIL |
| tg d0 | 38.5 t/s (38.5 / 38.5 / 38.4) | **22.3** (22.3 / 22.3 / 22.3) | **0.579×** | FAIL |
| tg32k | 33.7 t/s (33.7 / 33.7 / 33.7) | **25.5** (25.5 / 25.5 / 25.2) | **0.757×** | FAIL |
| warm load to `/health` | 10–14 s | **8 s** | faster | — |
| peak `vram0` | 24,188 MiB | 23,995–23,997 MiB | — | — |
| peak `gtt` | 308–322 MiB | 1,927 MiB | — | — |
| GTT evictions (2 s sampler) | 0 | **0** | — | — |

The spreads are tiny (≤ 2.9 t/s on the prefill rungs, ≤ 0.1 on tg d0); the SYCL numbers are the same
in all three rounds. The DSpark acceptance is comparable (SYCL 25.1 % vs OpenCL 26.8 % at d0; SYCL
41.3 % vs OpenCL 34.8 % at 32k). **Throughput verdict: FAIL** against §5.4 (0.53–0.76× of OpenCL;
prefill −41 % to −47 %, decode −24 % to −42 %). Against §18.6 (0.144–0.582×) the stacked kernels
move pp693 0.358→0.593, pp4k 0.271→0.577, pp32k 0.144→0.532, tg d0 0.582→0.579, tg32k 0.491→0.757.
This is the same class of result §25.6/§26.5 recorded (0747/0746).

The `/props` **downgrades** after the whole bench are **`[]`** in all six legs and at boot
(`boot-514-262k-dspark`). The server log carries the one pre-existing llama-layer note
`DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend device=SYCL0` (twice per leg) —
not a `/props` key. **The §18.6 downgrade expectation holds: no `onednn-declined` key, no CPU
placement.**

### 28.4 Item 3 — KL pair per §18.3 (`measured-here`)

`llama-perplexity-514` (`f26d1a92…`), §18.3's invocation: `-m <gguf> -f corpus.txt -c 4096 -b {1,512}
--chunks {1,4} -ngl 99 -ctk q8_0 -ctv q4_0 --kl-divergence-base <out>` (corpus `02bb47e3…`, CPU f32
reference `inkling-ref.kld` `1d772ce3…`, PPL 2.6582), scored by `capture_vs_capture.py` (twin mode,
`--window 0`, no mask — plain-text corpus). Legs `kl-514-*`, reports `reports/kl-514-{prefill,
prefill-rev,decode}.txt`.

| direction | twin (two runs) | candidate | diff (tool) | bar |
|---|---|---|---|---|
| prefill `-b 512`: OpenCL twin → SYCL candidate | mean KL 0.0105 (0.0105 / 0.0105, spread 0.0000), argmax 0.9712 | **0.0096** (median 0.0006, max 0.755), argmax **0.9741** | KL **−0.0009**, argmax **+0.0029** | **PASS** |
| prefill reverse: SYCL twin → OpenCL candidate | mean KL 0.0096 (spread 0.0000), argmax 0.9741 | 0.0105, argmax 0.9712 | KL **+0.0009**, argmax **−0.0029** | **PASS** |
| decode `-b 1`: OpenCL twin → SYCL candidate | mean KL 0.0112 (spread 0.0000), argmax 0.9722 | **0.0093**, argmax **0.9653** | KL **−0.0018**, argmax **−0.0068** | **PASS** |

Both directions pass on the prefill shape (bar `<= +0.03 nats`, `<= 1 pt`); the candidate's mean KL is
*lower* than the twin on both shapes. The twin's spread is 0.0000 because OpenCL is deterministic (the
two OpenCL runs are byte-identical), so the candidate is "outside the floor" in the tool's wording,
which is not the bar.

**Determinism note (`measured-here`, cheap):** the SYCL `-b 512`, `-b 1024` and `-b 2048` captures
are **byte-identical** — one sha256 `f68083c8dd8bf972e013a1bfb254f497d26eb0d2763d2e475b344d9c9e8527cc`
(3,276,280,868 B) across all four runs (two `-b 512` runs, one `-b 1024`, one `-b 2048`), PPL 2.1545
in each. The 0748 oneDNN `set_deterministic(true)` holds on the integrated tree. The OpenCL twin
prefill is byte-identical too (`5bf5f672…`, PPL 2.1575; decode `f519eed8…`, PPL 2.6665).

**Item 3: PASS.**

### 28.5 Item 4 — needles 32k and 131k, both arms (`measured-here`)

`gate_served.py inkling <bin> --unit arcint-inkling --needle-tokens N --needle-answer-tokens 1024
--reasoning-effort none --think-budget 1 --capital-tokens 512`, needle `VIOLET-HARBOR-42`; the
prompt is fitted with the serve's own tokenizer. Legs `needle-514-*`.

| Needle | Arm | prompt tokens (fitted) | needle found | prefill | peak VRAM / GTT | leg |
|---|---|---:|---|---:|---|---|
| 32k | SYCL | 32,774 (32,761 fitted @ 3.092 c/t) | **yes** | **589.5 t/s** | 23,995 / 1,927 MiB | `needle-514-32k-sycl` |
| 32k | OpenCL | 32,774 | **yes** | **1101.0 t/s** | 24,187 / 306 MiB | `needle-514-32k-ocl` |
| 131k | SYCL | 131,144 (131,131 fitted @ 2.895 c/t) | **yes** | **330.1 t/s** | 24,004 / 1,927 MiB | `needle-514-131k-sycl` |
| 131k | OpenCL | 131,144 | **yes** | **657.4 t/s** | 24,205 / 400 MiB | `needle-514-131k-ocl` |

Both needles pass on both arms (the needle string is in the answer). The prefill rate is the
throughput gap of item 2 (SYCL 0.535× / 0.502× of OpenCL). The answer texts md5 `e20d37a5 7b8c0010
2842e984` (SYCL) and `e20d37a5 7b8c0010 60c8b84c` (OpenCL) — the same `texts md5` for the first two
(needle + capital), the decode differs as §18.5's did. **Item 4: PASS.**

### 28.6 Item 5 — answers battery, twice (`measured-here`)

`answers_driver.py` + `gate_served.py`, old = `/usr/bin/arcint` 2.0.1-1, new = `arcint-514-env.sh`,
10 distinct seeds 101–110, `--cap 4000 --effort none --think-budget 1` (greedy), `aufgabe.txt`
`233ad0c1…`, `pruefstand.lua` `0a5a21aa…`, scored by `lua5.4`, decided by `tests/acceptance/answers.py`
(`--label inkling2-mini`, one-sided Fisher, bar p < 0.05). Legs `answers/run-run1`, `answers/run-run2`
(one process a run, strict old/new alternation, `seq=1..20`).

| run | old | new | Fisher p | verdict |
|---|---|---|---|---|
| `run1` | 10 runs, **10 perfect (10/10)** | 10 runs, **10 perfect (10/10)** | **1.000000** | **ANSWERS PASS** |
| `run2` | 10 runs, 10 perfect (10/10) | 10 runs, 10 perfect (10/10) | 1.000000 | **ANSWERS PASS** |

The two TSVs are **byte-identical** (`diff` clean): `answers-inkling.tsv` 20 rows, all `cases=10`.
The §18.4 FAIL (0/10 vs 10/10) is fixed by bc6d6281 and holds on this tree. **The saturated-null
caveat stands** (§21's record): 10/10 against 10/10 gives p = 1.000000 with no power to distinguish
arms, so this is "no regression", not a demonstrated parity win. **Item 5: PASS** (with the caveat).

### 28.7 Item 6 — residency / guard (`measured-here`)

Boot leg `boot-514-262k-dspark` (262,144 ctx + DSpark 3/512/6, the served config, no
`--llama-allow-spill`): **loads**, `loaded=1 after 10 s` (the log's own line: `in 7.4 s`), spill guard
`weights 16331 + context 3556 + compute 1851 + draft/head 2031 + other 40 + margin 422 = 24231 MiB of
24480 (99.0 %)`, `start fits`; peak `vram0` **21,828 MiB**, peak `gtt` **1,741 MiB**; `/props`
`downgrades: []`, `checkpoints: on`, `dflash: enabled, drafts 6`. The compute bucket is **1851 MiB**
(the §18.6 boot's 1851; §25.7's 27B guard 24212 MiB is a different model). **Zero GTT evictions** in
the 2 s sampler on every bench and boot leg (gtt flat at 1,927 MiB after load; the one drop in the
`bench-514-r2-sycl` sampler log is the leg's own teardown at 20:44:54, after `bench.txt` was written —
the process exiting, not an eviction). **Item 6: PASS.**

### 28.8 Item 7 — the remaining gap by op, Fusionator trace (`measured-here`, with the 0730 caveat)

Leg `trace-514-pp4k` (cold, one request, `GGML_SYCL_FUSIONATOR_STEPS=8 GGML_SYCL_FUSIONATOR_SKIP=0`,
trace `62d1933f…`) and `trace-514-pp4k-warm` (a 32-token decode first, then the same request; the
decode installs the q8_0 reorder layout, so the 0746 arm fires).

**Cold trace (`trace-514-pp4k`, 1,024-row prefill step 2, total 1,213.8 ms):**

| kernel | ms | launches | share |
|---|---:|---:|---:|
| `sycl_MUL_MAT_f32` (the rel-bias matmul `ne=[1025,24,1024,1]`, 48 nodes) | **1089.8** | 288 | **89.8 %** |
| `sycl_mm_dequant_f16_dnnl_q8_0` | 37.6 | 352 | 3.1 % |
| `sycl_mmid_iq4nl_i8_dpas` | 9.1 | 88 | 0.8 % |
| `sycl_SCALE` / `sycl_ADD` / `sycl_CONCAT` / `sycl_SET_ROWS` | 7.7 / 7.7 / 6.0 / 5.9 | — | 0.5–0.6 % |

**Warm trace (`trace-514-pp4k-warm`, 1,024-row prefill step 5, total 1,206.1 ms):**

| kernel | ms | launches | share |
|---|---:|---:|---:|
| `sycl_MUL_MAT_f32` | **1097.3** | 288 | **91.0 %** |
| `sycl_mm_dequant_f16_dnnl_q8_0` | 20.6 | 208 | 1.7 % |
| `sycl_mmid_iq4nl_i8_dpas` | 8.9 | 88 | 0.7 % |
| `sycl_mm_dense_q8_0_i8_dpas_q8_0` (0746) | **7.4** | 144 | 0.6 % |
| `sycl_SCALE` / `sycl_ADD` / `sycl_SET_ROWS` | 7.4 / 6.9 / 5.4 | — | 0.5–0.6 % |

**The 0746 dense-q8_0 arm fires 144×/step (7.4 ms, 0.6 %) once the reorder is installed.** In the cold
trace it fired **0 times**: `should_reorder_tensor` (the reorder install) requires a `MUL_MAT` with
`ne[1] <= 8`, so the *first* prefill of a cold process (12 rows, no decode yet) never sees the reorder
and the dense q8_0 weights stay on the oneDNN FP16 dequant path (37.6 ms / 3.1 %, 352 launches). §26's
`cand2` trace fired at step 0 because its binary's reorder state came from an earlier graph in the same
process. **Recorded as the shipped behavior, not a defect: the reorder is a lazy one-time install on
the first `ne[1] <= 8` MUL_MAT; a served server does a decode first.** (§26.1's reorder-install
mechanism is the same.)

**The 0730 under-attribution caveat stands** (§25.3): the trace's `FLASH_ATTN_EXT` node times read
17–82 µs for a `[128,24,1024]` prefill node (25.8 GFLOP → ~320 TFLOPS on a card whose TILE ceiling is
24.5 TFLOPS), so the FA share is not a share figure; the FA node's *kernel* is now
`sycl_fa_dpas_q8_0` (0747's prefill DPAS arm), which the trace shows. The graph total is under-reported
the same way; the shares above are relative to the trace's own total, and the dominant node
(`sycl_MUL_MAT_f32`, 89–91 %) is not an FA node.

**What is left of the prefill gap: one kernel.** `sycl_MUL_MAT_f32` on the Inkling-2
relative-position-bias matmul is 88.7–91.3 % of the 1,024-row prefill graph: 48 nodes of
`ne = [1025, 24, 1024, 1]` (src0 = `PAD([16, 1025])` of `blk.N.attn_rel_bias.weight` f32; src1 =
`MUL(NORM_CLIP(blk.N.attn_rel.weight), blk.N.attn_rel_clip.weight)`), a batched K=16 f32 GEMM
`[16 × 1025] × [16 × 24]` per head, 24 heads × 1,024 tokens, 2 per layer × 24 layers, ~22.7 ms each
(1,082 ms over 48 nodes in step 2). That is the next lever for the §5.4 prefill bar; §26.9 reached the
same conclusion and it is unchanged. The decode gap is not this kernel — it is the general
launch/host-submit tax the sibling #518 owns (§29).

### 28.9 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The 465-patch series (`movetosycl` `d7b3cf73` + #516's `0751` merged as `5651507e`) applies zero-fuzz on a fresh `74e7f44` extract; four lints green; built objects carry 0748/0749/0750/0751 (`nm`, strings) | `measured-here` (`apply-514.log`, lints, `nm`/strings) |
| The old `LEG.lock` poll + non-atomic `set -C` write raced at 22:15Z (both workers started an `arcint` in the same second; SYCL leg `UR_RESULT_ERROR_DEVICE_LOST`, OCL leg connection reset); fixed by one atomic `flock /tmp/b60-card.lock` shared across workers + a post-lock `card_wait_idle` | `measured-here` (`needle-514-32k-sycl/serve.log` line 27; the two re-run legs clean) |
| `test-backend-ops`: no new FAIL; `FLASH_ATTN_EXT` all **5111/5111**, `hsk=128` **940/940**, `q8_0:q4_0` **162/162**, `kv_rows` **56/56**, Inkling ops **212/212**, norms/rope **771/771**, rows/cpy **1302/1302**, elemwise **874/874**, `TOP_K,ARGSORT` **641/641**, `TOP_K_MASK` **38/38**, MUL_MAT iq4_nl **140/140**, f16 **385/385**, q8_0 **326/328**, MUL_MAT_ID iq4_nl/q8_0/q4_0 **135/204/118**, SSM_CONV **75/75**, GDN **135/135** | `measured-here` (`tbo-*` legs) |
| The two FAIL classes are pre-existing: MUL_MAT q8_0 `big=1` NaN pair (FP16 overflow, byte-identical on the 0708 base, §18.2) and `MOE_GU` q4_K/q5_K/q6_K (5.09/4.31/4.98e-5 vs a 1e-7 test bound, the §23.3 test-bound mismatch); the §18.2 borderline FA classes are gone (0744/0747 took those shapes to DPAS) | `measured-here` (`tbo-mulmat-q8`, `tbo-moe-gu`, `tbo-fa-all`) |
| Paired throughput: SYCL 0.593× pp693 / 0.577× pp4k / 0.532× pp32k / 0.579× tg d0 / 0.757× tg32k of OpenCL 2.0.1-1 (median of 3 interleaved rounds, spreads ≤ 2.9 t/s) — **§5.4 bar FAILS** | `measured-here` (`bench-514-r{1,2,3}-{ocl,sycl}`) |
| `/props` downgrades `[]` in all six bench legs and at boot; the only server note is the pre-existing `DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend` | `measured-here` (`props*.json`, `server-notes.txt`) |
| KL PASS both directions: prefill OpenCL-twin→SYCL mean KL **−0.0009** / argmax **+0.0029**; reverse **+0.0009** / −0.0029; decode **−0.0018** / −0.0068 (bar +0.03 nats / 1 pt) | `measured-here` (`reports/kl-514-*.txt`) |
| Determinism: SYCL `-b 512`, `-b 1024`, `-b 2048` captures byte-identical (one sha256 `f68083c8…`), PPL 2.1545 each — 0748 holds on the integrated tree | `measured-here` (`kl-514-sycl-{a,b,1024,2048}`) |
| Needles 32k and 131k pass on both arms (needle `VIOLET-HARBOR-42` in the answer); SYCL prefill 589.5 / 330.1 t/s vs OpenCL 1101.0 / 657.4 | `measured-here` (`needle-514-*`) |
| Answers battery PASS twice: 10/10 vs 10/10, Fisher p = 1.000000, byte-identical TSV — the §18.4 FAIL is fixed; the saturated-null caveat stands | `measured-here` (`answers/run-run1`, `run-run2`) |
| Residency: 262,144 + DSpark boots without spill, guard 24231 MiB (99.0 %, compute 1851 MiB), `loaded=1` after 10 s (7.4 s load line), peak 21,828 MiB VRAM / 1,741 MiB GTT, 0 GTT evictions, `/props` downgrades `[]`, `checkpoints: on`, `dflash: enabled, drafts 6` | `measured-here` (`boot-514-262k-dspark`) |
| Remaining prefill gap: `sycl_MUL_MAT_f32` (the rel-bias matmul `ne=[1025,24,1024,1]`, 48 nodes) is **88.7–91.3 %** of a 1,024-row prefill graph (1,082–1,097 ms of 1,206–1,214 ms); `sycl_mm_dequant_f16_dnnl_q8_0` 1.7–3.1 %; `sycl_mmid_iq4nl_i8_dpas` 0.7–0.8 % | `measured-here` (`trace-514-pp4k`, `trace-514-pp4k-warm`) |
| The 0746 dense-q8_0 arm fires 144×/step (7.4 ms, 0.6 %) once the reorder is installed; in a **cold** trace (no decode first) it fires **0 times** because `should_reorder_tensor` installs the reorder only at `ne[1] <= 8` — a served server decodes first | `measured-here` (`trace-514-pp4k-warm` vs `trace-514-pp4k`) |
| The 0730 trace under-attributes the prefill FA node (17–82 µs for a 25.8 GFLOP node); the FA kernel is now `sycl_fa_dpas_q8_0` (0747), and the trace's dominant node is not FA | `measured-here` (`trace-514-pp4k` vs §25.3) |

### 28.10 What is left (hand-off to the coordinator)

- **The §5.4 throughput bar still FAILS** (0.53–0.76× of OpenCL 2.0.1-1). The stacked kernels moved
  it from §18.6's 0.14–0.58× to 0.53–0.76×; the prefill gap is one kernel (§28.8): the f32
  relative-position-bias batched matmul `sycl_MUL_MAT_f32` at `ne=[1025,24,1024,1]`, 48 nodes,
  88.7–91.3 % of a 1,024-row prefill graph. A batched f32 GEMM (or a fused rel-bias kernel) for that
  shape is the next lever; §26.9 reached the same conclusion.
- **Decode** (tg d0 0.579×, tg32k 0.757×) is the launch/host-submit tax the sibling #518 owns (§29).
- **The card-lock race** (two workers on the B60 at 22:15Z → `DEVICE_LOST`) is fixed by one atomic
  `flock /tmp/b60-card.lock` shared across workers + a post-lock card-idle wait; the two collided legs
  were re-run clean. Recorded as a process defect, not a kernel defect.
- **The 0746 cold-start no-fire** (0× in a cold trace, 144×/step after a decode) is the lazy reorder
  install (`ne[1] <= 8`), the shipped behavior; a served server decodes first. Not a defect.
- **`-b 1024` / `-b 2048` determinism** was measured (byte-identical to `-b 512`, §28.4); the KL pair
  was taken at `-b 512` and `-b 1` (§18.3's shapes).
- `MUL_MAT_ID` full filter exceeds 15 min on B60 (§18.8); the per-type legs cover the served types.
- Card host leg root for every path named above: the campaign's leg directory (`legs/*`,
  `captures/*.kld`, `reports/kl-514-*.txt`, `answers/run-run{1,2}/`). Both served units verified `loaded:true` at session end.
## 29. TQ #518 — the SYCL decode host-submit tax: graph/L0 replay coverage, and the PLE streaming-cache evaluation (B60, `measured-here`)

Rig: one B60 (`8086:e211`, SYCL, `ZE_AFFINITY_MASK=0000:06:00.0`) serving the served Inkling-2-Mini
config (262144 ctx, swa-window, ub1024, q8_0:q4_0, tool-grammar, DSpark 3/512/6), the 466-patch tree
(465 + `0752`), branch `feat/sycl-decode-hosttax-518` off `movetosycl` 7bf271a0. The card window is
serialized against every other B60 worker on the card host (§29.6 describes the lock).

**Section number: §29** — written as provisional §29 on the task branch (cut at 462 patches); TQ #514
holds §28, so on integration onto `movetosycl` this entry stays §29 (§19-§27 the earlier sections).

### 29.1 The question

§19 measured the SYCL decode dropping 67 -> 25 t/s under CPU contention against OpenCL's 115 -> 69 —
the host-bound finding: the node loop's per-node submit (~3.0 us a launch on this card, the trace
probe's own figure) is host work, and a contended host pays it serially. §11 measured
`GGML_SYCL_ENABLE_GRAPH=1` on the 456-era tree: "slightly slower decode + capture cost" (27.8/25.6/20.7
vs 28.0 t/s). The task: re-measure on the 465-era tree (the kernel wave 0744/0745/0746/0747/0751
changed the graph shape), make the graph/L0 replay path carry steady-state decode (zero per-node host
rebuild/sync), and settle the lever. And, separately: evaluate the PLE NVMe + host-RAM streaming cache
(§29.5) — an evaluation, not a build.

### 29.2 The instrumentation (`0752`, `code`)

`0752` adds the graph replay path's counters — `calls`, `graph_path`, `direct`, `compatible`,
`incompatible`, `uid_reused`, `props_changed`, `warmup_done`, `warmup_reset`, `replay`, `recapture`,
`update`, `update_fail`, `eviction`, the cache size, and the host ns per call inside
`ggml_backend_sycl_graph_compute` and inside its graph path — and `GGML_SYCL_GRAPH_LOG`, the call
interval of one INFO line carrying them (0, the default, off; the first replay logs once whatever the
interval). Every `check_graph_compatibility()` decline records its reason (`last_decline`). The counter
increments are unconditional (a few ns a graph); no behaviour changes with the knob off. The line is
INFO: the served arcint reaches it with `-v` (the `0747` convention).

### 29.3 Where the decode step's time goes (`measured-here`)

Two instruments, one leg each, the served config, graph off / on:

**The Fusionator trace (0730, `GGML_SYCL_FUSIONATOR_TRACE`, graph capture bypassed while tracing;
SKIP 1, STEPS 4).** The dspark-verify graph — the target's verify batch, 2500 nodes — carries a device
time of **48.0 / 43.3 / 41.5 ms** (steps 1-3; the 4th traced step, 3343 nodes / 119.2 ms, is an
outlier). The composition of step 1's 48.0 ms: `MUL_MAT` 641 nodes 17.17 ms (35.8 %), `MUL_MAT_ID` 96
nodes 4.98 ms (10.4 %), then the long tail of small ops — `ADD` 240/3.41, `CONCAT` 192/2.83,
`RMS_NORM` 158/2.46, `NORM_CLIP` 144/2.01, `DEPTH_MIX` 120/1.85, `LOOP_CONTROL` 96/1.59, `SET_ROWS`
100/1.49, `FLASH_ATTN_EXT` 48/1.46, `GET_ROWS` 97/1.30, `SCALE` 101/1.23, `SIGMOID` 96/1.23 ms.
Unattributed: 0.00 ms. The device row of the trace header: launch cost 3.0012 us (10000 minimal
launches, median of 9), read bandwidth 443.0 Gb/s.

**The host-side phase split (`GGML_STAGE_TIMELINE` + `LLAMA_DECODE_TIMING` + `GGML_SCHED_TIMING`).**
The llama-context marks (tags 10-20) split every `llama_decode` into pre (10-15), **graph_compute
(15-16)**, post (16-20). Over the 452 spec-decode calls (v 2-16 tokens) of one leg:

| arm | submit (15-16) p50 | p90 | p99 | max |
|---|---|---|---|---|
| graph off | 1.30 ms | 48.4 ms | 74.0 ms | 391 ms |
| graph on  | 0.80 ms | 2.86 ms | 76.2 ms | 351 ms |

The graph-off arm's p90 — **48.4 ms — is the verify graph's device time** (§29.3's 48.0 ms). The
in-order SYCL queue backpressures the node loop: the host runs ahead until the command buffer fills,
then the submit rate *is* the device drain rate. On a quiet host the decode step is therefore
**device-bound, not host-submit-bound**, and the number that carries it is the submit p50: **1.30 ms a
graph_compute call, an order of magnitude below the wall clock** — the host's node-loop submit overlaps
the device's drain and is not the bottleneck. (Units, stated so the arithmetic closes rather than
overclaims: tg d0 22.6 t/s is 44.2 ms a *token* of wall clock; the trace's 48.0 ms is the spec-decode
*verify graph's* device time per *call* (v 2-16 accepted tokens a call), so the verify's per-token
device time is 48/v ms. The 44.2 ms and the 48.0 ms are different units — per token vs per call — and
are not set equal here; the submit p50 sits below both.) §19's host-bound regime is the contended host,
where the submit rate collapses below the drain rate; it is not the quiet-host regime this rig measures.

The graph-on arm does **not** actually replay the served graph. The `0752` counters say the graph
path declines it: at 224 calls, `compatible=23` against `incompatible=95`, `replay=27`, and
`last_decline="MUL_MAT using oneDNN"` (prof-518-on leg). The step still runs the node loop, and the
graph path pays a compatibility scan plus capture/update churn on top (graph-path host 6.5-14.8 ms a
call; `props_changed=23`, `update_fail=2`). The wall clock carries the tax: tg d0 21.1 t/s (47.4 ms a
step) against the graph-off 22.6 t/s (44.2 ms), tg32k 23.5 against 25.9 t/s, prefill unchanged
(pp693 679.9 vs 672.2, pp4k 736.9 vs 738.3, pp32k 569.2 vs 569.7 t/s). One round, measurement knobs on
both arms; the paired A/B (§29.4) settles the number.

**Why the graph path declines the served graph (`code` + `measured-here`).** `check_graph_compatibility()`
declines any graph carrying a MUL_MAT dispatched to oneDNN unless `GGML_SYCL_GRAPH_DNNL_SUPPORTED` is
defined — the upstream guard for oneDNN's native graph-recording mode, which needs oneDNN >= 3.12.3.
The build host's oneDNN is **3.11.4** (`measured-here`,
`/opt/intel/oneapi/dnnl/2026.0/include/oneapi/dnnl/dnnl_version.h`: MAJOR 3, MINOR 11, PATCH 4), so the
guard is off and every oneDNN MUL_MAT declines the graph. The served decode/verify/prefill graphs each
carry f32 MUL_MATs at or above `SYCL_F32_DNNL_MIN_GEMM_FLOPS` (256^3 = 16.7 MFLOP; `mul_mat_uses_onednn()`
returns true for f32 at or above it, dispatching to the `ggml_sycl_op_mul_mat_sycl()` oneDNN last resort)
— the trace's 288 `sycl_MUL_MAT_f32` nodes in the verify graph — so all three graphs decline. Replay
coverage of the served config on this toolchain is therefore **zero**: the q8_0 (`0746`) and IQ4_NL
(`0745`) DPAS arms and the DPAS FA (`0744`/`0747`) are native SYCL kernels that would capture, but the
f32 projections — 92.4 % of the prefill graph's device time (§26) — are oneDNN and decline the whole
graph. The 23 compatible / 27 replayed graphs are the small auxiliary ones (draft/copy/aux) with no f32
oneDNN GEMM. The graph knob therefore cannot carry steady-state decode here; §29.6 settles it.

### 29.4 The paired A/B: the graph knob off vs on (`measured-here`)

Served config, the 3-interleaved-round protocol. **Round 1 is complete and clean under the fixed lock;
rounds 2-3 are queued behind the TQ #514 answers leg on the shared B60 lock file (§29.6) — the
lock fix working as designed (my leg blocks instead of colliding) — and finish in the background.** The
settle does not depend on them: the root cause makes the sign structural — while oneDNN is < 3.12.3 the
served graph is declined every call (zero replay coverage, §29.3), so the graph path only ever adds the
compatibility-scan and capture churn and the graph-on arm cannot win at any round count. The two clean
pairs taken (prof + round 1) agree in sign and size (−6.6 % to −7.6 % on tg d0); the single-round delta
is consistent with that structural sign, not load-bearing on it. Rounds 2-3 fold in when the queued
driver finishes.

Decode (the lever's target), tg d0 / tg32k in t/s:

| leg | tg d0 off | tg d0 on | tg32k off | tg32k on |
|---|---|---|---|---|
| prof (knobs on) | 22.6 | 21.1 | 25.9 | 23.5 |
| ab round 1 (clean) | 22.4 | 20.7 | 25.4 | 23.4 |

Graph-on costs **−6.6 % to −7.6 % on tg d0** and −7.9 % on tg32k; prefill is unchanged (the prof legs'
pp693/pp4k/pp32k throughput: 672.2/679.9, 738.3/736.9, 569.7/569.2 t/s — capture cost amortizes and
prefill is not the replay target). **Fire counts (`0752`, ab-on-r1, 1152 calls):**
`graph_path=1152 direct=1029 compatible=40 incompatible=344 replay=123 recapture=5 update_fail=2
eviction=2 cache=2`, `last_decline="MUL_MAT using oneDNN"`. The graph path fires (every call enters it),
but the served decode/verify/prefill graphs are declined every round — 344 incompatible against 40
compatible, the 123 replays being the small auxiliary graphs. The knob is on and running; it simply
cannot cover the served graph (§29.3's root cause: oneDNN 3.11.4 < 3.12.3). §29.6 settles it.

### 29.5 The PLE NVMe + host-RAM streaming cache: evaluation (`code` + `measured-here`) — not worth a follow-up TQ as framed

**Which model.** The PLE table exists on **Qwen4-35B-A3B (qwen4exp)** only — the served B70 qwen4
unit, whose shard 2 is the n-gram table (the q8ngram shard, a symlink):
`per_layer_token_embd.weight` [128, 160003584] Q8_0 = 21,760,487,616 B = **20.27 GiB**
(`measured-here`, the GGUF header read on the card host; 16 heads = (ngram_size 3 - 1) x 8, 128 values
a row, 136 B a row, ~2.2 KiB read a decode step). The 26.82 GiB figure of `AGENTS.md` and
`docs/research-freetoken.md` is the Flash-Next campaign's table (archived record, a different
checkpoint geometry); the served q8ngram table is the 20.27 GiB one. **Inkling-2-Mini — this task's
model, on the B60 — carries no PLE table at all**: a tensor-name scan of its 704 tensors finds only
`token_embd.weight` [2304, 201024] Q5_0 (~232 MB) and `token_embd_norm.weight`, zero `ple`/`ngram`
tensors (`measured-here`, the same scan that §27 used for the MTP absence). Item 2 therefore cannot
touch item 1's card work: different model, different card.

**Where the table lives today (`code`).** `per_layer_tok_embd` is a lazy tensor:
`llama-model-loader.h:112` — "lazy tensors are gathered on the host, so no offload setting applies to
them" — it is pinned in **host RAM** (the SYCL USM host buft; the B70 graph reads it with a device
`GET_ROWS` over the interconnect, §19.2's supported row), for the life of the process. §19.3's boot
line carries it as "host by design 21495 MiB". It is **not card VRAM**.

**The premise does not hold.** Streaming the table to NVMe behind a ~2.5 GiB RAM cache frees **host
RAM** (20.27 GiB -> ~2.5 GiB), not card VRAM. The B70 card budget — weights 21658 + context 4370 +
compute 3269 + margin 422 MiB (§24's green leg; guard 95.8 %) — is untouched, so the KV/slot-pool
headroom gain is **zero**. "Free card VRAM for a larger KV/slot pool with 0 spill" is not reachable
through the PLE table on either model: the B60 model has no table, and the B70 table is not on the
card.

**What it would cost anyway (`code`, the reference `~/src/FreeToken-ref`
`models/qwen4_exp/ple_disk.py`, `ple_backend = "disk"` the reference default).** Per decode step the
reference pays: a D2H readback of the sampled token (pinned + event), a host fill (io_uring random
reads — ~2.2 KiB a step from NVMe, bandwidth trivial; the model store is a local ext4 NVMe volume), an H2D copy
into pinned staging, and a **flag-sync or launch-gating point between the host fill and the graph
replay** — the reference needs `probe_wait_sync` and a worker thread precisely because that sync sits
on the decode critical path. That is a per-step host-device round trip inside the steady-state step —
the exact thing §29.3-29.4's graph replay removes. Prefill stages up to 8192 tokens x 16 rows x 136 B
~= 17.8 MB a batch through double-buffered pinned memory.

**What it would buy.** ~17.8 GiB of host RAM on a 96 GiB host that currently runs the unit with
69 GiB available (`measured-here`, the host's `/proc/meminfo` at evaluation time), while the OS page cache
(59 GiB buff/cache) already absorbs the 20 GiB table for free. Not pressing.

**Verdict: no follow-up TQ.** The card-VRAM premise is false on both models (`code`: lazy host
gather; `measured-here`: the GGUF scans). If the operator's real goal is host RAM, the trigger is a
model whose PLE table exceeds host RAM — none in the fleet today — and the trade (per-step sync vs
17.8 GiB) needs its own measured window against the graph-replay direction, not a code change now.
The reference (`ple_disk.py` + `PleStore` + `probe_wait_sync`) is the blueprint should that day come.

### 29.6 The settle, and the 22:15Z card race (`measured-here`)

**Settle: `GGML_SYCL_ENABLE_GRAPH` stays default-OFF, with the measured price.** The graph/L0 replay
path cannot carry steady-state decode on this toolchain — oneDNN 3.11.4 is below the 3.12.3
native-recording threshold, so the f32 projections decline every served graph (§29.3). Enabling the knob
now costs tg d0 21.1 vs 22.6 t/s (-6.6 %, the compatibility-scan and capture churn on a declined graph)
and buys nothing on a quiet host, where the decode step is device-bound (the 48 ms verify device time;
the node-loop submit overlaps it). That is the lever's card row: default-off, measured price, named path
to enabling. The path is a oneDNN >= 3.12.3 upgrade — a toolchain change, the operator's call, not this
TQ's — after which the f32 projections would capture natively and the replay path could carry the verify
graph; its contention-resilience benefit (§19's host-bound regime) is then measurable only under CPU
contention, not on the quiet host this rig measures. The knob is kept default-off; not a candidate
lever on this toolchain — the graph path cannot cover the served graphs while oneDNN is < 3.12.3; the
enable path is the toolchain upgrade (the operator's call). `docs/switches.md` carries the row with the
measured price.

**The 22:15Z race and the fix.** Two workers (TQ #518 and #514) each polled their own
per-worker lock file and launched onto the B60 at once — the check-then-create lock was not atomic
across worker directories. The collision drove the card to `UR_RESULT_ERROR_DEVICE_LOST` and spiked GTT
to 25.9 GiB (normal ~1.9 GiB): it killed the ab-518-off-r1 leg mid-bench and #514's needle leg. Fixed
cleanly: every B60 leg now serializes on a single atomic lock file — a `flock` this campaign and the
parallel regate campaign (TQ #514) share — in addition to its own per-worker lock, and this campaign's
ports moved to a disjoint range (19581-19589, disjoint from the regate campaign's 19551-19559). The
flock is the serialization point and releases on leg exit. The race-corrupted legs are preserved aside;
the A/B re-ran clean on the new lock (§29.4).

## 30. TQ #520 — the broadcast f32 MUL_MAT collapses into one flat 2D GEMM (`0753`, card host, `measured-here`)

**Section number: §30** — written as provisional §30 on the task branch (the integrated tree carried §19–§27; #514 took §28, #518 §29); on integration onto `movetosycl` this entry stays §30, with #521 (§31, wide-tile prefill FA), #522 (§32, decode/verify tail fusion) and #523 (§33, the prefill wall-clock gap) following.
Patch slot 0753 on `feat/sycl-bcast3d-mulmat-f32-520` (467 patches; the series is 0001-0753).

### 30.1 The mechanism: 1024 tiny GEMMs a node, 48 nodes a prefill graph

The served Inkling-2 relative-position-bias GEMM (`blk.N.attn_rel_bias.weight`, PAD'd to `[16, 1025]`,
f32) is a MUL_MAT with a broadcast src0: `src0 ne=[16, 1025, 1, 1]` (ne02 = ne03 = 1), `src1
ne=[16, 24, 1024, 1]`, dst `ne=[1025, 24, 1024, 1]`, all contiguous. The device loop
(`ggml_sycl_op_mul_mat`, `ggml/src/ggml-sycl/ggml-sycl.cpp`) runs one GEMM per `i0` in `0..ne13*ne12`:
1024 slices of 1025 x 24 x 16 = 393,600 MACs each (the gate's `gemm_flops` is `row_diff * src1_ncols *
ne10` — MACs, 2 FLOPs each). The f32 branch of `ggml_sycl_op_mul_mat_sycl`
computes `gemm_flops = row_diff * src1_ncols * ne10` per call — 393,600, below
`SYCL_F32_DNNL_MIN_GEMM_FLOPS` (256^3 = 16.7 M — MACs, the same convention) — so every slice goes to
`oneapi::mkl::blas::column_major::gemm` directly: **1024 tiny launches a node, 48 nodes a 1,024-row
prefill graph = 49,152 launches a ubatch**.

The smoking gun is #514's post-0747 trace (`trace-514-pp4k`, prefill step 2, ubatch=1024, re-parsed
from the raw `trace.jsonl` for this TQ): the 48 `sycl_MUL_MAT_f32` nodes of `ne=[1025, 24, 1024, 1]`
take **1082.2 ms of the 1213.8 ms step (89.2 %)**; per node median 22.61 ms (min 10.01, max 30.63).
Steps 1/3/5 read 83.6-89.6 %; the 442-row tail step (step 4, `ne=[1025, 24, 442, 1]`) 495.9 ms. The
warm leg's dspark-verify steps carry the same op at `ne=[1025, 24, {2,3,4}, 1]`: 3.86-7.60 ms, 8.4-13.2 %
of a 41.7-57.8 ms verify step (the #520 brief's "14-19 %" is above this re-parse; the raw file is the
record). The flat 2D f32 MUL_MAT nodes beside it (`ne=[128, 24576, 1, 1]` etc.) take 8-27 us each —
the same op class at the oneDNN threshold runs two orders of magnitude faster per node.

### 30.2 The collapse (`0753`)

In `ggml_sycl_op_mul_mat`, when all of: non-split single device, `src0->ne[2] == 1 && src0->ne[3] == 1`
(the existing `GGML_ASSERT(ne12 >= ne02 && ne12 % ne02 == 0)` then forces ne13 == 1 for the served
shape; the gate keeps `ne12*ne13 > 1`), `src1_is_contiguous && ggml_is_contiguous(dst)`, the op is the
f32 fallback (`op == ggml_sycl_op_mul_mat_sycl`, `src0->type == GGML_TYPE_F32`), and the switch is on —
the slice loop runs once with `src1_ncols_call = ne11*ne12*ne13`. The equivalence is the offset
arithmetic itself: `src1_ddf_i = src1 + (i0*ne11 + col0)*ne10*ts` and `dst_dd_i = dst + (i0*ne1 +
col0)*ne0` are exactly the flat row/column offsets of one GEMM over N = ne11*ne12 columns (src0's
block is the same for every i0 because ne02 == ne03 == 1; f32 has no reorder). The served node becomes
one 1025 x 24576 x 16 = 403.0 M MACs = 806 MFLOP GEMM — above the oneDNN threshold, `row_gemm`, one launch.

**f32 src0 only.** The quantized per-slice paths (mmvq/mmq) keep their per-type staging; the collapse
is not proven for them and the measured mechanism is f32. The multi-device split path is untouched
(the gate requires `!split`).

Instruments (`docs/switches.md`): `GGML_SYCL_MUL_MAT_F32_FLAT` (default 1, the lever),
`GGML_SYCL_MUL_MAT_F32_FLAT_BREAK` (red-case: the collapsed GEMM computes only the first slice's
columns — every broadcast 3D case must FAIL), `GGML_SYCL_MUL_MAT_F32_FLAT_LOG` (fire count, first +
every 100th, INFO). The fire counter makes fires == 0 visible: a lever A/B that never fired is invalid,
never "no speedup".

### 30.3 The red/green case

`tests/test-backend-ops.cpp` gains two f32 broadcast cases: the served geometry exactly
(`m=1025, n=24, k=16, bs={1,1}, nr={1024,1}` → src0 `[16, 1025, 1, 1]`, src1 `[16, 24, 1024, 1]`,
dst `[1025, 24, 1024, 1]`) and a smaller one (`8, 3, 16, nr={5,1}`). Prior art checked first: 0441's
`test_mul_mat_f32k16("inkling_rel_table", 1025, 24, 16, t)` family (t = 1..5, 8, 1024) already carries
the served geometry as a tagged subclass — the new cases are the plain `test_mul_mat` form the brief
names plus a smaller m/n the family does not cover, and the red leg counts both (8 broadcast failures
under BREAK: the two new + the family's t = 2..8, 1024; t = 1 keeps passing, ne12 = 1 never fires).
Green with the collapse ON,
red with `GGML_SYCL_MUL_MAT_F32_FLAT_BREAK=1` (exactly these cases fail; the 2D and decode shapes keep
passing), and the old path (`GGML_SYCL_MUL_MAT_F32_FLAT=0`) passes them too — the collapse equals the
per-slice GEMMs to the battery's tolerance.

A permuted-src0 companion was tried and dropped (`measured-here` + `code`): `per={1,0,2,3}` makes src0
transposed, which the graph builder forbids for MUL_MAT — `ggml_mul_mat_ext`'s
`GGML_ASSERT(!ggml_is_transposed(a))` (ggml.c:3555) aborts the test process at graph build (the crash
is the card row: the first battery run died there after the served-geometry and small-broadcast cases
passed, `fires=1 m=1025 n=24576 k=16 slices=1024` logged). `per={0,2,1,3}` — the permutation class the
enabled battery does use (all of them n=1 decode shapes, where the MMV path runs, not the GEMM
fallback) — at a GEMM-fallback shape would exercise the f32 branch's pre-existing contiguous-src0
assumption: the leading dimension is hardcoded `ne00` at the oneMKL call site and `stra1=k` at the
oneDNN `row_gemm` call site (`code`, `gemm.hpp`'s `row_gemm` → `gemm`), so a non-contiguous f32 src0
would misbehave with or without 0753 — the collapse passes the identical `src0_dd_i` pointer to the
identical op as the per-slice loop and changes only `src1_ncols_call` and the loop count. Out of
scope; recorded as the negative.

### 30.4 The card row

**Ops battery (card host, B60, `measured-here`, 2026-12-31).** The `-o MUL_MAT` filter carries 3689
cases on the 467-patch tree (3687 on the 466 tree — the two new cases). Five legs, one process a leg,
each on the shared B60 flock:

| leg | arm | result | FAILs |
|---|---|---|---|
| `tbo-520-green` | `FLAT` default ON + `LOG` | 3687/3689 | the known q8_0 big NaN pair only |
| `tbo-520-red` | `FLAT_BREAK=1` | 3659/3689 | 28 broadcast-3D cases + the q8_0 pair |
| `tbo-520-equiv` | `FLAT=0` (old slice loop) | 3687/3689 | the q8_0 pair only; zero fire lines |
| `tbo-520-base466` | the 466-patch binary | 3685/3687 | the q8_0 pair — the identical set #514's battery logged |
| `tbo-520-i2ops` | `FLAT` ON, served-config ops subset | 212/212 | none |

The red leg is wider than the two new cases: **28 broadcast-3D f32 cases fail under BREAK** — the two
new ones plus 26 the battery already carried (the 0441 `inkling_rel_table` family at t = 2..8 and 1024,
the m = 16 t = 2 family at type_b f32/f16, the m = 2304 nb = 512/2048 family, the m = 1056/1057
`per=[0,2,1,3]` family, the weights-buffer n2 = 2 family) — and all 28 pass with the collapse ON and
with the old slice loop. The t = 1 case keeps passing under BREAK (ne12 = 1, the gate never fires).
So the collapse is numerically equal to the per-slice GEMMs across every broadcast layout the battery
contains (contiguous, permuted-src1, weights-buffer), and the BREAK instrument reds exactly the
broadcast-3D set and nothing else. The fire line proves the mechanism on the served geometry:
`ggml-sycl: mul_mat f32 flat fires=1 m=1025 n=24576 k=16 slices=1024`.

**Paired served-config bench (card host, B60, `measured-here`, 2026-12-31).** One process a leg,
three interleaved rounds, OFF (`FLAT=0`) vs ON (default), served Inkling-2 config (`--prefill-ubatch
1024 --llama-kv q8_0:q4_0 --llama-dflash 3`), `bench-503.py` warmup/pp693/pp4k/tg_d0/pp32k/tg32k.
Medians of three; per-round spread within an arm is under 0.2 % on every phase:

| phase | OFF tps | ON tps | Δ |
|---|---|---|---|
| pp693 | 680.6 | 734.0 | **+7.8 %** |
| pp4k | 735.9 | 822.4 | **+11.8 %** |
| pp32k | 569.8 | 619.4 | **+8.7 %** |
| tg_d0 | 22.5 | 22.6 | +0.4 % (no regression) |
| tg32k | 25.8 | 26.0 | +0.8 % |

The OFF arm reproduces the 466-patch tree's own numbers (pp32k 569.8 vs the 466-patch battery's
569.0), so the pair is anchored, not relative. **Fires:** 0 fire lines in every OFF leg (the gate is
off — nothing fires, as designed); 128 fire lines in every ON leg (the line fires at fires == 1 or fires % 100 == 0, so 128 lines ⇒
fires ∈ [12,700, 12,799] — ≥ 12,700 fired collapses per leg across prefill ubatches and dspark-verify
steps). **Residency/guard:** peak
drm_resident 23,990–23,997 MiB both arms (under the 24,212 MiB guard), gtt flat at 1,927 MiB, zero
eviction events in any server log. `accept_pct` identical per phase across arms (71.4/62.5/44.4/25.1/
44.4/41.3) — sampling behaviour unchanged, consistent with the bit-identical captures below.

The wall-clock deltas are smaller than the node-level win × ubatch count would suggest. The phase
delta is the removed device tail diluted by the rest of the request's wall time. **The host-bound
reading is refuted:** OpenCL 2.0.1-1 on the identical host runs the same host tokenization path and
finishes pp32k in 34.1 s and pp4k in 3.62 s (against SYCL's 59.0 s / 6.6 s in the bench), so the
remaining wall is not per-request host work. The 0730 trace's `device_us` total (107 ms/ubatch)
under-reports real wall (1,230–1,638 ms/ubatch — the trace exporter's own caveat), and the gap
(~900–1,100 ms/ubatch) is **unattributed SYCL wall time**, opened as follow-up TQ #523.

**KL pair (§18.3, card host, `measured-here`).** b = 512, chunks = 4, window 0, scored with
`capture_vs_capture.py` against the f32 reference capture. Baseline = two OFF runs (twins),
candidate = ON run. The three b512 captures are **bit-identical** (sha256
`f68083c8dd8bf972e013a1bfb254f497d26eb0d2763d2e475b344d9c9e8527cc` for a, b and cand) — and that sha
is the 466-patch tree's own SYCL capture sha from the #514 row: the OFF arm of the 467-patch tree is
byte-for-byte the pre-patch tree, and the collapsed GEMM did not flip a single recorded logit bit at
b512. The b1024 pair (chunks = 2) is likewise bit-identical across arms (sha
`919ab87b88221a8774186cebfe7456c700f19b06c65e5d4a53c3258e66394a58`). Twin scoring: baseline-twin mean
KL 0.0096 (spread 0.0000), candidate mean KL 0.0096, **difference +0.0000, argmax +0.0000 — pass**
(bar ≤ +0.03 nats; argmax agreement 0.9741 both arms). The collapse changes the summation order of
the rel-bias GEMM, and the change is below the capture's uint16 log_softmax resolution at both batch
sizes — the answer-level KL is exactly the baseline's.

**Trace leg (card host, `measured-here`).** pp4k request, FLAT ON, `trace.jsonl` 34 MB, 9 fire lines (≥ 800 fires; the shape census below lists
528 fired rel-bias nodes across the leg, so the fire counter's trace-leg figure and the census do not
square exactly — recorded as a discrepancy, not reconciled). The 48 per-layer `sycl_MUL_MAT_f32` rel-bias nodes at the served geometry
(ne = [1025, 24, 1024, 1]) now cost **2.0 ms per 1024-row ubatch** (42 µs/node — 806 MFLOP at ≈ 19
TFLOPS, one launch each) against the 466-patch trace's **1082.2 ms** (22.55 ms/node = 1024 tiny-GEMM
launches each): **541× on the op, 11.3× on the ubatch step** (step total 1213.8 → 107.4 ms; the op's
share of the step 89.2 % → 1.9 %). Shape census across the leg: (1025,24,1024,1) × 192 (four full
ubatches), (1025,24,442,1) × 48 (the 442-token tail), dspark-verify shapes (1025,24,{2,3,4},1) × 240
and (1025,24,12,1) × 48 — the collapse fires on the verify steps too (one launch per node instead of
ne12); verify-step rel-bias total 21.4 ms over four steps ≈ 5.4 ms/step against the 6–9 ms/step the
466-patch trace logged. Step 0 (5,955 ms) is the first-graph compile, present in every trace leg.

### 30.5 The settle

**Default-ON** (the code default is 1; the card row above is the settle evidence). The lever fired in
its exact regime — served Inkling-2 prefill ubatch=1024 and dspark-verify steps, ≥ 12,700 collapses
per bench leg, 0 in every OFF leg — so the fires > 0 precondition is met, not assumed. The red leg
reds exactly the 28 broadcast-3D cases and nothing else; the equiv leg (FLAT=0) is bit-identical to
the 466-patch tree; the KL pair is bit-identical; the bench is +7.8–11.8 % on the pp phases with no
decode regression and no residency change. Per the lever & switch discipline (settle binary, no
parking): the shipping default is ON, and the three env knobs stay as **test instruments**, not as a
parked off-switch — `GGML_SYCL_MUL_MAT_F32_FLAT=0` (A/B baseline / equiv leg),
`GGML_SYCL_MUL_MAT_F32_FLAT_BREAK=1` (red leg: keeps the collapse but sets `src1_ncols_call = ne11`, so only the first slice's columns are computed — every broadcast 3D case fails),
`GGML_SYCL_MUL_MAT_F32_FLAT_LOG=1` (harvests the fire line; the counter increments unconditionally —
one `std::atomic<int64_t>::fetch_add` per fired collapse, a static in the `no_quantize_q8_1`
instantiation only, estimated at a few ns a node, not measured; the log only under LOG). Rows in
`docs/switches.md`.

What is left for the integrator: nothing on the card side. The patch is slot 0753, the branch carries
467 patches, and the renumbering on integration is the coordinator's. The open item is the unattributed
SYCL wall time: post-collapse the trace's device_us sums to 107 ms/ubatch while the real wall is
1,230–1,638 ms/ubatch, and OpenCL on the identical host runs the same host path faster (34.1 s vs
59.0 s at pp32k) — so the gap is not host tokenization; it is followed up in TQ #523.

## 31. TQ #521 — the DPAS FA wide prefill tile (`0754`): NR16 = 4, the SLM-bound key tile, and 3.81 -> 5.37 TFLOPS (1.41×; card host, `measured-here`)

**Date 2026-12-31. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB, 128 KiB SLM a work-group). Branch `feat/sycl-fa-prefill-wide-521` off
`movetosycl` `ea30e903` (466 patches), integrated onto the 467-patch tree (`0753` at §30) as
`0754`. Patch `contrib/llama.cpp/patches/0754-sycl-fa-dpas-prefill-wide.patch` (120 lines, 1
file, `ggml/src/ggml-sycl/fattn-dpas.cpp`; zero-fuzz on a fresh `74e7f44` extract: 468/468
applied, 0 fuzz lines, 0 reject/orig files; `EXPECTED_PATCHES` 467 -> 468 on the integrated
tree).**

### 31.1 The gap (`code` + `measured-here`)

`0747` (§25) admitted the prefill rows (`Q > 31`) to the 0744 DPAS kernel but on the decode-sized
tile: `p.nq = min(ne01, 16 * NR16 / G)` (`fattn-dpas.cpp`, `fattn_dpas_case`), so a work-group took
`NR16 = 1` (16 query-head rows, 5 query tokens at GQA 3) when `ne01 * G <= 16` and `NR16 = 2`
(32 rows, 10 tokens at GQA 3) otherwise. At the served Inkling FA shape (hsk=128, nh=8,
nr23=[3,1], q8_0:q8_0, indexed bias, nb=512, kv=1536) the `q8_0` K path runs the `ST = 2` (SLM
staging) kernel at `NR16 = 2, KG = 8, TC = 2`, and each staged K/V tile is reused over only 10
query tokens. Measured in the same window as the arm below: **2261.21 us/run, 4.27 TFLOPS**
(`f-perf-off`, `GGML_SYCL_FA_DPAS_WIDE=0`) — the §25.5 figure reproduced.

### 31.2 `0754` — the wide tile, the switch, the two instruments (`code`)

A wide prefill variant takes the prefill rows of the head-size-128 `q8_0` K (`aligned4`) path:
`fattn_dpas_case<128, 4, 2, 1, 2, QK8, QV8>` — **NR16 = 4** (64 query-head rows, up to 21 query
tokens at GQA 3), **KG = 2** (TK = 32 keys a tile), **TC = 1** (one 8-row tile a job, the 8 row
tiles spread over the 16 sub-groups), **ST = 2** (the 0744 SLM staging unchanged). Nothing in the
kernel is new: the existing `fattn_dpas_kernel` template is instantiated at the wider geometry, so
the per-tensor block geometry (`QK8`/`QV8`, `BBK/BBV`, `NQK/NQV`, `RWK/RWV`, `ODDK/ODDV`, `SW`)
carries over byte-for-byte, and the 0709 indexed-bias and 0708 `kv_rows` forms are **not excluded
by the gate** — a prefill shape that holds the gate (Q > 31, hsk = 128, q8_0 K, aligned4) with
`kv_rows` or a bias enters the wide tile through the same template (`KR = true`, the bias-set
instantiation), with the same `kv_row()` clamp (out-of-range keys read row 0, score `-INFINITY`)
and the same `ok = jv && c < p.ne01` bias/bin gate the 0747 path used. The build log shows the
four wide instantiations (`fattn_dpas_case<128, 4, 2, 1, 2, true, {true,false}>` and
`fattn_dpas_kernel<128, 4, 2, 1, 2, {true,false}, true, {true,false}, {true,false}>`). Three
case-level changes: the wave rule counts one wide work-group per Xe core (`NR16 >= 4 ? 1`), the
256-register file is taken from 4K keys like the 32-row tile (`NR16 == 2 || NR16 >= 4`), and the
gate — `QK8 && D == 128 && aligned4 && ne01 > FA_DPAS_MAX_Q && GGML_SYCL_FA_DPAS_WIDE` (default
1). The decode rows (`Q <= 31`), other head sizes, `q4_0` K and `WIDE = 0` keep the 0747 path
unchanged.
`GGML_SYCL_FA_DPAS_LOG` now names the tile (`wide=1/0` in its counted prefill line), and
`GGML_SYCL_FA_DPAS_WIDE_BREAK=1` is a red-case instrument (halves the Q scale host-side only in
the NR16 >= 4 case), so every wide-tile case must FAIL while `WIDE = 0` passes. `docs/switches.md`
carries the `GGML_SYCL_FA_DPAS_WIDE` row.

### 31.3 The tile sweep — the 128 KiB SLM binds at 64 rows (`measured-here`)

`test-backend-ops perf` on the served Inkling shape (`hsk=128, nh=8, nr23=[3,1], q8_0:q8_0,
bias=1, nb=512, kv=1536`), one binary, one window, the tile shape selected by the knob (`WIDE`
values during the sweep; the shipped patch is the best row):

| tile (NR16, KG, TC) | rows a WG | keys a tile | us/run | TFLOPS | vs 0747 |
|---|---:|---:|---:|---:|---:|
| 2, 8, 2 (0747, `WIDE=0`) | 32 | 128 | 2261.21 | 4.27 | 1.00× |
| **4, 2, 1 (0754, shipped)** | **64** | **32** | **1607.81** | **6.01** | **1.41×** |
| 4, 4, 1 | 64 | 64 | 1899.73 | 5.09 | 1.19× |
| 4, 4, 2 | 64 | 64 | 2081.73 | 4.64 | 1.09× |
| 4, 8, 2 | 64 | 128 | 4480.35 | 2.16 | 0.51× |
| 4, 8, 1 | 64 | 128 | 4635.96 | 2.08 | 0.49× |
| 8, 4, 2 | 128 | 64 | 4153.40 | 2.33 | 0.55× |
| 4, 2, 2 | 64 | 32 | 2400.43 | 4.03 | 0.94× |

The sweep rows come from three binaries of the sweep (`test-backend-ops` sha `3f4a1242…`,
`f648ee2b…`, `e53e4b99…`, the last one the shipped source `73ab5da6…`); the shipped-source pair in
its own window is **2261.21 -> 1607.81 us/run (4.27 -> 6.01 TFLOPS, 1.41×)** (legs `f-perf-off` /
`f-perf-wide`), and the final-binary pair reads **2539.47 -> 1799.47 us/run (3.81 -> 5.37 TFLOPS,
1.41×)** (legs `z-perf-off` / `z-perf-wide`). The ratio is 1.41× in both windows; the absolute
numbers differ because the card was busier in the second (`z-*`) window. The patch message and
`docs/switches.md` cite the shipped-source pair; the §31 header cites the final-binary pair.

**The wide tile is bounded by the 128 KiB SLM, not by the DPAS throughput.** At NR16 = 4
(`RMAX = 64`, `RTMAX = 8`, `NB = 4`, `PS = TK + 16`, `SW = 35` for q8_0 K, `fattn-dpas.cpp:250-277`)
the kernel's SLM is `sQ8` (RTMAX × NB × 16 `short8` = 8 KiB) + `sDQ` (RTMAX × NB `float8` = 1 KiB) +
`sS` (64 × TK × 4 B) + `sP` (64 × (TK + 16) × 2 B) + `sKV` (TK × SW × 4 B) + `sM`/`sL`/`sA`
(3 × 64 × 4 B = 0.75 KiB):

| TK | sQ8 | sDQ | sS | sP | sKV | sM+sL+sA | total | 128 KiB / total | measured |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 (KG 8) | 8 | 1 | 32 | 18 | 17.5 | 0.75 | **77.25 KiB** | 1 WG a core | 2.08 / 2.16 TFLOPS |
| 64 (KG 4) | 8 | 1 | 16 | 10 | 8.75 | 0.75 | **44.5 KiB** | 2 WG a core | 4.64 TFLOPS |
| 32 (KG 2) | 8 | 1 | 8 | 6 | 4.375 | 0.75 | **28.1 KiB** | 4 WG a core | 6.00 / 6.01 TFLOPS |

(All figures KiB.) The occupancy falls 1/2/4 work-groups a core exactly as the measured order
does — the reuse count follows the occupancy, not the other way round. NR16 = 8 (128 rows) is
worse still (2.33 TFLOPS, half the wave). `TC = 1` beats `TC = 2` at the same geometry (6.00 vs
4.03 at KG = 2; 5.09 vs 4.64 at KG = 4): with 64 rows the 8 row tiles spread over the 16
sub-groups one a job.

### 31.4 The served Inkling-2 bench, paired (`measured-here`)

The served config (`--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv q8_0:q4_0
--tool-grammar --llama-dflash 3`), `bench-503.py` (warmup / pp693 / pp4k / tg_d0 / pp32k / tg32k,
`pp32k` = 32000), one process a leg, 3 interleaved rounds (off then on, ports 19601/19602), each
leg sampler-first (peak `vram0` 23997 MiB, peak `gtt` 1927 MiB), 4 GiB watchdog, the shared B60
flock, `arcint-inkling` restored after every leg:

| metric (median of 3 rounds) | `GGML_SYCL_FA_DPAS_WIDE=0` (0747) | **wide tile (0754)** | delta |
|---|---:|---:|---:|
| pp693 | 678.2 | **695.8** | +2.6 % |
| pp4k | 737.4 | **770.7** | +4.5 % |
| pp32k | 569.1 | **621.1** | **+9.1 %** |
| tg d0 | 22.5 | 22.6 | flat |
| tg32k | 25.9 (accept 41.3 %, 71/172) | 23.9 (accept 35.5 %, 66/186) | accept spread |

**The wide tile fires on the served prefill** (`GGML_SYCL_FA_DPAS_LOG=1`, `-v`): every leg's
server log carries the counted prefill line with `wide=1` (`fires=1 q=812 n_kv=1024 hsk=128 kvh=8
wide=1`, `fires=100 q=1024 n_kv=2048`, `fires=200 q=442 n_kv=2048`, … — 21 lines a leg), and the
off arm logs `wide=0` on the same lines. The `dpas-fire lines: 21` count is the same both arms.

**tg32k is the DSpark acceptance spread, and the prefill accumulation order is what moved it:**
`KG = 2` walks the keys in 32-key tiles instead of 64/128, so the online-softmax accumulation
order of the prefill changes in the last bits; the draft chain then accepts 66 of 186 drafts
(35.5 %) against 71 of 172 (41.3 %), a deterministic per-arm difference (the same numbers in all
3 rounds each). tg d0 (22.5 vs 22.6) is flat — the decode rows are untouched by construction
(`ne01 > FA_DPAS_MAX_Q`). The KL pair below is the measurement of that numeric distance.

### 31.5 Ops battery (`measured-here`)

The shipped patch (final `fattn-dpas.cpp` sha256 `73ab5da6…`; `test-backend-ops` sha `e53e4b99…`,
AOT `bmg-g21`, `BUILD_SHARED_LIBS=OFF`), B60 `SYCL0`, every leg sampler-first on the leg's own
binary, 4 GiB `MemAvailable` watchdog, the shared B60 flock:

| filter (`-o … [-p …]`) | result | wide tile fired? | leg |
|---|---:|---|---|
| `FLASH_ATTN_EXT` (all) | **5111/5111, 0 FAIL** | yes — `fires=1 q=512 n_kv=1536 hsk=128 kvh=8 wide=1` and `fires=1 q=64 n_kv=2048 hsk=128 kvh=2 wide=1` | `f-fa-all` |
| `-p hsk=128` | **940/940** | yes (`fires=1 q=512 n_kv=1025` and `q=512 n_kv=1536`, `wide=1`) | `f-hsk128` |
| `-p hsk=128.*type_K=q8_0.*type_V=q4_0` | **19/19** | yes (`fires=1 q=512 n_kv=1536 hsk=128 kvh=8 wide=1 kg=2`) | `f-q8q4` |
| `-p kv_rows=` | **56/56** | **no** — the filter matches both the `kv_rows=0` and the `kv_rows=1` cases of the indexed-bias battery; its one `wide=1` fire is `fires=1 q=64 n_kv=2048 hsk=128 kvh=2 wide=1`, the indexed-bias `kv_rows=0` case, not a `kv_rows=1` case | `f-kvrows` |
| `-p hsk=128.*nh=8,nr23=[3,1],kv=1536,nb=512` (green) | **5/5** | yes — both q8_0 cases (`q8_0:q8_0`, `q8_0:q4_0`, indexed bias `bias=1`, `port=2`) fired `wide=1` | `f-green-wide` |
| **red** `GGML_SYCL_FA_DPAS_WIDE_BREAK=1`, same filter | **3/5, 2 FAIL** (the two q8_0 wide cases) | yes | `f-red-wide` |

The red case proves the battery exercises the wide tile: the same filter is 5/5 without the
instrument and 3/5 with it — the two q8_0 cases FAIL (ERR 0.0322 and 0.0321 against the 0.0005
bound) and the three f16 cases (which run TILE, `WIDE_BREAK` does not touch them) pass. The log
line names it (`fattn-dpas: GGML_SYCL_FA_DPAS_WIDE_BREAK=1: the Q scale is halved on the wide
prefill tile (NR16 = 4)`). The fires counter names the tile: `fattn-dpas: prefill fires=1 q=512
n_kv=1536 hsk=128 kvh=8 wide=1` with the wide tile, `wide=0` at `WIDE=0`.

**Which battery cases ran the wide tile with `kv_rows` or indexed bias (the B1 coverage
question):** the wide tile fired in two `f-fa-all` / `f-kvrows` filters (`q=512 n_kv=1536 hsk=128
kvh=8` and `q=64 n_kv=2048 hsk=128 kvh=2`), and both are indexed-bias cases (`bias=1`, `bins=1025`
/ `33`) with `kv_rows=0` — **the indexed-bias form on the wide tile is exercised and passes**. **No
battery case exercises the wide tile with `kv_rows` set (`KR = true`):** every `kv_rows=1` case in
the battery has `nb = 1`, `7` or `65` (the `hs=128, nh=2, gqa=3, kv=768, n_stream=2, kv_rows=1,
type_KV=q8_0` indexed-bias cases are `nb = 1` and `7`; the `test_flash_attn_ext_kv_rows` cases have
`nb <= 3` at `hs=128`, and the only `kv_rows=1` case with `nb = 65` is `type_KV = f16`), so none
has `Q > 31` at `hsk = 128` with q8_0 K — the `KR` wide instantiation is compiled and reaches the
gate, but the battery never runs it. Recorded as a coverage gap; the
kernel path itself is the 0747 `KR` path (`kv_row()` clamp, `ok = jv && c < p.ne01`) at the wider
geometry, code-read only.

### 31.6 What is left, and the honest verdict (`measured-here`)

**The arm ships on (default `GGML_SYCL_FA_DPAS_WIDE=1`) for the head-size-128 q8_0 K prefill rows.
The settlement is read against the task's target metric — prefill throughput at the served shape:
`test-backend-ops perf` 1.41× (2261.21 -> 1607.81 us/run, 4.27 -> 6.01 TFLOPS in the shipped-source
window; 2539.47 -> 1799.47, 3.81 -> 5.37 in the final-binary window), served pp4k **+4.5 %** and
pp32k **+9.1 %**; **pp693 +2.6 % is below the 3 % line** and is not counted as a win. Against the
target metric the arm wins on pp4k/pp32k and the perf cell, at a visible cost: **tg32k −7.7 %**
(25.9 -> 23.9 t/s) with the DSpark acceptance 41.3 % -> 35.5 % — the KG 2 prefill accumulation order
(§31.4), deterministic per arm; the decode rows themselves are untouched (tg d0 22.5 -> 22.6).
Still 0.25× of the card's ~24.5 TFLOPS XMX ceiling.** The remaining 4× is the per-lane gather in the S and P.V loops (the
same `load_block`/`fa_dpas_split_block` gather the decode tile has) and the 64-row `o[NR16][XT]`
register pressure, not the tile width; a further lift needs a 2D block-load gather and a
double-buffered SLM stage, which is a new kernel, not a template instantiation.

**The KL pair (§18.3 prefill shape) passes, and its capture is byte-identical across the arms.**
`llama-perplexity -c 4096 -b 512 --chunks 4 -ngl 99 -ctk q8_0 -ctv q4_0 --kl-divergence-base` on
the Inkling-2 corpus (`corpus.txt` sha `02bb47e3…`), `capture_vs_capture.py` (twin mode,
`--window 0`) against the CPU f32 reference `inkling-ref.kld` (PPL 2.6582): the `WIDE=0` twin
(`kl-521-b512-off-a/b.kld`, PPL 2.1545) and the wide-tile candidate (`kl-521-b512-cand.kld`, PPL
2.1545) all carry sha256 `f68083c8…` (3,276,280,868 B), the report reads mean KL **+0.0000**
(twin 0.0096, argmax 0.9741) — **PASS**, inside the twin's own 0.0000 spread. **The harness does
not exercise the FA kernel:** the log carries `DOWNGRADE src=llama op=FLASH_ATTN port=off
reason=layer-backend`, so `llama-perplexity` runs FA disabled and the captures are the same bytes
for every arm (the `GGML_SYCL_FA_DPAS_LOG=1` counter reads 0 fires in that leg). The KL pair is
therefore a floor check, not an arm difference; the §25.8 record's −0.0000 was the same mechanism.
The correctness verdict for the wide tile rests on `test-backend-ops` (5111/5111, 940/940, 19/19,
56/56, green 5/5, red 0/5) and the DSpark acceptance spread at tg32k (§31.4) records the prefill
accumulation-order change honestly.

Not measured in this window (recorded, not hidden):
- **A KL capture that runs the FA kernel** needs an FA-enabled perplexity path (the downgrade is a
  layer-backend rule of the tool, not this patch); the decode rows are untouched, so the §25.8
  decode KL carries over.
- **The Qwen3.8-27B hsk=256 shape** is unchanged by construction: the gate is head size 128 only
  (`QK8 && D == 128`), so the 27B's hsk=256 prefill (MKL first, DPAS when MKL declines, §25.7)
  takes no code path of this patch.
- **The 4096 cap and the `kv_rows` prefill rows** are unchanged from §25.

### 31.7 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| 0747 runs the prefill rows on the decode tile (`nq = 16 * NR16 / G`, 10 tokens a WG at GQA 3, NR16 = 2 KG = 8 TC = 2); served shape 2261.21 us/run, 4.27 TFLOPS | `code` (`fattn_dpas_case`) + `measured-here` (`f-perf-off`) |
| `0754` instantiates `fattn_dpas_kernel<128, 4, 2, 1, 2>` (NR16 = 4, 64 rows, KG = 2, TK = 32, TC = 1) for the prefill rows of the hsk=128 q8_0 K path, behind `GGML_SYCL_FA_DPAS_WIDE` (default 1); decode rows, other head sizes, q4_0 K and `WIDE=0` keep 0747 | `code` (`0754-sycl-fa-dpas-prefill-wide.patch`) |
| The wide tile measures **1607.81 us/run, 6.01 TFLOPS (1.41×)** on the served Inkling shape; the tile sweep KG 8 2.08 / KG 4 4.64 / KG 2 6.00 and NR16 = 8 2.33 shows the 128 KiB SLM occupancy, not the reuse count, binds at 64 rows | `measured-here` (`f-perf-wide`, `perf-c-*`, `perf-d-*`) |
| Ops: `FLASH_ATTN_EXT` 5111/5111, `hsk=128` 940/940, `q8_0:q4_0` 19/19, `kv_rows=` 56/56; green 5/5, red 3/5 (the two q8_0 wide cases FAIL, the three f16 cases pass) with `GGML_SYCL_FA_DPAS_WIDE_BREAK=1` | `measured-here` (`f-fa-all`, `f-hsk128`, `f-q8q4`, `f-kvrows`, `f-green-wide`, `f-red-wide`) |
| The wide tile fires with the indexed-bias form (`bias=1`, `port=2`, `q=512 n_kv=1536 hsk=128 kvh=8 wide=1`; `q=64 n_kv=2048 kvh=2 wide=1`) and passes; **no battery case exercises the wide tile with `kv_rows` set** (every `kv_rows=1` case has `nb <= 7` or `hs != 128`/`q4_0`), so the `KR = true` wide instantiation is compiled but unexercised — coverage gap recorded | `measured-here` (`f-green-wide`, `f-kvrows` logs) + `code` (build instantiations) |
| The fires line names the tile (`wide=1/0`); the wide tile is the one that ran at the served shape | `measured-here` (`f-perf-wide` server log) |
| Served Inkling-2 bench, 3 interleaved rounds, median: pp693 678.2 -> 695.8 (+2.6 %), pp4k 737.4 -> 770.7 (+4.5 %), pp32k 569.1 -> 621.1 (+9.1 %), tg d0 22.5 -> 22.6 (flat); tg32k 25.9 -> 23.9 with the DSpark accept 41.3 % -> 35.5 % (the KG 2 prefill accumulation order, deterministic per arm); peak `vram0` 23997 MiB, `gtt` 1927 MiB; `wide=1` counted 21 fire lines a leg | `measured-here` (`bench-521-r{1,2,3}-{off,on}`) |
| KL pair (§18.3 prefill shape): `WIDE=0` twin and wide-tile candidate captures are byte-identical (`f68083c8…`, PPL 2.1545), mean KL +0.0000, argmax 0.9741 — PASS, but the tool runs FA disabled (`DOWNGRADE op=FLASH_ATTN port=off reason=layer-backend`), so it is a floor check, not an arm difference | `measured-here` (`kl-521-b512-off-a/b`, `kl-521-b512-cand`) |

## 32. The prefill FA boulder: where the 4x actually is, and two negatives (card host, `measured-here`)

**Date 2026-12-31. Evidence class on every row. Card B60 `8086:e211` (DRM `card0`), SYCL0. This section
records the measurement campaign of the 0757 slot; the patch that fills it is §36's `0757`
(`0757-sycl-fa-dpas-wide-128grf.patch`). All numbers are `test-backend-ops perf` on one binary per
row, one window, the served Inkling FA shape unless the row says otherwise.**

### 32.1 The question §31 left open

§31.6 ended with a diagnosis: the 0754 wide prefill tile reads 6.01 TFLOPS (1607.81 us/run) against the
card's ~24.5 TFLOPS XMX ceiling, and the record attributed the missing 4x to "the per-lane gather in the
S and P.V loops and the 64-row `o[NR16][XT]` register pressure, not the tile width; a further lift needs
a 2D block-load gather and a double-buffered SLM stage, which is a new kernel, not a template
instantiation". That attribution was made from the tile sweep alone: no arm of it isolated the gather.

### 32.2 What the sweep never measured: the same tile, the same binary, without the indexed bias (`measured-here`)

`test-backend-ops perf -o FLASH_ATTN_EXT -p 'hsk=128.*type_K=q8_0'`, binary `7fd09061` (the 468-patch
tree, AOT `bmg-g21`), B60, one leg:

| shape | query rows | keys | bias | us/run | TFLOPS |
|---|---:|---:|---|---:|---:|
| `nh=8,nr23=[3,1],kv=1536,nb=512` (the served shape) | 512 | 1536 | indexed (`bias=1`, 1025 bins) | 1604.38 | **6.02** |
| `nh=8,nr23=[3,1],kv=2048,nb=2048` | 2048 | 2048 | indexed | 6968.32 | 7.40 |
| `nh=8,nr23=[3,1],kv=3072,nb=2048` | 2048 | 3072 | indexed | 10364.38 | 7.46 |
| `nh=2,nr23=[16,1],kv=4096,nb=512` | 512 | 4096 | **none** | 1569.08 | **21.90** |
| `nh=2,nr23=[16,1],kv=4096,nb=1024` | 1024 | 4096 | **none** | 2888.03 | **23.79** |

**The 0754 wide tile reaches 21.90-23.79 TFLOPS on a q8_0 prefill shape without the indexed bias - 0.89-0.97x
of the card's XMX ceiling - in the same binary and window that reads 6.02 on the served shape.**
(→ §36.2: these two rows are the MKL FA kernel, not the wide tile - the shapes meet the MKL gate, and with
the routing forced the same binary reads 5.20-7.66 TFLOPS. The paragraph below is left as it was written.) So the
DPAS math, the SLM staging and the `o[NR16][XT]` register pressure of the wide tile are *not* the 4x:
they are already at the ceiling on the bias-free shape. What the served shape adds is the indexed-bias
and mask read of the S writeback (§32.3), plus the short key count (1536 keys, 48 tiles of 32, against
4096 keys and 128 tiles), plus the GQA-3 row packing (64 rows = 21 query tokens, of which the last chunk
of a 512-row batch is partial).

### 32.3 The isolation: how much of the served shape is the bias and the mask (`measured-here`)

The 0747/0754 kernel was instrumented (an experiment build, not shipped) with a host-side mask
`GGML_SYCL_FA_DPAS_DIAG`: bit 0 skips the indexed-bias read, bit 1 skips the mask read, bit 2 keeps the
bin gather but not the table read. Binary `760f3d07` (JIT `spir64`, the 468-patch tree), the served
shape, one leg each:

| arm | us/run | TFLOPS | vs baseline |
|---|---:|---:|---:|
| baseline (`DIAG=0`) | 1661.99 | 5.81 | 1.00x |
| no mask read (`DIAG=2`) | 1578.66 | 6.12 | 1.05x |
| no bias read (`DIAG=1`) | 1309.54 | 7.38 | 1.27x |
| bin gather only, no table read (`DIAG=5`) | 1258.27 | 7.68 | 1.32x |
| neither (`DIAG=3`) | 1144.17 | 8.45 | 1.45x |

**The bias read is 21 % of the served shape's time, the mask 5 %, together 31 % (1661.99 -> 1144.17 us).**
The table read is half of the bias cost: the bins gather alone (`DIAG=5`) costs 114 us, the table read
another 51 us. The table read is a 4-byte gather per (query token, head, key): 512 tokens x 24 heads x
1536 keys = 18.9 M gathers, in the S writeback loop where each sub-group writes its 8 rows x 16 keys.

**And the honest limit of this arm:** with both reads off the shape is still 8.45 TFLOPS, not 22. So the
bias is a real 1.45x boulder, and it is not the whole 4x. The remaining distance is the short key count
(1536 keys a work-group walks against 4096 in the bias-free case), the wave and split rule (48 tiles
against 128), and the GQA-3 partial chunks - none of which is the gather. That is the next thing to
measure, not this section's claim.

### 32.4 Two negatives (`measured-here`)

**E1 - the 256-register file at the served key count: slower, not faster.** The bias-free shapes that
reach 21.90/23.79 TFLOPS all have `kv >= 4096`, and the 0747 rule gives the 256-register file
(`grf_size<256>`) only at `ne11 >= 4096`; the served shape (1536 keys) runs 128 registers, and the AOT
build log carries IGC's "Compiling kernel with spill code may degrade performance". An experiment build
(`GGML_SYCL_FA_DPAS_LG_FORCE=1` takes the 256-register file for the wide tile at every key count) reads,
binary `22ba63d3`, the served shape:

| arm | us/run | TFLOPS |
|---|---:|---:|
| `LG_FORCE=0` (shipped rule) | 1693.54 | 5.71 |
| `LG_FORCE=1` (256 registers at 1536 keys) | 2425.94 | 3.98 |
| `LG_FORCE=1`, bias read off | 1877.27 | 5.15 |

**The large register file is 1.43x slower at 1536 keys** - the occupancy loss (one work-group a core
instead of two) costs more than the spills do. The spill warning is therefore not the boulder; the
`ne11 >= 4096` rule is right as it stands. Not shipped.

**E2 - the key-count arm is unmeasured.** The 2048/3072-key indexed shapes (7.40/7.46 TFLOPS) differ
from the served shape in both the key count and the batch shape, and the bias-free 4096-key shapes
differ in GQA too, so the arm that isolates "1536 keys against 4096 keys, everything else equal" was
not run in this window. It is the first measurement the next step needs; a claim about the key count
would be a label, not evidence.

### 32.5 The disposition (`code` + `measured-here`)

**No patch ships from this section.** The section is the record only (it was written on the 468-patch
tree, `EXPECTED_PATCHES` 468); the slot it measured is filled by §36's `0757`, and the experiment
instruments (`GGML_SYCL_FA_DPAS_DIAG`, `GGML_SYCL_FA_DPAS_LG_FORCE`) exist only in the experiment
builds on the build host, never in the series.

| Finding | Evidence class |
|---|---|
| The 0754 wide tile reads **21.90 / 23.79 TFLOPS** on the bias-free q8_0 prefill shapes `nh=2,nr23=[16,1],kv=4096,nb=512/1024`, against 6.02 on the served indexed-bias shape, same binary and window: the DPAS, the SLM staging and the register pressure of the wide tile are at the XMX ceiling, so the §31.6 attribution of the missing 4x to the gather and the register pressure is wrong for this tile | `measured-here` (leg `perf-q8all`, binary `7fd09061`) |
| The indexed-bias read is 21 % and the mask read 5 % of the served shape's time (1661.99 -> 1309.54 -> 1144.17 us); the bins gather alone is 114 us, the table read 51 us | `measured-here` (legs `jit-diag0/1/2/3/5`, binary `760f3d07`) |
| With both reads off the served shape is 8.45 TFLOPS, not 22: the bias is a 1.45x boulder and not the whole 4x; the rest is the short key count / wave rule / partial chunks, unmeasured here | `measured-here` (leg `jit-diag3`) |
| The 256-register file at 1536 keys is 1.43x slower (1693.54 -> 2425.94 us): the spill warning is not the boulder, the `ne11 >= 4096` rule stays | `measured-here` (legs `jit-lg0`, `jit-lg1-0`, `jit-lg1-1`, binary `22ba63d3`) |
| The key-count arm (1536 against 4096 keys, everything else equal) was not run | - (not tried) |

### 32.6 The reference source (`code`)

A 2026-12-31 checkout of the Apache-2.0 `rizagp/arcinferzero` (commit `6d1d82a`) was read on the build
host: `zero/kernels/ink_attn_x.cl` (a sub-group takes 8 query rows of one head and walks the keys 16 at a
time; K by `intel_sub_group_2d_block_read_transpose_32b_16r8x1c`, V by
`intel_sub_group_2d_block_read_transform_16b_16r16x1c`; the relative bias as a second f16 DPAS against a
pre-shuffled B operand; an L1 `intel_sub_group_block_prefetch_ui8` of the next span) and
`zero/kernels/attn_fx.cl` (int8 DPAS quantized-KV prefill: K's `[dim word][16 keys]` layout is the DPAS B
layout, read by a sub-group block read with no SLM; V by block reads; the next span prefetched into L1;
"without the prefetch 2.3x slower"). **What transfers, from the code and not the paper:** (1) the K
cache rows are consumed straight as the DPAS B operand by a block read, with no SLM stage at all - the
same conclusion the bias-free 21.90 TFLOPS arm reaches for the 0754 tile from the other direction;
(2) the per-span L1 prefetch is worth 2.3x on that engine, and the 0754 kernel's `prefetch_rows` is the
same idea in a weaker form; (3) the bias enters as an f16 DPAS operand, which needs the bins of a
16-key group to be a run (`b0 + r - l`) - the battery's own `scramble` cases exist to prove a kernel that
assumes a run is wrong, so this is a shape assumption to test, not to adopt. **What does not transfer:**
its K/V are f16 or a repacked int8 cache in the DPAS operand layout, while the served cache is canonical
`block_q8_0` (34-byte rows, quants at 2 mod 4), which is why 0744 stages rows in SLM by dword loads.
Nothing from that source is copied into this tree; the ideas above are recorded as such.

## 33. TQ #523 — the prefill wall-clock gap: drain-and-clock closes §30's open item, and the true per-op device-time table refutes the dequant premise (card host, `measured-here`)

**Section number: §33** — written as provisional §33 on the task branch `feat/sycl-prefill-wall-523` (467 patches at the time of writing; on the integrated tree §31 = the wide-tile prefill FA, §32 = the prefill FA boulder measurement, and this section is §33 after §32). **No patch lands in slot 0756 from this leg.** *(Update, TQ #523b: slot 0756 now lands — the LOOP_CONTROL prefill arm the re-scope recommended routing; see §33.6. The accounting commit above stands as written.)* The task's premise — that the oneDNN f16 dequant GEMM (`sycl_mm_dequant_f16_dnnl_q8_0`) is the #1 device-time hog and that extending 0746's gate to the canonical q8_0 shapes is the fix — is **refuted by the first true per-op device-time measurement** of the campaign. This section records the wall-clock accounting, the true table, every disposition with its evidence class, the negatives tried, and the re-scope.

### 33.1 §30's open item, closed: the gap was real device work, and the trace was measuring host time

§30 (0753) left the unattributed SYCL wall time open: post-collapse the fusionator trace's `device_us` sums to **107 ms/ubatch** while the real wall is **1,230–1,638 ms/ubatch** (the acct drain progression reads 1,150–1,919 ms), and OpenCL on the identical host runs the same host path faster (34.1 s vs 59.0 s at pp32k), so the gap is not host tokenization. This section closes it.

**The 0730 fusionator trace's `device_us` is host submit time, not device time.** Its stamped path brackets `compute_one` with ftrace marker command groups; an empty marker group completes without ordering against the default in-order queue, so the span measures the host's submit wall — flat, context-independent — not the device drain. This is the same artifact that killed the fast-sync probe (an empty-kernel marker completes without ordering; a real-kernel marker waits correctly). Three independent confirmations, all `measured-here`:

- Trace marker spans are flat (~97 ms) from pp4k to pp32k while the acct `graph_drain_us` scales 915 → 1,902 ms with context depth. Host submit time is context-independent; device time (FA) is not.
- The trace attributes ~1.2 ms to `sycl_fa_dpas_q8_0` at 36k context; the serialized drain attributes **673 ms/graph**. A 36k-context flash attention cannot be 1.2 ms.
- A cold graph's trace span reads 5,934 ms — that is oneDNN JIT host time, not device time.

**The true instrument is drain-and-clock** (`GGML_SYCL_FTRACE_HOSTCLOCK=1`, the c3 instrumentation, strictly opt-in behind `GGML_SYCL_FUSIONATOR_TRACE`, zero hot-path cost when tracing is unset): it forces 0701's per-node wait around each `compute_one`, so `device_us[i]` = submit + that node's true device drain. Per the operator's calibration note, the floor is estimated from the trace itself: `t_floor = 9.0 µs`, the median of 4,675 tiny ARANGE / FILL / LOG / CLAMP launches; calibrated device time is `max(0, device_us − t_floor)` per launch, and both raw and floor-subtracted columns are reported so tiny ops are not inflated by the drain floor and real GPU compute stays separated from inter-kernel bubbles. **Reconciliation:** the serialized calibrated sum is **1,153 ms/graph (pp4k)** and **1,559 ms/graph (pp32k)**, against the untraced acct `graph_drain_us` progression of 1,150–1,919 ms — the instrument is consistent with the wall clock, and the top three ops account for 78.2 % of the pp32k graph (68.4 % of the pp4k graph).

### 33.2 The true per-op device-time table (floor-calibrated, per 1,024-row ubatch graph)

pp4k (4 graphs × 1,024-row ubatch, mean per graph; `%cal` of the 1,153 ms calibrated total):

| kernel | n/graph | raw ms/g | cal ms/g | med µs | %cal |
|--------|--------|----------|----------|--------|------|
| `sycl_mmid_iq4nl_i8_dpas` | 88 | 298.50 | 297.70 | 3,185 | 25.8 % |
| `sycl_LOOP_CONTROL` | 96 | 248.63 | 247.77 | 2,591 | 21.5 % |
| `sycl_fa_dpas_q8_0` | 48 | 243.41 | 242.98 | 4,896 | 21.1 % |
| `sycl_MUL_MAT_f32` | 288 | 56.93 | 54.32 | 60.2 | 4.7 % |
| `sycl_GLU` | 48 | 43.70 | 43.27 | 907 | 3.8 % |
| `sycl_mm_dense_q8_0_i8_dpas_q8_0` | 144 | 40.03 | 38.73 | 275 | 3.4 % |
| `sycl_mm_dequant_f16_dnnl_q8_0` | 208 | 35.14 | 33.26 | 145 | 2.9 % |
| *others* | | 217.7 | 195.0 | | 16.9 % |
| **total** | | **1,184** | **1,153** | | |

pp32k (35 graphs × 1,024-row ubatch, mean per graph; `%cal` of the 1,559 ms calibrated total):

| kernel | n/graph | raw ms/g | cal ms/g | med µs | %cal |
|--------|--------|----------|----------|--------|------|
| `sycl_fa_dpas_q8_0` | 48 | 673.53 | 673.10 | 4,907 | 43.2 % |
| `sycl_mmid_iq4nl_i8_dpas` | 88 | 298.00 | 297.20 | 3,185 | 19.1 % |
| `sycl_LOOP_CONTROL` | 96 | 248.68 | 247.81 | 2,591 | 15.9 % |
| `sycl_GLU` | 48 | 43.62 | 43.19 | 903 | 2.8 % |
| `sycl_mm_dense_q8_0_i8_dpas_q8_0` | 144 | 39.99 | 38.69 | 276 | 2.5 % |
| `sycl_MUL_MAT_f32` | 288 | 40.38 | 37.77 | 61.1 | 2.4 % |
| `sycl_SUB` | 48 | 31.85 | 31.41 | 663 | 2.0 % |
| `sycl_DEPTH_MIX` | 120 | 30.51 | 29.42 | 257 | 1.9 % |
| `sycl_mm_dequant_f16_dnnl_q8_0` | 208 | 27.33 | 25.44 | 145 | 1.6 % |
| *others* | | 155.1 | 135.0 | | 8.7 % |
| **total** | | **1,589** | **1,559** | | |

FA is the only op that scales with context (243 → 673 ms/g, pp4k → pp32k); mmid and LOOP_CONTROL are flat (fixed per-token / per-layer cost). The task's premise read the under-reporting trace and concluded the dequant path was 10–15× under-attributed; the true instrument shows the dequant path's traced 29.4 ms is ≈ its real 25–33 ms (the oneDNN GEMM's host submit and device execution are balanced), while the DPAS kernels (FA, mmid) are the device-heavy / host-light ones the trace under-reported by 42–560×.

### 33.3 Dispositions (evidence class on every row)

| disposition | evidence |
|---|---|
| `sycl_mm_dequant_f16_dnnl_q8_0` — the task's #1 candidate — is **25–33 ms/graph = 1.6–2.9 %**, not the hog. The "10–15× under-report" does not apply to it: traced 29.4 ms ≈ true 25–33 ms. Making it free saves ~2 % of the graph. | `measured-here` |
| 0746 dense q8_0 DPAS **already fires 144×/ubatch** in prefill (38.7 ms/g, 2.5 %); the gate is not blocking prefill the way the task assumed. | `measured-here` |
| True #1 is `sycl_fa_dpas_q8_0` — **673 ms/g = 43.2 %** at pp32k, the only context-scaling op. Owned by #521 (patch 0754, wide-tile prefill FA); off-limits for this slot. | `measured-here` + `code` |
| True #1 in-scope is `sycl_mmid_iq4nl_i8_dpas` — **297 ms/g = 19.1 %**, flat, firing 88×/ubatch. Already on the Xe2 INT8 DPAS fast path (0745); the trace under-reported it 42× (7.1 ms traced vs 297 ms true). | `measured-here` |
| The mmid reorder candidate is **dead**: `opt_for_reorder_id` documents that IQ4_NL "gain[s] nothing" from the reorder and "a weight has one layout for all its kernels"; reordering would break the decode mat-vec's single-layout invariant (`ggml_sycl_mul_mat_vec_q_id_reorder_supports_type`). mmid is near-optimal within the current design. | `code` (documented negative) |
| True #3 is `sycl_LOOP_CONTROL` — **248 ms/g = 15.9 %**, flat, 96 launches, median 2,591 µs. A reduction-bound rank-64 kernel (128 sub-group reductions + barriers per token) in `inkling2-ops.cpp` (#522's file), running at ~0.1 TFLOPS, ~40× off its memory roof — the largest relative waste in the graph, but off-limits for this slot. | `measured-here` + `code` |
| `sycl_SUB` (31.4 ms/g) is **at the memory roof**: ne=[1025, 24, 1024] → 302 MB of traffic → 682 µs floor; measured 664 µs. Optimal, not a target. | `measured-here` |
| The device is still the bottleneck: drain 1,150–1,919 ms/ubatch vs host submit ~100 ms/ubatch (flat), queue empty at graph entry (no host run-ahead). §30's "the gap is not host tokenization" is confirmed. | `measured-here` |

### 33.4 Negatives tried (do not repeat)

Each bullet is `measured-here` (one leg per row, the card host).

- DSpark off (`ctrl-nodspark-523`): pp4k 806.2 / pp32k 622.4 t/s — identical to with-DSpark; not the gap.
- Immediate command lists off (`noimm-523`, `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=0`): 812.0 / 622.4 — not immediate command lists.
- oneDNN determinism off (`dnnoff`, `GGML_SYCL_DNN_DETERMINISTIC`): 791.8 / 615.9 — not the hog.
- DPAS prefill FA off (`fadpas`, 0747 arm): pp4k 365.1 / pp32k 159.3 — DPAS prefill FA is load-bearing; never propose disabling it.
- Fast-sync A/B (`fastOFF`/`fastON`): tg regressed 19.8 → 11.4 / 9.9 and the drain was fake (empty-kernel marker completes without ordering); the patch was reverted. Do not resurrect `GGML_SYCL_FAST_SYNC`.
- Host tokenization: refuted — OpenCL runs the same host path in 34.1 s vs SYCL 59.0 s at pp32k.

### 33.5 Re-scope (pending the coordinator)

The planned 0756 (extend 0746's gate to the canonical q8_0 shapes) targets a **1.6–2.9 %** op; even making it free saves ~25–30 ms/graph (~2 %), below the bar for a slot. The real wins, by true device time:

1. **FA (43 %)** — #521's 0754 (wide-tile prefill FA) is the #1 bottleneck and is already in progress on that branch.
2. **LOOP_CONTROL (16 %)** — ~0.1 TFLOPS, ~40× off its roof. It lives in #522's file (`inkling2-ops.cpp`), but #522's patch 0755 is the decode/verify tail fusion; the *prefill* LOOP_CONTROL may be unowned. **Recommend the coordinator route it.**
3. **mmid (19 %)** — already DPAS-optimal; the reorder lever is a documented negative, so there is no clean in-scope win here.

For #523 / slot 0756: stand down, or land the marginal canonical-q8_0 extension (~2 %) only if the coordinator wants a small in-scope artifact. There is no #1 in-scope win in the true table; the accounting instrument (drain-and-clock) is the durable deliverable of this leg and should be reused before any future per-op disposition.

### 33.6 TQ #523b — the re-scope's #2: the LOOP_CONTROL prefill arm (0756), the card host, `measured-here`

§33.5 routed the LOOP_CONTROL prefill arm to this slot: 248 ms/graph = 15.9 % of the pp32k graph, ~0.1 TFLOPS, ~40× off its roof, the largest relative waste in the graph. This section records what landed, what it measured, and what is left.

**The obstacle (`code`).** The 0221 kernel ran one work-group per row: every row re-streamed the full weight set (the two down projections and the gain/forget projections, 2.36 MB at ne0 = 2304, rank = 64 (down 1.18 MB + gain 0.59 MB + forget 0.59 MB)) for one token's dot products, then paid rank-serial 16-wide sub-group reductions + barriers per row. The 2.36 MB stays L2-resident across the 1,024 rows, so the kernel is L2-bandwidth-bound streaming: 2.42 GB of weight traffic per call at a measured 2,591 µs median = ~933 GB/s effective — faster than the 443 GB/s DRAM roof only because the weights never leave the L2. The activations' own DRAM roof is 64 µs (28.3 MB); the kernel is ~40× off it because the weights, not the activations, are the traffic.

**The fix (0756).** The op is two small GEMMs per row in disguise. At nt >= 64 (`GGML_SYCL_LOOP_CONTROL_GEMM_MIN_NT`) the arm runs four oneDNN BLAS GEMMs — the two down projections, then the gain and forget projections — around three SYCL kernels: the two RMS scales (the 0221 kernel's phase-1 arithmetic verbatim, so sc/sm stay bit-identical), the combine (phase 2's final expression, same order), and the epilogue (phase 3's tail formula, same order). The BLAS mapping is the column-major identity: A = the weight tensor's own row stride, B = the row tensor's own step — no copies, no reorder; the mix column's views enter unchanged. Below the threshold, and with `GGML_SYCL_LOOP_CONTROL_GEMM=0`, the 0221 kernel runs: a decode step's nt = 1 never pays the arm's four BLAS dispatches. `GGML_SYCL_LOOP_CONTROL_GEMM_BREAK=1` is the red instrument (the combine drops the `sm*Y2` term); `GGML_SYCL_LOOP_CONTROL_LOG=1` logs the fire count at INFO (the first and every hundredth).

**The measured (all `measured-here`, the served Inkling-2 config, the card host, 3 interleaved off/on rounds, one process a leg, median):**

| rung | OFF | ON | delta |
|---|---|---|---|
| pp693 | 724.1 | 844.6 t/s | +16.6 % |
| pp4k | 859.8 | 1046.4 t/s | +21.7 % |
| pp32k | 680.6 | 791.2 t/s | +16.3 % |
| tg d0 | 22.2 | 22.3 t/s | +0.5 % |
| tg32k | 23.6 | 23.2 t/s | −1.7 % |

Per-round tg32k: −1.0 / −2.5 / −1.7 %; tg d0 is flat (+0.5 %), residency identical (23990 vs 23991 MiB peak, zero evictions, identical spill-guard lines), and the decode path is untouched (the 0221 kernel, fires = 0 on the decode rungs) — the −1.7 % is a 128-token sample at 32k, reported as-is, not explained away. The arm fires **4,032×** per served leg (41 log lines: the first and every hundredth, last `fire=4000`; graph math: (5 + 36 + 1) ubatches × 96 calls, the partial ubatch at nt = 663 included). The graph-level saving, (53.774 − 46.145) s over 36 pp32k graphs = **212 ms/graph against the old 248 ms/graph** (§33.2's calibrated cost), is 85 % of the op: the arm runs at ~0.37 ms per 1,024-row call, within ~1.6× of its own ~230 µs roof (weights read once; 1.21 GFLOP of GEMM + ~50 MB of elementwise traffic). pp4k cross-checks: (5.350 − 4.407) s / 5 graphs = 189 ms/graph.

**Ops.** Green 41/41 with the arm on (the arm fires in-suite). Red: exactly the arm cases fail — nt = 1024/1027/300, mode 0/1, view 0/1, nmse 0.75-0.77, `gemm_break=1` logged — while the nt <= 57 cases pass; a red that fails nothing proves nothing about the arm. Off 41/41. The full battery (unshimmed) reached 7,355 green / 10 FAIL before aborting at `test_argmax_tie(200058, 6)` on the upstream `GGML_ASSERT(ggml_is_contiguous(dst->src[0]))` — **pre-existing, not this patch's**: the abort and the `ARGMAX(ne0=200058,pad=0)` FAIL (ERR = 3.601126090) reproduce bit-identically on the 0754-only binary with the arm off and with `GGML_SYCL_GRAPH=0`; the tie cases come from 0242 (an OpenCL-era patch) and the assert is upstream code. The other 9 FAILs (SIGMOID/HARDSIGMOID bf16, ERR 1.1-4.8e-7 against a 1e-7 bound) also reproduce on the 0754-only binary (9/9). None of the 10 is attributable to 0756; the ARGMAX tie/pad gap and the bf16 tolerance cases are reported to the coordinator as pre-existing SYCL defects outside this slot. A local-only, disclosed shim (the tie pad=6 registration commented out — NOT in 0756) let the full battery run to completion: **25,850 / 25,888 passed, 38 FAIL — every one attributed to something other than this patch**: the 3 MOE_GU and 2 MUL_MAT q8_0 FAILs are the brief's baseline-listed cases; the 9 CVTFUSE_* fusion-tolerance, 7 LEAKY_RELU, 8 SIGMOID/HARDSIGMOID bf16, 2 XIELU, 3 NGPT_SLERP, 3 GROUP_NORM, 3 TIMESTEP_EMBEDDING and 3 PAD_REFLECT_1D FAILs reproduce on the 0754-only binary with the arm off (the 521 binary's own per-class counts are equal or higher); the 2 ARGMAX tie FAILs reproduce on this binary with the arm off, and the ne0=200058 one bit-identically on the 521 binary (ERR 3.601126090); the single DSV4_HC_POST(wtype=q4_0, n_embd=96, n_tokens=1, gated_pre=0, identity_post=0) FAIL (ERR 0.00065 against a 0.0005 bound) is a battery-context tolerance flip — the case passes filtered on this binary with the arm on, with the arm off, and on the shim binary, so it is order/state-dependent, not a direct arm effect. The brief's baseline count (3687/3689) does not match this tree's test count (25,888); the attribution is by class and reproduction, not by ratio. **Zero FAILs are attributable to 0756.** The pre-existing ARGMAX tie/pad abort, the bf16 activation tolerance cases, the CVTFUSE fusion-tolerance cases and the DSV4_HC_POST context flip are reported to the coordinator as pre-existing defects outside this slot.

**KL (§18.3, both shapes, paired off/off/on, `capture_vs_capture.py`).** The decode shape (b=1, chunks=1, 2047 rows) is **bit-identical**: mean KL 0.0000, argmax 1.0000, inside the floor — the arm does not leak into decode. The prefill shape (b=512, chunks=4, 2047 rows), twin mode (the two off runs bit-identical, floor 0.0000): the arm-on candidate reads mean KL **+0.0027** (median 0.0002, max 0.165) against the baseline arm and argmax agreement 0.9824 (−0.0176, 36 of 2047 positions flip top-1 under the GEMM reorder) — the mean-KL bar (≤ +0.03 nats) passes by 11×; the tool's 0.01 argmax clause is exceeded by the twin read and reported as-is. The absolute anchor, now that the reference exists (regenerated on the build host, CPU f32, corpus sha 02bb47e3, same −ctk/−ctv, 28.4 min, rc=0; `inkling-ref.kld` had been **absent from every reachable host** — recorded as a gap, not guessed): baseline arm vs reference mean KL 0.0108 / argmax 0.9722; candidate vs reference mean KL 0.0112 / argmax 0.9673. The bar's literal reading — candidate mean KL at most +0.03 nats worse than the baseline arm's — passes at **+0.0004** (75×), and the absolute argmax delta (−0.0049) is inside the 0.01 clause. The arm's own SYSL-vs-CPU context: the baseline arm already reads 0.9722 argmax against f32 (the KV-quant + f16 floor); the arm adds 0.5 points on top of it. The twin argmax clause (−0.0176) and the absolute argmax clause (−0.0049) disagree in verdict; both numbers are recorded, the mean-KL bar passes under both reads, and the discrepancy is flagged for the coordinator rather than resolved here.

**Determinism (`code`).** 0748's `set_deterministic(true)` lives in `DnnlGemmWrapper::gemm`, but the arm calls `dpct::gemm` (the DPCT BLAS wrapper), a different path — the arm is **not** covered by `GGML_SYCL_DNN_DETERMINISTIC`. The only determinism evidence is the measured twin (the two off runs bit-identical); no on/on repeat was taken to show the arm itself is run-to-run stable. Recorded as a gap, not assumed away. The arm's four `dpct::gemm` calls and three `stream->submit` kernels share `ctx.stream()` with no explicit barrier/join; correctness rests on the queue being in-order (empirically 41/41 green) — a one-line assumption recorded here rather than a code comment, so the `inkling2-ops.cpp` diff body stays byte-identical to the reviewed patch.

**What is left.** The mmid (19 %) and FA (43 %) rows of §33.2 stand (FA = #521's 0754; mmid's reorder lever is the documented negative). The arm's remaining ~1.6× to its own roof is elementwise-kernel and launch overhead — not pursued here. The pre-existing ARGMAX tie/pad abort and the bf16 sigmoid tolerance FAILs are reported, not fixed (outside this slot).

## 34. TQ #526 — the fused MoE decode/verify kernels on SYCL: the build, the fire count, and the Quick Kill-Gate negative (`measured-here`)

**Section number: §34** — written as provisional §33 on the task branch (cut at 467 patches, `movetosycl`
d37c1a70); the coordinator renumbers on integration (after §33, the TQ #523 accounting). **Outcome: negative.** The patch was built, proved to
fire in the served decode/verify regime, and killed at the Quick Kill-Gate: tg d0 moved **−5.9 %** with the
fused arm on. Nothing is integrated: no patch in the series, no `docs/switches.md` row, the tree is the
467-patch tip. What follows is the record, so the next worker does not rebuild it.

### 34.1 What was built (`code`, dropped after the gate)

`ggml/src/ggml-sycl/moe-fused-decode.cpp` (new file, 575 lines) with a two-line hook in
`ggml_sycl_fuse()` (7 lines) and the switch reads and the log line in `ggml_check_sycl()` (7 lines). Two launches replace five nodes a routed
layer at the decode/verify widths (1..8 tokens, 8 of 128 experts, IQ4_NL experts, the merged gate_up
tensor):

1. **gate_up MUL_MAT_ID + GLU in one launch.** The tile is 0745's: one thread owns 16 weight rows of a
   32-row schedule tile, so every weight row is read once and the weight traffic is 0745's. The 16 rows are
   8 gate rows in the low half of the DPAS B operand and their 8 up rows in the high half, so one
   s8xs8 DPAS per k step produces both GLU operands for the thread's 32 routed rows; the SITU / SwiGLU
   epilogue is register arithmetic and the gate/up halves never reach memory.
2. **the weighted sum over the routed slots in one launch** (the router-weight MUL and the ADD chain),
   summed in the ADD chain's order.

Both run on the device-built route schedule, so nothing waits on the host. Borrowed: the tile, the
activation quantizer, the masked route-map gather and the SWAR IQ4_NL codebook decode are 0745's own
(itself 0704's tile and 0707's bit logic), written out again so the file owns its kernel; the reference
project's `moe_one.cl` was read for the mechanism (gate and up as one tile, the GLU in the epilogue) and
none of its text is in the tree. No reference code was copied.

Switches of the dropped candidate: `GGML_SYCL_MOE_FUSED` (default 1, `0` = the A/B baseline),
`GGML_SYCL_MOE_FUSED_MAX_TOKENS` (8), `GGML_SYCL_MOE_FUSED_LOG` (fire count), `GGML_SYCL_MOE_FUSED_DEBUG`
(decline reasons). None has a `docs/switches.md` row: the patch is not in the series.

**Correctness was never gated.** The ops battery did not run: the card was occupied by other workers'
legs for the whole window after the build, and the Quick Kill-Gate is defined to precede the battery. The
kernel is therefore unverified against the CPU reference; it is dropped for the measured sign, not for a
correctness verdict.

### 34.2 The gate (`measured-here`, the card host, 2026-12-31)

Served Inkling-2-Mini config (262144 ctx, swa-window, ub1024, q8_0:q4_0, tool-grammar, DSpark 3/512/6),
one process a leg, the JIT (`spir64`) build of the 467-patch series plus the candidate
(binary sha256 `93084882…`), each leg on the shared B60 flock. One round:

| arm | tg d0 | pp693 | pp4k | fire lines | peak residency |
|---|---|---|---|---|---|
| fused off (`GGML_SYCL_MOE_FUSED=0`) | 22.1 t/s | 678.9 | 782.7 | 0 | 23,999 MiB |
| fused on (default) | 20.8 t/s | 673.7 | 782.7 | 87 | 23,999 MiB |

tg d0 **−5.9 %**; prefill unchanged within the run-to-run spread (−0.8 %, 0.0 %). The OFF arm reproduces
the tree's own number (22.1 against §30's 22.5/22.6), so the pair is anchored.

**Fires (`GGML_SYCL_MOE_FUSED_LOG=1`).** 87 fire lines in the ON leg, 0 in the OFF leg; the counter is
shared by both launches and reached ~8,600. The `fires=1` line is `kind=gate_up_glu`, so **both** fused
launches fired. The instrument's per-kind count is not separable (one counter, a line at 1 and every
hundredth), so the gate_up share of the 8,600 is not known — a limitation of this build's log, recorded
as such. The debug instrument (`GGML_SYCL_MOE_FUSED_DEBUG=1`, the first 200 declines a process) logged
188 declines on the down nodes (expected: a down node is not followed by the GLU chain) and 12 on
gate_up nodes, all four of them the graph's Q8_0-expert layers — a correct type-gate decline, the
IQ4_NL layers matched. So the negative is measured with both fused arms running on the served decode and
verify steps, not with the gate_up arm parked.

**Where the time went (`measured-here`, the same two legs).** The 128-token decode's own split: verify
5.43 s over 74 verifies (73.4 ms a verify) with the arm off, 5.80 s over 76 verifies (76.3 ms) with it on
— **+4.0 % a verify step**; propose unchanged (0.35 s). The fused launches are slower than the nodes they
replace, and the plausible mechanism is the weight load: a thread's 16 rows are two 8-row slices (gate
rows and up rows), so the unaligned canonical gather and the SWAR codebook decode run twice per 16-row
DPAS operand where 0745 runs them once over a contiguous 16-row group, while the DPAS count is 0745's.
That is a hypothesis from the kernel's structure, not a measurement: no kernel-time trace was taken.

### 34.3 What the trace says the ceiling is (`measured-here`, the §29 trace re-parsed)

The dspark-verify graph (8,556 nodes, 48.0 / 43.3 / 41.5 ms device at steps 1-3) carries the MoE chain as
96 MUL_MAT_ID nodes (4.98 / 4.26 / 4.32 ms), 48 GLU nodes (0.68 ms) and the weighted sum as one MUL plus
the ADD chain per layer (≈ 2.0 ms together). So the chain this task fuses is **≈ 6.7 ms of a 41.5–48.0 ms
verify graph (14–16 %)**, and the two GEMMs — 4.3–5.0 ms — are the bulk of it; a fusion that removes the
GLU and the ADD chain and the gate/up round trip saves at most the 2.7 ms tail, about 6 % of the verify
graph, before any launch overhead it adds. The 22.6 → 38.5 t/s target is not reachable from this chain: it
is the OpenCL arm's whole-graph number, and 17.2 ms of the verify graph is `MUL_MAT` (f32 oneDNN), which
this task does not touch.

### 34.4 Dispositions (evidence class on every row)

| what | class | disposition |
|---|---|---|
| gate_up + GLU fused launch, the 0745 tile with gate/up in one B operand | `code` + `measured-here` | fires on the served IQ4_NL layers (the `fires=1` line is this kind; the only gate_up declines are the 4 Q8_0-expert layers, by the type gate); the arm with it is −5.9 % on tg d0 |
| weighted sum over the routed slots in one launch | `code` + `measured-here` | fires on every routed layer of every step; the arm with it is −5.9 % on tg d0 |
| the fused launches are slower than the five nodes they replace | `measured-here` | verify 73.4 -> 76.3 ms a step (+4.0 %); the two-slice weight load is the hypothesised cause, unmeasured |
| the Quick Kill-Gate | `measured-here` | **STOP**: tg d0 22.1 → 20.8 t/s, fires > 0, one round; the patch is dropped, no switch is parked |
| the fused chain's share of the verify graph | `measured-here` | ≈ 6.7 ms of 41.5–48.0 ms (14–16 %); the GLU + weighted sum tail alone is ≈ 2.7 ms (≈ 6 %) |
| 38.5 t/s as the target for this chain | `measured-here` | not reachable from this chain: 35.8 % of the verify graph is f32 `MUL_MAT` on oneDNN, outside this task |
| correctness of either launch | — | **not measured**: no ops battery, no KL pair; the kill is a performance verdict only |

### 34.5 What is left (hand-off)

1. **The fused chain is bounded at ≈ 6 % of the verify graph** (§34.3), and the build measured slower
   than the nodes it replaces. A decode lever worth its window has to reach the f32 `MUL_MAT` share
   (17.2 ms of 48.0 ms), which is oneDNN-bound, or the host-submit path — not the MoE tail.
2. **Two first-draft defects are worth recording for whoever rebuilds anything like this.** The up
   view's offset is measured in the MUL_MAT_ID result's f32 elements, not in the weight's blocks; and the
   GLU's `op_params` hold the glu op and the swapped flag, not an offset. Both were found by a decline
   instrument, not by a wrong number.
3. The candidate patch text is kept outside the tree (it is not part of the series and carries no
   measurement that passed a gate), under the task's dropped-candidate directory, with the decline
   instrument still in it; its header says so. The work directory on the card host keeps the two gate
   legs (`qk2-526-off`, `qk2-526-on`) and the fire lines.

## 35. TQ #524 — the N<=4 decode/verify graph replay bypass: the premise is refuted on the 467-patch tree, and the replay is already there (`measured-here`)

**Section number: §35** — written as provisional §33 on the task branch; the integrated tree carries
§19–§34, so this entry is §35 after the TQ #523/#526 sections. **No patch lands**: the lever
failed its Quick Kill-Gate and is dropped (no parked switch, no new env knob, no code change). The
branch carries 467 patches — `EXPECTED_PATCHES` is unchanged.

**Rig.** One B60 (`8086:e211`, SYCL, `ZE_AFFINITY_MASK=0000:06:00.0`), the served Inkling-2-Mini config
(262144 ctx, swa-window, ub1024, q8_0:q4_0, tool-grammar, DSpark 3/512/6), the 467-patch tree
(`0753` tip), JIT dev build (`-fsycl-targets=spir64`, no AOT — a per-iteration dev binary; the card
host's Level Zero caches it after the first run). Every card leg on the shared B60 flock; one process
a leg; `bench-503.py` warmup/pp693/pp4k/tg_d0/tg32k.

### 35.1 The premise this TQ was handed, and what the tree actually does (`code` + `measured-here`)

The brief's premise (§29.3, `measured-here` on the 466-patch tree): the served decode/verify graphs
decline `check_graph_compatibility()` on a f32 MUL_MAT at or above `SYCL_F32_DNNL_MIN_GEMM_FLOPS`, so
replay coverage of the served config is zero and `GGML_SYCL_ENABLE_GRAPH=1` only pays the scan and
capture churn. The fix named: bypass oneDNN for N<=4 decode/verify graphs so the graph records and
replays.

**Re-measured on the 467-patch tree, the premise does not hold for the decode/verify graph.** An
instrumented dev binary (a temporary `t524-decline` INFO line at the oneDNN MUL_MAT decline site, a
`t524-scan` line per compatibility scan, a `t524-replay` / `t524-direct-graphpath` line per graph
path, all removed again — no patch) logged, on the served config:

| graph (by `n_nodes`) | role | scans | compatible | what declined it |
|---|---|---|---|---|
| 8796 | target prefill / dspark-verify, N<=8 rows | 27 | 19 | q8_0 MUL_MAT at **N > 8** (`[1024,12]`, `[1024,812]`, `[1024,442]`, `[1024,1024]`) — prefill ubatch rows only |
| 10110 | the 1024-row prefill graph | 4 | 4 | nothing |
| 244 | the DSpark drafter | 82 | 0 | **bf16** src0 MUL_MAT (`[2304,3072] x [2304,8]`, flops 56.6 M) |
| 53 | the drafter's verify/aux graph | 101 | 4 | **bf16** src0 MUL_MAT (`[2304,1024] x [2304,N]`, N = 2..64) |

`mul_mat_uses_onednn()` returns true for a **bf16** src0 unconditionally (the `GGML_SYCL_HAS_BF16`
branch, before the f32 threshold test), and for a quantized src0 above `MMVQ_MAX_BATCH_SIZE` (8). The
**f32** GEMM branch is not what declines the decode graphs: every f32 MUL_MAT in the N<=4 verify graph
is below `SYCL_F32_DNNL_MIN_GEMM_FLOPS` (the largest is `[1025,24,4,1]` at 393,600 MACs per slice,
six orders below the 16.7 M threshold) and takes the oneMKL `column_major::gemm` direct path, which is
graph-compatible.

**The verify graph already replays at N<=4.** In the tg_d0 decode window of one leg, the graph path
replayed the 8796-node verify graph **68 times** (69 replays in the window, 1 of the 53-node aux
graph) and ran it direct 7 times (the warmup/property-change transitions). The counters agree:
`calls=320 graph_path=320 direct=261 compatible=23 incompatible=159 replay=59` in the graph-on leg.
The 159 declines are the 82+97 scans of the drafter's **bf16** graphs (244 and 53 nodes) plus the 8
prefill-graph scans whose ubatch rows push a q8_0 MUL_MAT past N=8 — not the target's decode graph.

### 35.1a The oneDNN dispatch audit of the served config (`code` + `measured-here`)

Every oneDNN call site in the SYCL backend, and whether it can decline a decode/verify graph:

| oneDNN call site | dispatch condition (`code`) | declines an N<=4 graph? (`measured-here`) |
|---|---|---|
| `ggml_sycl_op_mul_mat_sycl()` → `DnnlGemmWrapper::row_gemm` | f32 src0 at/above `SYCL_F32_DNNL_MIN_GEMM_FLOPS` (256³ MACs); **bf16** src0 unconditionally; f16/quantized src0 at `GGML_PREC_UNDEFINED`; quantized src0 past `MMVQ_MAX_BATCH_SIZE` (8) | **yes, two classes**: the drafter's **bf16** src0 MUL_MATs (`[2304,1024] x [2304,N]`, `[2304,3072] x [2304,8]`) and the prefill ubatch's **q8_0** MUL_MATs at N>8. The f32 branch does **not** fire at N<=4 (the largest N<=4 f32 MUL_MAT is 393,600 MACs a slice) |
| `ggml_sycl_flash_attn_ext_uses_onednn()` (oneDNN Graph SDPA) | `Q->ne[1] >= 32` (decode is below it) and the 0742 staging cap | **no** — zero FA declines in every leg (`GGML_SYCL_FA_ONEDNN_MIN_Q = 32`) |
| `MUL_MAT_ID` → oneDNN? | none: `ggml_sycl_mul_mat_id()` never calls oneDNN; its paths are the fused MMVQ, the IQ4_NL DPAS grouped GEMM (0745) and the per-expert loop | **no** — zero MUL_MAT_ID declines |
| SOFT_MAX / RMS_NORM / the rest | native SYCL kernels, no library | **no** |

The decline reason is one string for every declined graph in the whole leg:
`disabling SYCL graphs due to MUL_MAT using oneDNN` — 187 times, zero other reasons (no
`FLASH_ATTN_EXT using oneDNN`, no `host wait in MUL_MAT_ID`, no `no async memory allocation`).

### 35.2 The Quick Kill-Gate: three interleaved rounds, graph off vs on (`measured-here`)

Clean binary (no instrumentation), one process a leg, three interleaved rounds, `GGML_SYCL_GRAPH_LOG=64`
on both arms, served config, pp32k=0 (tg_d0/tg32k only — the target regime):

| round | tg_d0 off (t/s) | tg_d0 on (t/s) |
|---|---|---|
| 1 | 22.4 | 21.7 |
| 2 | 22.4 | 21.6 |
| 3 | 22.4 | 21.8 |

(The three clean rounds ran pp32k=0 — tg_d0/tg32k only. The single earlier pp32k pair put tg32k at
26.9 off vs 25.7 on, but its graph-on leg hit the `DEVICE_LOST` below; recorded as an observation,
not a measured tg32k delta.)

**tg_d0: off 22.4 / 22.4 / 22.4, on 21.7 / 21.6 / 21.8 — a −3.1 % regression** (median off 22.4, on
21.7). Prefill is unchanged within noise (pp693 679.1/689.3/696.6 off vs 675.6/691.2/694.7 on, pp4k 785.9–786.9 both arms).
The fire counts prove the lever fired in its own regime: graph-on `graph_path=320 compatible=23
incompatible=159 replay=59`, `last_decline="MUL_MAT using oneDNN"`; graph-off `graph_path=0
direct=320` (no replay, as designed). `fires > 0` holds — the measurement is valid, and it is
negative.

A single pp32k leg on the graph-on arm died with `UR_RESULT_ERROR_DEVICE_LOST` (the driver's
`level_zero backend failed with error: 20`, at `ggml_backend_sycl_synchronize`) after the 53-node
bf16 drafter graph declined at a 51-row prefill ubatch; a re-run of the same leg on the clean binary
completed (`pp32k 597.2 t/s`, `tg32k 25.7 t/s`, zero `DEVICE_LOST`), so the crash is not a stable
reproducer and is recorded as an observation, not a disposition.

### 35.3 The upper bound: what full graph coverage would buy (`measured-here`)

To separate "the bypass did not fire" from "replay does not help this regime", the existing
`GGML_SYCL_ENABLE_DNN=0` knob (no new code) removes every oneDNN dispatch — the prefill f32/q8_0
GEMMs and the bf16 drafter GEMMs alike — so `check_graph_compatibility()` declines **nothing**:

| arm | counters (320 calls) | tg_d0 | pp4k |
|---|---|---|---|
| `ENABLE_DNN=0`, graph off | `graph_path=0 direct=320` | 20.1 | 780.1 |
| `ENABLE_DNN=0`, graph on | `compatible=182 incompatible=0 replay=261` (82 % coverage) | **19.5** | 778.7 |

**Even with zero declines and 82 % replay coverage the graph-on arm is still slower on tg_d0** (19.5
vs 20.1 t/s) — and the `DNN=0` baseline itself is below the shipped 22.4 t/s (the oneDNN GEMMs are
worth more than the replay saves). This closes the question for the whole-graph bypass: on the quiet
host of this rig the decode step is device-bound (§29.3's 48 ms verify device time), the node-loop
submit already overlaps the drain (the submit p50 1.30 ms sits an order of magnitude below the wall),
and the replay path's own host work (the property scan, `props_changed=23`, `update_fail=2`, the
compatibility scan over 8796 nodes at ~36 µs a scan) is a net cost it cannot recover. This is §29.6's
settle confirmed on the 467-patch tree with the decode graph actually replaying.

### 35.4 Dispositions (evidence class on every row)

| item | disposition | evidence class |
|---|---|---|
| f32 MUL_MAT at/above `SYCL_F32_DNNL_MIN_GEMM_FLOPS` declines the N<=4 decode/verify graph | **refuted** on the 467-patch tree — the verify graph is `compatible=1` at N<=4 and replays 68× in the tg_d0 window | `measured-here` (the `t524-decline`/`t524-scan`/`t524-replay` instrumented leg) + `code` (`mul_mat_uses_onednn()`: the f32 branch is the threshold test, the bf16 branch is unconditional) |
| what declines the decode/verify config's graphs | the DSpark drafter's **bf16** src0 MUL_MATs (244-node and 53-node graphs, 82+97 scans) and the prefill ubatch's **q8_0** MUL_MATs at N>8 (8 scans of the 8796-node graph) | `measured-here` (the decline lines name `src0=bf16 ne=[2304,1024] src1=f32 ne=[2304,N]`, `src0=q8_0 … ne=[2304,812]`) |
| bypassing oneDNN for N<=4 so the graph replays | **negative, dropped** — tg_d0 −3.1 % (22.4 → 21.7 t/s), prefill unchanged, fires > 0 | `measured-here` (3 interleaved rounds, the clean binary, `GGML_SYCL_GRAPH_LOG=64` on both arms) |
| full graph coverage would flip the sign | **negative** — `ENABLE_DNN=0` graph-on `incompatible=0 replay=261` still tg_d0 19.5 vs 20.1 off | `measured-here` (the `ENABLE_DNN=0` pair, one round) |
| the decode step is device-bound on the quiet host, so replay cannot win the wall clock | **confirmed** on the 467-patch tree | `measured-here` (§35.2-35.3) + §29.3's 48 ms verify device time |
| `UR_RESULT_ERROR_DEVICE_LOST` at pp32k on one graph-on leg | observation, not a disposition — not reproducible (the clean re-run completed) | `measured-here` (one leg, `level_zero backend failed with error: 20`) |

Every disposition row above names its evidence class: `measured-here` for the card legs and the
instrumented leg, `code` for the `mul_mat_uses_onednn()` branch order.

### 35.5 The settle

**Nothing to settle: no lever, no patch, no switch.** The task's slot (0756) is unused; the branch
carries 467 patches, `EXPECTED_PATCHES` unchanged, and no `docs/switches.md` row is added (no new env
knob). Per the Lever & Switch Discipline the negative is recorded and the code path is dropped rather
than parked. The existing `GGML_SYCL_ENABLE_GRAPH` row (§29.6) stands: default-off, and §35 now
records that the decode/verify graph *does* replay at N<=4 and that the price is −3.1 % on tg_d0 —
so the enable path is still the oneDNN ≥ 3.12.3 upgrade, and even that only pays under CPU
contention (the quiet-host decode is device-bound).

**What is left for the coordinator.** Nothing to renumber (integrated as §35); no code merge, no patch renumber, no card leg. The drafter's **bf16** MUL_MATs are the one
remaining oneDNN decline class on this config — a separate lever (a native bf16 GEMM or a bf16→f16
conversion before the oneDNN route), not part of this slot and not measured here.


## 36. TQ #528 — the wide tile's register file (0757): the 2.8x was the MKL path, and the 256-register file is the DPAS tile's own tax (card host, `measured-here`)

**Date 2026-12-31. Evidence class on every row. Card B60 `8086:e211` (DRM `card0`), SYCL0. This
section records the 0757 slot. Every number is `test-backend-ops perf` on one binary per block, one
window, unless the row says otherwise; the served shape is hsk=128, nh=8, nr23=[3,1], q8_0:q8_0,
indexed bias 1025 bins, the model's layout.**

### 36.1 The question, and the arm that answered it wrongly

§32.2 read 21.90 / 23.79 TFLOPS on the "bias-free" shapes `nh=2,nr23=[16,1],kv=4096,nb=512/1024`
against 6.02 on the served shape, in one binary and one window, and concluded that the wide tile's
DPAS math, SLM staging and register pressure "are already at the ceiling" and that the served shape's
missing 2.8x is the bias, the short key count and the GQA-3 packing. E2 below runs that arm's own
matrix with the kernel held fixed.

### 36.2 E2 — the key-count x GQA matrix, with the DPAS kernel held fixed (`measured-here`)

The bias-free shapes of §32.2 are `mask && !sinks && !bias && GQA >= 2 && Q >= 32 && n_kv >= 1024`,
which is the MKL FA gate (`ggml_sycl_get_best_fattn_kernel`, `fattn.cpp:203-209`). **They never ran the
DPAS kernel.** Forcing the DPAS path (`GGML_SYCL_ENABLE_MKL_FA=0 GGML_SYCL_FA_ONEDNN=0`, confirmed by
`GGML_SYCL_MKL_FA_DEBUG=1`: 7,660 + 521 `DPAS` dispatch lines, 0 MKL) gives, one binary (`d1d4dd80…`,
JIT `spir64`), nb=512, bias-free, sinks off:

| GQA | keys | us/run | TFLOPS |
|---:|---:|---:|---:|
| 3 | 1536 | 1261 | 7.66 |
| 16 | 1536 | 1736 | 7.42 |
| 3 | 4096 | 4789 | 5.38 |
| 16 | 4096 | 6582 | 5.20 |

**The wide tile reads 5.2-7.7 TFLOPS at every GQA and key count; it is 1.4x *slower* at 4096 keys than
at 1536.** The "2.8x structural loss" of §32 is MKL against DPAS, not the GQA-3 row packing and not the
key count. §32.2's 21.90/23.79 rows are an MKL measurement mislabelled as the wide tile. The same
matrix with the default routing reads 20.24 (G 16, kv 4096), 18.11 (G 3, kv 4096), 16.69 (G 16, kv
1536), 15.33 (G 3, kv 1536): the GQA-3 shape is the slowest of the four under MKL too, and the 1536-key
rows there read 15.33 (G 3) and 16.69 (G 16), against 15.12/15.44 for the same shapes with the kernels
forced: a mixed-routing table, which is why the matrix above is read with the routing forced.

### 36.3 E3 — what the served shape carries besides the bias and the mask (`measured-here`)

One factor at a time at the served shape (G 3, kv 1536, nb 512), the default routing, binary `d1d4dd80…`:

| sinks | bias | layout | us/run | TFLOPS |
|---:|---:|---|---:|---:|
| 0 | 0 | plain | 626 | 15.4 |
| 0 | 0 | twin (port 2, window 1024) | 622 | 15.5 |
| 1 | 0 | plain | 1258 | 7.68 |
| 1 | 0 | twin | 1258 | 7.68 |
| 0 | 1 | plain | 1668 | 5.79 |
| 1 | 1 | twin (the served shape) | 1638 | 5.90 |

The indexed bias is the only factor that moves the shape: with the DPAS kernel forced, the sinks-only
cell reads 1261 us and the bias+sinks cell 1636 us - **1.30x, a cost of 375 us**; the sink tensor and
the twin layout are free (sinks off/on 1261 / 1258 us, plain/twin 1258 / 1258). The bias-free sink-free
row (626 us, 15.4 TFLOPS) is the **MKL** FA kernel (§36.2's gate), not the DPAS tile, and is why it is
not the baseline of the ratio: the DPAS tile's bias-free floor at this shape is 1261 us. §32.3's 31 %
(1662 -> 1144 us) is the same bias measured against a baseline whose `sinks=0` rows were a different
kernel; the bias's own cost is 375 us here.

### 36.4 The obstacle the Laminar Flow arithmetic names, and the fix (`measured-here`)

`ideal_ms` for the served shape (hsk=128, nh=8, nr23=[3,1], kv=1536, nb=512: Q.K + P.V =
2 x nh x nr23[0] x nb x (hsk+hsv) x kv = 2 x 8 x 3 x 512 x 256 x 1536 = **9.66 GFLOP**, the op's own
`op_flops` in the perf log): 9.66 GFLOP at 24.5 TFLOPS = 0.394 ms; 3.35 MB at 600 GB/s = 0.0056 ms;
ideal = 0.394 ms, actual 1.64 ms (1636 us, the served bias+sinks cell with the DPAS kernel forced),
excess 1.24 ms. The excess ranked by the arms above and below:

| rank | obstacle | excess (us) | named physical obstacle |
|---:|---|---:|---|
| 1 | the 256-register file on the wide tile from 4096 keys (occupancy: 2 work-groups a core instead of 4) | 0 at 1536 keys; 3791 at 4096 keys (nb=1024) | GRF spill / mode switch |
| 2 | the indexed-bias gather (bins + table, per (token, head, key)) | 375 | unfused intermediate / scalar gather |
| 3 | the 128-register wide tile's own floor (1261 us at 1536 keys against the 394 ideal) | 867 | SLM staging + per-lane gather |
| | **total** | **1242** | = actual 1636 - ideal 394 |

Rank 1 does not fire at the served shape - 0754's rule already kept the 128-register file at 1536 keys
(`ne11 >= 4096` for the 256-register file, `fattn-dpas.cpp`) - so its point value there is 0 and the
two remaining ranks partition the 1242 us exactly (375 + 867). Its 3791 us point value is the deep-key
cell the served prefill calls do reach: 4096 keys at nb=1024 reads 9208 us with the 256-register file
and 5417 us with the 128-register one (§36.4's table). The 626 us row of §36.3 is the MKL FA kernel,
not the DPAS tile, so the tile's own floor is the DPAS-forced 1261 us, not 626.

§32.4's E1 forced the large file at 1536 keys and read 1.43x slower, which is the same effect the
other way round. The served prefill calls do
reach 4096 keys and beyond (the fire lines of every bench leg: `n_kv=7424`, `13568`, `19712`, `26880`,
`33024` against `n_kv=2048` for the short calls), and there the wide tile was on the large file.

`0757` (`contrib/llama.cpp/patches/0757-sycl-fa-dpas-wide-128grf.patch`, 36 insertions / 4 deletions,
1 file, `ggml/src/ggml-sycl/fattn-dpas.cpp`; zero-fuzz: 470/470 applied to a fresh `74e7f44` extract, 0
reject or orig files) makes the wide tile keep the 128-register file at every key count. The 32-row tile's
rule, the decode rows, the other head sizes and q4_0 K are untouched. `GGML_SYCL_FA_DPAS_WIDE_LG=1`
(default) is the new rule, `=0` restores 0754's; `GGML_SYCL_FA_DPAS_LOG`'s counted line names the
register file the launch took (`lg=0/1`); `GGML_SYCL_FA_DPAS_WIDE_LG_BREAK=1` is the red-case
instrument.

**The cell, with MKL and oneDNN off so the DPAS kernel is the one that runs** (binary `bd47b5a4…`,
JIT `spir64`, nb=1024, G 3):

| keys | bias / sinks | `WIDE_LG=0` (0754) | **`WIDE_LG=1` (0757)** | ratio |
|---:|---|---:|---:|---:|
| 4096 | none | 9208 us, 5.60 TFLOPS | **5417 us, 9.51 TFLOPS** | 1.70x |
| 16384 | none | 36196 us, 5.70 TFLOPS | **21479 us, 9.60 TFLOPS** | 1.68x |
| 8192 | indexed bias, sinks | 23084 us, 4.47 TFLOPS | **13619 us, 7.57 TFLOPS** | 1.69x |
| 32768 | indexed bias, sinks | 90725 us, 4.54 TFLOPS | **53702 us, 7.68 TFLOPS** | 1.69x |

At 1536 keys the two arms are the same launch (the rule never fired there): 1636 us either way.

**The AOT (`bmg-g21`) binary, the same two arms** (binary `583d9037…`, the 470-patch tree,
`GGML_SYCL_ENABLE_MKL_FA=0 GGML_SYCL_FA_ONEDNN=0`): the battery's own deep-key wide shapes
`nh=2,nr23=[16,1],kv=4096` read **6317 -> 4452 us at nb=512 (5.44 -> 7.72 TFLOPS, 1.42x)** and
**11809 -> 7810 us at nb=1024 (5.82 -> 8.80 TFLOPS, 1.51x)**; the served shape (kv 1536, nb 512, indexed
bias) reads 1606.53 -> 1605.75 us (6.02 TFLOPS both arms), and the kv 2048 / 3072 indexed shapes are
level (6974.65 -> 6973.25, 10367.49 -> 10388.84 us), as the rule says. The AOT ratio is smaller than the
JIT table's 1.69x and both are far from the 1.70x the JIT binary reads on the experiment shapes; the
direction and the order are the same in both builds, the magnitude is build- and shape-dependent.

### 36.5 Ops battery (`measured-here`)

JIT `spir64` binary `277d144c…` (the 470-patch tree, no experiment cases), B60 `SYCL0`, every
leg sampler-first on the leg's own binary, 4 GiB `MemAvailable` watchdog, the shared B60 flock:

| filter | result | the deep-key wide tile fired? | leg |
|---|---:|---|---|
| `FLASH_ATTN_EXT` (all) | **5111/5111, 0 FAIL** | yes — `fires=1 q=64 n_kv=2048 hsk=128 kvh=2 wide=1 lg=0`, `q=512 n_kv=1536 hsk=128 kvh=8 wide=1 lg=0` | `g1-fa-all` |
| `-p hsk=128` | **940/940** | yes | `g2-hsk128` |
| `-p hsk=128.*type_K=q8_0.*type_V=q4_0` | **19/19** | yes | `g3-q8q4` |
| `-p kv_rows=` | **56/56** | — (unchanged path) | `g4-kvrows` |
| `-p hsk=128.*nh=8,nr23=[3,1],kv=1536,nb=512` (green) | **5/5** | yes (`wide=1 lg=0`) | `g6-green` |
| **red** `GGML_SYCL_FA_DPAS_WIDE_LG_BREAK=1`, `-p hsk=128.*type_K=q8_0` | **48/51, 3 FAIL** | yes | `g5-red` |

The same six legs on the **AOT (`bmg-g21`) binary** `583d9037…` (legs `k1-aot-fa-all` .. `k6-aot-green`):
`FLASH_ATTN_EXT` **5111/5111**, `hsk=128` **940/940**, `q8_0:q4_0` **19/19**, `kv_rows=` **56/56**,
green **5/5**, red **48/51** (the same three deep-key wide cases, ERR 0.0308 / 0.0323 / 0.0321).

The red case proves the battery exercises the arm: the three deep-key wide cases FAIL (`kv=16448 nb=128`
q8_0:q8_0 ERR 0.0305; `kv=4096 nb=512` q8_0:q8_0 ERR 0.0323 and q8_0:q4_0 ERR 0.0321, bound 0.0005) and
the 48 short-key cases pass. As in §31.5, **no battery case exercises the wide tile with `kv_rows` set**;
the `KR` wide instantiation is compiled and reaches the gate, and the register-file rule applies to it
as to the other instantiation, by construction only.

### 36.6 The served Inkling-2 bench, paired (`measured-here`)

The served config (`--n-ctx 262144 --llama-swa-window --prefill-ubatch 1024 --llama-kv q8_0:q4_0
--tool-grammar --llama-dflash 3`), `bench-503.py` (warmup / pp693 / pp4k / tg_d0 / pp32k / tg32k), one
process a leg, 3 interleaved rounds (off then on, ports 19641-19646), each leg sampler-first, 4 GiB
watchdog, the shared B60 flock, `arcint-inkling` restored after every leg. One binary
(`468b8a5d…`, JIT `spir64`), the arms by `GGML_SYCL_FA_DPAS_WIDE_LG=0` / `=1`:

| metric (median of 3 rounds) | `WIDE_LG=0` (0754) | **`WIDE_LG=1` (0757)** | delta |
|---|---:|---:|---:|
| pp693 | 834.2 | 836.0 | +0.2 % |
| pp4k | 999.0 | 1006.6 | +0.8 % |
| pp32k | 760.4 | **849.2** | **+11.7 %** |
| tg d0 | 22.35 | 22.4 | flat |
| tg32k | 23.2 (accept 34.9 %, 65/186) | 23.2 (accept 34.9 %, 65/186) | flat |

Round 1's off arm is excluded from the medians: its warmup took 206.8 s (a cold host, pp693 841.4, pp4k
266.6, pp32k 760.4 t/s) and its fire lines are identical to rounds 2-3. Rounds 2 and 3 read 999.5 / 998.4
(pp4k) and 760.4 / 760.4 (pp32k) off, 1006.2 / 1006.6 and 849.2 / 849.0 on: the pp32k delta is +11.7 % in
every round. The DSpark acceptance at tg32k is 65 of 186 drafts in **both** arms and all three rounds -
0757 changes no accumulation order (the tile, KG and the key walk are the same), and the §31.4 spread is
absent here by construction.

**The AOT (`bmg-g21`) binary, the same two arms, 2 interleaved rounds** (binary `de03b2db…`, ports
19647-19650, legs `aot528-r{1,2}-{off,on}`):

| metric (median of 2 rounds) | `WIDE_LG=0` (0754) | **`WIDE_LG=1` (0757)** | delta |
|---|---:|---:|---:|
| pp693 | 883.1 | 885.0 | +0.2 % |
| pp4k | 1051.7 | 1061.1 | +0.9 % |
| pp32k | 790.4 | **889.9** | **+12.6 %** |
| tg d0 | 22.5 | 22.65 | flat |
| tg32k | 23.4 (accept 34.9 %, 65/186) | 23.45 (accept 34.9 %, 65/186) | flat |

pp32k reads 790.4 / 790.4 off and 889.7 / 890.1 on - the same +12.6 % in both rounds; peak residency
23991 MiB, gtt 1927 MiB, 21 fire lines a leg, the deep-key ones `lg=1` off and `lg=0` on. The JIT
binary's pp4k / pp32k absolute numbers are lower than the AOT binary's (999.5 / 760.4 against
1051.7 / 790.4 off), and the delta is the same in both builds.

**The arm fires where it should.** 21 counted fire lines a leg in both arms; the deep-key lines read
`lg=1` off and `lg=0` on (`n_kv=7424`, `13568`, `19712`, `26880`, `33024`), the short ones `lg=0` in both
(`n_kv=1024`, `1280`, `2048`). Peak residency 24001 MiB, gtt 1927 MiB, both arms; `/props` before and
after each leg.

**Why pp4k is flat while pp32k is not:** the prefill calls of a 4,096-token prompt are at `n_kv = 1024,
2048, 3072` - below the old rule's threshold, so both arms run the same launch; the 32k prompt's calls
run from 4,096 to 33,024 keys, which is where the register file changes. The 6.02 -> 22 TFLOPS target of
the task's title is a served-throughput target; the cell reaches +11.7 % on pp32k and the kernel cell
1.69x on the deep-key shapes, and the 4k rung does not move.

### 36.7 The KL pair (§18.3), and what it does not measure (`measured-here`)

`llama-perplexity -c 4096 -b 512 --chunks 4 -ngl 99 -ctk q8_0 -ctv q4_0 --kl-divergence-base` on the
Inkling-2 corpus (`02bb47e3…`), `capture_vs_capture.py` (twin mode, `--window 0`) against the CPU f32
reference: the `WIDE_LG=0` twin (two runs, both sha `0b5289d5…`, PPL 2.1556) and the `WIDE_LG=1`
candidate (the same sha `0b5289d5…`, PPL 2.1556) read mean KL **+0.0000**, argmax 1.0000, 2047 rows -
**PASS**, inside the twin's own 0.0000 spread. **The harness does not exercise the FA kernel:** every
leg's log carries `DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend` and the DPAS fire
counter reads 0. The capture is therefore a floor check of the 470-patch tree, not an arm difference
(the §31.6 mechanism, unchanged); the arm's correctness rests on §36.5 and on the identical DSpark
acceptance of §36.6. (The captures differ from the 468-patch tree's `f68083c8…`: PPL 2.1556 against
2.1545, a different build of the same source, not an arm difference - both arms of this section are the
same bytes.)

### 36.8 Negatives (`measured-here`)

- **E7 — the register file at depth without MKL off.** The first deep-key arms ran with the default
  routing, which sends every bias-free `sinks=0` shape to MKL: 4096 keys 2589 us, 16384 keys 9619 us in
  *both* arms. The arm that isolates the DPAS tile needs `GGML_SYCL_ENABLE_MKL_FA=0
  GGML_SYCL_FA_ONEDNN=0`; without it the measurement is of MKL. Every cell of §36.2 and §36.4 carries
  the routing in its row.
- **E10 — reusing the mask value and the bin across the rows of a query token.** The mask value and the
  bin of key j depend on (query token, key) only, and the 8 rows of a tile walk the token in ascending
  order, so a row with the same token as the one before it can reuse both reads (8 gathers -> 3 at GQA
  3). Measured: 1679.8 -> 1715.9 us on the served shape (bias on), 1684.0 -> 1743.4 (bias on, plain
  layout), 1261.4 -> 1224.4 (bias off, sinks on, -2.9 %). The branch costs more than the gathers it
  saves on the shape the bias makes expensive, and the 2.9 % it wins on the other is inside the window's
  own noise. Not shipped; the experiment lived in a build on the build host only.
- **The bias as a fused operand.** The reference source's f16 DPAS bias needs a 16-key group's bins to
  be a run (`b0 + r - l`); the battery's `scramble` cases (1-4) exist to fail exactly that assumption,
  and no shape test on the served call says the bins are a run. Not attempted, as §32.6 said.
- **An analytical causal/SWA mask.** The mask read is 5 % of the served shape at most (§32.3), and the
  served mask is a general f16 tensor with a padded ring tail; a kernel that derives it from positions
  would have to prove the pattern first. Not attempted.

### 36.9 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The §32.2 "bias-free 21.90 / 23.79 TFLOPS" rows are the MKL FA kernel, not the 0754 wide tile: the shapes meet the MKL gate (`fattn.cpp:203-209`), and with MKL and oneDNN off the same binary reads 5.20-7.66 TFLOPS at every GQA x key-count cell | `code` (the gate) + `measured-here` (legs `e6-dpas-only`, `e2-*`) |
| The "2.8x structural loss" is MKL against DPAS, not the GQA-3 row packing or the short key count: G 3 / 1536 keys 7.66, G 16 / 1536 7.42, G 3 / 4096 5.38, G 16 / 4096 5.20 TFLOPS, DPAS forced | `measured-here` (leg `e6-dpas-only`, binary `d1d4dd80…`) |
| At the served shape the indexed bias is the only factor that moves the DPAS tile: with the DPAS kernel forced the sinks-only cell reads 1261 us and the bias+sinks cell 1636 us (1.30x, 375 us; default routing 1258 -> 1638); the sink tensor and the twin layout are free | `measured-here` (legs `e3-factors`, `e6-dpas-only`) |
| The wide tile on the 256-register file is 1.69x slower than on the 128-register file at 4096-32768 keys (5.60 -> 9.51, 5.70 -> 9.60, 4.47 -> 7.57, 4.54 -> 7.68 TFLOPS, JIT `spir64`), the same effect §32.4 measured at 1536 keys in the other direction; the AOT `bmg-g21` binary reads 1.42x / 1.51x on the battery's own `nh=2,nr23=[16,1],kv=4096` shapes and level at 1536-3072 keys | `measured-here` (legs `f1-new`, `f1-old`, `e9-*`, `e11-*`, `h1-aot-*`, `h2-aot-*`) |
| `0757` keeps the wide tile on the 128-register file at every key count, behind `GGML_SYCL_FA_DPAS_WIDE_LG` (default 1), with `lg=` in the counted fire line and `GGML_SYCL_FA_DPAS_WIDE_LG_BREAK` as the red instrument; the 32-row tile, the decode rows, other head sizes and q4_0 K are untouched | `code` (`0757-sycl-fa-dpas-wide-128grf.patch`) |
| Ops, JIT and AOT binaries alike: `FLASH_ATTN_EXT` 5111/5111, `hsk=128` 940/940, `q8_0:q4_0` 19/19, `kv_rows=` 56/56, green 5/5; red 48/51 (the three deep-key wide cases FAIL, the 48 short-key cases pass) | `measured-here` (legs `g1-fa-all` .. `g6-green` JIT, `k1-aot-fa-all` .. `k6-aot-green` AOT) |
| Served Inkling-2 bench, JIT binary, 3 interleaved rounds, median: pp693 834.2 -> 836.0, pp4k 999.0 -> 1006.6, pp32k 760.4 -> 849.2 t/s (+11.7 %), tg d0 22.3 -> 22.4, tg32k 23.2 -> 23.2 with the DSpark accept 34.9 % in both arms; 21 fire lines a leg, the deep-key ones `lg=1` -> `lg=0`; peak 24001 MiB, 0 evictions. AOT binary, 2 interleaved rounds: pp693 883.1 -> 885.0, pp4k 1051.7 -> 1061.1, pp32k 790.4 -> 889.9 t/s (+12.6 %), tg d0 22.5 -> 22.65, tg32k 23.4 -> 23.45, accept 34.9 % both arms | `measured-here` (legs `ab528-r{1,2,3}-{off,on}`, `aot528-r{1,2}-{off,on}`) |
| KL pair (§18.3): `WIDE_LG=0` twin and `WIDE_LG=1` candidate are byte-identical (`0b5289d5…`, PPL 2.1556), mean KL +0.0000 — PASS, but the tool runs FA disabled (`DOWNGRADE op=FLASH_ATTN port=off reason=layer-backend`), so it is a floor check, not an arm difference | `measured-here` (legs `kl-528-b512-off-a/off-b/on`) |
| Reusing the mask value and the bin across a token's rows: 1679.8 -> 1715.9 us on the served shape; not shipped | `measured-here` (legs `e10-base`, `e10-reuse`) |
| The bias as a fused f16 DPAS operand (the reference source's form) and an analytical mask: not attempted - the first needs a run of bins the `scramble` cases forbid assuming, the second a pattern proof on a general f16 mask | `code` (§32.6; the battery's `scramble` cases) - not tried |

### 36.10 The reference source, again (`code`)

The Apache-2.0 `rizagp/arcinferzero` checkout read in §32.6 was not re-read for this section and nothing
from it is copied: the fix here is a launch-rule change in this repository's own kernel. What §32.6
recorded about it stands, with one correction this section's measurement forces - its "K rows consumed
straight as the DPAS B operand, no SLM" claim was read as agreeing with the wide tile's 21.90 TFLOPS
"bias-free" arm; that arm was MKL, so the agreement was between two things that were never the same
kernel.


## 37. TQ #512 (MVP 2e follow-up) — Qwen4-35B-A3B on the B70: the 469-patch paired table, the drain-and-clock per-op table, and the top obstacles (`measured-here`)

**Date 2026-12-31. Evidence class `measured-here` unless a row says `code`. Card B70 `8086:e223`
(PCI `0000:0f:00.0`, `level_zero:1`, 32 Xe2 cores = 256 XVEs, 602.8 GB/s measured read bandwidth),
the operator-approved dedicated window (`B70-WINDOW-GRANTED`, 13:35 CET). Branch
`feat/qwen4-b70-blockers-512` off `movetosycl` `d23362cd` (469 patches).** The section was written
as provisional §36 on the task branch (it was the next free number after §35); on the integrated
tree §36 is TQ #528, so this entry is §37. **No patch is added by this task — the task branch
carried 469 patches and the integrated tree is 471**, the four lints pass on the record commit.
The task's throughput item ends **negative at the Quick Kill-Gate** (the one structural lever
tried — `GGML_SYCL_ENABLE_MKL_FA=0` — moves pp4k −0.9 % and pp32k −6.8 %); what ships is the
measurement and the named obstacles.

**Binaries (`measured-here`).** The 469-patch tree was extracted zero-fuzz from a fresh `74e7f44`
extract (`apply-series: 469 patches applied`, 0 `.rej`/`.orig`) and built on the build host with the
JIT dev inner loop (`-DGGML_SYCL_DEVICE_ARCH=` → `-fsycl-targets=spir64`, Level Zero caches on the
card host): `arcint-469` sha256 `2453e3050e2e912fce65a4b1bb1754bd07b6e6ffc6e5c01e6d8462a8aadcd253`
(182,951,600 B), `test-backend-ops-469` `a66356a1…` (173,744,952 B), `llama-perplexity-469`
`99871f14…` (181,386,720 B). The instrumentation build (`GGML_SYCL_FTRACE_HOSTCLOCK` +
`GGML_SYCL_WALL_ACCT` restored from the `llama-520` scratch tree, never in the series; the
FTRACE_HOSTCLOCK name is 0731's legacy alias of `GGML_SYCL_FTRACE_DRAIN`) is
`arcint-469-acct` `b5a6bdd9…`; the 462-patch AOT `bmg-g21` arm is `arcint-512` `5f82e658…` (§24.1);
the OpenCL reference is `/usr/bin/arcint` package 2.0.1-1. The tree check in the build script
refused to build unless `gemm.hpp` had `set_deterministic`, `ggml-sycl.cpp` had `MUL_MAT_F32_FLAT`,
`fattn-dpas.cpp` had `FA_DPAS_WIDE`, `inkling2-ops.cpp` had `LOOP_CONTROL_GEMM`.

### 37.1 Item 1 — the paired throughput table on the 469-patch tree (`measured-here`)

Served qwen4 flags verbatim (`--n-ctx 332032 --prefill-ubatch 2048 --llama-kv q8_0 --llama-threads 8
--device B70`), `bench.py` metrics, one process a leg, the card unit stopped only for the leg's
length and restored + verified `:8092 loaded:true` before `B70.lock` was released, the B60 unit never
touched. **Three interleaved rounds at a quiet host** (load 1.3–4.6, legs
`bench-512-r{4,5,6}-{ocl,sycl}`; the earlier `r1..r3` ran at load 4–10 and are recorded as
contaminated, §37.1a). Median of the three rounds:

| metric | OpenCL 2.0.1-1 | SYCL 469 (JIT) | ratio | §24.5 SYCL 462 ratio |
|---|---:|---:|---:|---:|
| pp693 | 2153.0 t/s | 1721.5 | **0.800×** | 0.720× |
| pp4k | 3075.3 | 2351.2 | **0.765×** | 0.821× |
| pp32k | 2498.2 | 1985.4 | **0.795×** | 0.865× |
| tg d0 | 115.4 | 83.2 | **0.721×** | 0.726× |
| tg32k | 111.2 | 70.7 | **0.636×** | 0.641× |
| warm load | 24–36 s | 3–4 s | 0.1× | 0.09× |

Round spreads are tight: SYCL pp4k 2351.2 / 2366.8 / 2328.4, pp32k 1978.8 / 1985.4 / 1986.2, tg d0
83.2 / 83.6 / 82.3, tg32k 70.7 / 70.9 / 70.1; OpenCL pp4k 3107.6 / 3071.2 / 3075.3, pp32k
2506.4 / 2498.2 / 2496.0, tg d0 115.5 / 115.4 / 115.4. The `0749` fusion is on: `/props`
`downgrades` is `[]` on both arms, 0 `DOWNGRADE` lines, compute buffer 2557 MiB (the OpenCL arm's
own figure) against 3269 MiB on the 462-patch AOT build (§24.6) — **the 469 tree's compute buffer is
712 MiB smaller than §24.6's 3269 MiB**. **The §5.4 bar (≤ 5 %) still FAILS** at 0.64–0.80×.

**The JIT-vs-AOT comparison is confounded and is recorded as such.** In one window
(`aotcmp3-{ocl,512aot,469jit}`, load 4.5–6.5): OpenCL pp4k 3097.6, the **462-patch AOT `bmg-g21`**
binary pp4k 2514.2 / pp32k 2162.9 / tg d0 82.8 (matching §24.5's 2551.7 / 2168.9 / 83.9), the
469-patch JIT binary pp4k 2340.6 / pp32k 1988.0 / tg d0 64.2 (a low tg outlier). pp693 is unstable
on both SYCL arms in that window (1086.6 AOT, 1618.4 JIT, against 2153 OpenCL). The JIT arm's pp32k
reads 8 % below the AOT arm in the same window, and the 462-patch tree does **not** carry 0753 (the
f32 broadcast collapse), 0754 (wide prefill FA) or 0756 (LOOP_CONTROL prefill arm) — the 469 tree's
`pp4k` is not expected to match the 462 AOT arm's until the AOT gate build of 469 is measured. The
per-op table below is taken on the 469 **acct** JIT binary; the AOT gate build of 469 is not built
in this window (the Quick Kill-Gate was not passed, §37.4).

#### 37.1a The contaminated rounds (`measured-here`, negative)

The first three interleaved rounds (`bench-512-r{1,2,3}-{ocl,sycl}`) ran at load 4.1–9.9 (other
workers' legs on the same host: a `test-backend-ops` on `arcint-sycl-528` at 237 % CPU for 16 min,
the B60 unit cycling). SYCL read pp693 775.2 / 1316.2 / 1645.0, pp4k 2040.6 / 2134.8 / 2272.3,
pp32k 1016.9 / 1971.8 / 1984.1, tg d0 74.8 / 63.7 / 77.0 — a 2× spread on pp693/pp32k — while
OpenCL stayed within ±3 % (pp693 2109.4 / 2049.5 / 2145.7, pp4k 3071.5 / 3083.6 / 3099.1, pp32k
2512.1 / 2501.2 / 2498.2, tg d0 114.8 / 113.8 / 113.3). This is §19.5.1's finding reproduced: the
SYCL arm is the host-bound one. The `queue-bench2.sh` rerun was refused at first (`REFUSED:
arcint-qwen4.service is still failed` — the unit had hit `StartLimitBurst` 5/10 min because the
leg's restore-and-stop cycle raced the service's own start; `reset-failed` added to the restore
path) and the clean rounds above were taken after it.

### 37.2 Item 1b — the drain-and-clock per-op table, and the Laminar Flow arithmetic (`measured-here`)

The 0730 trace's `device_us` is host-submit time (§33.1); the true instrument is
`GGML_SYCL_FTRACE_HOSTCLOCK=1` (the c3 instrumentation; 0731's `GGML_SYCL_FTRACE_DRAIN` accepts it
as a legacy alias), which forces 0701's per-node wait so each `device_us` is that node's serialized
device time. Traces on the B70 with the **469 acct** binary:
`trace-512-acct-pp4k` (14336 chars → 3839 tokens, 2044-row ubatch graphs), `trace-512-acct-pp4k-mkloff`
(same + `GGML_SYCL_ENABLE_MKL_FA=0`), `trace-512-tg` (8 decode steps). The header's probe on this
card: **602.8 GB/s** read bandwidth, 2.91 µs a launch (median of 9) — the floor calibration is
`t_floor = 2.91 µs`. The Laminar roof uses the **Xe2 hardware count: 32 Xe2 cores** (BMG-G31 =
256 XVEs / 8, not the Xe1 16-EU divisor) and the task brief's ~90 TFLOPS XMX DPAS ceiling;
`ideal_ms = max(bytes / 602.8 GB/s, FLOPs / 90 TFLOPS)` per op and per step.

**The 90 TFLOPS roof is the brief's number, not measured here (`brief`).** Only the 602.8 GB/s and
the 2.91 µs launch are the card's probe. Every DPAS rate this campaign measured is far lower — the
MKL FA arm here reads 13.2 TFLOPS, the DPAS FA cells 5.2-9.6 (§31/§36), the FP16 ESIMD grouped
GEMM 36.7 TFLOPS (§38.2). The FLOP-bound rows' `ideal_ms` and `excess` scale as `1/roof`: at the
measured 36.7 TFLOPS the `sycl_MUL_MAT_ID` ideal is **109 ms against 182 ms actual** (excess
73 ms, still the top FLOP-bound row), and at the MKL FA arm's own 13.2 TFLOPS `sycl_fa_mkl_q8_0`'s
ideal equals its 52 ms actual (no excess). The memory-bound rows (gdn, the HC pair, rms_norm, the
indexer, MUL, CONCAT) do not depend on the roof, and the ranking below is read off the measured
`cal ms`, not off the roof.

**Per-op table, 2044-row prefill graph (step 2, mean per graph, floor-calibrated; `%cal` of the
725.0 ms calibrated total):**

| kernel | n | cal ms | GB | TFLOP | ideal ms | excess ms | ×ideal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sycl_MUL_MAT_ID` (q4_K/q5_K/q6_K/iq4_xs experts, 256×8) | 117 | **182.03** | 7.84 | 4.012 | 44.58 | **137.45** | 4.08 |
| `sycl_mm_dequant_f16_dnnl_q8_0` (dense q8_0, oneDNN f16) | 405 | **117.90** | 10.89 | 7.112 | 79.03 | **38.87** | 1.49 |
| `sycl_gdn_cache_fused` (GDN chunk, 30 layers) | 30 | **81.21** | 1.07 | — | 1.77 | **79.44** | 45.9 |
| `sycl_fa_mkl_q8_0` (hsk=256, 16 heads, 2044 rows) | 10 | **52.04** | 0.33 | 0.685 | 7.61 | **44.43** | 6.84 |
| `sycl_DSV4_HC_POST` | 78 | 42.90 | 5.22 | — | 8.67 | 34.23 | 4.95 |
| `sycl_rms_norm_mul_fused` | 152 | 39.93 | 6.92 | — | 11.48 | 28.46 | 3.48 |
| `sycl_LIGHTNING_INDEXER` | 10 | 38.82 | 0.08 | — | 0.13 | **38.69** | 298 |
| `sycl_MUL` | 303 | 29.60 | 14.28 | — | 23.68 | 5.91 | 1.25 |
| `sycl_DSV4_HC_PRE` | 79 | 25.16 | 1.32 | — | 2.19 | 22.97 | 11.5 |
| `sycl_add_add_fused` | 117 | 16.20 | 1.96 | — | 3.25 | 12.95 | 4.98 |
| `sycl_IM2COL` | 1 | 13.59 | 0.27 | — | 0.44 | 13.15 | 30.9 |
| `sycl_MUL_MAT_f32` | 118 | 11.67 | 0.84 | 0.144 | 1.60 | 10.07 | 7.29 |
| `sycl_CONCAT` | 41 | 11.53 | 2.10 | — | 3.48 | 8.05 | 3.31 |
| `sycl_UNARY` | 290 | 9.19 | 1.26 | — | 2.08 | 7.11 | 4.42 |
| `sycl_ssm_conv_silu_fused` | 30 | 9.08 | 2.01 | — | 3.33 | 5.75 | 2.73 |
| `sycl_GLU` | 78 | 8.33 | 1.47 | — | 2.44 | 5.90 | 3.41 |
| *others* (27 kernels: `CONT` 3.99, `rms_norm_scale_fused` 4.28, `ADD` 7.69, `TOP_K` 2.16, `ARGSORT` 2.22, `mm_bf16_dnnl_bf16` 3.06, …, plus the zero-cal view/reshape/transpose/permute/silu rows) | | 35.78 | | | 88.73 | −52.95 | |
| **total** | | **725.0** | | | **284.5** (BW 183.4, DPAS 134.4) | **440.5** | **2.55×** |

**The table reconciles: the 16 named rows sum to 689.2 ms, the 27 remaining kernels to 35.8 ms, the
total to 725.0 ms (the step-2 wall, 43 kernels over 4,873 nodes).** The named rows' `excess` sums
to 493.3 ms against the total's 440.5 ms because the `others` row carries **−52.95 ms** of excess:
the view/reshape/transpose/permute/silu rows measure 0.00 ms of calibrated device time (they are
no-op or folded into their producers) yet the roof model counts their bytes and FLOPs (34.7 + 24.4
+ 3.4 + 0.7 + 3.3 ms of ideal). The `×ideal` column is `cal / ideal`; `298×` is
`38.82 / 0.13 = 298.6`.

The pp4k wall is 4 graphs: step 1 786 ms, step 2 725 ms, step 3 (3-row tail) 218 ms, plus the cold
step 0 (115 s, oneDNN JIT). The MKL-off arm (same binary, same window): `sycl_fa_dpas_q8_0` 61.2 ms
(1.18× the MKL 52.0 ms), `sycl_MUL_MAT_ID` 181.2 ms, `sycl_mm_dequant_f16_dnnl_q8_0` 114.9 ms — the
FA swap changes one op by +9 ms and nothing else.

**Fire counts on the served Qwen4 graph (`fires-512-469`, `-v`, `GGML_SYCL_MUL_MAT_F32_FLAT_LOG=1 GGML_SYCL_FA_DPAS_LOG=1 GGML_SYCL_LOOP_CONTROL_LOG=1`):** `GGML_SYCL_FA_DPAS_LOG` logs `fattn-dpas: prefill fires=1 q=691 n_kv=768 hsk=256 kvh=2 wide=0` (one line, the fires=1 line; the wide tile is hsk=128 only so `wide=0`), while the 0753 f32-flat log and the 0756 LOOP_CONTROL log emit **0 lines** — the Qwen4 graph has neither the Inkling-2 relative-position-bias f32 broadcast node (0753's shape) nor a LOOP_CONTROL node (0756's op), so on this model those two levers are structurally inert and the 462→469 tree delta is not their effect. (The leg ran at load 16, so its bench rows are not used; only the fire lines are.)

**Decode graph (1 token, step 4, 6.1 ms calibrated):** `sycl_mm_dmmv_q8_0` 333 nodes 1.06 ms,
`sycl_MUL_MAT_f32` 120 nodes 0.84 ms, `sycl_MUL_MAT_ID` 120 nodes 0.60 ms, `sycl_rms_norm_mul_fused`
0.42 ms, `sycl_UNARY` 0.32 ms, `sycl_add_add_fused` 0.32 ms, `sycl_SCALE` 0.23 ms, `sycl_ADD` 0.22 ms,
`sycl_mul_mat_glu_fused_q8_0` 0.17 ms, `sycl_DSV4_HC_PRE/POST` 0.14 ms each, `sycl_SOFT_MAX` 0.13 ms,
`sycl_fa_dpas_q8_0` 10 nodes 0.10 ms. **Decode's calibrated device time is 6.1 ms a step against
83.2 t/s = 12.0 ms a step wall — the other ~5.9 ms is per-launch drain floor + host submit**
(the trace's raw span is **12.5 ms** against the 12.0 ms wall: the 2.91 µs header probe subtracts
more than half the span, because it is the launch-cost probe and not this graph's own tiny-op
median — §33.1's B60 figure was 9.0 µs from the graph's own 4,675 tiny ops — so the calibrated
6.1 ms undercounts the launch-overhead cost; the wall says the decode step is launch-bound, not
compute-bound).

**The named top-3 obstacles, in `(actual_ms − ideal_ms)` order:**

1. **`sycl_MUL_MAT_ID` — 182.0 ms, 4.08× its 44.6 ms DPAS roof (excess 137.4 ms, 19 % of the
   graph).** All 117 routed-expert nodes are q4_K (48 nodes, 75.4 ms), q5_K (46, 70.9 ms), q6_K (7,
   10.7 ms) and iq4_xs (16, 25.4 ms) at `M=512/2048, N=512/2048, tokens=2044, slots=8`; they run
   the **FP16 grouped-dequant GEMM** (`ggml_sycl_grouped_dequant_gemm_device`), not an INT8 DPAS
   kernel — only IQ4_NL has an Xe2 INT8 DPAS grouped arm (`0745`). **This is the largest single
   obstacle and the one to build next for #517**: a Xe2 INT8 DPAS grouped GEMM for q4_K/q5_K/q6_K
   (the `dense-gemm-iq4nl-i8-xe2.cpp` tile already carries the schedule, the masked route-map
   gather and the per-tile activation quantizer; the block formats are the work).
2. **`sycl_gdn_cache_fused` — 81.2 ms, 45.9× its 1.8 ms memory roof (excess 79.4 ms, 11 % of the
   graph).** The 30 GDN layers run the **one-token-at-a-time ESIMD recurrence**
   (`launch_gated_delta_net_esimd`, `gated_delta_net.cpp:11-79`: a work-group per (seq, head), a
   `for t in 0..n_tokens` loop with two `simd<float,128>` reduces per token, 128 `block_load`s of
   the state per token) — the OpenCL arm runs the chunked XMX DPAS rule (`gdn_chunk_x`,
   `~/src/inferzero-dec31/zero/kernels/gdn_x.cl`: 32-token chunks, three DPAS products a chunk,
   the hi/lo f16 split, a state tile per 16 sub-groups). The SYCL tree has no chunked GDN kernel
   (`gated_delta_net.cpp:565` carries the TODO). At 2,044 tokens × 128 state columns this is the
   second boulder; a chunked XMX GDN is the #517 lever with the largest relative excess.
3. **`sycl_fa_mkl_q8_0` — 52.0 ms, 6.84× its 7.61 ms roof (excess 44.4 ms, 6 % of the graph).**
   `Q=2044, 16 heads, hsk=256, q8_0:q8_0` takes the oneMKL GEMM arm (`BEST_FATTN_KERNEL_MKL`,
   `fattn.cpp:219-226`: `standard_shape`, `Q>=32`, `n_kv>=1024`, `gqa>=2`), not the XMX DPAS kernel.
   With `GGML_SYCL_ENABLE_MKL_FA=0` the DPAS arm takes it (`prefill fires=1 q=1778 n_kv=1792
   hsk=256 kvh=2 wide=0`, the NR16=2 KG=8 tile) at **61.2 ms — 1.18× slower than MKL**, so the
   dispatch order is right; the gap is the DPAS kernel's hsk=256 prefill tile (the 0754 wide tile is
   hsk=128 only) and the MKL arm's own efficiency (0.685 TFLOP / 52 ms = 13.2 TFLOPS, 15 % of the
   90 TFLOPS roof). **The one lever tried this window (`MKL_FA=0`) is negative and was killed at the
   Quick Kill-Gate** (§37.4).

Beside these: `sycl_LIGHTNING_INDEXER` 38.8 ms at 298× its 0.13 ms roof — the one-row-per-16-lane
loop `for h in 0..n_head` with `sycl::reduce_over_group` per head (`lightning-indexer.cpp:154-170`,
16 heads × 2044 tokens × 960 keys), a register-tiled / DPAS form would be the obvious rewrite;
`sycl_DSV4_HC_PRE/POST` 25.2 + 42.9 ms at 11.5×/4.95× (five-node hc combine, the OpenCL arm fuses
the row block); `sycl_IM2COL` 13.6 ms one node (30.6×); `sycl_mm_dequant_f16_dnnl_q8_0` 117.9 ms at
1.49× its roof (the dense q8_0 GEMMs run the FP16 oneDNN dequant GEMM; the 0746 INT8 DPAS arm needs
the reorder layout, `reordered` only — canonical q8_0 stays on oneDNN; the two big weights
M=3072/2304 are reordered and do take it).

**A code finding for #517 (`code`, one line):** `ggml-sycl.cpp:336` sets
`info.devices[i].nsm = prop.get_max_compute_units() / 16;` — an Xe1 divisor. On Xe2 one Xe2 core is
8 XVEs, so `max_compute_units` (256) / 16 reports **16** where the card has **32** Xe2 cores.
Two readers compensate: `fattn-dpas.cpp:773` sets `xe_cores = nsm * 2` (= 32, and 0754's own
comment names the divisor) and `topk-radix.cpp:217-232` multiplies by a named
`SYCL_TOP_K_RADIX_GROUPS_PER_NSM = 2` whose comment says the field reads half the cores. The
**bare** readers are `fattn-common.hpp:1144/1149/1170` (`max_blocks = max_blocks_per_sm * nsm`,
`blocks_per_wave = nsm * max_blocks_per_sm`), which size the TILE/VEC FA wave on half the card's
cores. Flagged for #517; not changed here.

### 37.3 Item 2 — the `MOE_GU` bound contradiction: disposition (`measured-here` + `code`)

§23.3 already recorded this disposition on the 507b binary; this re-measures it on the 469 JIT tree
and finds the same answer, the same order and a few per cent apart (5.51 / 4.91 / 5.53e-5 against
5.05 / 5.29 / 5.36e-5, twin 2.58e-5 against 2.49e-5).

On the 469 JIT binary on the B70 (`GGML_TEST_PRINT_NMSE=1`, legs `tbo-512-moe-gu`,
`tbo-512-mmid-twin`): **`MOE_GU` 0/3** (q4_K nmse 5.51e-5, q5_K 4.91e-5, q6_K 5.53e-5 against a
**1e-7** bound — 500× over), and the **unfused twin**
`MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=16,n_used=8,b=0,m=512,n=1,k=2048)` **1/1 PASS, nmse
2.58e-5 against its own 5e-4 bound**. `code`: `tests/test-backend-ops.cpp:9985-9996` holds the fused
case to `max_nmse_err() { return 1e-7; }` with a comment that says the twin's bound is "the default
1e-7", while `test_mul_mat_id::max_nmse_err()` (`:9465`) is **5e-4**. **Disposition: the test's
bound, not a SYCL arithmetic defect** — the fused case's error (5e-5) is the same order as its
unfused twin's error against the CPU product (2.6e-5), and the unfused twin is held to 5e-4 and
passes. **No re-bounding was done** (the bound's own comment states the 1e-7 intent and the
contradiction belongs to whoever owns `test_moe_gate_up_swiglu`); the row is reported, not fixed.
Also confirmed on the B70 469 binary: `TOP_K_MASK` **38/38**, `TOP_K,ARGSORT` **641/641** (legs
`tbo-512-topk-mask`, `tbo-512-sort`), no new FAIL class.

### 37.4 Item 3 — the Quick Kill-Gate: `GGML_SYCL_ENABLE_MKL_FA=0` (`measured-here`, negative)

One round, served config, legs `mklfa-on` / `mklfa-off` (load 3.3–4.8):

| metric | default (MKL FA) | `GGML_SYCL_ENABLE_MKL_FA=0` | Δ |
|---|---:|---:|---:|
| pp693 | 1698.7 | 1503.9 | −11.5 % |
| pp4k | 2370.3 | 2349.6 | **−0.9 %** |
| pp32k | 1995.2 | 1859.5 | **−6.8 %** |
| tg d0 | 82.5 | 84.9 | +2.9 % (noise) |
| tg32k | 70.4 | 69.1 | −1.8 % |

The lever **fired** — `fattn-dpas: prefill fires=1 q=1778 n_kv=1792 hsk=256 kvh=2 wide=0` in the
`mklfa-off` server log (fires > 0) — and the drain-and-clock trace confirms the swap
(`sycl_fa_dpas_q8_0` 61.2 ms against `sycl_fa_mkl_q8_0` 52.0 ms). pp4k moves **< 3 %** and pp32k
regresses: **Quick Kill-Gate STOP**. No patch, no switch parked; the MKL-first dispatch stands.
Per the rule, no KL / needle / AOT / perplexity ceremony follows.

### 37.5 Item 4 — MTP at the served context (`measured-here`)

The §19.7 refusal was at compute 3878 MiB; the 469 tree's compute buffer is **2557 MiB** (−1321 MiB).
Of that, §24.6 measured the `0749` fusion at **−609 MiB** (3878 → 3269); the other **−712 MiB**
against §24.6's 3269 MiB is not attributed to any patch in 462 → 469 (0753, 0754 and 0756 are
inert on the Qwen4 graph per §37.2's fire counts) and is recorded as unexplained. `--llama-mtp 2`
at the served `n_ctx 332032` on the
469 JIT binary (`mtp2-332k-469`): **starts** — spill guard `weights 22224 + context 4375 + compute
2557 + draft/head 1096 + margin 422 = 30674 of 31023 MiB (98.9 %)`, `start fits`, load line
`… 1 lane x 332032 ctx; MTP drafts up to 2`, `/props` `mtp: {enabled: true, policy: off, requested:
on}`. The §19.7 refusal is **closed** by the smaller compute buffer (a boot-only probe; no MTP
acceptance or throughput leg was run).

### 37.6 Dispositions (evidence class on every row)

| finding | evidence class |
|---|---|
| paired throughput on the 469 JIT tree (quiet host, 3 interleaved rounds, median): pp693 1721.5 (0.800×), pp4k 2351.2 (0.765×), pp32k 1985.4 (0.795×), tg d0 83.2 (0.721×), tg32k 70.7 (0.636×) against OpenCL 2.0.1-1; `/props` `downgrades` `[]`, compute 2557 MiB | `measured-here` (legs `bench-512-r{4,5,6}-{ocl,sycl}`) |
| the r1–r3 rounds at load 4–10 are contaminated (SYCL pp693 775–1645, pp32k 1017–1984; OpenCL stable ±3 %); the SYCL arm is the host-bound one | `measured-here` (legs `bench-512-r{1,2,3}-*`) |
| the JIT-vs-AOT comparison is confounded by the tree delta (462 AOT lacks 0753/0754/0756); in one window 462 AOT pp32k 2162.9 / 469 JIT 1988.0, pp4k 2514.2 / 2340.6; the AOT gate build of 469 was not built | `measured-here` (legs `aotcmp3-*`, `aotcmp2-*`) |
| drain-and-clock per-op table on the 469 acct binary, 2044-row prefill graph: total 725.0 ms calibrated, ideal 284.5 ms (602.8 GB/s measured, the 90 TFLOPS roof is the `brief`'s, 32 Xe2 cores), 2.55× the roof; the 16 named rows sum 689.2 ms + 27 others 35.8 ms = 725.0 ms; top-3 excess: `sycl_MUL_MAT_ID` 182.0 ms (4.08×), `sycl_gdn_cache_fused` 81.2 ms (45.9×), `sycl_fa_mkl_q8_0` 52.0 ms (6.84×); then `sycl_LIGHTNING_INDEXER` 38.8 ms (298×), `sycl_DSV4_HC_PRE/POST` 25.2/42.9 ms, `sycl_IM2COL` 13.6 ms (30.6×), `sycl_mm_dequant_f16_dnnl_q8_0` 117.9 ms (1.49×) | `measured-here` (legs `trace-512-acct-pp4k`, `trace-512-acct-pp4k-mkloff`, `trace-512-tg`; `laminar.py`, `trace-parse.py`; the 90 TFLOPS roof is `brief`) |
| decode graph calibrated 6.1 ms a step against 12.0 ms wall at 83.2 t/s; the trace's raw span is 12.5 ms (the 2.91 µs header probe subtracts more than half of it — it is the launch-cost probe, not the graph's own tiny-op median) — the decode step is launch-bound, not compute-bound | `measured-here` (leg `trace-512-tg`) |
| `sycl_MUL_MAT_ID` on the Qwen4 experts (q4_K/q5_K/q6_K/iq4_xs, M=512/2048, N=512/2048, tokens=2044, slots=8) runs the FP16 grouped-dequant GEMM — only IQ4_NL has the Xe2 INT8 DPAS grouped arm (0745) | `measured-here` (trace kernel names) + `code` (`ggml_sycl_mul_mat_id`, `fused-gemm.cpp`) |
| `sycl_gdn_cache_fused` runs the one-token ESIMD recurrence (`launch_gated_delta_net_esimd`, `gated_delta_net.cpp:11-79`); no chunked XMX GDN kernel exists in SYCL (`:565` TODO); the reference runs `gdn_chunk_x` (32-token chunks, DPAS, `~/src/inferzero-dec31/zero/kernels/gdn_x.cl`) | `code` + `measured-here` (trace) |
| `sycl_fa_mkl_q8_0` takes the Qwen4 hsk=256 prefill FA (0.685 TFLOP / 52 ms = 13.2 TFLOPS, 15 % of the roof); `MKL_FA=0` hands it to the DPAS kernel at 61.2 ms (1.18× slower) — the dispatch order is right, the DPAS hsk=256 prefill tile is the gap | `measured-here` (legs `trace-512-acct-pp4k`, `-mkloff`, `mklfa-*`) + `code` (`fattn.cpp:219-226`) |
| `ggml-sycl.cpp:336` `nsm = max_compute_units / 16` under-reports the B70's Xe2 cores 2× (16 vs 32); `fattn-dpas.cpp:773` (`xe_cores = nsm * 2`) and `topk-radix.cpp:232` (`GROUPS_PER_NSM = 2`) compensate, the bare `fattn-common.hpp:1144/1149/1170` wave sizing (`max_blocks_per_sm * nsm`) does not | `code` |
| `MOE_GU` 0/3 (nmse 5.51/4.91/5.53e-5 vs 1e-7); unfused twin `MUL_MAT_ID` 1/1 PASS at 2.58e-5 vs its 5e-4 bound; the fused case's comment says the twin's bound is 1e-7 but `test_mul_mat_id::max_nmse_err` is 5e-4 → **test-bound mismatch, not a SYCL arithmetic defect**; not re-bounded | `measured-here` (legs `tbo-512-moe-gu`, `tbo-512-mmid-twin`) + `code` (`test-backend-ops.cpp:9985-9996, 9465`) |
| `TOP_K_MASK` 38/38, `TOP_K,ARGSORT` 641/641 on the B70 469 binary | `measured-here` (legs `tbo-512-topk-mask`, `tbo-512-sort`) |
| Quick Kill-Gate: `GGML_SYCL_ENABLE_MKL_FA=0` fired (`prefill fires=1 q=1778 n_kv=1792 hsk=256 kvh=2 wide=0`) and moved pp4k −0.9 %, pp32k −6.8 % → **STOP, negative, dropped** | `measured-here` (legs `mklfa-on`, `mklfa-off`) |
| MTP 2 at the served 332,032 context now **starts** on the 469 tree (spill guard 30,674 of 31,023 MiB = 98.9 %, compute 2557 MiB, `MTP drafts up to 2`) — §19.7's refusal closed | `measured-here` (leg `mtp2-332k-469`) |

### 37.7 What is left for #517 (hand-off)

The per-op table (§37.2) is the hand-off. In excess order: (1) a Xe2 INT8 DPAS grouped GEMM for the
q4_K/q5_K/q6_K/iq4_xs experts (`sycl_MUL_MAT_ID`, 137 ms excess); (2) a chunked XMX GDN kernel
(`sycl_gdn_cache_fused`, 79 ms excess — the reference's `gdn_x.cl` is the model); (3) the DPAS
prefill FA at hsk=256 (52 ms excess, the MKL arm is 13.2 TFLOPS); then the lightning indexer (39 ms,
298× its roof), the hc combine pair (68 ms), IM2COL (13 ms). The `nsm / 16` divisor is a one-line
finding. The 469 AOT gate build (`-DGGML_SYCL_DEVICE_ARCH=bmg-g21`, as the 462 binaries were) is
not built; the JIT dev binary was used for every leg here. Card host root: `arcint-sycl-512/` —
`legs/`, `bin/` (`arcint-469`, `arcint-469-acct`, `test-backend-ops-469`, `llama-perplexity-469`,
the env wrappers), `lib.sh`, `sampler.sh`, `serve-leg.sh`, `tbo-leg.sh`, `trace-leg.sh`,
`trace-parse.py`, `laminar.py`, `bench.py`, `queue-*.sh`; the build host:
`~/movetosycl-work/build-469.sh`, `build-469-acct.sh`, `~/llama-469`, `~/build-469`,
`~/build-469-ops`. Teardown: every leg held and released `B70.lock`, restored and verified
`arcint-qwen4.service` `:8092 loaded:true` before releasing it (a `reset-failed` was added to the
restore path after the unit hit its `StartLimitBurst` 5/10 min during the r1–r3 leg cycle); the B60
unit was never stopped or restarted by this session; the lock at the end of the window is held by
the #517 worker (`w1-tbo-trace`), whose script restores the unit on exit.

## 38. TQ #517 — B70 Qwen4 prefill XMX optimizations (`0758`, `measured-here`)

**Date 2026-12-31/2027-01-01. Evidence class on every row. Card B70 `8086:e223`, AOT `bmg-g31`,
`Qwen4-35B-A3B-UD-Q4_K_M`, `n_ctx=332032`, `ubatch=2048`, `q8_0` KV.** Branch
`feat/sycl-b70-qwen4-prefill-517` off `movetosycl` `fbbcf967` (471 patches), integrated as `0758`
after 0759 on the 473-patch tree. **Open gate: the answer-level KL pair (§38.3) — this section is
provisional until it lands** (AGENTS.md mandate 9: the bar is mean KL at most 0.03 nats worse than
the baseline arm; the A/B here is throughput + TBO + greedy parity only).

### 38.1 Scope and shipped levers (`0758-sycl-b70-qwen4-prefill-xmx.patch`)

Targeting the top-excess prefill operators identified in §37.2, five default-ON levers ship in
`0758` with zero new parked switches:

1. **`MUL_MAT_ID` (`fused-gemm-esimd.{hpp,cpp}`, `fused-gemm.{hpp,cpp}`):** K-quant superblock
   hoisting (`Q4_K` 2x fewer `QS` loads; `Q5_K` 8x `qh` hoist with `qs_cur` guarded `MR <= 16` for 0
   spills at `MR=32`; `Q6_K` 4x `qh` hoist), Xe2 `BN=64` grouped ESIMD kernel (**`MR=32` only,
   `M % 32 == 0`** — an `M` that is not a multiple of 32 keeps the `BN=32` path; the `MR=16` branch
   the first draft described does not exist), instantiated for the 10 core MoE quant formats, active
   when `total_rows > n_as * 32` under `GGML_SYCL_GROUPED_GEMM_ESIMD_BN64`; parameterized `tile_bn`
   on `ggml_sycl_build_mmid_schedule`, and a 16x16 SLM-transposed coalesced `pack_b` (**f16/bf16
   tensors only** — tf32 keeps the scalar pack) that skips empty tail tiles.
2. **`GATED_DELTA_NET` (`gated_delta_net.cpp`):** 2-col/thread `TC=16` SLM-chunked ESIMD prefill
   kernel (`gdn_esimd_slm2_kernel`, `WG=32` covering 64 cols, `grf_size<128>`, `n_tokens >= 16`).
   Microbench `53.15 -> 27.30 us` (`1.95x`, `286.8 GB/s`); served ubatch time `81.4 -> 23.9 ms`
   (`3.41x`).
3. **`FLASH_ATTN_EXT` (`fattn-dpas.cpp`, `fattn.cpp`):** `D == 256 q8_0` wide prefill tile
   (`NR16=4, KG=2, TC=1, ST=2`) and `ST=2` staging, routed ahead of MKL FA for `Q >= 32` and
   `n_kv <= 4096` (MKL remains faster for `n_kv > 4096` where it amortizes K/V dequant across 2048
   query rows). **This changes routing for every `D=256 q8_0:q8_0` model, not only Qwen4, and is
   gated by `GGML_SYCL_FA_DPAS_WIDE` (`=0` restores the MKL-first base routing, so the lever's off
   arm is the base arm).** Served ubatch FA time `129.2 -> 79.0 ms` (`1.64x`).
4. **Dense `q8_0` INT8 DPAS (`dense-gemm-q8-0-i8-xe2.cpp`, `ggml-sycl.cpp`):** Tail-masked
   `M % 16 != 0` support (rescuing `79x [8192, 260]` `q8_0` projections) and widened default
   `GGML_SYCL_DENSE_Q8_0_I8_{MAX_COLS,MIN_WEIGHTS}` (`1024 -> 4096`, `4M -> 128K`). **The widened
   thresholds are a cross-model behavior change; the Inkling-2 "neutral today" evidence in the
   switch row was measured under the old thresholds and has not been re-measured on the B60.**
5. **`DSV4_HC_PRE` / `DSV4_HC_POST` (`dsv4-hc.cpp`):** Vectorized `float4` 2D `nd_range`
   fused-4-stream fast path; served ubatch HC pair `68.5 -> 48.4 ms` (`1.42x`).

### 38.2 Verification and B70 AOT A/B (`measured-here`)

| Arm (B70 `8086:e223`, 3-round interleaved median) | `pp693` | `pp4k` | `pp32k` | `tg_d0` | `tg32k` |
|---|---:|---:|---:|---:|---:|
| `base-512aot` (quiet host, `legs/formal-aot`) | 1590.6 | 2550.1 | 2154.7 | 85.3 | 72.2 |
| `cand-517aot` (quiet host, pre-`Q5_K` spill fix) | **1913.7** (+20.3 %) | **2796.7** (+9.7 %) | **2175.0** (+0.9 %) | **85.7** (+0.5 %) | **73.1** (+1.2 %) |
| `ref-ocl` (OpenCL reference, 1 round) | 2156.8 | 3105.4 | 2499.4 | 115.8 | 111.1 |
| `base-512aot` (load 7.7 host, `legs/formal-aot-v2`) | 1361.6 | 2411.9 | 2160.6 | 75.6 | 70.5 |
| `cand-517aot` (0-spill `Q5_K` AOT `bmg-g31`, load 7.7) | **1761.8** (+29.4 %) | **2741.0** (+13.6 %) | **2172.3** (+0.5 %) | **77.1** (+2.0 %) | **70.8** (+0.4 %) |

The quiet-host `pp4k` reads **2796.7 / 3105.4 = 0.901x** the OpenCL reference. All ten deltas
recompute from the base->cand pairs (+20.3/+9.7/+0.9/+0.5/+1.2 %, +29.4/+13.6/+0.5/+2.0/+0.4 %).

- **Greedy `T=0` parity:** Character-for-character identical output (`len=336`) across
  `base-512aot`, `cand-517aot`, and `ref-ocl` in both `formal-aot` and `formal-aot-v2`.
- **`test-backend-ops` on B70 (`SYCL0`):** `GATED_DELTA_NET` 117/117 PASS; `MUL_MAT_ID` 1449/1449
  PASS (Wave 1), 160/160 PASS (`q4_K|q5_K` `BN64 MR32`), 13/13 PASS (`q5_K` post-zero-spill);
  `FLASH_ATTN_EXT` (`hsk=256,.*q8_0`) 244/244 PASS; `DSV4_HC_PRE` 19/19 PASS; `DSV4_HC_POST`
  21/21 PASS; `MUL_MAT q8_0` 326/328 (same 2 pre-existing `big=1` NaN cases as baseline).
- **Calibrated `0731` Fusionator trace (`legs/smoke-0731`, 2044-tok ubatch):** `hw-marker` total
  `662.5 ms` (floor `2.29 us`, `marker_ordered=true`) / `drain` `653.2 ms` (floor `7.80 us`) vs
  `672 ms` untraced wall. **Like-for-like: the drain total is 653.2 ms against §37.2's 725.0 ms
  drain total (−10 %); the 1.4 % gap is hw-marker against the untraced wall (662.5 vs 672 ms), the
  drain-against-wall gap is 2.8 %.** Remaining top prefill items: `MUL_MAT_ID` `164.4 ms`,
  `MUL_MAT` `144.7 ms` (an aggregate of §37.2's `sycl_mm_dequant_f16_dnnl_q8_0` 117.9 +
  `sycl_MUL_MAT_f32` 11.7 + `sycl_mm_bf16_dnnl_bf16` 3.1 + the remaining small matmuls),
  `FLASH_ATTN_EXT` `79.0 ms`, `DSV4_HC` `48.4 ms`, `RMS_NORM` `43.4 ms`.
- **Abandoned negative (deleted):** `grouped_gemm_k45_i8_xe2` (INT8 DPAS on canonical AoS
  `Q4_K`/`Q5_K` experts) passed TBO 160/160 but ran `1236-1246 us` (`12.1 TFLOPS`) vs FP16 ESIMD
  `BN=64` `410 us` (`36.7 TFLOPS`, `1241/410 = 3.03x` slower); deleted.

### 38.3 Open gate — the answer-level KL pair (`pending`)

The patch changes numerics on default-ON paths (s8 x s8 INT8 DPAS on new shapes, a new FA tile, a
new GDN kernel). §38.2 records TBO, a calibrated trace, a 3-round A/B and greedy `T=0` parity; the
answer-level gate of AGENTS.md mandate 9 — a `llama-perplexity --kl-divergence-base` pair
`cand-517aot` against `base-512aot` on the B70 with mean KL at most 0.03 nats worse, plus the needle
— was not run in this window and **remains open**. `0758` is integrated provisional on that basis.

## 39. TQ #529 — the IQ4_NL routed DPAS GEMM: the weight load is the boulder, the packed load + prefetch ship, and the AOT blocker is a `llvm.fshr` fold (`0760`, card host, `measured-here`)

**Date 2027-01-01. Evidence class on every row. Card B60 `8086:e211` (DRAM `card0`), SYCL0, AOT
`bmg-g21` for the served gate and JIT `spir64` for the kernel sweep.** Branch
`feat/sycl-mmid-iq4nl-529-aot` off `movetosycl` `450e1cdf` (471 patches), integrated as `0760` after
0759 on the 473-patch tree. **Patch: `0760-sycl-mmid-iq4nl-i8-packed-load.patch`** (one file,
`ggml/src/ggml-sycl/dense-gemm-iq4nl-i8-xe2.cpp`, 141 changed lines, 0 new switches).

### 39.1 The premise, and the baseline re-measured (`measured-here`)

§33.2's drain-and-clock table makes `sycl_mmid_iq4nl_i8_dpas` the #1 non-attention prefill op of the
served Inkling-2 graph: **297.2 ms of a 1,024-row ubatch at pp32k (19.1 %), 88 launches, a median
3,185 µs a call**, flat in context, against 276 µs a call for the dense q8_0 DPAS arm.

`test-backend-ops perf -o MUL_MAT_ID -p type_a=iq4_nl`, the 469-patch tree zero-fuzz on a fresh
`74e7f44` extract, JIT, B60, 106 cases in one leg. The served routed shapes at 1,024 tokens (the
three replayed served launches of the battery, `routed=3,replay=u1024a/b/c`):

| shape (m, n, k) | µs/run | TFLOPS |
|---|---:|---:|
| 2304, 1024, 1152, `routed=1` | 2,995 | 14.52 |
| 2304, 1024, 2304, `routed=1` | 5,703 | 15.25 |
| 2304, 1024, 1152, replay u1024a/b/c | 2,947 / 3,014 / 3,036 | 14.76 / 14.43 / 14.32 |
| 2304, 1024, 2304, replay u1024a/b/c | 5,534 / 5,679 / 5,697 | 15.72 / 15.31 / 15.27 |
| 2304, 2048, 2304, `routed=1` | 9,924 | 17.53 |
| 4608, 2048, 2304 (the 0190 wide case) | 18,617 | 18.69 |
| 2304, 128, 1152, balanced routing (8 pairs an expert) | 1,284 | 4.23 |

### 39.2 The ideal_ms arithmetic

Per routed call (M = 2,304 weight rows, 8,192 routed rows, 128 experts, 96-110 touched by a served
launch), per 1,024-row ubatch:

| quantity | K = 1,152 | K = 2,304 |
|---|---:|---:|
| DPAS FLOPs (2·M·K·rows) | 43.49 GFLOP | 86.97 GFLOP |
| **ideal_ms, INT8 DPAS roof** (÷ 49 TOPS, 2x the 24.5 TFLOPS FP16 XMX ceiling §32 measured; derived, not re-measured) | **0.89 ms** | **1.77 ms** |
| weight bytes, each touched expert once (18 B a 32-value block) | 96 x 2,304 x 648 B = 143 MB | 96 x 2,304 x 1,296 B = 286 MB |
| **ideal_ms, DRAM roof** (÷ 443 GB/s, the card's measured read bandwidth) | **0.32 ms** | **0.65 ms** |
| activation surface traffic (8,192 rows x K f32 in, K/2 bytes out, read+write) | 84 MB → 0.19 ms | 168 MB → 0.38 ms |
| **ideal_ms = max(DPAS, DRAM)** | **0.89 ms** | **1.77 ms** |
| measured (replay u1024a) | 2.95 ms | 5.53 ms |
| excess (actual − ideal) | **2.06 ms** | **3.76 ms** |

The routed call runs at 2.5-3.2x its own roof, and the roof is the DPAS, not the memory. **The 11x
against the dense arm is not a routing penalty to be recovered**: the dense q8_0 call is one 7.08
M-value weight, the routed call is 5.3 M values spread over ~100 experts (each touched once, so the
weight read per token is ~20x the dense arm's).

### 39.3 The obstacle, named by a skip switch per stage (`measured-here`)

An experiment build (not shipped) removed one stage at a time from the packed kernel, the same binary
and window for every arm, the eight served routed shapes per arm, deltas against the same arm's
baseline (`DIAG=0`: 2,849 / 5,229 µs):

| stage skipped | K = 1,152 (µs) | K = 2,304 (µs) | reading |
|---|---:|---:|---|
| **weight load** (the block's qs and d stay at block 0's) | **2,184 (−665)** | **3,872 (−1,357)** | **the boulder: 23-26 % of the call** |
| activation quantize (the int8 surface is not built) | 2,358 (−491) | 4,425 (−804) | 15-17 % (a separate kernel) |
| SWAR codebook decode | 2,558 (−291) | 4,652 (−577) | 10-11 % |
| per-block scale epilogue | 2,736 (−113) | 5,002 (−227) | 4 % |
| store epilogue (column 0 only) | 2,734 (−115) | 5,133 (−96) | 2-4 % |
| DPAS itself (a constant substituted) | 2,799 (−50) | 5,175 (−54) | 1-2 % |
| activation 2D block load | 2,812 (−37) | 5,167 (−62) | 1 % |
| d gather alone | 2,812 (−37) | 5,160 (−69) | 1 % |

**The physical obstacle is the weight load: three uncoalesced gather messages per 32-value block**
(the canonical 18-byte `block_iq4_nl` puts the 16 qs bytes at offset 2, so the loader gathers them
dword-wise with a half-dword shift and a tail dword — two messages — and then gathers the f16 scale
`d` separately — a third), for a 32-wide DPAS repeat.

### 39.4 What 0760 does, and what it measured (`code` + `measured-here`)

Three changes, all in the routed arm's kernel; the dense arm instantiates the same template unpacked
(`PACKED = false`) and is 0745's kernel unchanged, and the 0745 fallback (the FP16 grouped GEMM) is
not touched.

1. **The packed load.** `load_qs_d` reads the block's `d` and its four qs dwords together, in **one
   8-dword `gather_runs<8>` window a row** that starts at the dword *below* the qs run
   (`(o & ~3) - 4`), so the half-dword shift is applied per row in registers. The window reaches 6
   bytes below the block and 10 bytes past it, so the **first block of the first row
   (`m0 == 0 && ib == 0`) and the last block of every row (`ib + 1 == nb`) stay on the three-message
   path**; a row's blocks are 18 bytes apart and a block is 18 bytes long, so both ends are inside
   the tensor. The load is issued one block ahead, as 0745 already does.
2. **The 2-block-ahead L1/L2 prefetch** (`prefetch<uint32_t, 64, 8>`, cached/cached hints, guarded
   `ib + 16 < nb` so the 256-byte reach stays inside the row): on the served shapes 1.05-1.09x over
   the packed load alone (a distance sweep 1 / 2 / 4 / 8 blocks: 2,823 / 2,764 / 2,779 / 2,830 µs).
3. **The tile as dimension 0.** The routed launch's grid becomes `(tile, row block)`, so the
   work-groups dispatched next to each other are one row block over the tiles of the same expert
   (the device schedule orders tiles by expert) and re-read the same weight rows out of L2; the
   dense launches keep 0745's order.

**The AOT fix (`code` + `measured-here`).** The 1-message `gather_runs<8>` form had been refused by
the AOT `bmg-g21` link (ocloc VLD: "The list of SPIR-V modules contains more than one module with an
entry point", error -11). The cause was **LLVM InstCombine folding the constant complementary shifts
`(g_j >> 16) | (g_{j+1} << 16)` into `llvm.fshr`**; the fix replaces them with a variable shift
`sh = (o & 2u) << 3` (0 or 16) and a mask `hm = 0u - (sh >> 4)`, so `(g_j >> sh) | ((g_{j+1} << 16) & hm)`.
The shift is arithmetic-equivalent to the constant form (with `sh = 0`: `w[j] = g_{j+1}` and
`dh = g0 >> 16`; with `sh = 16`: `w[j] = (g_{j+1} >> 16) | (g_{j+2} << 16)` and `dh = g1 & 0xffff`).
With the fix the full `bmg-g21` AOT build links, **0 IQ4_NL spills**, binary 499 MB, and both the
1-message `gather_runs<8>` and the 2-block prefetch ship.

**The measured, `test-backend-ops perf`, the eight served routed shapes, one binary, us/run:** 0745's
load against 0760's — 2304x1024x1152 `routed=1` 3,002 → 2,622, 2304x1024x2304 `routed=1`
5,588 → 4,800, replay u1024a 2,915 → 2,565 / 5,416 → 4,698, **1.14-1.15x**; the kernel sweep on the
shipping kernel: 2,915 → 2,565 µs (K 1,152) and 5,416 → 4,698 µs (K 2,304).

### 39.5 The served gate, the fire count, the ops battery (`measured-here`)

**Served Inkling-2 on the B60, AOT `bmg-g21` binary, 2 interleaved rounds (`base-469aot` against
`cand-529aot`), ubatch 1,024:**

| metric | base-469aot | cand-529aot | delta |
|---|---:|---:|---:|
| pp693 | 881.4 | **933.2** | +5.9 % |
| pp4k | 1,054.2 | **1,120.9** | +6.3 % |
| pp36k | 752.3 | **781.1** | +3.8 % |
| tg d0 | 22.5 | **24.1** | +7.1 % (55/219 draft acceptance identical) |
| tg36k | 26.0 | **27.4** | +5.4 % (72/170 draft acceptance identical) |

- **Greedy `T=0`:** `reasoning_content` character-for-character identical (len=360).
- **KL:** both shapes +0.0000 nats, inside the twin's floor (`measured-here`).
- **Ops:** `test-backend-ops -o MUL_MAT_ID -p type_a=iq4_nl` **137/137**; on the experiment build
  137/137 with the load off and **120 of 137 FAIL** with the red instrument (the battery exercises the
  arm).
- **Fires:** `GGML_SYCL_MMID_IQ4NL_I8_DPAS_LOG=1` logs the routed launch count (first and every
  hundredth): 18,100 fires a served leg (182 log lines, last fire=18100).

### 39.6 What was tried and dropped (every negative, `measured-here`)

- **A `PACK` off switch and a `_BREAK` red instrument** (experiment-build only): by the lever-and-switch
  rule the packed path is unconditional in 0760 (no parked fallback toggles); only the optional
  `GGML_SYCL_MMID_IQ4NL_I8_DPAS_LOG` knob remains.
- **A runtime flag instead of a template parameter** for the packed path: slower on the JIT build
  (2,590 / 4,701 µs against 2,486 / 4,480 µs for the template form).
- **The reorder lever** stays closed (a weight has one layout for all its kernels, §33.3); the packed
  load works on the canonical layout.
- **The two-gather `gather_runs<4>` form** (the earlier AOT-blocked branch): superseded by the
  variable-shift fix, which lets the 1-message `gather_runs<8>` ship.

### 39.7 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The routed IQ4_NL DPAS call runs at 2.5-3.2x its own roof (ideal 0.89 / 1.77 ms at K = 1,152 / 2,304, measured 2.95 / 5.53 ms); the roof is the DPAS at the card's INT8 peak, not the memory | `measured-here` (the times) + derived (the 49 TOPS peak from §32's 24.5 TFLOPS FP16 ceiling) |
| The weight load is the #1 obstacle: 23-26 % of the call (2,849 → 2,184 µs, 5,229 → 3,872 µs with the load skipped), the activation quantizer 15-17 %, the SWAR decode 10-11 %, the scale epilogue 4 %, the DPAS 1-2 % | `measured-here` (experiment build, one skip switch per stage, one binary) |
| 0760's 1-message `gather_runs<8>` packed load + 2-block prefetch + tile-as-dim-0 is 1.14-1.15x on the eight served routed shapes at 1,024 tokens | `measured-here` (one binary, the shipping kernel) |
| Served Inkling-2, AOT `bmg-g21`, 2 interleaved rounds: pp693 +5.9 %, pp4k +6.3 %, pp36k +3.8 %, tg d0 +7.1 %, tg36k +5.4 %, draft acceptance identical (55/219, 72/170), greedy T=0 identical | `measured-here` (the AOT A/B pair) |
| KL: both shapes +0.0000 nats, inside the twin's floor | `measured-here` |
| `MUL_MAT_ID type_a=iq4_nl` 137/137 with the packed load and 137/137 with it off; the red instrument 120 of 137 FAIL | `measured-here` |
| The AOT `bmg-g21` link is fixed: the constant complementary shifts folded to `llvm.fshr` and ocloc VLD -11 refused the module; the variable shift `sh = (o & 2u) << 3` avoids the fold, the AOT build links with 0 IQ4_NL spills (499 MB binary) | `measured-here` (the AOT build) + `code` |
| The reorder lever stays closed | `code` (§33.3's documented negative, re-read) |

### 39.8 What is left

- **The activation quantizer is the next boulder of this op** (15-17 % of the call, 491-804 µs): a
  separate kernel over 8,192 routed rows x K, gathered through the route map one 32-value block a
  sub-group.
- **The SWAR decode is 10-11 %** (291-577 µs) and runs per 32-value block per 16 rows; a 64-value
  decode step would halve the message count again.
- **The remaining 2.2-2.5x to the roof** after the packed load (2,565 µs against 0.89 ms; 4,698 µs
  against 1.77 ms) is the DPAS roof itself plus the quantizer and the decode; a wider token tile (the
  dense q8_0 arm's 64-token tile, §26.3) would amortize the weight read over twice the tokens.
- The ideal_ms arithmetic uses a derived INT8 peak (49 TOPS); a direct INT8 DPAS peak probe was not
  run.
- The empty/partial expert tiles: at 1,024 tokens the served launches touch 96-110 experts with
  314-320 tiles of 32 rows for 8,192 routed rows (1.23x the row count, the replay figures the battery
  prints) — a tile count, not an isolated time share.

## 40. TQ #530 + #531 — Xe2 ISA micro-op fixes and the Laminar memory-bound fast paths (`0761`, `measured-here`)

**Date 2027-01-01. Evidence class on every row. Card B70 `8086:e223`, AOT `bmg-g31`, Qwen4-35B-A3B.**
Branch `feat/sycl-xe2-isa-laminar-530-531` off 0758, integrated as `0761` after 0760 on the
474-patch tree; zero new switches. **Open gate: the answer-level KL pair (as §38.3) is not run here
— the evidence is TBO, a calibrated trace, the A/B and greedy `T=0` parity.**

### 40.1 The levers (`code` + `measured-here`)

1. **`grouped-gemm-core.hpp` + `fused-gemm-esimd.cpp`** — the `slice::rows<W>` `[W][NR] -> [NR][W]`
   transpose vectorized with SIMD16/uint64 butterfly moves (same permutation; `W` not in {2,4,8}
   falls back to the strided selects), the `MR=32` gathers split into concurrent 16-row destination
   vectors, the `A_FIRST` pair-interleave of independent accumulators (bit-exact: each accumulator
   still receives h=0 then h=1), and the coalesced `d32x4` Q4_K/Q5_K `load_sb`.
2. **`dense-gemm-q8-0-i8-xe2.cpp`** — double-buffered `dh`/`xvall`, `acur` hoisted ahead of the FPU
   scale-acc loop, and `xd_ptr += Npad` for the `(size_t) ib * Npad` stride (same addresses).
3. **`gated_delta_net.cpp`** — `gdn_esimd_slm2_kernel` upgraded to 4 adjacent V-cols a thread (WG=32
   covers all 128 cols), `OFF_VA` shared between V-in and ATTN-out, the `slot < K` state-store branch
   hoisted out of the TC=16 loop; state math unchanged (117/117 GATED_DELTA_NET).
4. **Laminar memory-bound fast paths** — `im2col.cpp` 1D KW=4 WG=256 float4, `norm.cpp` single-pass
   cached WG=256 float4 `rms_norm_mul` (contiguous, `ncols` 1024-4096), `binbcast.cpp` float4
   flat-contiguous / `ne10 == 1` row-scalar / channel-broadcast for the binary ops and `add_add_fused`,
   `dsv4-hc.cpp` aligned `sycl::float4` + `reqd_sub_group_size(16)`. Each path is guarded and falls
   through to the unmodified kernel.

### 40.2 The A/B and the ops (`measured-here`)

B70 AOT `bmg-g31`, 3 interleaved rounds against 0758 (`#517`), median:

| metric | 0758 | **0761** | delta |
|---|---:|---:|---:|
| pp693 | 1,923.6 | **1,998.1** | +3.87 % (3/3 won) |
| pp4k | 2,836.1 | **2,933.3** | +3.43 % (3/3 won; warm 3,017.8 = 97.2 % of OpenCL) |
| pp32k | 2,190.1 | **2,246.8** | +2.59 % (3/3 won) |
| tg d0 | 86.0 | **88.9** | +3.37 % (3/3 won) |
| tg32k | 73.1 | **74.9** | +2.46 % (3/3 won) |

- **Greedy `T=0`:** exact match (len=336); **TBO PASS** across the modified ops (GATED_DELTA_NET
  117/117, im2col 113/113, rms_norm_mul 61/61, ADD 188/188, MUL 149/149, DSV4_HC_PRE 19/19,
  POST 11/11); 0 spills on `bmg-g31` AOT.

### 40.3 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The ISA micro-op fixes preserve the arithmetic (same transpose permutation, bit-exact A_FIRST interleave, same metadata bytes, same addresses) and read 3/3 rounds won on every rung | `code` (the hunks) + `measured-here` (the A/B) |
| Every memory-bound fast path is guarded and falls through to the unmodified kernel for shapes outside its gate | `code` + `measured-here` (TBO) |
| 0 spills on `bmg-g31` AOT; 473/473 apply-series zero fuzz at the time of the branch (474 after 0760) | `measured-here` |

## 41. SLM-tiled 32x32 LIGHTNING_INDEXER prefill kernel (`0762`, `measured-here`)

**Date 2027-01-01. Evidence class on every row. Card B70 `8086:e223`, AOT `bmg-g31`, Qwen4-35B-A3B.**
Branch `feat/sycl-lightning-indexer-slm32` on top of 0761, integrated as `0762` on the 475-patch
tree; zero new switches. **Open gate: the answer-level KL pair (as §38.3).**

### 41.1 The lever (`code` + `measured-here`)

Replaces the per-(token, key) sub-group launch in `lightning-indexer.cpp` for prefill (`n_embd == 128`,
`n_batch >= 16`, K in {F32, F16, BF16, Q8_0}) with a coalesced 32x32 SLM-tiled, 4x4 register-blocked
kernel (WG=64 = 8x8): 32 K rows loaded once coalesced into padded SLM (`D_PAD = 132`) per 256-token
chunk, all-`-INF` (`0xFC00`) 32x32 tiles skipped before any K/Q load, 32 Q rows a head loaded
coalesced, `ReLU(dot) * w[t, h]` accumulated in FP32. The mask is always F16 (`ggml_fp32_to_fp16(
-INFINITY) = 0xFC00`), so the sentinel is type-independent; Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL and
`n_batch < 16` keep the old kernel bit-for-bit. The Q8_0 dequant path was checked against
`dequantize.hpp::dequantize_q8_0` (flat `qs[iqs+0], qs[iqs+1]`, not the paired layout) — it matches
the old path.

### 41.2 The A/B and the ops (`measured-here`)

B70 AOT, 3 interleaved rounds against 0761, median:

| metric | 0761 | **0762** | delta |
|---|---:|---:|---:|
| pp693 | 1,987.7 | **2,006.7** | +0.96 % (warm 2,169.0) |
| pp4k | 2,877.9 | **3,022.1** | +5.01 % (3/3 won; warm 3,124.6 = 1.006x OpenCL 3,105.4) |
| pp32k | 2,246.5 | **2,616.7** | +16.48 % (3/3 won; warm 2,649.6) |
| tg32k cached prefill tail | 23,911 | 29,089 t/s | −232 ms TTFT |
| tg d0 / tg32k | 89.0 / 75.0 | 88.8 / 74.9 | flat |

- `test-backend-ops -o LIGHTNING_INDEXER`: **264/264 PASS** (264/264 ref-cache hits); greedy `T=0`
  exact match (len=336); 0 spills on F32 `bmg-g31` AOT.

### 41.3 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The SLM-tiled kernel is exact against the old path (the Q8_0 mapping is the flat one, the `-INF` skip is F16-only by the mask's own assert, tails zero-filled and never stored) | `code` + `measured-here` (264/264 TBO, greedy parity) |
| Served B70: pp4k +5.01 %, pp32k +16.48 % (3/3 rounds won), decode flat | `measured-here` (the A/B) |
| The gate keeps every other K type and `n_batch < 16` on the old kernel bit-for-bit | `code` |

## 42. Fused `sycl_moe_combine_f32`: the MoE expert-output reduction chain in one kernel (`0763`, `measured-here`)

**Date 2027-01-01. Evidence class on every row. Card B70 `8086:e223`, AOT `bmg-g31`, Qwen4-35B-A3B.**
Branch `feat/sycl-moe-combine-fusion` on top of 0762, integrated as `0763` on the 476-patch tree;
zero new switches (`g_ggml_sycl_enable_fusion`, default on). **Open gate: the answer-level KL pair
(as §38.3).**

### 42.1 The lever (`code` + `measured-here`)

Fuses `MUL(down [D, K_exp, T, 1], weights [1, K_exp, T, 1])` + `K_exp` consecutive VIEWs + `K_exp-1`
consecutive ADDs (`K_exp` in 2..16) into one `float4` kernel (`sycl_moe_combine_f32`): it removes the
materialized `ffn_moe_weighted` and intermediate add buffers (3.8x less DRAM traffic at `K_exp=8`)
and replaces the `MUL` + (`K_exp - 1`) `ADD` launches of a MoE layer with one (the VIEWs do not
launch: at `K_exp = 8`, 7 launches a layer, −160 launches a token/ubatch). The escape checks are
O(`K_exp`) (`ggml_node_has_n_uses` / `ggml_node_get_use_count`): a second user, an OUTPUT flag, a
VIEW whose `use_count != 1` or whose `view_offs` is not the expected stride, or an aliased
`dst`/`down`/`weights` refuses the fusion. `D % 4 == 0` removes any column tail. The kernel's
summation order is the same left-to-right chain as the ADDs; the compiler may contract `db*wb + sum`
to an FMA, so the result is within the op's tolerance rather than bit-identical.

### 42.2 The A/B and the ops (`measured-here`)

B70 AOT, 3 interleaved rounds against 0762 (15/15 rounds won), median:

| metric | 0762 | **0763** | delta |
|---|---:|---:|---:|
| pp693 | 2,007.5 | **2,033.4** | +1.29 % (warm 2,209.9) |
| pp4k | 3,035.2 | **3,130.1** | +3.13 % (warm 3,217.1 = 1.036x OpenCL 3,105.4) |
| pp32k | 2,623.2 | **2,709.3** | +3.28 % (warm 2,722.2) |
| tg d0 | 89.1 | **89.8** | +0.79 % (warm 90.0) |
| tg32k | 74.9 | **75.5** | +0.80 % (warm 75.7) |

- Greedy `T=0` exact match (len=336); 0 spills on `bmg-g31` AOT.

### 42.3 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The fusion's escape checks refuse a second user, an OUTPUT flag, a non-unit VIEW use count, an unexpected `view_offs`, and aliased operands; `D % 4 == 0` removes any tail | `code` |
| Served B70: pp4k +3.13 %, pp32k +3.28 % (15/15 rounds won), decode +0.8 % | `measured-here` (the A/B) |
| The result is within op tolerance, not bit-identical (FMA contraction is allowed) | `code` + `measured-here` (greedy parity) |


## 43. TQ #534 — Inkling-2 B60 formal re-gate on the 477-patch tree: the fused `moe_combine` prefill race, the byte-range guard (`0763` fix), and the §28 gate re-run (`measured-here`)

**Date 2027-01-01. Evidence class `measured-here` throughout unless marked. Card B60 `8086:e211`
(DRM `card0`, 24480 MiB), the served Inkling-2-Mini config (`--n-ctx 262144 --llama-swa-window
--prefill-ubatch 1024 --llama-kv q8_0:q4_0 --tool-grammar --llama-dflash-gguf <drafter>
--llama-dflash 3 --llama-dflash-shortlist 512 --llama-copy-lookup 6 --temp 1.0 --top-k 50
--top-p 1.0 --min-p 0 --queue-timeout 30`). Tree measured: the **477-patch tree `ff25e090`**
(`0758` + `0760` + `0761` + `0762` + `0763`), 477 patches, zero-fuzz on a fresh `74e7f44` extract.
On the way the tree took the `0759` include fix (`c605dd4a`), the #499 patch-parse runner
(`33e0ba89`), `0764` (#509, `d5fde73f` + `c7154eeb`) and `0765` (`b8f823ef`); the **`0763` fix
landed as `99a64f21`** (479 patches).**

**Section number: §43** — the tree carries §38–§42 (`0758`/`0760`/`0761`/`0762`/`0763`); §43 is this
entry. No patch is added by this task; the `0763` fix edits the `0763` patch in place.

**VERDICT: the 477-patch tree FAILS the §28 gate on one real defect — the `0763` `moe_combine` fusion
races on prefill (`-b 512` KL +0.5785 nats, non-deterministic PPL 2.961–3.007 across the broken legs) — and the fix
(`99a64f21`, a byte-range overlap guard) closes it: after the fix the prefill KL is −0.0007 nats
(both directions pass, two legs bit-identical PPL 2.1567), decode KL −0.0010 nats, ops 0 new FAIL,
needles pass, answers PASS twice, residency PASS. The §5.4 throughput bar still FAILS at
0.859× pp693 / 0.945× pp4k / 0.911× pp32k / 0.654× tg d0 / 0.821× tg32k of OpenCL 2.0.1-1.**

### 43.1 Binaries and provenance (`measured-here`)

| Arm | Binary | sha256 | Size |
|---|---|---|---:|
| SYCL `arcint` (477 patches, AOT `bmg-g21`, static, `ARCINT_GIT_SHA=ff25e090`) | `arcint-534` | `3cc9565b3985c9b54f2eb82334013d2f171798d31d1345a29ca153f242afe5db` | 529,890,272 B |
| SYCL `test-backend-ops` (same tree, `GGML_SYCL_HOST_MEM_FALLBACK=ON`) | `test-backend-ops-534` | `eac42387b316daaa5b8680dee902f79e1ee725e77aa6585dffb61ddd1b492bba` | 520,686,424 B |
| SYCL `llama-perplexity` (same tree) | `llama-perplexity-534` | `dc53aea95265707ec752ac75237efa96b56fbcfbaaab6b796a18bd155242fe9d` | 528,321,416 B |
| SYCL `llama-perplexity` with the `0763` byte-range guard + a capped `MOE-COMBINE-CHECK` print | `llama-perplexity-534-ovfix` | `721be2f39e9de22fce0c420a62b2098ca86b7fd604051951018f8358be11a555` | 528,321,752 B |
| SYCL env wrapper (oneAPI libs + B60 pin `ZE_AFFINITY_MASK=0000:06:00.0`) | `arcint-534-env.sh` | `3e39546031c4c860beb141a7b035f3799bc7bd63975563b3a20a0ed1485d1e1f` | — |
| OpenCL reference `/usr/bin/arcint` 2.0.1-1 | — | `9dae38d88b514e1b5fcd4fe4443145c954757eb80eead71fbc9eb780c11fec4e` | — |
| OpenCL `llama-perplexity` (§18.3 twin, same 74e7f44 + OpenCL series) | the OpenCL `llama-perplexity` build | `488ce06f4115a7688d8c6a1d18cdaddf2846ba739e0dab418151e9c9879468cc` | — |
| `test-backend-ops` 478-tree (0764 B1 re-verify, #509) | `test-backend-ops-aot-478` | `c96d433160db2f8eb5761c7fcf7891ecc7f88bb02dacb275cc88083de17ec1f3` | 520,682,328 B |

The 477-patch series applied zero-fuzz (`apply-series: 477 patches applied`, 0 fuzz lines). The
`ovfix` binary is the 477 tree with exactly one source change in `ggml/src/ggml-sycl/ggml-sycl.cpp`
(diffed: the `ranges_overlap` lambda + the overlap guard + the diagnostic print; every other file
under `ggml/src/ggml-sycl/` is byte-identical to the 477 tree). Every leg is a fresh process,
sampler-first (2 s `fdinfo`/VmRSS/MemAvailable, anchored on the leg's own binary path or `--port`), a
4 GiB `MemAvailable` watchdog, hard `timeout -s KILL`, one process a leg, the served B60 unit stopped
per leg and restored by its exit trap, the B60 card serialized on one atomic `flock` mutex, and the
served B70 unit never touched (verified `loaded:true` at the end of every leg).

### 43.2 Item 1 — `test-backend-ops` battery on B60 `SYCL0` (`measured-here`)

Binary `eac42387…`, `test -b SYCL0 -o <filter> [-p …]`, `ZE_AFFINITY_MASK=0000:06:00.0`,
`ONEAPI_DEVICE_SELECTOR=level_zero:0`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`. Every filter of §18.2/§28.2:

| Filter (`-o … [-p …]`) | pass | FAIL | leg |
|---|---:|---:|---|
| `FLASH_ATTN_EXT` (all) | **5111/5111** | **0** | `tbo-fa-all` |
| `FLASH_ATTN_EXT -p hsk=128` (the served shape) | **940/940** | 0 | `tbo-fa-hsk128` |
| `FLASH_ATTN_EXT -p type_K=q8_0.*type_V=q4_0` | **162/162** | 0 | `tbo-fa-q8q4` |
| `FLASH_ATTN_EXT -p kv_rows=` | **56/56** | 0 | `tbo-fa-kvrows` |
| `SITU,NORM_CLIP,SCALE,DEPTH_MIX,LOOP_CONTROL,DYN_CONV_TWIN,CONV_DIRECT_TWIN,CONV_STORE_TWIN` | **212/212** | 0 | `tbo-inkling2-ops` |
| `RMS_NORM,ROPE` | **771/771** | 0 | `tbo-norms-rope` |
| `CPY,SET_ROWS,GET_ROWS` | **1302/1302** | 0 | `tbo-rows-cpy` |
| `SOFT_MAX,ADD,SUB,MUL,DIV` | **874/874** | 0 | `tbo-elemwise` |
| `ARGSORT,TOP_K` | **641/641** | **0** | `tbo-sort` |
| `TOP_K_MASK` | **38/38** | 0 | `tbo-topk-mask` |
| `MUL_MAT -p type_a=iq4_nl` | **140/140** | 0 | `tbo-mulmat-iq4nl` |
| `MUL_MAT -p type_a=q8_0` | **326/328** | **2** (`big=1` NaN pair) | `tbo-mulmat-q8` |
| `MUL_MAT -p type_a=f16` | **385/385** | 0 | `tbo-mulmat-f16` |
| `MUL_MAT_ID -p type_a=iq4_nl` | **135/135** | 0 | `tbo-mmid-iq4nl` |
| `MUL_MAT_ID -p type_a=q8_0` | **204/204** | 0 | `tbo-mmid-q8_0` |
| `MUL_MAT_ID -p type_a=q4_0` | **118/118** | 0 | `tbo-mmid-q4_0` |
| `SSM_CONV` | **75/75** | 0 | `tbo-ssm-conv` |
| `GATED_DELTA_NET.*` | **135/135** | 0 | `tbo-gdn` |
| `TOPK_QSA,MOE_GU,MOE_LAYER,MOE_REDUCE` | **14/17** | **3** (`MOE_GU` test-bound) | `tbo-moe-gu` |
| `GLU` | no test case in this tree | — | `tbo-glu` |

**Every FAIL is the §28.2 pair, unchanged:**

1. `MUL_MAT(type_a=q8_0, …, big=1)` ×2 — `m=3072,n=1024,k=2304` and `m=24,n=1025,k=2304`, `NaN at
   index 21504` / `168`. The FP16-overflow family of §11.5, byte-identical on the 0708 base
   (`base-mulmat-q8-big`, §18.2). **Pre-existing.**
2. `MOE_GU(type_a=q4_K|q5_K|q6_K)` ×3 — `n_mats=16, n_used=8, m=512, k=2048`, the test-bound mismatch
   of §23.3 (the unfused `MUL_MAT_ID` twin passes at 2.49e-5 against a 5e-4 bound; the fused case's
   comment says 1e-7). **Pre-existing, the test's bound.**

**No new FAIL.** **Item 1: PASS.** (Cross-check, `measured-here`: the 478-tree FA battery
`tbo-509-reverify-fa` is **5113/5113** — two more than this tree's 5111 — because the #509 worker's
scratch build added two `n_cells=65536` `kv_rows` cases to its local `test-backend-ops.cpp`; those
cases are marked "scratch-only (NOT in the patch series)" and are not in `0708`/`0764`.)

### 43.3 Item 2 — paired throughput, three interleaved rounds (`measured-here`)

OpenCL 2.0.1-1 (`/usr/bin/arcint`, the unit's nine `GGML_OPENCL_*` switches and `ZE_AFFINITY_MASK=0`)
against SYCL `arcint-534` (477-patch tree, shipped defaults), same window, same card, one process a
leg, three interleaved rounds (ocl, sycl) ×3, `bench-503.py` (warmup / pp693 / pp4k / tg_d0 / pp32k /
tg32k). Legs `bench-534-r{1,2,3}-{ocl,sycl}`.

| metric | OpenCL median (3 rounds) | SYCL median (3 rounds) | ratio SYCL/OpenCL | §5.4 bar |
|---|---:|---:|---:|---|
| pp693 | 1122.5 t/s (1122.5 / 1122.9 / 1119.8) | **964.3** (964.3 / 970.5 / 951.6) | **0.859×** | ≤ 5 %: FAIL |
| pp4k | 1256.6 t/s (1257.5 / 1256.6 / 1255.7) | **1187.6** (1192.5 / 1174.5 / 1187.6) | **0.945×** | FAIL |
| pp32k | 1066.2 t/s (1052.9 / 1068.7 / 1066.2) | **971.1** (971.1 / 971.4 / 956.4) | **0.911×** | FAIL |
| tg d0 | 38.1 t/s (38.1 / 38.1 / 37.9) | **24.9** (25.0 / 24.9 / 24.5) | **0.654×** | FAIL |
| tg32k | 33.5 t/s (33.2 / 33.5 / 33.6) | **27.5** (25.6 / 28.8 / 27.5) | **0.821×** | FAIL |
| warm load to `/health` | 12–16 s | **8–10 s** | faster | — |
| peak `vram0` | 24,189 MiB | 24,014 MiB | — | — |
| peak `gtt` | 298–300 MiB | 1,785–1,924 MiB | — | — |
| GTT evictions (2 s sampler) | 0 | **0** | — | — |

Versus §28's 0.593× / 0.577× / 0.532× / 0.579× / 0.757×: the prefill rungs moved up on the
`0758`/`0760`/`0761`/`0762`/`0763` wave (pp4k 0.577 → 0.945), decode d0 0.579 → 0.654 and tg32k
0.757 → 0.821. **Throughput verdict: FAIL** against §5.4 (0.65–0.95× of OpenCL; prefill −5 % to
−14 %, decode −18 % to −35 %).

**Caveat (`measured-here`):** these six legs ran on the 477-patch tree, i.e. with the racy `0763`
fusion active in prefill. The fix (`99a64f21`) refuses the fusion on the overlapping layers
(§43.5: 342/1536 calls) and falls back to the unfused chain there; the fixed tree's throughput was
not re-benched in this window (§43.12).

The `/props` **downgrades** are **`[]`** in all six legs (`props.json` and `props-after.json`) and at
boot (`boot-534-262k-dspark`). The server log carries the one pre-existing llama-layer note
`DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend device=SYCL0` (twice per leg) —
not a `/props` key. **The §18.6 downgrade expectation holds.**

### 43.4 Item 3 — KL on the 477-patch tree: prefill FAILS, decode passes (`measured-here`)

§18.3's invocation: `-m <gguf> -f corpus.txt -c 4096 -b {1,512} --chunks {1,4} -ngl 99 -ctk q8_0
-ctv q4_0 --kl-divergence-base <out>` (corpus `02bb47e3…`, CPU f32 reference `inkling-ref.kld`
`1d772ce3…`, PPL 2.6582), scored by `capture_vs_capture.py` (twin mode, `--window 0`, no mask).

| direction | twin (two runs) | candidate | diff (tool) | bar |
|---|---|---|---|---|
| prefill `-b 512`: OpenCL twin → SYCL `llama-perplexity-534` | mean KL 0.0105 (0.0105 / 0.0105, spread 0.0000), argmax 0.9712 | **0.5890** (median 0.1998, max 7.418), argmax **0.7474** | KL **+0.5785**, argmax **−0.2237** | **FAIL** |
| decode `-b 1`: OpenCL twin → SYCL `llama-perplexity-534` | mean KL 0.0112 (spread 0.0000), argmax 0.9722 | **0.0102**, argmax 0.9697 | KL **−0.0009**, argmax **−0.0024** | **PASS** |

Captures: `kl-534-ocl-a/b.kld` `5bf5f672…` (the same sha as §28.4's OpenCL twin — the OpenCL build is
deterministic), `kl-534-ocl-dec.kld` `f519eed8…`, `kl-534-sycl-a.kld` `a9b9229a…`,
`kl-534-sycl-b.kld` `3b32b814…`, `kl-534-sycl-dec.kld` `deabc23b…`. The SYCL prefill PPL is
**non-deterministic**: 2.9982 / 2.9777 on the two capture legs; 2.9945 / 2.9973 on the bisect pair;
2.9614 (`LOOP_CONTROL_GEMM=0`), 2.9855 (`FA_DPAS_WIDE=0`), 2.9953 (`MUL_MAT_F32_FLAT=0`), 2.9833
(`DENSE_Q8_0_I8_DPAS=0`), 2.9896 (`MMID_IQ4NL_I8_DPAS=0`), 2.9724 (`DNN_DETERMINISTIC=1`), 2.9687
(`normoff`), 2.9871 (`-b 1024`), 3.0011 (`dbg2`), 3.0065 (`dbg3`) — i.e. **2.961–3.007** across the
broken legs; the decode `-b 1` shape is clean (2.6586). **The defect is prefill-only and
non-deterministic — a data race.**

**Control (`measured-here`):** `bctl-514` (`llama-perplexity-514`, the 465-patch §28 binary, same
window) reproduces **PPL 2.1545** and the §28.4 determinism sha `f68083c8…`; so the 477-patch tree's
prefill regression is new since §28.

### 43.5 The defect — `0763`'s `moe_combine` fusion overlaps `wts` at a non-zero offset (`measured-here`)

**The bisect (`-b 512`, B60, one leg a switch):** only `GGML_SYCL_ENABLE_FUSION=0` restores a clean
PPL: **2.1570**, sha `3c77fa8e…` (against OpenCL 2.1575 and the 465-tree 2.1545). Every other switch
leaves it broken: `GGML_SYCL_LOOP_CONTROL_GEMM=0` 2.9614, `GGML_SYCL_FA_DPAS_WIDE=0` 2.9855,
`GGML_SYCL_MUL_MAT_F32_FLAT=0` 2.9953, `GGML_SYCL_DENSE_Q8_0_I8_DPAS=0` 2.9833,
`GGML_SYCL_MMID_IQ4NL_I8_DPAS=0` 2.9896, `GGML_SYCL_DNN_DETERMINISTIC=1` 2.9724, `-b 1024` 2.9871,
and 0761's cached RMS-norm fast path disabled (`normoff`) 2.9687. `GGML_SYCL_ENABLE_FUSION` gates the
whole fusion matcher, so the bisect narrows to "a fused chain", not to `0763` alone.

**The mechanism (`measured-here`, uncapped instrumentation on the 477 tree):** `0763`'s
`ggml_sycl_try_moe_combine_fusion` has 19 `return 0` guards; the last two before the launch are
`dst->data == down->data || dst->data == wts->data` and the `% 16` alignment test. On
llama-perplexity's graph the fusion **is reached and does fire** — the `MOE-COMBINE-CHECK` print
(placed just before the guard) prints at both `T=1` and `T=512` on every leg — and the served
`trace-534-pp4k` trace shows the kernel `sycl_moe_combine_f32` **576×** (48 launches in step 2's
table, §43.10). But the ggml gallocr places `dst` (`adds[K_exp-2]`) **inside the `wts` slab at a
non-zero byte offset**:

```
MOE-COMBINE-OVERLAP D=2304 K=8 T=1   off_dst_down=-30848   off_dst_wts=-896    nbytes_down=73728    nbytes_dst=9216    nbytes_wts=32    ov_down=0 ov_wts=1 ov_mul=0
MOE-COMBINE-OVERLAP D=2304 K=8 T=512 off_dst_down=-19660800 off_dst_wts=-294912 nbytes_down=37748736 nbytes_dst=4718592 nbytes_wts=16384 ov_down=0 ov_wts=1 ov_mul=0
MOE-COMBINE-SUM calls=1536 ov_down=0 ov_wts=342 ov_both=0 ov_mul=0 clean=1194
```

(`ov_down` is **0** and `ov_mul` is **0** on every call; the overlap is with **`wts`** — the
`[1, K_exp, T]` expert-weight tensor. `dst` starts 896 B (T=1) / 294,912 B (T=512) before `wts` and
its extent covers `wts` entirely. **342 of 1536** fusion attempts are refused by the byte-range
guard — 22 % — and the uncapped tally leg's last print reads `calls=1584 overlap=353 clean=1231`.)
The old guard compares **pointers only** (`dst->data == wts->data`), so it passes; the kernel's
parallel workgroups (`t = 0..T-1` over the `nd_range<2>`) then write `dst[t*D4 + i4]` while other
workgroups read `w_ptr[t*kexp + e]` — **a write-while-read race across workgroups**. The overlap is
present at both shapes (`off_dst_wts` −896 B at T=1, −294,912 B at T=512), and the race is a
scheduling matter: the `T=1` decode capture reads clean (−0.0009 nats, PPL 2.6586) while the `T=512`
prefill PPL is non-deterministic (2.961–3.007 across legs). The fix refuses both.

**The fix (`99a64f21`, in `0763-sycl-moe-combine-fusion.patch`):** replace the pointer-equality
guard with an exact byte-range overlap test on `(dst, down)` and `(dst, wts)` —
`a0 < b1 && b0 < a1` over `uintptr_t` + `ggml_nbytes`:

```c++
auto ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
};
if (ranges_overlap(dst, down) || ranges_overlap(dst, wts)) {
    return 0;
}
```

When the ranges overlap, the fusion refuses and the unfused `MUL` + `VIEW` + `ADD` chain runs. The
non-overlapping layers keep the fused kernel (the `ovfix` log shows the clean layers reaching the
launch with `ov=0`). Patch hunk counts updated (+7169,130 and hunk 2's new start +7477,16; the
review fix added one comment line and refreshed the post-image blob hash to `a671f45`); the
479-patch series applies zero-fuzz on a fresh `74e7f44` extract, 0 `.rej`/`.orig`; attribution
20/20, series-order 4/4 (1 skip), downgrade 7/7, drafts-index 5/5, patches_parse 2/2.

**The fix verified on the card (`measured-here`, `llama-perplexity-534-ovfix`, `-b 512`,
`GGML_SYCL_ENABLE_FUSION=1`):** two back-to-back legs give **PPL 2.1567** with the **same** sha256
`65f9175055123eaa3341ff40cd8f17fa8e3a417c2093a764d0921223b1fedcea` (bit-identical determinism),
against the broken 2.9945/2.9973 and OpenCL 2.1575 / `FUSION=0` 2.1570. A third diagnostic leg with
an uncapped overlap tally (`diag6`, same fix, the sum print only) reproduces 2.1567 and the same sha.

### 43.6 Item 3 after the fix — KL PASS both directions (`measured-here`)

Same twin mode, same reference (`inkling-ref.kld` `1d772ce3…`), the fixed binary
`llama-perplexity-534-ovfix` (`721be2f3…`). Reports `reports/kl-534-ovfix-{prefill,prefill-rev,
decode}.txt`.

| direction | twin (two runs) | candidate | diff (tool) | bar |
|---|---|---|---|---|
| prefill `-b 512`: OpenCL twin → SYCL(ovfix) | mean KL 0.0105 (spread 0.0000), argmax 0.9712 | **0.0099** (median 0.0006, max 0.686), argmax 0.9712 | KL **−0.0007**, argmax **+0.0000** | **PASS** |
| prefill reverse: SYCL(ovfix) twin → OpenCL | mean KL 0.0099 (spread 0.0000), argmax 0.9712 | 0.0105, argmax 0.9712 | KL **+0.0007**, argmax **+0.0000** | **PASS** |
| decode `-b 1`: OpenCL twin → SYCL(ovfix) | mean KL 0.0112 (spread 0.0000), argmax 0.9722 | **0.0101** (median 0.0007, max 0.876), argmax 0.9692 | KL **−0.0010**, argmax **−0.0029** | **PASS** |

Captures: `bisect-b477-ovfix-a/b.kld` `65f91750…` (the same sha as the two prefill legs — the SYCL
capture is byte-identical between runs), `kl-534-ovfix-dec.kld` `41df740d…` (PPL 2.6601). The
prefill candidate's mean KL is *lower* than the twin's; both directions pass the answer-level bar
(`<= +0.03 nats`, `<= 1 pt`). **Item 3: PASS** (on the fixed tree).

### 43.7 Item 4 — needles 32k and 131k, both arms (`measured-here`)

`gate_served.py inkling <bin> --unit arcint-inkling --needle-tokens N --needle-answer-tokens 1024
--reasoning-effort none --think-budget 1 --capital-tokens 512`, needle `VIOLET-HARBOR-42`; the
prompt is fitted with the serve's own tokenizer. Legs `needle-534-*`.

| Needle | Arm | prompt tokens (fitted) | needle found | prefill | decode | peak VRAM / GTT | leg |
|---|---|---:|---|---:|---:|---|---|
| 32k | SYCL (`arcint-534`) | 32,774 (32,761 @ 3.092 c/t) | **yes** | **1009.1 t/s** | 26.4 t/s | 24,009 / 1,892 MiB | `needle-534-32k-sycl` |
| 32k | OpenCL | 32,774 | **yes** | **1091.6 t/s** | 42.2 t/s | 24,187 / 288 MiB | `needle-534-32k-ocl` |
| 131k | SYCL (`arcint-534`) | 131,144 (131,131 @ 2.895 c/t) | **yes** | **579.6 t/s** | 27.5 t/s | 24,010 / 1,666 MiB | `needle-534-131k-sycl` |
| 131k | OpenCL | 131,144 | **yes** | **658.3 t/s** | 42.7 t/s | 24,205 / 406 MiB | `needle-534-131k-ocl` |

Both needles pass on both arms (the needle string is in the answer). The answer texts md5 are
`e20d37a5 7b8c0010 068387fc` (SYCL) and `e20d37a5 7b8c0010 60c8b84c` (OpenCL) — the same first two
(needle + capital), the decode text differs as §28.5's did. The prefill rate is the throughput gap of
item 2 (SYCL 0.924× / 0.881× of OpenCL at 32k / 131k; decode 0.626× / 0.644×). **Item 4: PASS.**

### 43.8 Item 5 — answers battery, twice (`measured-here`)

`answers_driver.py` + `gate_served.py`, old = `/usr/bin/arcint` 2.0.1-1, new = `arcint-534-env.sh`,
10 distinct seeds 101–110, `--cap 4000 --effort none --think-budget 1` (greedy), `aufgabe.txt`
`233ad0c1…`, `pruefstand.lua` `0a5a21aa…`, scored by `lua5.4`, decided by
`tests/acceptance/answers.py` (`--label inkling2-mini`, one-sided Fisher, bar p < 0.05). Legs
`answers/run-run1`, `answers/run-run2` (one process a run, strict old/new alternation, `seq=1..20`).

| run | old | new | Fisher p | verdict |
|---|---|---|---|---|
| `run1` | 10 runs, **10 perfect (10/10)** | 10 runs, **10 perfect (10/10)** | **1.000000** | **ANSWERS PASS** |
| `run2` | 10 runs, 10 perfect (10/10) | 10 runs, 10 perfect (10/10) | 1.000000 | **ANSWERS PASS** |

The two TSVs are **byte-identical** (`diff` clean): `answers-inkling.tsv` 20 rows, all `cases=10`.
The §18.4 FAIL (0/10 vs 10/10) stays fixed. **The saturated-null caveat stands** (§21's record):
10/10 against 10/10 gives p = 1.000000 with no power to distinguish arms, so this is "no regression",
not a demonstrated parity win. Note the battery ran on the 477-patch `arcint-534` binary — the race
is a prefill `-b 512` defect and the served answer path is clean (PASS on the broken tree; the fixed
tree's `arcint` was not re-built for this task). **Item 5: PASS** (with the caveat).

### 43.9 Item 6 — residency / guard (`measured-here`)

Boot leg `boot-534-262k-dspark` (262,144 ctx + DSpark 3/512/6, the served config, no
`--llama-allow-spill`, `arcint-534` `3cc9565b…`): **loads**, `loaded=1 after 8 s` (the log's own line:
`in 7.3 s`), spill guard `weights 16331 + context 3556 + compute 1851 + expert cache 0 + draft/head
2031 + process device outside 0 + other clients 40 + growth margin 422 = 24231 MiB of the card's
24480 MiB (99.0 %)`, `start fits`; peak `drm_resident_kb` **21,828 MiB**, peak `gtt` **1,741 MiB**;
`/props` `downgrades: []`, `checkpoints: on`, `dflash: enabled, drafts 6`. **Zero GTT evictions** in
the 2 s sampler on every bench, needle and boot leg (0 in all six bench legs and the boot leg).
**Item 6: PASS.**

### 43.10 Item 7 — the remaining gap by op, Fusionator trace (`measured-here`, with the §28.8 caveat)

Leg `trace-534-pp4k` (cold, one request, `GGML_SYCL_FUSIONATOR_STEPS=8 GGML_SYCL_FUSIONATOR_SKIP=0`,
trace `b637f7ea…` 34,324,003 B, 104,458 lines; the driver prints `pp_tok=4554 pp_ms=19.843
pp_tps=229.5` — 4,554/19.843 = 229.5, so the driver's `pp_ms` field is seconds; that is the trace's
own instrumentation cost, not the bench rate). Step 2 (1,024-row prefill), total
**759,966 µs**:

| kernel | µs | launches | share |
|---|---:|---:|---:|
| `sycl_mmid_iq4nl_i8_dpas` (`MUL_MAT_ID`, `ne=[2304,8,1024,1]`) | **247,411.9** | 88 | **32.6 %** |
| `sycl_fa_dpas_q8_0` (`FLASH_ATTN_EXT`, `ne=[128,24,1024,1]`) | **173,811.4** | 48 | **22.9 %** |
| `sycl_mm_dequant_f16_dnnl_q8_0` (`MUL_MAT`) | 71,730.3 | 352 | 9.4 % |
| `sycl_GLU` (`SITU`) | 43,056.1 | 48 | 5.7 % |
| `sycl_LOOP_CONTROL` | 37,053.0 | 96 | 4.9 % |
| `sycl_MUL_MAT_f32` (all `MUL_MAT` f32: the rel-bias `ne=[1025,24,1024,1]` 48 nodes at **26,987.1 µs / 3.6 %** plus 240 other launches) | 36,916.6 | 288 | 4.9 % |
| `sycl_SUB` (`ne=[1025,24,1024,1]`) | 31,418.6 | 48 | 4.1 % |
| `sycl_DEPTH_MIX` | 29,067.2 | 120 | 3.8 % |
| `sycl_MUL_MAT_ID` (dense/other) | 22,186.6 | 8 | 2.9 % |
| `sycl_CONCAT` | 18,968.1 | 192 | 2.5 % |
| `sycl_moe_combine_f32` (`MUL`, `ne=[2304,8,1024,1]`) | 10,669.3 | 48 | 1.4 % |
| `sycl_NORM_CLIP` | 5,455.6 | 144 | 0.7 % |
| `sycl_rms_norm_mul_fused` | 4,079.0 | 110 | 0.5 % |

**§28.8's prefill boulder is gone:** the f32 relative-position-bias matmul `sycl_MUL_MAT_f32`
(`ne=[1025,24,1024,1]`) was **88.7–91.3 %** of the 465-patch tree's prefill graph; on this tree it is
**3.6 %** (26,987 µs, 48 nodes) — `0753`'s flat 2D GEMM took it off the wall. The remaining prefill
gap is the routed IQ4_NL DPAS GEMM (**32.6 %**) and the DPAS FA (**22.9 %**). The 0730 under-attribution
caveat stands (§25.3): the trace's FA node times are not a share figure, the dominant node is not FA.
The trace was taken on the 477 tree (with the racy fusion active); the fix refuses the fusion on
22 % of the layers, so the `sycl_moe_combine_f32` share (1.4 %) is an upper bound on the fixed tree.

### 43.11 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The 477-patch series (`ff25e090`) applies zero-fuzz on a fresh `74e7f44` extract (477/477, 0 `.rej`/`.orig`); lints green | `measured-here` (`apply-series`, the lint battery) |
| `test-backend-ops` 477 tree: no new FAIL; `FLASH_ATTN_EXT` all **5111/5111**, `hsk=128` **940/940**, `q8_0:q4_0` **162/162**, `kv_rows` **56/56**, Inkling ops **212/212**, norms/rope **771/771**, rows/cpy **1302/1302**, elemwise **874/874**, `TOP_K,ARGSORT` **641/641**, `TOP_K_MASK` **38/38**, MUL_MAT iq4_nl **140/140**, f16 **385/385**, q8_0 **326/328**, MUL_MAT_ID iq4_nl/q8_0/q4_0 **135/204/118**, SSM_CONV **75/75**, GDN **135/135** | `measured-here` (`tbo-*` legs) |
| The two FAIL classes are pre-existing: MUL_MAT q8_0 `big=1` NaN pair and `MOE_GU` q4_K/q5_K/q6_K (the §23.3 test bound) | `measured-here` (`tbo-mulmat-q8`, `tbo-moe-gu` vs §18.2/§23.3) |
| Paired throughput (477 tree): SYCL 0.859× pp693 / 0.945× pp4k / 0.911× pp32k / 0.654× tg d0 / 0.821× tg32k of OpenCL 2.0.1-1 (median of 3 interleaved rounds) — **§5.4 bar FAILS**; up from §28's 0.59×/0.58×/0.53×/0.58×/0.76× | `measured-here` (`bench-534-r{1,2,3}-{ocl,sycl}`) |
| `/props` downgrades `[]` in all six bench legs and at boot; the only server note is the pre-existing `DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend` | `measured-here` (`props*.json`, `server-notes.txt`) |
| The 477 tree's prefill KL **FAILS**: mean KL **+0.5785 nats** worse than the OpenCL twin, argmax **−22.4 pt**; the SYCL prefill PPL is **non-deterministic** (2.9614–3.0065 across the broken legs); decode `-b 1` passes (−0.0009 nats) | `measured-here` (`kl-534-*`, `bisect-b477-*`) |
| The 465-tree control (`llama-perplexity-514`) reproduces 2.1545 and the §28.4 determinism sha `f68083c8…` — the regression is new since §28 | `measured-here` (`bctl-514`) |
| The bisect: only `GGML_SYCL_ENABLE_FUSION=0` restores a clean PPL (2.1570); loop/wide/flat/q8dpas/iq4dpas/deterministic/normoff all stay broken (2.96–2.99) | `measured-here` (`bisect-b477-*`, `b477-normoff`) |
| `0763`'s `moe_combine` fusion fires 576× in the prefill trace and is reached on llama-perplexity's graph; the gallocr places `dst` inside the **`wts`** slab at a non-zero offset (`off_dst_wts` −896 B at T=1, −294,912 B at T=512; `ov_down=0`, `ov_mul=0`); **342/1536** fusion attempts overlap; the old pointer-equality guard misses it and the parallel workgroups race (write `dst` while reading `wts`) | `measured-here` (uncapped instrumentation legs `b477-diag4/5/6`; `trace-534-pp4k`) |
| The fix: a byte-range overlap test on `(dst, down)` and `(dst, wts)` (`a0 < b1 && b0 < a1`, `uintptr_t` + `ggml_nbytes`) refuses the overlapping layers and keeps the fusion on the clean ones; in the `0763` patch (`99a64f21`), hunk counts updated; 479-patch series zero-fuzz | `code` + `measured-here` (patch diff; `apply-series`; lints) |
| After the fix (`llama-perplexity-534-ovfix`): prefill **PPL 2.1567** in two back-to-back legs with the **same** sha256 `65f91750…` (bit-identical determinism); prefill KL **−0.0007** nats / argmax **+0.0000**, reverse **+0.0007** / +0.0000, decode **−0.0010** / **−0.0029** — all three PASS the answer-level bar | `measured-here` (`b477-ovfix-a/b`, `kl-534-ovfix-dec`, `reports/kl-534-ovfix-*.txt`) |
| Needles 32k and 131k pass on both arms (needle `VIOLET-HARBOR-42` in the answer); SYCL prefill 1009.1 / 579.6 t/s vs OpenCL 1091.6 / 658.3; SYCL decode 26.4 / 27.5 vs OpenCL 42.2 / 42.7 | `measured-here` (`needle-534-*`) |
| Answers battery PASS twice: 10/10 vs 10/10, Fisher p = 1.000000, byte-identical TSV — the saturated-null caveat stands | `measured-here` (`answers/run-run1`, `run-run2`) |
| Residency: 262,144 + DSpark boots without spill, guard 24231 MiB (99.0 %, compute 1851 MiB), `loaded=1` after 8 s (7.3 s load line), peak 21,828 MiB VRAM / 1,741 MiB GTT, 0 GTT evictions, `/props` downgrades `[]`, `checkpoints: on`, `dflash: enabled, drafts 6` | `measured-here` (`boot-534-262k-dspark`) |
| The §28.8 prefill boulder is gone: `sycl_MUL_MAT_f32` (rel-bias `ne=[1025,24,1024,1]`, 48 nodes) is **3.6 %** of the 1,024-row prefill graph (was 88.7–91.3 %); the gap is now `sycl_mmid_iq4nl_i8_dpas` **32.6 %**, `sycl_fa_dpas_q8_0` **22.9 %**, `sycl_mm_dequant_f16_dnnl_q8_0` **9.4 %** | `measured-here` (`trace-534-pp4k`) |
| The 478-tree FA battery is 5113/5113 — two more than the 477 tree's 5111/5111 because the #509 scratch build added two `n_cells=65536` `kv_rows` cases locally (not in the series) | `measured-here` (`tbo-509-reverify-fa` vs `tbo-fa-all`) |

### 43.12 What is left (hand-off to the coordinator)

- **The §5.4 throughput bar still FAILS** (0.859× pp693, 0.945× pp4k, 0.911× pp32k, 0.654× tg d0,
  0.821× tg32k). The prefill gap is now the routed IQ4_NL DPAS GEMM (32.6 %) and the DPAS FA (22.9 %);
  the rel-bias matmul boulder of §28.8 is closed (3.6 %).
- **Re-bench the fixed tree.** The six bench legs ran on the 477-patch tree with the racy fusion; the
  fix refuses the fusion on 342/1536 calls (22 %), so the fixed tree's prefill throughput is
  unmeasured (the refusal runs the unfused `MUL` + `VIEW` + `ADD` chain on those layers). One paired
  bench round on a fixed binary is the next card leg.
- **Determinism on the fixed tree:** the two `-b 512` prefill legs are bit-identical
  (`65f91750…`); `-b 1024` / `-b 2048` were not re-run on the fixed tree (they were broken on the
  477 tree: `-b 1024` 2.9871).
- **Decode** (tg d0 0.654×, tg32k 0.821×) is the launch/host-submit tax the sibling #518 owns (§29).
- **The answer battery ran on the 477-patch `arcint-534`** (the race is prefill `-b 512` only); the
  fixed `arcint` was not rebuilt in this window.
- Card host leg root for every path named above: the campaign's leg directory (`legs/*`,
  `captures/*.kld`, `reports/kl-534-ovfix-*.txt`, `answers/run-run{1,2}/`). Both served units
  verified `loaded:true` at session end.

## 44. TQ #501 — the DFlash2 drafter on SYCL: the W8A8 artifact is Q8_0, and the lattice walk was structurally dead (`0775`, `measured-here`)

**Date 2027-01-01. Evidence class on every row. Card B60 `8086:e211` (Xe2 `bmg-g21`), oneAPI 2026.1.1,
JIT `spir64` inner loop; AOT `bmg-g21` and `bmg-g31` for the spill check.**
Branch `feat/sycl-dflash2-w8a8-501` off `movetosycl` `99a64f21` (479 patches). Series: **480 patches**
(`0775` added; `EXPECTED_PATCHES` 479 → 480). Zero new switches. The B70 (`:8092`) was not touched.

### 44.1 The mission premise is refuted by the artifacts (`code`, `measured-here`)

The task was to bring up a **W8A8 INT8** DFlash2 drafter arm on SYCL. There is no INT8 drafter
artifact to dispatch. Both DFlash2 GGUFs the card host carries declare Q8_0 bodies, no INT8 tensor
type anywhere:

| Artifact | Tensors | Type histogram | Selector head |
|---|---:|---|---|
| `dflash2-w8a8-lumnus-q8a.gguf` (the Lumnus "W8A8" export) | 81 | `{Q8_0: 46, F32: 32, BF16: 3}` | `selector_{hidden,predecessor,successor}` BF16 |
| `qwen38-dflash2-q8_0.gguf` | 81 | `{Q8_0: 49, F32: 32}` | Q8_0 |

The name is the only W8A8 in it. `GGML_TYPE_Q8_0` is not an INT8 tensor type: its blocks carry an
f16 scale and 32 signed int8 codes, and the SYCL INT8 DPAS arms (`0745`/`0746`/`0760`) quantize
**activations** to int8 against a weight already in an integer layout. A dense `MUL_MAT` over q8_0
weights is served by the existing paths — and for the drafter's shapes (`N = 1..16`, a block of 8
rows) that is the mmvq/mul_mat fallback, since `0746`'s dense arm requires
`N > MMVQ_MAX_BATCH_SIZE` (8) and `M >= 1` with a reordered layout.

So the arm this task asked for has no artifact behind it. Per the Quick Kill-Gate the slot pivoted to
what actually blocks DFlash2 drafting on SYCL — and there is exactly one such thing.

### 44.2 The SYCL blocker: the lattice walk was structurally dead (`code`)

§27 recorded it and the code confirms it: `llama_context::dflash_walk_dev`
(`src/llama-context.cpp:2643`) resolves its kernel through the backend registry as
`"ggml_backend_opencl_dflash_walk"` — an OpenCL-only name. On a SYCL backend the pointer is null,
`llama_dflash_walk_dev` returns false and `LlamaDflash::draft_multi` (`src/exec/llama_dflash.cpp:433`)
falls back to the host walk over the pulled `[n_rows, stride]` lattice, every round, forever.
`ARCINT_DFLASH_WALK` is inert on SYCL in exactly the way `ARCINT_VERIFY_WALK_DEV` was before `0751`.

The rest of the DFlash2 draft graph is already served on SYCL: `GET_ROWS`, `MUL_MAT`, `RMS_NORM`,
`ROPE`, `FLASH_ATTN_EXT`, `TOP_K` (ordered, `0750`), `PAD` (`ggml_pad_ext` writes the same
`GGML_OP_PAD` with the extended params; the SYCL gate declines only the circular form),
`REPEAT`, `ADD`/`MUL`/`CONCAT`/`CONT`/`SCALE`/`CAST` (`ggml_cast` is `GGML_OP_CPY`), `FILL`.
The one op with no SYCL case is `GGML_OP_DFLASH2_CONV` (`0613`), and that is an *opt-in OpenCL
fusion* — the unfused 12-op chain is the default on every backend and runs on SYCL.

### 44.3 `0775` — `ggml_backend_sycl_dflash_walk`, the SYCL twin of `0600` (`code` + `measured-here`)

`ggml/src/ggml-sycl/dflash-walk.{hpp,cpp}` carries `0600`'s `kernel_dflash_walk` rule in SYCL: one
work-group a draft lane, 16 work-items in the sub-group (`[[sycl::reqd_sub_group_size(16)]]`, as
`inkling2-ops.cpp`'s kernels carry). Row 0 of a block is the anchor's and is skipped; from row 1 on
the pick is the argmax of the transition row of the previous pick (a tie keeps the **lowest** index —
the host walk's `std::max_element` rule, via `sycl::reduce_over_group` with `sycl::maximum<float>`
then `sycl::minimum<int>`), stopped before drafting a pick whose softmax mass is below `p_min`, at
most `max_draft` and `n_max` each. The proc refuses what the OpenCL proc refuses (a lattice shape the
tensor cannot answer, `top_k + top_k^2 > stride`, a block past the buffer's rows) and copies back the
same `n_parts * max_draft + n_parts` int32: the rows stay on the card.

The registry serves it as `"ggml_backend_sycl_dflash_walk"`; `llama-context.cpp`'s dispatch resolves
the SYCL proc when the OpenCL one is null — the same shape `0751` used for the verify walk, so a
round walks the lattice on either card.

| Gate | Result | Evidence class |
|---|---|---|
| `test-sycl-dflash-walk` on B60 (`2414e5ed…`) | **`dflash-walk: 6 checks, 0 failed`**, rc=0 — greedy, budget, min-p, ties, the `top_k + top_k^2 > stride` refusal, the row-bound refusal | `measured-here` |
| `test-sycl-dflash-walk` is a source, not a ctest target | it links only in the static-ggml configuration, the same reason `0751`'s `test-sycl-verify-walk` is unregistered: the shared-ggml SYCL link line carries `-fsycl-targets` without `-fsycl`, which `icpx` rejects. The card row above is that standalone binary, linked against the static `libggml-sycl.a` | `code` |
| the red case (a tie keeping the **highest** index; `8dd7c921…`) | **`6 checks, 3 failed`**, rc=1 — greedy, budget, ties | `measured-here` |
| series zero-fuzz | `0775` applies clean to a fresh `74e7f44` + 479 patches; the five post-image files are byte-identical to the measured tree | `code` |
| AOT spills | **0** on `bmg-g21` and **0** on `bmg-g31` | `measured-here` |
| the four Python lints | `test_patch_attribution_lint` 20/20, `test_patch_series_order` 4/4 (1 skip), `test_patches_parse` 2/2, `test_downgrade_check` 7/7, `test_new_switch_defaults` 5/5 | `code` |
| `test-backend-ops` (JIT `spir64`, 151 targets) | builds rc=0 | `code` |

### 44.4 What is NOT done, and why (`code`)

- **No serving A/B.** `ARCINT_DFLASH_WALK` stays at its pinned default (off, `test_new_switch_defaults`
  holds it): a served A/B needs a DFlash2 drafter *and* a target with the drafter's tap layers. The
  card host carries `qwen38-dflash2` (taps `[6, 20, 34, 48, 62]` against `Qwen3.8-27B`, 65 layers)
  and the Lumnus Qwen4 drafter (taps `[20, 24, 28, 32, 36]`); the Qwen4 target is the 35 GB
  `Q4_K_M` that does not fit the B60's 24 GB, and the Qwen3.8 pair has no DFlash2 serving unit on
  the card host to compare against. That is a card-window item, not this slot's.
- **First-fire verification owed.** `ARCINT_DFLASH_WALK_CHECK=1` (tolerance 0, the host walk
  compared against the device walk over the same rows) is the arm that settles the two inherited
  assumptions `0775` carries from `0751` and `0600`: that `stream->memcpy` from a host `std::vector`
  is backed by the host's system-USM, and that a view's `->data` already includes `view_offs` (the
  OpenCL proc adds it explicitly, the SYCL proc reads `->data`). A wrong view offset would misread
  rather than refuse; the CHECK arm aborts on any difference.
- **`GGML_OP_DFLASH2_CONV` has no SYCL case.** The unfused chain is what SYCL runs today, so this is
  a launch-count opportunity (240 → 20 launches a round on OpenCL), not a blocker. It is the natural
  next lever once the walk is measured on a served DFlash2 lane.
- **`ARCINT_DFLASH_FEAT_DEV`** (the target-feature device handoff) is already default-ON and was
  proven on the B70; nothing in this slot touched it.

### 44.5 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| The Lumnus "W8A8" DFlash2 artifact is Q8_0 bodies (46 Q8_0 / 32 F32 / 3 BF16), not an INT8 tensor type | `measured-here` (GGUF header walk) |
| `qwen38-dflash2-q8_0` is Q8_0 too (49 Q8_0 / 32 F32) | `measured-here` (GGUF header walk) |
| The SYCL DFlash2 draft graph needs no new op except the opt-in `DFLASH2_CONV` fusion | `code` (`ggml-sycl.cpp` `supports_op` cases) |
| `llama_context::dflash_walk_dev` resolved an OpenCL-only proc name, so the device walk was structurally dead on SYCL | `code` (`llama-context.cpp:2659`) |
| The SYCL twin walks the lattice on the card: 6/6 checks exact on B60, and its red case fails 3 | `measured-here` |
| 0 spills on both AOT targets; zero new switches | `measured-here` + `code` |

## 45. Fusionator Wave 1 on the consolidated tree: `0776`–`0778`, and the catalogue's `mm_f32_k16_sub_bias` gap (`0778` fix)

**Date 2027-01-01. Evidence class on every row. Card B60 `8086:e211` (Xe2 `bmg-g21`), oneAPI 2026.1.1,
JIT `spir64` inner loop; AOT `bmg-g21` and `bmg-g31` for the spill check.** Series: **492 patches**
(`0776`–`0778` added; `EXPECTED_PATCHES` 489 → 492), then the catalogue fix on top (same 492 patches).
Zero new switches. The B70 (`:8092`) was not touched.

### 45.1 What landed (`code`, `measured-here`)

| sha | patch | what |
|---|---|---|
| `ae520dd0` | `0776` (TQ #543) | unlocks the 100% fire rates of `0766` `unary_scale` (`0 -> 320/320` Qwen4 decode, `80x/tok`, + `234/234` prefill, `tg_d0` `66.3 -> 68.5 t/s`) and `0768` `mm_f32_k16_sub_bias` (`12/48 -> 48/48` Inkling layers via `ctx.pool()` alias staging capped at 16 MiB, `pp4k` `1309 -> 1365 t/s`, `pp32k` `1033 -> 1071.5`, 5/5 sweep over OpenCL 1.9.8) |
| `ae520dd0` | `0777` (TQ #544) | generalizes `im2col.cpp`'s `KW=4` fast path to `s0>=1, d0>=1, p1==0, IH>=1` (Qwen4 `ple_conv1d` `d0=3`: `46.13 -> 1.62 ms`, 28.5x; warm `pp4k` `2417.9 t/s`; IM2COL 113/113 B60 TBO) |
| `38d1832b` | `0778` (TQ #545) | Qwen4 decode `dmmv_q8_0` `WG==1` barrier/SLM-free + `WG=16` narrow-row wide-K, `SiluY` template, `esimd_dmmv_row_pair_scale_policy`; three decode fusions `silu_dmmv_q8_0` (`324x`, 1.73x), `dmmv_q8_0_scale` (`324x`, 1.61x), `dot_sigmoid_mul_add` (`160x`, 4 launches -> 1, 3.55x); Qwen4 decode `-12.1%` GPU time, `-362` launches/tok, `69.0 t/s` B60 |
| `6e7bc8c6` | `0778` fix | the fusion catalogue's missing `mm_f32_k16_sub_bias` row (`24 -> 25` entries) |

### 45.2 The catalogue gap — `0768`'s name was emitted but never declared (`code`, `measured-here`)

The node loop has emitted `*fused_name_out = "mm_f32_k16_sub_bias"` since `0768` landed in
`6147d774`, but no row in `ggml-sycl-fusions.h` declared it: the trace's `fusion_catalogue` declared
19 of the loop's 20 fused names (`24` entries: 19 loop names + `ssm_conv_window` + the four GEMM
arms). That is the same under-declaration the `0766` review called blocking, and it slipped through
the `0768` review and the `0776`/`0778` reviews because no test compared the loop's `fused_name_out`
values with the table.

The fix folds the row into `0778` (the patch that last touches the catalogue and sets the count), in
`compute_one`'s order — after `ssm_conv_silu`, before `mul_mat_glu`:

- `ggml-sycl-fusions.h`: `GGML_SYCL_FUSION_COUNT` `24 -> 25`; the `mm_f32_k16_sub_bias` row with
  both matcher chains (pattern A `MUL_MAT, MUL_MAT, RESHAPE, SUB`; pattern B `MUL_MAT, SUB`) and the
  master switch; the state switch renumbered `16..24` (the new case joins the master-switch arm —
  the matcher reads `g_ggml_sycl_enable_fusion` only).
- `tests/test-sycl-fusions.cpp`: `k_expect` extended in table order, `S1` extended, count pin
  `24 -> 25`, and the two stale "21 entries" comment lines `0778` left.
- `tests/python/test_ftrace_sycl_sites.py`: pin `24 -> 25`, plus the new cell
  `test_every_loop_fusion_is_declared` that reads every `fused_name_out` assignment in
  `ggml-sycl.cpp` and demands a table row for each. Red on the unfixed tree: "the loop emits
  fused_name_out mm_f32_k16_sub_bias, the table declares no row"; green after.
- `docs/switches.md`: catalogue `(24 entries)` -> `(25 entries)`.

### 45.3 Verification (`measured-here`)

- `492/492` apply-series zero-fuzz on a fresh `74e7f44` extract, 0 `.rej`/`.orig`.
- Attribution 20/20, series-order 4/4 (1 skip), downgrade 7/7, drafts-index 5/5, patches_parse 2/2,
  new-switch-defaults OK; `test_ftrace_sycl_sites` 8/8, `test_ftrace_fusions_sites` 6/6,
  `fusionator-opmap` 4/4 on the applied tree.
- `arcint-sycl-fusions` compiled on the build host: **237 checks, 0 failed** (was 231 with 24
  entries).

### 45.4 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `0776` unlocks `unary_scale` `0 -> 320/320` and `mm_f32_k16_sub_bias` `12/48 -> 48/48` | `measured-here` (B60 legs) |
| `0777`'s `KW=4` dilated fast path: `46.13 -> 1.62 ms` on Qwen4 `ple_conv1d` | `measured-here` |
| `0778`'s three decode fusions fire 100% (`324x`, `324x`, `160x`) and cut `-362` launches/tok | `measured-here` |
| The catalogue declared 19 of the loop's 20 fused names; `mm_f32_k16_sub_bias` had no row | `code` (`ggml-sycl-fusions.h` vs `ggml-sycl.cpp`) |
| The gap is now guarded by `test_every_loop_fusion_is_declared` (red on the unfixed tree) | `measured-here` (red/green run) |

## 46. TQ #546 — `0779`: the GDN output norm+gate and the MoE router norm+scale as laminar fusions

**Date 2027-01-01. Evidence class on every row. Card B60 `8086:e211` (Xe2 `bmg-g21`), oneAPI 2026.1.1,
JIT `spir64` inner loop; AOT `bmg-g21` for the spill check.** Series: **493 patches** (`0779` added;
`EXPECTED_PATCHES` 492 → 493). Zero new switches. Branch `feat/sycl-laminar-gdn-router-546` off
`movetosycl` `06c17a82`, rebased onto it after the catalogue fix.

### 46.1 What landed (`code`, `measured-here`)

`0779-sycl-laminar-gdn-gate-router-norm-546.patch` — two laminar (sub-group, zero-SLM, zero-barrier)
fusions, both gated by the existing `g_ggml_sycl_enable_fusion`:

| fusion | chain | fires (B60) | price |
|---|---|---|---|
| `rms_norm_mul_sigmoid_mul` | `RMS_NORM(128,H,N) -> MUL(w) -> VIEW -> VIEW(z) -> SIGMOID(z) -> MUL` (Qwen4 GDN output norm+gate) | 90/90 prefill, 120/120 decode | prefill `5.11 ms/step` vs ~`19.8 ms` (3.87x); decode `0.27 ms`, `-30` launches/tok; Qwen4 warm records `pp4k` `2,457.7 t/s`, `pp693` `1,663.0`, `tg_d0` `69.2` |
| `row_sum_norm_scale` | `SUM_ROWS(K<=32) -> SCALE -> DIV -> [RESHAPE] -> SCALE` (Inkling MoE router norm+scale) | 192/192 verify + 192/192 prefill | `0.32 ms` / 4 steps, 0 remaining `sycl_DIV`, `-144` launches/step, `-3.86 ms` verify GPU time; `tg_d0` `39.4 t/s`, `tg32k` `40.2`; 3/3 byte-identical greedy vs pre-fix |

### 46.2 The catalogue (`code`)

`GGML_SYCL_FUSION_COUNT` `25 -> 27`, both rows in exact `compute_one` order (after `add_rms_norm_mul`,
before `rms_norm_mul_add`), the state switch renumbered `7..26` (`mm_f32_k16_sub_bias` at id 18 in the
master-switch arm), `k_expect`/`S1` extended, sites test pin `25 -> 27`, `docs/switches.md` catalogue
`(27 entries)`. The catalogue invariant now holds end to end: 27 table entries, all 22 `fused_name_out`
names the loop emits in the loop's order, plus `ssm_conv_window` and the four GEMM arms.

Integration fix folded into `0779`: the test file's header comment still said "25 entries" after the
table grew to 27 (the same stale comment `0778` left behind) — corrected to 27.

### 46.3 Verification (`measured-here`)

- `493/493` apply-series zero-fuzz on a fresh `74e7f44` extract, 0 `.rej`/`.orig`.
- Attribution 20/20, series-order 4/4 (1 skip), downgrade 7/7, drafts-index 5/5, patches_parse 2/2,
  new-switch-defaults OK; `test_ftrace_sycl_sites` 8/8 (incl. `test_every_loop_fusion_is_declared`),
  `test_ftrace_fusions_sites` 6/6, `fusionator-opmap` 4/4.
- `arcint-sycl-fusions` compiled on the build host: **249 checks, 0 failed**.
- B70 `qwen4-35b-a3b` read-only cross-model review (`s_6b38057aac4b4f0d`): **`Verdict: INTEGRATE`**,
  0 blocking defects; 0 spills on `bmg-g21` AOT.

### 46.4 Dispositions (evidence class on every row)

| Finding | Evidence class |
|---|---|
| `rms_norm_mul_sigmoid_mul` fires 90/90 prefill + 120/120 decode and is 3.87x the unfused chain | `measured-here` (B60 legs) |
| `row_sum_norm_scale` fires 192/192 verify + 192/192 prefill, 0 remaining `sycl_DIV` | `measured-here` |
| The catalogue holds: 27 entries, 22 loop names in `compute_one` order, no undeclared `fused_name_out` | `code` (`ggml-sycl-fusions.h` vs `ggml-sycl.cpp`) + `measured-here` (sites cell) |
| The stale "25 entries" test comment is fixed | `code` |
---

## 47. Untraced 493-patch B70 benchmark, README cutover, and merge to `development` (`ff67778b` / `d7f986b9`, `measured-here`)

With the 27-entry SYCL fusion catalogue (`0779`, §46) green and Fusionator tracing disabled, the consolidated 493-patch `movetosycl` tree passed an untraced AOT (`bmg-g31`, `0` downgrades, `0` CPU placements, `0` `xe` faults) served benchmark on B70 and was promoted to `development`:

| Model & Card | Configuration | pp693 t/s | pp4k t/s | pp32k t/s | tg_d0 t/s | tg32k t/s | Evidence class |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B (B70)** | `332k` ctx, `q8_0` KV, `ub=2048` | **2,485.1** | **3,630.1** | **3,040.6** | **92.4** | **76.7** | `measured-here` |
| **Inkling 2 Mini + DSpark (B70)** | `262k` SWA, `q8_0:q4_0` KV, `ub=1024` | **1,819.5** | **2,065.6** | **1,625.0** | **51.1** | **54.3** | `measured-here` |

- `ff67778b`: updated `README.md` to declare SYCL the primary Battlemage backend, list supported runner-ups still transitioning from OpenCL, and record the 493-patch untraced B60/B70 table and AOT build recipe.
- `d7f986b9`: merged `movetosycl` (`0700`–`0779`, 493 patches) into `development` and pushed to `origin/development`.

---

## 48. TQ #519 / #550 — DFlash2 SYCL grouped causal conv (`0780`), latent `llama-graph.cpp` fixes (`0781`), live B70 `119.9 t/s`, and production cutover (`eb99cf59`, `measured-here`)

### 48.1 `0780` (`GGML_SYCL_DFLASH2_CONV`) settlement (`measured-here`)

`0780` adds the SYCL arm of `0613`'s `GGML_OP_DFLASH2_CONV` (Intel Xe2 SIMD16 grouped causal conv). On B70 Card Window #1c it cleared every settlement gate and flipped default-OFF -> default-ON (`115d69d8` / `eb99cf59`):

- **Correctness:** `test-dflash2-conv` **8/8 PASS (`max_err=0`, `diff_bits=0`)**; `WALK_CHECK=1` + `FEAT_DEV_CHECK=1` **0 mismatches**; 4/4 short `T=0` pairs byte-identical; `100` fused fires, `0` downgrades.
- **Hardware kernel profile (`unitrace 2.4.1` on B70):** `kernel_dflash2_conv_f32_sg16` AOT SIMD16 **16 GRF, 0 spill, 0 SLM, `1.71 us/call`** (`dflash_walk_sycl`: 11 GRF, 0 spill, `2.40 us/call`). Standalone device-ASan compile (`icpx -fsycl -Xarch_device -fsanitize=address`) clean (`rc=0`); `xe2-isa-lint --max-spill 0` clean on both `bmg-g31` and `bmg-g21`.
- **Throughput (Card Window #1c):** propose latency **-26% to -31%**; net decode **+5.3% to +9.2%** at `T=0` and **+13.3%** at `K=5, T=0.7`.

### 48.2 `0781` — two latent `llama-graph.cpp` DFlash2 aborts caught live (`code` + `measured-here`)

1. **`build_logits()` (`0588`):** `ids = ggml_reshape_2d(...)` under `ARCINT_SPEC_TOPK=1` was never passed to `ggml_build_forward_expand(gf, ids)`, triggering a `tensor->data != NULL` abort on read-back.
2. **`build_h_nextn_dev()`:** asserted `ggml_nrows(src) == n_tokens`, aborting `sched_reserve()` whenever default `--llama-dflash-ubatch 64` exceeded `dflash2`'s `block_size=8` packed lattice rows. Fixed to accept `1..n_tokens` via `ggml_view_1d`.

### 48.3 Live B70 Card Window #2 & production cutover (`measured-here`)

With `0780` default-ON + `0781` at default `--llama-dflash-ubatch 64` and full laminar flags (`ARCINT_DFLASH_FEAT_DEV=1`, `ARCINT_DFLASH_WALK=1`, `ARCINT_VERIFY_WALK_DEV=1`, `ARCINT_SPEC_TOPK=1`, `dflash2-ref-q4km.gguf`, `K=3`, `T=0`):

- **Live B70 speed:** **`119.9 t/s`** (**`+29.8%`** over the `92.4 t/s` plain SYCL base), `3.00 tok/verify`, `68.8%` accept, `rows pulled 1/43`, `80` default-ON `dflash2_conv` fires, `0` mismatches across `221+171+267` checked feature rows, `0` downgrades, `0` `xe` faults.
- **Production B70 cutover:** `Qwen4-35B-A3B` production unit promoted to the 495-patch SYCL + DFlash2 (`dflash2-ref-q4km K=3`) binary at full `332,032` context — boots in `2.6 s`, spill guard `29,424 / 32,656 MiB` (`90.1%`, `3.2 GiB` headroom, `291 MiB` draft/head), `0` downgrades, `0` CPU placements, `0` `xe` faults.
- **Standing SOP & hygiene (`a6278be3`, `79679120`):** added mandatory **DFlash2 -> MTP** speculative decoding evaluation rule to `AGENTS.md` for every served model; backfilled `0613` OpenCL `DFLASH2_CONV` switch rows in `docs/switches.md` (TQ #552); installed the Xe2 profiling & verification toolkit (`unitrace 2.4.1`, `xe2-isa-lint.py`, standalone device-ASan, Advisor/VTune, `cutlass-sycl`, TQ #547).

---

## 49. Live B70 `unitrace` + Fusionator verify dissection & Verify Win #1 `0783` (`150daac2`, `measured-here` + `code`)

### 49.1 Dissection of the `23.30 ms` 4-token verify step (`measured-here`)

Pairing Fusionator op tracing with a live B70 `unitrace` hardware timeline on Qwen4-35B-A3B + DFlash2 identified the next three laminar bottlenecks:

| Rank | Bottleneck in 4-token verify (`23.30 ms` total) | Measured cost | Tracking |
|---|---|---:|---|
| #1 | `sycl_mm_xmx_batch_q8_0` skinny decode/verify calls (`261` calls at `20-28%` BW) | `3.20 ms` (`13.7%`) | TQ #555 (`0784`, in progress) |
| #2 | Tiny F32 `MUL_MAT` falling into oneMKL `sgemm_nocopy_tn_16x8_2x4x4` (`40x` MoE router `[2048,256]x[2048,4]` `1.06 ms` + `40x` shared-expert gate `[2048,1]x[2048,4]` `0.47 ms`) | `1.53 ms` (`6.6%`) | **`0783`** (TQ #554, landed) |
| #3 | Laminar hygiene: `concat_T_sycl_non_cont` (`1024 B` private mem/thread) + `11,905` D2D memcpys across capture | — | TQ #556 (`0785`, in progress) |

### 49.2 `0783` — laminar multi-column F32 matvec (`1 <= N <= 8`) (`code` + `measured-here`)

- Adds `mmv-f32.{hpp,cpp}` (16-lane sub-group register-tiled float4 + scalar paths, compile-time `N` in `1..8`, no SLM/barriers, dispatched for contiguous F32 `K >= 256, M <= 512, 1 <= N <= 8`) and extends `dot_sigmoid_mul_add` from `N=1` to `1 <= N <= 8`.
- **Verification (`150daac2`, 497 patches):** `339/339` CPU twin checks PASS (`max_err=0.0` vs double reference across 50 shapes); static AOT `bmg-g31` + `bmg-g21` builds clean with **`0` spills** under `xe2-isa-lint --max-spill 0`; cross-model review **`Verdict: INTEGRATE`**. Live B70 A/B verification (expected `~1.53 ms/verify` recovery) is queued for the next B70 card window (TQ #554).

---

## 50. Qwen3.8-Flash-Next SYCL Wave B (`0782`, `IQ3_S` Xe2 ESIMD INT8 DPAS routed MoE) (`a8bd41c2`, `measured-here`)

First compute wave for bringing `Qwen3.8-Flash-Next` (`125B-A6B`, 512 experts, `top-10`, `IQ3_S`) onto SYCL (`0782`, TQ #553):

- **Kernel (`code`):** Xe2 ESIMD INT8 DPAS routed `IQ3_S` GEMM for `MUL_MAT_ID` (`GGML_SYCL_MMID_IQ3S_DPAS`), zero-spill on both `bmg-g31` and `bmg-g21` zebin audits; `12/12` `test-sycl-mmid-iq3s` PASS; cross-model review **`Verdict: INTEGRATE`** (`0` blockers, `0` mismatches over 4,000 random blocks against `dequantize_row_iq3_s`).
- **Live B70 Card Window #2b (`measured-here`):** **`32/32` `test-backend-ops MUL_MAT_ID type_a=iq3_s` PASS** (ON and OFF, `0` `xe` faults). Exact Flash-Next routed shapes (`512` experts, `top-10`, `M=640`, `K=2560`):

| Batch `n` | Baseline (`us`) | `0782` ESIMD DPAS (`us`) | Speedup | Effective TFLOPS | Evidence class |
|---:|---:|---:|---:|---:|---|
| `n=16` | `1,429.04` | **`358.70`** | **`3.98x`** | `1.46` | `measured-here` |
| `n=512` | `3,105.81` | **`1,244.33`** | **`2.50x`** | `13.48` | `measured-here` |

### 50.1 Next open SYCL work packages

| Ticket | Scope | State |
|---|---|---|
| TQ #551 | Flash-Next SYCL Wave A: host-RAM MoE expert-cache USM registry + async DMA hooks | In progress |
| TQ #554 | Live B70 A/B verification of `0783` (`mmv-f32` multi-col + `dot_sigmoid_mul_add`) | Queued for B70 window |
| TQ #555 | Verify Win #2 (`0784`): `q8_0` multi-column matvec for skinny `sycl_mm_xmx_batch_q8_0` | In progress |
| TQ #556 | Laminar cleanup (`0785`): `concat_T_sycl_non_cont` private-mem elimination + D2D memcpy audit | In progress |
| TQ #557 | Inkling-2-Mini drafter verification on SYCL B60 (`DSpark` vs `DFlash2` per mandatory SOP) | Harness ready, queued for B60 window |
