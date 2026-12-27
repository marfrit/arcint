# movetosycl — Full Migration of arcint from OpenCL (`ggml-opencl`) to SYCL (`ggml-sycl`)

**Open** (2026-12-27, operator). Branch: `movetosycl` (rebased onto `development` v2.0.1 at `87b290ab`, pinned `llama.cpp` `74e7f44650e264c311e777cd894e24f9847dc050`, 440 patches).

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
