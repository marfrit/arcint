# arcint 2.0.1 — release notes

Released **2026-12-27** (`v2.0.1`, merged `development -> main`). Patch series: **440 patches** (`12` folded base + `428` incremental `0097`–`0625`) on pinned `llama.cpp` `74e7f44`.

All performance and accuracy numbers below were measured on Intel Arc Pro B60 (24 GB, Xe2, `xe` driver, Intel compute runtime `26.27`) on `Neutrino-2-FV51.gguf` (32K ctx, KV `q8_0:q4_0`, `Neutrino-2-Draft-v4-NF4.gguf` for EAGLE-3 v2).

## Highlights

1. **Neutrino-2 FV51 + EAGLE-3 v2 Intel Xe2 Optimization Sprint (`0623`–`0625`):**
   - Guided end-to-end by **Fusionator GPU traces** (`GGML_OPENCL_FTRACE`) and **`ocloc disasm -device bmg`** assembly inspection across six iterative passes.
   - Moves Neutrino-2 FV51 on Arc Pro B60 from `~9.0 t/s` (`0620`) / `15.6 t/s` (`0623`) up to **`34.8 t/s`** `M=1` decode (**3.9×**), **`69.7 t/s`** EAGLE-3 v2 (`d=4`, `vw=1`, **7.7×** over `0620`, verify **`342 → 48.5 ms`**), and **`1,108–1,250 pp t/s`** 8.4K–8.7K prefill (**14–20×**).
   - **Zero** `DOWNGRADE` fallbacks, **0** CPU placements, **1/1** graph splits, 2.8K needle `hit=True`, exact EAGLE-3 greedy parity, and `FV51-I8-CHECK` max NMSE **`3.63e-5`** (1,453 decode checks) / **`3.24e-5`** (679 EAGLE-3 checks).
   - Lever-default policy preserved: `GGML_OPENCL_FV51_I8` remains **default-off (`0`)**, while default-off `M=1` itself improves **+22%** (`15.6 → 19.1 t/s`) from exact-F32 SLM/rotation/fusion fixes.
2. **Responses API persistence & KV preservation (`--responses-dir`):**
   - On-disk response persistence (`--responses-dir`), session/priority KV lane preservation (`preserve_kv`), `input_ids`, and explicit KV snapshot endpoints (`bbaf7f97`).
   - Fixed `backend_llama` so `preserve_kv=true` does not short-circuit prefill `step()` (`1cd7b732`).
3. **Build & CI cleanliness:**
   - Fixed `-Werror=missing-field-initializers` and unused-function warnings for `build-deb.sh` (`8731ee7b`).
   - Synced `ctest -L unit` and `tests/test_opencl_fv51.cpp` with all 13 Pass 1–6 FV51 host-replay suites (`117/117` pass, `440/440` patches apply cleanly with zero fuzz).

## What Changed Under the Hood (`0623`–`0625`)

- **EAGLE-3 v2 GPU tensor placement (`src/llama-arch.cpp`):** moved 5 global `eagle3_v2` tensors (`TAP_NORM`, `FUSE_CH`, `STEP_BIAS`, `GATE_TGT`, `INPUT_DFLARE_NORM`) from `LLM_TENSOR_LAYER_INPUT` (CPU RAM) to `LLM_TENSOR_LAYER_OUTPUT` (GPU VRAM), eliminating a `72.35 MiB` CPU compute buffer and `72.00 MiB` GPU→CPU PCIe copy on every `inject()` call (`ctx_other` compute `6,746 us → 296 us`, **-30.5 ms/verify**).
- **`128-GRF` Xe2 occupancy + LSC `d32x8t` block reads:** removed `-cl-intel-256-GRF-per-thread` on FV51 DPAS programs while keeping `grf_count=128`, `a0=0`, and **`0` register spills** across all 11 hot FV51 kernels (`ocloc disasm -device bmg`), doubling Xe2 hardware thread occupancy (`4 → 8` threads/XVE, **+22%** prefill). Replaced scattered `send.ugm.d32` loads and in-loop branches with `intel_sub_group_block_read8` (`d32x8t`) + `intel_sub_group_block_read_us`.
- **Zero-`a0.0` NF3/4/5 kernels (`mul_mm_fv51.cl`):** SLM LUT for raw `M=1` (`FV51_I8=0`), one-time SG16 INT8 repack (`kernel_fv51_repack_sg16_nf_i8`), and K-split / tiled INT8 DPAS kernels (`kernel_mul_{mv,mm}_fv51_i8_*`, 7.3×–8.6× faster than F32 NF).
- **Pre-expanded `cb65k` L2 LUT & exact SG16 INT8 trellis/MoE/LM caches (`fv51_trellis_i8.cl`):**
  - `FV51_I8=1`: direct K-split / tiled INT8 DPAS over `cb65k` (256 KB L2 LUT).
  - `FV51_I8=2` (~7.7 GiB total VRAM on B60): adds coalesced SG16 trellis shadow repack, SG16 INT8 NF repack, and exact SG16 INT8 LM Tier 3 cache (`234 MiB`, `kernel_fv51_trellis_lm_i8_m8`, **422 GB/s = 95.2% B60 roofline**).
  - `FV51_I8=3`: auto-sizes an exact decoded SG16 INT8 MoE expert cache to `CL_DEVICE_GLOBAL_MEM_SIZE - 8 GiB` (loop-core → `gate_up` → `down` priority; 15+ layers on 24 GB B60, all 24/24 layers on 32 GB B70; `kernel_fv51_moe_i8_{mv_ks,m8_ks,mm}`, **393 GB/s = 88.5% B60 roofline**).
- **Coalesced multi-WG SG16 R51 rotation (`fv51_rot_embed.cl`):** zero-SLM zero-barrier `kernel_fv51_rot_f32_sg16` (`hsz=128/256`) and 4 KB SLM 1-barrier `kernel_fv51_rot_f32_sg16_1024` (`hsz=1024`), cutting `FV51_ROT` `4.47 → 1.17 ms` (`M=1`) and `67 → ~15 ms` (prefill).
- **F16 `LOOP_CONTROL`, interleaved `moe_combine` fusion, and 1D concat (`ggml-opencl.cpp`):** F16 weights supported natively on GPU (0 downgrades), interleaved `MUL, VIEW, VIEW, ADD, [VIEW, ADD]*` graph pattern fused into 48 `moe_combine` launches (eliminating 48 MUL + 336 ADD = `-4.5 ms/verify` and `-303` launches/token), and 1D/low-row large-`ne0` b4 concat routed to `kernel_concat_b4_small` (`2.54 → 0.012 ms`).

## B60 Card-Window Verification (`2026-12-27`)

| Milestone / Mode (Arc Pro B60, 32K ctx, KV `q8_0:q4_0`) | `M=1` Decode | EAGLE-3 v2 (`d=4`, 128 tok, 79.5% accept) | Verify (`M=5`) | Prefill 8.4K–8.7K | Prefill 28.8K–30K | Downgrades / Splits |
|---|---:|---:|---:|---:|---:|---:|
| `0620` (2.0.0 baseline) | `~9.0 t/s` | `9.1 t/s` | `342 ms` | `~60 pp t/s` | — | 0 / 1 |
| `0623` (SLM + `BM=8` trellis) | `15.6 t/s` | `12.5 t/s` | `245 ms` | `89.4 pp t/s` | — | 0 / 1 |
| `0624` (`FV51_I8=2`) | `15.0 t/s` | `19.5 t/s` | `176.6 ms` | `395.1 pp t/s` | `380.7 pp t/s` | 0 / 1 |
| **`0625` `FV51_I8=0` (default off)** | **`19.1 t/s`** | — | — | — | — | **0 / 1** |
| **`0625` `FV51_I8=2` (lean ~7.7 GiB)** | **`29.4 t/s`** | **`48.4 t/s`** (`vw=0`) / **`49.5 t/s`** (`vw=1`) | **`65.5–72.5 ms`** | **`985.5 pp t/s`** | **`755.9 pp t/s`** | **0 / 1** |
| **`0625` `FV51_I8=3` (auto MoE INT8)** | **`34.7–34.8 t/s`** | **`66.1 t/s`** (`vw=0`) / **`69.7 t/s`** (`vw=1`) | **`48.5–49.1 ms`** | **`1,108–1,250 pp t/s`** | **`933–1,436 pp t/s`** | **0 / 1** |

Notes on clean `0001..0625` verification:
- On low-accept raw completion prompts (`24.8%` accept, `1.95 tok/verify`), EAGLE-3 v2 with `FV51_I8=3` + `ARCINT_VERIFY_WALK_DEV=1` still sustains `34.0 t/s` (`48.5 ms/verify`, `8.5 ms/propose`, `1` row pulled per verify vs `5` with `vw=0`) with exact greedy parity (`' Paris.\n\nThe capital of the United States is Washington, D.C.'`).
- 2.8K-token needle check (`COBALT-7491-QUARTZ`) passes (`hit=True`) across both `FV51_I8=2` (`948.7 pp t/s`) and `FV51_I8=3` (`1,275.1 pp t/s`).
- 30,006-token prefill completes in `20.90 s` (`1,435.7 pp t/s` effective with 25.6% prefix hit; `1,068 pp t/s` net new tokens).

## Offline / CI Gates Verified

- `contrib/llama.cpp/apply-series.sh`: **440/440** patches applied cleanly to `llama.cpp` `74e7f44` (zero fuzz).
- `ctest -L unit`: **117/117 PASS** (`100% tests passed, 0 tests failed`), including `arcint-test`, `arcint-opencl-fv51` (all 13 host-replay suites compiled `-Wall -Wextra -Werror`), `patch-attribution` (0 findings), `patch-series-order`, `lever-defaults`, `new-switch-defaults`, `opencl-kernel-definitions`, `ftrace-sites`, and `ftrace-fusions-sites`.
- `ocloc compile -device bmg`: all FV51 programs build cleanly (`grf_count=128`, `a0=0`, `0` spills).

## Upgrade Notes

- Runtime dependency unchanged: `llama.cpp` at `74e7f44` with `contrib/llama.cpp/patches` (**440 patches**) applied, plus OpenCL ICD loader and Intel compute runtime.
- To enable the opt-in Neutrino-2 FV51 INT8 DPAS acceleration on Intel Arc Xe2:
  - Lean footprint (~7.7 GiB VRAM on B60): `GGML_OPENCL_FV51_I8=2`
  - Maximum speed (auto-sized VRAM MoE INT8 cache leaving 8 GiB headroom): `GGML_OPENCL_FV51_I8=3`
  - With EAGLE-3 v2 NF4 drafting (`--llama-dflash-gguf ... --llama-dflash 4`), add `ARCINT_VERIFY_WALK_DEV=1` to avoid pulling full verify logits rows over PCIe.
