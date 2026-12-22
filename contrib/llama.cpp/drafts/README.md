# Draft OpenCL Kernels (Not in `patches/`)

**What has been integrated since this file was written.** Four of the drafts are numbered patches
now, re-derived from a tree carrying the series and verified with `git apply`: `0119`'s paged-slot
fix is `0587`, the verify top-k is `0588` (its serving half is a regular edit in `src/`), the
interface's single-tensor read is `0590` and the sampled-ids read is `0591`. Their files stay here
as the record of what was proposed; the patch beside them is what ships. The kernels below are not
integrated yet: each needs its fold, its `test-backend-ops` case and a card window, and a fold is
invisible until a card compiles it.

These `.draft.cl` reference files live under `contrib/llama.cpp/drafts/` rather
than `contrib/llama.cpp/patches/` because this environment has no Intel GPU,
no `ocloc`, and no checked-out `llama.cpp` tree at pin `74e7f44` to apply,
compile, and byte-check them against `test-backend-ops`.

Keeping them here leaves `apply-series.sh` and `tests/python/test_patch_series_order.py`
green until they are integrated and verified on an Arc Pro B70.

## Files

1. [`mul_mm_id_q4_K_i8.draft.cl`](mul_mm_id_q4_K_i8.draft.cl) (Tier 2 — prefill)
   - Exact SG16 int8 XMX DPAS `MUL_MAT_ID` for `Q4_K` SoA planes (`q`, `s`, `d`, `dm`),
     plus `kernel_kq_mm_id_quant_i8_xs` (emitting exact per-32 activation sums `xsum`).
   - **Lossless:** `Q4_K` codes are in `[0, 15]` and fit verbatim in signed `int8`
     without weight requantization; the `-dmin * m * xsum` term is applied exactly.
   - Complies with `docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`.

2. [`mul_mv_id_q4_K_unroll.draft.cl`](mul_mv_id_q4_K_unroll.draft.cl) (Tier 3 — decode)
   - Compile-time-unrolled 1-token `Q4_K` expert matvec (`KQ_ID_Q4K_NB=8` for `K=2048`),
     modelled on `inferzero`'s `moe_t1_ahead_q4k` (-20% on B70 `UD-Q4_K_XL` `Q4_K` gate/up).
   - **Lossless:** identical arithmetic and reduction order to `mv_q45_K`.
   - Intentionally `Q4_K` only (`Q5_K` regressed +5% on B70 down in `inferzero`).

3. [`mul_mm_id_iq3_s_i8_wide.draft.cl`](mul_mm_id_iq3_s_i8_wide.draft.cl) (Flash-Next — prefill)
   - 512-column band wide SG16 int8 XMX tile for `IQ3_S` experts (110 B/superblock plane),
     matching patch `0190`'s `I8W_*` macros and `0000-09`'s `iq3_s` decode.

4. [`nvfp4_dspark_markov.draft.cl`](nvfp4_dspark_markov.draft.cl) (Inkling 2 Mini — DSpark)
   - Exact UE4M3 + E2M1 `GET_ROWS` kernel for `GGML_TYPE_NVFP4`, eliminating CPU fallback
     on unsloth's `dspark-Inkling-2-Mini-Q8_0` `markov_w1`/joint lookup (GitHub #11).

5. [`ngpt_slerp_f32_slm.draft.cl`](ngpt_slerp_f32_slm.draft.cl) (Dory — fused nGPT update)
   - SLM-cached 2-pass variant of patch `0114`'s `kernel_ngpt_slerp_f32` (10 KiB SLM at
     `ne00 = 2560`), eliminating the third global read of `x`, `a`, `w` and recompute of `t`.
   - **Lossless:** bit-for-bit identical to `kernel_ngpt_slerp_f32`.

6. [`0588-llama-verify-topk-standalone.draft.patch`](0588-llama-verify-topk-standalone.draft.patch) & [`0585-card-fault-diagnosis.md`](0585-card-fault-diagnosis.md) (Speculative verify top-k)
   - Standalone `0588` rebased onto `sched.get()` (decoupled from `0585`, which faulted the
     B70 on request 2).

7. [`0119-fix-paged-slot-collision.draft.patch`](0119-fix-paged-slot-collision.draft.patch) & [`0119-slot-collision-analysis.md`](0119-slot-collision-analysis.md) (Unified KV / `--lane-ctx`)
   - Guards `0119`'s paged K/V checks on `op_params[GGML_FA_PARAM_PAGE_SIZE] > 0` instead of
     raw `src[5] != nullptr` and fixes `ggml_graph_plan()`'s `col0 > 0` reservation bug.

8. [`hc_decode_fusions.draft.cl`](hc_decode_fusions.draft.cl) (Qwen4-35B-A3B & Flash-Next — decode)
   - `kernel_hc_post_rinv_f32` (combine + next-mixer `1 / rms`) and `kernel_hc_pre_q8_1_f32`
     (HC pre-mix + two-term `q8_1` activation quantize matching `0000-01`).

9. [`dory-self-spec-and-swa.md`](dory-self-spec-and-swa.md) (Dory — self-speculation & SWA)
   - Feasibility of `--llama-swa-window` with `last_loop` (`0108:465`) and design for zero-weight
     self-speculative loop drafting (`loops = 1/2` draft -> `loops = N` verify via `0118`).

10. [`0583-delock-refactor-guide.md`](0583-delock-refactor-guide.md) (OpenCL concurrency)
    - Step-by-step split of `ggml_cl_device_shared` vs. per-handle `ggml_backend_opencl_context`
      to safely remove `dispatch_mu`, `kernels_mu`, and `init_mu` from `0583`.

11. [`mul_mm_f32_f32_k2560.draft.cl`](mul_mm_f32_f32_k2560.draft.cl) (Flash-Next & Qwen4 — prefill)
    - Exact F32 tiled SG16 GEMM (`BM=64, BN=64, BK=16`) targeting Flash-Next's remaining
      `f32 k=2560 cols=16+` MTP-router prompt downgrade (`README.md:872`).

12. [`0587-dflash-standalone-arenas.draft.patch`](0587-dflash-standalone-arenas.draft.patch) (DFlash2 — draft arena reuse)
    - Standalone (non-shared) per-topology `ggml_backend_sched_new()` arenas restricted to
      `LLM_ARCH_DFLASH` draft contexts (`ARCINT_DFLASH_OWN_ARENAS=1`). Zero `ggml/` changes;
      avoids `0585`'s shared child `gallocr` request-2 card fault.

13. [`dory-self-spec-prototype.h`](dory-self-spec-prototype.h) (Dory — self-speculation)
    - Pure C++ `dory_self_spec_round()` reusing `walk_verify()`/`spec_round_commit()` with
      RAII loop restoration (`0118`'s `llama_set_dory_loops` already preserves KV).

14. [`mul_mm_id_iq3_s_i8_2d.draft.cl`](mul_mm_id_iq3_s_i8_2d.draft.cl) (Flash-Next — 2D-block int8 MoE)
    - `0266` extension for `IQ3_S` route-packed 2D-block int8 XMX DPAS with 128/256-GRF
      MoE tile sweep checklist.

15. [`0588-backend-llama-verify-topk.draft.patch`](0588-backend-llama-verify-topk.draft.patch) (Speculative verify — host transfer)
    - Verified `CLEAN_APPLY` wiring of `0588` into `src/exec/backend_llama.cpp` (pairs with
      `0588-llama-verify-topk-standalone.draft.patch` and commit `11a8dbf6`).

16. [`draft-head-on-device-argmax.draft.patch`](draft-head-on-device-argmax.draft.patch) (MTP — DraftHead ping-pong)
    - In-graph `ggml_argmax` + top-1 prob reducing `DraftHead::pick()` readback to 8 bytes
      (Phase A), plus Phase B note for D2D `h_` handoff.

17. [`opencl-sampled-ids-get-async.draft.patch`](opencl-sampled-ids-get-async.draft.patch) (OpenCL — hidden sync)
    - Applies `0502`'s `ggml_backend_opencl_get_tensors_async` pattern to `res->t_sampled_ids`
      (`0000-10:102`) to avoid the `NULL` `iface.get_tensor_async` blocking fallback.

18. [`dflash-dspark-host-pulls.md`](dflash-dspark-host-pulls.md) (DFlash2 & DSpark — host pulls)
    - On-device `kernel_dflash_walk` (replaces full lattice pull) and device-resident DSpark
      `f_rnn` ring design.

19. [`dflash_walk.draft.cl`](dflash_walk.draft.cl) (DFlash2 — on-device lattice walk)
    - SG16 single-group OpenCL kernel matching `src/exec/dflash_walk.h` (`<= 32 B` output).

20. [`opencl-get-tensor-async.draft.patch`](opencl-get-tensor-async.draft.patch) (OpenCL — global async read)
    - Longer-term `ggml-opencl.cpp` fix populating `iface.get_tensor_async` with `0495`
      epoch safety and `0503` USM staging support.

## Companion tools, runbook & CPU gates

- [`B70-INTEGRATION-RUNBOOK.md`](B70-INTEGRATION-RUNBOOK.md) — ordered Phase 0–4 checklist
  tying together all 20 drafts, sweep scripts, CPU gates, and analysis tools.
- [`tests/test_dory_self_spec.cpp`](../../../tests/test_dory_self_spec.cpp) — host C++ unit
  tests for `dory-self-spec-prototype.h`.
- [`tests/test_unified_kv_0119.sh`](../../../tests/test_unified_kv_0119.sh) — CPU reproducer
  for `0119-fix-paged-slot-collision.draft.patch` (includes the unified-KV embedding cosine
  gate `docs/embedding-service.md:23-26`).
- [`tests/test_dory_swa_last_loop.sh`](../../../tests/test_dory_swa_last_loop.sh) — wraparound
  gate (`> 2 * n_swa`) for Dory `last_loop` + `--llama-swa-window`.
- [`tools/audit_q5k_isa.py`](../../../tools/audit_q5k_isa.py) — offline parser for
  `GGML_OPENCL_KINFO=1` logs and `ocloc` `.asm`/`.zeinfo` dumps flagging spills, indirect GRF
  accesses, and rolled-loop retries in `Q5_K` kernels.
- [`tools/b70_dflash2_sweep.sh`](../../../tools/b70_dflash2_sweep.sh) — DFlash2 A/B sweep
  (`ARCINT_DFLASH_DEFER_INJECT`, `ARCINT_DFLASH_OWN_ARENAS`, `ARCINT_SPEC_TOPK_CHECK=1`).
- [`tools/compare_b70_sweeps.py`](../../../tools/compare_b70_sweeps.py) — aggregates
  `tools/b70_*_sweep.sh` output directories into a Markdown/JSON comparison table.

## B70 integration checklist

1. Fold each kernel into its target `.cl` file (`mul_mm_kq_i8.cl` / `mul_mv_kq_q8_1.cl`)
   with a new numbered patch in `contrib/llama.cpp/patches/` and opt-in env switch +
   `_CHECK=1` byte gate.
2. Run `test-backend-ops -b GPUOpenCL -o MUL_MAT_ID -p type_a=q4_K` and
   `GGML_OPENCL_KINFO=1` (confirm 0 new spills; also check `Q5_K` for indirect GRF accesses).
3. Record prefill/decode proof rows per `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`
   and `docs/decisions/2026-12-19-head-defaults.md` before changing any default.
