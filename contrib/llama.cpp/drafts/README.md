# Draft OpenCL Kernels & Design Notes (Not in `patches/`)

Reference `.draft.cl` kernels (all guarded by `#ifdef *_DRAFT_REFERENCE`), pre-integration `.draft.patch` files, and design notes kept outside `patches/` so `apply-series.sh` stays clean. `tests/python/test_drafts_index.py` verifies that every file here is indexed below and every `.draft.cl` stays guarded.

The `.draft.patch` files are hand-written records, not part of the series; their hunk headers now match the line counts of the lines they contain (TQ #499), so `tests/python/test_patches_parse.py` parses them, but they are not kept applying to the moving tree — the integrated patch is the source.

Several proposals here have already been re-derived and landed as numbered patches in `contrib/llama.cpp/patches/` (`0587`–`0600`); their draft files remain here as reference records.

## Index

| File | Topic | Status / Notes |
|---|---|---|
| [`0119-fix-paged-slot-collision.draft.patch`](0119-fix-paged-slot-collision.draft.patch) | Unified KV (`--lane-ctx`) | Guard `0119` paged K/V check on `op_params[GGML_FA_PARAM_PAGE_SIZE] > 0`; integrated as `0587` |
| [`0119-slot-collision-analysis.md`](0119-slot-collision-analysis.md) | Unified KV (`--lane-ctx`) | Root-cause analysis of `0119` slot collision |
| [`0583-delock-refactor-guide.md`](0583-delock-refactor-guide.md) | OpenCL concurrency | Split `ggml_cl_device_shared` vs per-handle context to remove `0583` locks |
| [`0585-card-fault-diagnosis.md`](0585-card-fault-diagnosis.md) | Speculative verify | Diagnosis of shared child `gallocr` request-2 card fault |
| [`0587-dflash-standalone-arenas.draft.patch`](0587-dflash-standalone-arenas.draft.patch) | DFlash2 arenas | Per-topology standalone `ggml_backend_sched_new()` for `LLM_ARCH_DFLASH` (`ARCINT_DFLASH_OWN_ARENAS`) |
| [`0588-backend-llama-verify-topk.draft.patch`](0588-backend-llama-verify-topk.draft.patch) | Verify top-k | `src/exec/backend_llama.cpp` wiring for `0588` (integrated) |
| [`0588-llama-verify-topk-standalone.draft.patch`](0588-llama-verify-topk-standalone.draft.patch) | Verify top-k | Standalone `0588` on `sched.get()`; integrated as `0588` |
| [`B70-INTEGRATION-RUNBOOK.md`](B70-INTEGRATION-RUNBOOK.md) | Integration | Ordered Phase 0–4 checklist for B70 sweeps and gates |
| [`dflash-dspark-host-pulls.md`](dflash-dspark-host-pulls.md) | DFlash2 & DSpark | On-device lattice walk and device-resident DSpark `f_rnn` ring design |
| [`dflash_walk.draft.cl`](dflash_walk.draft.cl) | DFlash2 walk | SG16 single-group OpenCL kernel matching `src/exec/dflash_walk.h` (integrated in `0600`) |
| [`dory-self-spec-and-swa.md`](dory-self-spec-and-swa.md) | Dory | `--llama-swa-window` + `last_loop` feasibility and zero-weight self-speculation design |
| [`dory-self-spec-prototype.h`](dory-self-spec-prototype.h) | Dory | C++ prototype for `dory_self_spec_round()` (tested by `tests/test_dory_self_spec.cpp`) |
| [`draft-head-on-device-argmax.draft.patch`](draft-head-on-device-argmax.draft.patch) | MTP DraftHead | In-graph `ggml_argmax` + top-1 prob reducing readback to 8 B |
| [`hc_decode_fusions.draft.cl`](hc_decode_fusions.draft.cl) | HC decode | `kernel_hc_post_rinv_f32` and `kernel_hc_pre_q8_1_f32` (integrated in `0598`) |
| [`mul_mm_f32_f32_k2560.draft.cl`](mul_mm_f32_f32_k2560.draft.cl) | F32 K=2560 | SG16 tiled F32 GEMM (`BM=64, BN=64, BK=16`) for Flash-Next MTP router (integrated in `0596`) |
| [`mul_mm_id_iq3_s_i8_2d.draft.cl`](mul_mm_id_iq3_s_i8_2d.draft.cl) | IQ3_S 2D MoE | Route-packed 2D-block int8 XMX DPAS for `IQ3_S` experts (integrated in `0595`) |
| [`mul_mm_id_iq3_s_i8_wide.draft.cl`](mul_mm_id_iq3_s_i8_wide.draft.cl) | IQ3_S wide MoE | 512-column band SG16 int8 XMX tile for `IQ3_S` experts (integrated in `0594`) |
| [`mul_mm_id_q4_K_i8.draft.cl`](mul_mm_id_q4_K_i8.draft.cl) | Q4_K int8 MoE | Lossless SG16 int8 XMX DPAS `MUL_MAT_ID` for `Q4_K` SoA planes (integrated in `0592`) |
| [`mul_mv_id_q4_K_unroll.draft.cl`](mul_mv_id_q4_K_unroll.draft.cl) | Q4_K matvec | Compile-time-unrolled 1-token `Q4_K` expert matvec (`K=2048`, integrated in `0593`) |
| [`ngpt_slerp_f32_slm.draft.cl`](ngpt_slerp_f32_slm.draft.cl) | Dory SLERP | SLM-cached 2-pass `kernel_ngpt_slerp_f32` (integrated in `0597`) |
| [`nvfp4_dspark_markov.draft.cl`](nvfp4_dspark_markov.draft.cl) | NVFP4 `GET_ROWS` | Exact UE4M3 + E2M1 `GET_ROWS` for `GGML_TYPE_NVFP4` (integrated in `0599`) |
| [`opencl-get-tensor-async.draft.patch`](opencl-get-tensor-async.draft.patch) | OpenCL async | Global `iface.get_tensor_async` hook; integrated as `0590` |
| [`opencl-sampled-ids-get-async.draft.patch`](opencl-sampled-ids-get-async.draft.patch) | OpenCL async | Async `res->t_sampled_ids` readback; integrated as `0591` |

## Integration Checklist

1. Fold the kernel into its target `.cl` file via a numbered patch in `contrib/llama.cpp/patches/` with an opt-in env switch and `_CHECK=1` gate.
2. Verify with `test-backend-ops -b GPUOpenCL` and `GGML_OPENCL_KINFO=1` (zero new register spills).
3. Record B70/B60 proof rows per `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md` before changing any default.
