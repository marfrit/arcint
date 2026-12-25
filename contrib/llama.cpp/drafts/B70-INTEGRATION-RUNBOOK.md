# Arc Pro B70 Card-Window Integration & A/B Runbook

Ordered execution plan tying together every draft under `contrib/llama.cpp/drafts/`,
all B70 sweep scripts under `tools/`, the CPU validation gates under `tests/`, and
the offline analysis tools.

> **Policy:** Follow [`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`](../../../docs/decisions/2026-12-18-audited-levers-off-unless-proven.md),
> [`docs/decisions/2026-12-19-head-defaults.md`](../../../docs/decisions/2026-12-19-head-defaults.md),
> and [`docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`](../../../docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md)
> (never requantize `Q5_K`/`Q6_K` to int8).

---

## Phase 0 — CPU Validation Gates (no GPU required)
1. **`0119` unified-KV slot collision fix**
   - Apply [`0119-fix-paged-slot-collision.draft.patch`](0119-fix-paged-slot-collision.draft.patch) on a pinned `llama.cpp` (`74e7f44`) CPU build.
   - Run:
     ```bash
     tests/test_unified_kv_0119.sh --llama-src "$LLAMA_SRC" --llama-build "$BUILD" \
         --embd-model "$EMBD_GGUF" --arcint "$ARCINT" --model "$LM_GGUF"
     ```
   - Gate: cosine `>= 0.999` (pre-fix was `0.0787`) and distinct named-lane outputs. Keep `src/config.cpp`'s `--lane-ctx` refusal until this passes plus multi-lane DSpark.

2. **Host C++ unit tests**
   - `g++ -std=c++17 -Wall -Wextra -Werror -Isrc -Itests -Ithird_party tests/test_main.cpp tests/test_dflash_plan.cpp`
   - `g++ -std=c++17 -Wall -Wextra -Werror -Isrc -Itests -Ithird_party tests/test_main.cpp tests/test_dory_self_spec.cpp`
   - Full CMake build/run of `test_sampler` and `test_verify_walk`.

---

## Phase 1 — Existing `candidate-196` Levers (no patch edits needed)
Run each sweep twice: once with `--check --with-kinfo`, once for interleaved A/B timing:
1. **Qwen4-35B-A3B `UD-Q4_K_XL` (Tier 1 lossless: `0569–0571`, `0525`, `0580`, plus `0504` `argmax_usm`):**
   ```bash
   tools/b70_tier1_sweep.sh --model "$QWEN4_GGUF" --check --with-kinfo --out out-t1-chk
   tools/b70_tier1_sweep.sh --model "$QWEN4_GGUF" --pp 4096 --reps 3 --out out-t1-ab
   ```
   *(Note: verify `argmax_usm` (`GGML_OPENCL_ARGMAX_READ=0`) on a greedy served run with `ARCINT_GREEDY_DEVICE_CHECK=1`.)*
2. **Qwen3.8-Flash-Next `IQ3_S` (`0168`, `0086/0087`, `0570`):**
   ```bash
   tools/b70_flashnext_sweep.sh --model "$FN_GGUF" --check --with-kinfo --out out-fn-chk
   tools/b70_flashnext_sweep.sh --model "$FN_GGUF" --pp 4096 --reps 3 --out out-fn-ab
   ```
3. **Inkling 2 Mini (`KQ_MM_ID_I8`/`_WIDE`/`_XT=64`/`_2D`):**
   ```bash
   tools/b70_inkling_sweep.sh --model "$INK_GGUF" --check --with-kinfo --out out-ink-chk
   tools/b70_inkling_sweep.sh --model "$INK_GGUF" --pp 4096 --reps 3 --out out-ink-ab
   ```
4. **DFlash2 (`ARCINT_DFLASH_DEFER_INJECT`, `ARCINT_DFLASH_OWN_ARENAS`, `0588`):**
   ```bash
   tools/b70_dflash2_sweep.sh --arcint "$ARCINT" --model "$QWEN4_GGUF" --dflash "$DFLASH_GGUF" \
       --with-topk-check --with-kinfo --out out-df2
   ```
5. **Aggregate & audit:**
   ```bash
   tools/compare_b70_sweeps.py out-t1-ab out-fn-ab out-ink-ab out-df2
   tools/audit_q5k_isa.py --strict out-t1-chk out-fn-chk
   ```

---

## Phase 2 — Standalone Patch Integrations (low risk, isolated)
1. [`0588-llama-verify-topk-standalone.draft.patch`](0588-llama-verify-topk-standalone.draft.patch) + [`0588-backend-llama-verify-topk.draft.patch`](0588-backend-llama-verify-topk.draft.patch)
   - Decoupled from reverted `0585`; `backend_llama.cpp` draft verified `CLEAN_APPLY`. Verify with `ARCINT_SPEC_TOPK_CHECK=1`.
2. [`0587-dflash-standalone-arenas.draft.patch`](0587-dflash-standalone-arenas.draft.patch)
   - Zero `ggml/` changes; test `ARCINT_DFLASH_OWN_ARENAS=1` via `tools/b70_dflash2_sweep.sh`.
   - Confirm plain serving (no DFlash) stays untouched across 2+ consecutive requests and `ctx_other` moves from `0 reused / 100 built` to ~`98/100 reused`.
3. [`opencl-sampled-ids-get-async.draft.patch`](opencl-sampled-ids-get-async.draft.patch) (quick win matching `0502`) and later [`opencl-get-tensor-async.draft.patch`](opencl-get-tensor-async.draft.patch) (fixes `iface.get_tensor_async == NULL` globally under `0495` epoch rules).
4. [`draft-head-on-device-argmax.draft.patch`](draft-head-on-device-argmax.draft.patch) — Phase A shrinks `DraftHead::pick()` readback to 8 B (`ARCINT_DRAFT_HEAD_ARGMAX_DEV=1`); Phase B removes the `h_` host round-trip.

---

## Phase 3 — Draft OpenCL Kernels (fold into `contrib/llama.cpp/patches/` one at a time)
For each kernel: add opt-in env guard + `_CHECK=1` byte gate, run `test-backend-ops -b GPUOpenCL`,
check `GGML_OPENCL_KINFO=1` + `tools/audit_q5k_isa.py --strict` for 0 spills:

| Order | Draft | Target | Key Gate |
|---|---|---|---|
| 1 | [`mul_mm_id_q4_K_i8.draft.cl`](mul_mm_id_q4_K_i8.draft.cl) | `mul_mm_kq_i8.cl` | `test-backend-ops -o MUL_MAT_ID -p type_a=q4_K` (exact `xsum`) |
| 2 | [`mul_mv_id_q4_K_unroll.draft.cl`](mul_mv_id_q4_K_unroll.draft.cl) | `mul_mv_kq_q8_1.cl` | Bit-identical to `mv_q45_K`; `Q4_K` only |
| 3 | [`hc_decode_fusions.draft.cl`](hc_decode_fusions.draft.cl) | `hc_*.cl` | `hc_post_rinv` + `hc_pre_q8_1` byte-check |
| 4 | [`mul_mm_id_iq3_s_i8_wide.draft.cl`](mul_mm_id_iq3_s_i8_wide.draft.cl) | `mul_mm_kq_i8_wide.cl` | `MUL_MAT_ID -p type_a=iq3_s` + `_WIDE=1` |
| 5 | [`mul_mm_id_iq3_s_i8_2d.draft.cl`](mul_mm_id_iq3_s_i8_2d.draft.cl) | `mul_mm_id_i8_2d.cl` | 128 vs 256 GRF, `ID2D_PAIR=0/1`, KL `<= 0.03` |
| 6 | [`mul_mm_f32_f32_k2560.draft.cl`](mul_mm_f32_f32_k2560.draft.cl) | `mul_mm_f32_f32_l4_lm.cl` | `MUL_MAT -p type_a=f32,type_b=f32` `(2560, 512, 2048)` |
| 7 | [`nvfp4_dspark_markov.draft.cl`](nvfp4_dspark_markov.draft.cl) | `get_rows.cl` | Confirm `block_nvfp4` field order vs `ggml-common.h` |
| 8 | [`ngpt_slerp_f32_slm.draft.cl`](ngpt_slerp_f32_slm.draft.cl) | `ngpt_slerp_f32` | Bit-identical to patch `0114` |
| 9 | [`dflash_walk.draft.cl`](dflash_walk.draft.cl) | `dflash` drafter | Bit-identical to `dflash_walk.h` (`<= 32 B` readback; see [`dflash-dspark-host-pulls.md`](dflash-dspark-host-pulls.md)) |

---

## Phase 4 — Dory & OpenCL De-lock Follow-ups
1. **Dory SWA + `last_loop` gate:** run `tests/test_dory_swa_last_loop.sh --arcint "$ARCINT" --model "$DORY_GGUF" --swa 1024` (see [`dory-self-spec-and-swa.md`](dory-self-spec-and-swa.md)).
2. **Dory self-speculation:** integrate [`dory-self-spec-prototype.h`](dory-self-spec-prototype.h) (`draft_loops in {1, 2}`, `k in {2, 3, 4}`).
3. **`0583` de-lock:** follow [`0583-delock-refactor-guide.md`](0583-delock-refactor-guide.md); gate on 10× `test-backend-ops -b GPUOpenCL -o ADD -j 4` (0 `SIGABRT`) and `-j 1` served parity.
