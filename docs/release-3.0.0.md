# arcint 3.0.0 — release notes

Released **2027-01-02** (`v3.0.0`, merged `development -> main`). Patch series: **509 patches** on pinned `llama.cpp` `74e7f44`.

`arcint 3.0.0` promotes **SYCL AOT (`bmg-g21` / `bmg-g31`, Intel Xe2 / Battlemage)** to the primary serving backend on Intel Arc Pro B60 (24 GB) and B70 (32 GB) under the Linux `xe` driver, with `0` downgrades, `0` register spills (`xe2-isa-lint --max-spill 0`), `T=0` greedy parity, and `0` `xe` kernel faults across all card windows. The OpenCL backend remains in-tree as a fallback.

## Measured Card Results (`measured-here`)

| Model | Card | Configuration | Prefill | Decode | Parity / Faults |
|---|---|---|---:|---:|---|
| **Qwen4-35B-A3B** (UD-Q4_K_M) | Arc Pro B70 | `332k` ctx, `q8_0` KV, plain | `3,630.1 t/s` (`pp4k`) | `92.4 t/s` (`tg_d0`) | `T=0` exact / `0` `xe` |
| **Qwen4-35B-A3B** + DFlash2 `K=3` | Arc Pro B70 | `332k` ctx, `q8_0` KV, `dflash2-ref-q4km` | — | **`119.9 t/s`** | `T=0` exact / `0` `xe` |
| **Qwen4-35B-A3B** (UD-Q4_K_M) | Arc Pro B60 | `16k` ctx, `q8_0:q4_0` KV, plain | `2,457.7 t/s` (`pp4k`) | `69.2 t/s` (`tg_d0`) | `T=0` exact / `0` `xe` |
| **Inkling 2 Mini** + DFlash2 `K=7` | Arc Pro B60 | `262k` SWA ctx, `q8_0:q4_0` KV, `Inkling-2-Mini-DFlash2-Q4_K_M` | — | **`65.4 t/s`** (`71.9 t/s` @ `32k`) | `T=0` exact / `0` `xe` |
| **Qwen3.8-Flash-Next** (IQ3_S) + MTP-3 | Arc Pro B70 | `262k` ctx, `18,000 MiB` expert cache, `BANK_STREAM=1`, `CPU_MISSES=1` | `210.5 t/s` (4K needle) | **`36.6 → 45.1 t/s`** (`86–96%` MTP) | `T=0` exact, `0/9000` loan diffs / `0` `xe` |
| **Neutrino-2 FV51** + EAGLE-3 v2 NF4 | Arc Pro B70 | `32k` ctx, `q8_0:q4_0` KV, `0789` + `0795` | `183.5 t/s` (`+33.4%`) | **`30.1 t/s`** plain / **`45.8 t/s`** EAGLE-3 (`+18.7–22.3%`) | `T=0` exact, `0` spills / `0` `xe` |

## Highlights

1. **SYCL AOT Primary Backend (`movetosycl`, `0701`–`0795`):**
   - Static Intel oneAPI SYCL AOT builds (`-DBUILD_SHARED_LIBS=OFF`, `icx`/`icpx`, oneDNN, oneMKL) targeting `bmg-g21` (B60) and `bmg-g31` (B70).
   - ESIMD Xe2 INT8 DPAS GEMMs, quantized-KV DPAS flash attention, fused GatedDeltaNet and Inkling-2 kernels, and a **27-entry Fusionator-guided laminar graph fusion catalogue** (`GGML_SYCL_FUSION_COUNT=27`, audited by `test_ftrace_sycl_sites` and `xe2-isa-lint --max-spill 0`).
   - Binary settlement applied strictly: dead `SSM_CONV+ADD+SCALE` (`0/192` fires on B60 `pp4k`) removed rather than left parked.

2. **Inkling 2 Mini Laminar DFlash2 (`0791`):**
   - Shared target `tok_norm` and unpadded `vocab.n_tokens()` slice in `dflash.cpp` paired with clean `align=32`, zero-BF16 `Inkling-2-Mini-DFlash2-Q4_K_M.gguf` (`286.32 MiB`).
   - Raises B60 `262k` SWA decode from `39.4 t/s` (DSpark) to **`65.4 t/s`** (`2.85×` plain) while reducing VRAM footprint from `99.0%` to `92.4%` (`-1,612 MiB`).

3. **Qwen3.8-Flash-Next SYCL Wave A3 Expert Cache (`0790`, `0793`, `0794`):**
   - Ports `bank_stream_ring`, CPU-miss host execution (`miss-cpu.cpp`), and deferred argmax fold to SYCL.
   - Replaces default `atomic_ref` doorbell polling (which compiles to `L1UC_L3WB` on Xe2 and hits stale GPU L3) with Intel SYCL `annotated_ptr` `cache_mode::uncached` (`L1UC+L3UC` -> `.uc.uc`) plus a `__SYCL_DEVICE_ONLY__` anti-LICM barrier verified via `ocloc disasm`.
   - Adds canonical interleaved `IQ4_NL` layout support to `llama_loan_book::lend_compare_rows()` (`split_iq4_nl=false` for SYCL, preserving OpenCL compatibility), passing `4070`-token needle + `6.00 GiB` slot-loan refill verify with `0/9000` mismatched rows and bit-exact post-loan `T=0` parity.
   - Delivers **`36.6 → 45.1 t/s`** on B70 (`18,000 MiB` cache), beating the prior OpenCL `33.3 t/s` serving baseline.

4. **Neutrino-2 FV51 + EAGLE-3 v2 SYCL (`0789`, `0795`):**
   - `0789` keeps F16 `LOOP_CONTROL` weights in-register, collapsing `193 → 1` graph splits (`10.6 → 27.6 t/s`, `2.60×`).
   - `0795` upgrades all four trellis kernels (`trellis_mm_n1`, `trellis_mm_bm4`, `trellis_mm_id_bm4`, `trellis_mm_id_single`) with a 4 KiB SLM `uint32` LUT + register Wellons `mix16`, coalesced `sycl::float4` `x_s` staging/loads, dedicated `cnt==1` BM=4 fast loop, and parallel SLM-staged `ids` in `route_pack` (`0` register spills on `bmg-g31`): **`30.1 t/s`** plain (`+8.7%`), **`27.4–45.8 t/s`** EAGLE-3 v2 (`+18.7–22.3%`), **`183.5 t/s`** prefill (`+33.4%`).

5. **SYCL Fusionator Tooling (`0792`, `docs/fusionator.md`):**
   - Guards `ggml_ftrace_close()` in `ggml_backend_sycl_free()` to the active traced `sycl_ctx` so admission/probe backend teardown cannot prematurely stop tracing (verified with a full Dory 2.0-4B `GGML_SYCL_FUSIONATOR_TRACE` capture and analysis).

6. **Documentation Sweep:**
   - Rewrote top-level `README.md` around measured facts and concise how-tos, backed by `llm.txt`, `docs/benchmarks.md`, `docs/models.md`, `docs/fusionator.md`, and `docs/switches.md`.
