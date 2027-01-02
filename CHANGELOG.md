# Changelog

The human record of what each release changed and what it depends on. The
package record lives in `contrib/packaging/arcint/debian/changelog` (one
entry per built package) and the kernel patch record in
`contrib/llama.cpp/README.md`; this file names the same releases by tag and
adds what a reader upgrading needs first: the runtime dependency. Every number here was measured; the measurement
protocol and the retractions are in `DESIGN.md` §7 and the campaign documents.

Runtime dependency: from 0.8.0, llama.cpp at the commit the recipe pins,
with `contrib/llama.cpp/patches` applied, compiled into arcint; the host
needs the OpenCL ICD loader and Intel's compute runtime. Before 0.8.0 arcint
also depended on `marfrit-openvino`, a source build of OpenVINO at the pinned
upstream commit `71640275` (the 2026.4.0 nightly of 2026-08-21) with a GPU
plugin patch series, its patch level part of the package version (`+p1` …
`+p27`); since 0.3.0 the dependency floored the level within the nightly
(`>= +pN`, `<<` the next nightly) instead of pinning it exactly. That engine
was retired in 0.8.0. Citations "DESIGN §x" in the entries before 0.8.0
point into `DESIGN.md` at the tag `openvino-history` (`docs/history.md`).

## 3.0.0 — 2027-01-02

MAJOR (SYCL Battlemage / Xe2 primary backend — `movetosycl` + 509-patch series on `llama.cpp` `74e7f44`):
- **SYCL AOT primary serving engine (`bmg-g21` B60 / `bmg-g31` B70):** migrates primary serving on Intel Arc Pro B60 (24 GB) and B70 (32 GB) from OpenCL to static SYCL AOT binaries (`-DBUILD_SHARED_LIBS=OFF`, Intel oneAPI `icx`/`icpx`, oneDNN, oneMKL, ESIMD Xe2 INT8 DPAS GEMMs, quantized-KV DPAS flash attention, fused GatedDeltaNet / Inkling-2 / FV51 kernels, and 27-entry Fusionator-guided laminar graph fusions), with `0` downgrades, `0` register spills (`xe2-isa-lint --max-spill 0`), and `0` `xe` kernel faults across all card windows. OpenCL remains in-tree as a fallback backend.
- **Qwen4-35B-A3B (`qwen4exp`, UD-Q4_K_M, `332k` ctx, `q8_0` KV):**
  - Arc Pro B70: **`3,630.1 t/s`** `pp4k` prefill, **`92.4 t/s`** plain `tg_d0` decode, **`119.9 t/s`** with laminar DFlash2 `K=3` (`0` downgrades, `T=0` bit-exact parity).
  - Arc Pro B60 (`16k`, `q8_0:q4_0` KV): **`2,457.7 t/s`** `pp4k` prefill, **`69.2 t/s`** `tg_d0` decode.
- **Inkling 2 Mini (IQ4_NL, `262,144` SWA ctx, `q8_0:q4_0` KV, patch `0791`):**
  - Laminar DFlash2 `Q4_K_M` (`286.3 MiB`, `0` BF16 tensors, shared target `tok_norm` + unpadded `vocab.n_tokens()` slice) on Arc Pro B60: **`65.4 t/s`** at `262k` ctx (`71.9 t/s` at `32k`, `2.85×` plain, `92.4%` VRAM — saving `1,612 MiB` VRAM vs DSpark, `T=0` bit-exact parity).
- **Qwen3.8-Flash-Next (IQ3_S + MTP-3, `262,144` ctx, patches `0790` / `0793` / `0794`):**
  - SYCL expert cache Wave A3 (`bank_stream_ring`, deferred argmax fold, Xe2 `annotated_ptr` `L1UC+L3UC` uncached host-USM doorbell with anti-LICM barrier in `miss-cpu.cpp`, and canonical `IQ4_NL` layout support in `slot_loan` refill verify) on Arc Pro B70 (`18,000 MiB` cache): **`36.6 → 45.1 t/s`** (`86–96%` MTP accept, `210.5 t/s` 4K needle prefill, `0/9000` slot-loan row mismatches, bit-exact post-loan `T=0` parity — surpassing the prior OpenCL `33.3 t/s` baseline).
- **Neutrino-2 FV51 + EAGLE-3 v2 NF4 (`32,768` ctx, patches `0789` / `0795`):**
  - F16 in-register `LOOP_CONTROL` (`193 → 1` graph splits, `2.60×` speedup) plus 4 KiB SLM LUT + register Wellons `mix16` + coalesced `sycl::float4` `x_s` + dedicated `cnt==1` loop + SLM-staged `route_pack` across all 4 SYCL trellis kernels (`0` register spills) on Arc Pro B70: **`30.0–30.1 t/s`** plain (`+8.7%`), **`27.4–45.8 t/s`** EAGLE-3 v2 `K=3` (`+18.7%` to `+22.3%`), **`183.5 t/s`** prefill (`+33.4%`), bit-exact `T=0` parity across all arms.
- **Fusionator SYCL tooling & binary settlement (`0701`–`0792`, `docs/fusionator.md`):**
  - `GGML_SYCL_FUSIONATOR_TRACE` with active-context close guard (`0792`, fixing probe/admission teardown interference and verified on Dory 2.0-4B), 27-entry SYCL fusion catalogue invariant (`test_ftrace_sycl_sites`), `xe2-isa-lint --max-spill 0`, and binary settlement removing dead `SSM_CONV+ADD+SCALE` (`0/192` fires).
- **Documentation & release notes:** streamlined top-level `README.md`, `llm.txt`, `docs/benchmarks.md`, `docs/models.md`, `docs/fusionator.md`, `docs/switches.md`, and `docs/release-3.0.0.md`.

## 2.0.1 — 2026-12-27

PERF (Neutrino-2 FV51 + EAGLE-3 v2 on Intel Xe2, patches 0623/0624/0625):
- **Fusionator- and `ocloc disasm`-guided Xe2 kernel optimization sprint** taking Neutrino-2 FV51 on Arc Pro B60 (32K ctx, KV `q8_0:q4_0`, 0 downgrades, 0 CPU placements, 1/1 graph splits, 2.8K needle `hit=True`, exact EAGLE-3 greedy parity, `FV51-I8-CHECK` max NMSE `3.63e-5`):
  - **Default (`GGML_OPENCL_FV51_I8=0`, exact F32):** SLM LUT raw NF `M=1` (`a0=0`), `cb65k` L2 LUT (256 KB), F16 `LOOP_CONTROL` (eliminating 144 DOWNGRADE fallbacks/token), coalesced multi-WG SG16 R51 rotation (`hsz=128/256/1024`), interleaved `moe_combine` fusion (collapsing 48 MUL + 336 ADD into 48 fused launches), and 1D concat fast path (`2.54 → 0.012 ms`) raise default `M=1` decode from `~9.0 t/s` (`0620`) / `15.6 t/s` (`0623`) to **`19.1 t/s`** (+22% over `0623`, 2.1× over `0620`).
  - **Opt-in lean INT8 DPAS (`GGML_OPENCL_FV51_I8=2`, ~7.7 GiB VRAM):** adds coalesced SG16 trellis shadow repack, one-time SG16 INT8 NF3/4/5 repack + LSC `d32x8t` block-read DPAS kernels (`128-GRF`, `0` spills across all 11 kernels), and exact SG16 INT8 LM Tier 3 cache (`234 MiB`, `422 GB/s` = 95.2% B60 roofline): **`29.4 t/s`** `M=1` decode, **`49.5 t/s`** EAGLE-3 v2 (`d=4`, `vw=1`, verify `65.5–72.5 ms`), **`985.5 pp t/s`** 8.7K prefill.
  - **Opt-in auto-sized MoE INT8 cache (`GGML_OPENCL_FV51_I8=3`):** caches exact decoded SG16 INT8 MoE experts up to `CL_DEVICE_GLOBAL_MEM_SIZE - 8 GiB` (loop-core → `gate_up` → `down` priority; 15+ layers on 24 GB B60, all 24/24 layers on 32 GB B70; `393 GB/s` = 88.5% B60 roofline): **`34.7–34.8 t/s`** `M=1` decode (**3.9×** over `0620`), **`69.7 t/s`** EAGLE-3 v2 (`d=4`, `vw=1`, `79.5%` accept / `4.03 tok/verify`, verify **`48.5–49.1 ms`**, **7.0×** faster verify), **`1,108–1,250 pp t/s`** 8.4K–8.7K prefill (**~14–20×** over `0620`/`0623`), **`933–1,436 pp t/s`** 28.8K–30K prefill.
  - **EAGLE-3 v2 GPU tensor placement (`src/llama-arch.cpp`):** moves 5 global `eagle3_v2` tensors (`TAP_NORM`, `FUSE_CH`, `STEP_BIAS`, `GATE_TGT`, `INPUT_DFLARE_NORM`) from `LLM_TENSOR_LAYER_INPUT` (CPU) to `LLM_TENSOR_LAYER_OUTPUT` (GPU VRAM), eliminating a `72.35 MiB` CPU compute buffer and `72.00 MiB` GPU→CPU PCIe copy per `inject()` call (`ctx_other` `6,746 → 296 us`, `-30.5 ms/verify`).

NEW (API & persistence):
- **Responses API session/priority KV preservation, `input_ids`, and explicit snapshots (`--responses-dir`):** adds on-disk response persistence, priority/session KV lane preservation (`preserve_kv`), raw `input_ids` support, and explicit KV snapshot endpoints, plus `backend_llama` fix so `preserve_kv=true` never short-circuits prefill `step()`.

FIX (build & CI gates):
- Fixed `-Werror=missing-field-initializers` and unused-function warnings for `build-deb.sh` (`8731ee7b`).
- Synced `ctest -L unit` gates with 2.0.0/2.0.1 ops (`572afdb7`) and `tests/test_opencl_fv51.cpp` with all 13 Pass 1–6 FV51 host-replay suites (`117/117` unit tests pass, `440/440` patches apply cleanly on `74e7f44`).

## 2.0.0 — 2026-12-26

NEW (architectures, B60 card-verified):
- **Dory 2.0 4B (`dory2`, patches 0614/0615/0619/0622):** rectangular GDN (`S_K=64, S_V=32`) in ggml core/CPU/OpenCL Xe2, `SIN`/`COS` unary (`test-backend-ops`: 147/147 pass on B60), dynamic loop count (`--llama-dory-loops 1..4`) and `per_loop`/`last_loop` recurrent KV (`--llama-dory-kv`), hybrid `attention.head_count_kv` GGUF fallback for admission, ChatML + `<think>`/`medium_effort` + Qwen3-Coder XML / `[TOOL_CALLS]` tool dialect (`ChatDialect::Dory2`), and opt-in self-speculative loop decoding (`--llama-dory-loop-draft`, GDP `rs_replay` rollback). Measured on Arc Pro B60 (0 downgrades, 0 CPU placements, 14.7% VRAM): `Q4_K_M` `k=4` 31.7 t/s (`k=2` 49.0, `k=1` 59.5), `Q6_K` 28.0 t/s, `Q8_0` 25.3 t/s, `BF16` 18.3 t/s; `--llama-dory-loop-draft 3` on `Q8_0 k=4` reaches 28.2–28.8 t/s on code/math (+11–14%, 1.08× overall, 87.6–89.6% accept, 3.49–3.69 tok/verify, 3/3 exact greedy parity).
- **Neutrino-2 FV51 + EAGLE-3 v2 NF4 (`inkling2_loop` + `fv51`, patches 0616/0617/0620/0621):** native `NF4_FV51`/`NF5_FV51`/`NF3_FV51` block types and `FV51_ROT`/`FV51_EMBED`/`FV51_TRELLIS_MM`/`FV51_TRELLIS_MM_ID` CPU + OpenCL Xe2 ops, lossless pure-Python/NumPy repacking tools (`tools/convert_neutrino2_to_gguf.py`, `tools/convert_neutrino2_draft_to_gguf.py`), and conversion/serving guide (`docs/neutrino2-howto.md`). Measured on Arc Pro B60: 4,627 MiB VRAM, 0 downgrades, 0 CPU placements, 1/1 graph splits, 12.0 t/s decode baseline; EAGLE-3 v2 NF4 proposes in 5.8 ms/draft at 61.8–71.1% acceptance (3.34 tok/verify), while multi-token `M`-tiled trellis verify/prefill optimization stays queued for 2.0.1.
- **Nanbeige 4.3 3B (`nanbeige`, patch 0618):** looped-transformer architecture port, KV sizing, and serving; minja `Parser::parseItem` patched for postfix chaining after call expressions (`visible_text(x).startswith(...)`). Measured on Arc Pro B60 (0 downgrades, 0 CPU placements): `Q4_K_M` 61.5 t/s, `Q8_0` 49.0 t/s, `BF16` 26.9 t/s.

NEW (speculation & OpenCL):
- **Fused 16-lane DFlash2 grouped causal conv (`0613`, `GGML_OPENCL_DFLASH2_CONV=1`, default off):** `test-dflash2-conv` 8/8 bit-exact (`max_err=0`, `diff_bits=0`) on B60.
- **Lossless 4-gram `--llama-copy-lookup` overlay (default off):** B60 A/B on Inkling 2 Mini + DSpark (`--llama-copy-lookup 6`): refactor/copy 76.2 → 87.0 t/s (+14.2%, 4.88 tok/verify, propose 0.29 s → 0.02 s), non-copy prose 42.2 → 44.3 t/s (+5.0%, 2.11 tok/verify), 100% exact greedy parity, 0 downgrades.
- **Q8_0 2D GEMM (`0220`/`0570`):** `max_rows` raised from 8,192 to 32,768 for 6656×19968 dense FFNs; `m` logged on DOWNGRADE lines.
- **arcwell NVMe→VRAM P2P expert fill (`0605`).**

NEW (ops): the lever check mode (TQ #302): `--check-levers` prints the tracked levers' resolved settings - every pin of
the lever cell (`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`, held against the applied tree by
`tests/python/test_lever_defaults.py`) plus arcint's own default-on serving knobs (`ARCINT_GREEDY_DEVICE`,
`ARCINT_LOGITS_INPLACE`, `ARCINT_DFLASH_FEAT_DEV`, `ARCINT_ARGMAX_SIMD`) - each with the setting it resolves (on, off,
or the number: a mode, a mask, a threshold) and the door that set it (`default`, `env` with the environment's raw
text, or `cli`; no tracked lever carries a CLI flag today), and exits; `ARCINT_CHECK_LEVERS=1` logs the same report
at boot, before the backend. Read-only: the report changes no lever default, writes no environment, and needs no
model and no card. The registry's values are held against the lever cell's pins in both directions by
`tests/python/test_lever_check_mode.py`, the resolver by `tests/test_lever_report.cpp`; no lever default changed
(`test_lever_defaults.py`, `patch_attribution_lint.py` and `test_patch_series_order.py` stay as they were).
NEW (speculation, opt-in): a greedy verify round's decision can come from the card instead of its 1 + K logits rows
(0606, `ARCINT_VERIFY_WALK_DEV`): a work-group a row kernel takes the first-index argmax of every row, the first row
where an argmax differs from the draft is the boundary, and the compact answer - the row ids, the accepted count, the
bonus id, a needs-host flag - is the round's one read; the rows stay on the card. Off: the switch is 0, the card row
is owed, and `ARCINT_VERIFY_WALK_DEV_CHECK=1` compares the device's ids against the host argmax at tolerance 0.
NEW (OpenCL, opt-in): the masked argmax of a logits row (`ARCINT_MASK_DEV`, llama.cpp 0612): a greedy
single-lane decode with a mask in its way (the think-block's end-of-generation / stop / opener ids, the
loop-guard door's ids) asks the card for the first index of the largest unmasked logit instead of pulling
the 0.95 MiB row. The sampler hands the mask's id set to the decode as mask words, the OpenCL kernel
`kernel_argmax_mask_f32` folds the row in `kernel_argmax_first_f32`'s order skipping the masked indices, and
`llama_set_logits_argmax_mask` carries the words; every id masked answers -1 and reads the row as today.
Off; a grammar's mask is a full-vocabulary pass the host owns, so a grammar keeps the row, and the door's
masked-id counters are not incremented on the device path. `ARCINT_MASK_DEV_CHECK=1` compares the masked
argmax against the host rule at tolerance 0. The card row is owed.

CHORE (branch model): retired `qfndev` into annotated tag `qfndev-history` (`d71c7ba1`); branch model is `main` + `development` (`docs/qfndev-retirement.md`).

## 1.9.7 — 2026-12-22

FIX (llama): a `GGML_OP_FLASH_ATTN_EXT` is paged when `ggml_flash_attn_ext_set_pages()` made it paged, not when
`src[5]` happens to be set (0587). One predicate answers it for the attended-length helper, the CPU plan's gather
reservation, the paged wrapper's gather and its slot clearing, and the OpenCL backend's split decline and paged
shape check, so an op that fills `src[5]` with a unified KV row list is no longer given a page table's length or
stripped of the slots the attention reads. Gate: the CPU reproducer `tests/test_unified_kv_0119.sh` (a non-paged op
with `src[5]` filled, then the embedding service's unified-KV cosine at `-np 1` against `-np 2`), which needs a
llama.cpp build and an embedding model and therefore runs by hand.

NEW (speculation, opt-in): a verify round can read the k largest (value, id) pairs of every row off the card instead
of the full rows (0588 for the graph result, `ARCINT_SPEC_TOPK` in the serving code for the round): 20 pairs a row,
640 B a round at k = 3 against 3.79 MB of four rows. A round asks for it only for one DFlash lane with a sampler
that rewrites nothing before the top-k, a one-row round keeps the full row, and `ARCINT_SPEC_TOPK_CHECK=1` reads
both and compares them against the host's top-k at tolerance 0, counting the rows whose k-th value is tied. Off: the
switch is 0 and a request's line says how many rows fell back and why.

NEW (OpenCL, opt-in): two reads that used to synchronize the card mid-decode can queue behind the graph instead
(0590 fills the interface's single-tensor read through patch 0502's batch entry, behind `GGML_OPENCL_GET_TENSOR_ASYNC`;
0591 puts a decode's sampled ids on the same route behind `LLAMA_SAMPLED_IDS_READ_ASYNC`). Unset, both take the path
they took before - a synchronize and a blocking read - so no served configuration moves until a card row prices
them; each has its `_CHECK` arm.

NEW (speculation, opt-in): the draft head computes its argmax and top-1 probability in its own graph
(`ARCINT_DRAFT_HEAD_ARGMAX_DEV`), so a draft step reads 4 or 8 bytes instead of the whole subset row; armed only
when the backend serves ARGMAX and GET_ROWS, and off.

DEFAULT (speculation): the DFlash2 candidate's deferred drafter injection ships **off** (`ARCINT_DFLASH_DEFER_INJECT`,
which the candidate work had on): the sequencing it reorders has no card row on this tree. With it on, a single-lane
verify's injection waits for the target's `accept()` - the anchor plus the accepted drafts, or the prefix before a
cut - so a rejected draft row never enters the drafter's context. A rejected-row condition warns with the row count
and the drafter keeps its rows: it never ends a request.

NEW (OpenCL, opt-in): IQ3_S on the route-packed 2D-block expert arm (`GGML_OPENCL_MUL_MM_ID_IQ3_S_2D`, 0595): the
narrow IQ3_S decode in the 2D loop, K a multiple of 256; off, gated by test-backend-ops' IQ3_S case.

NEW (OpenCL, opt-in): IQ3_S's prompt arm on the wide int8 tile (`GGML_OPENCL_MUL_MM_ID_IQ3_S_WIDE`, 0594): the
512-column band the IQ4_NL arm has, for the Flash-Next experts' default quant; off, gated by test-backend-ops'
IQ3_S cases at the served shapes against the CPU reference.

NEW (OpenCL, opt-in): Q4_K's one-token expert matvec with the blocks unrolled (`GGML_OPENCL_KQ_ID_Q4K_UNROLL`, 0593):
the same statements as the base kernel, the block count a compile-time constant, its own build at load; off, and
under the shipped `KQ_RL` default it needs `KQ_RL=0` to reach a gate/up product (the row-lane order runs first).

NEW (OpenCL, opt-in): an F32 tile for a wide K and many columns (`GGML_OPENCL_F32MM_K2560`, 0596) - the MTP
head's router at K 2,560, 512 rows and 16 or more columns, the shape the shipped F32 tiles fall through on. Same
summation order as the `l4_lm` tile, off until a card row prices it, `_CHECK` reports both arms' spread.

NEW (OpenCL, opt-in): a Q4_K expert tile on the SG16 int8 XMX units (`GGML_OPENCL_KQ_MM_ID_Q4K_I8`, 0592): the
codes enter the int8 DPAS verbatim and the `-dmin*m*xsum` term is carried by per-32 activation sums. It is its own arm
and wins over the other expert arms when asked; 0103's SG8 int8 tile needs a sub-group-8 device, so on Xe2 this is
Q4_K's only int8 tile and the fp16 tile is the arm it replaces; `_CHECK=1` reports both arms' spread. Off. **Measured
on the B70**: the first head-to-head failed 19 of 145 Q4_K MUL_MAT_ID cases and its check arm hung; the failures were
host-dispatch defects (512-thread tile launch, unzeroed skipped rows, check without conversion buffers, 2D quantizer
grid), corrected. Re-measured: all arms pass 146/146, `_CHECK` completes and reports max_abs 0.13-0.50 (a
measurement). Timing Qwen4-35B-A3B pp512/tg128: default 2757.17/106.32, `KQ_RL=0` fp16 2799.55/103.97,
`KQ_RL=0` + `Q4K_I8=1` 2721.08/103.87 t/s - correct but 2.8-3.2 % slower on prefill and equal on decode, so the
existing fp16 path is kept and 0592 is not pursued for 1.9.7 (route kernel relaunched every projection, narrow tile, low
fill at pp512). It needs `KQ_RL=0` to take a Q4_K tensor under shipped defaults. The first failure record is
superseded.
NEW (OpenCL, opt-in): the DFlash2 drafter's lattice walk runs on the card (0600): `ARCINT_DFLASH_WALK=1` keeps the
selector lattice in the draft context's h_nextn device buffer and the OpenCL backend's
`ggml_backend_opencl_dflash_walk` proc walks it there, one work-group a draft lane, copying back only the drafted ids
and counts; the serving side calls the new `llama_dflash_walk_dev` after the drafter decode, with the selector's
precondition `top_k + top_k^2 <= stride` and the host walk as loud fallback. `ARCINT_DFLASH_WALK_CHECK=1` compares
the drafted ids against the host walk over the same rows (tolerance 0, `DFLASHWALK-CHECK`). Off until a card row
prices it.

NEW (OpenCL, opt-in): two HC decode launches (0598): `GGML_OPENCL_HC_POST_RINV=1` takes the combine, its inverse
RMS and the grouped norm of one token in one launch, `GGML_OPENCL_HC_PRE_Q8_1=1` takes the Q8_0 HC up projection,
its gated pre-mix and the q8_1 activation quantize of the following K-quant product in one launch (the quantizer's own
statements and two-term encoding, into the shared `kq_q8` buffers). Both gate on their own fusion sites and shapes,
fall back to the base chain otherwise, and carry a `_CHECK` arm that compares the fused bytes against the base
launches at tolerance 0.

NEW (OpenCL, opt-in): NVFP4 `GET_ROWS` runs on the card (`GGML_OPENCL_GET_ROWS_NVFP4`, 0599): a 64-value
- `0601` (default off, `GGML_OPENCL_NVFP4_MM=1`): NVFP4 `MUL_MAT` and `MUL_MAT_ID` kernels (`mul_mm_nvfp4.cl`, matching `0599` UE4M3/E2M1 math; `_CHECK=1` GEMM-vs-matvec gate; test-backend-ops cases included). Card row owed.
- `0602` (default off, `GGML_OPENCL_NVFP4_I8=1`, `_WIDE=1`): exact lossless SG16 int8 XMX DPAS `MUL_MAT_ID` for NVFP4 (`mul_mm_nvfp4_i8.cl`, reusing `kq_route` and `kq_id8` caches; `_CHECK=1` gate). Card row owed.
- `0603` (default off, `GGML_OPENCL_MXFP4_MM=1`): Intel SG16 `MXFP4` tiled `MUL_MAT` and `MUL_MAT_ID` GEMMs (`mul_mm_mxfp4.cl`; test-backend-ops cases included). Card row owed.
- `0604` (default off, `GGML_OPENCL_Q4_0_ID_I8=1`, `_WIDE=1`): exact lossless SG16 int8 XMX DPAS `MUL_MAT_ID` for `Q4_0` (`mul_mm_id_q4_0_i8.cl`, reusing `kq_route` and `kq_id8` caches; test-backend-ops cases included). Card row owed.
block decoded as ggml's `dequantize_row_nvfp4` does, so a drafter whose weights are that type stops reading its
rows on the CPU. The kernel indexes every drawn row through the id tensor's three dimensions and strides and
every destination slice through its own, so a slice batch over dims 2 and 3 is written whole; the switch is read once
and a work-group spans a bounded power-of-two of blocks. Off, and the gate is `test-backend-ops` against the CPU
reference plus the route cell's refusals. **Measured on the B70**: with `GGML_OPENCL_GET_ROWS_NVFP4=1` all 10 NVFP4
GET_ROWS cases pass; unset keeps the CPU route.

NEW (OpenCL, opt-in): Dory's nGPT residual update keeps its row's `t` in the work-group's local memory
(`GGML_OPENCL_NGPT_SLERP_SLM`, 0597): the same statements in the same order as 0114's kernel, the third global read
of x, a and w and the recomputation of t gone, the output byte for byte the base kernel's. Taken only for a row that
fits the local memory, base kernel otherwise, off until a card row prices it, with a `_CHECK` arm that compares the
two at tolerance 0.

TEST (ladder): the k-pair walk and `Sampler::sample_k` have device-free cells beside the full-row walk's
(`tests/test_verify_walk.cpp`), the new switches are pinned off by a source-text cell
(`tests/python/test_new_switch_defaults.py`), the drafts directory is indexed and guarded
(`tests/python/test_drafts_index.py`), and the two cells the candidate work brought (the KINFO/ISA auditor and the
sweep comparator) are in the ladder.

## 1.9.6 — 2026-12-20

DEFAULT (OpenCL): `GGML_OPENCL_FEWQ_EXACT` is 0 (0582), so a Q8_0 weight times 2..16 f32 columns (a verify round, a
draft batch) takes the product 1.9.5 took, and the answers through it are 1.9.5's: on the Arc Pro B70, Qwen4-35B-A3B
Q4_K_M, 1367 rows, the release's logits against the reference read exactly the previous series' at 8 and at 3
columns (mean KL 0.0161 and 0.0165 nats, argmax agreement 96.12 % and 95.54 %, difference 0.0000; `measured-here`).
`GGML_OPENCL_FEWQ_EXACT=1` is the opt-in: the f32-activation matvec, up to `GGML_OPENCL_MV_Q8_FLAT_MC` (8, which
that arm sets when the variable is unset; the variable's own default is 0) columns
a launch with the weight blocks read once a launch, a column's sums the one-column kernel's (380,000 products
compared with `GGML_OPENCL_MV_Q8_FLAT_MC_CHECK=1`, none differs). It does not ship on because the same measurement
reads it 1.02 points below in argmax agreement at 8 columns (95.10 %, mean KL 0.0162), past the 1-point bar; at 3
columns it is inside (95.76 %, 0.0161). Record: `docs/decisions/2026-12-19-head-defaults.md`.

DEFAULT (OpenCL): the nine decode levers the intake-laminar gate kept opt-in ship on, as a set, by the operator's
decision of 2026-12-19 (`docs/decisions/2026-12-19-head-defaults.md`): `TOPK_NIB`, `PICK_WIDE`, `IDX_PAD_SG`,
`KQ_GU_SPLIT`, `KQ_RED_SPLIT`, `KQ_RED_TAIL1`, `ROUTER_RED1`, `ROUTER_TAIL1` and `SHEXP_GATE_RED1`. A value in the
environment still wins, so `=0` is each one's off switch.

DEFAULT (OpenCL): those nine ship in the **modes the measured arm carried**, not in a mode nobody priced (operator
audit ruling, 2026-12-20). The release suite's proof arm names its decode set in one lever list (`G1NINE` in its
`run.sh`), and every recorded gain of the set was taken with it: `TOPK_NIB=2`, `PICK_WIDE=1`, `IDX_PAD_SG=1`,
`KQ_GU_SPLIT=1`, `KQ_RED_SPLIT=1`, `KQ_RED_TAIL1=2`, `ROUTER_RED1=1`, `ROUTER_TAIL1=2`, `SHEXP_GATE_RED1=1`.
`TOPK_NIB`, `ROUTER_TAIL1` and `KQ_RED_TAIL1` therefore ship 2 in `ggml_cl_lever_default()` (`0568`) and the other
six 1; the modes before this correction were all 1, which is three of the nine away from the arm they were measured
in. The cost of the change is what it buys: `TOPK_NIB=2` reads the rows of counts a row a lane, `ROUTER_TAIL1=2`
keeps the tail's logits by block reads, `KQ_RED_TAIL1=2` is the row-lane tail of the arm - each is the mode the
proof ran, and no separate price of the two modes against each other is recorded. An override still wins verbatim:
`=0` off, `0/1/2` a mode. The switch-default cell pins all nine at these values and goes red on any other.
Record: `docs/decisions/2026-12-19-head-defaults.md`.

DEFAULT (OpenCL): `GGML_OPENCL_MV_Q8_FLAT_MC` is **0**, off, so the flat q8_0 few-column product (`0580`) is taken
only when a start asks for it (operator audit ruling, 2026-12-20). It was 8 in this head. The reason is the lane's
own negative arm: alone the path was slower than the flat kernel a column (inject 8192x260 26.9 -> 37.2 us,
MUL_MAT 11,030 -> 11,163 us a step), it changes the numerics of the products it takes (a column's sums are the
one-column flat kernel's rather than the int8 product's), and no served speed row of it on this head exists. It
already sits behind `GGML_OPENCL_FEWQ_EXACT=0`: with that shipped default the int8 few-column product serves Q8_0
at 2..16 columns, so a default start reaches neither path. A `GGML_OPENCL_FEWQ_EXACT=1` start sets
`MV_Q8_FLAT_MC` to 8 by itself - that arm is its own decision and keeps it. `MV_Q8_FLAT_MC=<1..8>` is the opt-in,
the 0..8 clamp and the `_GRF`/`_CHECK` switches are unchanged. The switch-default cell pins it at 0 in the audited
half. Record: `docs/decisions/2026-12-19-head-defaults.md`.

RULE (OpenCL, disclosed): the off-unless-proven rule of `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`
admits a **prefill proof** beside its decode proof (operator audit ruling, 2026-12-20). A decode proof is token
parity with a mean KL no more than 0.03 nats worse than the baseline arm; a prompt-side fusion leaves the decode
graph untouched, so no such figure of it exists, and demanding one kept the three prefill levers off until further
notice rather than until they are proven. A prefill proof is byte-exact CHECK rows on the shipped tree (0
differing), a prefill wall row, and token parity on the prompt (identical text md5). The 0.03 nats bar is unchanged
and binds wherever a decode KL figure is stated: a section that states one worse than the bar is no proof in either
shape. The device-free cell reads both shapes and still goes red on a pin that ships on without one. Nothing is
enabled by this entry alone: `GGML_OPENCL_CVT_FUSE` (`0569`), `GGML_OPENCL_F32MM_BM` with
`GGML_OPENCL_F32MM_GATE1` (`0570`) and `GGML_OPENCL_HC_NORM_ROW` (`0571`) shipped 0 with it, and the measurement that
turns them on is the Sweep entry below. Record: `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`.

SWEEP (OpenCL, disclosed): the three prefill levers ship **default-ON** - `GGML_OPENCL_CVT_FUSE` **7** (bits 1, 2, 4:
swiglu, mul and silu), `GGML_OPENCL_F32MM_BM` **1**, `GGML_OPENCL_F32MM_GATE1` **1** and `GGML_OPENCL_HC_NORM_ROW`
**1** - by the operator's measurement-gated ruling of 2026-12-21, on the prefill-on/off arm of the shipped series:
every site's CHECK row reads **0 differing**, the mean KL against the all-off baseline arm is **0.0000 nats** (bar
0.03), the argmax agreement is **1.0000** (bar: within one point of 1.0) and the greedy answer set is
**byte-identical** (the same text sha256 in both arms, sha256 957215f808c5b89a... on the first served model and
176b51a2480419f1... on the second). Before this entry all four switches shipped 0, so a start that sets nothing now
runs the fused prompt graph; a unit that wants the unfused chain back sets `=0` on the lever it wants off, which
stays the named kill switch for each of the four. The three levers' default and the parse that reads it are pinned
by the device-free switch-default cell, which also reads the four proof sections of
`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`; the rows are in `docs/prefill-lever-proofs.md`.
Not part of this entry: no wall row of the three on this head is quoted here, and the levers' correctness claim is
the arm's, at the depths and models it ran. Record: `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`.

NEW (speculation): a watchdog on every drafter arm (`--llama-mtp`, `--llama-dflash`, DSpark). After a run of
consecutive verify rounds with no draft accepted the drafter's state for that lane is reset and a warning names the
lane and the count; after the third reset in one request drafting is off for the rest of that request and the target
decodes alone. The run that counts depends on the draw: 8 rounds with at least 24 drafts proposed under a greedy
target, where the drafter's pick and the target's are the same argmax and eight misses mean a stale drafter; 64 rounds
and 192 drafts under a sampled target (temperature above 0, top-k not 1), where a near-flat row makes eight misses an
ordinary streak. The thresholds are constants, there is no switch; the rule is `src/exec/spec_watchdog.h` with its
cell `tests/test_spec_watchdog.cpp`. The answer is the target's either way; what changes is that a drafter that has
stopped agreeing with its target stops costing verify rounds.

LOG (decode): the decode line says how much of the greedy decision still leaves the card — `rows pulled N of M steps
(K from the card)`, one step a plain decode step or a verify round, K the decisions the card's argmax answered — and
`/metrics` carries the three as counters (`arcint_logits_rows_pulled_total`, `arcint_logits_rows_device_total`,
`arcint_logits_steps_total`). A path that counts nothing keeps the line it had. Cells: the greedy decision against the
row's own draw on rows of 1 to 4096 values, and every case the card's hint is declined for.

LOG (speculation): a DFlash drafter's rounds appear in the MTP window trace, and the line records the arm's own floor.
The per-round record (propose, verify, the round's own duration, the accepted and emitted counts) was gated on the arm
not being a DFlash one, so a reading of a DFlash arm's rounds had nothing to read; the switch `ARCINT_MTP_TRACE` is now
the only condition, the line's fields and format are unchanged, and `minp` carries `--llama-dflash-min-p` for those arms.
A DFlash round writes `p=` empty: its selector picks drafts from transition scores, not from a head probability.

FIX (speculation): the DFlash2 and DSpark drafters read the target's layer inputs where the target produced them.
The target keeps the enabled layer inputs in a device buffer and the drafter's injection batch names their rows there
(`llama_batch_ext_add_embd_row`, the pin's own `draft-dflash` path), so on a card that path needs no row of them to
cross the host; the host copies stay the fallback for a tap list that does not ascend (the buffer holds the layers in
ascending layer id order) or a drafter whose backends cannot read the buffer. DFlash2 also stops extracting the prompt
rows its plan leaves out: a decode whose rows its window never reaches asks for no layer inputs at all, which is most
of a long prefill's decodes. The values are the same tensors either way, so the taps, the drafts and the answers do
not change. Records: `docs/llama-engine.md` (what the two drafters read), the patch README's DSpark deviation table,
and `tests/test_dflash_plan.cpp` for the row rule.
`ARCINT_DFLASH_FEAT_DEV=0` keeps the host copies; `ARCINT_DFLASH_FEAT_DEV_CHECK=1` keeps the host extraction beside
the device buffer, compares every row bit for bit and logs the rows compared and the mismatches (0584). A missing
precondition is a warning with a refusal count, never a silent fallback, and the lines that name the feature source
print without `-v`. The device buffer is counted as context in the memory breakdown (about 80 MiB at a batch of
2048), so the fit check sees it.

LOG (llama): `LLAMA_DECODE_TIMING=1` reports a drafter's context apart from its target's (0586).

CONCURRENCY (OpenCL): one backend context per device is shared by every backend handle of that device, so two
threads of one process (a test harness with `-j N`, a host that opens the device twice) reached the same kernel
objects, the same argument state and the same queue unsynchronized: the first touch could build two contexts, the
lazy kernel build was guarded by a plain flag, the kq2d tuning loop released the slot it found, and `graph_compute`
set shared kernels' arguments per launch. The first touch, the lazy build and one graph's dispatch are now
serialized and the kq2d slots are swapped local-then-assign (`0583`). A unit runs one slot and one graph at a time,
so the locks are uncontended on the served path; no default, switch, lever or env name changes.
Record: `docs/decisions/2026-12-19-opencl-one-context-many-threads.md`.

DEFAULT (OpenCL): the prefill levers under audit ship off unless a proof is on record — the conversion fusion, the
F32 tile lever (two switches) and the hc row block, per
`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`. A unit that wants a fused path sets its switch; with
the shipped values at 0 an unset switch is off, and a unit that relied on one being on has to set it now. The nine
decode levers of that audit are the exception named above.
DEFAULT (OpenCL): `GGML_OPENCL_FUSE_QK_NORM_ROPE` is 0 again, the value the card window that priced it recorded. A
served A/B measured the off arm 1.5-3 % slower, inside that window's own production spread of 2.56 % (coder) and
2.78 % (agent) — no gain is established either way, and a fusion with no proven gain does not ship on.
DEFAULT (OpenCL): `GGML_OPENCL_CONCAT_SMALL_MAX` is 16384 elements again, the value with a measured basis. The
64-fold raise had no measurement of the prefill path the knob exists for; on decode, 16384 was the fastest of the
three values a served window measured (16384 +3.9 % coder and +2.5 % agent in decode tokens a second against the
raised limit, 65536 -1.0 % and -2.7 %). A start that wants the wide limit sets the switch.
DEFAULT (OpenCL): `GGML_OPENCL_GDN_RS_INTEL` is off. It serves a verify round's gated delta net on a kernel whose sums
are the generation kernel's, not the reference kernel's, and no exactness row on the served path exists for it.
DEFAULT (OpenCL): `GGML_OPENCL_MV_Q8_ROWSPLIT_MC` is 0. Its identity is recorded at the kernel (the rowsplit kernel a
column as the reference); a served-path parity, KL or speed row does not exist.
FIX (OpenCL): `mul_mv_q8_0_f32_flat.cl` defined `kernel_mul_mv_q8_0_f32_flat_mc` twice — the verify-batch form with
a bias and the FLAT_MC_NC block form sit under guards that both hold in an NC build, so that build was one program with
two definitions of one name: a compile error, a null program and the host's fallback with `built=0`, which is why the
few-column verify kernel never ran in the configuration it was written for. The NC form is
`kernel_mul_mv_q8_0_f32_flat_mc_nc` now and the `clCreateKernel` that builds it asks for that name; neither kernel's
arithmetic changed.

FIX (OpenCL): the seven launch sites the attribution cell had exempted now carry their ftrace hook and the exemption is
gone; the GDN glue's fusion has its catalogue row (its chain and its downgrade fact), so the catalogue's exact-count
rule covers it instead of a blanket exemption.
FIX (tests): the q/k norm + IMROPE switch cell pins the default the backend resolves instead of a dead initializer, the
FA delay cell pins the merge selection again with the full expression, the fusion catalogue checks an exact expected
count per name instead of "at least one", the two bit-exact fusion cells are held to the unfused chain's bound
(1e-7), and the drafter's mask-id fallback has a device-free test.
NEW: every default-on path that flips a switch reports the value it resolved (`TAKEN … path=fewq-exact`,
`flat-mc`, `rs-intel`, the compact-head logits row), and the switch registry and the patch records cover the shipped
series (0518-0586), with the build-time options named beside them.
NEW (tests, tools): the attribution lint defines its trailer grammar and holds its frozen record against a pinned
identity, so silencing it by appending a key fails instead of passing, and a recorded contradiction is reported rather
than corrected; the lever-default pin holds every lever's shipped default against the decision record and reads a proof
only where a section names a record that exists in the tree; the kernel-definition cell parses the `#if` structure of
every `kernels/*.cl` of the applied tree and fails when two definitions of one name are satisfiable together — it is
the cell that would have caught the duplicate above.
FIX (docs): the 1.9.5 section of this file exists at the tag instead of "Unreleased", and the q8_mc line says the
switch's arm is the slower one.
FIX (config): `--lane-ctx` is refused at the start, with the reason and the patch that owns it. The named-lane mode
turns on llama.cpp's unified KV pool, and that pool is the known issue: patch 0119's slot collision, the same wrong text
for every prompt. One context (`--n-ctx`) and equal lanes (`--parallel N`) are unchanged, and the stub keeps its lanes —
that is where the device-free lane cells run.

## 1.9.5 — 2026-12-17

Laminar decode (the xe-gap campaign's step pipeline, 0518-0568): the host gap between launches of a Qwen4 decode step
is reduced by fusing more of the graph into fewer, wider launches — the CVT producer epilogue, the pooled indexer
with norm and rope, the grouped GDN layer glue, the sparse flash attention levers, the K-quant column fusions, and
the G1 defaults shipping on. Laminar prefill batch1 (0569-0571): the K-quant f16 column from the SwiGLU mul and
silu, the F32 skinny GEMM tiles for the router and the shared expert, and the hc-combine with the grouped norm of
a prompt batch. The env switches GGML_OPENCL_CVT_FUSE=7, GGML_OPENCL_HC_NORM_ROW=1 and GGML_OPENCL_F32MM_BM=1 are
new and default off (production units set them). FIX: hc arch's embedding rows are n_embd_out wide, not n_embd; a
model with hc > 1 crashed with `--embedding --pooling none` (0572). The verify-column Q8_0 flat product
(0574-0577) is opt-in via `GGML_OPENCL_MV_Q8_MC=1` and off by default: the switch's arm is the slower one, +56 %
decode ms/tok at MTP=2 on the Arc Pro B70 (13.4 against 8.6 ms/tok), so it is not to be enabled on a unit.

The embeddings surface: `POST /v1/embeddings` in the OpenAI shape and `POST /embeddings` in llama.cpp's own, both
behind `--embedding` and both refused with llama.cpp server's own 501 without it. `--pooling {none,mean,cls,last}` and
`--embd-normalize N` are load-time properties of the context the mode creates — a pooling or a norm on a language unit
is a start error, not a silently ignored flag — and a request's own `embd_normalize` overrides the norm per call (`-1`
or `>= 0`; lower is a 400, where upstream would run the p-norm with a negative exponent). The input shapes, the refusal
strings, the response objects and the norm are ports of llama.cpp server's `handle_embeddings_impl`,
`format_embeddings_response_oaicompat` and `common_embd_normalize` at the pin; the ported normaliser is bit-identical
to upstream's on the norms -1, 0, 1, 2, 3 and 5 (`measured-here`, 2026-12-13, device-free). A token id in an input is
checked against the vocabulary — negative, past it, or wider than a 32-bit int is a 400 naming `input` — where upstream
reads the number into an int and decodes whatever it got. `/props` and `/v1/models` publish `n_embd` and the pooling,
and both routes are on the endpoint list whether or not the unit serves them.

`--embedding` makes the micro-batch the whole batch (`n_ubatch = n_batch`, so `--prefill-chunk` is the flag that lifts
it), and an input the pooling cannot hold is a 400 naming `input`: a `mean`/`cls`-pooled one longer than the
micro-batch, and any input over the micro-batch of a model whose attention is not causal (a chunk of a non-causal model
sees itself alone, so it is not chunked at all; upstream clamps `n_batch` at start and serves the last chunk's pool).
An input over the lane answers the route's own `context_length_exceeded` body with the numbers. OpenAI's `dimensions`
is refused by name unless it is the width this unit serves (a JSON `null` is the field absent), where llama.cpp server
does not read the field at all and answers the full width to a client that asked for a prefix. An embedding request
leaves its lane with no cells and no recorded tokens — cleared on entry and on every exit, a refusal included
(`exec/lane_guard.h`) — so the next request on that lane starts from position 0. `--embedding` with named lanes is
refused at the start: the lanes share one KV pool (llama.cpp's `kv_unified`), and a pooled row read from a shared pool
is not the row a lane of its own answers; so does a lane count above one, because a request holds the context from its
first chunk to its pooled row and a second lane's decode would wait behind it. `--device CPU` starts llama.cpp's CPU backend with no card in the model's
device list and refuses the flags that place something on one (`--llama-expert-cache*`, `--llama-dory*`,
`--llama-mtp`/`--llama-dflash-gguf`, `--tts*`), unsetting an inherited `GGML_OPENCL_DEVICES`.

Measured (`measured-here`, 2026-12-14): Qwen3-Embedding-0.6B (Q8_0, 1024 floats, pooling `last`), 20 inputs of 0 to
2000 characters (514 tokens together), 20 of 20 rows at cosine 1.00000000 against llama.cpp server built from the same
pinned tree, both on the CPU path, largest vector-norm deviation 5.01e-08 against a gate of 0.999. The reference runs
`-np 1 --no-kv-unified`: the same tree with a unified pool answers a different hidden state for a single 3-token
sequence. The stub serves the whole surface without a model or a card, so the contract is device-free tested
(`tests/test_embeddings_oai.cpp`, `tests/test_lane_guard.cpp`, the embeddings section of `tests/roundtrip.sh`). Not
measured: a card run, `mean` or `cls` pooling against the reference, any input longer than one micro-batch, and a
model with non-causal attention. No unit file or package ships the mode yet (`docs/embedding-service.md`).

The context's embeddings output is set once, at the load, and never toggled per request: `llama_set_embeddings` lands
on llama.cpp's scheduler as a re-reserve on every value change, so a per-request toggle rebuilds the graph and its
buffers on the way in and again on the way out for a flag that cannot change inside a unit. The pooled modes pay for
that with the LM head, and the price is stated rather than hidden: a context that outputs embeddings with a pooling
other than `none` builds no LM head at all (`build_logits` drops `t_logits`), so `--embedding --pooling mean|cls|last`
is a **vector unit** — the language routes refuse with a 400 naming the pooling — while `--pooling none` keeps the head
and serves both. Its host output buffer is the pooled rows alone, `n_embd` by the sequence count, and never a `n_vocab`
logits row per output of the batch (llama.cpp patch 0523 sizes that buffer for a pooled context by its sequences, not
by its outputs); the pooling-none unit keeps the LM head and pays for the logits rows it can actually read.

**Runtime dependency:** as in 1.9.4: llama.cpp `74e7f44` (ggml-org/llama.cpp, 2026-12-03) with `contrib/llama.cpp/patches` applied in byte order (`apply-series.sh`), compiled into arcint; the series is 399 patches (339 in 1.9.4), 0518..0577 new; the host needs the OpenCL ICD loader and Intel's compute runtime.

## 1.9.4 — 2026-12-14

A Qwen4 decode step spends less time waiting between its launches and asks the card for one number instead of a whole
row: at 4,096 and 16,384 tokens behind the prompt a step takes 10.54 and 10.95 ms where every switch off reads 11.51
and 12.02 ms, the 256-token greedy texts are identical at both depths in the one-column capture the KL pair uses and
the KL against the all-off capture has mean 0 and maximum 4.4e-5. The ids a serve draws do move: at temperature 0
1.9.4's differ from 1.9.3's on all 7 comparison prompts, `GGML_OPENCL_MV_Q8_ROWSPLIT=0` alone restores 1.9.3's ids on
all 7, and the answer set at temperature 0 is unchanged (4 of 4 answers, the needle at 100k and 120k, CSV 10 of
10 in 3 of 3 runs). At the unit's own sampling (temperature 1.0, top-p 0.95, top-k 20) ten seeded answer runs over
1234..1243 score 7 runs at 10 of 10 against 1.9.3's 6 (one-sided Fisher p=0.825) and mean 8.20 against 8.00 cases a
run: not significantly worse. **Known issue:** named lanes (`--lane-ctx`, which turn on llama.cpp unified KV)
produce wrong output on this and earlier builds (measured on the CPU backend: identical garbage across prompts);
do not use `--lane-ctx`. The defect is patch 0119's slot collision, older than 1.9.3's series, so 1.9.3 and
earlier show it too. Default starts (`--parallel`/single lane) are unaffected. The series is 339 patches (309 in 1.9.3). The units are the operator's.

**Runtime dependency:** as in 1.9.3: llama.cpp `74e7f44` (ggml-org/llama.cpp, 2026-12-03) with
`contrib/llama.cpp/patches` applied in byte order (`apply-series.sh`), compiled into arcint; the host needs the
OpenCL ICD loader and Intel's compute runtime.

**Read first — what changes with no switch set:**
- **A cut tool call is marked as one on the chat route** (`code`). A turn that the token budget, the loop guard or a
  cancel ends inside a tool-call block still serves that call, with no switch set (`--tool-call-cut item`, its default).
  1.9.3 served it as an ordinary call, `finish_reason` the only signal a client had, and the words the model wrote
  after the call's name were swallowed into the call's `arguments`. The entry now carries `status` `incomplete` with
  `incomplete_details.reason` `tool_call_unterminated`, the words the Responses route's item uses, and that prose is
  the message's text, where a turn without a block puts it. A complete call's entry is unchanged.
- **GPT-OSS's prompt attention takes Q and P as two f16 halves** (`measured-here`). 1.9.3's head-64 XMX form rounded
  them to one f16 half; the two halves keep the product's precision for 1 % of the prompt speed. Against the decode
  path's logits on the Arc Pro B70 (8 contexts of 2,048 tokens): KL 0.0249, 1.9.3's form 0.0264 and 0.0228 with the
  form off, no worse than 1.9.3's form within the per-context spread; the prompt 2,328 against 2,353 t/s, one run each.
  `GGML_OPENCL_FA_DPAS_64=f16` (or `1`) restores 1.9.3's form, `0` the
  previous kernel.
- **A decode step's gaps close and its neighbouring products share a launch** (`measured-here`, patches 0488-0517).
  The logits read is queued behind the graph and the argmax the step needs comes back from the card, so the row stays
  where it was computed; a staged input write moves no epoch, and a synchronize with nothing enqueued since the last
  one is skipped. The products of one activation that sat next to each other in the graph run as one launch
  (`mv_pair` and its GLU and far forms, `mv_flat2`, the hc pre-mix, the F16 pair, `moe_gu`/`moe_guq`), and
  sigmoid-then-scale, a step's shared expert and its hc sites take one launch each. Kernels: the sparse decode's merge
  computes its exponential once and its mask compaction reads the mask once, the odd q8_0 blocks of its K and V are read
  in one go, the wide-K q8_0 matvec of a few hundred rows splits K across sub-groups, the q8_0 block reads serve the
  flat, rowsplit and expert products, and top-k is a radix pass with two barriers.
  On the Arc Pro B70, a step at 4,096 and 16,384 tokens behind the prompt: 10.54 and 10.95 ms against 11.51 and 12.02
  with every switch off (`ARCINT_GREEDY_DEVICE=0` and `ARCINT_LOGITS_INPLACE=0`, the patches' `GGML_OPENCL_*` knobs),
  mean KL 0.000000 and maximum 0.000044 against the all-off capture, the 256-token greedy texts identical at both
  depths in that one-column capture, MTP-2's acceptance 3 to 4 % higher.
- **A serve's greedy ids move against 1.9.3, and the answer set does not** (`measured-here`, `code`). At temperature 0
  the ids a 1.9.4 serve draws differ from 1.9.3's on 7 of 7 comparison prompts, the first difference after 45 to 230
  tokens. `GGML_OPENCL_MV_Q8_ROWSPLIT=0` alone brings 1.9.3's ids back on 7 of 7. The sampler switches are not the
  cause: `ARCINT_GREEDY_DEVICE=0`, `ARCINT_LOGITS_INPLACE=0`, `ARCINT_ARGMAX_SIMD=0` and `LLAMA_SAMPLER_FAST_TOPK=0`,
  each on its own, leave the ids differing, and each is inert at temperature 0 on this path by reading (the spec lane
  samples the host rows, the argmax index is identical by construction, a greedy draw returns before the top-k
  collection). The difference is the q8_0 row-split rounding of 0488 and 0512, intended numerics, so the answer set
  decides and it is unchanged at the unit's own flags — 4 of 4 answers, the needle found at 100k and 120k,
  the CSV task 10 of 10 in 3 of 3 runs. The KL pair above runs the one-column decode path, so it does not reach the
  multi-column verify's logits; the ids A/B above does, and that is where the divergence sits.
- **The sampler takes the card's argmax and works on llama's own row.** `ARCINT_GREEDY_DEVICE` (default on, one lane)
  lets a draw that would be the plain argmax take the index the card computed for the step, without the row; a draw
  that a mask, a penalty, the loop guard's door or a grammar can change reads the row as before, and
  `ARCINT_GREEDY_DEVICE_CHECK=1` compares the card's index against the sampler's own over the row. `ARCINT_LOGITS_INPLACE`
  (default on, one lane) hands the sampler llama's row itself instead of a copy (its masks and penalties land there;
  the next decode rewrites the row whole). Both are off with more than one lane, where the copy stays.
- **`llama-perplexity` can score only the tail of a chunk** (`LLAMA_PPL_TAIL=<n>`, default the second half), so a deep
  context is scored over a short tail without holding a chunk of logits on the host.

**Fixed:**
- **A Harmony tool call's stream span brackets the whole call block** (`code`). In token mode on the Responses route
  (GPT-OSS), the recipient prefix ` to=functions.` arrives split across token pieces; 1.9.3 read it one piece at a time,
  opened the `tool_call` span late or not at all, and, because the block's closer is the end-of-generation token the
  backend stops on, closed a complete call as `truncated`. The span now opens at the piece the prefix begins in and ends
  on the closer; a block the generation limit cuts still ends `truncated`.
- **The renderer material names Harmony's block frame** (`code`). For a Harmony template the material carries
  `special_tokens.frame` (the open, channel, message, constrain and end ids and the recipient prefix) and names
  `parser.tool_calls` `harmony/1`, so a client renderer splits a turn by the same ids the engine streams. Other
  dialects' material is unchanged byte for byte.

**Added:**
- **Two shapes of the served sparse decode in the op suite** (`code`, `test-backend-ops`): the QSA decode shape (2 KV
  heads, 16 query heads, head size 256, a q8_0 cache) with a mask that keeps 2,051 cells, one that keeps 3 and one that
  keeps all, for one query row and for the rows of a verify step; and that shape with its sparse selection in the eval
  suite, on the q8_0 and q4_0 caches.

**Known items:**
- **The prefill at a 2,048-token ubatch has no row in this release.** It is a separate measurement at the production
  flags and was not run for 1.9.4; the prefill rows here are at the batch the unit serves. The rows in this section are
  `measured-here` or `code`; the decode rows are Qwen4-35B-A3B, the prompt row GPT-OSS 20B Q5_0, both on the Arc Pro
  B70.

## 1.9.3 — 2026-12-11

GPT-OSS 20B (Q5_0) answers 6 % faster and reads its prompt 11-27 % faster on the XMX attention kernel, a looped
Flash-Next applies all its adapters, Inkling's attention reads one form of indexed bias, and `--llama-allow-spill` bounds
the spill (a unit whose budget is smaller than its spill started on 1.9.2 and is refused). 309 patches. The CSV task's
first comparison (1 perfect run of 10 against 7) was not independent — its five runs shared one prompt state — and the
operator took the repeat at 40 runs an arm, 20 against 17.
Full record: git history at tag v1.9.3 (CHANGELOG.md before the 1.9.6 sweep).

## 1.9.2 — 2026-12-10

GPT-OSS speaks its own chat format (Harmony from the served template: reasoning in `reasoning_content`, calls parsed),
the looped Qwen models load and serve, a `reasoning_effort` outside a template's closed set maps to the nearest level it
names, the copy kernels split a destination ordinal once (the 1.9.1 Inkling decode gap explained) and Q5_0 experts run on
the card. A multi-card host refuses a start that names none; `--llama-allow-spill` becomes a GiB budget but does not
limit the spill yet. 287 patches. Greedy decode at 4k on Flash-Next read 43.2 against 39.1 t/s with nothing to explain
it — **not claimed as a gain**; the census tool's empty FDINFO row was its own parser, not the driver, so its earlier
VRAM samples carry no information.
Full record: git history at tag v1.9.2 (CHANGELOG.md before the 1.9.6 sweep).

## 1.9.1 — 2026-12-08

Inkling 2 is served again (0365 puts one bias on the indexed attention op, lifting 1.9.0's refusal), Qwen4's reasoning
lands in `reasoning_content`, a tool call the turn ends inside is reported as cut, and the tools block keeps the
client's key order. 250 patches. Known: Inkling 2 Mini decodes -8.1 % at 4k and scores 0 of 10 on the greedy CSV task
against 10 of 10. Runtime dependency as in 1.9.0, except that 0362 inserts `GGML_OP_CONV_STATE_STORE`
(`GGML_OP_COUNT` 108): every op after it is numbered one higher, so tools built against 1.9.0's headers must be rebuilt.
Full record: git history at tag v1.9.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.9.0 — 2026-12-07

The llama.cpp pin moves from `3e4dfa8` to upstream `74e7f44` (2026-12-03) with the series ported onto it, Qwen4-35B-A3B
serves with its own template, and two patches take the 9-15 column products off the generic GEMM. **Inkling 2 is refused
at load** (the new base's dense bias path reads KL 0.3367 and reserves 51,219 MiB): keep it on 1.8.4 until 1.9.1.
Accepted losses, operator: the 27B agent's prefill -2.5 % at 4k and -1.9 % at 32k for +18.1 % decode, and Flash-Next's
prefill at 32k -20.6 %. 235 patches. Runtime dependency: the new pin; upstream renumbered the ops, so 1.8.4's graph
exports and every tool built against them must be redone.
Full record: git history at tag v1.9.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.8.4 — 2026-11-29

Inkling 2 Mini gets its own drafter, DSpark (opt-in), and the dense 27B a decode flash-attention kernel for verify rows at
q8_0 K / q4_0 V (`GGML_OPENCL_FA_DEC27=1`), around a batch of corrections (writes into a split q8_0 / q4_0 tensor,
checks that tested nothing and said OK). 196 patches. **Power, for every number from here on:** the cards are measured
uncapped at their default limits; earlier releases were measured at 165 W / 220 W, and the rows taken then say so — a
number of one kind is not compared with one of the other. DSpark's KL gate and 0227 off the B60 are owed.
Full record: git history at tag v1.8.4 (CHANGELOG.md before the 1.9.6 sweep).

## 1.8.3 — 2026-11-27

Context checkpoints come back at q8_0 / q4_0 K/V on OpenCL (0209 performs the restore's writes), `--tool-grammar`
constrains Inkling's calls, and opt-in Xe2 switches for its prefill and decode land: as one configuration at 8:4 K/V,
+17.9 to +20.0 % prefill and +9.1 to +9.4 % decode against the 1.8.2 unit at 8:8. Retracted: the earlier 0.622 reading
was `test-backend-ops`' own NMSE, not a second result, and the probe's answer-level arm did not separate the trees and is
not evidence. Not delivered, open: the weights-only rule for the split conversion.
Full record: git history at tag v1.8.3 (CHANGELOG.md before the 1.9.6 sweep).

## 1.8.2 — 2026-11-25

Inkling 2 Mini's prompt cache: 0210 makes the tokenizer take a whole-word vocabulary entry whole (337 entries were split,
and each such turn re-read the whole prompt), and a response's tool call ids are numbered after the highest one already
in the history (repeated ids rewrote earlier prompt text). Conversations begun on 1.8.1 re-read once; a rare miss stays
when the model samples a split the tokenizer would not produce.
Full record: git history at tag v1.8.2 (CHANGELOG.md before the 1.9.6 sweep).

## 1.8.1 — 2026-11-25

A start that does not fit the card is refused (the spill guard; `--llama-allow-spill` restores 1.8.0's behaviour), a
checkpoint resume with a q8_0 / q4_0 K or V cache is refused because its restore wrote positions but not bytes, and
Gemma 4 E4B, Granite 4.2 8B and Mistral Small 3.2 24B drop to tier "runs". Fifteen request fields that would change the
answer are refused 400 instead of dropped. Inkling 2 Mini's code defaults become its production unit's. The depth-mix
history keeps a retraction: the "norm weight through a view" defect and the earlier reading of the page fault were
**wrong** (it was the cross-pass messages' layout; the fold is back).
Full record: git history at tag v1.8.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.8.0 — 2026-11-22

Thinking Machines' Inkling 2 Mini is admitted and served, flash attention gains its indexed relative-position bias and
sinks, and the bias in the quantized pairs' prompt path is fixed: with q8_0 K and V the mean KL at 32,768 tokens was
0.0370 and the needle was missed; after the fix 0.005965 / 98.065 %. Sampling with top-k off no longer sorts the
vocabulary (354.9 s of 900.4 s of decode before). The series applies in byte order whatever the locale, and Alchemist
(the A770) is untested from this release on: its paths stay in the series, no gate runs them.
Full record: git history at tag v1.8.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.7.0 — 2026-11-18

New, opt-in and experimental: the KV window, so a context larger than the card's free memory can be served — a resident
page pool, streamed pages over a page table and a copy queue overlapping the layer before (at 120,000 of 131,072 tokens
170.6 ms a decode step against 292.6, bit-identical to the serial stream). The development windows' overlap figures
before 0131m/0131n (262 against 453 ms at 261,000 tokens; 116 against 161 at 65,536) were taken with those ordering
defects and are **withdrawn**; 261,000 tokens were not re-measured.
Full record: git history at tag v1.7.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.6.2 — 2026-11-12

Dory's start-time memory forecast is rebuilt from the driver's own resident figure (the old 92 % rule stood 269 to 533
MiB low) and `--llama-dory-max-loops` lets a request pick its loop count by its reasoning effort. The chat surface gains
`force_nonempty_content`, `--chat-template-kwarg` as a unit default, `--chat-template-file`, listed string values in
`--tool-grammar`, `ARCINT_RAW_TRACE` and a repeated closer that no longer reaches `content`. On the kernels: few-column
Q4_0 / Q8_0 / IQ4_XS / IQ4_NL read each weight once, dense Q3_K and Q2_K run on the card, and Dory's forward halves its
launches (decode +37 to +50 %).
Full record: git history at tag v1.6.2 (CHANGELOG.md before the 1.9.6 sweep).

## 1.6.1 — 2026-11-07

Gemma 4 E4B runs on the fast path at both KV types: flash attention at head size 512 on Intel moves the seven
full-attention layers off the CPU (q8_0:q4_0 prefill 176-246 to 1,905-2,053 t/s, decode about 65 to 75.5), and the
f16-KV decode defect behind KL 3.37 is fixed (0.0044). Dory1.0-4B is admitted and runs on both cards. The copy fix is
worth 14.7 to 23.7 t/s decode on the A770; the arm without it printed no DOWNGRADE line, the gap 1.5.4 closes.
Full record: git history at tag v1.6.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.6.0 — 2026-11-07

The coder's prompt expert products run on int8 DPAS on Alchemist without local memory (prefill at 4,096 tokens 1,915 to
2,150 t/s, at 41k 845 to 962), and a head file with no `output.weight` serves the MTP context rows (the base model's
unpruned head on the pruned trunk is +4.7 % tokens a ms on identical text; the head file is not shipped). Gemma 4 E4B
and Granite 4.2 8B are admitted, sampling defaults come from the model card, and `--llama-checkpoints N` above 0 is
refused on a model with no recurrent memory.
Full record: git history at tag v1.6.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.5.4 — 2026-11-06

A downgrade says so: a path other than the one a weight's type promises logs one `DOWNGRADE src=opencl <key>` line the
first time the key occurs and counts on `/props` `downgrades` (the coder's Q8_0 had run the generic kernel for months
with no sign of it). The release gate checks the path, not a readiness flag: a unit fails on a key outside its expected
list, and a real token-mode turn at every effort is what passes.
Full record: git history at tag v1.5.4 (CHANGELOG.md before the 1.9.6 sweep).

## 1.5.3 — 2026-11-06

Dense Q4_0 and Q8_0 weights on int8 DPAS without local memory (found by pricing IPEX-LLM's lead): served Llama 2 7B f16
KV 2,339 to 3,990 t/s on the B60 and 1,963 to 2,611 on the A770. On the coder prefill at 41k goes 784.5 to 845.4 t/s and
its greedy text changes through the prefill's rounding — the operator took the prefill with that recorded. This gate had
no token-mode leg: a `token_mode: ready` on `/props` is a pre-flight, not a served turn.
Full record: git history at tag v1.5.3 (CHANGELOG.md before the 1.9.6 sweep).

## 1.5.2 — 2026-11-06

`--think-budget N` caps a turn's reasoning tokens and forces the think block's closer at N (what a long non-repeating
block needs, which the loop guard cannot see), the listening socket uses `SO_REUSEADDR` so a second instance is refused
and a restart binds at once, and decode attention's split follows the KV's length. Flash-Next's A/B failed on its
variance rule only and is accepted for this patch.
Full record: git history at tag v1.5.2 (CHANGELOG.md before the 1.9.6 sweep).

## 1.5.1 — 2026-11-05

Decode attention's keys per split follow the KV's length (the coder 74.65 to 82.78 t/s on its deployed flags), the KV
rotations become a fast Walsh-Hadamard transform (coder +4.0 %, agent +2.7 %), and dense Q4_0 runs on the integer-dot
matvec and XMX GEMM (Llama 2 7B prefill 5.4x faster on the A770). Llama 2 7B is admitted and measured the llama-bench
way; `reasoning_effort` reaches the template. Corrected docs: SYCL works under the xe driver on both cards — "SYCL aborts
under xe" came from runtimes older than the xe transition and is **retracted**, as are the Vulkan and vLLM lines.
Full record: git history at tag v1.5.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.5.0 — 2026-11-03

Faster by default on the coder (the MTP head's prompt pass builds only its layer's K/V: decode +1.8 to +2.0 %, prefill
at 41k +6.6 %), and rollback by replay: the gated delta-net keeps one base state and small per-token records, 576 MiB
less VRAM on the agent at equal decode, which buys the model's trained length — the sample unit serves 262,144 tokens
with the needle right at 254,970. A batch of opt-in mechanisms measured without a gain stays off, plus
`--llama-mtp-depth-max` and `GET /slots` (state only). Runtime: patches 0001-0094.
Full record: git history at tag v1.5.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.4.2 — 2026-11-02

Every request carries an id: a caller's `X-Request-Id` is taken over when it is 1 to 128 characters from
`[A-Za-z0-9._:-]` and otherwise replaced by a generated one, the id is on every response header (refusals and SSE
included) and on the request's own log lines as `rid=<id>`, and the narrow grammar keeps CR, LF, SP, HTAB and every
non-ASCII byte out of the logs. No new field in a body or in `/metrics`.
Full record: git history at tag v1.4.2 (CHANGELOG.md before the 1.9.6 sweep).

## 1.4.1 — 2026-11-02

One patch dropped, nothing added: 0078 (the graph-input staging bound) is out and Flash-Next decodes at 1.3.0's rate
again — without it 33.75 against 32.85 t/s. The mechanism is not measured; the likely path is 0078 staging the
CPU-island copies. The coder's small checkpoint-restore gain goes with it.
Full record: git history at tag v1.4.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.4.0 — 2026-11-01

Token mode for gateways (renderer material with its canonical hash, a stale hash or a differently rendered prompt a 409
before a slot is taken, token and span events), a run of function calls as one assistant turn, thinking replay across a
steering message (a 10.6 % prefix-cache hit without it, 99.6 % with), `/tokenize` and `/detokenize`, `--metrics`,
`--api-key` and TLS. Contract change, operator: Chat Completions validates `arcint` strictly, so an unrelated object is a
400. Flash-Next's decode fell 2.2 % (32.97 against 33.70 t/s) — accepted, the fix owed for 1.4.1.
Full record: git history at tag v1.4.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.3.0 — 2026-10-31

The Open Responses API (`/v1/responses`, an in-memory store with `previous_response_id` continuations, cancel by id, the
compliance suite 7/7), an adaptive MTP window on the coder (56.27 to 64.92 t/s; not adopted on Flash-Next or the agent),
and the prefill slot loan for Flash-Next (at 103,638 tokens 217.7 to 347.9 t/s). The int8 DPAS expert GEMM is opt-in and
**not adopted**: argmax agreement -2.5 to -4.3 points against bit-identical fp16 twins.
Full record: git history at tag v1.3.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.7 — 2026-10-30

Faster decode: the MoE router kernel on one sub-group a token (2.5x; the greedy texts change with the sum order), a
verify's conv-state snapshots in one launch, the delta-net generation kernel for verify batches up to 8 tokens, and the
draft context's unread rows kept on the device. `--prefill-ubatch 1024` on the A770 coder gives +15 % prefill-41k at
+219 MiB VRAM, and the unit settings take the coder to +13.6 / +21.9 / +14.7 % decode. Request cancellation lands (the
slot free 1.8 s after a streamed client leaves instead of 42.6 s); speech does not cancel yet.
Full record: git history at tag v1.2.7 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.6 — 2026-10-25

A budget point the loop guard's door reaches by 64-token stretches now judges recovery on a token repeat share, and the
release A/B reads decode rates only on the runs whose answer has the majority md5. Residual, on the record: a short-line
loop with one varying token per cycle still reads as recovered, and a long legitimately repetitive text without counted
lines can read as looping once the door is open.
Full record: git history at tag v1.2.6 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.5 — 2026-10-25

The door's budget ends every open door (the ladder decides at the nudge and slap points; a share below the low mark
lifts the masks, latched, and the answer stays watched), and one helper decides the open-block start state for chat and
completions. Two things change with no switch set: a streamed answer no longer starts with the line breaks after the
closer, and a `/v1/completions` prompt that ends inside an open block starts in the block. Residual: a 64-token
stretch's budget point decides on the last counted line share.
Full record: git history at tag v1.2.5 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.4 — 2026-10-25

The loop guard gains a door rung, off by default: at detection, while the think block is open, the sampler masks every
vocabulary id that is two or more newlines; nothing is injected and no token is forced, and the turn-ending ids are
masked too. On the card, on the 9 tasks that had hit the cap, all 7 looping runs ended fully correct, 5 by the model's
own draw. Residual, fixed in 1.2.5: with the mask on and the share falling below the threshold without a close, nothing
escalates and the turn runs to the cap.
Full record: git history at tag v1.2.4 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.3 — 2026-10-24

A loop guard for small models and two sampling rows by phase, all off by default: the detector watches the reasoning's
repeated lines and the ladder climbs from a nudge sentence to the think block's closer forced by token id to
`finish_reason` `loop`. The coder's non-thinking row lifted the sampled acceptance task from a mean of 9.056 to 9.922;
the answer row ships as a switch and is set on no unit, measured without effect after a full reasoning.
Full record: git history at tag v1.2.3 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.2 — 2026-10-24

Two opt-in guards: an open think block no longer offers the tokens that end the turn, and a tool call can be constrained
to the declared schemas (dormant inside a think block, failing open on a lost sync). The reasoning split decides the
block by the closer's token id, a reasoning delta never carries a torn UTF-8 code point, and `reasoning_closed` rides on
the finish chunk. Residual kept on the record (untested, fixed in 1.2.5): a stop string beginning with the tail of a
tag's text splits that tag's piece, and such a block stays open.
Full record: git history at tag v1.2.2 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.1 — 2026-10-20

Flash-Next decodes faster: the expert cache's CPU miss path gets Strata's multi-token AVX2 rows for IQ2_XS, IQ3_XXS,
IQ3_S and IQ4_NL, so every layer takes the fast path, and `GGML_OPENCL_CPU_MISS_MAX` defaults to 64. IQ3_XXS decodes
38.08 / 38.02 t/s against 33.85 / 33.87. Reported, not explained: three of its eight answers change wording and the
forced-old-path control also differs from the base build. UD-Q3_K_XL reached 16.7 t/s, below the 20 t/s line, so
IQ3_XXS stays.
Full record: git history at tag v1.2.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.2.0 — 2026-10-19

Voice and vision: three on-demand units on the B60, each with `Conflicts=` against the card's other units. The VLM
serves Qwen2.5-VL-7B through `libmtmd` (base64 image parts only), TTS serves Qwen3-TTS in German with voice **names**
from host-enrolled profiles (a reference-audio field is refused; the speaker encoder, code predictor and decoder run on
the CPU), and STT is a new package on Whisper large-v3-turbo. Check: VLM 9/9, TTS real-time factor 1.1167 and
round-trip WER 0.0264, STT WER 0.0547. Open: the voice-similarity floor needs the household speakers' own recordings.
Full record: git history at tag v1.2.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.1.1 — 2026-10-18

More image models, each its own unit: Qwen-Image for lettering (German included), FLUX.2 klein 4B with editing, and
ESRGAN 4x upscaling. `CONV_3D` on OpenCL lets the Wan VAE decode on the card (2.2 s at 512²; before it the graph
crashed) and `LEAKY_RELU` on OpenCL runs the upscaler; Qwen-Image 512² passes at cos 0.998676. **Released with a gate
open, operator:** the served edit reads 17.2 dB from a CPU reference, below the proposed 20 dB floor — do not cite it as
a pass.
Full record: git history at tag v1.1.1 (CHANGELOG.md before the 1.9.6 sweep).

## 1.1.0 — 2026-10-18

Image generation: text-to-image with Z-Image Turbo on the B60, on demand, through stable-diffusion.cpp's own server built
against arcint's patched ggml, as the new package `arcint-imggen`. The fused `ROPE_APPLY` op is ported and the q8_0 GEMM
runs on the XMX units (a 1024² DiT step 5.1x faster; in the served language GGUFs it only reaches the MTP heads). 1024²,
8 steps: 2.14 s a step against 10.95 with upstream's q8_0 GEMM, the image gate PASS at cos 0.999926. The development
record's two "defects" were arms that differed in prompt or steps.
Full record: git history at tag v1.1.0 (CHANGELOG.md before the 1.9.6 sweep).

## 1.0.0 — 2026-10-16

arcint 1.0: the charter's criteria met — the three services on the libllama engine from the released package,
Flash-Next on one card plus host RAM, MTP drafting with recurrent rollback, the deployed contexts with their needles,
every reference mechanism built, measured or set aside, and the 1.x promise stated. DFlash2 drafting lands opt-in and is
**not a gain**: +27 % on a code answer but -33 % at 130k and -36 % at 200k tokens, and 0/10 on the acceptance task at
212,992 tokens where MTP 5 and 7 scored 10/10 — open, and on no unit. This section also defines the release speed gate.
Full record: git history at tag v1.0.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.8.1 — 2026-10-16

The opt-in alternatives that measured slower or neutral leave the llama.cpp series (the hyper-connection fusion, the
K-split F16 matvec, the per-pair gather grid, the two grouped MoE matvecs, one activation term, the bank prefetch) and
two patches are dropped, the LFRU policy among them (+1.6 % on the gate set, -2.1 % on six other prompts). Flash-Next
serves IQ3_XXS by default for its accuracy (KL 0.218 / 89.7 % against IQ2_XS's 0.294 / 87.1 %), and the speed gate
becomes the same-window A/B against the last release.
Full record: git history at tag v0.8.1 (CHANGELOG.md before the 1.9.6 sweep).

## 0.8.0 — 2026-10-15

**The OpenVINO engine is retired** (charter A6): the executor, its allowlist, the GPU-plugin patch series and its
recipe, the IR exporters and the OpenVINO-only tests left the tree, everything of that era is at the tag
`openvino-history`, the engine's flags are refused by name, and the gates move to the libllama engine with byte equality
a reported tripwire. Flash-Next's IQ3_XXS file now serves with the CPU misses on (30.6-37.5 t/s against 18.5-28.9).
Runtime dependency: llama.cpp `3e4dfa8` compiled in with the OpenCL ICD loader and Intel's compute runtime;
**`marfrit-openvino` is no longer a dependency.**
Full record: git history at tag v0.8.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.12 — 2026-10-15

The llama.cpp base moves 288 commits forward to `3e4dfa8` (46 patches unchanged, ten resolved by hand, two semantic
changes found); served, Flash-Next is +1.3 % on six answers and the dense agent and coder are level with the same texts.
**The package's ggml-cpu was SSE-only since 0.5.5** — the recipe exports `SOURCE_DATE_EPOCH`, which ggml reads as
reproducible and answers with `GGML_NATIVE=OFF`; with Flash-Next's CPU misses that cost 7.7 %, and the recipe now asks
for `GGML_NATIVE=ON`. Owed: the patches' red cases and the four-sequence KL arms.
Full record: git history at tag v0.7.12 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.11 — 2026-10-15

The expert cache's decode misses go to the CPU on Strata's doorbell tier with its own AVX2 rows (opt-in): on the six gate
answers decode goes to 43.8-46.1 t/s from 31.5-39.0, +15.2 % on the mean, KL as served 0.3700 against 0.3673 with the
answers right. A prototype on ggml-cpu's dot products did not pay. 0.7.10's LFRU policy stays opt-in and off on the
unit: on six other prompts it decodes -2.1 %.
Full record: git history at tag v0.7.11 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.10 — 2026-10-15

Three patches for Flash-Next: the IQ2_S / IQ3_S sign bits and Q2_0's fields spread by multiplies (the same values, IQ2_S
at three tokens 70.9 to 63.6 us), the same decode in the prompt GEMM's copy, and Infernix's LFRU expert-cache policy
opt-in (+1.6 % over Strata's adapt rule on the gate set). Measured after the tag on six prompts outside that set, LFRU
decodes 32.6 against 33.3 t/s — the gain is the gate set's, not general, and Strata's rule stays the default.
Full record: git history at tag v0.7.10 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.9 — 2026-10-14

llama.cpp CUDA's rms_norm+scale, ssm_conv+silu and sigmoid+mul fusions reach the OpenCL backend (decode +0.5 to +1.2 %),
the delta net's rollback snapshots are written into the recurrent cache (the agent +5.1 to +5.3 %) and its gating and
beta computed inside the kernels, and a cell budget keeps compute buffers small (at 131,072 tokens decode 34.8 / 38.0 to
38.4 / 43.0 t/s). Against Strata on Strata's own request a round costs the same at its draft setting.
Full record: git history at tag v0.7.9 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.8 — 2026-10-14

A graph's inputs take no wait each: the scheduler waits once a split and the backend stages writes of up to 4 MiB to a
USM host ring — the coder, behind a PCIe 3.0 x4 link, goes from 42.9-43.0 / 39.9 / 36.9-37.0 to 49.3-49.4 / 45.9-46.0 /
42.6 t/s (+14 to +15 %), the dense agent +0.8 to +1.3 %. An expert cache's residency tables upload in one write, and the
A770's prompt attention with f16 V is 20-28 % faster.
Full record: git history at tag v0.7.8 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.7 — 2026-10-14

Flash-Next's prompts below 256 tokens gather instead of streaming the whole bank (77 tokens 1.84 to 1.11 s; 269 and up
unchanged), and the dense agent's prompt attention splits a call's keys across work-groups with a merge kernel: prefill at
228,120 tokens 342.9 to 370.1 t/s (+7.9 %), KL 0.005652 / 97.475 % against 0.005950 / 97.304 %. The A770 does not use
that kernel.
Full record: git history at tag v0.7.7 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.6 — 2026-10-13

Flash-Next's short prompts take the GEMM from 64 tokens instead of copying the bank whole (24 tokens 1.86 to 0.64 s; 64
and up unchanged). The prompt's tokens then take the matvec's arithmetic, so the text after a short prompt can differ: KL
0.294000 / 87.181 % against the GEMM's 0.293562 / 87.279 %. The README's 166-token cell at 1.51 s is the bank stream's
learning graph, gathered, not a gain.
Full record: git history at tag v0.7.6 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.5 — 2026-10-13

Flash-Next's 27 GiB n-gram table is read lazily: the OpenCL device has no mmap, so llama.cpp resolved its lazy mode off
and every row was a synchronous page fault (2.0-7.7 ms of CPU work before every verify) — the flag now requests lazy mode
on, the CPU split takes 0.3-0.6 ms, decode is +3.7 % and loading takes about 40 s less. The expert cache's swaps run on
their own queue (+2.4 % decode).
Full record: git history at tag v0.7.5 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.4 — 2026-10-13

OpenCL `GET_ROWS` takes q8_0 sources, so Flash-Next with `--llama-kv q8_0` stops gathering its indexer keys on the CPU
(decode 13.3 to 30.9-31.0 t/s, f16 KV's speed at 1,800 MiB less for slots). A quantized prompt's K/V convert to f16 in
blocks, the B60's prompt attention arrives (the dense agent 425.9 to 641.2 t/s at 58k) and the A770's too (the coder
476.6 to 685.5 at 44k). Needles, KL and the acceptance task unchanged.
Full record: git history at tag v0.7.4 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.3 — 2026-10-11

IQ2_XS runs on the card, so the expert cache takes it (Flash-Next's KL as served 0.2180 nats); the opt-in grouped
`MUL_MAT_ID` matvec no longer aborts and zero-fills the pairs another branch serves; the opt-in bank stream lands; the
B60's `MUL_MAT_ID` tile is retuned (the 20,045-token needle prefills at 640-645 t/s against 408); the per-byte arithmetic
runs on 32-bit words (B60 kernels 22-39 % faster); and the IQ4 codebook becomes four pre-shifted local-memory tables.
Outputs bit-exact.
Full record: git history at tag v0.7.3 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.2 — 2026-10-09

With MTP, two busy lanes no longer take turns: a step combiner drafts for every waiting lane in one MTP loop and verifies
them in one target decode (21.6 + 21.7 t/s against 15.9 + 15.8, +37 %). Intel OpenCL flash attention's 9-64 query rows
run in blocks of 8 on the verify kernel, and each sequence in a mixed ubatch attends over its own KV window — without the
last-used-cell start a lane's cells spread to twice its tokens.
Full record: git history at tag v0.7.2 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.1 — 2026-10-08

The known defect of 0.6.0 and 0.7.0 is fixed: the flat-columns path multiplied an activation through a stack copy whose
address repeats, and the K-quant activation cache keys on that address, so a batch whose ubatches mixed sequences reused
another layer's activation (KL 0.2438 / 81.96 % before, 0.004099 / 97.745 % after). arcint's served path, one sequence a
call, was not affected. A patch's KL check now has a four-sequence arm.
Full record: git history at tag v0.7.1 (CHANGELOG.md before the 1.9.6 sweep).

## 0.7.0 — 2026-10-08

Named lanes (one process serves lanes of different context, each with its own cap, slot pool and 503, sharing one KV
pool with per-lane cell windows) and two cards (a layer split across a B60 and an A770, each with its own context,
kernels, KV and expert cache). A row-parallel copy for the MTP snapshot write takes a one-busy-lane process from 10.9 to
40.9 t/s. Known defect, open here and fixed in 0.7.1: a llama.cpp batch whose ubatches mix sequences gives wrong logits;
arcint decodes one sequence a call and is not affected.
Full record: git history at tag v0.7.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.6.0 — 2026-10-07

Qwen3.8-Flash-Next on the libllama engine: served on the B60 from an IQ2_XS GGUF with every expert on the card and the
checkpoint's MTP layer drafting (the 20,045-token needle prefills at 422 t/s, an answer decodes at 33.0-34.8 t/s with
72-74 % of drafts accepted). The expert cache, MTP from a separate MTP-only GGUF, and Intel kernels for the low-bit IQ
types and Q2_0 land, and the residents gain from them (the dense agent 35.5 to 38.3 t/s, the coder 40.5 to 43.3). The KL
of IQ2_XS against a reference is owed.
Full record: git history at tag v0.6.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.12 — 2026-10-05

Context checkpoints on the libllama engine (default 32): a hybrid model's recurrent state cannot be cut back, so a
request sharing only part of a lane's tokens re-prefilled from 0. A 24.3k-token follow-up prefills in 0.61 s instead of
38.75 s on the dense 27B and in 0.54 s instead of 34.06 on the coder; a checkpoint is 149.6 / 62.8 MiB of host RAM; the
answers were byte-identical to a full re-prefill. The coder service moves to this engine.
Full record: git history at tag v0.5.12 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.11 — 2026-10-05

The libllama engine on the A770: prompt attention and K-quant GEMM rewritten by two mutation agents over a day, every
candidate measured on the served case (pp512 after 16k 496 to 692 t/s, +39.5 %; served at a 15k-token prompt prefill 762
to 1,008). Decode was 41.5 to 39.5 t/s on the one answer measured, from lower draft acceptance; KL within 0.00007 nats.
The changes sit under `#if SG == 8`, so the B60's kernels compile byte-identical.
Full record: git history at tag v0.5.11 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.10 — 2026-10-05

The libllama engine's attention on the B60: an 8-row tile splits Q K^T and exchanges S through local memory, and the
prompt kernel keeps Q in registers while the verify kernel stages quantized K and V 64 values a work-item. Prompt chunk
pp512 297 to 429 t/s, 6 rows 52.6 to 71.2, 8 rows 62.1 to 87.3; a 62.6k-token prompt prefills at 287 to 408 and decodes
at 18.7 to 21.6. KL within 0.00014 nats. The A770 is unchanged.
Full record: git history at tag v0.5.10 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.9 — 2026-10-04

min-p sampling, think blocks of the Mistral Small 24B family split by their own closers, and a sampler fix: with top-k 0
top-p was normalised over the 2,048-token probe instead of the vocabulary, the full-sort fallback never fired and a
fallback stayed on for the rest of the request (the services' top-k 20 never took that path). The writer unit serves an
imatrix Q4_K_M of Cydonia 24B v4.3, KL 0.016918 against the model's own Q8_0.
Full record: git history at tag v0.5.9 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.8 — 2026-10-04

Mistral Small 3.2 24B on the libllama engine, for creative writing (tool calls and speculation out of scope): the engine
admits that geometry only, and the XMX prompt-attention and verify kernels are built at head size 128. Cydonia 24B v4.3
prefill 1,099 to 1,407 t/s at 512 tokens, 472 to 1,225 at 4,096, 168 to 451 at 16k depth; decode 25.2 t/s unchanged.
Served at a 98,304-token context, an 89,265-token prompt prefills in 404 s and decodes at 8.4 t/s there.
Full record: git history at tag v0.5.8 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.7 — 2026-10-04

Verify attention in one pass per KV head on the B60: calls of 4-8 query rows take a kernel that holds a KV head's query
heads and rows together, 1-3 rows stay on the split kernel. One attention layer at 131k keys with 6 rows 10.3 to 4.83
ms; served at 62,597 tokens of depth decode 11.0 to 15.6 t/s. Still open: a 6-row call costs 2.5x a 1-row call at 131k,
against the campaign's 2x bar.
Full record: git history at tag v0.5.7 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.6 — 2026-10-04

Quantized KV on the libllama engine (`q8_0`, `q8_0:q4_0`) with Intel attention kernels of arcint's own: where upstream
decodes a q8_0 cache on the basic per-row kernel at 4.65 t/s at 16k on the dense 27B, the new kernels read 17.1 (f16
17.95). 8:8's KL is unchanged within the noise (0.003966 against 0.004034) for 4 to 8 % of prefill and 4-5 % of decode,
and 4:4 is refused (it drops top-1 by more than a point). The agent service moves to this engine; the coder stays on
OpenVINO.
Full record: git history at tag v0.5.6 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.5 — 2026-10-04

A second engine: libllama, llama.cpp pinned at `bed0a85` with ggml's OpenCL backend and Intel kernels of arcint's own —
K-quant matvec and XMX GEMMs, the IQ types, the gated delta-net and MoE GEMMs, decode and prompt attention, the
few-token verify, a 2D-block GEMM with int8 DPAS and tiles found by a genetic search (the coder 79.3 t/s decode and
1,431 t/s prefill at 4,096 against OpenVINO's 43.9 / 1,379). The services stay on OpenVINO. Of the Flash-Next tier's
levers the doorbell and the adaptive cache pass their gates, the zero-copy hot loop **fails** its decode bar and is not
adopted, and the quantised-domain dot is adopted shape-routed after failing on prefill. Runtime dependency:
`marfrit-openvino +p25`; the tier's switches need a `+p26` / `+p27` runtime.
Full record: git history at tag v0.5.5 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.4 — 2026-10-01

The 0.5.1-0.5.4 acceptance closes against the readable rows, the unreadable ones marked owed with their reasons. The
GGUF work of this line lands with it: the native expert formats, the fused MoE block, the corrected fill, the fit
ledger, the hybrid prefill split, the census seed, the n-gram table staged from disk and the NVMe expert tier, each with
its plugin patch level. **Retracted, and it voided figures:** the feed read BF16 tensors as their raw bytes, which hits
exactly the 24 sparse-attention indexer projections — the full-depth f32 reference captures ran every indexer on
garbage, so their rows at or above position 2,051 and every whole-window figure read against them are void as quoted
until a re-capture; the rows below 2,051 stand. The same line's QSA served reading is **void** too (the pair differed
beyond the flag and the QSA arm was dense), and QSA step 3 closed at 20,085 tokens with decode 0.87x dense and prefill
1.27x: non-default, `n_ctx <= 32,768`.
Full record: git history at tag v0.5.4 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.0.1 — 2026-09-27

A served-performance release on the 0.5.0 line: no 0.5.x dot's acceptance gate is closed by it and the dots keep their
numbers. What ships is the native MoE route's speed — the full-depth native packed u8 artifact serves all-resident on the
16 GiB card (prefill 12.5 to about 960 t/s at 4,096 tokens, decode about 20 to 28) and Flash-Next's 48-layer native
artifact prefills 1.04 to about 15 t/s (a 32k prompt in 36 minutes). Known: the offload route without the CPU tier reads
missed experts from disk unless the page cache holds them (about 1 t/s at ratio 50 there). Runtime dependency:
`marfrit-openvino +p20` (patches 0003-0067).
Full record: git history at tag v0.5.0.1 (CHANGELOG.md before the 1.9.6 sweep).

## 0.5.0 — 2026-09-13

The **mechanism release** (operator CR #2): the served path runs live on both cards through the runtime's own binding
site, the thirteen paged ports fed, the dynamic-T serving class, the IQ4_NL n-gram table as seven USM-host ports
(26.8 GiB), and a KLD instrument for the served half whose bar is tagged PROVISIONAL with its provenance. The Paris line
moved to 0.5.1 by the operator's change request, with the amendment dated and nothing erased. Full depth was built
(76.3 GiB, 82 minutes) and its compile **refused by the host** at 37 GiB of shmem, so the France line at full depth is
empty by an explicit refusal; depth-4 output is mechanism, never an answer. Runtime dependency: `marfrit-openvino +p15`
(0003-0033).
Full record: git history at tag v0.5.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.7 — 2026-09-09

Four handoff items closed: the two backward walks in the backend become one helper; patch 0020's declined pairing was
re-measured and the NaN was the **harness's own fill**, not the kernel (15 pass / 3 refused at non-16 block sizes, the
14-case mixed micro suite 14/14), so 0020 ships; a stock-vs-patched A/B in one window is byte-equal within 0.3 %; and
the unsourced ~1970 t/s prefill claim (card, depth and KV precision unstated) is **deleted** from both docs. Runtime
dependency unchanged: `marfrit-openvino +p15`.
Full record: git history at tag v0.4.7 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.6 — 2026-09-09

The hidden-state tap on a GGUF-opened model never ran: the walk accepted only `MatMul`, so with a K-quant
`output.weight` it failed at hop 0, MTP was silently disabled and the drafter never proposed a token. The "0 % accepted"
of 0.4.3 was the symptom and its framing ("the drafter proposes tokens the body rejects") was **wrong**; the walk now
accepts `FullyConnectedKQuant`, the same configuration reads 73.0 % and the inert-MTP warning of 0.4.5 is retired. The
contrib agent recipe now tracks the dense 27B agent.
Full record: git history at tag v0.4.6 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.5 — 2026-09-09

`/props` reports the configuration that is served (`kv_dtype` carries the paged pair, `prefix_cache` is no longer
hardcoded false, `kv_block_tokens` is new), `--mtp on` against a GGUF-opened model warns once that it is inert, and the
equivalence suite reports that as a fact rather than a failure. Plugin patch 0035 finds the root cause of 0034's BY_TOKEN
NaN in the **test harness's own key fill**: the bug was in the test data, not the attention path, no kernel or floor
changes, and nothing served is affected.
Full record: git history at tag v0.4.5 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.4 — 2026-09-08

The agent configuration's alternating greedy text was a plugin defect: with u8 keys and i4 values the value micro-gemm
got the f16 row's alignment for a 132-byte packed row, so what the verify read depended on the pages a request got — the
first request of a process was already wrong. A 129-255-token prefill fault is fixed (the `--prefill-chunk 64`
workaround withdrawn, the earlier reading of the runtime's gemm as the faulting element **retracted**), a GGUF-opened
model is deterministic run to run, and moving the recurrent-state zeroing to the device lifts a 130-token prefill from
667 to 770 t/s. **Retracted too:** a residual of 0.11 read as "the four-bit path's own floor" was the first fill's own
quantisation. Runtime dependency: the floor rises to `+p15`, because every `+p14` runtime serves the agent configuration
wrong.
Full record: git history at tag v0.4.4 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.3 — 2026-09-08

The tiled K-quant kernel reads its activations 32 rows a 2D message on Xe2 with a 128-row tile for Q5_K, exact and with
the decode kernel untouched: the warm 856-token prefill 940 to 1,001 t/s and 71,727 tokens 451 to 464, outputs
byte-identical. The handoff's timing gate is **missed** (-18 % and -15 % where 30 % was asked). Measured and not
shipped: prefetches of the next super-block's weights and the next sub-block's activations, 16-row reads, a split of the
two matrix-unit calls. Retracted: "Q5_K's six weight messages could be five". Runtime dependency: `+p12` (0003-0030).
Full record: git history at tag v0.4.3 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.2 — 2026-09-07

The runtime's int4 gemm on the repacked Q4_K set — 47 % of an 856-token prefill's device time — runs at 86 TFLOP/s, 88 %
of the card's f16 roof, and the int8 form measured dead for the exact repack. `--gguf-mins split` puts the min term on
the activation's group sums: decode step 55.05 to 53.53 ms at 1k and 73.3 to 72.17 at 71.7k, max context 111,776 to
120,240 at u8. The default stays exact and moving it is the operator's call; the 0.4.2 prefill gate is not reachable
through this gemm and the record says so.
Full record: git history at tag v0.4.2 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.1 — 2026-09-07

The GGUF path's kernel work: operands read by 2D block loads on Xe2 (prefill 672 to 907 t/s at 856 tokens), the tile
staged in the matrix unit's layout, the K-quant kernel's fused ops allowed to run (79 `clFinish` a decode step before;
decode 15.5 to 17.2 t/s), Q6_K rows laid out in 224-byte blocks and its decode row's shuffles and tail replaced. The
milestone gate is **partly missed**: prefill 1.77× at 856 tokens against a 1.5× bar, decode missed by the mixed form and
met by the native one. Two retractions stay on the record: the row-tile sweep before the 2D block loads timed the **bus**
(its activations sat in host memory), and a 16× "dispatch-bound" reading was a cold-kernel-cache artefact. Runtime
dependency: `+p11` (0003-0029); below it a GGUF-opened model refuses at compile.
Full record: git history at tag v0.4.1 (CHANGELOG.md before the 1.9.6 sweep).

## 0.4.0 — 2026-09-06

Stage 1 of the 0.4.0 charter: a GGUF opens in process and serves — the file's K-quant rows replace the topology
template's projections as u8 constants aliasing the file's map, and the plugin decodes the super-blocks inside its
fully-connected kernel, with no unpack at load and no reorder at compile. The dense 27B scores 10/10 through it, at
213 / 9.9 t/s prefill / decode at 856 tokens and 173.8 / 8.5 at 71,727 against Intel's own int4 IR's 1,609 / 23.1 and
552 / 16.5. Runtime dependency: `+p7` (0003-0021); below it a GGUF-opened model cannot serve.
Full record: git history at tag v0.4.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.3.1 — 2026-09-05

Unit and acceptance tests are differentiated (bare `ctest` is the unit set, sixteen enumerated acceptance cells run under
`ARCINT_ACCEPTANCE`, and the release checklist is generated from the enumeration), every open defect after 0.3.0 becomes
one campaign document, and the unit tests stop timing their threads. The u8:i4 prefill price is gone (+55 % to +90 % of
u8's prefill time at a held chunk; parity after) and the fit stops charging the generic kernel's scratch from `+p6`,
lifting auto-fit at u8:i4 from 101,824 to 171,392 tokens. Runtime dependency: the floor moves to `+p6` (0003-0020).
Full record: git history at tag v0.3.1 (CHANGELOG.md before the 1.9.6 sweep).

## 0.3.0 — 2026-09-05

M10 (sub-4-bit expert weights) is re-scoped — what it was to buy is discharged by the mixed KV cache, and the per-expert
GEMM with in-kernel dequant becomes a new GPU-kernel milestone, backlogged, with no M10 code here. The CPU tier's
readback is decomposed with `usm_host` destinations, and `--paged-attention-max-partitions` bounds the 4-bit-values
attention partials with the fit term priced at the served chunk. **Retractions kept on the record:** the readback cell's
own decode rate was void (that window ran the plugin's default device pool — the variable had been renamed and never
exported — and it reproduced at the true pool); re-probing activations at the smaller served chunk could not work (the
plugin's pool never shrinks); an earlier auto-fit design that claimed both paths call the same at-depth primitive was
false; and margining the belt's own `fits()` predicate moved it off its calibration and is restored. Drafter defects: an
f16 position overflow past 65,504 tokens zeroed acceptance (now f32 in-graph), and the MTP layer's unpaged state is
charged — but MTP's cycle wall is about 390 ms against a break-even near 130 ms, so on this artifact it never beats
plain decoding: serve deep contexts with `--mtp off`, where DFlash wins. The u8:i4 deep-prefill fault stays open on the
plugin side; the 24 GB card's deep-prompt crash is closed as a driver/runtime interaction and the record's
depth-triggered framing is retracted. Runtime dependency: `marfrit-openvino +p4` (0003-0018).
Full record: git history at tag v0.3.0 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.13 — 2026-09-03

Measured reservation (the fit adopts the maximum admissible `--n-ctx` when the flag is omitted; an explicit one is
verify-only), asymmetric `--paged-kv u8:i4` (8.8 KiB a token against u8's 11.3; the coder's auto-fit 133,456 to
171,312), the `--offload-ratio` expert slot pool, `--moe-cpu-tier` (the 35B on the 16 GiB card 10.4 to 15.0 / 15.5
t/s), `--prefix-cache-reserve`, `--pin-dispatch` (measured null), `--vision` reserved and refused, and the per-expert
routing histogram. Fixed: an explicit `--n-ctx` below the admissible maximum is no longer refused with a prefix cache.
Runtime dependency: `marfrit-openvino +p2` (0003-0013).
Full record: git history at tag v0.2.13 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.12 — 2026-09-01

DFlash2 block-diffusion drafting: `--dflash DIR` serves the public draft head with seven drafts a verify pass — 44.8 t/s
on the 24 GB card against 24.0 plain and 33.0 with the MTP head — and `--dflash-device` parks the drafter on the other
card with byte-identical output, with the export tool and the pairing-probe instruments.
Full record: git history at tag v0.2.12 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.11 — 2026-09-01

Operator serving defaults (`--temp`, `--top-p`, `--top-k`, the penalties, `--chat-template-kwarg`) with the precedence
request > flags > artifact > family card, and `usage.completion_tokens_details` reporting accepted and rejected
prediction tokens a response.
Full record: git history at tag v0.2.11 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.10 — 2026-09-01

Review fixes on the paged path (index-tensor map pruning, an embeddings byte check, an MTP argmax guard, a 16-token page
tripwire) and the `ARCINT_PA_HOST_INPUTS` experiment. Requires `marfrit-openvino +p1` (patch 0003, the MoE subbuffer
churn at `token_num > 1`); the -3 package only corrected the self-reported version.
Full record: git history at tag v0.2.10 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.9 — 2026-08-30

`/props` publishes `chat_template_caps`, and `reasoning_effort` is accepted as the template's on/off switch.
Full record: git history at tag v0.2.9 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.8 — 2026-08-30

`reasoning_content` is split from `content` for templates that open the think block in the prompt.
Full record: git history at tag v0.2.8 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.7 — 2026-08-30

Tool-call arguments reach the template as the type its capability flag asks for, which fixes the 500 on tool-using turns.
Full record: git history at tag v0.2.7 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.6 — 2026-08-30

`--gate-pad N` widens the shared-expert gate for a JIT GEMM (-13 % prefill wall, -5 to -6 % decode, off by default), and
the profiler tables name their capture.
Full record: git history at tag v0.2.6 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.5 — 2026-08-30

The logits slice fix: +27 % prefill, six device-to-host copies a prefill gone and 2.09 GiB of activation reservation
returned.
Full record: git history at tag v0.2.5 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.4 — 2026-08-29

The public repository becomes the upstream (no sanitised export), and the u8-versus-f16 KV comparison is corrected at
depth: f16 is 7.8 % faster at 53,500 tokens.
Full record: git history at tag v0.2.4 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.3 — 2026-08-29

`--paged-kv u8|f16`, with u8 the default and its prefill price on the record. Two retractions are kept in the design
record.
Full record: git history at tag v0.2.3 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.2 — 2026-08-29

`--served-model-name`, the context length on `/props`, and the unit template installed from CMake.
Full record: git history at tag v0.2.2 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.1 — 2026-08-29

`/v1/models` carries `n_ctx`, `n_ctx_train`, quant and lanes, and the shipped unit starts on a package-only host. The -2
package was a rebuild of a stale archive.
Full record: git history at tag v0.2.1 (CHANGELOG.md before the 1.9.6 sweep).

## 0.2.0 — 2026-08-29

The first packaged release: amd64, trixie, with a strict dependency on `marfrit-openvino` at the pinned nightly. The
file's last note, carried here rather than dropped, records the adaptive expert cache's first build as a **failed gate,
not adopted**: 42.9 / 0.9 t/s against 64.1 / 6.0, no answer, 70,916 evictions and 422 s of disk IO — its fetched share
uploads from the pageable reader and its swaps evict on the same pool, thrashing.
Full record: git history at tag v0.2.0 (CHANGELOG.md before the 1.9.6 sweep).