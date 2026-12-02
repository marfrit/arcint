# grouped-expert-verify — a speculative verify's routed experts read once per group of rows, with today's sums

**Open.** The arm (0251-0256) is on `development`, opt-in (`GGML_OPENCL_KQ_ID_GROUP=1`), correct on the Arc Pro
B60; no speed claim is made: one served pair so far, no KL row, no Arc Pro B70 row.

## Charter

A speculative verify runs the target over a few rows at once: Inkling 2 Mini with DSpark width 3 verifies 4 rows,
each routed to 8 of 128 experts, so one MUL_MAT_ID call holds 32 (row, expert) pairs. On a call of fewer than 16 rows
(`GGML_OPENCL_KQ_MM_ID_MIN_TOK`) the OpenCL backend runs one work-group slice a pair, so an expert that two rows
picked has its weights read from card memory twice. This campaign makes a slice one route tile (up to 8 pairs of one
expert) and computes the tile's pairs one after the other with the per-pair body unchanged: one work-group requests
the expert's row band for the whole group, and every output keeps today's rounding (`code`). That this saves
card-memory bytes is `inferred`: the per-pair slices' repeat reads may already hit the cache, and no singleton share
is measured. It owns the arm, the evidence
that it changes nothing in the answer, and the served measurement that decides whether it pays.

## Reference to follow

| reference | mechanism at 2-8 rows | how arcint's arm compares | class |
|---|---|---|---|
| The vLLM XPU Inkling port (`6b71b909`) over trellis-serve (`8f8e2fcc`): `inkling_xpu/vllm_model.py:88-92`; `patches/trellis-inkling-exl3-mcg-situ.patch:258-264`, `:272-274`, `:323-324`; on in its DSpark serving script (`scripts/serve-coding-agent.sh:7`) | a MoE call of `tiny_min`..8 rows (4 when switched on) runs through the prompt path's fp16 DPAS tile, rows grouped by expert in blocks of 8, a float output | the same grouping and the same minimum (4); the arithmetic differs: the arm keeps the int8 q8_1 dot and today's rounding instead of an fp16 tile (Decisions) | `code` |
| trellis-serve (`8f8e2fcc`) `xpu/csrc/exl3_moe.sycl:60-61`, `:758`, `:1231-1243` | without the tiny path, up to `g_pair_max_m` rows (4; the port sets 8) run in pair mode: one work item a pair, "a duplicated expert is read once per pair", no align launch; its own note: grouped M=16 723-734 us, "pair mode wins M<=4" on the B70 | the per-pair form is arcint's route today | `code`; the timing `paper` |
| Strata (`5f0ae5b5`) `src/kernels/cuda/iq_kernels.cu:1936-1966` (`native_gu_kernel`), `:1968-1971` (`GRP_NC = 4`), `:1504-1524` (`row_dot_multi`), `:4217-4246` (the choice) | a verify window's entries grouped by expert; for IQ4_NL and Q8_0 (`kSplit`, `:1199`, `:1434`) a group's entries taken 4 at a time with each weight part decoded once a pass, the per-entry sum order kept ("Only the weight side moves out of the per-activation loop") | the arm is the plain grouped form (`native_gu_kernel`'s loop: the per-entry dot one entry after the other); the decode-once form is the reference's mechanism, not built here (Open) | `code` |
| Infernix (`b741710c`) `src/ops/offloaded_sparse_moe/cuda/narrow_expert.h:3-9`, `narrow_expert.cu:65-90`; `cpu/w4a4_expert.h:29`; `cuda/wide_expert.h:47-49` | one job an expert with at most 8 columns (the narrow route), its weights read once for its columns in W4A4 arithmetic; above 8 the wide route (a grouped GEMM, `inferred`) | the same unit of work (an expert's columns); the job's one pass over the weights for all its columns is the reference's mechanism, not built here (Open) | `code` |
| llama.cpp, the pin (`3e4dfa8`): CUDA `ggml-cuda.cu:2051-2056`, `mmvq.cu:853-916`; OpenCL `kernels/mul_mv_id_q8_0_f32.cl:72-75`; CPU `ggml-cpu.c:1650-1659` | at 8 rows or fewer CUDA and OpenCL run one warp / work-group slice a (slot, row) pair with the expert from the ids, no grouping; the CPU groups rows by expert | arcint's route today is the pin's per-pair form | `code` |
| FreeToken (`ba31db2`) `python/freetoken/layers/quantization/moe/gguf.py:124-129`, `python/freetoken/kernel/csrc/ggml/freetoken/ggml_ops.cu:271-288`, `python/freetoken/kernel/csrc/ggml/ggml-cuda/mmvq.cu:863` | quantized GGUF experts at small T take its vendored copy of the pin's per-pair kernel (`mul_mat_vec_q_moe`), larger T the mmq GEMM (`ggml_cuda_mul_mat_q`) | no grouping at verify sizes | `code` |

The vLLM port's own B70 kernel screen (180 W, EXL3 4-bit experts, DSpark width 3, two seeded 4,096-token prompts) has
a `spec3-tinymoe` arm at 102.8 / 97.9 t/s decode beside `spec3-combined` at 101.7 / 96.3
(`benchmarks/2026-11-21/agent-decode/kernel-screen.json`, `paper`); that the two arms differ by the tiny path alone
is not stated there (`inferred`).

**arcint's earlier negatives** (both in 0022, removed in 0.8.1; `docs/concepts.md`, "Decode-once grouped expert
matvec in the verify window", and the 0022 source at the tag `v0.8.0`):

- `GGML_OPENCL_KQ_GROUPED`, Strata's `row_dot_multi` with up to 4 entries a group: correct and slower on Flash-Next
  on the Arc Pro B60 at MTP 2, 30.5 -> 29.5 t/s, a 3-row window whose rows shared 28 % of their experts
  (`measured-here`; cap and depth not recorded in `docs/concepts.md`).
- `GGML_OPENCL_KQ_IDG`, 2-15 tokens on the same route tiles of 8 pairs: a work-group expanded each 32-weight block of
  its rows once and applied it to every pair of the tile, 8 accumulators a row (`mv_group`, `code`). Slower: the
  coder's MTP 4 verify on the Arc A770 (a 256-expert model) 7.85 -> 9.18 s for 500 tokens, Flash-Next IQ2_XS at
  MTP 2 on the Arc Pro B60 125 -> 131 ms a verify (`measured-here`; cap and depth not recorded).

Both were decode-once forms: one weight expansion feeding several accumulators. This arm adds no accumulator and no
per-entry work; it repeats the per-pair body inside one work-group. A measurement of a different mechanism is not a
verdict on this arm (`code`).

## Gate

- **Same sums, same order.** The arm calls the per-pair body token for token, so each output is today's by
  construction (`code`). The program is built with the one-column build's options, which include
  `-cl-mad-enable -cl-fast-relaxed-math`, so the compiler's contractions inside the pair loop are checked on the
  card, not assumed from the text (`inferred`).
- **Red first, on the card.** The CPU tests of the rule (0251) and the `test-backend-ops` verify rows (0252) are
  their own patches, red against stubs. The kernel mutation `KQ_IDG_RED=3` (a group's last pair skipped) must fail
  exactly the cases whose routing puts two or more pairs in one tile and leave the all-distinct `dist` cases OK.
- **The answer-level bar** of `CLAUDE.md`: a KL row against the CPU base, arm on and off, one card, one window. It
  must run at a micro-batch of 4-8 rows with the arm's TAKEN line in its log: at the default batch the prompt
  takes the GEMM, and at one row the gate answers ROWS, so neither reaches the arm (`code`).
- **Speed, per phase.** Time per verify step from three or more served pairs with their standard error, then the
  per-phase rule of `CLAUDE.md`. A default needs both rows on one card.

## Current state

All figures `measured-here` on the Arc Pro B60 uncapped (the default limit, 200 W; the CHANGELOG entry names it), Inkling 2 Mini IQ4_NL
with its Q8_0 experts in layers 20-23 (README 0255), DSpark width 3 (a 4-row verify), unless a row says otherwise.
The CHANGELOG entry states no depth and no KV precision for the served pair.

### The arm

| patch | what | state |
|---|---|---|
| 0251 | the addressing (`kq_idg_slot` = k % n_used, `_tok` = k / n_used, `_col` = (slot % ne11) + token * ne11) and the gate `kq_idg_refusal` as red stubs, CPU tests on the exported verify shapes | 1,545 FAIL lines before 0253; mutants red by their predicted counts (8 and 245) |
| 0252 | `test-backend-ops` verify rows: IQ4_NL and Q8_0, down (K 1,152) and fused gate/up (K 2,304), 2,304 rows, 128 experts, top-8, T = 2-8, routings `real`, `same`, `dist`, `dup`: 112 cases | green on the CPU by construction (CPU against CPU) |
| 0253 | the rule's bodies; `kernel_mul_mv_idg_iq4_nl_q8_1` inside `#ifdef KQ_IDG` (today's builds of the file byte-identical): one work-group a route tile, the per-pair `mv_iq4_nl` call once a pair | offline: grf 128, simd 16, scratch 0, no retry |
| 0254 | its own program (a failed build disables the arm alone), the two switches, the gate at the head of the `!gemm` branch, the route through `kernel_moe_route_tiles` and the route cache, one TAKEN line a site, a `DOWNGRADE … what=idg` line once a key for every refusal except NOT_ASKED, ROWS and SHAPE's `ne01 <= 0` / `n_used < 1` clauses, which are silent | card-proven (below) |
| 0255 | the Q8_0 kernel and its site in `ggml_cl_mul_mat_id_q8_0` | card-proven |
| 0256 | the two "ignored" warnings once a process | compiled; the warning on a card owed |

The gate's order: NOT_ASKED, ROWS (`n_tok` under `GGML_OPENCL_KQ_ID_GROUP_MIN` (2-8, default 4) or over 8),
NOT_BUILT, SG (sub-group 16 only), CACHE (an expert cache's slots or bank), TYPE (IQ4_NL, Q8_0), SHAPE; anything but
OK is today's per-pair launch, unchanged (`code`).

### Correctness (CHANGELOG)

- The verify cases with the arm 75 of 75 OK, without it 29 of 29.
- The MUL_MAT_ID suite subset of 293 cases: the same OK / FAIL set with and without the arm.
- The mutant fails exactly the cases its rule predicts: 49 of 66 at minimum 2, 13 of 36 at minimum 4.
- The verify-shape replays from Inkling 2 Mini's graph: 8 of 8.

### Speed so far

| row | figure | standing |
|---|---|---|
| op rows (`test-backend-ops perf`, one run an arm), arm / today | IQ4_NL 0.93-0.99; Q8_0 down 0.795-0.996, lower where the shared groups are larger | no spread |
| served, one pair, time per verify step | -2.4 % and -2.6 % | no standard error: no claim |

No singleton share of a served 4-8-row routing is measured, so the bytes the arm saves on the served model are not
predicted (`code`, README 0253). One IQ4_NL down expert is 2,304 rows of 648 bytes, 1.49 MB, a gate/up expert
2.99 MB (`code`, from the shapes).

### Decisions

- The rounding stays today's: the per-pair body inside one slice a route tile, not the reference's fp16 tile
  (operator, 2026-11-29).
- No measurement of the reference's route preceded that decision (`code`, README 0253).
- arcint's nearest form of the reference's route runs without code through `GGML_OPENCL_KQ_MM_ID_MIN_TOK=4`:
  arcint's sorted tile at 4 rows, a different tile from the port's (`code`).
- The arm stays opt-in until three or more served pairs with their standard error are measured (CHANGELOG).

### Open

- **Speed**: three or more served pairs with their standard error, depth and KV precision named.
- **The KL row** against the CPU base at a micro-batch of 4-8 rows (the Gate), and a micro-batch 1 row (named open in
  the CHANGELOG; at one row the gate answers ROWS, `code`).
- **The Arc Pro B70.** No row. Flash-Next's served down projection (IQ4_NL `[640, 2560, 512]`, 10 used) is refused
  with the expert cache and taken without it (0251's rule rows, `code`); a Flash-Next row needs one of the two.
- **The reference's route** (`GGML_OPENCL_KQ_MM_ID_MIN_TOK=4`) measured beside the arm, with its KL row.
- **Strata's decode-once form** (`row_dot_multi` in `native_gu_multi_kernel`, 4 entries a pass, the per-entry sum
  order kept): the reference's mechanism, not built here; an operator question. Priced reading (`inferred`): under
  independent routing a 4-row verify puts 32 pairs on about 29 of 128 experts (1.10 pairs a tile) and an 8-row
  verify 64 on about 52 (1.24), so decoding once would remove about 9 % and 19 % of the weight decodes; served
  routing is correlated and its singleton share is unmeasured. arcint's own decode-once builds (above) were
  measured on other models and windows.
- **Infernix's per-expert job** (one pass over an expert's weights for all its <= 8 columns): the reference's
  mechanism, not built here; an operator question. Priced reading (`inferred`): the same weight-side saving as the
  line above; its W4A4 activations change the rounding, which the 2026-11-29 decision keeps.
- **The record**: the 0252-0256 README sections still read "card evidence owed", and their pre-card prediction
  counts all 112 cases (84 FAIL / 28 OK at minimum 2, 60 / 52 at minimum 4) where the CHANGELOG tallies 66 and 36;
  the sections are to carry the card rows and name the cases counted. `docs/switches.md` has no row for
  `GGML_OPENCL_KQ_ID_GROUP` and `GGML_OPENCL_KQ_ID_GROUP_MIN` yet.

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0251`-`0256`, each with its section in
  `contrib/llama.cpp/README.md`; the CHANGELOG's "Grouped expert verify, opt-in" entry (toward 1.8.5).
- In the applied tree: `ggml/src/ggml-opencl/kernels/kq_i8_ops.inc` (the addressing and the gate),
  `kernels/mul_mv_iq_q8_1.cl` (both grouped kernels under `KQ_IDG`), `ggml/src/ggml-opencl/ggml-opencl.cpp`
  (`load_cl_kernels`, `ggml_cl_mul_mat_id_kq`, `ggml_cl_mul_mat_id_q8_0`).
- Tests: `tests/test-opencl-kq-i8.cpp` (`check_idg`, `check_idg_addr`); `test-backend-ops` `test_mul_mat_id_verify`.
- Related: [inkling2-mini-b60](inkling2-mini-b60.md), [int8-dpas-prompt-experts](int8-dpas-prompt-experts.md) (the
  sorted tile the reference's route would take), [flash-next-llama-engine](flash-next-llama-engine.md).
