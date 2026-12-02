# Inkling 2 Mini decode: a fusion plan read out of a reference engine's source

**Open (a study, 2026-11-22).** Rows 1, 2, 5 and 6 are built and on by default for Inkling 2 Mini; row 3 is its own
campaign with its first items in the default; row 9 is built for the drafter; rows 4, 7, 8 and 10 are not on
`development`.

Item b2 of the 1.8.1 plan. A study: it wrote no product code and ran nothing on a card. Everything below §0 is read
out of code as of 2026-11-22, with the classes marked; the status block that follows maps its rows to what was built
since.

## Current state: the rows on `development`

Each row of §5 against what landed. Numbers are Inkling 2 Mini on the Arc Pro B60; the power state and the
configuration are named per figure. Details are in the CHANGELOG entry and the patch's section of
`contrib/llama.cpp/README.md`.

| row | fusion (§5) | on `development` | evidence |
|---|---|---|---|
| 1 | the three clips as one op | **built**: 0158, `GGML_OP_NORM_CLIP`, on with no switch (1.8.1). Measured together with 0156 and 0157 (other decode kernels), so the row's own expectation (bit-identical, mean KL 0.000000, §5) was not isolated: KL against the CPU base at micro-batch 1 0.00201 -> 0.00208 nats, decode +6.4 % at depth 0 and +5.8 % at 4k, at 165 W | `measured-here` |
| 2 | the sigmoid router as one launch | **built**: 0159, 0064's top-k kernel with a sigmoid arm and the selection bias, on (`GGML_OPENCL_FUSE_TOPK_MOE=0` turns it off). KL 0.001950 nats against 0158's 0.001999 (default batch), decode at 4k +0.6 to +1.2 %, at 165 W. The FFN norm as its prologue is not in it: the matcher starts at the sigmoid | `measured-here`; `code` |
| 3 | the conv without the copy | **its own campaign**, [inkling2-conv-chain](inkling2-conv-chain.md): the residual, scale and stream in the conv's store (0260-0262, 0282/0283) are the default since 0288, 440 fewer launches a graph, bit-exact; the dynamic-tap op (0293/0294) and every site in a direct layout (0295/0296) are opt-in; the store without the copy and the conv in its consumer's epilogue are open there | `measured-here` |
| 4 | the rel bias computed inside the attention kernel | **not on `development`**. The FA port (0193-0199q2), Inkling's default since 0269, reads the bias table as a run of 16 bins on prompt batches. The table-free bias from its two factors is F2 in [inkling2-fa-port](inkling2-fa-port.md)'s Open list | `code` |
| 5 | the controller in two launches | **built**: 0221 (more than 8 rows, one launch) and 0226 (1 to 8 rows, a pair of kernels a control, the vLLM-XPU port's geometry), `GGML_OPENCL_LOOP_CONTROL`, `f32` the Inkling default since 0269. The controller's sites are not batched into one launch (TensorFold batches Q/K/V, `xpu_main.zig:930`): 96 controls a graph (4 a core visit, 24 core visits), a pair of kernels each. 0226 alone: plain decode +9.35 % at depth 0, +6.59 % at 32k (q8_0:q8_0 K/V, at 165 W). In the default, on against off: a verify step -13 % at depth 0, -10 % at 32k (K q8_0 / V q4_0, ubatch 1,024, DSpark width 3, uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70)) | `measured-here`; `code` |
| 6 | the depth mix as one launch | **built for more than one row**: 0204-0207, `GGML_OP_DEPTH_MIX`, the Inkling default since 0269; a one-row decode step keeps the chain. On against off in the default (configuration and power as row 5): prefill at 32k 1,048 against 861 t/s (+21.7 %), a verify step -23 % at depth 0, -18 % at 32k. Beside it: 0170-0180 move the mix's products off the generic F32 matvec (on), 0187 runs its transposing copy and the bias table's permute as a tiled transpose (opt-in, `GGML_OPENCL_CPY_TRANSPOSE=1`) | `measured-here`; `code` |
| 7 | one row stack for the attention projections | not built | `code` |
| 8 | scales and biases in the GEMV epilogue | not built | `code` |
| 9 | the answer read on the card | **built for the drafter**: the OpenCL ARGMAX (0240, 0242) keeps the DSpark drafter's chain on the card, [inkling2-dspark](inkling2-dspark.md). The target's verify still reads full logit rows on the host (`src/exec/verify_walk.h`, `walk_verify`) | `code` |
| 10 | the LM head with the output norm folded | not built | `code` |

The rows not built, and the parts of built rows left out, are in §10.

## 0. What was read, and what may be believed

| source | what | class |
|---|---|---|
| `zig/kernels/xpu/inkling2/ink2.cl` (2,247 lines), `zig/src/families/inkling2/xpu_main.zig`, `zig/src/families/inkling2/kernels.zig` at TensorFold tag `b70-inkling2-mini-20261121` (`e47dc7ae8`) | the launch sequence and every kernel it enqueues | `code` |
| TensorFold `git log ea5576501..e47dc7ae8` (21 commits), esp. `e47dc7ae8` (the v2 path, "~8 launches a plain visit") and `7781c611b` (the conv scales) | intent, defaults chosen by their A/Bs | `code` |
| `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-graph.cpp`, `ggml/src/ggml-opencl/ggml-opencl.cpp` at the 1.8.0 series (`de47865`), patches 0133-0152 in `contrib/llama.cpp` | our graph, our existing fusions | `code` |
| the per-token kernel profile quoted in §4 (kernel name, count, device time, the Arc Pro B60, cap not recorded) | taken before this study, quoted | `measured-here` (quoted) |

TensorFold's ~2-3× decode advantage is their number. This document only checks the
part of it that is structural — the launch count — and never treats the speed claim
as measured here. Their output was not compared against ours; `tools/xpu/inkling2_ref.py`
is their own f32 reference, not ours.

Rules of the house that bind any follow-up: `CLAUDE.md` (correctness judged at the
answer — mean KL no more than 0.03 nats worse than the arm's baseline on the same card
and window, argmax agreement down by at most 1 point), `docs/sop-card-window.md` before
a leg, `docs/campaigns/inkling2-mini-b60.md` for the campaign's own gate shape.

## 1. Counting rules

Decode step, batch 1, one new token, flash attention on, the pinned IQ4_NL experts,
OpenCL on an Arc Pro. A "launch" is one kernel enqueue on the card.

The model visits 48 times a token; 24 of those visits are in the looped core and carry
cross-pass messages (`CORE0 = 6`, `CORE1 = 18`, `VISITS = 48` — TensorFold
`xpu_main.zig:65-70`, our `inkling2-loop.cpp`). Below: **plain visit** (a non-core visit,
no messages) and **message visit** (a core visit, three Q/K/V inputs and the FFN input
each gated on a message).

## 2. TensorFold's sequence, per visit

Defaults from `xpu_main.zig:787-794` (`rows4 = 4`, `down2`, `conv_s` on; `bigx4`, `row1`,
`pro`, `v1`, `fd1`, `ch256`, `expk_b` off), i.e. the `stepV2` path at `xpu_main.zig:861-1017`.

### plain visit — 8 launches

| # | kernel | what it computes | file:line | grid |
|---|---|---|---|---|
| 1 | `ink2_mix3n` | depth mix over the block stack **and** the RMS norm of the mixed rows, all three queries at once | `ink2.cl:614` (`mix_core:517`, helper `xpu_main.zig:853`) | 1 × 512 |
| 2 | `ink2_gemv_bigx2` | one Q8_0 GEMV over the row stack `PROWS = 8576` = q 3072 \| rel 384 \| gate 3072 \| k 1024 \| v 1024, **plus** the f32 rows appended (`small_rows`: sink 24, k_dyn 32, v_dyn 32) → `P`, `D` | `ink2.cl:1899`, launched `xpu_main.zig:943` | `(PROWS+small)/32` |
| 3 | `ink2_attn2` | prologue folded in: q clip (per-channel scale then the L2 clip), rel clip, k/v 4-tap short conv read out of the parity history then clipped, V RMS norm, the conv result stored to the f16 K/V cache; then scores with the rel bias dot computed per key from the f32 table, the zero-sink softmax, the V sum, the output gate sigmoid | `ink2.cl:754` (prologue body `:765-800`) | `NH = 24` × 256 |
| 4 | `ink2_gemv_conv2s` | O projection Q8_0 **plus** the post-attention 4-tap conv **plus** the residual add and the conv scale → `attn_out` | `ink2.cl:2090` (`gemv_conv:847`, `gemv_conv2:1938`), launched `xpu_main.zig:987` | `C/16` |
| 5 | `ink2_mix3` | depth mix for the FFN input (no norm) | `ink2.cl:606`, helper `xpu_main.zig:838` | 1 × 512 |
| 6 | `ink2_router_k` | FFN RMS norm + the router GEMV (one expert a work-group) + the top-8 and the renormalised weights **in the last work-group** (atomic arrival counter) | `ink2.cl:1802`, helper `xpu_main.zig:849` | `NE = 128` |
| 7 | `ink2_gateup_nvfp4c` | NVFP4 gate+up, two row pairs a subgroup, nibbles → fp16 fields in registers (`nv_dot8:1677`, `nv_dot32:1687`) + SITU | `ink2.cl:1696`, launched `xpu_main.zig:1006` | `FF/32` × `TOP = 8` |
| 8 | `ink2_down_nvfp4d` | NVFP4 down, two rows a subgroup with the lanes = 8 experts × 2, the cross-expert combine in-register, **plus** the post-FFN conv **plus** the residual | `ink2.cl:2064`, launched `xpu_main.zig:1007` | `C/32` |

### message visit — 14 launches

Same 8, with three additions (`xpu_main.zig:908`, `928-935`, `995-999`):

| # | kernel | what | file:line |
|---|---|---|---|
| 0 | `ink2_mix3` | the depth mix of the four message rows, batched (grid `.y` over sites) | `ink2.cl:606`, `xpu_main.zig:908` |
| 9-10 | `ink2_ctl_down_k` + `ink2_ctl_out2` | the controller's down projection (both RMS norms folded into its prologue) and then gain/forget + the whole `(1-forget)*cur + gain*message` algebra, **three sites (Q, K, V) in one launch** (`xpu_main.zig:930`, grid `.y = 3`) | `ink2.cl:1768`, `ink2.cl:679` |
| 11 | `ink2_norm` | the norm of the controller output (three rows at once) | `ink2.cl:124`, `xpu_main.zig:935` |
| 12-13 | `ink2_ctl_down_k` + `ink2_ctl_out2` | the FFN-side controller (one site) | as above, `xpu_main.zig:997-998` |

### the token

`ink2_embed` (`:44`, Q8_0 row + the token norm) + 24 × 8 + 24 × 14 + the final `mix3n`
+ `ink2_gemv_q8_4` (`:2055`, the LM head, four rows a subgroup; `ink2_gemv_q8n:1085` folds
`output_norm` into the head) + `ink2_sample_part` (`:1125`, soft cap + Gumbel argmax per
part, on the card) + `ink2_argmax_final` (`:493`) ≈ **533 launches a token**.

Two mechanisms make that number possible and are worth naming before the fusion table:

* **No conv state, no shift.** The 3-tap window is a double buffer indexed by position
  parity — `hist2[(il*2 + par)*hsz]` read, `hist2[(il*2 + 1 - par)*hsz]` written
  (`xpu_main.zig:877-878`, `HIST = 6656` channels). Nothing is copied and nothing is
  concatenated: the conv is read by the kernel that consumes it.
* **No bias table.** `attn_rel_bias` is uploaded f32 (`xpu_main.zig:421`) and the per-key
  bias is a 16-term dot against `r` inside the attention kernel (`ink2.cl:765-770`, the
  `relb` + `Span` arguments). No table GEMV, no gather, no mask tensor.

Long context (past `split_at = split_swa = 256` keys): `ink2_prep` (`:214`) + `ink2_attn_split`
(`:1595`, `CH = 256`) or `ink2_attn_fd2` (`:2109`, 64-key chunks, prologue folded) +
`ink2_attn_merge` (`:1659`) — 3 launches instead of 1. Prompt chunks of 64 rows use the
`*_b` family (`:1170-1594`, incl. `ink2_route_lists:1441`, `ink2_combine_b:1570`).

## 3. Ours, per visit

From the graph at `de47865`. The OpenCL kernel names are the ones in the profile quoted
in §4; where a fusion in the series exists it is named. `n_tokens = 1`.

| step | graph (`inkling2.cpp` unless noted) | card | launches |
|---|---|---|---|
| depth mix, attention | `CPY`→stack row `:209`, `RMS_NORM(states)` `:216`, `MUL_MAT(states, query)` `:224`, `SOFT_MAX_EXT` `:225`, `CONT(TRANSPOSE(states))` + `MUL_MAT` `:226`, one `CONT(view)` `:338` | `cpy_f32_f32_pack`, `rms_norm`, `gemv_f32_f32_mc`, `soft_max`, `cpy_*`, `gemv_f32_f32_mc` | 7 |
| attention norm | `NORM_RMS(attn_norm)` `:352` | `rms_norm_mul` | 1 |
| q | `MUL_MAT(wq)` `:365` | `mul_mv_q8_0_f32_flat` | 1 |
| k | `MUL_MAT(wk)` `:366` + `convolve` `:233`: `VIEW`, `CONCAT(past, x)`, conv state store `:251`, `SSM_CONV`, `ADD(cur, out)`, `SCALE` | + `concat_b4_pack`, `set_rows`/`cpy`, `ssm_conv`, `add_row`, `scale_f32_4` | 6 |
| v | `MUL_MAT(wv)` `:368` + `convolve` | idem | 6 |
| rel r | `MUL_MAT(attn_rel)` `:370` (f32) | `gemv_f32_f32_mc` | 1 |
| clip q | `MUL` `:166`, `SQR`/`SUM_ROWS`/`SQRT` `:170`, `SCALE_BIAS` `:171`, `FILL` `:173`, `DIV` `:173`, `CLAMP` `:175`, `MUL` `:175` | `mul`, `sqr`, `sum_rows`, `sqrt`, `scale_f32_4`+`add_row`, `fill`, `div`, `clamp`, `mul` | 10 |
| clip k | idem, no per-channel scale | idem | 9 |
| V norm | `RMS_NORM` `:374` | `rms_norm` | 1 |
| clip r | as clip q | idem | 10 |
| sink | `MUL_MAT(attn_sink_proj)` `:393` | `gemv_f32_f32_mc` | 1 |
| bias table | `PAD` + `MUL_MAT` `:396`, `SUB(sinks)` `:398`, `CONT(PERMUTE)` `:399` | `mul_mat_f32_f32`, `sub_row`, `cpy_*` | 4 |
| dense fallback gather | `GET_ROWS(table, rel_pos)` `:401`, `CONT(PERMUTE)` `:403` | `get_rows`, `cpy_*` | 2 |
| zero the sink argument | `FILL` `:406` | `fill` | 1 |
| attention | `FLASH_ATTN_EXT` `:409` with the table and the bins (0140-0144, 0146, 0152) | the `flash_attn_*` family | 1 |
| output gate | `MUL_MAT(wqkv_gate)` + `SIGMOID` + `MUL` `:414` | `mul_mv_*`, sigmoid, `mul` | 3 |
| o + post conv | `MUL_MAT(wo)` `:415` + `convolve` | as k | 6 |
| residual | `ADD` `:420` or `CPY`→stack `:421` | `add_row` / `cpy` | 1 |
| depth mix, FFN | as above `:431` | | 7 |
| FFN norm | `NORM_RMS` `:435` | `rms_norm_mul` | 1 |
| MoE | router `MUL_MAT` f32, `SIGMOID`, `ARGSORT`, `GET_ROWS(probs)`, `SUM_ROWS`, `DIV` (`llama-graph.cpp:2310-2394`, sigmoid gating), the id/bank gathers `:2637-2662`, `QUANTIZE_Q8_1` (the dp4a reorder+quant path, `kernel_moe_reorder_quant_a_q8_1`), `MUL_MAT_ID(gate_up)`, `GLU/SITU` (0150), `MUL_MAT_ID(down)`, the combine (`llama-graph.cpp:2677`) | `gemv_f32_f32_mc`, `argsort`, `get_rows` ×2-4, `quantize_q8_1`, `mul_mv_id_iq4_nl_q8_1`, `situ_f32`, `mul_row` | ~13 |
| ffn post conv | `convolve` `:455` | | 5 |
| residual | `ADD` `:457` | `add_row` | 1 |
| **plain visit** | | | **≈ 98** |

Message visit adds four `control()` calls (`:278-288`, called at `:346` ×3 and `:433`).
Each is `RMS_NORM` ×2, `CONCAT`, `MUL_MAT(ctrl_down)`, `MUL_MAT`+`TANH` ×2, `MUL` ×2,
`SUB`, `ADD` = 12 launches, plus one `CONT` per message view: **+54 → ≈ 152 a visit.**

**A token: 24 × 98 + 24 × 152 + embed and the output mix/head ≈ 6,000 predicted**
against the ~6,400 measured. The inventory also predicts the profile's individual
counts closely: `sum_rows` 195 = 144 (clip, 3 a visit) + 48 (the router's renormalisation)
+ 3 (0148's stack anchors); `clamp` 145, `sqrt` 144, `sqr` 144 = 3 a visit; `fill` 192 =
3 clip fills + the sink fill; `ssm_conv` 192, `concat_b4_pack` 192 = the four conv sites;
`rms_norm` 360 = mix (96) + V (48) + controller (192); `sub_row` 96 = the four
controller subs. `get_rows` 97 is the MoE id/bank tables, not the bias gather — 0143/0146
read the bins inside the attention kernel, so the dense gather at `:401` is dead in the
served graph. What the inventory does not account for is per-op extras (`SCALE_BIAS` as
two kernels, the id gathers) — a few hundred a token.

So: **TensorFold ≈ 8 (plain) / 14 (message) a visit; we are ≈ 98 / 152.** The whole gap is
in glue — reductions, norms, clips, copies, convolutions — not in the GEMVs.

## 4. Where the time is, and what that rules out

The quoted profile (`measured-here`): ~6,400 launches a token, ~26 ms of device time,
against ~10 ms for the bytes at 400 GB/s. Splitting the profile:

| kind | launches a token | device ms | |
|---|---|---|---|
| GEMV over weights: `mul_mv_q8_0_f32_flat` 353, `mul_mv_id_iq4_nl_q8_1` 88, `mul_mat_f32_f32` 312, `gemv_f32_f32_mc` 264 | 1,017 | 14.5 | near the bytes floor; a fusion here changes rounding, not launches |
| MoE quant-on-the-fly: `quantize_q8_1` 88 | 88 | (inside the 4.79 of `mul_mv_id`) | §8, row 2 |
| everything else — norms, clips, copies, conv, controller, router, sampling | ~5,300 | ~11 | launch-bound: hundreds of kernels a token at 1-3 µs each, on ≤ a few thousand elements |

The 10 ms/400 GB/s floor is weight traffic, which no fusion in this document touches. What
the fusion rows attack is the ~5,300 launches and ~11 ms of small-kernel work — that is
where a launch-bound decode loses, and it is what TensorFold's sequence removes.

## 5. The fusions, ordered by launches saved per unit of work

Effort classes: S = a graph change plus one small kernel or a matcher relaxation;
M = a new ggml op with its CPU reference and a kernel; L = new kernel geometry plus a
weight or state format change. Ratio = launches a token ÷ effort weight (S=1, M=3, L=5).

| # | fusion | where it sits in TensorFold | how it lands in our stack | launches a token removed | rounding / other-model risk | class |
|---|---|---|---|---|---|---|
| 1 | **the three clips as one op**, and the `FILL` constants folded away. One op per clip: per-channel scale, the row sum of squares, `min(1, t/norm)`, the multiply | folded into the consumer: `ink2.cl:765-770` (q, rel) and the k/v prologue in `ink2_attn2:754` / `ink2_attn_fd2:2109` / `ink2_prep:214` | graph-level in `inkling2.cpp:164-176`: one `GGML_OP_NORM_CLIP` (a=cur, b=per-channel scale, params threshold and eps) with the CPU reference in `ggml.c`, and one `kernel_norm_clip_f32` in `glu.cl`-style f32. Inkling emits it; no other model sees it. The three `ggml_fill(ctx0, norm, threshold)` are constants — hoist them once per graph | **1,392** (3 × ~9.7 × 48) | keep the arithmetic order (`sum of squares` in the row order, then the divide, then the clamp) and the result is bit-identical; expect mean KL 0.000000. Nothing else changes: the op is emitted only by the inkling graph. Red case: drop the clamp | `code` (their fold) + `measured-here` (the profile's clip mass) — **idea only** for the op itself |
| 2 | **the MoE router as one launch**: extend 0064's fused top-k to sigmoid gating, and fold the FFN norm into it as a prologue | `ink2_router_k:1802` — norm + router GEMV + top-8 + the renormalised weights, the last work-group wins by atomic counter; launched `xpu_main.zig:1001` | `ggml_opencl_can_fuse_topk_moe` requires `GGML_OP_SOFT_MAX` as its first node (`ggml-opencl.cpp:11479`); Inkling's gating is `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID` (`llama-graph.cpp:2292-2295`), so the pattern never matches and the router runs as six kernels (`sum_rows` 192 and `div` 192 in the profile are its). Admit the `SIGMOID` head in the matcher, keep the same scan for `ARGSORT/GET_ROWS/SUM_ROWS/CLAMP/DIV`, add the norm node as an optional prologue | ~240 | the renormalisation's sum order changes greedy text and draft acceptance — this tree already knows that (`llama-graph.cpp:2400-2420`, the MTP expand-order note); needs its own red case and the KL gate. Other models: the matcher is per-pattern, softmax arms keep the existing kernel | `code` (both sides) — **idea only**, our kernel changes, no port |
| 3 | **conv without the copy**: the 3-tap window kept in a rotating buffer by position parity (no `CONCAT`, no state store), and `ADD`+`SCALE` folded into the conv kernel | `xpu_main.zig:877-878` (`hist2`, `HIST = 6656`), the conv read by the consumer: `ink2.cl:771-786` (attention prologue), `ink2_gemv_conv2s:2090` and `ink2_down_nvfp4d:2064` (GEMV epilogue), `ink2_conv_res:319` | graph: keep `history` as the persistent window and write the new column at `parity` instead of `CPY`+`CONCAT` (`inkling2.cpp:244-251`), i.e. `SSM_CONV` over a strided view; backend: a `ssm_conv` variant that takes the rotating window and does `SCALE` and `ADD(cur, ·)` in its epilogue | ~770-970 (4 sites × 4) | the recurrent-state layout is checkpointed; the shift must stay byte-exact (`save_state`/`load_state` compared), and the conv scale must stay exactly where the graph puts it. `ssm_conv` is used by other models — new kernel behind a pattern guard, old geometry kept | `code`-derived (`ink2.cl`, `xpu_main.zig`) |
| 4 | **the rel-bias table inside the attention kernel**: no `PAD`, no 1025 × 24 table GEMV, no `SUB`/`PERMUTE`, no gather | `l.relb` f32 (`xpu_main.zig:421`) read per key against `r` in `ink2.cl:765-770` and the score loop; the sink folded in the softmax denominator | the plumbing exists: 0140-0144 pass the compact table and the bins to a `flash_attn_*` variant (`-DFA_BIAS_TABLE`). Change what that variant reads: pass `attn_rel_bias` and the clipped `Rcur` instead of the table, do the 16-term dot per (key, head) | ~576 on the decode graph, plus the table's traffic (~15 MB a token at 24 heads × 1,025 bins) and the whole table build on the prompt path | the bias term joins the score accumulation instead of being added to the mask in f32 before the one f16 rounding — a different rounding chain, so the KL gate is mandatory (and 0152 is a reminder that bias-bin indexing bugs hide in the block-split paths) | `code`-derived |
| 5 | **the controller as two launches**, three sites batched | `ink2_ctl_down_k:1768` (both norms folded into its prologue) + `ink2_ctl_out2:679` (gain, forget, and `(1-forget)*cur + gain*message`), one launch for the three Q/K/V sites (`xpu_main.zig:930`, grid `.y = 3`), and the message mix batched too (`:908`) | new op with a CPU reference — the 0150 SITU pattern — over `control()` (`inkling2.cpp:278-288`), plus one stacked tensor for the four `ctrl_down`/`ctrl_gain`/`ctrl_forget` pairs at load so one launch can cover three sites | ~1,000 (4 sites × 12 − the 2-3 that replace them, × 24) | keep `ADD(SUB(cur, MUL(forget,cur)), MUL(gain,message))` in that order or eat the KL; the stacked weight tensor is a conversion (exact-copy check); only the looped core is affected | `code`-derived |
| 6 | **the depth mix as one launch** — the state rows' RMS norm, the score GEMV, the softmax and the weighted sum in one kernel over the 0148 stack | `ink2_mix3n:614` / `ink2_mix3:606`, `Slots` at `:606`, helpers `xpu_main.zig:838`/`853`; fixed-order work-group reductions `wg_sum:20-28` | an OpenCL pattern fusion over 0148's stack (`CPY` + `RMS_NORM` + `MUL_MAT` + `SOFT_MAX` + `CONT(TRANSPOSE)` + `MUL_MAT`), decode only (≤ 25 rows × 2304 f32 = 2.3 MB read a launch). This is the cleanest 1:1 transfer in this document: 0148 already built the layout their kernel expects | ~300 (2 mixes × ~6 × 48, incl. the 2304 × n transpose copy) | the state RMS norm and the ≤ 25-score softmax change reduction order → KL gate; 0148's rule stands (rows newest-first, byte-identical stack writes). Inkling-only | `code`-derived |
| 7 | **one row stack for the attention-side projections**, the FFN norm folded into it: q \| rel \| gate \| k \| v as one Q8_0 stack, the f32 rows (sink, k_dyn, v_dyn) kept in a second tensor | `PROWS = 3072 + 384 + 3072 + 1024 + 1024` (`xpu_main.zig:73`), `ink2_gemv_bigx2:1899` with `Wsm`/`nsmall` for the f32 rows, `ink2.cl:2` (Q8_0 int8 rows + fp16 scale per 32) | build one stack at load from `wq`/`wk`/`wv`/`wqkv_gate` (same Q8_0 class, so no requantisation of anything already Q8_0) and one `MUL_MAT`; keep `attn_rel` and `attn_sink_proj` f32 in a second launch | ~192 (4 a visit) + ~48 if the norm folds | a repacked weight needs the exact-copy integrity check; quantising the f32 rows would change the answers, which is §8 territory | `code`-derived |
| 8 | **per-tensor weight scales and biases in the GEMV epilogue** (the `w_scale`/`w_bias` reads around a projection, the experts' `expert_weights_scale`, the clip's `SCALE_BIAS` leftovers) | every projection kernel takes its scale and bias as arguments, e.g. `ink2_gemv_conv2s:2090` | a backend pattern fusion `MUL_MAT` + `SCALE`/`SCALE_BIAS`/`MUL_ROW` for the decode shapes, applied after the dot | ~192-384 | generic: every model with `w_scale`. Same order → bit-identical; guard it and give it a red case | `code`-derived |
| 9 | **the answer read on the card**: soft cap + argmax as a two-kernel tree | `ink2_sample_part:1125` (per part, Gumbel for sampled modes) + `ink2_argmax_final:493` | a small `ARGMAX` op (CPU reference) or keep the logits on the card and copy back the 4 bytes, only where the served path needs no per-token logprob — i.e. the MTP drafter, which pays the draft path's cost | few launches; removes the logits device-to-host (vocab × 4 B a token) and one host sync a token | argmax is exact, so no arithmetic risk; sampled modes stay host-side; the answer-logprob path must keep full logits | **idea only** |
| 10 | **the LM head with the output norm folded** | `ink2_gemv_q8n:1085` | backend fusion `NORM_RMS` + `MUL_MAT` at `inkling2.cpp:466`-`:470`, leaving the read-back discipline 0083 already applies at that step alone | ~2 a token (one per token) | trivial; not worth a leg on its own | `code`-derived |

The rows above account for ~5,000 of the ~6,400. Getting to their 8 (or 14) a visit needs
the parts of their design that are not fusions — the quantisation and precision choices in
§8 — and is not on the table here.

## 6. The first three

1. **Row 1, the clips as one op.** 1,392 launches a token for a graph change, one CPU
   reference and one f32 elementwise-plus-reduction kernel. It touches no other model, it
   can keep the arithmetic order (so the KL gate should read 0.000000), and the pieces are
   already in the profile: `clamp` 145, `sqr` 144, `sqrt` 144, three of the 192 `fill`, part
   of the 416 `mul`, part of the 482 `scale_f32_4`. Do it before anything that changes an
   order, so it becomes a clean baseline.
2. **Row 2, the router matcher.** 240 launches a token by relaxing one node test in
   `ggml_opencl_can_fuse_topk_moe` plus folding the norm node: the fused kernel family
   (0064) already exists and is already proven on other models. Land it with the
   fusion-count log and a red case, and treat greedy-text drift as expected (the tree's own
   note at `llama-graph.cpp:2400-2420`).
3. **Row 3, the conv window.** ~800-970 launches a token, and it is the mechanism that
   explains most of the difference in §3: our four conv sites are five launches each of
   copies and shifts, theirs are zero. Highest risk of the three (state format, checkpoint
   byte-exactness, `ssm_conv` is shared), so it goes with the state save/load comparison and
   the campaign's depth-0/4k/32k needle re-check.

Row 4 (bias into the kernel) and row 5 (the controller) carry the next ~1,500 launches;
row 5 is the largest single count in the whole table but needs a new op plus a stacked
weight tensor, so it follows the three above. Row 6 is cheap once row 1 has removed the
clips from the same neighbourhood.

## 7. What TensorFold does that we already do

* **SITU as one op.** Ours: 0150 (`GGML_GLU_OP_SITU`, `kernel_situ_f32` over the merged
  gate/up by strides). Theirs: SITU inside the gate/up kernel (`r.situ_b`, `r.situ_lb`
  arguments at `xpu_main.zig:1006`). Same decision, already paid for.
* **Merged gate+up experts.** `layer.ffn_gate_up_exps` and `MUL_MAT_ID`; theirs `l.exp.gu_q`
  as one tensor.
* **A card-side top-k.** 0064's `kernel_topk_moe_softmax_norm_n4..n64`; theirs the last
  work-group of `ink2_router_k`. We have the kernel, we just do not match it to this
  graph (row 2).
* **Expert weights from sigmoid + renormalisation, not softmax over the router logits**, and
  the expert-weight scale: `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID` and
  `hparams.expert_weights_scale` as the graph passes them (`inkling2.cpp:443-455`,
  `llama-graph.cpp:2292-2295`, `:2394`) vs `ink2_topk:336` taking `bias` and `wscale`.
* **A persistent depth-mix stack, written once a block, read through views.** 0148; theirs
  `Slots` + `mix3` (`ink2.cl:606`). Same structure, and 0148 is the prerequisite for row 6.
* **The rel bias read inside the attention kernel**, with the sink folded in the softmax:
  0140-0144, 0146, 0152; theirs `relb` + `Span` in `ink2_attn2`. (They go further — row 4.)
* **Norm-and-scale, norm-and-residual, sigmoid-and-multiply, small concat/repeat, the
  GEMV+GLU pair, conv+activation** — the `fuse_rms_add`, `fuse_0049`, `fuse_mm_glu`,
  `fuse_cpy_run`, 0147, 0149 pattern fusions in `ggml-opencl.cpp:825-859`.
* **Multi-row GEMV geometry tuned per tensor**: their `rows4` (pairs for the projections,
  four rows for the LM head, `e47dc7ae8`) against our flat q8_0 GEMV and the f32
  multi-column variants; their two-rows-a-subgroup NVFP4 down against our `MUL_MAT_ID`
  batching. Same lever, tuned separately.
* **Q8_0 for the dense projections** (int8 rows + fp16 scale per 32, `ink2.cl:2`) — the
  profile's `mul_mv_q8_0_f32_flat` 353 a token is those same tensors in Q8_0 on our side
  (`measured-here`). No format change needed for rows 7 and 10.
* **Conv scales kept separate** for the pre, post and down convolutions — their fix in
  `7781c611b` ("keep the post-conv and down projections as separate scales", they had been
  dividing the post residuals twice) is what our loader already does
  (`arcint.attention.conv.{pre,post,down}.scale`, read into `hconn.conv.scale` and the
  per-site `attn_res_post`/`attn_res_down` scales). Worth a sample check, not a change.

## 8. What TensorFold does that would change answers — out of scope

These are not fusions; they are the parts of their 8-launch visit that are paid for in
precision. None is on the plan.

| what | where | why out of scope |
|---|---|---|
| **NVFP4 experts**: nibbles + UE4M3 block scales per 16, nibbles → fp16 fields in registers, fp16 partial products | `ink2.cl:2`, `nv_dot8:1677`, `nv_dot32:1687`, `ink2_gateup_nvfp4c:1696`, `ink2_down_nvfp4d:2064` | we serve the pinned IQ4_NL experts. Their kernel speed is a property of that format; porting the shapes without the format is rewriting the math. Requantising the experts is a model decision with its own KL and needle gate, not a launch-count lever — and 0152 measured what one quantisation change costs in this very model: a q8_0 K/V pair gave mean KL 0.037040 and missed the needle at 64,000 and 120,000 tokens, against 0.005965 and found with f16 (`measured-here`) |
| **Q8_1 for the decode activation** of the expert GEMMs (`mul_mv_id_iq4_nl_q8_1` is *our* on-the-fly q8_1 path; theirs keeps the activation in the same class as the weights and converts in registers) | `ink2.cl:2`, `:1676-1695` | our q8_1 quantise (`quantize_q8_1` 88 a token) exists because the dp4a path wants a fixed activation type. Removing it means changing the expert GEMM's input class — same answer-changing category |
| **f16 K/V history and u8 partial scores** in the chunked attention | `ink2_attn_split:1595`, `ink2_attn_merge:1659` (u8 chunk scores, `half` `Kc`/`Vc`) | our K/V class is a separate decision with its own measured cost (0152's row above); quantising the scores is a further precision change on top of it |
| **f16 accumulation and an `exp2`-based softmax** behind their `acc_f16`/`pro` flags | `xpu_main.zig:620-627`, `ink2.cl:826-860` | ours accumulates in f32 with `exp`; the backend's quantised-prompt-kernel switches (`FA_DPAS_Q`, `FA_DPAS2`, the f16-KV block) are the shape of that decision here, and 0152 is what it costs to move it without checking |
| **Their `pro` path**, where the projections read the unnormalised rows and fold the norm into `gemv_big` (`:959`) | `xpu_main.zig:959` | a different order of norm-then-dot; only viable together with the KL gate, and row 2/6/7 already take the foldable part |
| **Gumbel-on-the-card sampling** | `ink2_sample_part:1125` | sampled output would depend on their RNG stream; row 9 keeps the exact argmax only |

Their f32 reference (`tools/xpu/inkling2_ref.py`) and their comparison script
(`tools/xpu/inkling2_cmp.py`) are the only place their numerics are pinned; a comparison of
their served output against ours is owed before any of their kernels is ported.

## 9. Gates for the follow-up (the study itself ran no card leg)

For each row, the campaign's shape (`docs/campaigns/inkling2-mini-b60.md`):

1. `test-export-graph-ops` on the CPU tree at `-c 2048`: the node count must drop by the
   predicted amount (0150 and 0148 each published such a row — e.g. 11,243 nodes before
   0150, 10,859 after). This is checkable without a card and is the first thing to publish.
2. A CPU build KL gate against the pinned IQ4_NL base logits: mean KL 0.000000 where the
   arithmetic order is kept (rows 1, 3, 7, 8), and within 0.03 nats of the arm's baseline
   where an order changes (rows 2, 4, 5, 6). Each row ships with the red case that must fail.
3. `test-backend-ops` cases for every new or extended kernel at the model's real shapes
   (head 128, 24 query heads over 8, 1,025 bins, 2304 channels, 1,152 expert rows, 128
   experts × 8) — 0152's lesson: the shapes that the suite did not have are where the bug was.
4. On the card, per the SOP card window: the same launch diff by kernel name and count that
   produced §4, before and after; llama-bench tg at depth 0 and 4,096; the needle at
   64,000 and 120,000 tokens for anything that touches attention or the state.
5. Row 3 and row 5 change what is in the recurrent state or in a weight tensor: the state
   save/load comparison and the exact-copy check on the repacked tensors are part of the
   row, not follow-ups.

## 10. Open items

TensorFold's mechanisms not built here; each an operator question, priced from §5 in launches a token (`inferred`):

* **Row 4**, the bias from `attn_rel_bias` and `r` inside the kernel: ~576 launches on the decode graph and the
  table's ~15 MB a token. Its prompt form is F2 in [inkling2-fa-port](inkling2-fa-port.md).
* **Row 7**, one Q8_0 row stack for q, rel, gate, k and v: ~192, ~240 with the norm folded.
* **Row 8**, per-tensor scales and biases in the GEMV epilogue: ~192-384, every model with `w_scale`.
* **Row 10**, the output norm folded into the LM head: ~2.
* **Row 5's batching**: TensorFold runs the controller's three Q/K/V sites in one launch pair (`xpu_main.zig:930`,
  grid `.y = 3`); ours is a pair per site, 96 controls a graph.
* **Row 6 at one row**: `ink2_mix3n` / `ink2_mix3` run at every decode step; ours keeps the chain at one row.
* **Row 2's prologue**: the FFN norm inside the router launch (`ink2_router_k:1802`): ~48.
* **Row 9 for the target**: the target's answer read on the card where no per-token logprob is asked.

Still open from the study:

* The ~400-launch residual between §3's arithmetic and the measured ~6,400 has not been
  attributed line by line; a launch dump with the graph node names alongside would close it,
  and it is the number the follow-up's "before" must use.
* Whether the served graph takes 0143's in-kernel bias variant or the dense fallback on the
  Arc Pro B60 was not verified here (`supports_op` declines on shape; the profile's
  `get_rows` 97 says the fallback is not running, but the `DOWNGRADE` line is the evidence).
  Row 4's size depends on it.
* Their conv-scale fix (`7781c611b`) against our loader's three conv scales: matches in
  reading, not checked against a sample.
* No claim here measures TensorFold's speed. Its kernels were read; its output was not.
