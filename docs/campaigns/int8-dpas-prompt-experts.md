# int8-dpas-prompt-experts — int8 DPAS for the prompt's routed-expert GEMM (MUL_MAT_ID)

**Open.** On `development` the prompt's expert GEMM has five int8 arms: Q8_0 experts on the int8 tile by default
(0167-0169), and four opt-in arms on Xe2 — the IQ3_S / IQ4_NL tile (0071), its 512-column band (0190-0192), its
64-pair tile (0222) and the 2D-block GEMM (0264-0267). On Inkling 2 Mini on the Arc Pro B60 every arm passes the
answer-level bar; on Flash-Next the IQ3_S / IQ4_NL arm fails the argmax bar. Owed: the 2D-block arm's two-lane check,
the defaults, a Flash-Next row on the Arc Pro B70, and the reference mechanisms not built (Open).

## Charter

Run the prompt's routed-expert products (`MUL_MAT_ID` at 16 tokens or more) on int8 DPAS instead of the fp16
DPAS tile that the quantized experts are dequantized into: weights decoded in registers to s8, activations quantized
per 32 values, one int32 dot a 32-block, scaled in float. The lever owns the int8 arms, their gates and switches,
and the evidence that decides their defaults. The models it is measured on: Inkling 2 Mini (IQ4_NL experts in layers
0-19, Q8_0 experts in layers 20-23; 128 experts, top-8; gate/up K 2,304 -> 2 x 2,304 rows fused, down K 1,152 ->
2,304 rows) and Flash-Next (IQ3_S gate/up 2,560 -> 640, IQ4_NL down 640 -> 2,560 in 39 of 48 layers, 512 experts,
top-10). Alchemist's own int8 expert arm (0103, 0104) is recorded here; the Arc A770 left the development host on
2026-11-19, so no gate runs it on a card (CHANGELOG 1.8.0, `code`).

## Reference to follow

| reference | mechanism | how arcint compares | class |
|---|---|---|---|
| Strata (`5f0ae5b5`) `sycl/src/prefill/esimd_moe.dp.cpp:145-147` (`dpas_s8`), `:886` (`quantize_rows`), `:979-983` (`gate_up`), `:1016-1020` (`down`) | the prompt experts on the s8 8x16x32 DPAS: weights decoded in registers to the s8 operand, activations q8_1 per 32 (`amax / 127`), each 32-block's int32 dot to float times (weight scale x activation scale); gate/up IQ3_S, IQ3_XXS, IQ2_S; down IQ4_NL, Q2_0 | 0071 is this arithmetic in OpenCL for IQ3_S gate/up and IQ4_NL down; IQ3_XXS, IQ2_S and Q2_0 are not built (Open) | `code` |
| Strata `sycl/include/strata/prefill/esimd_moe.hpp:43-51` (`choose_mode`), `sycl/src/prefill/prefill.cpp:317-323` (`i8_mode`), `esimd_moe.dp.cpp:812-822` (`bmg_arch`) | unset = auto on a Battlemage device by architecture id (`bmg-g21`, `bmg-g31`), FP16 elsewhere; `0` FP16, `auto` (a leading `a`) per group, any other number forced | the same parse in `kq_i8_mode`; unset is off on every device (Open) | `code` |
| Strata `prefill.cpp:957-1081` (`i8_calibrate`), `:4432-4440` | the crossover measured on the device at first use (int8 against the FP16 chain at 16-256 rows per expert, interpolated), cached by device, driver, formats and shape; a group whose mean rows per expert are under it takes int8 | a fixed default, `GGML_OPENCL_KQ_MM_ID_I8_CROSS=128`, from Strata's B70 figure; the B60's crossover is not measured (Open) | `code` |
| Strata `esimd_moe.dp.cpp:749-754` (`pick_mt`) | 2, 4 or 8 row tiles of 8 per weight decode, by the group's mean tiles per expert | a fixed 32-pair tile (0071, 0190), 64 pairs with a group skip (0222), two 32-pair tiles a work-group (0266) (Open) | `code` |
| Strata `docs/INTEL.md:220`, `:229`, `:488-490`; `docs/INTEL_INT8_EXPERTS.md:83-88` | a B70, IQ3_S, prompts of 1,024 / 4,095 tokens: 645.8 -> 783.5 t/s (+21 %), 1,257.0 -> 1,407.7 (+12 %); crossover 130-250 rows per expert; teacher-forced on 6,002 positions against its own FP16 path: KL mean 0.0002 nats, top-1 99.7 % | arcint's Flash-Next KL rows are one corpus window through the expert cache, a different method (Current state) | `paper` |
| trellis-serve (`8f8e2fcc`) `xpu/csrc/exl3_moe.sycl:432` (`GateUpDpasKernel`), `:559` (`DownDpasKernel`), `:792` (`EXL3_MOE_PREFILL_MB 32`), `:516`, `:618` | the Inkling reference stack's prompt experts: fp16 DPAS on EXL3 weights decoded to fp16, row blocks of 32 pairs, the down's activation block read contiguous | the geometry 0190 follows (fp16 there, int8 here); 0222 (64 pairs) and 0266 (2D block reads, no staged block) leave it by operator decision (Decisions) | `code` |
| inferzero (`39e8d1a`) `zero/kernels/gemm.cl:114-118`; `zero/engine_moe.h:163-180`, `:386-389`, `:431-433`; `zero/kernels/decode_moe.cl:453-461` | int8 DPAS (`intel_sub_group_i8_i8_matrix_mad_k32`) on Xe2; prompt experts by chunk size: 320-1,280 tokens an int8 GEMM decoding each lane's raw weight rows in registers (`moe_rg`), 1,152 tokens and more each expert decoded once a chunk to an int8 copy and one int8 GEMM over the group (`moe_gemm`); on Flash Next only the down takes `moe_rg` | arcint decodes in the kernel a tile at a time, at every chunk size; the decode-once copy is not built (Open) | `code` |
| inferzero `zero/engine_load.h:372-377` (`ARC_FN_PRECISE`) | every matmul input on two int8 passes, the experts included (with the mixer rows in BF16): Flash Next KL prompt / decode 0.0143 / 0.0147 -> 0.0117 / 0.0096, a 4K prompt 180 -> 87 tok/s | one int8 pass (Open) | `code`; the figures `paper` |
| llama.cpp, the pin (`3e4dfa8`): CUDA `ggml/src/ggml-cuda/ggml-cuda.cu:2036-2067`, `mmq.cu:284-345`; SYCL `ggml-sycl.cpp:5521-5597` | CUDA: the pairs sorted by expert (`expert_bounds`), the activation quantized to q8_1 per 32 straight into that order, one int8 MMQ launch; SYCL: one `ggml_sycl_mul_mat` an expert; the pin's OpenCL has no int8 `MUL_MAT_ID` | 0266's pack is the CUDA order in two steps (per-column quantizer, then a copy into route order) | `code` |
| FreeToken (`ba31db2`) `python/freetoken/kernel/csrc/ggml/freetoken/ggml_ops.cu:271-288` | quantized GGUF experts at prompt sizes on the pin's CUDA MMQ (`ggml_cuda_mul_mat_q`) | as the pin | `code` |

## Gate

- **The answer-level bar** (`CLAUDE.md`), arm on against arm off on one card and one window: mean KL at most 0.03
  nats worse, argmax agreement down by at most 1 point, the facts, the needle and the task battery right.
- **Arms that keep the per-pair arithmetic** (0190's band, 0222's 64-pair tile) are expected at KL 0 against off;
  a non-zero row is a finding judged by the bar (`code`).
- **Arms that change the arithmetic** (0071 against the fp16 tile; 0266's sum order) are judged by the bar.
- **Speed, per phase**: prefill gains only if the slowest on-run beats the fastest off-run over interleaved rounds;
  decode stays within the run-to-run spread.
- **Red first, on the card**: each arm's named mutation fails its cases, and the arm's TAKEN line (or, for
  `llama-perplexity`, which does not print it, a red build) shows that the launch reached it.
- **A default** needs both the bar and the speed row on the served model; the 2D-block arm also needs its two-lane
  and two-request check (its pack is keyed by graph and route).

## Current state

### The arms

Defaults are the code's (`code`, `kq_i8_ops.inc` on `development`).

| patch | arm | switch, default | devices and types |
|---|---|---|---|
| 0071 | the int8 tile, 32 pairs, 128-row band, activation staged in local memory | `GGML_OPENCL_KQ_MM_ID_I8`: unset or `0` off, a leading `a` auto, any other number forced; `_CROSS` 128; `_FMT` unset = both | sub-group 16; IQ3_S gate/up (K a multiple of 256), IQ4_NL down (K a multiple of 32), rows a multiple of 16 |
| 0167-0169 | Q8_0 prompt experts on the same tile | `GGML_OPENCL_Q8_MM_ID`: **on**; `0` or `off` turns it off | sub-group 16, Q8_0, not an expert cache's slots or bank; the int8 program is built at start on every sub-group-16 device |
| 0190-0192 | a 512-column band a work-group (activation staged 5 times for 2,304 rows instead of 18) | `GGML_OPENCL_KQ_MM_ID_I8_WIDE`: off; `1` or `on` | IQ4_NL and Q8_0 (no IQ3_S kernel) |
| 0222 | 64-pair route tiles, 8-pair groups past a tile's count skipped | `GGML_OPENCL_KQ_MM_ID_I8_XT`: 32; only the exact `64` | on the wide tile only; not an expert cache; K a multiple of 32, rows of 16, at most 512 experts, at least 16 tokens |
| 0233 | a forced arm the gate turns away prints one `DOWNGRADE ... op=MUL_MAT_ID` line a key | under forced `GGML_OPENCL_KQ_MM_ID_I8` (`1` / `2`); short batches and `auto` print nothing | the dispatch unchanged |
| 0264-0267 | the 2D-block GEMM: both operands by 2D block reads, no local memory, the activation packed once a route, two 32-pair tiles a weight decode | `GGML_OPENCL_KQ_MM_ID_I8_2D`: off; only the exact `1`; asked before the 64-pair tile | sub-group 16 with the 2D block reads, IQ4_NL and Q8_0, K a multiple of 32 and at least 64 (Q8_0) or 128 (IQ4_NL), not an expert cache |
| 0103, 0104 | Alchemist: int8 DPAS with no local memory, a sub-group owning 2 sets of 8 rows | `GGML_OPENCL_KQ_ID_SG8_I8`: on; `GGML_OPENCL_KQ_ID_NR` 2 | sub-group 8 only; IQ4_XS, IQ4_NL, Q4_K |

### Inkling 2 Mini on the Arc Pro B60

All `measured-here` (CHANGELOG, README 0167-0169, 0190-0192, 0222, 0233, 0266/0267), Inkling 2 Mini IQ4_NL with
its Q8_0 coda; each row names its cap and configuration.

| arm | configuration | speed | answers |
|---|---|---|---|
| Q8_0 on the tile (0167) | 165 W; `llama-bench -fa 1 -p 4096 -b 4096 -ub 512`, two rounds | 410.6 -> 522.4 t/s (+27.2 %); the Q8_0 MUL_MAT_ID profile share 23.2 % -> 2.1 % | KL to the CPU reference 0.001952 (same top 98.50 %) against 0.001950 (98.34 %); at `-ub 1` identical; red (scale dropped) fails 47 Q8_0 cases |
| IQ4_NL on the tile (0071) | 165 W; llama-bench pp4096, ub 512, on top of the F32 arms | 628.2 -> 676.6 t/s | the README's Inkling switch table (this arm with the band, the transpose, the FA port and the depth mix): KL against the CPU reference within 0.00011 nats of the arm without them |
| the band (0190) | 165 W; llama-bench pp4096, `_I8=1` both arms | ub 512 676.5 -> 722.2, ub 1024 712.1 -> 765.7, ub 2048 672.4 -> 723.4 t/s; served (262,144 cells, sliding-window cache, q8_0 KV, ub 1,024, a 4,096-token prompt x 3) 671.4 -> 718.4, decode 35.17 at 4k unchanged | KLD 0.000000 on against off at ub 512; red KL 3.18 |
| 64 pairs (0222) | 165 W; `llama-batched-bench -c 262144 -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0`, `_I8=1 _WIDE=1`, 3 interleaved rounds | 40,960 tokens 921.0 -> 1,002.2 t/s (+8.8 %), 4,096 tokens 1,176.6 -> 1,313.0 (+11.6 %), slowest on above fastest off at both | KL on against off 0, floor 0 (`-c 2048 --chunks 6`); both 0.002289 / 98.273 % against the CPU base; the battery's text identical, the 45k needle found; three reds fail their cases |
| 2D-block GEMM (0267) | uncapped (the default limit, 200 W on the B60); served, the arm off against on; the other switches and the KV precision not stated in the source | prefill at 32k 1,048 / 1,046 -> 1,098 / 1,094 t/s (+4.6 %, two pairs); MUL_MAT_ID in a 1,024-token chunk 367.5 -> 324.3 ms; op screen 1.23x over 20 cases; decode per verify step level | KL against the CPU bases the same on and off: 0.008307 / 96.676 % at 2k, 0.015284 / 96.686 % at 32k; 24- and 9-row prompt tails answered right; the 40 op cases green under `GGML_OPENCL_BOUNDS=1`, red 4 red by its rule |

Against the reference stack on the same B60 at 165 W (trellis-serve `8f8e2fcc`, a PTI profile of the same
4,096-token fixture, `measured-here`, README 0190), per visit, the band against the reference: gate/up 26.46 /
25.4 ms at ub 512 and 21.21 / 20.3 at ub 2048 (within 4-5 %); down 13.56 / 9.8 and 11.03 / 7.5 (1.38x, 1.47x). On
the op rows of 0266 (the B60 uncapped, at its default limit of 200 W) the band's expert tile runs 11.9 TOPS and the dense Q8_0
2D int8 kernel 77.4: the reason for the 2D-block arm (`measured-here`).

The serving configuration measured in 1.8.3 and 1.8.4 sets `GGML_OPENCL_KQ_MM_ID_I8=1` and
`GGML_OPENCL_KQ_MM_ID_I8_XT=64` (CHANGELOG 1.8.3; README 0233), and the 64-pair tile runs only on the band
(`kq_i8_xt64_refusal`, `code`); in that configuration 0 `MUL_MAT_ID` DOWNGRADE lines and the 64-pair TAKEN lines for
iq4_nl and q8_0 (README 0233, `measured-here`, the B60 uncapped, at its default limit of 200 W, 1.8.4).

### Flash-Next

All `measured-here` on the Arc Pro B60 with Flash-Next IQ3_S in 2026-10, power cap not recorded in the source (README 0071,
`docs/concepts.md`), unless named.

- Correctness (`test-backend-ops` `MUL_MAT_ID` at the served shapes): forced int8 12/12, the red (both 32-block weight
  scales `1.f`) 2/12, IQ3_S only 12/12; with the eval list widened to n = 256, 512, 2048, fp16 and int8 12/12 inside
  the NMSE bar of 5e-4.
- Op rows (`test-backend-ops perf`, us/run, fp16 -> int8): IQ3_S m=640 k=2,560 n=16 2,259.39 -> 1,142.74, n=512
  8,482.40 -> 4,154.80; IQ4_NL m=2,560 k=640 n=16 1,199.10 -> 929.77, n=512 5,035.29 -> 3,825.53.
- Served (`tools/fn_sweep.py`, the serving flags, two rounds reversed), both formats: +1.2 % at 8k and +2.1 % at 19k
  with the slot loan, +3.2 % at 8k without; IQ3_S alone: no gain beyond the spread; decode equal; the capital right.
- Answers: one 8,192-token window, `-ub 2048`, `--n-cpu-moe 48` with the expert cache, the fp16 twins bit-identical
  to the reference: IQ3_S alone +0.0059 / +0.0039 nats, argmax -2.95 / -2.47 points; IQ4_NL alone +0.0117, -4.18;
  both +0.0098, -4.27. The KL bar passes every arm, the argmax bar fails every arm.
- The GEMMs 0071 covers are 7.1 % of the prefill span at 2,048 tokens and 10.8 % at 8,192 (OpenCL intercept trace,
  serving flags without the loan); the 2026-10-31 record of the same trace (this document at 0dbcb702,
  `measured-here`) puts the file's other expert formats (IQ2_S, IQ3_XXS, Q2_0) at 9.1 % / 13.0 %, the expert gather at
  38.5 % / 31.8 %, and at 8k the bank stream's `clEnqueueWriteBuffer` on its second queue at 38.8 %. 0071's ceiling
  there is about +3.3 % at 8k (2x on 3.1 %, 1.3x on 7.7 %), what the served A/B measured: the prefill's lever on
  this model is moving the expert weights (the gather and the bank copies), not the GEMM (`measured-here`, same record).
- On the Arc Pro B70 at 220 W, no expert cache, layers 28-47's experts on the card (`-ncmoe 28`, 512-token
  ubatches): the band with `_I8=1` reaches the IQ4_NL down (red 0.96) and gives KLD 0.000000 against the narrow
  tile (README 0190). No int8-against-fp16 row on the B70.
- Flash-Next's serving configuration does not set `GGML_OPENCL_KQ_MM_ID_I8` (README 0233).

### Alchemist (the Arc A770, history)

`measured-here`, the coder model's GGUF on the A770, cap not recorded (README 0103, 0104): 4,096 tokens, ubatch
1,024, f16 KV, 1,915 -> 2,150 t/s; served at q8_0:q4_0, 41k, 843.3 -> 958.5 (+13.7 %); the acceptance task 10/10 x3;
KL against the CPU reference at ubatch 512 0.00585 -> 0.00803, top-1 97.40 -> 96.67 %; peak +43 MiB. The activation
scale is per 256 of K (Strata's is per 32; per 32 was not tried, the first lever for its KL); Strata keeps Alchemist on FP16 (`code`).

### Decisions

- The 64-pair tile leaves the reference's 32-pair geometry; the operator approved it on the priced profile
  (2026-11-25).
- The 2D-block GEMM leaves the reference tile's geometry and may change the sum order, judged by the KL gate
  (operator, 2026-11-29).

## Open

- **The 2D-block arm's two-lane and two-request check** (the pack's key across graphs): owed before a default
  (CHANGELOG). No card case reaches K past a multiple of 128 (served K are 1,152 and 2,304): that loop is
  compile-checked and modelled only (`code`).
- **Defaults**: the IQ4_NL tile, the band, the 64-pair tile and the 2D-block arm are off in the code while the
  Inkling configuration sets the first three; flipping any default is the operator's call, on the rows above.
- **Flash-Next**: the argmax bar fails; the same-method comparison with Strata's teacher-forced figure, and an
  int8-against-fp16 row on the B70, are owed.
- **The B60 crossover** for `auto` (default 128 from Strata's B70 figure, `paper`) is not measured.
- **Strata's Battlemage default** (auto unset, `esimd_moe.hpp:43-51`): the reference's mechanism, not built here; an
  operator question. Priced on Flash-Next on the B60 (`measured-here`, above): +1.2 to +3.2 % served prefill, argmax
  -2.47 to -4.27 points. On Inkling the arms pass the bar.
- **Strata's crossover measured on the device** (`prefill.cpp:957-1081`): the reference's mechanism, not built
  here; an operator question. Not priced; it changes only the `auto` mode.
- **Strata's IQ3_XXS and IQ2_S gate/up and Q2_0 down**: the reference's mechanism, not built here; an operator
  question. Priced reading (`inferred`): at 2x on 9.1 % / 13.0 % of Flash-Next's prefill span (the 2026-10-31 trace,
  this document at 0dbcb702, the B60) the ceiling is about +4.8 % at 2,048 tokens and +7.0 % at 8,192.
- **Strata's row tiles per decode chosen by the group's mean** (`pick_mt`): the reference's mechanism, not built
  here; an operator question. Not priced.
- **inferzero's decode-once int8 copy at 1,152 tokens and more** (`moe_gemm`): the reference's mechanism, not built
  here; an operator question. Not priced on arcint's shapes; inferzero's own Qwen3.6 35B row, 2,048-token chunks 476
  -> 642 tok/s, is `paper`.
- **inferzero's two int8 passes on the expert inputs** (`ARC_FN_PRECISE`): the reference's mechanism, not built
  here; an operator question, the one aimed at Flash-Next's argmax rows. Priced reading (`inferred`): twice the
  arm's DPAS work; inferzero's own price, `paper`, is 180 -> 87 tok/s at a 4K prompt with BF16 mixer rows in the
  same arm.
- **The down projection against the reference**: 1.38x / 1.47x a visit on the band (above); the 2D-block arm's
  figure per visit is not measured.
- **The record on `development`**: `docs/switches.md` has no rows for `GGML_OPENCL_KQ_MM_ID_I8_WIDE`,
  `GGML_OPENCL_KQ_MM_ID_I8_XT` and `GGML_OPENCL_Q8_MM_ID`, and its `GGML_OPENCL_KQ_MM_ID_I8` row reads "not adopted
  on any unit" against README 0233 and the README's Inkling recommendation; `docs/concepts.md` has no entry for
  0167, 0190, 0222 or 0264-0267.

## Where it lives

- Patches on `development`: 0071 folded into `contrib/llama.cpp/patches/0000-09-moe-routing-gemm-tiles.patch`
  (`patches/FOLDED.md`); `0103`, `0104`, `0167`-`0169`, `0190`-`0192`, `0208`, `0208b`, `0222`, `0233`,
  `0264`-`0267`, each with its section in `contrib/llama.cpp/README.md`; the CHANGELOG entries of 1.8.1 (Q8_0 tile,
  band), 1.8.3 (64 pairs), 1.8.4 (refusal) and toward 1.8.5 (2D-block GEMM).
- In the applied tree: `ggml/src/ggml-opencl/kernels/kq_i8_ops.inc` (decode, quantizer, every rule, shared by kernel
  and test), `kernels/mul_mm_kq_i8.cl` (the tile, IQ3_S / IQ4_NL / Q8_0, and the quantizer),
  `kernels/mul_mm_kq_i8_wide.cl` (the band; built a second time with `-DI8W_XT=64 -DI8W_SKIP=1`),
  `kernels/mul_mm_id_i8_2d.cl` (the 2D-block GEMM, its pack and probe), `kernels/mul_mm_id_i8_sg8.cl` (Alchemist),
  `ggml-opencl.cpp` (`ggml_cl_mul_mat_id_kq`, `ggml_cl_mul_mat_id_q8_0_prompt`, `ggml_cl_mul_mat_id_id2d`).
- Tests: `tests/test-opencl-kq-i8.cpp` (device-free); `tests/test-backend-ops.cpp` (the served shapes, `routed=`,
  `id2d=`).
- Switches: `docs/switches.md`; concepts: `docs/concepts.md` §3.
- Related: [grouped-expert-verify](grouped-expert-verify.md) (2-8-row verify batches),
  [inkling2-mini-b60](inkling2-mini-b60.md), [flash-next-llama-engine](flash-next-llama-engine.md).
