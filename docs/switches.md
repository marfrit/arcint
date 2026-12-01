# Switches

Charter item A7 (`docs/milestone-1.0.0.md`, met 2026-10-16): every switch that
1.0 keeps is documented, and diagnostic and red-case switches are named as such.

The promise (charter C4, operator 2026-10-16): the **operational** switches
are stable within 1.x, like the HTTP surface and the command-line flags.
Tuning, off-switch, red-case and diagnostic switches are for measuring and
may change or go without notice.

A switch here is an environment variable read by arcint, by one of its tools,
or by the llama.cpp patch series in `contrib/llama.cpp/patches` (0001-0084,
without the dropped 0031, 0055, 0061 and 0078 (1.4.1), 0073 on its campaign branch and the
retired 0076; 0079 reads no switch). Switches the pinned llama.cpp tree reads by itself
(`GGML_OPENCL_PLATFORM`, `GGML_OPENCL_FUSE_RMS_ADD`, `GGML_OPENCL_F16_MROW` and
the others in upstream's `ggml-opencl.cpp`) are upstream's and not listed;
a patch that only carries one in its context does not add it.
Each switch is in exactly one class:

- **operational**: changes how a service runs; a unit file may set it.
- **tuning**: a shape or threshold whose default was measured. Override it to
  measure.
- **opt-in alternative**: none left. The eight that measured slower or
  neutral were removed from the series in 0.8.1 (operator, 2026-10-16),
  with their red-case and debug switches: the hyper-connection read fused
  (`FUSE_HC_MIX`, `HC_MIX_RED`, `HC_MIX_DEBUG`), the K-split F16 matvec
  (`F16_KSPLIT4`), the per-pair gather grid for a few tokens
  (`GATHER_PAIRS_MULTI`), the two grouped MoE matvecs (`KQ_GROUPED`,
  `KQ_IDG`), one int8 activation term (`KQ_ONE_TERM`), the bank prefetch
  (`MOE_PREFETCH`) and Infernix's LFRU cache policy
  (`LLAMA_EXPERT_CACHE_POLICY`, `_LFRU_BUDGET`, `_LFRU_EXACT`; patch 0055
  dropped whole); also `FUSE_RMS_SCALE`, an alias of `FUSE_0049`. They are
  in 0.8.0's patches.
- **off switch**: turns a default-on mechanism off, to compare or to fall back.
- **red case**: breaks something on purpose, to prove a test can fail.
- **diagnostic**: logging, timing, profiling, debug dumps.

Columns: switch, default (what the code does when the variable is unset),
what it does, the patch that added it (or `arcint` with its source file), and
the evidence with its class (`measured-here` or `code`). "?" means not
determined. "—" means no number recorded. Numbers are as the patch README
states them. Unless said otherwise, the boolean switches read `atoi(value)`:
`0` is off, anything else is on.

These names are not in a table:

- `LLAMA_PPL_SEQ_WINDOWS`, `LLAMA_PPL_PER_SEQ`, `LLAMA_PPL_SEQ_FLIP` (0026)
  are test hooks of `llama-perplexity`, not of the library: a KV window per
  sequence, each sequence decoded on its own, the sequences' order flipped.
  They shape the KL arms of 0026 and 0029 (`contrib/llama.cpp/README.md`).

- `GGML_GALLOC_TOP` is a debug commit on the llama.cpp checkout, not in the
  series. It lists the N largest tensors of a reservation (N up to 64). If it
  stays, it is a diagnostic; it needs a patch first.

- `CLANG` (0071, 0072) names the clang binary `find_clang()` uses to build
  the patches' own kernels (`clang`, `clang-18`, `clang-19` or `$CLANG`, first
  that runs); it is a build helper, not a runtime switch.

- `EXPERT_ROUTE_SELFTEST_LINE_BEFORE_ROTATE`, `_ROTATE_AT_LINE`,
  `_WRITE_FAIL`, `_PENDING_ORDER`, `_ROTATE_ON_PENDING`, `_CROSS_CACHE` and
  `_SKIP_LAST` (`tools/expert_route_trace_selftest.cpp`) are test hooks of
  0069's routing-trace selftest, like the `LLAMA_PPL_SEQ_*` hooks above: some
  select a scenario whose expected result is green (`_ROTATE_AT_LINE`,
  `_WRITE_FAIL`, `_PENDING_ORDER`, `_CROSS_CACHE`), the others are the red
  arms of `tests/python/test_expert_route_trace.py` (`_LINE_BEFORE_ROTATE`,
  `_ROTATE_ON_PENDING`, `_SKIP_LAST`).

## llama.cpp patch series

### Operational

| switch | default | what it does | patch | evidence |
|---|---|---|---|---|
| `GGML_OPENCL_FA_PAGED_OVERLAP` | off | `1`, with the KV window on (`LLAMA_KV_STREAM_UNSAFE=1` and `--llama-kv-resident`): the streamed pages are copied on a second (copy) queue beside the attention of the layer before, ordered by events, and the next step's first layer during the current step's last ones. Experimental opt-in (1.7.0). | 0129l-0129w, 0130c, 0131j | B60, Qwen3.8-27B UD-Q5_K_M at 261k with a 3,584 MiB window: 262.1 against 453.2 ms a decode step (window 295, `measured-here`); KL equal to the serial stream's to the last digit (window 301k). |
| `LLAMA_DORY_MAX_LOOPS` | unset: the tables are those of the file's (or `--llama-dory-loops`) count | `1`..`4`: at load, the Dory model builds its executed-layer tables for that many loops, so a context may choose any count up to it (`llama_set_dory_loops`). Above the file's count it needs the `last_loop` cache; with `per_loop`, or out of range, the library warns and the file's count serves; a value at or below the unit's count changes nothing. arcint units never set it; the flag does: arcint overwrites it from `--llama-dory-max-loops` and reads `llama_model_dory_loops_max` back, refusing the start on a mismatch; with the flag off, a value in the environment that builds larger tables than the unit runs is a refused start naming the variable and the flag. | 0118 | `measured-here`, CPU: bit-equal to a load at the count, 18 of 18 greedy cases; on the 16 GB card (OpenCL) 20 of 20 greedy answers equal a load at the count, where 2 of the 5 prompts could show a wrong count (README 0118 section). |
| `GGML_OPENCL_BANK_STREAM` | off | Copies each expert-bank tensor whole into a VRAM ring on a second queue during prefill. | 0032 | Flash-Next needle prefill 416.1 -> 497.6 t/s, B60 (`measured-here`). The Flash-Next unit sets it. |
| `GGML_OPENCL_DEVICES` | unset: one platform, as before | `P:D[,P:D...]` picks OpenCL devices by platform and device index, across platforms. Overrides `GGML_OPENCL_PLATFORM` / `GGML_OPENCL_DEVICE`. arcint sets it itself from `--device` (one card or two) and names a different caller value once in its log before replacing it; set by hand it matters only to the llama.cpp tools. | 0023 | B60 and A770 on two platforms: `0:0,1:0` lists both. B60 and B70 on one platform: `0:0` the B60, `0:1` the B70 (`measured-here`). |
| `LLAMA_EXPERT_CACHE_MIB` | unset: no cache unless the API sets a budget | Expert-cache budget in MiB, `A,B` for one budget a device. Used only when the API gives none. | 0021, 0024 | — |
| `LLAMA_EXPERT_CACHE_PROFILE` | unset: expert-major round robin | Path of a Strata STRP decode profile that ranks the cached experts. Read together with `LLAMA_EXPERT_CACHE_MIB`. | 0021 | — |
| `LLAMA_EXPERT_CACHE_SAVE` | unset: off | <path>: the expert cache's save profile, written at teardown after the pending copies have landed; not written under a layer split, where the cards' caches would share the one file name (the WARN names it). | 0070 | `code`: 0070:95-108. |
| `LLAMA_EXPERT_CACHE_CPU_MISSES` | off | `1`: a share of each decode layer's missed experts computed on the CPU from the bank (Strata's doorbell tier and its multi-token AVX2 rows, README 0056). | 0056 | Flash-Next decode +15.2 % on six answers, KL +0.0028 nats, B60 (`measured-here`). |
| `LLAMA_SLOT_LOAN_MIB` | unset: no loan unless the API sets a budget | Prefill slot-loan budget in MiB; read only when no parameter was set, an explicit 0 is off, so a tool's own flag cannot be overridden by the environment. | 0068 | `code`: 0068:1753-1756. |

### Tuning

| switch | default | what it does | patch | evidence |
|---|---|---|---|---|
| `GGML_OPENCL_KQ_MM_ID_I8` | off (sub-group 8 and a format without a kernel keep the F16 tile) | Opt-in, not adopted on any unit (README 0071), so not in the operational class and its 1.x promise until the operator decides. MUL-MAT-ID int8 DPAS arm: `1` on, `a` auto by the group's mean pairs per expert against the crossover; a format left out of `GGML_OPENCL_KQ_MM_ID_I8_FMT` takes the F16 tile. Since 1.8.4 (0233) a forced value (`1`, `2`) that the gate turns away for a GEMM-size batch prints one `DOWNGRADE src=opencl op=MUL_MAT_ID type=… path=… reason=…` line a key (and `/props` counts it); a short batch (a decode step, a verify) is the matvec's route and prints none. | 0071, 0233 | `code`: 0071:185-190; 0233's rule `kq_i8_arm_refusal` (27 unit rows). Served on the Arc Pro B60 with Inkling 2 Mini: 0 such lines (`measured-here`). |
| `LLAMA_EXPERT_CACHE_SAVE_RULE` | unset: Strata's xe save (`save_profile`), `cu` the learned profile (`rank_learned_profile`) | The rule the `LLAMA_EXPERT_CACHE_SAVE` profile is ranked by (an unknown word warns and takes xe): xe mixes the counts with the start's ranking as prior mass (the `STRATA_PROFILE_PRIOR_ENTRIES` mass), cu writes the resident head. | 0070 | `code`: 0070:95-107. |
| `GGML_OPENCL_BANK_STREAM_MIN_TOK` | 256 | Least tokens in a ubatch for the bank stream. Below it a MoE GEMM gathers its routed experts. | 0044 | 173 tokens 1.56 s gathered against 1.84 s streamed; 317 tokens 1.96 against 1.84 (`measured-here`). |
| `GGML_OPENCL_BANK_STREAM_RING` | 4 (values below 2 give 4) | Slots in the bank-stream ring. | 0032 | 4 slots take 751 MiB of VRAM (`measured-here`). |
| `GGML_OPENCL_FA_DPAS2_NSG` | 32 | Sub-groups a work-group in the head-256 prompt attention (32 or 16). | 0038 | — |
| `GGML_OPENCL_FA_DPAS2_SPLIT` | 16 | Cap on key splits of that kernel; 1 turns the split off. | 0045 | — |
| `GGML_OPENCL_FA_DPAS2_WAVE` | compute units / 8 x 32 / NSG (20 on the B60) | Work-groups a wave, used to choose the split count. | 0045 | — |
| `GGML_OPENCL_FA_DPAS_F16KV_BLOCK` | 16384 | Keys a block when quantized K/V is converted to f16 for prompt attention. | 0037 | — |
| `GGML_OPENCL_FA_DPAS_OPTS` | none | Extra build options for the DPAS attention programs. Carries the `-D*_RED` red cases (`FA_CARRY_RED`, `FA_QG_RED`, `FA_VBLK_RED`, `FA2_RED`, `FA2_MCLS_RED`). | 0008 | Red case: `-DBK=24` (README, 0017). |
| `GGML_OPENCL_FA_GQA_KV_PER_SPLIT` | by depth | Keys a split in the GQA decode kernel; a value fixes it. Unset: 64 below 2,048 keys, 512 from there. | 0018, 0098 | Search best 512 against 128; no effect from 131,072 keys on (`code`). A verify step 57.2 -> 56.3 ms at ~300 keys (`measured-here`). |
| `GGML_OPENCL_FA_DEC27` | off | `1`: 4 to 8-row attention calls over a q8_0 K and a q4_0 V at head size 256 (the dense 27B hybrid's verify) of 8,192 keys or more read the cache in place: 2D block reads, no local memory, the keys split across one wave of threads. A shorter call keeps `flash_attn_gqa_dpas` (the measured crossover; one `ROUTE .. dec27=below-crossover` line a process, no DOWNGRADE). A call of that kind the gate refuses for its shape prints a DOWNGRADE line and keeps `flash_attn_gqa_dpas`. `2`: the arm at every key count (the tests). | 0227 | On the Arc Pro B60 capped at 165 W (`measured-here`; no other card measured): the FA family's launch time a 6-row call 1,186 us against 2,811 at 77,297 keys; served greedy decode 25.81 -> 30.05 t/s at 77k and 15.41 -> 22.94 at 131k; level at depth 0. The threshold (8,192: the smallest measured size from which the arm wins at 4, 6 and 8 rows) passed its card check (8,191 keys on today's kernels with the ROUTE line, 8,192 on the arm, 8,191 forced on the arm); its device-free checks pass on the recipe host with their reds failing (the gate without the rule, the decisions check's `nomin` mode). A run that tests the arm (op cases, red builds, a perf case below 8,192 keys) needs the value `2`. Offline: 256 GRF, the main kernel spilling 3,648 bytes (ocloc, both targets). |
| `GGML_OPENCL_FA_DEC27_RED` | off | `1` .. `7`: a red build of the arm (the tests only, wrong answers by design; 6 leaves out the P V phase's `1 / c`; 7 is the first build's mask read, wrong on a card at an odd key count only); the TAKEN line ends `RED-BUILD-WRONG-ANSWERS`. | 0227 | Each changes the ISA (ocloc); the model's figures 2e-3 .. 2 (`measured-here`). |
| `GGML_OPENCL_FA_DEC27_SPLIT` / `_MINBLK` / `_CU` / `_TRACE` | rule / 16 / device / off | The arm's split count; the least 32-key blocks a split walks; the compute units the wave is computed from; a log line a call. | 0227 | The rule: 32 splits at 6 rows on 160 compute units (`code`). |
| `GGML_OPENCL_Q8_2D` | off | Opt-in. Dense Q8_0 prompt products (Inkling 2 Mini's attention projections) on Intel Xe2 on the 2D-block GEMM in place of 0058's local-memory tile: `1` the fp16 DPAS arm, `2` the int8 arm (the activations quantized to int8; lossy against `1`). One `TAKEN` line a mode a process (`path=2d-f16` / `path=2d-i8`). `2` stays opt-in in the code; it is now the Inkling unit's setting, the operator's decision, taken after its agent check passed (the unit's environment, the operator's). `GGML_OPENCL_Q8_2D_VISA=1` (off): the fp16 arm's decode as inline vISA. | 0220 | The price of `2` against `1` (`measured-here`, 1.8.4, the Arc Pro B60 uncapped, Inkling 2 Mini at q8_0 K / q4_0 V, mean KL and top-1 agreement against the CPU base): at 2k -0.000134 nats / -0.05 pt, at 32k +0.000171 nats / +0.15 pt. What it buys (`measured-here`, 1.8.3, 165 W, not measured again): the 4,096-token prompt pass 1,176.5 t/s off, 1,230.1 with `1` (+4.6 %), 1,255.3 with `2` (+6.7 %, +2.0 % over `1`); at q8_0:q8_0 mean KL 0.002825 nats (`2`) against 0.002598 (off). |
| `GGML_OPENCL_KQ_MM_ID_I8_2D` | off | Opt-in. `1` (exactly): a prompt batch's MUL_MAT_ID over IQ4_NL or Q8_0 experts on Intel Xe2 runs on the structure of the dense Q8_0 2D int8 kernel: both operands by 2D block reads, no local memory, the int8 activation packed once a route, two route tiles (64 pairs) a weight decode. The int8 codes and scales are unchanged; the rounding order may differ, so the arm is KL-gated. One `TAKEN` line a type a process (`path=id2d`); a launch it declines runs as before and says why once a reason; any other non-empty text but `0` prints one `ignored (0 or 1)` line. `GGML_OPENCL_KQ_ID2D_OPTS` (none): extra build options for its program, carrying the red case `-DKQ_ID2D_RED=4`. | 0264-0267 | `measured-here`, the Arc Pro B60 at 200 W, Inkling 2 Mini: KL against the CPU bases the same on and off (0.008307 nats / 96.676 % at 2k, 0.015284 / 96.686 % at 32k); served prefill at 32k +4.6 % (1,048 / 1,046 -> 1,098 / 1,094 t/s, two pairs), decode per verify step level; the 40 op cases green, the red case red by its rule. Not run: a two-lane check (owed before a default). |
| `GGML_OPENCL_FA_GQA_I8` | off | Opt-in, not adopted on any unit until the card A/B: `1` builds 0088's int8 Q K^T from the raw q8_0 cache for the q8_0 K pairs and 0089's staged 1-3 row form; `0`/unset is the f16 form, byte-identical. With it on, `GGML_OPENCL_FA_GQA_MIN_ROWS=1` routes 1-3 rows to the staged form. | 0088, 0089 | `code`: the fork's DPAS form; card arms owed (README 0088). |
| `GGML_OPENCL_FA_GQA_MIN_ROWS` | 4 | Least query rows routed to the GQA decode kernel. With `GGML_OPENCL_FA_GQA_I8=1`, 1-3 rows take the staged form when it was built; 4+ the direct one. | 0016, 0089 | 1-3 rows faster on the split kernel before 0089: 6 rows 10.3 ms against 4.83 ms the other way (`measured-here`); 0089's staged path is the fork's 48K 1-token 433 -> 244 us (`paper`). |
| `GGML_OPENCL_FA_GQA_OPTS` | none | Extra build options for the GQA attention programs. Carries `GQA_K_STAGED`, `GQA_K_DIRECT`, `BK`, `GQA_ST`, and the red case `-DBK=24`. | 0016 | Red case fails 41 of 53 cases at one geometry (`measured-here`, README 0017). |
| `GGML_OPENCL_FA_GQA_SIDES` | 2 (1, 2 or 4) | Sub-groups per 8 rows in the GQA kernel, for build and dispatch. | 0016 | — |
| `GGML_OPENCL_FA_INTEL_KV_PER_SPLIT` | by depth | Keys a split in the per-head Intel decode kernel; a value fixes it, 128 is the old default. Unset: n_kv/16 in 16-512 for f16 K/V; quantized n_kv/32 in 16-512 on Xe2, on DG2 n_kv/64 in 16-64 and 128 from 16,384 keys. | 0007, 0097, 0098 | A grid of 16-512 keys a split at 0-32,768 keys on both cards (`measured-here`). |
| `GGML_OPENCL_FA_INTEL_OPTS` | none | Extra build options for Intel's FA programs (for tuning). | 0007 | — |
| `GGML_OPENCL_FA_SG8_NSG` | 16 (8, 16 or 32; used with the global-Q build) | Sub-groups a work-group in the sub-group-8 prompt attention. | 0039 | — |
| `GGML_OPENCL_FUSE_0051_PART` | 3 | Which GDN gating inputs fold into the kernel: 1 gate, 2 beta, 3 both. | 0051 | Both: +0.3 % dense agent, +0.9-1.2 % coder, neutral Flash-Next (`measured-here`). |
| `GGML_OPENCL_GATHER_CHUNKS` | 16 | Work-groups an expert's bytes are cut into in the gather. | 0022 | Did not move the gathers' time (`measured-here`). |
| `GGML_OPENCL_GDN_TG_MAX` | 8 | Most tokens the GDN generation kernel takes (a speculative verify's size); 1 keeps the prompt kernel for every batch over one token. | 0066 | A verify step on the A770 coder: GDN 1.044 -> 0.674 ms, same answers (`measured-here`, 0066:15-18). |
| `GGML_OPENCL_IQ_OPTS` | none | Extra defines for the IQ matvec builds (measurement). | 0022 | Carries `-DLB_CHAR4_ARITH`, `-DIQ4_KV_CHAR4` (README 0035), `-DLB_SIGN_MASK4` and `-DQ2_SPREAD_SHIFT` (the decodes before 0053), and the red cases `-DLB_SIGN_RED`, `-DQ2_SPREAD_RED` (README 0053). Since 0054 it reaches the low-bit prompt GEMM's build too. |
| `GGML_OPENCL_KQ_2D_OPTS` | none | Extra defines for the 2D K-quant GEMM programs. | 0014 | — |
| `GGML_OPENCL_KQ_2D_SHAPE` | `64,16,32` | `TM,WG,AT`: token tile, sub-groups, activation read height (8 or 32). | 0011 | Shape as measured in patch 0029 of marfrit-openvino (`measured-here`). |
| `GGML_OPENCL_KQ_2D_T<i>` (i = 0, 1, 2) | unset: the `KQ_2D_SHAPE` values | `TM,WG,AT,KSYNC` for Q4_K, Q5_K, Q6_K. Read by `tools/kq_tune`. A shape that does not build is ignored with a warning. | 0014 | — |
| `GGML_OPENCL_KQ_2D_DEVICE` | on | `0`: no card takes its own searched 2D GEMM tiles; on the Arc Pro B70 (device id 0xe223) the Q4_K int8 kernel runs on 8 sub-groups a work-group and Q5_K/Q6_K synchronise every 8 blocks. A set `GGML_OPENCL_KQ_2D_T<i>` wins over both. | 0132 | B70, dense 27B: pp4096 +0.31 % (4 of 4 interleaved pairs), the same logits (`measured-here`). |
| `GGML_OPENCL_KQ_FEW_MIN` | 2 (sub-group 16), 4 (sub-group 8) | Least column count for the few-column K-quant kernel. | 0009 | — |
| `GGML_OPENCL_KQ_MM_ID2_SHAPE` | 32 x 8 on sub-group 16, 32 x 16 on sub-group 8 | `XT,XSG` of the ID2 MoE GEMM. | 0006 | 32x16, 32x32, 16x32 within 3 %, 64x16 1.7x slower (A770, `measured-here`). |
| `GGML_OPENCL_KQ_MM_ID_CACHE_MIN_TOK` | 64 | Least tokens for the MUL_MAT_ID GEMM on an expert cache's `.slots` / `.bank` tensors. | 0043 | 24 tokens ~1.9 s on the GEMM against ~0.65 s on the matvec (`measured-here`). |
| `GGML_OPENCL_KQ_MM_ID_I8_CROSS` | 128 | The auto mode's crossover in mean pairs per expert; a value at or under it takes the int8 tile. | 0071 | `code`: 0071:186-187. |
| `GGML_OPENCL_KQ_MM_ID_I8_FMT` | unset: both formats | A comma or whitespace list of iq3_s and iq4_nl the int8 arm may take; a format not named takes the F16 tile. | 0071 | `code`: 0071:188,495-498. |
| `GGML_OPENCL_KQ_MM_ID_MIN_TOK` | 16 | Least tokens for the MUL_MAT_ID GEMM on other MoE tensors. | 0001 | — |
| `GGML_OPENCL_KQ_MM_ID_TILE` | sub-group 8: 2,4,2,2; sub-group 16: 4,4,2,4 | `RG,TG,NSGM,NSGN` of the MUL_MAT_ID tile kernel. Refused if it does not fit the device. | 0001 (default from 0033) | Flash-Next needle prefill 494.7 -> 634.1 t/s with the bank stream (`measured-here`). |
| `GGML_OPENCL_KQ_MM_TILE` | 4,4,2,8 | `RG,TG,NSGM,NSGN` of the plain GEMM. | 0001 | Searched on A770 and B60 (`measured-here`). |
| `GGML_OPENCL_KQ_Q8_1_NDST` | 4 (sub-group 16), 2 (sub-group 8) | Destination rows a work-item in the K-quant q8_1 matvec. | 0001 | — |
| `GGML_OPENCL_PAIR_ORDER` | 1 | Order of a verify's expert pairs: 1 bank pairs first, 2 last, 0 token order. | 0022 | 30.7 t/s first, 29.8 token order, 29.3 last (Flash-Next MTP 2, B60, `measured-here`). |
| `LLAMA_EXPERT_CACHE_ADAPT_EVERY` | 6 | Decode tokens between adapt rounds; 0 never adapts. | 0021 | Hit rate 89.9-90.7 % across the constants (`measured-here`). |
| `LLAMA_EXPERT_CACHE_DECAY` | 0.7 | Decay of the routing counts at each adapt. | 0022 | Same. |
| `LLAMA_EXPERT_CACHE_CPU_MISS_THREADS` | 8 | Threads of the CPU miss path (the coordinator and its workers). | 0056 | 6 lower, 10 and 12 as 8; with 0063 and the cap at 64 on UD-Q3_K_XL 12 as 8, 16 slower (13.4 against 16.7 t/s: the pool competes with the decode's 8 threads) (`measured-here`). |
| `GGML_OPENCL_CPU_MISS_MAX` | 64 (16 before 0063) | Missed pairs a decode layer hands to the CPU; the card reads the rest over the link. From 40 on every miss of a verify window (10 experts x <= 4 tokens). | 0056, 0063 | Under 0056's rows 2 / 4 / 8 / 16 / 24 / 32: +4.2 / +8.5 / +11.3 / +13.4 / below 16; with 0063's rows 16 / 32 / 64 on IQ3_XXS 36.1 / 37.7 / 37.9 t/s, on UD-Q3_K_XL 12.5 / - / 16.7, 128 = 64 (`measured-here`). |
| `LLAMA_EXPERT_CACHE_MAX_SWAPS` | 96 | Largest swaps a plan makes; 0 is the discriminator in the swap-queue measurement. | 0022 | Same. |
| `LLAMA_EXPERT_CACHE_MIN_GAIN` | 1.5 | Least gain for a swap. | 0022 | Same. |
| `LLAMA_EXPERT_CACHE_MIN_USAGE` | 2.0 | Least usage for a swap. | 0022 | Same. |
| `LLAMA_EXPERT_CACHE_SPARES` | 4 a layer (minimum 1 when set) | Spare bank entries a layer for swaps. | 0042 | ~263 MB more pinned host memory for Flash-Next (`measured-here`). |
| `LLAMA_EXPERT_ROUTE_TRACE_MAX_MB` | 256 | MiB ceiling the routing trace rotates past; a non-numeric or non-positive value warns and keeps the default (0 used to mean rotate every record). | 0069 | `code`: 0069:685-701,1092. |
| `LLAMA_SLOT_LOAN_CARD_MARGIN_MIB` | 1 GiB | The loan rule's fixed card margin in MiB; a missing, unreadable or non-positive value keeps 1 GiB, capped at 16 GiB. | 0068 | `code`: 0068:3540-3549. |
| `LLAMA_FUSE_QK_L2_NORM` | off | `1`: the hybrid layers' adjacent q/k head groups are normalised in one l2_norm over their joint view (two nodes fewer a pair, one pair fewer a layer). The bf16 gate matvec needs no change: the F16 nc/ksplit matvec already takes 1-8 columns with <64 rows (`code`). | 0082 | `code`; the served A/B is owed (README 0082). |
| `LLAMA_GDN_REPLAY` | off | `1`: a recurrent sequence rolls back by replaying per-token update records (delta, key, gate) onto one base state instead of keeping whole state snapshots; qwen35/qwen35moe/qwen4exp, one sequence, recurrent layers on OpenCL, F32 S = 128. With it on the rows form of 0081 is not used. | 0086, 0087 | `code`; exactness is the device-free replay chain and the owed `GATED_DELTA_NET_REPLAY` card arm (README 0086/0087); VRAM saved from the shapes there. |
| `LLAMA_GDN_STATE_ROWS` | off | `1`: the gated delta-net reads each sequence's live recurrent state straight from the cache at its row index (no `GET_ROWS` temp); single sequence only. | 0081 | `code`; the card arms are owed (README 0081). |
| `LLAMA_MTP_KV_ONLY` | on since 0094 (`0` keeps the full graph) | The MTP head's prompt catch-up decode (no output rows) builds up to the cache store and stops, the retained K/V rows identical to the full graph's. qwen35 and qwen35moe only. | 0080, 0094 | Coder (A770) prefill at 41k 729.75 -> 777.80 t/s, texts md5 identical, with 0083 bit 2 in the same window (`measured-here`, README 0080). |
| `LLAMA_SLOT_LOAN_EXIT_IDLE_MS` | 2000 (4000 the ceiling) | Idle in ms before the loan's exit watchdog bounds the drain; the off words give 0, a typo keeps the default, capped below the watchdog bound. | 0068 | `code`: 0068:4312-4324. |
| `LLAMA_SLOT_LOAN_PREFILL_GROWTH_MIB` | 0 | The prefill's growth band in MiB the kernel rule allows (zero margin); a non-numeric value keeps 0, capped at 16 GiB. | 0068 | `code`: 0068:3885-3895. |
| `LLAMA_SLOT_LOAN_SHED_FLOOR_MIB` | 64 MiB (0 allowed) | The end guard's noise floor in MiB: a shortfall at or above it is a true one fed to the next loan's sizing, below it the guard does nothing; a non-numeric value keeps the default, capped at 16 GiB. | 0068 | `code`: 0068:3967-3976. |
| `STRATA_PROFILE_PRIOR_ENTRIES` | 800000 | The prior mass, in routed entries, the xe save rule mixes into the start's ranking so a short conversation does not wipe the prior (Strata's constant, mirrored). | 0070 | `code`: 0070:105-107,605. |
| `LLAMA_SYNC_TRIM` | 2 since 0094 (bit 2 on; `0` restores upstream's behaviour; bits 1 and 4 off) | Bit 1: skip a context synchronize when this context queued nothing since its last one; bit 2: keep the KV rotation matrices on the cache's device instead of uploading two graph inputs per attention graph; bit 4: one copy for a batch's backend-sampled ids instead of one small read a row. Not used with pipeline parallelism for bit 1. The fork's default is 3. Bit 2 gave the coder decode +1.8 / +2.0 / +1.8 % in window 58 (`measured-here`); bits 1 and 4 gave nothing. | 0083, 0094 | Bit 2 `measured-here` (README 0083); the queue and per-read costs of bits 1 and 4 are the fork's on its stack. |
| `LLAMA_SAMPLER_FAST_TOPK` | 0 (off) | `1`: a row's top-k is taken straight from the logits (llama_top_k_from_logits, patch 0084) instead of building the full 248k candidate array and partial-sorting it; the same entries and the same order of equal logits (ties, NaN, inf). Both arcint's sampler and any future llama common-sampler caller use it. | 0084 (arcint `src/core/sampler.cpp`) | `code` + the device-free exactness cell `tests/test_fast_topk.cpp`; the fork's +1.9 % / +1.85 % is `measured-here` on its stack, the B60 arm is owed. |

### Off switch

| switch | default | what it does | patch | evidence |
|---|---|---|---|---|
| `GGML_OPENCL_FA_WIDE_VERIFY` | on (Intel GQA kernel, 9-64 rows) | `0`: 0028's blocks of 8 rows instead of one wide GQA call. | 0124 | A 10-token tail over 122,880 tokens 561 against 653 ms; KL 0.009329 against 0.009322 (windows 243, 244, `measured-here`). |
| `GGML_OPENCL_BANK_DIRECT` | on | `0`: the decode matvec gathers a missed expert into the card-side mirror instead of reading it from host memory. | 0022 | Flash-Next MTP 2, B60: 26.0 -> 28.2 t/s with it on (`measured-here`). |
| `GGML_OPENCL_CONV_3D` | on | `0`: CONV_3D (the Wan VAE's 3D convs, F32 input and output, weights F16 or F32) falls back to the CPU, the baseline arm. | 0059 | `code`: 0059:83-96. |
| `GGML_OPENCL_F16_XMX` | on | `0`: F16 / BF16 weights times 16+ columns use the tiled GEMM, not the XMX one. | 0022 | Needle prefill 342.8 -> 383.4 t/s with it on (`measured-here`). |
| `GGML_OPENCL_Q8_XMX` | on | `0`: q8_0 weights times 16+ columns use upstream's q8_0 kernels, not the XMX GEMM. On the B60 only (the kernel needs sub-group 16). | 0058 | 1024² image step 2.14 -> 10.95 s with it off, 512² 0.476 -> 3.03 s (`measured-here`). |
| `GGML_OPENCL_Q8_I8` | on | `0`: on Alchemist, q8_0 weights times 16+ columns skip the int8 GEMM (0099). |
| `GGML_OPENCL_KQ_SG8_I8` | on | `0`: on Alchemist, dense q4_K weights times 16+ columns keep the fp16 tile, not the int8 GEMM (0102). |
| `GGML_OPENCL_KQ_ID_SG8_I8` | on | `0`: on Alchemist, the prompt's expert products (IQ4_XS, IQ4_NL, Q4_K) keep the fp16 tile, not the int8 GEMM (0103). |
| `GGML_OPENCL_KQ_ID_NR` | `2` | Sets of 8 weight rows an Alchemist sub-group owns in that GEMM, 1 to 8; one activation read serves them all (0104). From 3 the coder's kernels exceed 256 GRF and IGC retries with rolled loops. |
| `GGML_OPENCL_Q40_2D` | `2` | Dense q4_0 weights times 16+ columns, K a multiple of 256: `0` the 0096 tile, `1` fp16 2D-block GEMM (Xe2), `2` int8 (0099). |
| `GGML_OPENCL_Q40_SG8_SHAPE` | `32,8` | `TMM,WG` of the Alchemist int8 GEMM: tokens a sub-group, sub-groups a work-group. |
| `GGML_OPENCL_F32_SKINNY` | on (Intel) | `0`: skinny F32 products use ggml's paths. | 0005 | Coder router, 512-token prefill: 24.3 -> 9.0 ms, A770 (`measured-here`). |
| `GGML_OPENCL_F32W_F16` | `2` (Intel) | `0`: F32 2-D weights get no f16 copy and multiply in F32; `1`: the copy at every column count (decode too: measured 0.7 % slower decode on Gemma 4 E4B); `2`: the copy only from 16 columns (prompts). | 0110 | — |
| `GGML_OPENCL_FA_DPAS` | on (Intel with DPAS) | `0`: prompt attention keeps `flash_attn_f32_f16.cl`. | 0008 | 512 rows x 4,096 keys: B60 8.2 ms, A770 22.4 ms (`measured-here`). |
| `GGML_OPENCL_FA_DPAS2` | on (Xe2 only) | `0`: prompt attention keeps 0008's kernel. | 0038 | — |
| `GGML_OPENCL_FA_DPAS2_MCLS` | on | `0`: no mask classes (skipping all-zero and all -inf blocks). | 0038 | — |
| `GGML_OPENCL_FA_DPAS_F16KV` | on | `0`: quantized K/V stay in the quantized DPAS kernels, not staged to f16. | 0037 | Unpacking costs 38 % more instructions a tile (527 of 1,893, B60 ISA, `code`). |
| `GGML_OPENCL_FA_DPAS_Q` | on | `0`: quantized prompts use `flash_attn_f32_q8_0.cl` or host dequantization. Also turns off F16KV. Read at load. | 0015 | — |
| `GGML_OPENCL_FA_GQA` | on (Xe2 only) | `0`: decode and verify rows use `flash_attn_f32_f16_q1_split_intel`. | 0016 | — |
| `GGML_OPENCL_FA_INTEL_SPLIT` | on (Intel) | `0`: decode attention keeps the basic q1 kernel. | 0007 | Coder 47.8 / 47.3 / 43.5 t/s with it (`measured-here`). |
| `GGML_OPENCL_FA_ROW_BLOCKS` | on (Intel, 9-64 rows) | `0`: one attention call, not blocks of 8 rows. | 0028 | Two lanes' verifies at 4k spent 4.3 ms an attention call without it (`measured-here`). |
| `GGML_OPENCL_FA_SG8_QG` | on (sub-group 8) | `0`: Q stays in local memory, 8 sub-groups. | 0039 | — |
| `GGML_OPENCL_FA_SG8_VBLK` | on (sub-group 8, f16 V) | `0`: the old V staging. | 0048 | V's transposing stores ~12 ms of 70 on the A770 (`measured-here`). |
| `GGML_OPENCL_FUSE_NGPT` | on | `0`: Dory's nGPT residual update (`RMS_NORM SCALE SUB MUL ADD RMS_NORM SCALE`) runs as its separate kernels, not as one. | 0114 | — |
| `LLAMA_DORY_FOLD` | `2` | Read at load. `0`: Dory's graph as the upstream pull request builds it (scale chains in the forward); `1`: the scale vectors folded at load only (the same values on the CPU); `2`: also no second norm of a residual that is already normalised. | 0113 | CPU, 2 loops: KL against the unchanged graph 0 at `1`, 0.0080 at `2`, against 0.0090 for a one-ulp control (`measured-here`). |
| `GGML_OPENCL_FUSE_0049` | 7 | Mask: 1 rms_norm + scale, 2 ssm_conv + silu, 4 sigmoid + mul; 0 off. | 0049 | Flash-Next verify graph 12,346-12,407 -> 11,666-11,678 us; decode 32.0 -> 32.2 t/s (`measured-here`). |
| `GGML_OPENCL_FUSE_0050` | 3 | Mask: bit 1 GDN snapshots written into the cache, bit 2 the gating fold (0051). `0` keeps the copy. | 0050 | Decode +5.1-5.3 % dense agent, +1.8-2.0 % coder, +1.2-1.9 % Flash-Next (`measured-here`). |
| `GGML_OPENCL_FUSE_CPY_RUN` | on | `0`: runs of narrow strided f32 copies that share their layouts (the recurrent-state rollback snapshots) are not executed as one launch. | 0065 | `code`: 0065:39-41. |
| `GGML_OPENCL_FUSE_QK_NORM_ROPE` | off | `1`: the q/k rms_norm + 1-D weight and its interleaved M-RoPE in one kernel (3 nodes, 2 launches fewer a side). | 0074 | **Window 42 (`measured-here`): fused-on 45 of 227 fail on the A770, the B60 faults, served −5 % coder / −7 % agent. Window 43: the positions' offset was stepped in elements, not bytes — fixed (`code`); the fused-on suite and the A/B are owed, keep off until then.** Window 45 (`measured-here`): after the positions-offset fix, fused-on 227/227 on both cards; served no decode gain (coder about -1.7 %, agent equal), so it stays off. |
| `GGML_OPENCL_FUSE_SCALE_ACT` | on | `0`: SCALE + SILU / SIGMOID not fused. | 0022 | Fewer launches, text identical, no decode change above the spread (`measured-here`). |
| `GGML_OPENCL_FUSE_TOPK_MOE` | on | `0`: the MoE routing chain not fused into one kernel. | 0022 | TOPK_MOE 416/416 in test-backend-ops (`measured-here`). |
| `GGML_OPENCL_GDN_INTEL` | on (Intel) | `0`: keeps `gated_delta_net.cl`. `Rtg,Rpp,NSG,TC` overrides the shape. | 0003 | 512 tokens, harness: B60 875 against 5,692, A770 451 against 12,042 (`measured-here`). |
| `GGML_OPENCL_KQ_2D` | on (DPAS + 2D block, not sub-group 8) | `0`: keeps `mul_mm_kq_f16.cl`. | 0011 | — |
| `GGML_OPENCL_KQ_2D_I8` | on | `0`: Q4_K 2D GEMM keeps the fp16 kernel. | 0013 | 1,030 / 931 against 973 / 884 (README table, columns as there); KL +0.0005 nats (`measured-here`). |
| `GGML_OPENCL_KQ_DEDUP` | on | `0`: every activation is converted again. | 0001 | `=0` alone fixed a stale-cache defect that 0027 corrected (`measured-here`). |
| `GGML_OPENCL_KQ_FEW` | on (DPAS) | `0`: keeps the q8_1 matvec and the GEMM for few columns. | 0009 | Coder 3-token step 104 against 96 t/s (`measured-here`). |
| `GGML_OPENCL_FEWQ` | on (DPAS) | `0`: Q4_0, Q8_0, IQ4_XS and IQ4_NL at 2-16 columns keep the old paths (per-column matvec, tile GEMM), which then report `reason=no-few-col`. | 0115 | Before (B60, 4096 x 14336, 8 columns): Q8_0 972, Q4_0 415, IQ4_XS 974 us against Q4_K's 92 (`measured-here`); after, first card window 167/168 (`measured-here`, 8 columns, 4096 x 14336): B60 Q8_0 153, Q4_0 83, IQ4_XS 153 us; A770 Q8_0 197, IQ4_XS 195 (A770 Q4_0 at 8 columns 537 -> 117); the tuned build (windows 169/170) leaves no width slower on either card. |
| `GGML_OPENCL_FEWQ_MIN` / `_MAX` | per card and type: B60 Q4_0 2-15, Q8_0 2-16, IQ4 3-16; A770 Q4_0 and IQ4 5-16, Q8_0 3-16 | The least / most columns the int8 few-column product takes, for all four types. | 0115 | Windows from the card's off/on table, 4096 x 14336 (`measured-here`, window 167/168). |
| `GGML_OPENCL_FEWQ_MIN_KB` | 6144 | Q8_0, and Q4_0 from 5 columns, decline below this many KiB of weight times the graph's products sharing the prep, and when K has fewer 256-chunks than NK; `0` turns both rules off. | 0115 | Coder verify 24.6 -> 25.6 ms with the kernel on its 1 MiB shared experts (`measured-here`). |
| `GGML_OPENCL_FEWQ_R` / `_R2` / `_NK` | 1 / 1 / 4 Xe2, 8 Xe-HPG | Row sets a sub-group (both builds / the 16-token build); sub-groups splitting K. | 0115 | — |
| `GGML_OPENCL_FEWQ_OPTS` | unset | Defines for its build: `-DFEWQ_RED` (red case: every eighth block of K left out), `-DFEWQ_ONE_TERM` (one int8 activation term), `-DFEWQ_IQ4_MUX` (select-tree IQ4 decode); logs the build and each type's first product. | 0115 | — |
| `GGML_OPENCL_FEWQ_LOG` | off | `1`: logs each type's first int8 few-column product (the proof the path ran); `2`: each shape, its weight's name and the path it took, once, at warn level. | 0115 | — |
| `GGML_OPENCL_FEWQ_TRACE` | unset | `<file>`: the backend appends the level-2 lines to that file, whatever the server's log level. | 0115 | arcint showed no info line of ggml's in a served run (`measured-here`). |
| `GGML_OPENCL_KQ_MV_NCOLS` | 4 | `5`..`8`: the IQ types' and Q4_0's q8_1 matvec built up to that many columns, a Q8_0 one added, and these types at 2 columns up to it routed there instead of the int8 few-column product (Strata's multi-column MMVQ, an arm); Q3_K too (0116), instead of its fp16 few-column product. | 0115, 0116 | — |
| `GGML_OPENCL_LB_VIEW_RED` | unset | `1`: planar weights (the low-bit types, Q3_K) accept a `MUL_MAT` view that is not a whole slice of its parent, which their kernels address wrongly: the red case of `test_mul_mat_reshape3d`. | 0116 | — |
| `GGML_OPENCL_Q2K_OPTS` | unset | Defines for the builds holding Q2_K kernels (IQ matvec, few-column, tile and 2D GEMMs), each logging `Q2_K kernels (<build>) built with ...`: `-DQ2K_RED` (red case: the scale byte's nibbles swapped), `-DQ2K_BREAK_BUILD` (the Q2_K text does not compile: the red case of the Q2_K-only build fallback). | 0117 | — |
| `GGML_OPENCL_Q3K_OPTS` | unset | Defines for the builds holding Q3_K kernels (IQ matvec, few-column, tile GEMM and 2D GEMM), each logging `Q3_K kernels (<build>) built with ...`: `-DQ3K_RED` (red case: the scales' top two bits dropped), `-DQ3K_ONE_TERM` (the matvec on one int8 activation term, Strata's form), `-DQ3K_BREAK_BUILD` (the Q3_K text does not compile: the red case of the Q3_K-only build fallback). | 0116 | — |
| `GGML_OPENCL_KQ_MM` | on (DPAS) | `0`: keeps ggml's GEMM. | 0001 | — |
| `GGML_OPENCL_KQ_MM_ID2` | on for sub-group 16, off for sub-group 8 | `1` / `0` forces the ID2 MoE GEMM on / off. | 0006 | Sub-group 8: tile kernel 1,740 against ID2 1,702 t/s (`measured-here`). |
| `GGML_OPENCL_KQ_MV` | on | `0`: K-quant short batches use ggml's float kernels. | 0001 | — |
| `GGML_OPENCL_KQ_Q8_1` | on (Intel with integer dot) | `0`: all K-quant x q8_1 kernels off; the experts of a K-quant MoE leave the device. | 0001 | — |
| `GGML_OPENCL_KQ_QUANT_SG` | on | `0`: q8_1 quantization with one work-item a block. | 0004 | 7.4 us on the B60, 10 us on the A770 for the old kernel (`measured-here`). |
| `GGML_OPENCL_KQ_ROUTE_CACHE` | on | `0`: routes every MUL_MAT_ID call. | 0006 | — |
| `GGML_OPENCL_STAGE_INPUTS` | on (needs USM host alloc) | `0`: input writes up to 4 MiB are blocking again, not staged through a 32 MiB ring. | 0047 | Verify input copies 926-949 -> 582-593 us; decode 31.6 -> 32.0 t/s (`measured-here`). 1.4.0's 0078 (the staging bound, `GGML_OPENCL_STAGE_MB`) was dropped in 1.4.1: it cost Flash-Next 2.2 % decode (`contrib/llama.cpp/README.md`). |
| `LLAMA_EXPERT_CACHE_ALIAS` | on | `0`: the slot buffers' sampled alias tripwire off; the bank stream ring's scan is separate and unconditional, each learned order and each relearn included. A finding warns and proceeds. | 0077 | `code`; the load-cost arm is owed on the card. |
| `GGML_OPENCL_TOPK_MOE_LEGACY` | off | `1`: the fused topk-moe dispatch takes the old work-group-per-token kernel (`kernel_topk_moe_softmax_norm_legacy`, 0064's baseline); unset or 0 keeps the default dispatch. | 0064 | `code`: 0064:14-15,38,61. |
| `GGML_SCHED_INPUT_SYNC_EACH` | off | `1`: the scheduler waits for the backend before each input copy, as upstream does. | 0047 | Same measurement as `STAGE_INPUTS`. |
| `LLAMA_EXPERT_CACHE_ASYNC_IDS` | on (needs the async get) | `0`: `step()` reads the expert ids with a wait. | 0022 | — |
| `LLAMA_EXPERT_CACHE_NB` | on (needs the adapt entry points) | `0`: swaps go back to the exchange on the compute queue. | 0042 | Verify input wait 2.6-6.0 -> 0.94-0.95 ms; decode 32.3 -> 33.1 t/s (`measured-here`). |
| `GGML_OPENCL_CPU_MISS_MT` | on (AVX2, FMA, F16C) | `0`: the CPU miss path on ggml-cpu's single-token dot products, as its prototype. | 0056 | ggml-cpu's Q2_0 dot product 661 against 72 us a matrix (`measured-here`). |
| `LLAMA_SLOT_LOAN_EVICTION_GUARD` | on (absent) | 0, off, false or no (any case) turn the loan's eviction guard off; a typo keeps it on. | 0068 | `code`: 0068:3944-3946. |
| `GGML_OPENCL_CPU_MISS_PREFETCH` | 0 | `1`: a next-block prefetch (field 1, two blocks ahead) in the miss rows; `2`: also a synchronous page-touch pass over the missed experts' slices at publish. | 0075 | **Window 42 (`measured-here`)**: level 0 34.12/34.40 t/s with 0 and 10 major faults, level 1 34.28 (spread), level 2 30.12/33.73 with one leg at +479,730 faults — faults ~0, level 1 buys nothing, level 2 costs. Keep off. |
| `GGML_OPENCL_ARGMAX` | on | `0`: `GGML_OP_ARGMAX` stays on the CPU (the A/B arm; the DSpark Markov chain then has a CPU split a step). Unset, the OpenCL backend runs it: one work-group a row, the last maximum on a tie (ggml's CPU rule). | 0240 | The scheduler test puts ARGMAX in the device's split; the served DSpark drafter graph has no ARGMAX on the CPU (`measured-here`, the Arc Pro B60). |
| `GGML_OPENCL_DEPTH_MIX` | on, with the fold (0269) | Inkling 2 Mini's depth mix: the model emits `GGML_OP_DEPTH_MIX` for a batch of more than one row where the shapes allow, the output norm folded in; the OpenCL backend runs it. `0`, `off`, `false`, `no` turn it off (the chain); `nofold` keeps the op and leaves the norms nodes of their own; `1`, `on`, `true`, `yes` are the default. Any letter case, no trimming. Any other text, the empty one included, prints `ggml: GGML_OPENCL_DEPTH_MIX=<text> is not a value of this switch (1, on, true, yes, 0, off, false, no, nofold): the unset value is used (on)` once a process and runs the default. Read through one parse at every site (0275). | 0205, 0206, 0269, 0274-0275 | `measured-here` (0269, the Arc Pro B60 at 200 W): on against off inside the answer-level bar at 2k and 32k; prefill at 32k +21.7 %, a verify step -23 % at depth 0 and -18 % at 32k. The text rule: `code`, the parse cell's 523 checks. |
| `GGML_OPENCL_FUSE_CONV_ADD` | tail (0288) | Read through the Inkling switches' text rule (any letter case, no trimming). `tail`, and unset: `{SSM_CONV, [RESHAPE], ADD}` of a short convolution without dynamic taps on a single stream (Inkling 2 Mini) runs as one launch, the same-shape f32 residual added in the conv kernel's store, together with the SCALE behind the ADD (`x * scale + bias`) and, when the next node adds a same-shape f32 stream to the scale's result, that ADD, bit-exact against the chain by construction. `1`, `on`, `true`, `yes`: item C alone, exactly as card-proven: the residual add in the store, the SCALE and the second ADD their own kernels. `0`, `off`, `false`, `no`: off. Any other text, the empty one included, prints `ggml: GGML_OPENCL_FUSE_CONV_ADD=<text> is not a value of this switch (1, on, true, yes, 0, off, false, no, tail): the unset value is used (tail)` once a process and runs the default. The OpenCL backend reads it once a backend, for every model it loads: only the shapes the rule accepts fuse, and a convolution it refuses runs the chain. One `TAKEN src=opencl op=SSM_CONV_ADD path=fused` line a process when item C's form runs; with the tail one `TAKEN src=opencl op=SSM_CONV_ADD_SCALE path=fused inplace=<..>` / `op=SSM_CONV_ADD_SCALE_ADD` line a placement. A match the rule refuses runs the chain and prints `DOWNGRADE .. op=SSM_CONV_ADD path=chain reason=<rule>` once a reason; a refused tail stage runs the next shorter form after `DOWNGRADE .. op=SSM_CONV_ADD_SCALE path=conv-add reason=<rule>` or `op=SSM_CONV_ADD_SCALE_ADD path=conv-add-scale reason=<rule>`. `GGML_OPENCL_CONV_ADD_OPTS` (none): extra build options for the fused programs, carrying the red cases `-DSSM_CONV_ADD_RED=3`, `-DSSM_CONV_TAIL_RED=1` / `2` and `-DSSM_CONV_TAIL_BREAK=1`. | 0260-0262, 0282, 0283, 0288 | `1`: `measured-here`, the Arc Pro B60 at 200 W: the twin cases green with the switch unset and on, the red case red by its rule; KL against the CPU base the same on and off at 2k and 32k; one served pair inside the spread (no speed claim). `tail` (`measured-here`, the B60 at 200 W, the B70 at 275 W for the twins): the twins bit-equal against the chain on both cards, every red build red; the greedy ids identical unset (then off), `1` and `tail`; a 1,024-row prefill chunk 16.03 ms of device time against item C's 20.39 ms, a verify step 0.282 against 0.528 ms. The default (0288): the KL row in the CHANGELOG's Unreleased entry. |
| `GGML_OPENCL_DYN_CONV` | off | Opt-in, read through the Inkling switches' text rule (any letter case, no trimming). `1`, `on`, `true`, `yes`: each of Inkling 2 Mini's 16 dynamic-tap convolutions a graph (the K and V sites of the full-attention layers) is one `GGML_OP_DYN_CONV` on a layer whose backend declares the op where the rule takes the shapes, run by the OpenCL backend as one launch, bit-exact against the chain by construction. `direct` (0296): every one of the 192 conv sites a graph is one `GGML_OP_DYN_CONV` in the direct layout (the input and the history read where they lie, the taps at the dynamic-tap sites, the layer's residual stream at the 88 post sites that add it), the CONCAT kept only as the conv state store's small source, bit-exact against the chain by construction; a site the direct rule refuses is built as with `1` after `DOWNGRADE src=llama op=DYN_CONV_DIRECT path=concat reason=<missing, type, shape, layout>` once a key, a refused stream leaves the op without it and the chain's ADD after `DOWNGRADE src=llama op=DYN_CONV_DIRECT path=add reason=stream`, and a direct node the OpenCL backend refuses runs the CPU reference after `DOWNGRADE src=opencl op=DYN_CONV_DIRECT path=cpu reason=<switch-off, not-intel, missing, type, shape, layout, stream, n-conv, dst-layout, not-built>` once a key; `GGML_OPENCL_CONV_DIRECT_OPTS` (none) carries its program's red cases `-DCONV_DIRECT_RED=1` / `2` / `3` / `4` and `-DCONV_DIRECT_BREAK=1`, named in one WARN a process. `0`, `off`, `false`, `no`: off; any other text: `ggml: GGML_OPENCL_DYN_CONV=<text> is not a value of this switch (1, on, true, yes, 0, off, false, no, direct): the unset value is used (off)` once a process, off. A site the model keeps on the chain prints `DOWNGRADE src=llama op=DYN_CONV path=chain reason=<layer-backend device=<name>, missing, type, shape, layout>` once a key; a node the OpenCL backend refuses runs the CPU reference after `DOWNGRADE src=opencl op=DYN_CONV path=cpu reason=<switch-off, not-intel, missing, type, shape, layout, n-conv, dst-layout, not-built>` once a key. `GGML_OPENCL_DYN_CONV_OPTS` (none): extra build options for its program, named in one WARN a process, carrying the red cases `-DDYN_CONV_RED=1` / `2` / `3` and `-DDYN_CONV_BREAK=1`. | 0293, 0294, 0295, 0296 | `1`: on the card (the B60, the twins also on the B70; the CHANGELOG's Unreleased section). `direct`: the rule cell, the CPU reference against the CPU chain, the store's small source, the model's site cell and the offline compile for both targets (`measured-here`, the recipe host, no card); card evidence owed. |
| `GGML_OPENCL_LOOP_CONTROL` | `f32` (0269) | Inkling 2 Mini's loop controller as one `GGML_OP_LOOP_CONTROL` on a layer whose backend serves it. `f32` (and `1`, `on`, `true`, `yes`): from 1 row, at most 8 rows on the small pair; `f32-t2`: from 2 rows; `f32-prompt`: more than 8 rows only; `f32-onewg`: from 1 row without the small pair; `bf16`: the bf16-DPAS build, more than 8 rows; `all-layers`: `f32` on every layer whatever its backend (the device-free check); `0`, `off`, `false`, `no`: off (the chain). Any letter case, no trimming. Any other text prints `ggml: GGML_OPENCL_LOOP_CONTROL=<text> is not a value of this switch (1, on, true, yes, 0, off, false, no, f32, f32-t2, f32-prompt, f32-onewg, bf16, all-layers): the unset value is used (f32)` once a process and runs `f32` (before 0275: two lines and the arm off). | 0221, 0226, 0269, 0274-0275 | `measured-here` (0269, the B60 at 200 W): on against off inside the answer-level bar; prefill at 32k +3.9 %, a verify step -13 % at depth 0 and -10 % at 32k; greedy decode at depth 0 -8.7 % (the drafter's acceptance), +7.8 % at 32k. The text rule: `code`, the parse cell. |
| `GGML_OPENCL_FA_PORT` | on (0269) | Inkling 2 Mini's flash-attention port for a prompt batch (more than 8 rows, one stream): the model unfolds the sink into the port's graph inputs and the OpenCL backend runs the port kernel; the model, the graph inputs and the backend read it through one parse. `0`, `off`, `false`, `no` turn it off; `1`, `on`, `true`, `yes` are the default (before 0275 it read `atoi`, so `on` was off). Any letter case, no trimming. Any other text, the empty one included, prints `ggml: GGML_OPENCL_FA_PORT=<text> is not a value of this switch (1, on, true, yes, 0, off, false, no): the unset value is used (on)` once a process and runs the default. | 0194, 0198, 0268, 0269, 0274-0275 | `measured-here` (0269, the B60 at 200 W): the port with its split on against off inside the answer-level bar; prefill at 32k +23.4 %. The text rule: `code`, the parse cell. |
| `GGML_OPENCL_FA_PORT_SPLIT` | on (0269) | The port's key split: a port call's keys split over several work-groups whose partial states are merged. Read by the OpenCL backend only, by the same rule as `GGML_OPENCL_FA_PORT` (its WARN names `GGML_OPENCL_FA_PORT_SPLIT`); `GGML_OPENCL_FA_PORT_SPLIT_FORCE` > 0, a test knob read by `atoi`, turns it on whatever the text. | 0223, 0268, 0269, 0274-0275 | `measured-here` with the port (the row above). The text rule: `code`, the parse cell. |

### Red case

| switch | default | what it does | patch | evidence |
|---|---|---|---|---|
| `GGML_OPENCL_FA_PAGED_NOFIX` | off | `1`: the cross-step prefetch drops its wait on the slot's last reader (0130c's site); counted and said at request end. | 0130q | `code`. |
| `GGML_OPENCL_FA_PAGED_NOCONSUME` | off | `1`: the overlap's copies drop the consumed wait (the slot's last reader); counted. From 0131j it also drops the wait kept across a graph boundary, so its count rises by one or two a graph against earlier windows. | 0130r | `code`. |
| `GGML_OPENCL_FA_PAGED_OVERLAP_NOWAIT` | off | `1`: the attention does not wait for its slot's copy. | 0129l | `code`; not in the request-end switch summary (release review). |
| `GGML_OPENCL_FA_PAGED_VERIFY_SELFTEST` | off | `3` / `4`: writes one byte into a slot between the verify's hash and the reader, so VERIFY=3 / 4 must report a change. | 0130g, 0131d | VERIFY=4 reported 12 mismatches for 12 self-test writes (window 301, `measured-here`). |
| `GGML_OPENCL_FA_PAGED_DELAY`, `_DELAY_AT` | off | `<n>`: a busy-wait of n iterations in the paged FA's reads (`_DELAY_AT=splits`: inside the split kernels), to widen a race window. | 0130h, 0130w | `code`. |
| `GGML_OPENCL_FA_DECODE_V2_BROKEN`, `GGML_OPENCL_FA_DECODE_PRE_BROKEN`, `GGML_OPENCL_FA_GQA_NOPRIV_BROKEN` | off | The red forms of the three kernel variants below. | 0130b, 0130f, 0130k | `code`. |
| `GGML_OPENCL_BANK_STREAM_RED` | off | Each ring slot is filled from the next bank tensor. | 0032 | The run aborts at the next synchronisation (`measured-here`). |
| `GGML_OPENCL_CONV3D_RED` | off | The conv_3d kernel ignores its weights and every output is 0, the gross red. | 0059 | `code`: 0059:184-185,355-357. |
| `GGML_OPENCL_F16_XMX_RED` | off | The XMX F16 GEMM runs with K shortened by 16, which also shifts its row stride: every row misread, a gross red (`code`). | 0022 | — |
| `GGML_OPENCL_F32W_F16_RED` | off | The f16 copies of F32 weights have the last 16 of K negated in every row; logged at the first copy. | 0110 | — |
| `GGML_OPENCL_Q8_XMX_RED` | off | The XMX q8_0 GEMM zeroes the last 16 weights of every row (those K terms left out). | 0058 | 1024² image gate cos worst 0.999926 -> 0.987219, PSNR 42.59 -> 19.56 dB; 52 of 151 Q8_0 op cases fail (`measured-here`). |
| `GGML_OPENCL_FUSE_0049_RED` | off | The folded rms_norm scale is dropped. | 0049 | — |
| `GGML_OPENCL_FUSE_NGPT_RED` | off | The fused nGPT update reads alpha as 1 (the update becomes `norm(norm(x))`); logged at start. | 0114 | — |
| `GGML_OPENCL_FUSE_0050_RED` | off | Every GDN snapshot slot is written over slot 0. | 0050 | Changed the Flash-Next texts (`measured-here`). |
| `GGML_OPENCL_FUSE_0051_RED` | off | The gating fold reads A in place of dt. | 0051 | Changed all three Flash-Next texts and lost the needle (`measured-here`). |
| `GGML_OPENCL_LEAKY_RELU_RED` | off | The leaky-ReLU's slope is negated. | 0060 | `code`: 0060:96-99. |
| `GGML_OPENCL_STAGE_RED` | off | The staging ring's bytes are not copied, so stale bytes reach the card. | 0047 | The capital answered "!!!!!!!!", the needle empty (`measured-here`). |
| `LLAMA_EXPERT_CACHE_MUTATE` | 0 | `1` corrupts one landed slot; `2` leaves out the last changed row of a table write. | 0021 (`2` from 0046) | `1`: the swap check reports 1 of 6 (`measured-here`). |
| `GGML_OPENCL_CPU_MISS_RED` | off | The CPU's rows left zero. | 0056 | KL 0.3700 -> 0.4364, top-1 84.4 -> 81.9 % (`measured-here`). |
| `GGML_OPENCL_CPU_MISS_SPLIT_RED` | off | The slow path reads an IQ4_NL bank's split scales and quants as GGUF blocks (the defect fixed in 0.8.0). | 0056 | IQ3_XXS: a fault at the first request (`measured-here`). |
| `MTMD_TTS_WAV_PAD` | off | Forces Qwen3-TTS's `GEN_WAV` graph and its input back to the padded 72-frame `wav_tfm_swa` window, the pre-patch behaviour. | 0062 | On the patch binary all 8 sentences are identical to the production padded arm (0.7285), where the default differs at <=191/32768 (0.8006) (`measured-here`). |
| `LLAMA_SLOT_LOAN_MUTATE` | 0 | A value-coded red mutation of the loan: `1` a tensor of the last lent layer left uncopied, `2` the lend's last table row dropped, `3` the lent sizing skipped (the lend branch's dst tensor, about 0.64 GiB a chunk, measured in the resident chunk), `4` the return's re-reserve skipped, `5` a lent layer's bank row off by one (the KL gate's red). | 0068 | `code`: 0068:968-971,1299-1302. |
| `LLAMA_DORY_RED_REUSE` | off | `1`: the loop count is left out of the graph-reuse key, so a graph built for one count is reused at another: a request is then served at a wrong count with no error. The red case of the per-count graph. Test only; never set it on a unit. | 0118 | `measured-here`, CPU: 6 of 9 probes fail with it. |
| `LLAMA_DORY_RESERVE_DEFAULT` | off | `1`: the compute buffers are reserved at the file's count instead of the maximum, so a request at more loops than the first one grows the buffer. Breaks the no-growth property of the reserve (the test of it), not the output. Test only; never set it on a unit. | 0118 | `code`: the `graph_reserve` hunk of 0118. |
| `GGML_OPENCL_ARGMAX_RED` | off | `1`: the lowest index on a tie; `2`: the lower lane wins a tie in the reduction (red builds of the ARGMAX kernel, wrong on ties by design: the tie cases fail); `4`: the op claimed without its kernel (the refusal's red, `test-opencl-argmax-sched refuse`). | 0240, 0242 | Each fails its test (`measured-here`, the recipe host and the Arc Pro B60). |
| `GGML_OPENCL_ARGMAX_FAIL` / `GGML_OPENCL_TOPK_ORDERED_FAIL` | off | `1`: the ARGMAX / ordered TOP_K program counts as not built (one DOWNGRADE line each): `supports_op` refuses the op and the compute path does not assert. | 0242 | `test-opencl-argmax-sched refuse` (the Arc Pro B60). |
| `LLAMA_DSPARK_PROBE_RED` | off | `1`: the DSpark shortlist probe's red, the pick over the K candidates instead of the full chain's: every position reads "inside". Never in a real probe run. | 0243 | `test-dspark-shortlist`: only its `probe` case fails (`measured-here`, the CPU backend). |
| `DSPARK_SHORTLIST_RED` | off | `1`: the shortlist test's red: the candidates in descending id order, the argmax position taken as is (a tie goes to the lower id). | 0241 | `test-dspark-shortlist`: `tie` and `cut` fail. |

### Diagnostic

| switch | default | what it does | patch | evidence |
|---|---|---|---|---|
| `GGML_OPENCL_FA_PAGED_VERIFY` | off | `1`..`4`: hashes of the KV window's copied pages, before the reads (1-3) and after them; 4 without a host wait, collected at request end. | 0129s-0129t, 0130d, 0131c-0131d | VERIFY=4's "read vs re-hash" counter is high on every arm and not explained (window 301). |
| `GGML_OPENCL_FA_PAGED_TIMELINE` | off | `1`: device timestamps of the request's first split-decode graph from the commands' own events. | 0130p-0131c | Records no copy stamps yet (window 301, `measured-here`). |
| `GGML_OPENCL_FA_PAGED_SYNC` | off | `1`: a `clFinish` after each layer's page copies (a race-against-layout arm). | 0129f | Price about 0 at 65k and 261k (`measured-here`). |
| `GGML_OPENCL_FA_PAGED_DEBUG`, `GGML_OPENCL_FA_PAGED_DUMP`, `GGML_OPENCL_FA_DEBUG` | off | Log the paged commands, a paged launch's arguments, and each FA call's route, rows and tiles (test-backend-ops shows the last; the server's log does not). | 0123zz, 0124, 0129* | — |
| `GGML_OPENCL_FA_DECODE_V2`, `GGML_OPENCL_FA_DECODE_PRE`, `GGML_OPENCL_FA_GQA_NOPRIV` | off | Variants of the GQA decode kernel tried for the streamed decode: a double-buffered V stage, a V register prefetch, no private memory. Set, they replace the production GQA decode kernel for every model (NOPRIV without the work-group and local-memory check). Measured negatives, kept for the KV window's development. | 0130b, 0130f, 0130k-0130o | +8.0 %, +17.7 %, neutral to +1.5 % ms a step (windows 293b, 295, 297, `measured-here`). |
| `GGML_OPENCL_FUSIONATOR_TRACE` | off | A path: the OpenCL backend of a process writes a `fusionator-trace v1` file — one header with the device and two probe rows, then one record per executed graph node of a served request, with the node's name, its outputs, its inputs by tensor id and its split, its kernel name and queue time from the launch's own event, and the run's facts (prompt tokens, ubatch count and largest ubatch, draft width, the graph's node count). A node whose device stamps could not be read is written `not-measured` with one WARN, never left out; an unattributed command lands in one `unattributed` row per graph. A second device on another card is refused with one WARN and is not traced. The end of a traced graph waits for that graph's own events: the wait is the trace's completion point, added with the knob and run only then, because `graph_compute` on this backend has no completion point of its own (launches are async and the host does not wait for them), so a traced request pays that host wait and an untraced one does not. Unset: nothing is read, measured, set or written, the queue is created with the properties it had, and the run's facts are not asked for. | 0276-0279 | `code` (`ggml/src/ggml-ftrace.cpp` for the file, `ggml/src/ggml-opencl/ggml-opencl.cpp` for the hooks); the device's own figures are the card rows (on the B60: every launch named, the probe 445.1 GB/s and 2.28 us, the traces valid). |
| `GGML_FTRACE_FORCE_MEASURE` | off | Set: the trace is written even when arcint's settings say the trace is off, so a measurement can be taken on a machine whose defaults disable it. It changes no rule of what is recorded. | 0277, 0278 | `code` (`ggml/src/ggml-ftrace.cpp:ggml_ftrace_enabled`) |
| `GGML_SCHED_TIMING` | off | Logs the host's time per graph in input copies and split computes, every 50 graphs. | 0047 | Used for the 0047 numbers (`measured-here`). |
| `LLAMA_DECODE_TIMING` | off | Logs where a decode call spends its time. | 0022 | — |
| `LLAMA_KV_RESERVE_LOG` | off (set at all = on) | Logs a prompt cut into smaller ubatches by the KV reserve. | 0052 | — |
| `LLAMA_EXPERT_ROUTE_TRACE` | unset: off | <file>: the routing trace (campaign expert-foresight), one host read a graph and one write a record; unset costs one getenv and no read-back. | 0069 | `code`: 0069:24-28,263. |
| `LLAMA_SLOT_LOAN_VERIFY` | bank | The loan's refill verify: bank the bank reference, 0/off off, file the file reference. | 0068 | `code`: 0068:1410,4423-4436. |
| `LLAMA_SLOT_LOAN_VERIFY_LOAD` | on | 0 skips the load-time verify of the refill copies, a load-time timing arm; the campaign's gate arms leave it on. | 0068 | `code`: 0068:2087-2092. |

## arcint

`--think-budget N` (request `think_budget` on chat and completions; 0, the default, is off): at most N reasoning tokens in a turn's first think block; at N the closer is forced and the model answers, reported as `loop_guard.think_closes` and a `think_budget` span. The tighter of it and `--think-ctx-reserve` counts. It exists because a long reasoning that does not repeat is what the loop guard cannot see: a 20-minute block of about 41,500 tokens with a repeat share of 0.185 against the guard's 0.8 (`measured-here`).

arcint's flags are on the command line (`arcint --help`, `llm.txt`). It
reads three environment switches: two for the TTS unit (since 1.2.0) and
the MTP trace (since 1.3.0); the 38 it
read before 0.8.0 belonged to the retired OpenVINO engine
(`src/exec/backend_ov.cpp`) and are listed in this file at the tag
`openvino-history` (`git show openvino-history:docs/switches.md`).

| switch | class | default | what it does | evidence |
|---|---|---|---|---|
| `ARCINT_TTS_PROFILES` | operational | unset | The enrolled voices' profile directory when `--tts-profiles` is not given (the flag wins); `tools/tts_enrol.py` reads it too. | `code`: `src/config.cpp` |
| `ARCINT_TTS_GEN_FORCE_GPU` | red case | unset | `1` (exactly) builds the audio-generation mmproj on the card even under `--tts-gen-device cpu`, so the boot's placement check must refuse; any other value is ignored. | `measured-here`: red refuses naming the card backend, green boots with `CLIP using CPU backend` only (milestone §9.5, `tools/tts_placement_check.sh`) |
| `ARCINT_MTP_TRACE` | diagnostic | unset (off) | <file>: one line a verify round (format `mtp2`), the input of `tools/mtp_width_replay.py`; on, every draft step's head probabilities are computed even at min-p 0 and the trace's `p=` list is the policy's input. | `code`: `src/exec/mtp_trace.h:77,111` |
| `ARCINT_RAW_TRACE` | diagnostic | unset (off) | <file>: one JSON line a chat or Responses turn (format `raw1`: route, stream, token mode, finish, think start, the generated text before the reasoning split and the tool-call parse, the split's reasoning, the text handed to the tool-call parser, the parsed calls with their arguments, the content that remained, and the message of an exception that ended the turn), each line one `write()` on an `O_APPEND` descriptor, so processes may share a file without splitting lines (`n` counts per process, `request_id` tells them apart); a write that fails or writes nothing turns it off for the process, reported once; the file is created with mode 0600 (it holds generated text and call arguments; an existing file keeps its mode); the writer does not throw, so a trace failure never replaces a turn's answer or the route's error; for telling a malformed call body from a parser defect on served traffic. Off: one getenv a turn, nothing copied or opened. | `code`: `src/api/raw_trace.h` |
| `LLAMA_KV_STREAM_UNSAFE` | operational (experimental opt-in) | unset (off) | `1`: lets `--llama-kv-resident MiB` start the KV window (1.7.0); without it a budget is refused at parse time, the only serving gate. The 24 GB card, `--llama-kv q8_0:q4_0`, flash attention. | `code`: `src/config.cpp`, `src/exec/kv_stream_refusal.h` |

The voice-similarity tool reads `ARCINT_SIM_MODEL`, the speaker model's
safetensors path when `--model` is not given (`tools/tts_voice_sim.py`; a
measuring tool, not a service switch).

## tools

The tools in `tools/` read their own switches; they are not part of the
service.

### Diagnostic

| switch | default | what it does | tool | evidence |
|---|---|---|---|---|
| `BIGALLOC_ONLY` | unset: every preloaded process | <name>: only the program with that short name writes the dump, so a driver that launches the traced process and inherits `LD_PRELOAD` does not write the same dump. | `tools/bigalloc.c:264` | `code` |
| `BIGALLOC_MIN` | 8 MiB | Least bytes recorded per allocation; smaller ones are counted, not dumped (`small=`). | `tools/bigalloc.c:266-267` | `code` |
| `BIGALLOC_STEP` | 256 MiB | Step of the process-wide live peak at which a per-stack snapshot is taken, so the dump says who held the memory at the peak. | `tools/bigalloc.c:268-269` | `code` |
| `BIGALLOC_OUT` | `bigalloc.<pid>.txt` | Path of the allocation dump, rewritten by the background thread and at exit. | `tools/bigalloc.c:271-273` | `code` |
| `BIGALLOC_PERIOD` | 5 (s) | How often the dump is rewritten; 0 keeps 5. | `tools/bigalloc.c:275-276` | `code` |
| `CLDUMP_DIR` | `/tmp/cldump` | The OpenCL dump's directory: the programs, their options, the kernel names and the log, one file set per context. | `tools/cldump.c:99,110,121,220` | `code` |
| `CLDUMP_BINARIES` | off | Set: the compiled programs' binaries are dumped too. | `tools/cldump.c:155` | `code` |
| `CLDUMP_SERIALIZE` | off | Set: a `clFinish` after every `clEnqueueNDRangeKernel`; the log records the state. | `tools/cldump.c:275,279` | `code` |
| `IGADIS_DUMP` | off | Set to anything: the disassembly is written beside the input as <file>.asm. | `tools/igadis.cpp:30` | `code` |

### Red case

| switch | default | what it does | tool | evidence |
|---|---|---|---|---|
| `ARCINT_PROBE_RED_DESYNC` | unset (off) | `1` (exactly) turns the grammar probe's red desync arm on; any other value is off. | `tools/tool_grammar_probe.cpp:127` | `code` |
| `DSPARK_PROBE_READ_RED` | unset (off) | `1`: the kept count one too many; `2`: the inside divergences folded into the prediction; `3`: the membership tripwire not counted; `4`: the validity limits not applied. | `tools/dspark_probe_read.py` | `tests/python/test_dspark_probe_read.py`: each fails cases (14 / 2 / 1 / 4). |
