# inkling2-fa-port — Inkling 2 Mini's prompt attention as one kernel after trellis-serve's `fa::Kern`, reading the served cache in place

**Open.** The port (0193-0199q2), its key split (0223) and its q8_0 K / q4_0 V read (0225) are on `development`
and, since 0269, Inkling 2 Mini's default: prefill at 32k +23.4 % on against off on the Arc Pro B60
uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70), KL inside the bar. Open: the Arc Pro B70, the record's card rows, the reference mechanisms not built here (operator
questions), and the table-free bias (implemented, no card rows, not on `development`).

## Charter

Inkling 2 Mini's attention carries a relative-position bias (one of 1,025 bins a key, a rank-16 product a query
row and head) and a per-query sink. In the 1.8.0 graph a prompt batch ran it through the indexed-bias kernels of
0140-0146: the f32 table written by a MUL_MAT with the sink folded into it, read by bin inside the kernel.
This campaign replaces that, for prompt batches only, with one kernel modelled on the reference engine's
`fa::Kern<128>`: one sub-group a (head, 8-row) tile over 32-key blocks, K and V by 2D block reads straight from the
cache, the bias read as a run of 16 bins, the sink as the initial softmax state. It owns the op's new sources
(0193, 0194), the kernel and its gate (0198), the reads of the served cache types (0199q1/q2 for q8_0, 0225 for
q8_0 K / q4_0 V), the split of a long call's keys over the card's waves (0223), the tests and reds that prove each
(0199, 0199q2, 0223b-0223d, 0225b, 0226b), and the default (0268, 0269).

Decode and verify rows (1 to 8) are not the port's: they stay on the indexed-bias kernels, whose design note is
[inkling2-fa-bias-design](inkling2-fa-bias-design.md); its last item, 0212, is tracked here (Open). The 27B's
verify-row kernel that reuses the port's read forms (0227) is [gqa-small-t-decode](gqa-small-t-decode.md).

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| trellis-serve `8f8e2fcc`, `xpu/csrc/inkling2_ops.sycl:513-654` (`fa::Kern<128>`), launch `:656-671`; caller `xpu/exl3xpu/inkling2/sgl_model.py:404-430` | a work-group of G heads x QTW 8-row tiles of one KV head; 32-key blocks; K/V f16 by `lsc_load_2d` (`:567`, `:633`); the bias a bf16 table `[rows, heads, E]` gathered a key (`:576-597`); the sink as the initial `(m, l)` (`:549-550`); a tile's key range `[lo, hi)` from scalar positions (`:551-556`); no key split | the port (0198): the same tile, block and online softmax, the sink as the initial state, the table f32 read as one block read and a shuffle a 16-key group; positions as arrays with a per-block skip test (a ring cache has a seam, a cache has empty cells); the record and the vendored kernel: `contrib/refkernels/trellis-fa/README.md` (on `development`) | `code` |
| the same, `attn_triton.py:658-668`; `sgl_model.py:411-425` | the caller casts K/V to f16 every call: a ring slice for the windowed layers, `gather_f16` from the fp8 page pool for the global ones | 0199q1/q2 and 0225 read q8_0 and q4_0 in place, nothing staged (Open) | `code` |
| the same, `inkling2_ops.sycl:345-440`, `attn_triton.py:456-472`, `sgl_model.py:40` | decode rows: keys split (`INKLING2_NSPLIT`, default 64), merged on the host by log-sum-exp; the bias computed in the kernel from its factors, `rrel[16] . proj[:, dist]` (`:435`) | 0223's merge for prompt calls; the factored bias is F2 (Open) | `code` |
| the vLLM XPU Inkling port `6b71b909`, `inkling_xpu/prefix_attention.py:8-45`, `vllm_model.py:72`, `:143-166`; on in `scripts/serve-coding-agent.sh:14` | a global prompt call's keys older than the bias extent (no bias) in 8,192-key blocks, cast to f16, through a plain SDPA kernel; the near band through `fa::Kern` with its table; merged by log-sum-exp. Off by default (`INKLING2_ONEDNN_PREFIX_BLOCK=0`) | F1 (Decisions, Open) | `code` |
| the same, `patches/llama-sycl-inkling-esimd-prefill.patch:187-211` | its llama.cpp SYCL form of `fa::Kern`: a Q8_0 cache unpacked into f16 temporaries, calls up to 16,384 keys | the in-place read | `code` |
| TensorFold `e47dc7ae8`, `zig/kernels/xpu/inkling2/ink2.cl:1341-1365` (`ink2_attn_b`), `:1595` / `:1659` (`ink2_attn_split` / `_merge`) | prompt rows one (head, row) a work-group, keys from `pos - window + 1`, the bias a 16-term dot of the factors a key, an f16 cache; decode rows past 256 keys a split and a merge | the factored bias (F2) | `code` |
| llama.cpp, the pin `3e4dfa8`: CUDA `fattn-common.cuh:1192-1218` (`parallel_blocks`), combine `:924-975`; OpenCL `kernels/flash_attn_f16.cl:117-141`, `:226-228` | CUDA: raise the splits while the last wave fills better, stop at 95 %, every call; OpenCL: K/V tiles staged in local memory, one sink a head applied after the loop, no relative bias | 0223 is CUDA's rule on the port's wave (after 0045), with a 128-block floor and windowed calls unsplit (Open) | `code` |
| Infernix `b741710c`, `src/ops/softmax_attention/common/causal_partition.h:11-57`; `sliding_window/launch.cu:57-59` | causal attention over the cache splits each row's keys to fill 90 % of the SMs, the boundaries independent of masking; windowed attention splits for 1-16 query rows only | as above | `code` |
| Strata `5f0ae5b5`, `src/kernels/cuda/qsa_prompt_attn.cu:76-95`, `:2379-2423` | int8 K codes to f16 exactly as `1024 + (c + 128) - 1152`; a K8V4 mode that dequantizes the q4_0 V to f16 at the gather into shared memory; keys split for decode only, opt-in (up to 20, one wave) | 0199q1's `1152 + code` is the same identity; 0225's `0x6400 \| n` its q4_0 form, in registers | `code` |
| inferzero `39e8d1a`, `zero/engine.h:1443-1530`; `zero/engine_qwen.h:213` | OpenCL on Xe2: decode and verify rows split their keys to about 512 sub-groups; prompt chunks unsplit | — | `code` |
| ninfer `64d10fbf`, `src/ops/softmax_attention/sliding_window/plan.cpp:8-55`; FreeToken `ba31db2`, `python/freetoken/attention/trtllm.py:62-63` | ninfer splits windowed attention for 1-16 query rows only; FreeToken's attention is flashinfer's, no relative bias | — | `code` |

The reference's own kernel, compiled from its SPIR-V by the same IGC and run on our card as the oracle at 256 GRF
(Arc Pro B60 at 165 W): 533 / 1,457 / 1,909 us at the three op shapes below. At 128 GRF (IGC's default) it spills 2,112 B, which is why
its first timings here were slower (`measured-here`, the record §GRF and §round3).

## Gate

- **The answer-level bar** of `CLAUDE.md`: KL against the CPU base, the port on against off, one card, one window,
  at the served cache type; mean KL at most 0.03 nats worse, top-1 at most 1 point down. Because the port changes
  rounding (P in f16, the scales' placement), the read path also answers paired against the off arm's own logits,
  beside a control that moves every result by one ulp at random: inside that noise.
- **Op level, bounds stated before the run.** The port cases in the model's layout against the CPU: q8_0 and
  q8_0 K / q4_0 V at NMSE 1e-5, the f16 split cases at 1e-4 (0223c), the older f16 cases at 5e-4. The split
  against the unsplit port on the same seeded inputs (`GGML_TEST_FA_PORT_DUMP` and `tools/fa_port_dump_compare.py`)
  at 1e-5: that is the split's red of record. Every red fails its cases by its rule (`GGML_OPENCL_FA_PORT_RED`
  1/2/4, 6/7 for q8_0, 10-13 for the split, 14-16 for q4_0 V, 21-23 for the seams), and the device-free checks
  (`GGML_TEST_FA_PORT_TWINS`, `_DECISIONS`, `_GUARD`, `_SEAM`, `_NEEDLE`) are red first.
- **Speed, per phase.** Prefill is the target: interleaved rounds, a fresh process an arm, the slowest on-run above
  the fastest off-run. Decode must stay level (the port acts on prompt batches only).
- **A default** needs its KL row and a served pair at the unit's flags (0269 has both).

## Current state

Figures are `measured-here` on the Arc Pro B60 unless a row says `code` or `inferred`; the served and KL rows ran
Inkling 2 Mini IQ4_NL with flash attention on and every layer on the card, the op rows name no model.
Rows through 1.8.3 ran at 165 W (B60) / 220 W (B70); 1.8.4's red-23 row and the 0269 and 0275 rows uncapped (the
default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70). Each row names its K/V types and batch.

### The patches

| patch | what | state |
|---|---|---|
| 0193 | the op's new sources: positions (`kpos`, `qpos`), a class a 16-key group, a flag an 8-row group, the per-query sink (src 18), the window (op param 16); `GGML_MAX_SRC` 14 -> 20, `GGML_MAX_OP_PARAMS` 64 -> 80 | 1.8.1. Every ggml tensor is 64 bytes larger, with the port or without; tools built against the tree's headers and RPC peers are rebuilt together |
| 0194 | for a prompt batch (more than 8 rows, causal, the standard window, one KV stream) on a layer whose backend declares the sources: the sink not folded into the table, the cache walk fills positions and classes; the CPU kernel reads both table layouts | 1.8.1 |
| 0198 | the gate as pure functions (`fa_port_gate.h`), one decision for `supports_op` and the launch, the port first in the dispatch, the kernel `flash_attn_port.cl` at 256 GRF, one TAKEN line a process, a DOWNGRADE line a refusal | 1.8.1 |
| 0199 | the port cases from the graph export, twins on today's kernels, the pad case, three device-free checks with reds | 1.8.1 |
| 0199q1, 0199q2 | the q8_0 cache read in place (`-DPORT_KV8`): K by transposed dword reads, the codes to f16 by integer operations, K's scale on the f32 sum, V's in P; its cases and reds | 1.8.1 |
| 0212 | the bias's GQA decode variant falls back to the split kernel's variant when it cannot build (decode rows, not the port) | 1.8.3 |
| 0223, 0223b | the key split of the global calls (`GGML_OPENCL_FA_PORT_SPLIT`) and its cases | 1.8.3 |
| 0223c, 0223d | the f16 split bound 1e-4; the seam check's margins (10x for q8_0, 1.5x for f16) | 1.8.3 |
| 0225, 0225b | q8_0 K with a q4_0 V in place (`-DPORT_V4`), the scale in P `f16(p d 8)` | 1.8.3 |
| 0226b | needle-at-seam cases, reds 21-23, the launch's seams in the split stats | 1.8.3 |
| 0232 | the gate refuses a bias table viewed at an offset not a multiple of 4 (narrows only; the served table is contiguous) | 1.8.4 |
| 0234 | the two FA kernels' comments state that rows past the surface read zeros and are dropped | 1.8.4, comments only |
| 0268, 0269 | the three readers of the port's switch and the split's reader each through one pure function; unset reads on | toward 1.8.5 |
| 0274, 0275 | one text rule for the four Inkling switches (`on` was off for the port under `atoi`) | toward 1.8.5 |

### The kernel against the one it replaced (1.8.1)

The op in us a call, window 1,024, 24 heads on 8, head 128, 1,025 bins, f16 K/V:

| shape | the port | the kernel it replaced | the reference's kernel (oracle) | the port, no-bias probe |
|---|---|---|---|---|
| q512 x kv1536 | 746 | 2,263 | 533 | 392 |
| q2048 x kv2048 | 2,092 | 9,577 | 1,457 | 1,100 |
| q2048 x kv3072 | 2,926 | 12,645 | 1,909 | 1,630 |

The probe (`GGML_OPENCL_FA_PORT_PROBE=nobias`, wrong answers) drops the table read: without it the port's loop is
under the oracle, so the table read is the whole gap to the reference's kernel. At q8_0 K/V the table's share
(full minus probe, Arc Pro B60 at 165 W) is 449 / 1,204 / 1,509 us against 344 / 978 / 1,276 at f16, the latter from
the record's f16 twin run (736 / 2,078 / 2,906 us full; the record §q8-card).

Prefill, pp4096, t/s, the port off / on: at f16 K/V 769.2 / 909.8 (ub 512), 816.0 / 973.9 (ub 1,024), 763.9 / 980.8
(ub 2,048), 749.5 / 975.7 (ub 4,096); at q8_0 K/V, ub 1,024, three interleaved rounds, 817.2 / 945.8 (+15.7 %;
predicted 953). With the depth mix (0204-0207) as well, at q8_0 K/V: 816.6 off, 945.7 the port, 980.5 the mix,
1,171.4 both; the two savings add. Served once at an Inkling unit's flags (262,144 cells, `--llama-swa-window`, q8_0
K/V, ub 1,024): prefill 764.3 t/s without the port and the mix, 874.5 with the port, 1,067.5 with both; decode
35.3-35.4 in every arm; the answer right.

Answers: KL against the CPU base at f16, ub 1,024, 0.001917 -> 0.001965, top p 98.40 -> 98.47 %; at q8_0, 6 chunks,
0.002464 -> 0.002545, top p 98.240 -> 98.273 %. Paired against the off arm's own logits the q8_0 port moves the
answer by 0.002083 ± 0.000089 nats; the one-ulp control by 0.002031 to 0.002161 over four seeds (mean 0.002069, sd
0.000062); a second off run 0.000000. The op suite complete with the switch on (3,190 cases) and off (3,179); the
five q8_0 cases at NMSE 1.93e-6 to 2.17e-6 against 1e-5, the reds failing all five.

### The key split (0223)

At depth 40,960 and ub 1,024 the 8 global calls took 455.7 ms of a 1,290-ms ubatch and the 40 windowed calls 85 ms
(q8_0 K/V). A call is 1,024 work-groups, 5.12 waves of the B60's 200, so its last wave is 12 % full. The rule (pure
functions in `fa_port_gate.h`): the wave is `n_cu / 8 x floor(32 / (G . qtw))` at 256 GRF (200 on the B60, 320 on
the B70); `p` is the fewest splits up to `min(16, blocks / 128)` whose waves are at least 95 % full, else the
fullest; every split walks at least 128 blocks of 32 keys, so nothing under 8,192 keys splits; a windowed call never
splits. Split 0 carries the sink; each split writes 4,160 B of state a (split, head, 8-row tile) to a scratch the
spill guard does not see (38.3 MB at ub 1,024 and `p` 3, logged when it grows); `kernel_flash_attn_port_merge`
joins them. Unset, the unsplit program is byte-identical (the same SPIR-V and ISA hash on both Arc Pro targets).

On the card, 2026-11-26, q8_0 K/V, the unit's settings: at depth 40,960 the slowest on-run 730.4 t/s against the
fastest off-run 715.8 (+2.0 %); at 4,096, where no call splits, equal. Split against unsplit 1.6e-9 to 5.9e-8 on all
22 port cases; the lost-seam red (13) 1.74e-4 to 3.54e-4. KL split on against off at 16,384 tokens (4 chunks)
0.003425 nats, same top 98.572 %, 288 split calls; the capital and the 44k needle right in the served process. The
acceptance task did not discriminate: at its 4,000-token cap both arms thought to the cap and wrote no code.

The f16 split cases failed their first bound, 1e-5, because the unsplit f16 port's own error against the CPU is
3.88e-5; the operator set 1e-4 on that basis (0223c). The CPU-referenced f16 bound then sees a whole lost seam block
only (at 1.76x); the split's red of record is the split-vs-unsplit compare at 1e-5, where the red stands 17x or more
above. A single key lost or doubled at a seam stayed invisible to both (1.7e-7 against 1e-5) until 0226b put a
dominant key either side of every seam and in the call's tail. Its tail-clip red (23) on the card reads a per-row
NMSE of 1.649 at kv 12,288, the CPU model's value, 36 of 36 rows in its band (`measured-here`, Arc Pro B60
uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70), the 1.8.4 evidence; CHANGELOG 1.8.4 files it under the depth mix's red band, which it is not).

### The served cache: q8_0 K with a q4_0 V (0225, 1.8.3)

Before 0225 the gate took f16:f16 and q8_0:q8_0 only, so the served 8:4 cache ran port-off: its 9-64-row bias
batches went to the CPU (`reason=row-blocks`) and the split could not act. 0225 reads a q4_0 block (18 bytes, the
nibbles of value j and j + 16 in byte j) by one transformed byte read for both of its D chunks; the nibbles become
f16 as `0x6400 | n`. Its first scale line, q8_0's `p d 128`, overflowed f16 above a block maximum of 4,094 and gave
NaN rows for a negative scale; the review caught it, and the fix carries `p d 8` with the 8 taken off at the end
(a host model of the expression, `contrib/refkernels/trellis-fa/v4scale.c`, and a large-V case that red 16 must
fail). On the card: the q8_0:q4_0 cases 31 of 31, split against unsplit within 1e-5, the reds caught; KL against
the CPU base, port on minus off at 8:4, -0.0004 nats / -0.13 pt at 2k and +0.00003 / -0.25 pt at 32k; served, the
TAKEN line `port=fa_kern kv=q8_0:q4_0`, the 44k needle right with 288 split calls, the `row-blocks` key gone.

### The default (0268, 0269, 0274, 0275)

Unset, `GGML_OPENCL_FA_PORT` and `GGML_OPENCL_FA_PORT_SPLIT` read on; `0`, `off`, `false`, `no` turn either off
(`docs/switches.md`). The model, the graph inputs and the backend read the port's switch through one function each,
so a graph the model emits is never one the backend refuses by a different default. On the card, uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70), the
unit's flags, K q8_0 / V q4_0, ub 1,024, each switch on against off with the others on: the port with its split
-0.00028 nats / -0.15 pt at 2,048 tokens (6 chunks) and -0.00008 / -0.10 at 32,768 (1 chunk); prefill at 32k
1,048 against 850 t/s (+23.4 %, two alternating pairs, DSpark width 3, greedy); decode per verify step level. With
every switch unset the 2k KL against the registered CPU base is the unit's line, 0.008307 nats / 96.676 %.

### Decisions

- The f16 split bound 1e-4: operator, after the card run (0223c). The seam check's stricter margins: operator (0223d).
- The port and its split are Inkling 2 Mini's code default (0269), the production unit's values (CHANGELOG, toward
  1.8.5).
- A staged f16 window for the global calls' far prefix, over 0223's split states, opt-in (F1): the operator's
  decision; no `development` document records it yet. Not built (Open).

### Open

- **The Arc Pro B70.** No port row. The split's wave there is 320 (`code`); its op perf and the wave are owed.
- **The record of the card rows.** 0226b's other needle rows ran on the B60 in the 1.8.3 evidence window
  (`measured-here`); their figures are not in `development`'s docs, which still call them owed. Owed on a card: 0223's wave and
  floor prices (the record §split, row 2), the 32-row turn at 200k depth, the 261k chunk A/B.
- **0212's device runs** (the decode rows' bias, the forced and unforced `test-backend-ops` suites). What is on
  record (`measured-here`, Arc Pro B60 at 165 W, f16 K/V, `llama-perplexity` over 1,024 scored rows at batch 8,
  2026-11-25): the forced fallback equals the `GGML_OPENCL_FA_GQA_MIN_ROWS=9` route bit for bit (KL 0.000000, same top
  100 %); against the unforced kernel it measures 0.001345 nats and same top 98.431 % (-1.57 pt), the same as that
  existing route. That 98.431 % is the agreement of one arm with the other, not either arm against a reference: the
  record compares the arms only with each other, and the CHANGELOG applies no answer-level bar to it. Owed: the bar
  against the CPU base (each arm's KL and top-1 agreement against it, the fallback's at most 0.03 nats worse and 1
  point lower than the unforced kernel's), which the patch README also names as not on record at the 8:4 target.
- **The table-free bias, F2** (`GGML_OPENCL_FA_PORT_BIAS`, `factored` / `table`, patches 0270-0273): the bias as
  one more DPAS a 16-key group from the tile's 16 factors and the bin-reversed weight, no table MUL_MAT. The prompt kernel of the
  reference reads a table; its decode kernel computes the bias from the factors (`:435`), as TensorFold does. The
  operator approved this direction for the port on 2026-11-24 (the record §round3). Implemented, no card rows, not on
  `development`. Its step 0 is: f16 factors hold the bias on all 48 layers (rms at most 5.5e-4
  nats, max 5.1e-3, against the thresholds 1e-3 / 1.6e-2; bf16 fails every layer; the CPU, 1,024 tokens;
  `contrib/refkernels/trellis-fa/README.md` §bias-factor-stat). Its price is the table's share above, about 1.0 ms
  of a 2.1-ms call at q2048 x kv2048 (`measured-here`), and the table MUL_MAT's 201 MB a layer call (`code`).
- **The reference's half-width table** (bf16 or f16, written once a call by the port from the same factors, the
  record's arm B): the reference's mechanism, not built here; an operator question. It reads half the table's bytes
  (25 MB at 512 rows, 100 MB at 2,048 against 50 / 201 MB in f32; `inferred`).
- **The reference's per-call staged f16 K/V copy**: the reference's mechanism, not built here (the far prefix
  apart, F1 below); an operator question. Priced: a staged copy of one global layer at 262,144 keys is 1,074 MB beside
  a cache that fills the card (`code`, the record §q8); the in-kernel read costs 31.3 ms a 1,024-row ubatch against
  the f16 port at f16 K/V (`measured-here`, Arc Pro B60 at 165 W, pp4096 ub 1,024, q8_0 K/V; the record §q8-card).
  The record names the staged form the fallback if the card refused the kernel.
- **F1, the far prefix staged** (the vLLM port's hybrid prefill): decided, not built. The staging traffic at depth
  32k for a 1,024-row chunk: 33,792 keys x 8 KV heads x (208 B of q8_0 K and q4_0 V read + 512 B of f16 written +
  512 B read again) x 8 global layers = about 2.66 GB, about 6 ms at 445 GB/s, the card's probe in
  [fusionator-trace](fusionator-trace.md) (`inferred`). What it saves, the q8_0 read loop against the f16 loop on the
  far keys at that depth, is not priced from the record's figures.
- **Windowed prompt calls split** (the pin's CUDA, which splits every call): the reference's mechanism, not built here; an operator question.
  Priced at -5 to +3 ms a ubatch: the 40 windowed calls take 85 ms, the fill gain at most 5-9 ms, forty merges
  6-10 ms (`inferred`, the record §split).
- **No floor on the split** (CUDA's form; `GGML_OPENCL_FA_PORT_SPLIT_MINBLK=1` runs it): the reference's
  mechanism, not built as the default; an operator question. At 4k depth the fill gain is about what a split's
  repeated setup and the merge cost (`inferred`); the card row that prices it is owed.
- **The tile's key range from its positions** (`fa::Kern`'s `[lo, hi)`, TensorFold's `pos - window + 1`): the
  reference's mechanism, not built here; an operator question. The port walks every block of the call and tests
  each; what a skipped block costs is not measured, so the bound is not priced. With the window-sized cache,
  Inkling's default since 0269, the windowed layers' cache is sized to the window (`code`, `--llama-swa-window`), so
  the walk there is already short.
- **Inline vISA on the code expansion** (the q8_0 and q4_0 builds' integer work, about 12 % of the executed loop):
  about 9 ms a ubatch (`inferred`, the record §q8-card); not built.
- **The two unexplained q8_0 costs** (the table's part larger than in the f16 build, the rest 2.0-2.3x where the
  ISA says 1.8x): the op case that would settle them is designed in the record, not built.
- **The debug and tuning hooks in production code**: `GGML_OPENCL_FA_PORT_GRF`, `_QHOIST`, `_QF32`, `_SKIP`,
  `_UNIFORM`, `_QTW`, `_RED`, `_PROBE`, `_TRACE`, `_WAVE`, `_SPLIT_MAX`, `_SPLIT_MINBLK` and
  `GGML_OPENCL_FA_BIAS_GQA_FAIL`; none is for serving, and `docs/switches.md` lists none of them (it lists
  `_SPLIT_FORCE`, a test knob, in the split's row).
- **Alignment rules not in the gate** (0232's note): the indices, the sinks, `kpos` / `qpos` and the mask's view
  offset.

### Three lessons

1. **A prediction scaled from the wrong part missed.** The q8_0 op was predicted at 1.27x the f16 port and measured
   1.6-1.8x: the model scaled only what the no-bias probe leaves and held the table's part fixed. The executed loop is
   about 1,180 instructions a key block at f16 and 2,150 at q8_0, which is what the card shows.
2. **A short call reached the port in pieces.** The dispatch cut 9-64-row calls into 8-row blocks before the port's
   branch, so `supports_op` accepted a call the launch then refused (`decode`), and the suite aborted at the eighth
   port case on every earlier card run. One decision function for both sides, the port first in the dispatch, and a
   red that restores the old order fixed it.
3. **A bound below the kernel's floor tests nothing about the change.** 0223b's f16 bound sat under the unsplit
   port's own error; the sharper check compares the split with the unsplit port, and the seam needles were needed
   before a single lost key could fail anything.

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0193`, `0194`, `0198`, `0199`, `0199q1`, `0199q2`, `0212`,
  `0223`-`0223d`, `0225`, `0225b`, `0226b`, `0232`, `0234`, `0268`, `0269`, `0274`, `0275`, each with its section in
  `contrib/llama.cpp/README.md`; the CHANGELOG entries of 1.8.1, 1.8.3, 1.8.4 and the toward-1.8.5 defaults; the
  rows `GGML_OPENCL_FA_PORT` and `GGML_OPENCL_FA_PORT_SPLIT` in `docs/switches.md`; the reference in `THIRD_PARTY.md`.
- The record, the vendored reference kernel, the gate and split tests, the seam model and the bias-factor tool:
  `contrib/refkernels/trellis-fa/` (on `development`).
- In the applied tree: `ggml/src/ggml-opencl/fa_port_gate.h` (the gate, the split rule, the switch functions),
  `kernels/flash_attn_port.cl` (the kernel, its split and merge), `ggml-opencl.cpp` (`ggml_cl_port_decide`,
  `ggml_cl_flash_attn_port`), `src/models/inkling2.cpp`, `src/llama-graph.cpp`, `src/llama-kv-cache.cpp`.
- Tests: the port, split, needle and q4_0 V cases in `test-backend-ops` (`-o FLASH_ATTN_EXT`); arcint's
  `tests/python/test_fa_port_dump_compare.py`, `test_inkling_defaults_sites.py`; the comparer
  `tools/fa_port_dump_compare.py` (on `development`).
- Related: [inkling2-mini-b60](inkling2-mini-b60.md), [inkling2-fa-bias-design](inkling2-fa-bias-design.md),
  [inkling2-fusion-plan](inkling2-fusion-plan.md) (row 4, the bias inside the kernel),
  [gqa-small-t-decode](gqa-small-t-decode.md), [dense-prefill-attention](dense-prefill-attention.md).
