# gqa-small-t-decode — decode and verify attention in one pass over K/V per KV head

**Open.** Started 2026-10-04. On `development`: 0016's shared pass for 4-8 query rows (the route since 0.5.7), three
measured negatives on its staging (0130b, 0130f, 0130k, opt-in), and since 1.8.4 0227, an opt-in arm for the dense
27B hybrid's 4-8 row calls that reads a q8_0 K and a q4_0 V in place (`GGML_OPENCL_FA_DEC27=1`): the attention's own
launch time -57.8 % at 77,297 keys, served greedy decode +16 % at 77k and +49 % at 131k, the KL gate passed (the
Arc Pro B60 at 165 W, `measured-here`); no other card is measured.

## Charter

A decode step with speculative drafts (MTP 5 on the dense 27B hybrid) verifies 6 rows at once. The dense 27B has 16
attention layers, head size 256, 24 query heads on 4 KV heads (GQA 6). The libllama engine's first decode attention
(0007, quantized KV in 0015) gave every (query head, row, key split) its own 16-lane sub-group, so the 6 query heads
of a KV head and every verify row read the same K/V again: one row's pass is ~285 MB an attention layer at 131k keys
(q8_0), far beyond the cache.

The lever: one pass over K/V per KV head and split, covering all of that head's query heads and all verify rows; then
a pass that reads the quantized cache at the rate the card can read. This campaign owns the decode / verify
attention of the dense 27B at 1-8 rows on Intel Xe2; the prompt attention at depth is
[dense-prefill-attention](dense-prefill-attention.md), Inkling 2 Mini's attention is
[inkling2-fa-port](inkling2-fa-port.md).

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| NInfer (`64d10fbf`) `src/ops/softmax_attention/kernels/causal/bf16/template_launch.cuh:49-50`, `bf16/schedule.cuh:8-27`, `bf16/grouped_mma.cuh:75-95`, `merge.cuh:42` (read 2026-10-04 at an earlier layout as `small_t_bf16.cuh` / `small_t.cu:99`) | one CTA per (KV head, query-row tile, split); a row is a (query head, token) pair, so the tile holds the KV head's GQA group for all verify tokens; tensor-core MMA for QKᵀ and P V at decode; the split states merged by log-sum-exp | built as 0016 (the shared pass, both products on XMX, V staged in local memory) | `code` |
| NInfer (`64d10fbf`) `kernels/causal/k8v4/grouped_mma.cuh:241-290`, `:424-453`; `k8v4/schedule.cuh:8-17`; `dense/causal_cache/k8v4/plan.h:12` (token tile 8) | the same grouping over an 8-bit K / 4-bit V cache: the raw codes of the next 32 or 64-key tile copied into shared memory by asynchronous copies while this tile's P V runs; loader warps widen V to f16 in shared memory while the row warps run QKᵀ and the softmax; QKᵀ on FP8 MMA (Q rotated and quantized to FP8), P V on f16 MMA | not built: 0227 reads the cache in place without local memory (Open) | `code` |
| llama.cpp, the pin (`3e4dfa8`): CUDA `fattn.cu:648-656`, `fattn-vec.cuh:96-101`, `fattn-common.cuh:304` (`vec_dot_fattn_vec_KQ_q8_0`), `:409` (`dequantize_V_q4_0`), `:1031-1056`, `:1136-1139`, `:924` | the vector kernel reads a q8_0 K and a q4_0 V in place, at up to 2 query columns (Ada and later; 1 on Turing); above that the cache is converted to f16 into a scratch buffer before the MMA kernel; the key splits sized from the occupancy, merged by `flash_attn_combine_results` | 0227 takes the in-place read to 4-8 rows; 0045/0097's split and merge are this shape | `code` |
| inferzero (`39e8d1a`) `zero/kernels/ops_attn.cl:743-751` (`attn_split`), `:213-217`, `:236-237`, `:832-840` (`attn_decode`), `:1074` (`attn_combine`) | flash-decoding for a few rows: one work-group per (split, KV head) covers every row and head slice, each K/V tile copied once into local memory; int8 throughout (DP4a QKᵀ, P quantized to 8 bits a tile against an int8 V); an optional double buffer; single-row decode shares the KV head's reads through L1 | the shared pass is 0016's; the int8 P V is not built (Open) | `code`; its "1.5x" for the double buffer at head 512 `paper` |
| Strata (`5f0ae5b5`) `sycl/src/kernels/cuda/qsa_decode_attn.dp.cpp:186`, `:305`, `:326`; `sycl/src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp:1-16` | the Intel port's decode attention is sparse (QSA, over selected cells): scores in local memory, three barriers a chunk, cells read straight from global, no staged tile, no double buffer | a different mechanism (dense GQA here); read for how its Intel loop issues loads | `code` |
| FreeToken (`ba31db2`) `python/freetoken/attention/fa.py:169-170`, `:194-195` | paged decode handed to FlashAttention's `flash_attn_with_kvcache` with `num_splits` and `pack_gqa` | no mainloop of its own to follow | `code` |

NInfer's measured effect: 54.8 t/s decode with 260,096-token prompts on the dense 27B, RTX 5090 (its model card,
`paper`).

## Gate

- **Correctness, the op:** FLASH_ATTN_EXT on the card in the model's layout (q8_0 K / q4_0 V and f16, GQA 6 and 8,
  4-8 rows, the served depths), against the CPU at the bound stated before the run (0227: 1e-5 below 16,384 keys,
  2e-5 from there); each red build fails the cases it targets.
- **Answers:** the answer-level bar of `CLAUDE.md` against the arm off: mean KL at most 0.03 nats worse, top-1 at most
  1 point lower, against the CPU base, with decode-shaped forwards (`-b 6 -ub 6`) so that every forward is a 6-row
  call; the answers right on the served route.
- **Speed, per phase:** the attention's own launch time at 77k and 131k keys; served decode at the depths the
  agent's turns sit at (median ~77k tokens) improves; depth 0 and prefill within the run-to-run spread.
- **0016's own bar** (set 2026-10-04): a 6-row call at 131k at most 2x a 1-row call; a 1-row call no slower than
  0015's.

## Current state

The 2026-10-04 and 2026-11-16 rows: the Arc Pro B60, cap not recorded. The 0227 card rows (2026-11-27/28): the Arc Pro
B60 at 165 W. The 1.8.4 release row: uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro
B70). Every row is the dense 27B hybrid's geometry (head 256, 24 query heads on 4); no other card is measured.

### 0016: the shared pass (route since 0.5.7, `development`)

`flash_attn_gqa_dpas`: one work-group per (KV head, split); a row of the 8-row DPAS tile is (query head m mod G,
token m div G); two sub-groups a tile, each owning 128 of the 256 output columns; QKᵀ and P V on XMX; per 32 keys V
staged in local memory as f16 (key fastest) behind two barriers; K read straight from the cache when f16, staged and
converted once a work-group when quantized; the split states joined by the existing merge kernel. Routed from 4 rows
(`GGML_OPENCL_FA_GQA_MIN_ROWS`, default 4); 1-3 rows stay on 0015's split kernel, which is faster there
(`measured-here`).

NInfer's form was built first (no local memory, no barriers, K and V read by every sub-group): 8.86 ms for 6 rows at
131k against 0015's 10.3; the per-lane V gathers and repeated K reads shared nothing. An older failed form (a KV
head's query heads in one work-group, 16-key tiles, a barrier every 16 keys, no XMX) measured slower; 0016 differs in
the XMX products, 32-key tiles and staging only V and a quantized K (`llama-engine-kernel-gap.md` lever 2).

`measured-here`, one attention layer, f16 K/V, test-backend-ops perf:

| keys | 1 row (0015) | 6 rows (0015) | 6 rows (0016) |
|---|---|---|---|
| 8,192 | 0.17 ms | 0.67 ms | - |
| 32,768 | 0.63 ms | 2.75 ms | - |
| 131,072 | 1.91 ms | 10.3 ms | 4.83 ms |

Other forms at 131k, 6 rows: K staged for f16 5.27 ms; one side 10.6; four sides 6.96; BK 16 4.91; BK 64 9.67. At q8_0
(llama-bench, 32k): a 6-row forward 47.7 -> 52.6 t/s with K staged, 30.7 with K read directly by every sub-group; a
3-row forward 29.2 -> 27.7, hence the 4-row route.

Served (131,072-token context, q8_0 KV, MTP 5), a 62,597-token prompt: decode 11.0 -> 15.6 t/s (+42 %), verify time
9.78 -> 6.65 s, identical draft statistics, prefill unchanged, greedy task 10/10, sampled 10 runs mean 7.6 (0.5.6:
7.2-7.4). FLASH_ATTN_EXT 2,757 of 2,758 with the 4-row route; the red build (BK 24) fails all 42 cases at 4-8 rows; KL
through the kernel (q8_0, a 6-token ubatch) 0.003589 against 0015's 0.003593.

Against 0016's own bar: the 6-row call is 2.5x the 1-row call at 131k (bar 2x), not met; 1 row unchanged.

### The kernel's rate at depth, and three staging variants (measured negatives, opt-in)

The profile of a 32-token decode at 240k cached tokens (q8_0 K / q4_0 V, unpaged, `measured-here`, 2026-11-16):
attention 68 % of the device time; `flash_attn_gqa_dpas` (4-7 rows) 8.34 ms a call and the 1-3 row split kernel 8.74
ms, the merge 0.22 ms. A call reads 4 KV heads x ~240k keys x 416 B (a q8_0 K row 272 B, a q4_0 V row 144 B) =
~400 MB: ~48 GB/s, about a tenth of what the card reads. The paged form at 261k: 9.15 ms, ~47 GB/s.

The kernel's shape bounds it (`code`): staging and products are serialised by the barriers a tile, and the 42 KB of
local memory a work-group allow one work-group a core, 6-12 sub-groups of a core's 32 thread slots at 256 GRF
(10 at 6 rows). Three variants addressed the staging; each is a switch, default off, that replaces the production GQA
decode kernel for every model when set (`docs/switches.md`):

| variant | mechanism | result (`measured-here`, the dense 27B, q8_0 K / q4_0 V) |
|---|---|---|
| `GGML_OPENCL_FA_DECODE_V2` (0130b) | two V stages in local memory (58 KB a work-group, still one a core); tile t+1's stage issued before tile t's QKᵀ | 240k unpaged 222.7 -> 255.9 ms a step (+14.9 %); 261k streamed +8.0 %; red build fails 18 of 18 |
| `GGML_OPENCL_FA_DECODE_PRE` (0130f) | tile t+1's V halves into private registers at the loop's top, stored to the other stage after tile t's P V | 240k unpaged 223.3 -> 279.8 ms (+25.3 %); 261k streamed +17.7 % |
| `GGML_OPENCL_FA_GQA_NOPRIV` (0130k, 0130l, 0130o) | every loop over a private array unrolled, V's 64-value staging array replaced by direct stores: private memory 5,888 B -> 0 | neutral to +1.5 % a step; the ISA trades the private traffic for 3,840 B of spill |

Why the double buffer hides nothing (`code`): in OpenCL C a stage is a load into registers followed by a store to
local memory, so the thread waits for the load at the store, before tile t's products issue; the second buffer adds
16 KB and a set of stores. The register prefetch moves the wait after the products but adds ~1,950 instructions a
kernel (6,448 base, 8,395 PRE; ocloc, `measured-here`). The private-array table, the ocloc commands and the
occupancy arithmetic are in this document at b17cc513.

Two corrections from that work, on `development`: 0130e puts the depth cases (4-7 rows, 4,096 / 65,536 / 245,760
keys) into test-backend-ops' perf list (0130a had put them in the test list only, so the perf arms timed nothing);
0130l's preprocessor check (`tests/python/test_kernel_preproc.py`, also run by `build-deb.sh`) fails a kernel that
does not preprocess under any of the host's define sets, after 0130k's directives inside macro bodies broke the base
kernel's build. A base programme that fails to build is not silent: `flash_attn_gqa_dpas.cl not built;
flash_attn_f32_f16.cl takes decode` with a downgrade record (`code`).

### 0227: the in-place arm for 4-8 rows (1.8.4, opt-in)

At the agent's median depth of ~77k tokens `flash_attn_gqa_dpas` and its merge are 40.4 % of a 115 ms 6-row verify
graph, 55.2 % of 167 ms at 131k (`measured-here`, 165 W). `GGML_OPENCL_FA_DEC27=1` routes the dense 27B's 4-8 row
calls over a q8_0 K and a q4_0 V at head 256 from 8,192 keys on to `kernels/flash_attn_dec27.cl` (`code`):

- **The reads are the FA port's** (0199q1, 0225): raw cache bytes by 2D block reads; codes and nibbles made f16 by
  integer operations on whole dwords; each block's scale in f32. No local memory, no barrier, no K or V value rounded
  before its product. Q goes through the DPAS as f16 as in 0016; nothing is quantized to int8.
- **A sub-group owns 8 (query head, token) rows** of a KV head and all 256 output columns (128 of its 256
  registers); 5 tiles a KV head at 6 rows, 3 at 4, 6 at 8. Q is re-read each key group from an f16 scratch that a
  prepass writes once a call.
- **The keys are split to fill one wave** (`fa_dec27_gate.h:199`, `fa_dec27_splits`): the most splits whose threads
  fit the device (32 a core at 256 GRF), at least 16 blocks of 32 keys a split. On the Arc Pro B60 at 6 rows: 32
  splits, 640 threads; a merge kernel joins the states. A call is three launches.
- **The P V phase** normalises the scale a (32-key block, q4_0 block) by a power of two: `pe = f16(p d c)`, O taken to
  that scale through the two DPAS and back in f32.
- **The gate** (`fa_dec27_gate.h`) refuses with a named reason: another K/V type, another head size, fewer than 4 or
  more than 8 rows, an 8-row block of a longer call (`row-block`), a sink, a page table, a ring, an indexed bias,
  ALiBi, a softcap, a mask that is not f16 with one head, strides the reads cannot take. A refused call of the arm's
  kind prints a `DOWNGRADE src=opencl op=FLASH_ATTN dec27=..` line once and keeps 0016; a call below 8,192 keys
  prints one `ROUTE .. dec27=below-crossover` line a process. The TAKEN line names the form, split and threads.

**Two P V forms built and dropped** (`measured-here`, 165 W, the attention family's launch time a 6-row call, median
of one run; 0016 = `flash_attn_gqa_dpas` + merge):

| form | 77,297 keys | 131,072 keys | the V-floor case (bound 2e-5) |
|---|---|---|---|
| 0016 | 2,811 us | 4,693 us | passes at its 5e-4 |
| **the normalised scale (the series' form)** | **1,186 us (-57.8 %)** | **2,048 us (-56.4 %)** | **3.4e-6** |
| P V in f32, no DPAS | 1,793 us (-36.2 %) | 3,137 us (-33.2 %) | 3.3e-6 |
| `f16(p 8 d)`, the first form | 976 us | 1,672 us | **4.9e-3: fails** |

The rule set before the run: the default must be right on every input, and the cheaper correct form is the only one.
`f16(p 8 d)` loses bits where `p 8 d` reaches f16's subnormals (a V block of very small values); the f32 form is right
and a third slower. The model of the rounding (`contrib/refkernels/dec27-fa/dec27_kernel_model.py`, on `development`)
puts the normalised form at 0016's class on every fill tried. On this model's V the risk is far away: block maxima
0.19 to 124, none below 0.1, over 1.57 M blocks of the 16 attention layers (`v_scale_hist.cpp`, a Q5_K_M copy, 1,024
tokens, `measured-here`).

**The odd-key mask read** (`measured-here`, 165 W): the first build stood 7.0e-4 from the CPU at 1,013 keys (0016:
2.9e-6). Every odd key count failed, every even one passed, in the odd token rows only. The mask run's 16-half block
read (`intel_sub_group_block_read_us`) started 2 bytes past a 4-byte boundary for an odd row over an odd key count,
and the card gave its odd lanes the cell two before their own; a reference with exactly that read reproduces the
card's figures. The fix reads a run that is not on 4 bytes a key at a time (`flash_attn_dec27.cl:260`, `:310`); the
served cache's key counts are multiples of 256 and never took that path. The first build's read is kept as red build
7, and the lane model now reads the mask by address.

**The crossover** (`measured-here`, 165 W): the arm has a fixed cost of ~153 us a call against ~50 us for 0016,
independent of the keys. The first served rounds read depth 0 at -2.4 %, and the profiled 6-row verify at depth 0 had
the attention family at 1.05 ms on 0016 and 2.61 ms on the arm. A sweep of 512 to 32,768 keys at 4, 6 and 8 rows:
at 4,096 keys the arm loses the 8-row case (+4.7 %), at 8,192 it wins every row (-68 / -46 / -44 %) and at every
larger size. `FA_DEC27_MIN_KV` = 8192 (`fa_dec27_gate.h:140`) is that measured point; `GGML_OPENCL_FA_DEC27=2` forces
the arm at every key count (the tests, the red builds).

**The card rows** (`measured-here`, the Arc Pro B60 at 165 W, the dense 27B hybrid at q8_0 K / q4_0 V, MTP 5):

| row | bar | result |
|---|---|---|
| op cases and red builds | every case on the arm inside its bound; each red fails | PASS: 29 of 29, worst 5.2e-6; the seven red builds fail; the `f16(p 8 d)` reference fails its V-floor case as expected |
| KL gate, 2k (6 chunks, `-b 6 -ub 6`, CPU base) | +0.03 nats and 1 point against the off arm | off 0.001817 / 99.039 % -> on 0.001803 / 99.055 %; the base series' build equals the off arm to every digit |
| KL gate, 32k (1 chunk, `-b 6 -ub 6`, CPU base) | the same | off 0.001764 / 99.029 % -> on 0.001769 / 99.097 % |
| KL at 77k, the detector for a lost tail (no CPU base at that depth) | at most 2 times a one-ulp control's KL against the off arm's own logits | identity run -0.000000 nats / 100 %; control 0.000137 / 99.751 %; the arm 0.000136 (0.99 times the control) / 99.774 % |
| served decode, 3 rotated rounds against the base series (before the crossover) | the 77k row counts | depth 0 -2.4 %, 32k +3.4 %, 77k +29.5 %, 131k +32.4 % |
| a greedy pair (temperature 0, MTP 5, 3 tasks x 2 rotated rounds) | the same answers within an arm | 77k 25.81 -> 30.05 t/s, 131k 15.41 -> 22.94 t/s, depth 0 42.20 -> 42.29 (level) |
| the crossover's check | 8,191 keys on 0016 with the ROUTE line, 8,192 on the arm, 8,191 forced on the arm | PASS; 22 of 22 cases to 13,056 keys at the switch's three values |

The arm is not bit-exact with 0016: in the greedy pair the answers were the same within an arm (9 of 9) and between
the arms in 8 of 18, and draft acceptance moved with them (77k: 44.9 -> 39.0 %); the speed gain is measured with
that in it. Without a device (the recipe host, `code` / `measured-here`): ocloc for bmg-g21 and bmg-g31 compiles the
three kernels at 256 GRF, the main kernel spilling 3,648 bytes of scratch, no recompile with rolled loops; the gate's
unit test, the decisions check, the CPU check and the kernel-text check pass and their red builds fail.

**The 1.8.4 release row** (uncapped, the default limit, 200 W on the Arc Pro B60): the release candidate with
`GGML_OPENCL_FA_DEC27=1` against the 1.8.3 package, greedy, 6 pairs a depth: decode at depth 0 42.20 against 42.18
t/s (level, SE 0.057), at 32k 36.94 against 31.28 (+18.1 %, SE 0.514); the arm's TAKEN line at 32k with min_kv 8192;
the answers right; 0 new DOWNGRADE keys. The 77k and 131k rows are the 165 W ones above; a number at 165 W is not
compared with an uncapped one.

## Open

- **The default.** 0227 is opt-in in the code; the units' environment is the operator's. On record for it: the gate
  rows above. Not on record: any card but the Arc Pro B60, any uncapped row past 32k.
- **The Arc Pro B70** has no row. The split rule reads the compute units from the device. No case, KL or served row
  ran there.
- **Micro-batch 1** is not measured. A 1-row step is not the arm's kind (the gate refuses `rows`); it stays on the
  split kernel, whose call at 240k costs what the 6-row call does (8.74 against 8.34 ms, above).
- **Other cache types and models.** The arm takes q8_0 K / q4_0 V at head 256 only; f16, q8_0:q8_0 and other head
  sizes keep 0016. The 8-row blocks of a 9-64 row call keep 0016 until cases and card rows cover them.
- **The 3,648-byte scratch spill** of the main kernel: the output alone takes 128 of the 256 registers; three
  register savings tried offline still spilled (3,904, 3,456, 3,008 bytes). The launch times above carry it.
- **The rate.** A 6-row call at 77,297 keys reads 128.6 MB of unique cache (4 x 77,297 x 416 B): ~108 GB/s on the
  arm, ~46 GB/s on 0016, against the ~456 GB/s the card reads (`inferred`, arithmetic on the rows above). At 8 rows the
  arm moves 492 GB/s gross (6 readers of each byte), so the cache serves the other tiles' reads (`measured-here`).
- **The split at short depth:** at 4,096 keys 32 splits of 4 blocks ran 4.8 % faster than the rule's 8
  (`measured-here`, 165 W); not in 0227.
- **NInfer's k8v4 form**, a raw quantized tile staged one tile ahead by asynchronous copies with V widened by
  separate loader warps: the reference's mechanism, not built here; an operator question. Price (`inferred`): local
  memory and barriers back in the loop, which 0227 removed; its ceiling is the unique-byte time, ~282 us a 6-row call
  at 77,297 keys at ~456 GB/s against the arm's 1,186 us.
- **inferzero's int8 P V** (P quantized to 8 bits a tile against an int8 V, DP4a): the reference's mechanism, not
  built here; an operator question. Price (`inferred`, from its source): P and V each rounded to 8 bits, a second
  rounding where 0227 keeps the cache's own values, so it is a lossy arm that needs its own KL row and agent-level
  check; its own int8 cache layout in 16-key blocks (`ops_attn.cl:213-217`) in place of ggml's q8_0 / q4_0 blocks, so
  every cache write and the checkpoint restore change with it. Its gain on this card is not known: inferzero's source
  gives no figure for the P V form alone.
- **0016's bar** (6 rows at most 2x 1 row at 131k) is not met and not re-measured with 0227.

## Where it lives

- `development`: `contrib/llama.cpp/patches/0000-04-attention-at-depth.patch` (0016, with 0007, 0015, 0045, 0088, 0089;
  `patches/FOLDED.md`); `0130a`, `0130b`, `0130b1`, `0130e`, `0130f`, `0130k`, `0130l`, `0130o` (the depth cases and the
  three variants); `0227` and `0227b` (the arm and its test-backend-ops cases); `contrib/llama.cpp/README.md` sections
  0016, 0097, 0098, those 0130 patches and 0130n (a README section with no patch file), 0227; CHANGELOG 1.8.4;
  `docs/switches.md` (`GGML_OPENCL_FA_GQA_MIN_ROWS`, `GGML_OPENCL_FA_DEC27*`, the three variants).
- In the llama tree: `ggml/src/ggml-opencl/kernels/flash_attn_gqa_dpas.cl`, `kernels/flash_attn_dec27.cl`,
  `fa_dec27_gate.h`, the dispatch in `ggml-opencl.cpp`.
- Tests and tools: test-backend-ops' FLASH_ATTN_EXT cases (`GGML_TEST_FA_DEC27_DECISIONS`, `GGML_TEST_FA_DEC27_CPU`);
  `contrib/refkernels/dec27-fa/` (gate unit test, lane model, text check, V-scale histogram), `tools/ocloc_fa_dec27.sh`,
  `contrib/llama.cpp/replay/fa_noise_control.diff` (the 77k control, test only), all on `development`;
  `tests/python/test_fa_decode_v2.py`, `tests/python/test_kernel_preproc.py`.
- The ablations of 2026-10-04 (v1, v2), the 2026-11-16 analysis with the private-array table and the ocloc commands:
  this document at b17cc513.
- Related: [dense-prefill-attention](dense-prefill-attention.md), [inkling2-fa-port](inkling2-fa-port.md),
  [kernel-autotune-ga](kernel-autotune-ga.md), [mtp-cycle-wall](mtp-cycle-wall.md).
