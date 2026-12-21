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

## 1.9.7 — unreleased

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
enabled by this: `GGML_OPENCL_CVT_FUSE` (`0569`), `GGML_OPENCL_F32MM_BM` with `GGML_OPENCL_F32MM_GATE1` (`0570`) and
`GGML_OPENCL_HC_NORM_ROW` (`0571`) ship 0 as before. What is on record for them is a basis: on a 4,096-token graph
their CHECK rows read 0 differing with an identical text md5, and they took 23.6 ms, 6.2 ms and 22.2 ms off that
prompt's prefill in that lane arm. Enabling one needs a prefill wall row on the shipping head first, which is not
taken yet. Record: `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`.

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

GPT-OSS 20B (Q5_0) answers 6 % faster and reads its prompt 11 to 27 % faster, a looped Flash-Next applies all of its
adapters, Inkling's attention reads one form of indexed bias, and `--llama-allow-spill` limits the spill. The series is
309 patches (287 in 1.9.2). The units are the operator's.

**Runtime dependency:** as in 1.9.2: llama.cpp `74e7f44` (ggml-org/llama.cpp, 2026-12-03) with
`contrib/llama.cpp/patches` applied in byte order (`apply-series.sh`), compiled into arcint; the host needs the
OpenCL ICD loader and Intel's compute runtime.

**Read first — what changes with no switch set:**
- **`--llama-allow-spill` limits the spill** (`code`). 1.9.2 compared the budget with the host's free memory only, so a
  start 35 GiB over the card ran under a budget of 1. A start now goes ahead only when the amount it misses the card by
  is within the budget and the host can cover the budget. **A unit whose budget is smaller than its spill started on
  1.9.2 and is refused now**; the refusal names the value that covers the start.
- **GPT-OSS's prompt runs on the XMX attention kernel** (0484, `measured-here`; heads of 64 with an f16 cache). It is
  faster and its logits differ from 1.9.2's on the prompt: KL 0.022, the same top token 94.6 % (8 contexts of 2,048
  tokens). Against the decode path's logits the difference is inside the answer-level bar, and the answers show no loss
  (Card evidence). `GGML_OPENCL_FA_DPAS_64=0` restores 1.9.2's prompt path.

**Fixed:**
- **A looped Flash-Next (`qwen4exp_loop`) runs all of its adapters** (`code`). The graph asked for the five
  linear-attention sites under another name than the loader gives them, and they were left out without a log line. A
  site the graph asks for that its block cannot carry now stops the graph build. Models without loops are unchanged.
- **f16 `SCALE` runs on the card again** (`measured-here`, Arc Pro B70: 4 of 4 op cases). 0405 had declined it because
  of an out-of-bounds write that 0363 already fixes; 0405 is gone from the series.

**Changed:**
- **One form of indexed attention bias** (0443): the series' own form is folded into upstream's
  `ggml_flash_attn_ext_set_bias`. Only Inkling 2 sets one.
- **GPT-OSS on Q5_0** (0466-0487, `contrib/llama.cpp/README.md` has each patch): a decode step computes a layer's q, k
  and v in one launch; the XMX attention kernel takes heads of 64; the routing fusion runs at one token; the dense
  matvec loads ahead and takes two rows a work-group.

**Card evidence of the release candidate** (`measured-here`, Arc Pro B70 at 230 W and -35 mV, against 1.9.2 in the same
windows; speeds are two runs an arm, interleaved):
- **Qwen4-35B-A3B, Qwen3.8-Flash-Next and Inkling 2 Mini compute what 1.9.2 computes**: the decode path's logits
  (4-token graphs, 3 or 4 contexts of 2,048 tokens) match 1.9.2's, KL 0.000000 and the same top token 100 %; on
  Qwen4-35B-A3B also at 1, 2 and 3 tokens. Eight short answers of eight right on each model; the needle found on
  Qwen4-35B-A3B (120k prompt) and Flash-Next (80k); no new DOWNGRADE line. Decode 73.8 against 73.6, 40.4 against 40.4
  and 63.6 against 63.6 t/s, prefill level at 4k and 32k (Inkling: 16k). A second window read Flash-Next's decode at
  39.6 against 41.0 t/s (-3.4 %, spread 4.3 %).
- **The CSV task on Qwen4-35B-A3B**: the first comparison failed, 1 perfect run of 10 against 7 of 10. Its five runs a
  load shared one prompt state, so they were no independent runs. Repeated with 40 runs an arm, an unrelated request
  before each run and the rule written before the test: 20 against 17. The operator took the repeat. Flash-Next: 8 of 10
  against 6.
- **GPT-OSS 20B (Q5_0)**: decode 98.7 against 92.8 t/s (+6.3 %), the same logits on the decode path (KL 0.000000). Eight
  short answers of eight right, the needle at 22k of a 27k prompt found. Two of 1.9.2's eight DOWNGRADE lines are gone.
  With the XMX kernel for heads of 64 the prompt runs at 2,142 against 1,933 t/s at 4k and 1,623 against 1,283 at 16k.
  Against the decode path's logits the prompt path reads KL 0.0264 and the same top token 94.1 %, 1.9.2's 0.0228 and
  94.5 % (8 contexts of 2,048 tokens). The CSV task reads 18 perfect runs of 32 against 16.
- Not in these windows: the dense 27B and the looped models.

**Known items:**
- **A unit whose `--llama-allow-spill` is smaller than its spill** stops at start (Read first): give it the value the
  refusal names.
- **GPT-OSS's dense Q5_0 products** of 5 and more columns (`MUL_MAT q5_0` at k=2880 and k=4096: the attention
  projections and the output) have no XMX kernel yet: from 32 columns they run on upstream's tiled kernel (the line's
  `generic`), below on a matvec a column. Six DOWNGRADE lines, of eight in 1.9.2; one of the two that are gone named a
  fast route (0483: it prints a `TAKEN` line now), the other is the XMX attention kernel.
- **No card row of a looped trunk** from arcint yet; the loop switch is opt-in.
- **1.9.0's accepted losses stay open**: the agent's prefill and Flash-Next's prefill at 32k.

## 1.9.2 — 2026-12-10

GPT-OSS speaks its own chat format: the Harmony dialect is recognised from the served template, its reasoning lands in
`reasoning_content` and its tool calls are parsed and replayed. The looped Qwen models of the loop work load and serve
(patches 0406-0427; a looped 27B is admitted as the agent and answers unlooped unless a unit opts in with
`--llama-qwen35-loop-passes`). A `reasoning_effort` that a template's closed set does not name goes to the nearest level
it does name. The copy kernels split a destination coordinate once and carry it (0429), and Inkling's residual-stack
writes take the rows copy kernel (0432); the 1.9.1 Inkling decode gap is explained. Q5_0 experts run on the card's
MUL_MAT_ID arms (0436), a bf16 table on GET_ROWS (0437), and three fusions take GPT-OSS's bias and routing chains
(0438-0440). Inkling's two slow decode paths are fixed (0441, 0442). A host with more than one card refuses a start that
names none, and `--llama-allow-spill` is a budget in GiB. The series is 287 patches (250 in 1.9.1). The units are the
operator's.

**Runtime dependency:** as in 1.9.1: llama.cpp `74e7f44` (ggml-org/llama.cpp, 2026-12-03) with
`contrib/llama.cpp/patches` applied in byte order (`apply-series.sh`), compiled into arcint; the host needs the
OpenCL ICD loader and Intel's compute runtime.

**Read first — what changes with no switch set:**
- **A host with more than one card refuses a start that names none** (`code`). 1.9.1 logged a warning and loaded
  on GPU.0 alone; on a two-card host a model that did not fit then spilled off the card into system memory that no
  process figure showed. The start now stops with a message that lists every visible card (its platform:device
  address, name and total memory), says which one is GPU.0, and names both ways out: `--device GPU.N` (or a
  device-name substring) or `ZE_AFFINITY_MASK`. A single-card host, and a start that names a card, behave as before.
  A unit file on a multi-card host that relied on the GPU.0 default must name its card before upgrading.
- **`--llama-allow-spill` takes a budget in GiB** (`code`). It was a bare switch that turned the quota refusal into
  an unbounded go-ahead. A start that does not fit the card now goes ahead only when the host's MemAvailable minus
  the budget leaves at least 2 GiB; without a readable MemAvailable the start is refused. The budget is checked
  against the host's memory only: 1.9.2 does not compare it with the amount that does not fit, so a larger spill than
  the budget still starts (Known items). The refusal names available, budget and floor. `0` is off (the refusal, as
  before). A bare `--llama-allow-spill`, or a value that is not a number, now fails at parse with the syntax: a unit
  that carried the bare flag must give it a number.
- **`reasoning_effort` outside a template's closed set maps to the nearest level** (`code`; served smoke
  `measured-here`, Arc Pro B70, Qwen4-35B-A3B). A template that raises on any `reasoning_effort` outside a tuple it
  names (Qwen4-35B-A3B: `xhigh`, `high`, `low`, `off`) answered a client's `medium` with the template's exception as
  a 400. The set is read from the template's own raising guard; a level outside it renders at the nearest one with
  one WARN line a request (`medium` -> `high`, `minimal` -> `low`, `max` / `ultra` -> `xhigh`; `none`, `off`,
  `false`, `0`, `disabled` -> `off`; ties go up; any letter case). A word with no level answers 400 naming the set.
  The client's own `chat_template_kwargs.enable_thinking` wins in both directions. `/props` publishes the set as
  `chat_template_caps.reasoning_effort_set`. A guard that only sets a default, Qwen3.8's guard on a resolved value
  and Inkling's map are not closed sets and are unchanged. On the card: the set on `/props`, `medium`, `minimal`,
  `HIGH`, `none`, `enable_thinking` true against `none`, the kwarg form and the Responses route's
  `reasoning.effort` answered right with the expected WARN lines; `turbo` a 400 naming the set.
- **GPT-OSS's Harmony format** (`code`). GPT-OSS's GGUF carries a Harmony template that arcint did not know: the
  model landed at the neutral dialect, its analysis channel and framing came back as content and no tool call was
  parsed. The template probe now recognises Harmony and the served template wins over the admission table. The
  analysis channel goes to `reasoning_content`, the final channel to `content`, streamed and whole through the same
  machine. A call block (`to=functions.NAME`, either order of recipient and channel, an optional bare reply-type
  word, closed by the block closer or the call marker) becomes a tool call; a name outside the declared tools is a
  reject, never a synthesized call. A turn that stops on the call marker (an end-of-generation token of that
  vocabulary) is a complete call on all three answer paths, so `finish_reason` is `tool_calls` and the Responses
  item is completed. The stream holds back a call block's header until its recipient is known. A replayed call turn
  carries its reasoning in the `thinking` field the template reads, and loses its `content`, as upstream's parser
  does. GPT-OSS is admitted at the `runs` tier (no size row); a `runs` unit whose dialect is Harmony builds its
  renderer material. The fourteen non-Harmony golden stream rows are byte-identical. Served on the Arc Pro B70
  (`measured-here`, a development build of the dialect on 1.9.1's series): a weather call comes back as `tool_calls`
  with its arguments and no marker in the text, whole and streamed, and the turn with the tool's result is answered.
- **The looped Qwen models load** (0406-0427, `code`). The `qwen4exp_loop` and `qwen35_loop` architectures (the
  trunk run T times with a runtime adapter at every projection, per-pass state and the MTP tap) are carried onto
  the 74e7f44 pin. A looped 27B file is admitted as the 27B agent (its 64 physical blocks; the slot space is
  reported on `/props` as `state_rows`) and refuses GDN replay out loud. `--llama-qwen35-loop-passes N` sets the
  served pass count (0, the default, is one pass: a looped file served without the switch answers unlooped; 1 to 4
  served, the trained count is 4); the memory reserve stays the load-time `LLAMA_QWEN35_LOOP_PASSES`, and a changed
  count clears the context so the next request re-prefills. The request's decode line names the pass count on
  every arm. `llama-perplexity` and `llama-bench` take `--loop-passes N` (0428). The converter tools turn the loop
  adapters into GGUFs. No card row of a looped trunk in this release.

**The copy kernels and the 1.9.1 Inkling decode gap** (Inkling 2 Mini, Arc Pro B70 uncapped, 275 W):
- **The gap was one greedy cell** (`measured-here`, 10 requests an arm over 5 prompts at the model card's sampling,
  1,024 tokens each, the same window). 1.9.1 against the 1.8.x production build: 50.63 against 52.14 t/s (-2.9 %),
  DSpark acceptance 0.303 against 0.290, verify steps a token 0.525 against 0.536, a verify step 37.61 against
  35.78 ms. The -8.1 % of 1.9.1's Known items was the one greedy 4k cell; at the card's sampling the acceptance is
  level and the difference is the verify step's kernel time.
- **The copy kernels split the destination ordinal once and carry it** (0429, `code`): the generic copy kernels did
  four 64-bit divides and modulos an element (upstream #32251's form; Xe emulates each), 1,030 to 1,048 instructions
  a kernel. They now seed the coordinates once a work item from a host-computed magic multiply and carry them by the
  stride deltas: the same bytes at the same places for any step and any strides; offline ISA for the B70's family
  692-705 instructions and no emulated divide in the seven type-pair kernels; device-free cells replay the carry
  against exact division. 0432 gives Inkling's three residual-stack writes the destination's three-dimensional form,
  so the copy dispatch sends them to the rows kernel; 0435 adds that strided copy to the op suite. An earlier fix of
  the same cost, measured on the card against 1.9.1 in the same window, took the f32 copy from 1.576 to 0.306 ms a
  verify step and Inkling's kernel time a token from 20.50 to 19.63 ms (-4.2 %); 0429 replaced it before release.
  The release candidate against 1.9.1 is under "Card evidence" below.
- **The attention rotation stays** (`measured-here`, the same build with the rotation forced off by
  `LLAMA_ATTN_ROT_DISABLE=1` against on). The four `kernel_fwht` launches a verify step are upstream's Hadamard
  rotation of the quantized KV cache, which the 1.8.x build does not run. KL against the CPU base with it on
  against off: 0.0053 against 0.0083 nats at 2k (same top-1 97.36 % against 96.68 %), 0.0095 against 0.0153 at 32k
  (97.54 % against 96.69 %); off reproduces the 1.8.x build's numbers exactly. Decode at the card's sampling +0.6 %
  with it on (the better acceptance pays its 0.42 ms a verify step). It is the better KL, so it stays.

**The patches** (`code`; the device-free cells run in the recipe's unit tests):
- 0430: the indexed bias table declares its layout beside the table (head-major or bins-major) and both consumers
  ask one decision, so a model whose bins equal its heads cannot mis-gather.
- 0431: the ten Adreno-only expert matvecs skip ids below zero, as every other arm does since 1.9.1.
- 0433: a failed OpenCL call names the op of the last dispatch or transfer, its bytes in flight, the backend's
  resident count and the device's total.
- 0434: the device's free memory comes from the card's own used figure (the driver's region query on a render fd
  the process holds, then a sysfs counter, then the 1 GiB capacity fallback), shared with the loan book.
- 0436: Q5_0 experts on the MUL_MAT_ID card arms (the flat matvec for a few tokens and the int8 tile for many), the
  arm decision as one pure function with its cells; for GPT-OSS 20B's Q5_0 file (GitHub Discussion #12).
  Served on the B70 in the release candidate: the answers right ("Card evidence").
- 0437: GET_ROWS for a bf16 table (the device holds bf16 as f16 after upload, so the f16 kernel reads it).
- 0438: the MoE bias + GLU epilogue fuses on a one-token decode graph too (mxfp4 experts at one token excepted).
  Decode 105.17 -> 106.53 t/s (`measured-here`, B70, GPT-OSS 20B whole-file Q5_0, 25 of 25 layers on the card,
  temperature 0).
- 0439: the dense matvec's bias add folds into the store (`GGML_OPENCL_FUSE_MM_BIAS`, default on). Decode 106.07 ->
  108.82 t/s, temperature-0 output byte-identical (`measured-here`, B70, GPT-OSS 20B Q5_0, off and on in one window).
- 0440: GPT-OSS's routing tops (bias add, argsort, gather, softmax over k) as one kernel, the fusion catalogue's
  last entry. Decode 106.19 -> 108.08 t/s, 384 fused members, temperature-0 output byte-identical
  (`measured-here`, B70, GPT-OSS 20B Q5_0, off and on in one window). Across the three, GPT-OSS 20B's decode
  went from 105.2 to 108.1 t/s.
- 0441: Inkling's F32 table product (K = 16) gets its own Intel-only kernel with subgroup block reads, off the tiled
  GEMM. `measured-here`, B70: 3.38 against 6.05 us a launch at 24 columns, the KL at 2k and the temperature-0 output
  bytes unchanged.
- 0442: the conv + add fusion takes Inkling's sites whose filter comes from the graph; the nodes between the pair run
  first. `measured-here`, B70: the fused launch 4 % less time in the op suite's perf row, the KL at 2k unchanged.
- 0355 (its cell note), 0363 and 0405 (labels): wording only.
- The sdcpp and whisper recipes name the 74e7f44 pin (they named 3e4dfa8); neither binary was rebuilt.

**Card evidence of the release candidate** (`measured-here`, Arc Pro B70 at its default 275 W, against the 1.9.1 package
in the same windows; speeds are two runs an arm, interleaved, unless stated):
- **The release gate** changed during this release's check (`DESIGN.md` §5). Under the old rule, the CSV task perfect in
  each of three runs, the release candidate failed on Qwen4-35B-A3B (0, 10 and 0 of 10 cases; 1.9.1 in the same window
  5, 5 and 10, which fails it too) and on Qwen3.8-Flash-Next (0, 10, 8; 1.9.1 10, 10 and 0, the 0 an answer whose second
  code block scores 10). The operator replaced it the same day: the KL against the last release along the served decode
  path decides, and an answer task run 10 times an arm fails only when significantly worse, an answer's best code block
  scored. The release candidate passes that: the KL rows below, and perfect CSV runs on Qwen4-35B-A3B 5 of 10 against 5
  of 10, on Qwen3.8-Flash-Next 8 against 7.
- **Qwen4-35B-A3B** at its 524,288-token context: the decode path's logits (4-token graphs, 4 contexts of 2,048
  tokens) match 1.9.1's, KL 0.000000 and the same top token 100 % in every run. Four short facts right, the needle at
  100k of a 120k prompt found, no DOWNGRADE line. Prefill 1,530 against 1,524 t/s at 4k and 1,260 against 1,256 at 32k,
  greedy decode at 4k 76.1 against 75.1. The load is tight: 335 MiB of the card's 32,656 free at the lowest point
  (1.9.1: 346).
- **Qwen3.8-Flash-Next**: the decode path through the expert cache as served (3 contexts of 2,048 tokens) matches
  1.9.1's, KL 0.000000 and the same top token 100 %. Four short facts right, the needle at 64k of an 80k prompt found,
  no new DOWNGRADE line (one prompt-only line, `MUL_MAT f32 k=2560 cols=16+ generic`, as in 1.9.1). Prefill at 32k 668.5
  against 657.0 t/s, inside the spread. Greedy decode at 4k read 43.2 against 39.1 t/s; no change explains it and the KL
  runs' time a pass is level, so it is not claimed as a gain.
- **Inkling 2 Mini**, 10 requests an arm of 512 tokens at the model card's sampling: 53.64 against 49.55 t/s; a verify
  step 35.94 against 37.48 ms (-4.1 %), the rest is the draft acceptance (0.310 against 0.287), which varies from run
  to run at this sampling. Capitals right in every load; KL against the CPU base at 2k 0.005266 nats on both; both
  DOWNGRADE lines gone (Known items).
- **GPT-OSS 20B (Q5_0)**, the release candidate alone: three capitals right, 94.68 t/s served (3 requests of 512 tokens;
  another setup than the temperature-0 rows of 0438-0440).
- Not in these windows: the dense 27B and the looped models.

**Known items:**
- **A multi-card unit without `--device`** stops at start (Read first): name the card.
- **A bare `--llama-allow-spill`** stops at parse (Read first): give it a budget in GiB.
- **`--llama-allow-spill`'s budget does not limit the spill** (`code`): a start that misses the card by 20 GiB goes
  ahead with a budget of 1 when the host has the memory. Enforcing it is planned for 1.9.3.
- **No card row of a looped trunk** from arcint yet; the loop switch is opt-in.
- **A looped Flash-Next (`qwen4exp_loop`) runs without its gated-delta adapters** (`code`): the loader names the five
  sites `linear_attn.*`, the graph asks for `self_attn.linear_attn.*`, and a site that isn't found is left out
  without a log line. Do not serve such a file above one pass with 1.9.2; the fix is planned for 1.9.3.
- **GPT-OSS at the `runs` tier**: no size row, token mode and `--tool-grammar` stay off. Served on the B70, its
  Q5_0 file logs eight DOWNGRADE keys (`measured-here`, the release candidate): the dense `MUL_MAT q5_0` at
  k=2880 and k=4096 (the attention projections and the output run the generic kernel, the matvec or a matvec a
  column), one `MUL_MAT_ID q5_0 k=2880` shape on the generic kernel, and `FLASH_ATTN head=64 kv=f16` at 9+ queries
  with no XMX kernel. The answers are right; the fixes are planned for 1.9.3.
- **Inkling 2 Mini, greedy and the 4,000-token budget:** as in 1.9.1 (Known items there); not run again.
- **The two Inkling decode lines of 1.9.1's Known items are gone**: `MUL_MAT f32 k=16 cols=16+ generic` (0441) was
  counted about 70,000 times a run of the release check on 1.9.1 and `SSM_CONV_ADD chain not-adjacent` (0442) about
  23,000 times, neither on the release candidate. Each alone leaves a verify step level (35.98 against 36.14 ms and
  36.12 against 36.16 ms).
- **Qwen4-35B-A3B's prompt path does not repeat itself to the bit on the B70** (`measured-here`, 1.9.1 and the release
  candidate alike): two runs of one prompt text differ by a mean KL of about 0.003 nats, with the same top token for
  98.7 % of the positions (the release gate's argmax allowance on the decode path is 1 point). The text's likelihood
  shows no loss, and the decode path repeats exactly. Cause not known.
- **Correction to 1.9.1's Known items, the census tool's empty FDINFO row:** the cause was the tool's own parser, not
  the test host's driver. A pattern read one line of the kernel's output as the unit of the line before it, so no
  process ever matched the card. The tool's earlier VRAM samples and its fdinfo check for a free card (both read 0)
  carry no information; no figure in these notes rests on them. The parser is fixed.
- **1.9.0's accepted losses stay open**: the agent's prefill (not measured again) and Flash-Next's prefill at 32k
  (level with 1.9.1, so the loss against 1.8.4 stands).

## 1.9.1 — 2026-12-08

Inkling 2 is served again: patch 0365 puts one bias on the indexed attention op, and with it 1.9.0's refusal at load
is lifted. Qwen4-35B-A3B's reasoning lands in `reasoning_content`; a tool call that the turn ends inside is reported
as cut (`--tool-call-cut`, default `item`); the tools block keeps the key order the client sent. Fifteen patches
(0351, 0355-0368) close the op-suite cases 1.9.0 left open for this release and add their device-free cells. The
series is 250 patches (235 in 1.9.0). The units are the operator's.

**Runtime dependency:** as in 1.9.0: llama.cpp `74e7f44` (ggml-org/llama.cpp, 2026-12-03) with
`contrib/llama.cpp/patches` applied in byte order (`apply-series.sh`), compiled into arcint; the host needs the
OpenCL ICD loader and Intel's compute runtime. 0362 adds `GGML_OP_CONV_STATE_STORE` between `DYN_CONV` and `SLEEP`
(`GGML_OP_COUNT` 108), so every op after it is numbered one higher than in 1.9.0: tools and libraries built against
1.9.0's headers must be rebuilt from this tree, and the Fusionator's op map carries the new op as opaque.

**Read first — what changes with no switch set:**
- **Inkling 2 is served again.** 1.9.0 refused the `inkling2` and `inkling2_loop` architectures at load: on the
  74e7f44 base the attention took the dense bias path with `GGML_OPENCL_FA_PORT` on and off alike. The cause
  (`code`): the port's settle drop installs the table at the op's indexed-bias slots, and every biased op was handed
  the compact bins-major table through the plain form, which the OpenCL gate read as the paged ring slots, so the
  port op was refused, the indexed-bias op declined and every attention layer built the fully dense per-head mask;
  the fallback cleared only the plain form, so a backend that read the indexed slots added the bias a second time.
  0365 gives the op one bias: the flag form for a layer whose backend declares the port's sources, the plain
  bins-major form (the layout the pin's plain form defines) for the others; the dense fallback and the non-FA bias
  fold accept both layouts and the fallback leaves neither form on the op. The refusal is removed; the older check
  that refused only with the FA port switch set is not restored. The card rows are below; the model's known items
  are under "Known items".
- **Qwen4-35B-A3B's reasoning lands in `reasoning_content`.** Its own template ends the generation prompt on the
  bare think opener, and the start-state rule asked for the opener followed by a line break (the Qwen3.x layout), so
  the 1.9.0 package answered with the whole block and the closer in `content`, on plain and tool-call turns alike. A
  prompt that ends on the opener now starts inside the block, with or without the line break (`code`); an opener that
  carries its own newline (Gemma 4's) is unchanged, and an Inkling 2 Mini turn still starts undecided (its template
  writes no generation prompt; pinned in `tests/test_inkling.cpp`).
- **A tool call that the turn ends inside is reported as cut** (`--tool-call-cut item|text`, default `item`; `/props`
  carries the value). In `item` mode a block whose function name was completed becomes the turn's last call, flagged
  incomplete, its arguments the bytes generated up to the cut (the XML and Gemma 4 forms as a JSON prefix in
  generation order, complete parameters coerced against the schema). The chat routes serve `finish_reason`
  `tool_calls` only on a natural stop whose last call is complete; the Responses route marks the cut call's item and
  the response `incomplete` with a reason (`tool_call_unterminated`, `max_output_tokens`, `loop_guard_abort`,
  `cancelled`) and leaves earlier calls completed; a stream ends its turn through the same parse, also on cancel.
  `text` parses as 1.9.0 did: the markup stays in the answer. `code`, with parser, route and stream-golden cells for
  Qwen's JSON and XML forms, Gemma 4's call form and Inkling's header form; no card row.
- **The tools block keeps the key order the client sent** (`code`): the chat body is parsed in order and a parsed
  tool keeps its object, as transformers' render (`tojson` with `sort_keys=false`) and llama.cpp's server do; a spec
  built in code renders sorted as before. 1.9.0's known follow-up on the rendered bytes is closed.
- **minja's `in` on a sequence tests membership by equality** (`code`): a member that exists but is falsy (`none`,
  `false`, `0`, an empty string) was skipped, so Qwen4's `item.get('type') in (none, 'text')` sent a text-only
  reasoning item down the other branch. Upstream minja has the same code (021c229), so there is no fix to take;
  `third_party/minja/PATCHES.md` names the change.
- **The DSA indexer cache gets its own arguments** (0357, `code`): the call's trailing two arguments landed in the
  wrong slots, so the indexer cache asked for KV streaming on an F16 K/V cache and lost its indexer flag.

**Card evidence** (`measured-here`, a release candidate: the tree without 0368 and the Inkling start-state tests,
which change no served path (`code`); the op suites on the tree with 0368. Power uncapped, the default limit: 275 W
on the Arc Pro B70, 200 W on the Arc Pro B60):
- **Inkling 2 Mini** (IQ4_NL, the production unit's flags and switches, the FA port on), against the 1.8.x
  production build in the same window:
  - Arc Pro B70: 0 DOWNGRADE lines at load; compute buffers 1,852 MiB (1.9.0's graph: 51,219 MiB). KL against the
    CPU base 0.005266 against 0.008307 nats with the same top-1 token 97.36 % against 96.68 % of the time at 2k;
    0.009484 against 0.015284 nats, 97.54 % against 96.69 % at 32k. The capital, gold, hexagon and red-planet answers
    right; the needle right at 100,000 of 120,000 tokens. Prefill at 4k 2,060 / 2,048 against 2,055 / 2,135 t/s
    (-2.0 %, spread 3.9 %), at 32k 1,820 against 1,860 (-2.1 %, spread 2.0 %); decode at 4k 63.9 against 69.5 t/s
    (-8.1 %, Known items). With the FA port off: the capital and the KL right, speed level.
  - Arc Pro B60: 0 DOWNGRADE lines at load; device memory 21,656 of 24,480 MiB; the answers right; KL 0.005266 at 2k
    and 0.009484 at 32k, the B70's values.
  - The CSV acceptance task: at 16,000 tokens with the model card's sampling (temperature 1.0, top_k 50, top_p 1.0,
    how the unit serves the model), 5 of 5 runs 10 of 10 on both builds (B70; little reasoning repetition on
    either). At temperature 0 and 16,000 tokens the production build 10 of 10 and 1.9.1 0 of 10, on both cards: a
    greedy flip (Known items). At the acceptance harness's 4,000-token cap 0 of 10 on both builds (Known items).
- **Qwen3.8-27B agent** (the production unit's flags), Arc Pro B70, against the 1.9.0 package: the answers, the CSV
  task 10 of 10, KL and speed show no regression.
- **Qwen4-35B-A3B**, Arc Pro B70: the reasoning split into `reasoning_content` on a plain turn, a streamed turn, a
  tool-call turn, with thinking off, and over a two-turn history.
- **Op suites** (`test-backend-ops`, the B70): 6,903 of 6,903 cases right in ADD, SCALE, SILU, UNARY_SCALE_FUSION,
  ARGSORT, TOPK_MOE, MUL_MAT_FUSION, MUL_MAT_ID and FLASH_ATTN_EXT; the FA port's dense-fallback cell OK on the
  card. The cases 1.9.0 left open are closed: ADD with an f16 and an f32 source (0364), MUL_MAT_ID and MUL_MAT_FUSION
  with skipped ids (0356, 0366, 0368), the f16 SCALE kernels' tail (0363; `supports_op` still takes SCALE in f32
  only, 0405), TOPK_MOE with expert groups (0367).

**The patches** (`code`; the device-free cells run in the recipe's unit tests, each seen failing on its red):
- 0351: loader-shape red cases for the Qwen4 dense/MoE rule (tests only); `tests/python/test_qwen4_conv_metadata.py`
  runs the converter's own rule block against a recording writer (6 tests; 4 fail with the predicate inverted).
- 0355: the FA port's model-path cell in the patched tree's `test-llama-archs` (`--fa-port-cell`): the reserved
  Inkling 2 graph at 1, 2, 9 and 16 rows, the port path forced through the product's own red switch;
  `tests/python/test_fa_port_model_path.py` asserts the port's sources per row.
- 0356: a skipped expert id leaves its MUL_MAT_ID dst row zero on every OpenCL route (the per-pair matvecs write the
  row zero; every route-driven launch zeroes the skipped rows first).
- 0357: the DSA indexer cache call (Read first).
- 0358: a flash-attention variant that failed to compile stops with its name, where it died as an uncaught
  `std::out_of_range`; a failed native quantized build takes the documented f32 fallback.
- 0359: the MUL_MAT_ID type switch stops by name for a quantized type without an arm (Adreno compiled out, where six
  cases fell through into other types' bodies); `GGML_TEST_KQ_ID_REFUSE=<type>` is its red.
- 0360: `GGML_OPENCL_FA_DPAS_OPTS` carrying text prints one WARN a process with its value.
- 0361: a CPU unit test of the decode flash-attention gate (81 checks; three red twins built with the gate's own red
  macros); it clamps `fa_dec27_split_blocks`, which returned blocks-1 for p < 1.
- 0362: the conv state store as one op, opt-in (`GGML_OPENCL_CONV_STORE`: unset off, `1` one op a layer, `site` one
  op a site). A verify or decode step writes each conv site's rollback windows with a CONCAT, a slot order and a
  SET_ROWS chain (5 launches a site, 960 a served graph); the op writes them directly. A CPU reference and an Intel
  OpenCL kernel are twins; a layout the shared rule cannot prove, or a device without the capability, keeps the chain
  after one DOWNGRADE line a key. Its cell: 99 checks, 69 fail on the tree without the op. No card row in this
  release.
- 0363: the dense f16 SCALE kernels exit the rounded work-group tail (they wrote 480 bytes past dst at
  `[10,10,10,10]` and 192 at `[100,10,10,10]`).
- 0364: the f16 ADD kernels add in f32 and round once, as the CPU does (109 of 330 elements one f16 ulp off before,
  nmse 1.03e-07 against the 1e-7 bound).
- 0365: one bias on the indexed attention op (Read first).
- 0366, 0368: an expert id below zero is skipped on every arm: the fused MoE bias + GLU epilogue writes the row zero
  and reads neither matmul row nor a bias row, the dst-zero kernel covers any negative id, and ten branches that
  tested `== -1` read below zero. Every producer emits -1 or a positive id today, so 0368 changes no served path.
- 0367: the suite does not claim the fused top-k arm for grouped expert cases (it cannot hold their 10/11-node
  window; `validate_graph` failed 10 cases on every backend). The grouped cases run the unfused chain, as on every
  backend but CUDA/HIP upstream.

**Known items:**
- **Inkling 2 Mini, greedy:** the CSV task at temperature 0 and 16,000 tokens reads 0 of 10 on 1.9.1 (both cards)
  and 10 of 10 on the 1.8.x production build: 1.9.1's one greedy trajectory reasons past the cap. With the model
  card's sampling, how the unit serves it, 5 of 5 runs read 10 of 10, both builds alike (`measured-here`, above).
- **Inkling 2 Mini, decode at 4k -8.1 %** on the Arc Pro B70 (63.9 against 69.5 t/s, greedy, against the 1.8.x
  production build), with the DSpark acceptance lower in that cell (the capital prompt 0.37 against 0.49). A separate
  profiled request (`measured-here`, B70, unitrace device time: a 1,024-token decode at the model card's sampling)
  shows a verify step costing 4.8 % more kernel time (35.68 against 34.05 ms): an f32 copy kernel takes a slower path
  on the new llama.cpp base (+1.22 ms a step), and a Hadamard rotation (FWHT) the 1.8.x build does not run adds 0.40
  ms a step. Kernel time a token is level there (20.45 against 20.52 ms) because that request needed fewer verify
  steps (0.573 against 0.603 a token). The -8.1 % is not located yet; the work is in 1.9.2.
- **Inkling 2 Mini and a 4,000-token budget:** at effort none Inkling reasons past the acceptance harness's 4,000-token
  cap, 0 of 10 on 1.9.1 and the production build alike (pre-existing, a budget limit); the task needs 16,000 tokens
  for this model.
- **Two decode DOWNGRADE keys on Inkling 2 Mini**, pre-existing: `MUL_MAT f32 k=16 cols=16+ generic` (48 a verify
  step) and `SSM_CONV_ADD chain not-adjacent` (16 a verify step); the production build has them at the same rate.
  Accepted since the Inkling bring-up. Their price (`measured-here`, unitrace device time, B70): MUL_MAT f32 k=16 on
  the generic path 0.69 % of Inkling's decode device time, the conv chain 0.10-0.28 %.
  Pre-existing since 1.8.x, accepted, measured at no more than 1 % of decode; a fix is planned for 1.9.2.
- **The census tool's FDINFO row** is empty: fdinfo shows no device memory for any process on the test host's
  driver. That is a defect of the measuring tool, not of arcint.
- **1.9.0's accepted losses stay open:** no change in 1.9.1 aims at the agent's prefill (-2.5 % at 4k, -1.9 % at 32k
  against 1.8.4) or Flash-Next's prefill at 32k (-20.6 %, the MTP head's prompt-time work). The agent measures level
  against 1.9.0. Flash-Next on the release build against its production build (`measured-here`, Arc Pro B70
  uncapped, the same window): the same answers, the CSV task 10 of 10 (production 8 of 10, card sampling, three runs,
  the lowest score), the expert misses on the CPU on all 48 layers; decode at 4k 41.6 against 35.6 t/s (+16.9 %),
  prefill at 32k 656 / 666 against 806 / 816 t/s (-18.5 %, the accepted loss).

## 1.9.0 — 2026-12-07

The llama.cpp pin moves from `3e4dfa8` (2026-10-15) to upstream `74e7f44` (2026-12-03), with the series ported
onto it patch by patch and re-exported in series order; Qwen4-35B-A3B serves with its own chat template (minja
gains Jinja's `sort` filter); two kernel patches take the 9-15 column products that fell to the generic GEMM
(0400 for f16 / bf16 weights, 0401 for f32 weights of 257 to 1,024 rows); a lane whose prefix cut is refused says
so in one log line. 1.9.0 refuses Inkling 2 at load (Read first). The development entries after this section's
evidence (from "Grouped expert verify" on) landed after 1.8.4 and are part of this release. The series is 235
patches (229 on development before the move, 196 in 1.8.4). Patch 0350 carries, besides its Qwen4 rule tests, port content of earlier patches that the re-export placed
there, so the series is whole only from 0350 on (the patch README says what). The units are the operator's.

**Runtime dependency:** llama.cpp `74e7f44` (ggml-org/llama.cpp, 2026-12-03; the GitHub tarball's sha256
`f87b6d9bc75ff26a60f706751634f5409c9aea9551499b9421fb1585bb611898`) with `contrib/llama.cpp/patches` applied in
byte order (`apply-series.sh`), compiled into arcint; the host needs the OpenCL ICD loader and Intel's compute
runtime. Tools and libraries built against the 1.8.4 tree's headers must be rebuilt from this tree. The
`arcint-imggen` and `arcint-stt` recipes keep their own pin (`3e4dfa8`); they are not part of this move.

**Read first — what changes with no switch set:**
- **Inkling 2 is not supported in 1.9.0.** arcint refuses the `inkling2` and `inkling2_loop` architectures at load,
  before anything is allocated: `start refused: Inkling 2 is not supported in 1.9.0 (new llama.cpp base); use arcint
  1.8.4`, exit 1, nothing held on the card (`measured-here`, the release build: refused in 4 s on the Arc Pro B70, in
  2 s on the Arc Pro B60). Why (`measured-here`, Inkling 2 Mini IQ4_NL, Arc Pro B70 uncapped, 275 W, 2k tokens): on
  this llama.cpp base the attention takes the dense bias path with `GGML_OPENCL_FA_PORT` on and off alike. With 0353
  the graph builds, but it reserves 51,219 MiB of compute buffers and reads a mean KL of 0.3367 nats against the CPU
  base with the same top-1 token 79.29 % of the time, where the 1.8.x production build reads 0.0083 nats and 96.68 %;
  the numbers are identical with the port on and off. Without 0353 the graph reserve aborts in `ggml_reshape_4d`.
  That is far outside the answer-level bar, so the release refuses the model instead of serving wrong answers.
  **Keep Inkling 2 on 1.8.4 until 1.9.1.** The Inkling 2 Mini work in this section (the 0206 fix below, the
  development entries after 1.8.4) takes effect when 1.9.1 serves the model again.
- **The engine is upstream's of 2026-12-03.** Three patches left the series because upstream now carries the
  mechanism: 0135 (the expert weight scales load generically), 0216 (the DSpark markov context), 0240 (the OpenCL
  ARGMAX kernel: upstream's takes the node now, and 0240's `GGML_OPENCL_ARGMAX=0`, which left it to the CPU, is gone
  with it). Upstream removed `GGML_OP_ADD1`,
  `DIAG_MASK_INF` and `DIAG_MASK_ZERO` and added `TOP_K_MASK`, `SLEEP` and `SIGMOID_BACK`, so every op after `ADD`
  is numbered one lower: graph exports written on 1.8.4 carry the old numbers, and the Fusionator's op map follows
  the new set (the three new ops opaque).
- **IQ3_XXS, IQ1_M and IQ4_XS stay in GGUF blocks on the card** (0000-02). Upstream flattens them at `set_tensor`
  into planes of its own; the kq kernels read them as stored, so the upstream branches stay off for those types.
  Without this every MUL_MAT of the three types was NaN / inf on the card (Qwen4-35B-A3B's UD-Q4_K_M file holds 16
  IQ4_XS expert tensors).
- **The FA kernels take one kernel object per pattern of NULL buffer arguments** (0296a and the sites folded into
  0296). On the Arc Pro B70 the runtime faulted or hung when a call passed NULL where the same kernel object had
  bound a since-released temporary. No path, kernel or result changes.
- **9-15 column products no longer print a DOWNGRADE line** for f16 / bf16 weights (0400: two launches of the
  8-column nc / ksplit kernel) and for f32 weights of 257 to 1,024 rows (0401: one launch of the f32 GEMV). Those
  keys leave `/props` `downgrades`; 1.8.4's known DSpark key (`MUL_MAT bf16 k=2304 cols=5-15 generic`) is one of
  them. f32 weights at 16 and more columns still take the generic path.
- **A refused prefix cut prints one WARN line** on the slot channel: `prefix reuse refused: lane N, cached C
  tokens, common prefix P, reason R, re-prefilled K tokens` (R: `seq_rm refused`, `swa window trim incomplete` or
  `speculative seq_rm refused`, then `no checkpoint`, `checkpoint at N` or `checkpoint cut refused`). The path the
  request takes is unchanged; a turn that resumes from its checkpoint prints the line too.
- **Chat templates may call `sort`** (Jinja2's do_sort semantics with its documented departures pinned in the
  tests); `sort` and `float` are reserved template-context keys. Qwen4-35B-A3B's own template rendered nothing
  before: every chat request was a 400 (`Value is not callable: null at row 131, column 79`).
- **mtmd's audio generation pipeline** is built by `init()` and checked with `valid()` on this tree; a context
  that cannot run it answers with an error instead of building a pipeline around a null handle.

**Card evidence** (`measured-here`, Arc Pro B70 uncapped, the default limit of 275 W, unless named otherwise):
- The port: MUL_MAT / MUL_MAT_ID mxfp4 180 of 180, GATED_DELTA_NET 120 of 120; MUL_MAT of the three IQ types 198 of
  198, MUL_MAT_ID 35 of 36 (the one left is the skipped-id case, which the kq MUL_MAT_ID kernels fail for every type,
  q4_K, iq4_nl and q8_0 too: not a layout defect); FLASH_ATTN_EXT 3,654 of 3,654, rc 0, no fault; ARGMAX 11 of 11,
  TOP_K 540 of 540 (0241 sets the ordered top-k's own twelve kernel arguments; the stock host path sets fifteen on
  this tree, an abort), the argmax scheduling test green in every mode.
- 0206 (Inkling 2 Mini's depth mix): its column read assumed the 3e4dfa8 orientation of `mix()`; on this tree every
  mix with more than one query read wrong values until the fix. Inkling 2 Mini IQ4_NL, 2x128 tokens: chain
  perplexity 13,969.08 before and 1.0999 after on the card (the depth-mix op 1.1009, one-token decode 1.0981
  against 12,520.99); on the CPU 12,047.9 before and 1.0965 after. 1.8.4 was not affected (its pin had the old
  orientation). The release refuses Inkling 2 (Read first), so the fix takes effect with 1.9.1.
- 0400: 108 of 108 cases right against the CPU with and without the patch; the red build fails exactly the 84 cases
  at 9-15 columns and passes the 24 at 8 and 16; the six shapes run 2x to 25x faster at 9-15 columns (median of three
  interleaved rounds), level at 8 and 16 (0.995 to 1.022).
- 0401: 85 of 85 cases right with and without the patch; the red build fails exactly the 21 cases at 9-15 columns;
  at 9-15 columns the 512-row router 10x to 15x faster and the 1,024-row shape 5x to 8x, level at 1-8 and 16-17
  columns and on the 256-row router the rule does not take. The router runs once a prompt (the Flash-Next MTP
  head's, at prompt time), so its value is the removed DOWNGRADE key, not a decode speed-up; no t/s claim.
- Qwen4-35B-A3B (UD-Q4_K_M, MTP 3, KV q8_0, 262,144 cells, the card's sampling row), a pre-release build of this
  series (before the 0241, 0295 and 0206 fixes and the test corrections; exploratory, not the release proof): 42 of
  42 layers on the card, no op on the CPU but the host input-layer lookups (placements), 0 DOWNGRADE lines; the
  capital and three more answers right; the needle right at 200,000 of 240,000 tokens; the CSV acceptance task 10
  of 10; MTP acceptance 66.3 % (547 of 825) over two turns, decode 64.4 / 63.8 t/s; prefill about 1,530 t/s at
  4k, 1,512 at 8k, 1,250 at 32k; a second turn restores its checkpoint (41 of 45 prompt tokens cached) and a third
  turn after an 8,307-token prompt hits 8,290 cached tokens: no re-prefill, the same shape as 1.8.4's Flash-Next
  unit; the sparse-attention indexer runs.
- 0353 (the FA port's fallback table keeps the dense layout): Inkling 2 passed the port slot a permuted copy of its
  indexed-bias table, so the dense fallback of a refused port op gathered rows of the wrong count and the graph
  reserve aborted in `ggml_reshape_4d` (`measured-here`). With 0353 the graph builds on the card; what it then
  computes is the wrong dense bias path of Read first, so the release refuses Inkling 2 at load and 0353 stays in the
  series for the attention port of 1.9.1. `test-backend-ops` carries a device-free check of the fallback chain on
  both layouts (`GGML_TEST_FA_PORT_DENSE=1`; its red, `GGML_TEST_FA_PORT_DENSE_RED=1`, fails the row count; `code`).
- 0354 (record replay creates no `rs_rep_n`): on this base upstream's own delta-net replay adds the graph input
  `rs_rep_n` whenever MTP is on; the series' record replay (`LLAMA_GDN_REPLAY=1`) returns before the only op that
  reads it, the graph allocator gave the unread input no buffer, and the first decode aborted in
  `ggml_backend_buffer_get_type` (`GGML_ASSERT(buffer)`): Qwen3.8-27B with MTP and `LLAMA_GDN_REPLAY=1`, the agent's
  production flags, died on its first request (`measured-here`, the Arc Pro B70). With 0354 the abort is gone
  (`measured-here`, the B70, a release candidate) and the agent's census below runs those flags on the B60. The text
  cell `tests/python/test_gdn_replay_rep_n.py` is red without the patch (2 of 7 FAIL) and green with it. Without
  `LLAMA_GDN_REPLAY` the graph and its inputs are unchanged. One served pair, the series' record replay against
  replay off: 72.7 against 71.7 t/s, MTP acceptance 58.5 % against 59.9 % (one pair, no speed claim).
- The op suites (`measured-here`, `test-backend-ops` of the release tree, every op family in a process of its own):
  part a 9,550 cases, 9,494 OK, 56 FAIL; part b 9,825 cases, 9,818 OK, 7 FAIL; four families aborted. Against
  v1.8.4's suite on the same card three were new regressions, each now fixed by a patch:
  - 0403: ARGSORT in descending order, and with it TOPK_MOE (`ggml_argsort_top_k`), hit the ordered top-k's assert
    at the first case: 0245's block sits in `ggml_cl_argsort` on this base and read the sort order (1 = DESC) as the
    ordered top-k flag. ARGSORT now runs the stock argsort kernel for both orders. v1.8.4 passed ARGSORT DESC up to
    1,024 elements and 426 TOPK_MOE cases. The served MoE routers take the fused top-k path and never reached the
    assert (the census: no abort).
  - 0404: SILU on f16 aborted at its first case (`clSetKernelArg` -49: the base's f16 kernels take four arguments
    and the host sets five, and they lack 0072's tail exit), UNARY_SCALE_FUSION with it. `supports_op` takes SILU in
    f32 only, as v1.8.4 did (it declined f16 SILU).
  - 0405: SCALE on f16 wrote past `dst` (a sentinel mismatch: no tail exit, the launch rounded up to a whole
    work-group). `supports_op` takes SCALE in f32 only; the served graphs scale f32.
  - Re-run on the release tree, OK / FAIL: SCALE 9 / 0, SILU 7 / 0, UNARY_SCALE_FUSION 15 / 0, ARGSORT 49 / 0,
    TOPK_MOE 694 / 10; every family reaches its end. v1.8.4's 74 MUL_MAT_ID failures (mxfp4 among them) are gone in 1.9.0.
  - Open for 1.9.1, new coverage of the 74e7f44 suite that no served model takes: ADD with an f16 and an f32
    source at the tolerance edge (1.33e-7 against 1e-7); MUL_MAT_ID (54 cases) and MUL_MAT_FUSION (4) with skipped
    ids (`skip=1`, id -1); an f16 SCALE kernel (declined meanwhile, 0405); TOPK_MOE with expert groups
    (`n_expert_groups` > 1, all 11 of its failures; the served models carry no expert-group count, `code`).
    DYN_CONV_TWIN, CONV_DIRECT_TWIN and GDN_REPLAY have no OpenCL cases in `test-backend-ops`; their model paths are
    card-proven in their own entries.

**Release census** (`measured-here`, the release build, 2026-12-07; power uncapped, the default limit: 275 W on the
Arc Pro B70, 200 W on the Arc Pro B60; the kernel-fault count did not move in any window, 0 new faults):
- **Qwen4-35B-A3B** (UD-Q4_K_M, MTP 3, KV q8_0, 262,144 cells), Arc Pro B70: no op on the CPU in any phase (the
  load, a 1.5k prompt, decode, a 32k prompt) but the host input-layer lookups (three GET_ROWS, placements); 0
  DOWNGRADE lines, `/props` `downgrades` empty. The capital and three more answers right; the needle right at
  100,000 of 120,000 tokens; the CSV acceptance task 10 of 10. MTP acceptance 72.4 % (911 of 1,259) over two turns;
  greedy decode 79.0 t/s with MTP and 72.9 without (1.08x), 75.3 at 4k; prefill 1,529 / 1,558 t/s at 4k and 1,253 /
  1,259 at 32k (two runs); the CPU's share 0.29 % of prefill time and 0.04 % of decode. No KL row and no speed pair:
  the model is new in 1.9.0, so there is no baseline arm; its gate is the answers, the needle and the task
  (operator).
- **Qwen3.8-Flash-Next** (IQ3_S, the production unit's flags), Arc Pro B70, against the production unit's binary
  (the 1.8.4 line with later development) in the same window: the answers 4 of 4 and the CSV task 10 of 10 on both;
  the needle right at 64,000 of 80,000 tokens; MTP acceptance 83.9 %. No op on the CPU but three GET_ROWS
  (placements); the expert misses run on the CPU by design (48 of 48 layers). Decode at 4k 40.6 against 37.1 t/s
  (+9.4 %); prefill at 4k 445 / 577 against 482 / 643 t/s (-9.1 %, inside the run-to-run spread of 28.6 %); prefill
  at 32k 639 / 651 against 808 / 817 t/s (-20.6 %, spread 2.0 %: a loss, accepted below). One DOWNGRADE key, at
  prompt time only: `f32 k=2560 cols=16+` (the MTP head's router), about 88.6 ms of a 4k prompt (about 1.1 % of its
  prefill) and about 705.7 ms of a 32k prompt (about 1.4 %), extrapolated linearly from the widest measured case (17
  columns). The CPU-miss path: decode 37.5 / 40.4 t/s with the misses on the CPU against 17.7 / 18.3 without.
- **Qwen3.8-27B agent** (the production unit's flags: MTP 5 with the draft vocabulary, `LLAMA_GDN_REPLAY=1`, KV
  q8_0:q4_0, 262,144 cells), Arc Pro B60: 0 DOWNGRADE lines; device memory 22,990 of 24,480 MiB; the answers 4 of 4;
  the CSV task 10 of 10; MTP acceptance 52.4 %; the second turn finds 1,575 of its 1,609 prompt tokens cached. KL
  against the registered CPU bases, identical to the 1.8.4 package's: 0.001865 nats and the same top-1 token
  99.169 % of the time at 2k, 0.001632 nats and 99.133 % at 32k. Speed, from a release candidate with the same code
  paths on the Arc Pro B70 against the 1.8.4 package in the same window: decode at 4k 70.5 against 59.7 t/s
  (+18.1 %); prefill at 4k 1,274 / 1,279 against 1,305 / 1,312 t/s (-2.5 %), at 32k 1,161 / 1,159 against 1,183 /
  1,181 (-1.9 %), spread 2.0 % (accepted below); the needle right at 80,000 of 96,000 tokens there.
- **Inkling 2 Mini:** refused at load (Read first).

**Accepted losses** (operator; both to be fixed in 1.9.1):
- The agent's prefill: -2.5 % at 4k and -1.9 % at 32k, for +18.1 % decode at 4k.
- Flash-Next's prefill at 32k: -20.6 %. The cause is located (`measured-here`, the B70): with MTP off the release
  prefills 32k at 821.8 t/s, the production binary's level, with MTP on at 632.3. The loss sits in the MTP head's
  prompt-time work (at most 23.1 % of a 32k prefill); the prompt-only `f32 k=2560 cols=16+` key above is a small
  part of it (about 1.4 %).

**Known follow-ups** (the README's list carries them):
- Inkling 2 (refused in 1.9.0; for 1.9.1): the attention path on the new base (Read first). Known issue for its
  DSpark drafter (the report in GitHub #11; not measured here): "Inkling 2 DSpark: the unsloth
  dspark-Inkling-2-Mini-Q8_0 drafter keeps its markov/joint weights in NVFP4; on OpenCL that lookup runs on the CPU
  and the drafter is slower than none. Convert the drafter with tools/inkling2_dspark_to_gguf.py (F32 markov
  weights) instead. (GitHub #11)"
- KL references for Qwen4-35B-A3B and Qwen3.8-Flash-Next against a CPU base are not on record for this tree; their
  gate here is the answers, the needle and the acceptance task.
- The tools block's key order: arcint writes a request's tool definitions with their keys sorted (nlohmann::json),
  so a template that renders the tools sees them in another key order than transformers' render of the client's
  dict. The model gets the same tools; the rendered bytes differ from the reference's.
- f32 weights at 16 and more columns still take the generic path: on Flash-Next the prompt-only key `f32 k=2560
  cols=16+`, priced in the census (about 1.1 % of a 4k prefill, 1.4 % of a 32k one).
- The accepted losses above and the op suite's open items (the card evidence above), all for 1.9.1.
- `GGML_OPENCL_ARGMAX=0` left with 0240 (`code`): no switch keeps ARGMAX on the CPU now; whether upstream's
  kernel keeps the CPU's tie rule is not measured here.

**Landed on development after 1.8.4, part of 1.9.0:**

The release refuses Inkling 2 at load (Read first), so the entries below that describe Inkling 2 Mini work take
effect when 1.9.1 serves the model again; their card rows were measured before the pin move.

**Grouped expert verify, opt-in** (`GGML_OPENCL_KQ_ID_GROUP=1`, default off; patches 0251-0256). A
MUL_MAT_ID call of 2 to 8 rows (a speculative verify) runs each routed expert once per group of rows that
picked it, instead of once per (row, expert) pair; the per-pair matvec body is kept, so the sums and their order
are today's. `GGML_OPENCL_KQ_ID_GROUP_MIN=2..8` sets the smallest row count that takes it (default 4). An
invalid value of either switch prints one line a process and is ignored. Off, nothing changes.

- Correctness, card-proven on the Arc Pro B60 uncapped (the default limit, 200 W): the verify cases with the arm 75 of 75 OK and without it
  29 of 29; the MUL_MAT_ID suite subset of 293 cases gives the same OK / FAIL set with and without it; the
  deliberate mutant (the last pair of a group skipped) fails exactly the cases its rule predicts (49 of 66 at
  minimum 2, 13 of 36 at minimum 4); the verify-shape replays from Inkling 2 Mini's graph 8 of 8.
- Speed, so far: op rows (one run an arm) arm / today 0.93-0.99 for IQ4_NL, 0.795-0.996 for Q8_0 down
  (the larger the shared groups, the lower). Served Inkling 2 Mini (IQ4_NL, Q8_0 experts in layers 20-23) with DSpark width 3; its depth, KV precision and power cap are not recorded: ONE pair, per verify step
  -2.4 % and -2.6 %, no standard error yet. No speed claim is made until three or more served pairs with their
  standard error are measured; the arm stays opt-in until then.
- Not yet measured: the KL row against the CPU base, the Arc Pro B70 (Flash-Next), micro-batch 1.

**KL capture: the base arm is forced CPU-only, with device proof** (`tools/kld_capture.py`). The one launch the
tool makes, the reference `llama-perplexity` capture, now runs with a fixed environment block,
`GGML_OPENCL_DEPTH_MIX=0 GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0`: a caller's value for one of the three
that is not the exact text `0` is refused (exit 3), never overridden. Before the launch the tool runs the reference
binary's own `--list-devices` once and refuses (exit 3) a binary that lists a non-CPU device, or whose listing it
cannot read; the command carries `-ngl 0 --no-op-offload`, and the manifest records the block (`base_env`) and the
judged listing (`base_devices`). `--dry-run` checks the environment, skips the device probe and says so. A capture
made before this change is not re-judged: its manifest has neither key. Shown so far by the tool's unit tests with
a stand-in binary (48); the run against the real reference binary on a card host is owed.

**Responses continuations are built from the model's own ids** (`previous_response_id`). A stored Responses turn
now keeps the ids of the prompt it served and the id of every token it emitted (text mode and token mode,
streamed and not; until now a stored turn kept no ids). A continuation serves the stored prompt's ids, then the
stored turn's output ids, then the rest of its own render tokenized on its own, so a word the model sampled as a
split the tokenizer would not produce (the miss 1.8.2 left) no longer costs the next turn its prefix cache. This
holds when every piece of the stored turn kept its token id (a stop sequence that cuts a token leaves a part
without one), no reasoning block was dropped by `truncation: "auto"` in either turn, and the new render starts
with the stored prompt and the emitted text byte for byte; otherwise the turn is tokenized whole as before, and
the first fallback of each reason prints one INFO line a process:
`continuation re-tokenized, stored output ids not used: <no-ids|truncated|render-differs> (previous_response_id <id>); logged once a process for this reason`.
A continuation whose served ids reach the lane's context gets the same 400 as an overflowing render. The request
field `arcint.return_output_ids` (a boolean, with `arcint.v: 1`; anything else is a 400) adds
`arcint.output_ids_stored` to the terminal resource (`response.completed`, `response.incomplete`, the non-streamed
body): true when the turn was stored with complete ids. With `true` it also adds `arcint.output_ids`, the turn's
ids, or `null` when they are not complete. Without the field every body is byte-identical, token counts of a spliced continuation aside (`input_tokens` /
`cached_tokens` may differ). A stored entry's bytes
now count its prompt ids, its output ids (4 bytes an id) and its output text, so under the same
`--responses-store-bytes` (16 MiB a lane) fewer long turns stay: a 100,000-token prompt's entry retains about
400 KB more than before.

- Shown so far (`measured-here`, the unit tests, no card): the sixteen continuation cases green and the unit
  runner's 1,193 cases green; fourteen red builds, each failing exactly the cases its rule names (15 of the 16
  cases are failed by at least one; the entry-without-ids case is a control).
- On the card (`measured-here`, the B60 uncapped (the default limit, 200 W), served Inkling 2 Mini, a fresh unit): two-turn continuations
  with `arcint.return_output_ids`, one streamed and one non-streamed with a reasoning-bearing first turn: the
  second turn's cached tokens equal the first turn's prompt plus output exactly (26 + 50 = 76, 32 + 55 = 87),
  `arcint.output_ids` holds the first turn's output tokens, no fallback line, the answers right. A first turn cut
  by `max_output_tokens` (status `incomplete`) is not re-rendered byte for byte, so its continuation takes the
  `render-differs` fallback (logged once) and is re-tokenized as before.
- Card row owed: the non-streamed continuation of the re-tokenization class this item is for (a German first
  answer with ' welches'), with a cap that lets both turns finish; until it is green the item is not in a
  production unit or a release.

**Conv + residual add fusion, opt-in** (`GGML_OPENCL_FUSE_CONV_ADD=1`, default off; patches 0260-0262). Inkling 2
Mini's short convolution ends with `SSM_CONV`, its reshape, the add of the residual and a scale. For a conv without
dynamic taps on a single stream the add now runs in the conv kernel's store, one launch and one pass over the conv's
output fewer a call; the scale stays its own node and its own kernel. `1` turns it on (since the conv tail below,
any on word of the Inkling switches' text rule). A match the rule refuses runs the chain as before and says why once
a reason. Off, nothing changes.

- Card evidence (`measured-here`, the B60 uncapped (the default limit, 200 W)): the twin cases of `test-backend-ops` (the fused form against
  the chain it replaces, bit-equal halves in one run) green with the switch unset and with it on; the red kernel
  case (`-DSSM_CONV_ADD_RED=3`) red by its rule; a build of the fused program made to fail refused `not-built`, as
  specified; KL against the CPU base the same on and off at 2k and at 32k; served, the arm on and off answered right,
  the one pair inside the run-to-run spread. The served log does not prove a fused launch: nothing counts them, the
  DOWNGRADE counters read `not-adjacent` 4,672 (the dynamic-tap convolutions) and `alias` 0, so whether the in-place
  launch ran on the served graph is unproven. No speed claim; the arm stays opt-in.

**Inkling 2 Mini: the code defaults are the production unit's** (patches 0263, 0268, 0269, and arcint's
`--llama-swa-window`). With nothing set, Inkling 2 Mini now runs what its unit sets: `GGML_OPENCL_LOOP_CONTROL`
reads as `f32`, `GGML_OPENCL_DEPTH_MIX`, `GGML_OPENCL_FA_PORT` and `GGML_OPENCL_FA_PORT_SPLIT` read as `1`, and the
sliding-window layers get the window-sized cache of `--llama-swa-window`. Only the unset case changes: every text
a switch is set to keeps its 1.8.4 meaning, `0` or `off` turns a switch off, and the new `--no-llama-swa-window`
keeps the library's full-size cache. The window cache is the default for Inkling 2 Mini only; every other model's
cache, prefix reuse and checkpoint memory are as they were, and no other model's graph code reads one of the four
switches. `GGML_OPENCL_Q8_2D` stays opt-in. The load line names who decided: `(the Inkling default;
--no-llama-swa-window turns it off)` or `(set by --llama-swa-window)`. Dory's `--llama-dory-kv last_loop` is refused
only with the flag itself, never by a default. The three readers of `GGML_OPENCL_FA_PORT` (the model, the graph
inputs, the OpenCL backend) and the split's reader now go through one pure function each, so they cannot disagree
on a default.
- `measured-here`, 2026-11-29, Arc Pro B60 uncapped (200 W), the unit's flags, K q8_0 / V q4_0, ubatch 1,024; each
  switch on against off with the others on. KL against the CPU base, on minus off, mean KL / top-1 agreement: at
  2,048 tokens (6 chunks) the loop controller +0.00005 nats / -0.23 pt, the depth mix -0.00053 / +0.24, the port
  with its split -0.00028 / -0.15, the window cache 0.00000 / 0.00; at 32,768 tokens (1 chunk) +0.00014 / +0.01,
  +0.00019 / -0.01, -0.00008 / -0.10, -0.00017 / +0.06. All inside the answer-level bar (0.03 nats, 1 point). The
  unit's arm itself: 0.0083 nats and 96.68 % at 2k, 0.0153 nats and 96.69 % at 32k.
- Speed, served, two alternating pairs an arm, DSpark width 3, greedy. Prefill at 32k, on against off: the depth
  mix 1,048 against 861 t/s (+21.7 %), the port with its split 1,048 against 850 (+23.4 %), the window cache 1,048
  against 956 (+9.6 %, both at 36,864 cells: without the window cache a 262,144-cell start does not fit the 24 GB
  card), the loop controller 1,048 against 1,009 (+3.9 %). Per verify step of decode: the loop controller 48.5
  against 55.7 ms at depth 0 (-13 %) and 62.8 against 70.0 ms at 32k (-10 %); the depth mix -23 % and -18 %; the
  window cache -36 % at 32k; the port level (it acts on prompt batches).
- What did not improve: with the loop controller on, greedy decode at depth 0 read 45.5 against 49.9 t/s (-8.7 %).
  The step is faster (above); on that greedy text the drafter's acceptance was 41 % with it on against 60 % off, so
  a step yielded fewer tokens. At 32k the same pair reads 41.1 against 38.1 t/s (+7.8 %).
- The price of the window cache as a default: a prefix cut below the window resumes from a checkpoint or prefills
  again. In two agent-loop runs on the Inkling unit the re-prefilled share (denominator not recorded) was 0.91 % and 1.53 %; the upper bound
  of that cost was 22.8 s over about 96 minutes, the lower bound 0 (the hybrid's recurrent part restores from a
  checkpoint in either case).
- The agent check is covered: those two agent-loop runs ran on the unit with exactly these switches and the window
  cache set, so the defaults serve no configuration that was not checked.
- KL bases: a CPU reference run of Inkling made with a bare environment now carries the fused depth mix (the CPU
  serves the op) and the port's graph inputs. `tools/kld_capture.py` forces the three graph switches to `0` for its
  base arm and refuses any other value (the KL capture entry), so a base stays comparable with the earlier rows.
- The P185DFLT window's verdict line read "FAIL (answers)" because all 12 greedy 256-token rows in every
  arm, the baseline included, stop before a code fence, which the answer rule then scored as a wrong answer; the
  rule since reads the name anywhere. Correctness rests on the KL rows and the capital: 12 of 12 right.
  So the P185DFLT window ended FAIL (answers) on an answer check that is arm-independent: all arms alike, the
  sampled capital right in every row. A later window (2026-11-30) ran the defaults smoke clean.
- The unset start, on the B60 uncapped (the default limit, 200 W): with nothing set the KL row reproduces the unit's line (0.008307 nats at 2k,
  exactly). Served, one sampled request an arm, unset against all switches off: 54.2 against 81.3 ms a verify step,
  warm prefill 902 against 693 t/s; the off arm ran at 36,864 cells with the full-size cache, the unset arm at
  262,144 with the window cache.
- Not shown: the other served models' graphs node for node on a card, and a served start's load line (the unit
  tests and a source cell stand for both until the next card window).

**2D-block int8 expert GEMM, opt-in** (`GGML_OPENCL_KQ_MM_ID_I8_2D=1`, default off; patches 0264-0267). A prompt
batch's MUL_MAT_ID over IQ4_NL or Q8_0 experts on Intel Xe2 runs on the structure of the dense Q8_0 2D int8
kernel: both operands by 2D block reads, no local memory, the int8 activation packed once a route in the route's
order, two route tiles (64 pairs) a weight decode. The int8 codes and scales are today's; the rounding order may
differ, so the arm is KL-gated. It leaves the reference tile's geometry that the wide tile (0190) follows
(operator, 2026-11-29). Asked together with the 64-pair wide tile it is asked first. A launch it declines runs
as before and says why once a reason; an invalid value prints one line a process and is ignored. Off, nothing
changes.

- Why (measured on the Arc Pro B60): MUL_MAT_ID is 359.5 ms of a 1,013.7 ms 1,024-token chunk of served Inkling 2
  Mini at depth 32,768; the dense Q8_0 2D int8 kernel runs 77.4 TOPS there and the expert tile 11.9.
- Checked without a card: the rule's 363 checks green and each of its five mutations red on the checks it names;
  the program compiles for the card's target in five variants at 256 GRF with no spill, no retry and no call;
  the kernels of the programs that share its helper text are unchanged, 169 of 169.
- Card evidence, on the B60 uncapped (the default limit, 200 W), served Inkling 2 Mini. KL against the registered CPU bases, the same with the
  arm on and off: 0.008307 nats / 96.676 % top-1 at 2k, 0.015284 nats / 96.686 % at 32k. Served prefill at 32k,
  two pairs: 1,048 and 1,046 t/s off, 1,098 and 1,094 t/s on (+4.6 %). Decode per verify step: level. MUL_MAT_ID in
  a 1,024-token chunk: 367.5 -> 324.3 ms. The op screen: 1.23x over 20 cases.
- Also run on the card (`measured-here`, the B60 uncapped (the default limit, 200 W)): the 40 op cases with the arm off and with the arm on under
  `GGML_OPENCL_BOUNDS=1`, both green; a random-data dry run (16 cases, the bounds check on); the RED-4 mutant red
  by its rule (the option reached the program); Inkling 2 Mini's exported MUL_MAT_ID graph-op rows replayed with
  the arm on, green; the not-i8 refusal and the ignored value `=2` as specified; served requests with 24-row and
  9-row prompt tails answered right with the arm on; the served logs carry both TAKEN `path=id2d` lines (IQ4_NL
  and Q8_0).
- Not run: the two-lane check. It is owed before the arm can become a default; the arm stays opt-in.

**Inkling 2 Mini: one text rule for the four switches** (patches 0274, 0275). `GGML_OPENCL_DEPTH_MIX`,
`GGML_OPENCL_LOOP_CONTROL`, `GGML_OPENCL_FA_PORT` and `GGML_OPENCL_FA_PORT_SPLIT` now read their text through one
parse in ggml, at every place they are read (the model's graph, the graph inputs, the OpenCL backend): `1`, `on`,
`true`, `yes` are on; `0`, `off`, `false`, `no` are off; a mode word of the switch keeps its meaning (the depth mix's
`nofold`; the loop control's `f32`, `bf16`, `f32-t2`, `f32-prompt`, `f32-onewg`, `all-layers`); letter case never
matters, nothing is trimmed. Any other text, the empty one included, prints one line a switch a process,
`ggml: <NAME>=<text> is not a value of this switch (<its values>): the unset value is used (<the default>)`, and
then runs exactly what the unset switch runs. `GGML_OPENCL_FA_PORT_SPLIT_FORCE` keeps its own parse. What reads
differently from the defaults entry above, whose set texts were 1.8.4's:
- `GGML_OPENCL_LOOP_CONTROL`: a text that is not a value ran the chain after a line from the model and one from the
  backend; it now runs `f32`, the unset value, after the one line. `on`, `true` and `yes` were such texts and now run
  `f32` without a line; `false`, `no` and `OFF` were such texts and are now off without a line; `BF16`,
  `All-Layers` and the other mode words in another letter case were such texts and now keep the word's meaning.
- `GGML_OPENCL_DEPTH_MIX`: `false`, `no` and `OFF` (any case) were on and are now off; `NOFOLD` was on with the fold
  and is now `nofold`; a text that is not a value (`bogus`, `2`, the empty text) was on without a line and is
  still on, now with the line.
- `GGML_OPENCL_FA_PORT` and `GGML_OPENCL_FA_PORT_SPLIT` read `atoi` before: `on`, `true` and `yes` (any case) were
  off and are now on; a text whose `atoi` is 0 and that is no off word (`x`, `bogus`, the empty text) was off and is
  now on after the line; a number other than `0` and `1` (`2`, `-1`, ` 1`) was on and is still on, now with the line.
- The two old loop-control lines (`... is not a value (0, off, 1, ...): the chain is emitted` and
  `ggml_opencl: ... the arm is off`) are gone.
- Shown so far (`measured-here`, the recipe host, no card): the parse cell 523 of 523 checks, the site cell (the
  model's reader sites and the graph inputs' reader, through the CPU graph) 17 of 17, the source cell 10 of 10, and
  each red arm of the parse red on the rows it names.
- On the card (`measured-here`, the B60 uncapped (the default limit, 200 W), served Inkling 2 Mini, four fresh processes: every switch `on`;
  `OFF`; mode words and non-values mixed; every switch `bogus`): the TAKEN lines of the OpenCL backend's five reader
  sites and the model's follow each word's meaning, one WARN a switch a process for a word that is not a value, the
  answers right. With every switch unset the 2k KL against the registered CPU base is the unit's line (0.008307 nats,
  96.676 % same top-1).

**The Fusionator trace, opt-in** (`GGML_OPENCL_FUSIONATOR_TRACE=<file>`, default off; patches 0276-0279). A served
request can say what its device ran. The OpenCL backend adds device timestamps to its queue and measures the card once
(a 1024 MiB read, 10000 minimal launches); the file then holds one record per graph node - its name, its inputs by
tensor id, its kernel, its device time (`device_us`, or null with the reason it has none) - plus the run's facts in the header; the
ubatch's rows and position are fields of the graph's first node. Off, nothing is read, measured, set or written. Each record's `step` is the graph index of its own phase - the
phase named by the producer, not the number of rows a batch happens to carry - and the wait that closes a traced graph
is the trace's own, so a traced request pays a host wait no untraced request sees.

- Fixed first (`code`): the tests are their own commit - the rule driver's 133 checks, its mode that names a phase per
  call, the writer's path driven
  through the binary, the structure of the two files read from the source, the launch comparison, and the export tool's
  structure-only mode - and the implementation is what turns them green.
- Shown so far (`measured-here`, the recipe host, no card): the package's 71 tests pass with the four trace tests among
  them; a test of another switch keeps the three lines it pins, byte-identical; each red arm is red on the rows it names.
- On the card (`measured-here`, the B60 uncapped (the default limit, 200 W), served Inkling 2 Mini at the unit's line): with the knob unset no
  trace line and no file, the same launch count for every kernel name as the build without the trace, the answers
  right; with the knob set, every launch the independent launch counter saw is named in the trace (58 kernel names,
  none differs; 0 unattributed), the probe reads 445.1 GB/s (98 % of the card's 456) and 2.28 us a launch, and the
  traces of prefill, verify and decode validate (32,147 and 31,201 records), each phase's steps from the skip index.
  The two kernel-name counts of this work measure different things: 58 is the number of distinct names the
  independent launch counter (an LD_PRELOAD library) saw in the completeness run (64 prompt tokens, 16 generated,
  the drafter off), every launch counted and a copy or fill named by its command; the trace of that run names the
  same 58 when every launch is counted, and 50 when only each node's first launch is. 60 is the number of distinct
  first-launch kernel names per node (the records' `kernel` field) over the two phase traces together (3600-token
  prompt, 32 generated, the drafter on: 50, off: 48); counting every launch they name 68, eight of them only as a
  later launch of a multi-launch node. Other runs and another count: the two are not expected to agree.
  The mtp-draft phase is not shown on this model (it has no MTP head). A build whose queue is not profiled writes no
  trace at all (the probe refuses), as designed. The writer keeps one record per executed node and nothing from which
  a reader could rebuild an earlier graph.

**The conv tail, opt-in** (`GGML_OPENCL_FUSE_CONV_ADD=tail`, default off; patches 0282, 0283). Item C's fused conv
store now carries Inkling 2 Mini's convolution tail too: the scale behind the residual add (`x * scale + bias`) and,
where the layer adds the result to its stream right after, that add. Of the 176 convolutions item C fuses a graph, 88
end at the scale and 88 at the stream's add; each runs as one launch where item C ran two or three. Each of the three
steps is the chain kernel's own single f32 operation, on a value a run-time zero XOR keeps out of the compiler's
regrouping, so the result is the chain's, bit for bit, by construction. The switch now reads the Inkling switches' one
text rule: `1`, `on`, `true`, `yes` are item C exactly as before, `tail` is item C plus the tail, `0`, `off`, `false`,
`no` and unset are off, any other text prints one line and is off. A stage the rule or the device refuses falls back
one form (without the stream's add, then without the scale) after a `DOWNGRADE` line.

- Shown so far (`measured-here`, the recipe host, no card): the rule cell 64 of 64 checks, each of its refusal terms
  red on its own row when mutated; the CPU controls of the two twins 17 of 17 and 12 of 12 (well-formedness only);
  the offline compile for both Arc Pro targets (B60, B70) without a spill, the plain and item C's programs'
  instructions unchanged, the tail's store exactly the chain's three operations; the package's 71 tests pass.
- On the card (`measured-here`; Arc Pro B60 uncapped (the default limit, 200 W), Inkling 2 Mini IQ4_NL on the unit's line, the build of
  this entry's two patches; Arc Pro B70 uncapped (the default limit, 275 W) for the twins):
  - the twins bit-equal against the unfused chain on both cards (every production shape, the nonzero-bias case, and a
    case where the scale's result has a second reader, as at the 8 attention-post sites); every red build red;
  - the generated ids identical with the switch unset, `1` and `tail` (3 prompts of 128 greedy ids, the first repeated in
    the process), and item C's `1` equal to the build before these patches;
  - launches a graph: `tail` = `1` minus 264 on every one of 327 matched graphs (`1` = unset minus 176);
  - the device time of the affected nodes in the Fusionator trace (6 traced requests an arm): a 1,024-row prefill
    chunk 20.39 ms [20.34, 20.43] with `1`, 16.03 ms [16.01, 16.04] with `tail` (-4.36 ms; predicted -3.6 ms); a
    draft-verify step 0.528 ms to 0.282 ms (-0.246 ms); item C and the tail together against unset -10.96 ms a chunk;
  - served, untraced, 6 alternating pairs: the 1,024-token prompt pass 815.7 ms to 808.9 ms (-6.8 ms, outside the
    spread); the verify step -0.36 ms, inside the spread (no claim).
  This entry left the switch opt-in; the entry below makes `tail` the default.

**The conv tail is the default** (`GGML_OPENCL_FUSE_CONV_ADD`, unset now `tail`; patch 0288). With nothing set, the
OpenCL backend runs the conv + residual add fusion and the conv tail, both entries above. `1`, `on`, `true`, `yes`
keep item C alone, exactly as card-proven; `tail` is the default spelled out; `0`, `off`, `false`, `no` turn both
off; any other text, the empty one included, prints its one line, now ending `the unset value is used (tail)`, and
runs the default. The switch belongs to the backend, not to a model: every model the OpenCL backend loads builds the
two fused programs, and only the shape item C's rule accepts is fused (in this tree, Inkling 2 Mini's short
convolution); elsewhere the graph runs as before, the Qwen gated-delta-net models without a line, an architecture
whose convolution is followed by a reshape or by a bias add after item C's `DOWNGRADE ... op=SSM_CONV_ADD
path=chain` line once a reason. KL against the CPU reference, the switch unset against `0`, one card, one window
(`measured-here`, the Arc Pro B60 uncapped (the default limit, 200 W), Inkling 2 Mini IQ4_NL on the unit's line, the build of
0282/0283 with the switch set to `tail`, which is what unset reads now): 2k 0.008307 nats, top-1 96.676 %; 32k
0.015284 nats, top-1 96.686 %; `0` gave exactly the same numbers, and `tail` equalled `1` on every chunk. The
start-up cost of the default, `tail` against `0`, one cold driver cache and one start an arm (`measured-here`):
Qwen3.8-27B on the Arc Pro B60, its program phase 25.00 s against 29.56 s, the memory after load equal (23,261
MiB), no `DOWNGRADE` line; Qwen3.8-Flash-Next on the Arc Pro B70 uncapped (the default limit, 275 W), its program phase 19.85 s
against 19.65 s, 42 MiB less memory after load, no line for the fusion. One start an arm: the time to listening
moved with the page cache's order, not with the switch.

**The trace's fusion catalogue** (with `GGML_OPENCL_FUSIONATOR_TRACE` only; patches 0289-0292). A trace now says which
fusions the OpenCL backend can make and the state of each in the run, not only the ones that fired: its header carries
`fusion_catalogue` (fusionator-trace 1.1), the node loop's 21 fusions in loop order, each with the op chains its groups
carry, its state (`on`, `off`, or `downgraded` when the settings ask for it and the process cannot make it), the reason
where there is one, and the switch that owns it. The state is read once a process, at the first graph, from the same
fields, switch texts and built kernels the loop's gates read: `GGML_OPENCL_DISABLE_FUSION` turns every fusion off; then
a fusion's own switch; then a kernel, device family or build the process lacks makes it `downgraded`, its reason a
`DOWNGRADE` key and, where the backend already logs one for that condition, that key. On an Intel build with no switch
set (the conv tail the default since 0288), 19 of the 21 are on, `rms_norm_mul_rope` is off (opt-in) and `mul_mat_glu`
is downgraded (its kernels are built for Adreno only). A header with a catalogue says `"1.1"`; without one it is the
1.0 header, byte for byte.
With the knob unset nothing is declared and nothing prints. Why: the Fusionator's analyzer ranked the series' own
opt-in conv + add fusion (0262) first as new work, because a fusion that did not fire left no mark in the trace.

- Fixed first (`code`): the tests are their own commits (0289) - the state rule on every fact (235 checks,
  device-free), the writer's path with the six refusals of a declaration the header cannot carry, the source cells of
  the declaration, the reviewed op map against the ops the applied tree can print, and a developer gate with both
  validators.
- Shown before the conv tail's entries (`measured-here`, the recipe host, no card): the package's 75 tests pass; the
  rule 235 of 235; the written header validates with the 1.0 reader (rc 0, its version warning on top, as a 1.0 reader of a 1.1 file
  must); each of the six red arms is red on the rows it names.
- The conv tail in the catalogue (0292; `code`, `measured-here` on the recipe host, no card): the tail's two fusions
  are declared after `ssm_conv_add`, `ssm_conv_add_scale` (`[SSM_CONV, ADD, SCALE]`) and `ssm_conv_add_scale_add`
  (`[SSM_CONV, ADD, SCALE, ADD]`), and the switch is read as its mode: unset and `tail` the three on; `1`
  `ssm_conv_add` on and the tail's two off (`GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active`); `0`
  the three off (`switched off by GGML_OPENCL_FUSE_CONV_ADD=0`). A conv program that did not build makes them
  `downgraded` with the key the backend prints: item C's, the three (`op=SSM_CONV_ADD path=chain reason=not-built`;
  the dispatch reaches the tail only through item C's gate); the tail's alone, its two (`op=SSM_CONV_ADD_SCALE
  path=conv-add reason=not-built`). The rule 285 of 285 (57 red under the 19-entry rule), the source cells 6 of 6, the
  package's 76 tests; the red arms 21, 22 and 23 on their rows.
- On the card (`measured-here`; Arc Pro B60 uncapped (the default limit, 200 W), a served Inkling 2 Mini request with the knob set; every
  row has a red twin that fails on the same check): the knob unset prints no trace line and keeps every kernel name's
  launch count (on the catalogue's build before 0292, the renumbering being context-only); the default switches list the 21 as above, `ssm_conv_add`, `ssm_conv_add_scale` and
  `ssm_conv_add_scale_add` on and the tail's two with 176 groups each; `1` lists the tail's two off with item C's
  reason and no tail group; `0` the three off; a conv + add program and a tail program made not to build each list
  their fusions downgraded with exactly the key the backend printed; `GGML_OPENCL_DISABLE_FUSION=1` lists every fusion
  off with no fused group; each trace validates with the 1.0 and the 1.1 reader, the 1.1 reader without its
  newer-minor warning. The Fusionator analyzer, run on the default switches' trace, finds the catalogue matched, the
  tail's two entries on with their groups, and ranks no tail chain as new work.

**The dynamic-tap convolutions as one op, opt-in** (`GGML_OPENCL_DYN_CONV=1`, default off; patches 0293, 0294).
Inkling 2 Mini's K and V convolutions on its eight full-attention layers carry input-dependent taps: 16 sites a
graph, each a chain of the conv, four window copies, four products, five adds and the scale (14 launches a site, 224
a graph), which item C cannot fuse (its `not-adjacent` refusal). With the switch on, the model emits one
`GGML_OP_DYN_CONV` a site where the layer's backend declares the op and the shared rule takes the shapes, and the
OpenCL backend runs it as one launch, in a program of its own (`ssm_conv.cl` and its three programs are unchanged).
The op reads the conv's input, its weight and the taps and writes the scale's result; the residual is the conv
input's newest column, so nothing else is read. Each step is the chain kernel's own single f32 operation, in the
chain's order, on a value a run-time zero XOR keeps out of the compiler's regrouping: the result is the chain's, bit
for bit, by construction. The switch reads the Inkling switches' one text rule: `1`, `on`, `true`, `yes` on; `0`,
`off`, `false`, `no` and unset off; any other text prints one line and is off. A layer whose backend does not
declare the op, or shapes the rule refuses, keep the chain after a `DOWNGRADE src=llama op=DYN_CONV path=chain`
line; a node the OpenCL backend refuses runs on the CPU reference after a `DOWNGRADE src=opencl op=DYN_CONV
path=cpu` line.

- Shown so far (`measured-here`, the recipe host, no card): the rule cell 71 of 71 checks; each of the rule's nine
  terms, the switch's two readings, the model's guard and the CPU reference red on their own rows when mutated; the
  CPU reference against the CPU chain at every served row count 9 of 9 (a bound, not bits); the model's site cell 7
  of 7; the offline compile for both Arc Pro targets (B60, B70) without a spill, the store exactly the chain's
  operations, the conv programs' instructions unchanged; the package's 78 tests pass.
- On the card (`measured-here`; Arc Pro B60 uncapped (the default limit, 200 W), Inkling 2 Mini IQ4_NL on the unit's line, against the
  build of the commit before these patches; the twins also on the Arc Pro B70 uncapped (the default limit, 275 W)): the twin bit-equal on both
  cards with the switch unset and on, the red builds red and the break refused; the site cell on an OpenCL layer with
  the op in the graph (4 sites a cell layer); the generated ids identical off and on (3 prompts of 128 greedy ids,
  the first repeated in the process); the trace's device time of the nodes the op replaces, 6 traced requests an arm: a
  1,024-row prompt chunk 6.274 ms [6.263, 6.290] off, 0.907 ms [0.906, 0.908] on (-5.37 ms; expected about -5.4), a
  4-row verify step -0.410 ms, a 1-row step -0.400 ms, the launch check passed; served, untraced, 6 pairs: the
  1,024-token prompt pass 809.4 ms to 802.0 ms (-7.45 ms, outside the spread), the verify step -0.47 ms inside the
  spread (no claim). The switch stays opt-in; a default would take its own KL row and task battery.

**Every conv site as one op in the direct layout, opt-in** (`GGML_OPENCL_DYN_CONV=direct`, default off; patches 0295,
0296). Inkling 2 Mini's short convolutions, 192 sites a graph (the K and V convolutions of every layer, the
attention-post and the FFN-post ones), each read the CONCAT of the conv history and the transposed input, a copy of
every row of the input. With the switch's new mode word `direct`, the model emits one `GGML_OP_DYN_CONV` in the
direct layout a site where the layer's backend declares the op and the shared rule takes the shapes: the op reads the
input and the history where they lie, carries the dynamic taps at the sixteen sites that have them, and at the 88
post sites whose layer adds the residual stream takes that stream as an input (the layer's ADD is then skipped). The
CONCAT stays only as the conv state store's source, in a small form: the history and each sequence's last
`n_rs_seq + 3` tokens (the whole CONCAT at a verify or decode step); the store itself is unchanged. The OpenCL backend
runs the op as one launch, three kernels of one new program (`ssm_conv.cl` and `dyn_conv.cl` are unchanged). Each
step is the chain kernel's own single f32 operation, in the chain's order, on a value a run-time zero XOR keeps out of
the compiler's regrouping: the result is the chain's, bit for bit, by construction. The switch's values: unset and
the off words off; `1`, `on`, `true`, `yes` item C3 alone (unchanged); `direct` in any letter case every site; any
other text one line, then off. A layer whose backend does not declare the op keeps the chain after C3's
`layer-backend` line; a site the rule refuses is built as with `1` after `DOWNGRADE src=llama op=DYN_CONV_DIRECT
path=concat reason=<why>`; a refused stream leaves the op without it and the chain's ADD after `DOWNGRADE src=llama
op=DYN_CONV_DIRECT path=add reason=stream`; a node the OpenCL backend refuses runs on the CPU reference after
`DOWNGRADE src=opencl op=DYN_CONV_DIRECT path=cpu reason=<why>`.

- Shown so far (`measured-here`, the recipe host, no card): the rule cell 125 of 125 checks; each of the rule's 16
  terms, the store source's token count, the mode's two readings, the model's guard and the CPU reference's stream
  and input reads red on their own rows when mutated; the CPU reference against the CPU chain at every served row
  count of the three site kinds 24 of 24 (a bound, not bits); the store's small source against the full CONCAT 36 of
  36 cells, byte for byte; the model's site cell 4 of 4 and item C3's 7 of 7; with the guard dropped on the CPU, every
  site the op and the rollback cells all passed through the real store; the offline compile for both Arc Pro targets
  (B60, B70) without a spill, the three kernels exactly the chain's operations, the conv programs' instructions
  unchanged; the package's 81 tests pass.
- On the card (`measured-here`; Arc Pro B60 uncapped (the default limit, 200 W), Inkling 2 Mini IQ4_NL on the unit's line, against the
  build before these patches; the twins also on the Arc Pro B70 uncapped (the default limit, 275 W)): the twin bit-equal on both cards with the
  switch at `direct` (unset and `1` report the op unsupported, as they must), including attention-post stream sites and short block starts (the window's own cases,
  with inputs every kernel reproduces exactly); the red builds red and the break refused; the site cell and the
  rollback cells on an OpenCL layer; the generated ids identical before, unset and `direct` (3 prompts of 128 greedy
  ids, the first repeated in the process). The whole graph's device time, 6 traced requests an arm, against the build
  before: a 1,024-row prompt chunk 691.1 ms to 669.7 ms (-21.4 ms), a 4-row verify step -0.415 ms, a 1-row step
  -0.365 ms, each outside the spread; against `1` the chunk moved -15.8 ms inside the whole graph's 20 ms spread (the
  expected -8.75 ms is not resolved at that spread), the steps about 0 as expected. Served, untraced, 6 pairs: the
  1,024-token prompt pass 810.9 ms to 791.7 ms (-19.3 ms, outside the spread), the verify step -0.30 ms inside the
  spread (no claim). The switch stays opt-in; a default would take its own KL row and task battery.

**A slot-loan begin that throws is refused before the prefill, under its own name; the combined verify checks its
parts** (the libllama engine; no switch). When the context's slot-loan begin (`--llama-slot-loan`) threw before it
reported, the request ran its prefill on an unknown loan state and was then refused with the refill's text (`the slot
loan's refill did not get the slots back exactly; the decode would read wrong rows`), which names the wrong
mechanism. It is now refused right after the begin, before any prefill, with `the slot loan's begin threw before it
reported; the loan's state is unknown, so the request is refused (a lent slot must never be read as an expert)`. A
refill that did not get the slots back keeps its text and its refusal after the prefill; a loan not wanted, refused
by the context or returned exactly is served as before. A target decode shared by several lanes reads each lane's
logits rows at the earlier lanes' token counts summed, which holds only when every lane's part asks for all of its
logits, as every verify the engine builds does. A part that asks for none now fails the step with `step_combined:
part <k> (lane <seq>) asks for no logits; the rows of every later part would be read from the wrong lane` in the
existing `slot: a shared step failed` line (a throw, so the release build keeps the check), and every lane in the
step fails as for any failed step. The drafting loop's token budget at the lane's context and its round at budget 0
were examined and found consistent with the plain loop (`code`); their arithmetic is unchanged, now in shared helpers
that the unit tests replay.

- Shown so far (`measured-here`, the recipe host, no card): the unit runner's 1,205 cases pass in the libllama build,
  12 of them new (both loops replayed at the lane's context and at `max_tokens`, the scope's begin and refill texts,
  the part check, and source scans that hold the engine to them), each new case red under at least one mutation; the
  package's 81 tests pass.
- Card results (`measured-here`, 2026-12-02, a build of the code before the fix (patches and sources equal to development before it) against the fix build; power uncapped, the
  default limit: 200 W on the Arc Pro B60, 275 W on the Arc Pro B70):
  - Arc Pro B60, Qwen3.8-27B, one lane at a 2,048-token context with a 1,925-token prompt: 122 completion tokens with
    MTP on and off, on base and fix alike (2048 - 1 - 1925; the drafting loop's budget matches the plain loop's).
  - A stored two-turn Responses conversation (the second turn 493 tokens in the 2,048-token context): 476 cached tokens on base and fix.
  - Two concurrent MTP lanes, five rounds: the answers are right on both builds; the combined verify's part check
    never refused.
  - Arc Pro B70, Qwen3.8-Flash-Next with the slot loan: the fix build lends and returns the slots (the server logs the refill as verified) on
    a 9,250-token prompt. A build whose begin hook throws refuses the request with the begin message, runs no prefill
    and keeps `/health` at 200. No kernel fault.

## 1.8.4 — 2026-11-29

Inkling 2 Mini's own speculative drafter, DSpark, behind `--llama-dflash-gguf` (opt-in; patches 0214-0218,
0240-0243b, 0245, 0246), and a decode flash-attention kernel for the dense 27B hybrid's verify rows at q8_0 K /
q4_0 V (opt-in, `GGML_OPENCL_FA_DEC27=1`, patch 0227). Around them a batch of small corrections from the series'
review: writes into a split q8_0 / q4_0 tensor (0230, 0231), checks that tested nothing and said OK (0229, 0250),
and refusals that are now named or narrowed (0228, 0232, 0233). The series is 196 patches (174 in 1.8.3). The
defaults of the opt-in switches are unchanged; the units are the operator's.

**Power, for every number from here on.** From 1.8.4 on the cards are measured uncapped (a 1 kW supply, the cards
at their default power limits); earlier releases were measured at 165 W (Arc Pro B60) / 220 W (Arc Pro B70). The
DSpark and 0227 speed numbers in the entries below were measured at 165 W and say so line by line (the release
evidence block is uncapped); the KL rows of the
loop controller and of `GGML_OPENCL_Q8_2D` below are uncapped and say so too. A number of one kind is not
compared with a number of the other.

**Release evidence (uncapped).** `measured-here`, 2026-11-29: the release candidate (`development` df481c9c, the
release code) against the installed 1.8.3 package, in alternating pairs; a 1 kW supply, the cards at their default
power limits (Arc Pro B60 200 W, Arc Pro B70 275 W). SE: the standard error of the paired difference, in t/s.
- **Inkling 2 Mini** (Arc Pro B60), the unit's flags with `GGML_OPENCL_Q8_2D=2`, 6 pairs a depth, at depth 0 and
  32,768 only (77k was not measured on the release candidate):
  - the gate, DSpark off against 1.8.3: decode at depth 0 42.12 against 42.06 t/s (+0.2 %, SE 0.005), at 32k 31.28
    against 31.29 (level, SE 0.009); prefill at 32k 1,105.4 against 1,086.2 t/s (+1.8 %, SE 0.29);
  - data, DSpark on (width 3, the F32 drafter, shortlist 512) against DSpark off: decode 53.84 against 42.12 t/s,
    +27.8 % at depth 0 (SE 1.43), and 38.08 against 31.28, +21.7 % at 32k (SE 0.99); prefill at 32k -5.1 % (SE 0.32), which is -3.4 % against 1.8.3. DSpark on
    is slower on the prompt pass;
  - the answers 15 of 15 right (the capital and the needle);
  - DOWNGRADE keys: on the DSpark arm the one known key, `MUL_MAT bf16 k=2304 cols=5-15 generic`: the drafter's
    injection product at 9-15 rows, about 2.34 ms once a prompt, not the propose path (a 1.8.5 item). No other
    key, none new.
- **The dense 27B** (Arc Pro B60), the release candidate with `GGML_OPENCL_FA_DEC27=1` against 1.8.3, greedy, 6
  pairs a depth: decode at depth 0 42.20 against 42.18 t/s (level, SE 0.057), at 32k 36.94 against 31.28 (+18.1 %,
  SE 0.514). 0227 engaged at 32k (its `TAKEN` line, min_kv 8192). The answers right; 0 new DOWNGRADE keys. This is
  0227 on the full 1.8.4 series.
- **Flash-Next** (Arc Pro B70), the release candidate against 1.8.3, one pair at depth 0 (data, no SE): 41.70
  against 41.21 t/s (+1.19 %); the capital right; 0 new DOWNGRADE keys.
- **A fresh container** (Debian trixie; the release candidate's .deb installed with apt from the file, the
  dependencies resolved, no unresolved library), on the Arc Pro B60 with the Inkling unit's flags and DSpark: at the unit's `--n-ctx 262144` the spill guard
  refused the start (24,500 of the card's 24,480 MiB; see the runtime limit below), at `--n-ctx 260608` it loads, the capital is right, and a tool call with a tab in its string argument comes back
  correct.

**Read first — what changes with no switch set:**
- **A write into a q8_0 / q4_0 tensor on OpenCL** (`ggml_backend_tensor_set`; 0230, 0231). A partial write that
  would go to the split conversion (into a weights tensor, for one) is refused with a WARN, once a process and
  type; it used to convert the whole tensor from the caller's shorter data (a read past the caller's buffer). A
  range, a view or a second whole write into an already split non-weights tensor is now written into its two
  planes (whole blocks; a range that is not whole blocks is refused); 1.8.3 dropped it with a WARN, and a second
  whole write read the split layout as a plain one. No served path made either write (code reading); a tool built
  on this tree's ggml that did sees the change.
- **`test-backend-ops` and three device tests have new exit codes** (0229, 0250). `test-backend-ops` exits 1 where
  it printed OK and exited 0 having tested nothing: a `-b` that names no device (it now lists the devices; the
  OpenCL device is `GPUOpenCL`), or a backend on which the filter matched no case. With no `-b` and nothing but
  the CPU reference it prints `SKIP: no device to test besides the CPU reference` and exits 77. A backend that
  reports every matching case as not supported still passes. `test-dspark-shortlist gpu`,
  `test-opencl-argmax-sched` and `test-opencl-kv-view-write` (its default device) print `SKIP: no OpenCL device`
  and exit 77 where they exited 2 / 2 / 1; a device named explicitly and absent still fails. A script that reads
  those codes reads them differently now.
- **OpenCL takes any F32 ARGMAX node** (0240, exact: ggml's CPU tie rule; no graph arcint serves had one before
  DSpark; `GGML_OPENCL_ARGMAX=0` leaves it to the CPU). `/props` carries `dflash.kind` (`"dflash2"` on a DFlash2
  unit), and the speculative path takes one more lock a request.
- **Refusals that only narrow**: a `GGML_OPENCL_GDN_INTEL=r_tg,r_pp,nsg,tc` override whose second local chunk
  would start off a 16-byte boundary falls back to the defaults with the existing warning (0228; the default
  shapes are unchanged), and the FA port's gate refuses a bias table that is a view at an offset not a multiple
  of 4 (0232).
- **With a switch already set, no new one**: under `GGML_OPENCL_KQ_MM_ID_I8` (`1` or `2`) a MUL_MAT_ID of GEMM
  size that the int8 route turns away prints one `DOWNGRADE src=opencl op=MUL_MAT_ID type=… path=… reason=…` line
  a key (type, reason), and `/props` gains that downgrade key; it fell to the fp16 path without a word (0233). A
  short batch (every decode step and every verify) is the matvec's designed route: no line, no key. A unit that
  gates on the downgrade count sees a new key where a batch was already turned away; on the landing card windows
  the Inkling unit's configuration printed none (below).
- **New with DSpark, and not the reference's value**: a DSpark drafter without `--llama-dflash-shortlist` runs
  the shortlist at K = 512 (the reference's coding profile serves 256); `--llama-dflash-shortlist 0` is the full
  chain. A DFlash2 drafter is unchanged (off, and a given nonzero K refused).

**Measured and closed since 1.8.3:**
- Footnote (added 2026-11-30) to the 32k KL rows: the 32k CPU base's original on the recipe host was
  deleted; the kept copy is identified with it by size, mtime and the handover record; its log says no OpenCL
  platform; sha256 195a5e8f3c1ba48d1f4b49fcc1cd01a14fe1325308689b284536938d9670f578.
- **The loop controller's KL at the 8:4 target** (1.8.3's "owed", twice: 0221 and 0226). Inkling 2 Mini at q8_0 K
  / q4_0 V on the Arc Pro B60, uncapped, mean KL and top-1 agreement against the CPU base,
  `GGML_OPENCL_LOOP_CONTROL=f32` minus off (`measured-here`): at 2k +0.000049 nats / -0.08 pt on 1,024-row
  batches (0221's one-launch kernel) and -0.000021 nats / +0.05 pt on 8-row batches (0226's pair); at 32k
  +0.000197 nats / -0.03 pt and +0.000011 nats / +0.11 pt. Far inside the answer-level bar (+0.03 nats, 1 point).
- **`GGML_OPENCL_Q8_2D=2` (0220's int8 arm) stays opt-in; its price next to the switch.** In the code the switch
  stays off unset, `1` the fp16 arm, `2` the int8 arm. `=2` against `=1`, Inkling 2 Mini at q8_0 K / q4_0 V on
  the Arc Pro B60, uncapped, mean KL and top-1 agreement against the CPU base (`measured-here`): at 2k -0.000134
  nats / -0.05 pt, at 32k +0.000171 nats / +0.15 pt. What it buys is +2.0 % on the 4,096-token prompt pass,
  1,255.3 against 1,230.1 t/s: that pair is 1.8.3's measurement at 165 W (the 0220 entry below), not measured
  again. `=2` is now the Inkling unit's setting: the operator's decision, taken after its agent check passed.
  That is the unit's environment (the operator's), not the code's default. The same row is in `docs/switches.md`.
- **The FA port's tail-clip red band (0226b, RED=23, kv 12,288), closed.** 1.8.3's needle test requires the tail-clip
  red to land in a fixed NMSE band. On the card the per-row NMSE is 1.649, the CPU model's own value, with 36 of 36 rows in the band
  (`measured-here`, Arc Pro B60); the 0.622 read earlier was `test-backend-ops`' own NMSE, a different quantity,
  not a second result.
- **The three coder cells** (`coder-equivalence`, `coder-concurrency`, `coder-served`) stay in
  `tests/acceptance/run.py --all` and were not run for this release, as for 1.8.3: the coder role is retired.
- **`GGML_OPENCL_LOOP_CONTROL=f32` on an Arc Pro B70, from GitHub issue #8**
  (<https://github.com/marfrit/arcint/issues/8#issuecomment-7234727921>, the reporter's comment of 2026-11-28; the reporter's own
  measurement, not `measured-here`; Inkling 2 Mini, the card's default power limit): decode +22 % at depth 0
  (37.07 -> 45.25 t/s), +18 % at 4,096 and +23 % at 32k. Next to it ours on the Arc Pro B60 at 165 W in 1.8.3:
  +9.3 % at depth 0 (39.24 -> 42.90 t/s) and +6.6 % at 32k. It is the first B70 measurement of a 1.8.3 switch on
  record here.

**Known limits new in 1.8.4** (the README's list carries them):
- The compute runtime (the operator's wording): "With Intel compute runtime 26.35 the driver holds about 341 MiB
  more device memory than with 26.27. For Inkling 2 Mini with DSpark on a 24 GiB card, use --n-ctx 260608, or
  runtime 26.27; the spill guard refuses and names the size."
- DSpark's injection product at 9-15 rows runs on the generic kernel (the DOWNGRADE key `MUL_MAT bf16 k=2304
  cols=5-15 generic`, about 2.34 ms once a prompt; not the propose path): a 1.8.5 item.
- DSpark with several lanes and no `--lane-ctx`: a draft decode split into ubatches returns the last ubatch's
  ids only, so a lane can lose a block's ids and draft nothing that step, without a line. One lane and named lanes
  are not affected; the answers stay right (every draft is verified).
- DSpark is measured on the Arc Pro B60 with Inkling 2 Mini only; the KL gate against the CPU base and width 5
  against 7 are owed; 0243b's ids equal to the logits path's on a card and its speed are owed; the driver's
  fallback for a drafter the shortlist does not serve has not run (its rules are unit-tested; no test and no card
  run has such a drafter).
- 0227 is measured on the Arc Pro B60 only, on the dense 27B hybrid at q8_0 K / q4_0 V only; micro-batch 1 is not
  measured.
- 0231: the IQ4_NL split set keeps the stale-entry exposure that 0231 removes for the q8_0 / q4_0 sets (found in
  its review, `code`); a follow-up.

- **A decode flash-attention kernel that reads a q8_0 K and a q4_0 V in place, for the dense 27B hybrid's verify
  rows** (patch 0227, opt-in: `GGML_OPENCL_FA_DEC27=1`; unset, nothing changes). The agent's turns sit at a median
  depth of ~77k tokens, where `flash_attn_gqa_dpas` and its merge are 40.4 % of a 6-row verify graph (55.2 % at
  131k; the Arc Pro B60 capped at 165 W, `measured-here`): it converts K and V to f16 a tile into local memory and
  runs one work-group a core.
  The new kernel takes the FA port's read forms to 4 to 8-row calls at head size 256: raw cache bytes by 2D block
  reads, integer to f16, the block scale in f32, no local memory and no barrier, Q as f16 through the DPAS as today
  (the same class; nothing quantized to int8). The keys are split across one wave of the card's threads (32 splits
  at 6 rows on the B60) and a merge joins the states. It takes the calls the model emits with 4 to 8 rows only, not
  the 8-row blocks of a longer call. The switch selects one kernel: in its P V phase the scale is normalised a
  (32-key block, q4_0 block) by a power of two.
  **On the card** (`measured-here`, the Arc Pro B60 capped at 165 W, the op cases and the kernels' own launch times):
  the FA family's
  launch time a 6-row call 1,186 us against today's 2,811 at 77,297 keys (-57.8 %) and 2,048 against 4,693 at 131,072
  (-56.4 %); 29 of 29 cases within the bound against the CPU (1e-5, 2e-5 from 16,384 keys; worst 5.2e-6), the seven
  red builds failing. Two other forms of the P V phase were built and measured and left out: `f16(p 8 d)` without the
  normalisation was the fastest (976 / 1,672 us) and wrong on a V block of very small values (4.9e-3 on the V-floor
  case), P V in f32 without the DPAS was right and slower (1,793 / 3,137 us). The first build was also wrong at odd
  key counts (7.0e-4 at 1,013 keys; today's kernels 2.9e-6): its mask block read 2 bytes past a 4-byte boundary gave
  the odd lanes the wrong cells; such a run is now read a key at a time (the served key counts are multiples of 256
  and never took that path), and the first build's read is kept as a red build.
  Served on that card: 3 rotated rounds against the base series gave decode means of -2.4 % at depth 0, +3.4 % at
  32k, +29.5 % at 77k and +32.4 % at 131k; a greedy pair (temperature 0, 6 pairs a depth) proved 77k (25.81 -> 30.05
  t/s) and 131k (15.41 -> 22.94 t/s) and read depth 0 level. The arm is taken from 8,192 keys on: fa_dec27 has a fixed
  cost of ~153 us a call against ~50 us for flash_attn_gqa_dpas, independent of the keys; below 8192 keys the dispatch
  keeps today's kernel. `GGML_OPENCL_FA_DEC27=2` forces
  the arm at every key count (the tests, the red builds). The threshold's card check passed (8,191 keys on today's
  kernels, 8,192
  on the arm, 8,191 forced on the arm), and so did the 77k on-against-off detector (identity run -0.000000 nats / 100
  %, the one-ulp control 0.000137 / 99.751 %, the arm 0.000136 = 0.99 times the control / 99.774 %); the device-free
  checks
  pass on the recipe host, their reds failing as they must.
  The KL gate against the CPU base (the bar: +0.03 nats and 1 point against the off arm): at 2k 0.001817 / 99.039 %
  -> 0.001803 / 99.055 %, at 32k 0.001764 / 99.029 % -> 0.001769 / 99.097 %. Offline (ocloc, bmg-g21 and bmg-g31) the
  main kernel spills 3,648 bytes of scratch at 256 registers, without a recompile; the launch times above are with
  that. Not measured: any card but the Arc Pro B60, any model but the dense 27B hybrid at these cache types. The units
  are unchanged.

- **Inkling 2 Mini's DSpark drafter, opt-in** (`--llama-dflash-gguf` with a drafter converted by
  `tools/inkling2_dspark_to_gguf.py`; patches 0214-0218, 0240-0243b, 0245 and 0246, `src/exec/llama_dspark.cpp`;
  without the flag nothing changes). The target's four taps feed the drafter after every decode; a draft is one decode
  of the trained 8-row block with the Markov chain over the first `--llama-dflash N` rows (1-7, default 7, the
  vLLM-XPU reference's); the target verifies 1 + N rows (0226's loop controller covers 2-8) and rolls back through its
  recurrent snapshots (0217). Lossless: greedy drafts, every verified row drawn with the request's own sampler (the
  argument and the deviations from the reference in the patch README, "0218 and the arcint DSpark driver"). The load
  refuses a target that is not Inkling 2; a drafter state that does not come back with a checkpoint is warned and
  counted ("dflash lane failures" on the decode line). `--llama-dflash-kv` sets the drafter context's K/V (f16 as
  trained, q8_0, q8_0:q4_0); `/props` `dflash.kind` names the driver (`"dflash2"` on a DFlash2 unit too). With no
  DSpark flag set, three things change all the same (the release's whole list is above): OpenCL takes any F32 ARGMAX
  node (0240, exact: ggml's CPU tie rule; no graph arcint serves without the DSpark flag has one today, the first upstream path it moves is
  mtmd's mimo-audio; `GGML_OPENCL_ARGMAX=0` leaves it to the CPU), `/props` carries `dflash.kind`, and the speculative
  path takes one more lock a request.
  - **`--llama-dflash-shortlist K`** (patch 0241; 0-1024, 0 off; absent: 512 for a DSpark drafter, a DFlash2 drafter
    stays off): the Markov chain over each draft row's K best base logits instead of the whole vocabulary, and the
    drafter's graph returns the drafted ids instead of the block's logits. The reference's coding profile serves
    K = 256; arcint defaults to 512 on its card measurement against DSpark off on the Arc Pro B60 at 165 W,
    width 3 (K = 512 +27.9 % at 32k and +15.8 % at 77k; 52.68 against K = 256's 51.26 t/s at depth 0). A drafter the
    shortlist does not serve falls back to the full chain with one log line when the flag is absent; a given K > 0
    drafts nothing there and the warning names `--llama-dflash-shortlist 0`. Several lanes without `--lane-ctx`:
    the ids come back for the last ubatch of a split draft decode only, so a lane can draft nothing in a step (the
    known limit above). New op variant `ggml_top_k_ordered` (ties at the cut to
    the higher index, ascending output; CPU and OpenCL). Before it, 37.7 of the 42.1 ms device propose (width 7,
    depth 0) was the vocabulary-wide chain.
  - **OpenCL ARGMAX** (patches 0240, 0242; on once applied, `GGML_OPENCL_ARGMAX=0` leaves it to the CPU): one
    work-group a row, ggml's CPU tie rule (the last maximum); the driver's host pick takes the same rule. With the
    converter's F32 `markov_w1` (now its default, `--markov-w1`; exact, 204,859,392 B), which OpenCL's GET_ROWS takes,
    the Markov chain has no CPU island left (before: 8 CPU splits a block graph). A drafter converted before needs
    `--markov-w1 f32`.
  - **`--llama-dflash-shortlist-probe FILE`** (patch 0243, a measurement aid, off by default): a JSON line a verified
    draft, with the full chain's pick at each position on the same state and whether it was among the K candidates;
    `tools/dspark_probe_read.py` predicts the shortlist's accept loss from it and reads it against the measured loss
    (a pre-registered rule it prints). It puts the full chain's cost back into
    every propose: never a timing run.
  - **The full chain returns ids too** (patch 0243b; `--llama-dflash-shortlist 0`): the drafts are an in-graph
    ARGMAX instead of the host's pick over the block's logits (8 rows of the vocabulary copied a propose before).
    On the card (`measured-here`, the Arc Pro B60, six greedy prompts at 128 and 512 tokens against shortlist 512):
    the ids path reached with no fallback warning, its accept (the 512-token battery) 47.7-82.2 % a prompt against the shortlist's
    48.1-75.0 %. Owed: accepted / rejected counts equal to the logits path's, and any speed gain.
  - **The shortlist gathers each step's fold rows** (patch 0246): one GET_ROWS a step for the fold and one for the
    bias in place of one gather for the block and a copy of every step's strided slice. The arithmetic is unchanged,
    the served shortlist graph's gather shape changes (for one lane too). On the landing card windows
    (`measured-here`, the Arc Pro B60, six greedy prompts at 512 tokens): the accepted / rejected counts with the
    flag given as 512 and with the flag absent both equal the series before the patch exactly (36/12, 99/45,
    108/84, 117/126, 32/22, 134/142), the two arms equal in every field; with `--llama-dflash-shortlist 0` they
    equal 0243b's full-chain counts exactly.
  - Patch 0245: the ordered top-k launch no longer loads the argsort program it never binds (one program build
    less a process; no behaviour change).
  - **Runs** (the Arc Pro B60 capped at 165 W, Inkling 2 Mini IQ4_NL at q8_0:q4_0 K/V, width 3, the F32 `markov_w1`,
    the unit's sampler, 768-token code continuations; `measured-here`):
    - against DSpark off, paired (10 pairs a depth), K = 256: +16.9 % t/s at depth 0 (42.03 -> 49.12), +21.4 % at
      32,768 (31.30 -> 38.02), +13.6 % at 77,000 (27.74 -> 31.51), each more than 2 SE;
    - the same comparison uncapped (2026-11-29, the release candidate, K = 512, 6 pairs a depth; the release
      evidence above): +27.8 % at depth 0 and +21.7 % at 32,768; 77,000 was not measured uncapped;
    - the shortlist's accept price at depth 0 against width 3 without it: 48.6 % against 55.7 % (-7.1 points, SE_d
      3.9); the probe predicts 4.9 points from the positions outside the top 256, with no divergence inside it (so
      no gather defect); the rest of the gap is open, most likely the estimate of the accepts after a hit. The
      reference's own width-3 accept with its shortlist is 50.2 % (its notes, `paper`);
    - K at depth 0: 128 / 256 / 512 accept 48.7 / 49.6 / 51.6 %, 48.6 / 51.3 / 52.7 t/s;
    - an earlier run: width 3 with K = 256 against width 3 without the shortlist, 49.2 against 37.2 t/s (+32.5 %);
      accept a round 32.6-37.5 % at width 7, 49.4-55.7 % at width 3 without the shortlist;
    - the capital right in every arm. Owed: the KL gate against the CPU base, width 5 against 7.
  - The F32 `markov_w1` (204,859,392 B, 195 MiB) lives in VRAM. Not measured: any card but the Arc Pro B60, any target
    but Inkling 2 Mini. The units are unchanged.

- **llama.cpp patches 0230 / 0231: writes into a q8_0 / q4_0 tensor on OpenCL** (no switch; the first "read first"
  item). 0230 routes a write through a pure function (`ggml-opencl-soa-route.h`) and refuses a partial write that
  would go to the split conversion; 0231 writes a whole-block range, a view or a repeated whole write into an
  already split non-weights base's scales and quants (two blocking writes on the one in-order queue), and
  `init_tensor` erases a re-initialised base from both split sets. A weights buffer's view or partial write of a
  split base stays refused; `REFUSE_ALIGN` for a range that is not whole blocks. CPU tables: 8 of 8 and 27 of 27,
  the red builds 4 of 8 and 13 of 27. On the card (`measured-here`, the Arc Pro B60 at 165 W, the series' build):
  `test-opencl-kv-view-write` 88 of 88; `swa_ckpt_probe --exact` at q8_0 K / q4_0 V 0 differing bytes; a KV-stream
  run with its needle found; the full op suite 14,127 of 14,284, the failing set the 157 known; Inkling 2 Mini,
  the dense 27B and Inkling with DSpark (and Flash-Next on the Arc Pro B70) load and answer right with no refusal
  line (`contrib/llama.cpp/README.md`, 0230, 0231).
- **llama.cpp patches 0229 / 0250: a check that tested nothing fails, one with no device says SKIP and exits 77**
  (no switch; the second "read first" item). Five commands in the patch READMEs said `-b OpenCL`, which names no
  device and so passed with nothing run; they say `-b GPUOpenCL` now (`contrib/llama.cpp/README.md`, 0229, 0250).
- **llama.cpp patch 0233: the int8 expert GEMM's refusal is named** (under `GGML_OPENCL_KQ_MM_ID_I8`; the dispatch
  is unchanged). The rule is a pure function with 27 unit rows; `path=` names what runs in the arm's place
  (`matvec`, `i8-sg8`, `id2`, `tile`), `reason=` one of `no-gemm`, `sg8`, `no-kernels`, `type`, `fmt-list`,
  `fmt-kernel`, `shape-ne00`, `shape-ne01`. On the landing card windows (`measured-here`, the Arc Pro B60, Inkling
  2 Mini with the unit's switches, served): 0 `MUL_MAT_ID` DOWNGRADE lines over the batteries, the 64-pair int8
  route TAKEN for iq4_nl and q8_0. Flash-Next's unit does not set the switch; its served log on the same build has
  no `MUL_MAT_ID` DOWNGRADE line (`measured-here`; `contrib/llama.cpp/README.md`, 0233).
- **llama.cpp patches 0228, 0232, 0234**: the Intel GDN kernel's shape check with the 16-byte term for its second
  local chunk (0228; an override only, the default shapes aligned and unchanged); the FA port gate's view-offset
  rule for the bias table (0232; narrows eligibility only); the two FA kernels' comments state that rows past the
  surface read zeros and are dropped (0234; comments only, the same programs).
- **Source level only**: `LlamaToolGrammar` has no default dialect (a caller that forgot it built the Qwen call
  grammar for any model) and `ChatDialect`'s constructor from `bool` is explicit; both proven by `static_assert`s
  that fail on the old headers. No behaviour change.
- **Tests only**: 0224's TAKEN-line cell covers 0223 / 0225's split state; the handler-level `InputError`
  refusals are pinned (chat and Responses, the 400 bodies); `CHECK_EQ`'s copy rule has a witness; a stub build
  compiles the 0209 case and names its skip.
- Credits: 18 of the 20 commits since 1.8.3 (code, tests and one docs commit) were implemented by meseeks (a private
  DeepSeek-V4.1-Flash quant, run locally), briefed and reviewed by Claude; the commits carry the line.

## 1.8.3 — 2026-11-27

Inkling 2 Mini's release on 1.8.2: context checkpoints come back at q8_0 / q4_0 K/V on OpenCL (patch 0209 performs
the restore's writes that 1.8.1 and 1.8.2 refused for), `--tool-grammar` constrains Inkling's calls (a JSON string
admits no raw control byte, the failure behind a tab-indented heredoc returned as raw content), and opt-in Xe2
switches for Inkling's prefill and decode (patches 0220-0226). With an 8:4 (q8_0:q4_0) cache and every switch, the
first entry below measures +18 to +20 % prefill and +9 % decode against the 1.8.2 unit at 8:8 on the B60, the
answers right (`measured-here`). The defaults of the opt-in switches are unchanged; the units are the operator's.

**Read first — what changes with no switch set:**
- A build with the whole series (every release) restores checkpoints at q8_0 / q4_0 for a sliding-window cache:
  an Inkling unit at q8_0 resumes a follow-up instead of re-reading its prompt.
- `--tool-grammar` (and the request field `tool_grammar`) is accepted for Inkling 2 Mini; 1.8.0-1.8.2 refused it. A tool
  name the call form cannot carry is then a 400.
- A checkpoint restore into a lane other than the first (`--parallel` 2 or more, a sliding-window model at f16 K/V
  on OpenCL) writes that lane's rows; it overwrote the first lane's (0209).
- A tool result without a `name` is given the name of the call it answers before Inkling's template renders it.
- The relative-bias flash attention falls back to the split kernel (one `DOWNGRADE` line) where the card cannot
  build its GQA decode variant, instead of aborting.
- The chat-template engine no longer leaks memory on every render of a template that defines a macro (every
  production template: ~15-25 KB a render).
- With `--loop-guard` on a speculative unit (MTP, DFlash2), the door's budget advances once per emitted token, not twice.

- **Inkling 2 Mini at 8:4 K/V with every 1.8.3 switch, measured as one configuration** (the operator's target,
  2026-11-26: q8_0:q4_0, `GGML_OPENCL_Q8_2D=1`, `GGML_OPENCL_KQ_MM_ID_I8_XT=64`, `GGML_OPENCL_LOOP_CONTROL=f32`,
  `GGML_OPENCL_FA_PORT_SPLIT=1`, `--tool-grammar`, on the series with 0225 and 0226), against the 1.8.2 unit at 8:8
  (B60, `measured-here`). Answers: the capital, the needles at 44k and 131k right on both; the Lua CSV acceptance
  battery 9 / 10 runs at 10 / 10 against the unit's 7 / 10 (sampled, N = 10). Speed, 3 rotated rounds, every round of
  the new configuration above every round of the unit: prefill at 4k +17.9 % (1,304 against 1,106 t/s), at 32k
  +20.0 % (1,096 against 913), decode at depth 0 +9.4 % (42.96 against 39.27), at 32k +9.1 % (31.38 against 28.76).
  Token level the 8:4 cache costs what was known when it was chosen: KL against the CPU reference 0.0084 against
  0.0026 at 2k and 0.0151 against 0.0059 at 32k, top-1 -1.4 to -1.7 pt.
  Footnote (added 2026-11-30) to this release's 32k KL rows: the 32k CPU base's original on the recipe host was
  deleted; the kept copy is identified with it by size, mtime and the handover record; its log says no OpenCL
  platform; sha256 195a5e8f3c1ba48d1f4b49fcc1cd01a14fe1325308689b284536938d9670f578.
  The agent-level check, one run on this
  configuration (a served unit, the pi agent, thinking medium; `measured-here`, verified on an x64 build host): the
  JIT task of the earlier agent runs (35 "bad argument type" trace aborts in one benchmark script: a fix, a regression
  test and the CI script), the same base and prompt. PASS: one commit after ~120 min (190 turns, 189 tool calls);
  the abort count 35 -> 0 (4 loop-unroll aborts remain, unrelated); output with the JIT on and off byte-identical; the
  CI script's every stage passing; the new regression test failing on the unfixed base and passing on the fix; the
  garbage check that the 8:8 run's fix had failed (2e7 float writes) bounded at 263 KB with the JIT on (44 KB off;
  the 8:8 fix: 964,919 KB); the formatting and int64 cases byte-identical to the reference interpreter. Agent level:
  0 thinking loops (the 8-gram rule), 0 duplicate calls, 0 call leaks, 4 tool errors, 1 failed build along the way;
  the grammar armed on 190 turns with 0 masked draws and 0 rejects; no card fault. Next to the earlier runs (one each,
  not a rate): 8:8 passed in 66 min with the garbage defect in its fix, 8:4 with the port off passed in 129 min, every
  switch without the grammar did not finish and leaked two calls. The units are unchanged in this entry: the unit
  change is the operator's.
- **Decision record: no int8 requantised path for Q6_K and Q5_K.** The operator decided (2026-11-26) that Q6_K and
  Q5_K weights are never computed through an int8 copy, not as a default and not as an opt-in: the few percent of
  decode (an inferred 3-4 % for the 27B, never measured) are not worth a lossy, likely cumulative error that KL on
  short text can hide. Lossy arms elsewhere stay opt-in and need an agent-level check before any default.
  `docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`.
- **DESIGN §3.4 rule 6: comparing rows across batch sizes has a floor, and it is the model's** (documents only). A
  verify pass runs its rows in a batch (n > 1), plain decode one at a time; the two take different kernels and sum in
  a different order. On Inkling 2 Mini (CPU, `measured-here`) n = 1 against n = 6 moved the logits by mean KL
  4.0e-4 / 2.3e-3, as much as a one-ulp nudge of one activation does; such a comparison is held to the answer-level
  bar, never to a tighter bound.
- **`--tool-grammar` for Inkling 2 Mini, and the reject reason in the tool-call log line.** A served Inkling unit
  returned a correctly framed bash call as raw content, twice (`measured-here`): the "command" string held
  tab-indented C copied raw into a heredoc, the JSON inside the block held a raw TAB, and the parser's `json::parse`
  refused it. arcint applied no call grammar to Inkling (`--tool-grammar` was refused at start and per request,
  because the grammar knew only the Qwen form); mainline llama.cpp applies a lazy one. The new grammar follows
  mainline's `common/parsers/inkling.cpp` (commit 690b87d8): triggered by `<\|message_model\|>([^<])`, the grammar
  starting at the tool name; one of the request's tools, the template's compact `{"name":<name>,"args":` prefix, a
  JSON object, `}` and `<|end_message|>`; parallel calls as the request says. Two deviations, both stricter: a JSON
  string admits no raw control byte 0x00-0x1F (mainline's `p.json()` string rule in GBNF is `[^"\\]` plus the
  escapes and admits the TAB), and `args` must be an object. A prompt ending with the header (an Inkling 1 template)
  is refused for the grammar. The grammar is dormant inside the thinking block, with `--think-eog-mask` on or off:
  the operator's constraint, since on the coder the mask with a dormant grammar inside the think block gave endless
  turns and the mask stays off there. The Qwen path is unchanged. The Inkling parser's log line named five different
  rejects "unterminated"; it now says which one (no `{` after the call marker; the object never closes, by braces
  or an open string; the JSON parse error with its message, on one line; a name / args mismatch; no closer right
  after the object) and the failing byte counted from the block's header, and still returns the block as raw
  content; `tools/turn_defect_audit.py` matches both forms. Evidence, device-free (`code`, `tests/test_inkling_grammar.cpp`):
  the GBNF on llama.cpp's grammar engine refuses every raw control byte in a string and accepts the escapes, the
  reference's string rule admits the raw TAB (the red arm, with a tripwire on the vendored builder's rule); arcint's
  Sampler driving the production grammar on the pinned tree's gpt-2 vocabulary (vocab-only, no device) emits the raw
  TAB without the grammar (the call lost) and `\t` with it (the call parsed, the decoded command holding the tabs); a
  thinking block that spells the call syntax with a raw TAB inside leaves the grammar dormant and the turn ends by
  itself, mask on and off, while the same turn with the tracker unarmed wakes the grammar inside the block; in the
  token-id layout no thinking token reaches the constraint. On the card (B60, served, `measured-here`): the tab
  heredoc, the call-syntax reasoning with the thinking mask off and on, two calls in one turn and the forced reject
  with its reason line all pass, and decode with the grammar on equals off (37.19 / 37.14 / 37.18 against 37.12 /
  37.19 / 37.20 t/s). The model escapes every TAB itself at the unit's sampler and at temperature 1.8, so the masking
  was exercised through a test-only bias (a test-only hook, not in this release): masking proven on CPU on
  the GPT-2 and the Inkling 2 Mini vocabularies (red-checked), and exercised on the card: under a raw-TAB bias of
  +24 to +48, every call valid with no raw tab in a string (28 / 28), where the unmasked control at the same bias
  leaks raw tabs into the strings (+24: 3 / 3) or destroys the call (+32 / +48: 0 / 6 formed).
  After review: the trigger skips whitespace after the header (`<\|message_model\|>\s*([^<\s])`) and the grammar
  skips it, and the grammar admits up to 8 bytes of whitespace between the tool name and the call marker (`ink-name-ws`), since the parser trims the name: with mainline's trigger a space after the header
  desynced the grammar and the call ran unconstrained; a header, layout and a content marker is still no call. A
  `\u` escape may not be a lone surrogate (nlohmann refuses one). The Inkling 1 refusal reads the prompt's last token
  ids, layout after the header ignored, so a request given as ids is judged too; it happens before the prefill. The
  name / args reason no longer quotes the header's name (model text), and the "no `{`" reject keeps the text before
  the block. Known limit, counted: the grammar is dormant in the first thinking block of a turn only; a trigger after
  a thinking block the tracker did not cover (a later one, or one opened after layout) logs one line and adds
  `grammar after a later think block 1` to the decode line. The dormant
  trigger's search of the turn's text costs 67 us a token after 2,000 tokens and 530 us after 16,000
  (`tools/inkling_trigger_cost.cpp`, `measured-here` on the recipe host's CPU; mainline's trigger the same; bounded to
  the tail from the last header start, 0.3 us). `<|content_model_end_sampling|>` is the GGUF's eos and eot id
  (`measured-here`, metadata of ggml-org's IQ4_NL file), so a completed call can end the turn.
  New for a client: under `--tool-grammar` an Inkling request is refused with a 400 when one of its tools has a name
  the call form cannot carry (empty, starting with `<`, whitespace at either end, a NUL, or the call marker in it);
  without the grammar such a request is served as before (`code`, the grammar function's device-free cell; no
  handler-level case).
- **Context checkpoints again at q8_0 / q4_0 K/V for a sliding-window cache on OpenCL** (Inkling 2 Mini at its unit's
  q8_0, Dory1.0-4B with `--llama-swa-window`). 1.8.1 and 1.8.2 kept none there, because the restore's writes through
  views of the K / V tensors were dropped (positions restored, bytes not); patch 0209 performs them. The refusal now
  depends on the build: arcint's configure looks for 0209 in its llama.cpp tree (`ARCINT_LLAMA_KV_VIEW_WRITES`), and a
  build against a tree without it keeps 1.8.1's refusal and says so at load, so it never restores wrong cells. The
  recipe applies the whole series, so a release always restores. A follow-up that changes earlier text resumes from
  the newest checkpoint below the change instead of re-reading the prompt; the resume line names the restore's wall
  time. `ARCINT_ASSUME_KV_VIEW_WRITES=ON` is a red-case build option (restores without 0209), never for serving: such a
  build names it in `/props` `build.red_case` (empty otherwise) and the packaging refuses it. The configure re-runs
  when the tree's `ggml-opencl.cpp` changes, so an existing build directory cannot keep the lift after 0209 left.
  Evidence: the decision's unit cases, red on the 1.8.1 rule, and a check that the build finds 0209 when the series
  has it (`code`). On the B60 (`measured-here`, 2026-11-25): 0209's op test, 34 of 64 cases failing without 0209 and
  64 of 64 passing with it, over q8_0, q4_0, f16 and bf16 views; the probe's exact arms with the state read back, at
  q8_0 K / q4_0 V: without 0209 65.1 M / 79.1 M differing bytes and 129 of 129 differing logit rows, with it 0 bytes
  and 1 of 129 rows (the decode row), at `GGML_OPENCL_FA_DPAS2_SPLIT=1`; and a served arcint at the Inkling unit's settings of the day (q8_0:q8_0) at
  about 40k tokens: the read-back equal, KL against a full re-read 0.0010-0.0033 nats against a bar of 0.0317, the
  answers right, the restore 23-29 ms against a 45.5 s re-read. The probe's answer-level arm did not separate the
  trees and is not evidence (contrib/llama.cpp/README.md, 0209's section).
  0209 also fixes what 1.8.1's known limits promised for 1.8.3: an f16 restore into a KV stream other than the first
  landed in the first stream's rows (the generic write omitted the view offset the read adds; the same for a q8_0 /
  q4_0 view there). In arcint that is a start with `--parallel` 2 or more (unnamed lanes, a stream each) of a
  sliding-window model (Inkling 2 Mini, Dory with `--llama-swa-window`): one lane and named lanes keep one stream,
  and a model without a sliding window restores no attention cells. The evidence for this part is 0209's op test
  only (its cases write views at non-zero offsets); no served run with more than one lane was made. A write into a
  view of a q8_0 / q4_0 tensor already split into scales and quants (a weight, or a tensor set whole) is still
  dropped, as before, and now logs one WARN a process and type naming the tensor and its base.
  **Not delivered, still open:** the weights-only rule for the split conversion that the same 1.8.1 note promised.
  `set_tensor` still converts a non-weights q8_0 / q4_0 tensor to the split layout on a whole-tensor write, after
  which every restore into it would be dropped with that WARN. No served path makes such a write today (`code`).
- **The depth mix's TAKEN line shows in a served unit's log** (patch 0211). `depth_mix: TAKEN opencl f32
  token-a-group` was printed at ggml's INFO level, which arcint logs only under `-v`, so a unit with
  `GGML_OPENCL_DEPTH_MIX=1` showed the FA port's TAKEN line and not the mix's. It is now at the port's level (WARN),
  once a process, text unchanged. Device-free test red on the 1.8.2 series.
- **`/props` `checkpoints` names the q8_0 / q4_0 refusal only where it took checkpoints away.** 1.8.1 and 1.8.2
  reported `off: <reason>` for every start with a sliding window at q8_0 / q4_0 K/V on OpenCL, also for a model
  that keeps no checkpoints anyway (Dory without `--llama-swa-window`: no hybrid or recurrent memory). Now
  `off: <reason>` only when `--llama-checkpoints` > 0 and the memory can snapshot, else `off`. Behaviour unchanged.
- **Inkling 2 Mini: a tool result's function name is resolved by arcint.** The model's template looks a nameless
  tool result's `tool_call_id` up over all messages and appends every match, so a history whose ids repeat (a client
  or proxy that rewrites them per turn; 1.8.2 made arcint's own ids unique) rendered `readbash` again and re-read the
  prompt. For the Inkling dialect each tool result without a `name` now carries the name of the call it answers (the
  nearest earlier assistant turn with its id; two calls of one turn with the same id pair with their results by
  position); the template takes a `name` and looks nothing up. A client's `name` is kept; other dialects are
  unchanged. With unique ids the render is byte-identical to 1.8.2's, so a conversation begun on 1.8.2 keeps its
  cache. A `name` on the result gave 4 of 4 cache hits on the served unit.
- **The relative-bias flash attention falls back instead of aborting when the card cannot build its GQA decode
  variant** (patch 0212; 1.8.0's review item S3, open since 1.8.0). Inkling 2 Mini's 4-8 row decode calls on Xe2
  now run on the split kernel's bias variant, which `supports_op` has already built, with a `DOWNGRADE` line once;
  the failed build is not retried, and a variant that builds but cannot take the launch (work-group cap, local
  memory) counts as failed. `GGML_OPENCL_FA_BIAS_GQA_FAIL=1` is a debug arm that forces the failure. Evidence:
  the route function's unit cell, its red twin (the old rule) and a gate over the patched tree (`code`, the recipe's
  suite); on the card (`measured-here`, B60, `llama-perplexity` 1,024 scored rows at batch 8) the forced fallback
  equals the `GGML_OPENCL_FA_GQA_MIN_ROWS=9` route bit for bit (KL 0.000000, same top 100 %); against the unforced
  kernel it measures 0.001345 nats and same top 98.431 % (-1.57 pt), the same as that existing route. Both rows are at
  f16 K/V, and "same top" is one arm against the other, not against a reference. The card's test-backend-ops runs of
  the fallback (the patch README's items 1 and 2: the unforced and the forced suite) are owed.
  With no switch set, on Xe2: where the GQA decode variant is taken, the log now shows `TAKEN src=opencl
  op=FLASH_ATTN indexed-bias form=gqa` once a process (WARN), and the fit check above applies on that default path:
  a variant that does not fit is no longer launched. Evidence for the line and the fit check: the device-free route
  and fit cells (`code`); no card run records the line.
- **The speculative verify walk feeds the sampler once per accepted token** (MTP, DFlash2; the defect since
  2026-10-23's tracker change). On a unit with `--llama-mtp` or `--llama-dflash-gguf` and `--loop-guard`, the backend's
  emit fed the think tracker and the walk's own `observe` fed it again: once the loop guard's door was open its token
  budget advanced twice per emitted token (a 64-token stretch every 32 tokens, so the nudge and the slap came early)
  and the token k-gram window held each id twice. The walk now owns the one observation, the id with its text, and
  the emit only decodes and hands the piece on. Evidence (`code`): a unit case drives the walk and the plain loop
  over the same rows with the ladder, the door open through a nudge and a slap, and the context guard armed, and
  compares everything `observe` feeds at every round's end; it fails on the old walk (the stretch counter one ahead
  after the detection's token, the nudge at token 114 against 209) and passes on the new one. A second case (a text
  closer drawn mid-span, an answer presence penalty, no detection) keeps the same state on both walks and fails the
  old one only on the tracker's call count (120 for 60 tokens). The `-vv` line
  `the door's budget advances by a 64-token stretch` now names `emitted`, the door's recorded ids and the budget points
  `spent`, so a served log shows the stretch's step in emitted tokens (64; 32 under the defect); that line needs a
  detection. A request on the three decode paths that report the loop guard (plain decode, multimodal input and
  the speculative lane, MTP or DFlash2) now ends with a `-vv` line, `think-tracker: lane N: observe calls C, emitted E
  (thinking T)`: C == E on each of them, C == 2E on the old walk. Speech synthesis, whose loop runs its own sampler,
  prints none. Before a detection the double feed changed nothing (the
  second feed's piece was empty, and the only id feed sits behind the open door). No card run is recorded yet.
- **Fixed: the chat-template engine leaked memory on every render of a template that defines a macro** (a reference
  cycle in minja's macro scope: the macro's callable owned the context it was stored in; a `{% call %}` block's
  `caller` did the same). ~15-25 KB a render (LeakSanitizer, CPU: 15.2 KB for a one-macro template, ~24.6 KB for
  the production templates; unsanitized ~28 KB of RssAnon a render, linear in the render count), measured as ~52 KB
  a request on a served Inkling 2 Mini at reasoning effort high (`measured-here`; the served unit measured flat at
  effort none, which the CPU render does not reproduce, and the served RSS leg on the fixed build is owed). Every
  current production template defines a macro (Inkling 2 Mini, the Qwen3.8 family), so every chat request leaked.
  Present since minja was vendored (77872e9d, 2026-08-29, 0.1.0). The callables now hold their defining context
  weakly, and the outermost render keeps each such context alive until it returns, so a macro stays callable for
  the whole render wherever its value went; a macro value carried out of that render by API (no template can)
  errors cleanly instead of running. Evidence (`code`, `measured-here` on CPU): device-free cases red on the old
  engine (the defining contexts never expire; +17 KB after 1 render and +883 KB after 50 of a one-macro template)
  and flat after, a template that raises after defining a macro included; the production templates (two distinct
  files: the Qwen3.8 27B and Flash-Next share one) render byte-identical old against new over 90 request shapes
  each, 180 distinct renders: 30 base shapes (system, user, a tool, an assistant tool call, its result; reasoning
  effort unset / none / low / medium / high; thinking unset / on / off; with and without the tool round), the
  same 30 with the user turn as list content with an image part (Qwen's `render_content` list branch, which
  writes outer namespaces), and the same 30 with add_generation_prompt off. Also fixed: `tojson` leaked ~100 B a
  call, sorting or not, through a key sorter that held itself (arcint's own `tojson` options patch, 1.8.0); red
  +0.4 KB after 1 render and +19 KB after 50 of four calls, flat after. With both fixes, RssAnon over 100 / 2,000 /
  20,000 renders of the production Inkling template: 492 / 488 / 492 kB (before: 3,496 kB at 100, 57,472 kB at
  2,000).

- Patch 0222: the wide int8 expert tile at 64 pairs, opt-in (`GGML_OPENCL_KQ_MM_ID_I8_XT=64`; unset is the 32-pair tile,
  ISA unchanged). The route cuts an expert into ceil(c/64) tiles, and the 8-pair groups past a tile's real count are
  skipped, for Inkling 2 Mini's IQ4_NL experts and its Q8_0 layers. Priced on the B60 at 221-492 ms saved a
  4,096-token pass at ub 1024 (option 2 of the profile). Card rows (`measured-here`, B60 at 165 W, the Inkling unit's
  settings, `llama-batched-bench`, 3 interleaved rounds, a fresh process an arm): prompt 40,960 tokens 921.0 -> 1,002.2
  t/s (+8.8 %), 4,096 tokens 1,176.6 -> 1,313.0 t/s (+11.6 %), the slowest on-run above the fastest off-run at both;
  the routed op cases -17 to -26 % a call; KL on vs off 0 with a floor of 0; the capital, arithmetic, JSON and binary
  search answers' text identical and the needle found on both arms; three reds (route boundary, rounding, tile
  count) fail their cases. The knob stays off by default until the operator changes it. Patch 0208b adds the test
  cases (balanced and served-routing replay).

- llama.cpp patch 0220 (opt-in, `GGML_OPENCL_Q8_2D=1|2`, default off): dense Q8_0 prompt products on Intel Xe2 on the
  2D-block GEMM (int8 or fp16 DPAS) in place of 0058's local-memory tile, for Inkling 2 Mini's attention projections.
  Unset, nothing changes. Card rows (`measured-here`, B60 at 165 W, the Inkling unit's settings): the op suite
  262 of 262 on the tile, fp16 and int8 arms, every red visible where its fill can see it; the 4,096-token prompt
  pass 1,176.5 -> 1,230.1 t/s (fp16, +4.6 %) and 1,255.3 t/s (int8, +6.7 %), the slowest on-run above the fastest
  off-run in 3 interleaved rounds; mean KL against the CPU base 0.002825 nats (int8) against 0.002598 (off), same top
  97.96 % against 98.16 %; the battery 8 of 8 right. The knob stays off by default until the operator changes it
  (`contrib/llama.cpp/README.md`, 0220).

- llama.cpp patches 0223 / 0223b (opt-in, `GGML_OPENCL_FA_PORT_SPLIT=1` with the FA port, default off): the port's
  global attention calls split their keys over the card's waves (0045's rule), merged in f32. Card rows
  (`measured-here`, B60 at 165 W, the Inkling unit's settings): +2.0 % at a depth of 40,960 tokens (the slowest
  on-run above the fastest off-run), equal at 4,096 where no call splits; the split output against the unsplit one
  1.6e-9 to 5.9e-8 per case, a lost seam block 1.7e-4 or more; KL against the unsplit run 0.003425 nats, same top
  98.57 %; the capital and the 44k needle right in the served process. The knob stays off by default until the
  operator changes it (`contrib/llama.cpp/README.md`, 0223). `tools/fa_port_dump_compare.py` is the comparer for
  the split-vs-unsplit red of record (two `GGML_TEST_FA_PORT_DUMP` directories, bound 1e-5; unit test
  `tests/python/test_fa_port_dump_compare.py`).
- llama.cpp patch 0223c (tests only): the f16 key-split cases of test-backend-ops are bounded at NMSE 1e-4 against
  the CPU, not 1e-5. The bound was set by the operator after the card run, on a basis independent of the split
  result: the unsplit f16 port's own error against the CPU is 3.88e-5 (`measured-here`, B60), so 1e-5 sat below that
  floor and the three f16 split cases failed on the card. The q8_0 split cases (1e-5) and the older cases are
  unchanged. The sharper evidence is the split against the unsplit port, 1.6e-9 to 5.9e-8 per case (`measured-here`,
  bound 1e-5); a lost seam block still exceeds the new bound, at 1.76x. The red of record for the split is the split-vs-unsplit comparison (bound 1e-5, RED=13 at 17x or more), a window procedure (`GGML_TEST_FA_PORT_DUMP` plus an external compare), not a verdict the binary prints; the f16 CPU-referenced bound detects only a whole lost seam block (1.76x). (`contrib/llama.cpp/README.md`,
  0223c).
- llama.cpp patch 0226 (with `GGML_OPENCL_LOOP_CONTROL=f32`): the fused loop controller of Inkling 2 Mini (0221) for
  1 to 8 rows - every decode step, a draft's verify rows, a prompt's short last ubatch. That is the range the
  reference fuses and the one 0221 left on the 12-launch chain (96 controls a graph: 2.47 ms of a 26.1 ms one-row
  decode graph on the B60, 8.4 ms of a 65 ms 6-row graph, `measured-here`). 0221's kernel would be one work-group there, one Xe core reading 2.36 MB of
  weights; at most 8 rows take a pair of small kernels in the reference's geometry instead, two launches a control,
  and 0221's kernel is unchanged for more than 8 rows. **`f32` (and `1`) now mean "from one row"**: a unit that sets
  it fuses its decode steps too. `f32-t2` keeps one-row decode on the chain, `f32-prompt` is 0221's range, `f32-onewg`
  the one-work-group comparison arm, `all-layers` a test value (the op on every layer, the backend's guard lifted; not
  for serving); `bf16` and the unset switch are unchanged (the unset graphs are byte-identical
  to the previous series' at 1 to 1,024 rows). Removes the keys `op=MUL_MAT type=f32 k=64 cols=1-4` (2 to 4-row
  batches) and `cols=5-15` at 5 to 8 rows. 25 more test cases, red builds 6 and 7. Built and checked without a card (the pair replayed on host
  threads against the CPU op and the chain, ocloc on both cards' targets, the device-free emission and model
  checks). On the card (B60, q8_0:q8_0 K/V, the 1.8.2 Inkling unit's switches with `=f32`, `measured-here`): the device cases 41 / 41 (worst NMSE
  2.1e-13), the red builds caught; a control 6.1 us at one row against the chain's 25.8 us in the served profile;
  KL paired on the same chunks at one-row decode -0.00002 nats and -0.08 pt top-1 against the series without 0226,
  2k and 32k identical, the direct on-vs-off KL 0.00063; plain decode in 3 rotated rounds +9.3 % at depth 0 (39.24 ->
  42.90 t/s) and +6.6 % at 32k (29.45 -> 31.39), every round of the new arm above every round of the old; 6 rows a
  step +13.2 %; served decode +8.9 % (37.70 -> 41.04 t/s); the k=64 cols=1-4 key gone. The paired KL at the 8:4
  target (q8_0:q4_0) is owed. The reference's int8 weights
  are not taken (`docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`'s scope) (`contrib/llama.cpp/README.md`,
  0226).
- llama.cpp patches 0225 / 0225b (with `GGML_OPENCL_FA_PORT=1`): the FA port reads a q8_0 K with a q4_0 V in place, the
  Inkling unit's 8:4 cache. Before it an 8:4 cache ran port-off: its 9 to 64-row bias batches went to the CPU and the
  key split could not act. A build of its own (`PORT_V4`), the q8_0 build's K and a q4_0 V read; the TAKEN line
  `port=fa_kern kv=q8_0:q4_0`, once a process. The scale in P is `p d 8` (q4_0's d is signed and 16 times q8_0's:
  q8_0's `p d 128` left f16 above a block maximum of 4,094 and gave NaN rows for a negative d). Nine test cases (the
  q8_0 port shapes, the split shapes and a large-V case), red builds 14 / 15 / 16. Built and checked without a card (the gate unit red / green, ocloc on both cards' targets, the
  device-free checks). On the card (B60, `measured-here`): the red builds caught (the nibble swap, the next block's
  scale, the old scale line on the large-V case with a finite error); the q8_0:q4_0 cases 31 / 31, split against
  unsplit within 1e-5; KL of 0225 plus the 1.8.3 switches against 8:4 port-off at 2k -0.0004 nats / -0.13 pt and at
  32k +0.00003 nats / -0.25 pt; served: the TAKEN line, the 44k needle right with 288 split calls, the row-blocks
  fallback gone (`contrib/llama.cpp/README.md`, 0225).
- llama.cpp patch 0223d (tests only): the device-free seam check (`GGML_TEST_FA_PORT_SEAM=1`) asks a lost seam block
  to stand 10x above the bound for the q8_0 split cases (their bound unchanged at 1e-5, as before 0223c) and 1.5x for
  the f16 ones (bound 1e-4): every cell clears it, the smallest at 1.76x (f16) and 17.3x (q8_0) (`inference`, a
  numpy-checked CPU model). The case comment's figures read 3.55e-4 and 1.76x (`contrib/llama.cpp/README.md`, 0223c).
- llama.cpp patch 0226b (tests, three red builds and two fields of the split's stats record, stored only when a test
  reads the record: a serving launch gains a flag load and no store): needle-at-seam cases for the FA port's key split, f16, q8_0 and the
  served 8:4 (q8_0 K / q4_0 V). A key lost or doubled at a seam, or a clipped tail, was invisible to every check
  (1.7e-7 against a 1e-5 compare); with a dominant key either side of every seam and in the call's tail it moves the
  answer 100x and more over the bound on the CPU model. The needles are held to the launch's own seams (its
  split_blocks and n_kv, exported with the split stats): a needle off them fails the case ("NEEDLE OFF THE SEAM").
  Reds 21 (the first key of every split >= 1 lost), 22 (the key before every seam walked twice) and 23 (the last
  split one block short); a split launch at a wave other than the modelled 200 / 320 fails its case. Checked without
  a card (the CPU model red / green, ocloc on both cards' targets: every program's ISA unchanged); the card rows are
  owed (`contrib/llama.cpp/README.md`, 0223).
- llama.cpp patch 0221 (opt-in, `GGML_OPENCL_LOOP_CONTROL=1|bf16`, default off): Inkling 2 Mini's loop controller as
  one op and one OpenCL launch on Intel Xe2 (`kernel_loop_control`, nothing intermediate in global memory) in place of
  its 12-launch chain, for prompt batches (that was `=1`'s range in 0221 alone; with 0226, `1` and `f32` fuse from one
  row and `f32-prompt` keeps this range). Unset, the graph is today's line for line. Card rows (`measured-here`, B60
  at 165 W, the Inkling unit's settings of the day, q8_0:q8_0 K/V): the served 4,096-token pass 1,121 -> 1,170 t/s (+4.4 %, the slowest on-run
  above the fastest off-run); one 4,096-token chunk 888.6 -> 850.6 ms with 1,152 fewer launches; the op cases 16 of
  16 in f32 and bf16, five reds 0 of 16; mean KL against the CPU base 0.004683 nats (f32) against 0.004705 (off), same
  top 98.03 % both; the capital, the 44k needle and the acceptance task right with it on. f32 is the arm (bf16 is not
  faster); the KL at the 8:4 target (q8_0:q4_0) is owed. The knob stays off by default until the operator changes it
  (`contrib/llama.cpp/README.md`, 0221).
  Footnote (added 2026-11-30) to the KL row: its CPU base was made on the card host with `-ngl 0 --device none`,
  the backend not logged; the timing (225 s per 4,096-token pass) says CPU.
  Served reach: the card window ran its served processes with arcint's `-v` and saw the TAKEN line (1,536 calls a
  4,096-token pass); the stacked series' first check ran a unit without `-v`, and the line was INFO, which arcint
  keeps for its verbose level, so it could not show. Since 0224 it is WARN (below). On the stacked series with every
  1.8.3 knob on (`measured-here`, B60), a served unit at its own verbosity, without `-v`, prints the TAKEN lines of
  0220 (`2d-i8`), 0222 (`xt64`, both types) and 0221 (`loop_control`): each item reaches in the served process.

- llama.cpp patch 0224: the 1.8.3 items' TAKEN lines at WARN, once a process. 0221's `loop_control: TAKEN` was INFO
  (shown only at arcint `-v`) and is WARN under `std::call_once`; 0220's line (already WARN) is guarded by a
  `std::once_flag` a mode instead of a static bool array. No default changes; the lines' text is unchanged
  (`contrib/llama.cpp/README.md`, 0224).
- Tests only: the old depth-mix check accepted non-finite and unbounded errors as a valid red; it now requires a fixed band
  (`tests/test_depth_mix.cpp`, ctest `depth-mix`).

## 1.8.2 — 2026-11-25

A fix release on 1.8.1 for Inkling 2 Mini's prompt cache: a served conversation re-read its whole prompt when a turn
contained one of 337 vocabulary words the tokenizer split (the `ignore_merges` rule was missing since Inkling
support, 1.8.0), and after the second tool call (tool call ids repeated across turns). Conversations begun on 1.8.1
re-read once. A rare miss remains when the model samples a split the tokenizer would not produce; at q8_0 / q4_0
K/V such a turn re-reads the whole prompt (1.8.1's checkpoint refusal; the write fix is planned for 1.8.3).
Tested: the recipe's suite (51 / 51) and a card gate on the B60 (`measured-here`, power not recorded, the Inkling unit's flags: 21 of
21 word turns and 4 of 4 tool turns reused the cache, against 1 of 4 on 1.8.1; the agent and Dory answer and number
their calls across turns) on the build ce51085d, whose code this release carries unchanged; on the release binary
the tokenizer check only.

- **Inkling 2 Mini's tokenizer takes a whole-word vocabulary entry whole** (patch 0210, mainline d2bceda3d; no switch).
  1.8.x split words whose single token is in the vocabulary but not reachable by the BPE merges (` welches` became
  ` `, `welch`, `es`; 337 entries, about one occurrence in 18k-24k tokens of English or C++ text): such prompts were
  tokenized differently from training, and in a served conversation the re-tokenized history no longer matched the
  sampled tokens, so the lane re-read the whole prompt (two of two turns with ` welches` missed the cache on the
  1.8.1 unit; the controls hit). CPU red / green on ` welches`, ` voices`, ` kwargs` against the vocabulary's ids
  (`measured-here`); the recorded Inkling KL rows used the old rule on both sides and stay valid as comparisons.
- **Tool call ids unique across the turns of a conversation.** Every response numbered its tool calls from
  `call_0`, so a later turn's call repeated an earlier turn's id. Inkling 2 Mini's chat template looks a tool
  result's function name up by `tool_call_id` over all messages and appends every match to the tool header (a
  `read` and a `bash` call both named `call_0` render the first result as `readbash`), which rewrites earlier
  prompt text, so the lane's prefix stops matching and each follow-up re-reads the whole prompt (~48 s at 41k
  tokens on 1.8.1, the B60 at q8_0 KV). Now a response's calls are numbered after the highest `call_N` already in the request's
  history: assistant `tool_calls[].id`, tool messages' `tool_call_id`, and on `/v1/responses` the
  `function_call` / `function_call_output` `call_id`s, input and stored (`previous_response_id`) alike; an id
  not of the form `call_<digits>` is ignored. The ids stay deterministic (the same request gives the same
  ids), and a request without call ids in its history still starts at `call_0`. One rule for
  `/v1/chat/completions` (streamed and not) and `/v1/responses` (streamed and not); `/v1/completions` parses
  no tool calls. Evidence: the operator's 5-turn tool test on the served Inkling 1.8.1 (`measured-here`),
  prefix hits in the 4 follow-up turns: as-is 1, unique ids 4 (a `name` on the tool result message: 4);
  the routes' ids and the Inkling render's unchanged first-turn prefix in the unit suite (`code`, red with
  1.8.1's numbering).

## 1.8.1 — 2026-11-25

Release gate against 1.8.0 (`measured-here`, 2026-11-25, one window: the B60 at 165 W, then the B70 at 220 W; the
release candidate 233bfa2a, applied llama tree a52a4c2a; 1.8.0's tools from its applied tree 0053c9da; knobs unset
unless named). The 27B agent and Dory, llama-bench 1.8.0 / rc / 1.8.0 again: pp512 1023.2 / 1023.6 / 1026.5, pp4096
1003.6 / 1003.6 / 1006.2, tg128 19.78 / 19.92 / 19.90 t/s (27B); 2007.2 / 2006.7 / 2007.2, 1814.8 / 1814.2 / 1814.1,
36.78 / 36.77 / 36.78 (Dory). Their logits at the units' K/V types (q8_0 K, q4_0 V) against 1.8.0's, next to 1.8.0
against itself (the card's floor, 0 on every arm): 2 x 1,024 tokens and 8,192 tokens 0.000000 nats and 100 % same top
token for both; 1,024 tokens one at a time (the decode path) 0.000251 nats at 100 % for the 27B (the default-on decode
kernels, 0157), 0.000000 for Dory. Served starts of the release binary at each unit's own flags: the agent (262,144
cells, q8_0:q4_0, MTP 5) answers right, an 8k-token question (12,057 prompt tokens) included, and its spill guard
fits by 116 MiB (24,364 of 24,480 MiB); Dory right; Inkling 2 Mini with I8, WIDE, CPY_TRANSPOSE, DEPTH_MIX and
FA_PORT at q8_0 KV, 262,144 cells and `--llama-swa-window`: the port taken at q8_0, answers right, `/props`
checkpoints "off: ...", and a turn that edits the first turn answers from the edited text after a full re-read
("nothing restored", cache 0). Flash-Next on the B70 at its unit's flags, 1.8.0 against the release binary: three
greedy answers of 110, 267 and 600 tokens identical, decode 37.6 / 42.5 / 52.1 against 39.7 / 44.6 / 53.1 t/s. The
xe kernel log's wedge / CAT error / job-timeout count unchanged through the window. Inkling's opt-in rows, op suites
and answer-level arms are the record below, on the same applied tree (a52a4c2a).

**Fixed by refusal — read first:** on the OpenCL backend a checkpoint resume with a q8_0 or q4_0 K or V cache
restored a sliding-window cache's positions but not its bytes: the restore writes the cells through views of the K / V
tensors, and a view write into a q8_0 / q4_0 tensor returned without writing. On Inkling 2 Mini at q8_0 K/V (with or
without `--llama-swa-window`) a follow-up that resumed from a checkpoint could answer from stale attention state for
up to 1,024 positions, with no error. Affected since 1.8.0 (the first release with Inkling; the dropped write is in
the pinned llama.cpp's OpenCL backend, the full-size cache's restore lands the window on other positions' cells), and
since `--llama-swa-window` also Dory1.0-4B with that flag at q8_0 / q4_0 (`code`). 1.8.1 refuses it:
such a start keeps no checkpoints (one load warning; `/props` `checkpoints` says "off: ..." with the reason) and a
restore is refused before any cell is touched ("nothing restored ... full re-prefill"), so the follow-up re-reads its prompt (at an Inkling unit's settings about 1,067 t/s).
f16 K/V keeps checkpoints and is not affected, nor are models without a sliding window (the 27B agent). The fix of the
write itself, which brings the checkpoints back, is planned for 1.8.3.

**Read first — what changes with no switch set:**
- **A start that does not fit the card is refused** (the spill guard, below). `--llama-allow-spill` restores 1.8.0's
  start-and-spill. The guard bounds by the xe driver's card figure; where that figure is missing (an i915 host, the
  default driver for A-series cards, or a build without `drm/xe_drm.h`) it falls back to OpenCL's smaller global size,
  under which a start that 1.8.0 served can be refused (the 27B agent at 262,144 cells on a B60 is one); the refusal
  then names the fallback as its figure.
- **No architecture is refused at load any more; three admitted families lose their full surface.** Gemma 4 E4B,
  Granite 4.2 8B and Mistral Small 3.2 24B (the writer's Cydonia) are now tier "runs": no token mode, no renderer
  material, `--tool-grammar` refused.
- **Request fields 1.8.0 ignored silently.** At a non-default value, 15 are refused with HTTP 400, because a silently
  ignored value would change the answer the client expects: `min_tokens`, `cache_salt`, `prompt_logprobs`,
  `logit_bias`, `grammar`, `json_schema`, `best_of`, `use_beam_search`, `bad_words`, `allowed_token_ids`,
  `truncate_prompt_tokens`, `n_predict` 0, `include_stop_str_in_output`, `skip_special_tokens` false, `chat_format`.
  The other 19 are accepted and ignored, with one warning per field per process naming it: `response_format`
  (JSON mode is not enforced; the answer is the model's own text), `logprobs`, `top_logprobs`, `n_probs`,
  `min_keep`, `samplers`, `return_tokens`, `return_progress`, `timings_per_token`, `response_fields`, `typical_p`,
  `mirostat`, `dynatemp_range`, `dynatemp_exponent`, `xtc_probability`, `tfs_z`, `top_n_sigma`, `dry_multiplier`,
  `spaces_between_special_tokens` (llama.cpp's own web UI sends several of these on every request).
  `cache_prompt: false` is honoured. The Responses surface is unchanged.
- **Default-on kernel paths:** the Q8_0 `MUL_MAT_ID` prompt tile (`GGML_OPENCL_Q8_MM_ID`, and with it the int8 expert
  program is compiled at start on every sub-group-16 device), the F32 tiny-K and small-M arms
  (`GGML_OPENCL_F32_SMALLK`, `GGML_OPENCL_F32_SMALL_M`), the sigmoid router (`GGML_OPENCL_FUSE_TOPK_MOE`), and 0156,
  0157, 0158 with no switch (0157 reaches the 27B, the coder and Flash-Next's MTP head).
- **Every ggml tensor is 64 bytes larger** (`GGML_MAX_SRC` 14 -> 20, `GGML_MAX_OP_PARAMS` 64 -> 80, patch 0193):
  rebuild anything compiled against this tree's ggml headers (the llama.cpp tools, sd.cpp, whisper.cpp) from the same
  tree. The RPC backend's wire struct grows with it: RPC servers and clients must be rebuilt together.
- Opt-in, off unless set: `--llama-swa-window`, `GGML_OPENCL_KQ_MM_ID_I8_WIDE`, `GGML_OPENCL_CPY_TRANSPOSE`,
  `GGML_OPENCL_FA_PORT`, `GGML_OPENCL_DEPTH_MIX` (and `GGML_OPENCL_KQ_MM_ID_I8`, unchanged from 1.8.0).

Card evidence below is `measured-here` on the B60 at a 165 W cap unless named (B70 at 220 W).

- **Inkling 2 Mini prompt attention after trellis-serve's `fa::Kern` (opt-in, `GGML_OPENCL_FA_PORT=1`, unset = off;
  patches 0193, 0194, 0198, 0199, and 0199q1 / 0199q2 for a q8_0 cache).** One sub-group a (head, 8-row) tile over
  32-key blocks, K/V read in place by 2D block reads, the relative bias read as a run of 16 bins, the sink as the
  initial softmax state, and the keys a tile visits bounded a block from the positions. For a prompt batch (more than
  8 rows, causal, the standard window, one KV stream) on a layer whose backend declares the port's sources; a decode
  step and every graph with the knob unset are 1.8.0's. The op at 746 / 2,092 / 2,926 us a call (q512 x kv1536,
  q2048 x kv2048, q2048 x kv3072) against 2,263 / 9,577 / 12,645 for the kernel it replaces; Inkling pp4096 at f16 KV,
  port off / on, 769.2 / 909.8 t/s at ub 512, 816.0 / 973.9 at ub 1024, 763.9 / 980.8 at ub 2048, 749.5 / 975.7 at
  ub 4096 (+18.3, +19.4, +28.4, +30.2 %); mean KL at ub 1024 against the CPU base 0.001917 -> 0.001965, top p 98.40 ->
  98.47 %; the op suite complete with the knob on and off; with the knob unset three models match the development
  build. **Every tensor grows by 64 bytes**: `GGML_MAX_SRC` 14 -> 20 (the positions, group classes and per-query sinks
  at src 14-18) and `GGML_MAX_OP_PARAMS` 64 -> 80 (the window), whatever the knob. The record, the reference kernel
  and the design of the next step are in `contrib/refkernels/trellis-fa/README.md`; the reference is listed in
  `THIRD_PARTY.md`.
  *A q8_0 K/V cache (0199q1 / 0199q2, the same knob).* The kernel reads ggml's q8_0 blocks in place, nothing staged.
  Inkling pp4096 ub 1,024 at q8_0 KV 817.2 -> 945.8 t/s (+15.7 %; predicted 953), the five q8_0 op cases at nmse 2e-6
  against a bound of 1e-5, mean KL 0.002464 -> 0.002545 and top p 98.240 -> 98.273 % (inside the bar). Paired against
  the off arm's own logits on the card the port moves the answer by 0.002083 nats where one-ulp noise moves it by
  0.002069 (four seeds, sd 0.000062): inside the noise. The op itself is 1.6 to 1.8 x the f16 port where 1.27 x was
  predicted: a miss, recorded. (Before 0199q1 / 0199q2 the port refused a q8_0 cache, which the Inkling units serve,
  and arcint's spill guard refuses f16 KV at the units' 262,144 context.)
  *Limits.* Served once at an Inkling unit's own flags (262,144 context, `--llama-swa-window`; the known limits below); not on the B70. A partial
  offload of Inkling faulted at `-ngl 12`; the cause by code reading, not reproduced, is its depth-mix stacks written
  through views across devices — patch 0148's code, by code reading also in 1.8.0 (the fault was measured on the
  development tree), not the port's: serve Inkling fully offloaded.
  `GGML_OPENCL_FA_PORT_PROBE=nobias` is a timing probe with wrong answers; the other `GGML_OPENCL_FA_PORT_*` variables
  are tuning and red-case hooks. Record: `contrib/refkernels/trellis-fa/README.md` §q8 and §q8-card.
- **Inkling 2 Mini's depth mix as one op** (patches 0204-0207, opt-in `GGML_OPENCL_DEPTH_MIX=1`; unset = off, and
  **any value other than `0` or `off` turns it on**; `GGML_OPENCL_DEPTH_MIX=nofold` keeps the output norms as nodes).
  The prefill's depth attention ran as 8-12 nodes a mix call; `GGML_OP_DEPTH_MIX` is the reference's `_mix_kernel` form
  in this tree's OpenCL, a token a work-group. B60, f16 KV, int8 expert tile + wide + 0187 on, the FA port off:
  pp4096 ub 512 771.1 -> 908.1 t/s (+17.8 %), ub 1024 818.6 -> 982.1 (+20.0 %), ub 2048 770.0 -> 917.4 (+19.1 %); at
  the unit's ub 1024, q8_0 KV 816.4 -> 979.2. The kernel is 99.1 ms a pp4096 pass (960 launches, 103 us each) where
  the chain's four probed parts were 765 ms and the reference's own mix kernel 399 ms; the pass's kernel time falls
  5,229 -> 4,431 ms. The prediction (145-290 ms) missed low. Op level: 45 cases and 36 replayed export lines under an
  nmse bound of 1e-10, three reds failing what each must. Answer level against the CPU base made from the card's own
  file (3 chunks): chain 0.001932 nats / 98.21 % same top p, the arm 0.001982 / 98.44 %, the chain with one-ulp noise
  0.0019-0.0021 / 98.3 %; on 6 chunks (about 6,100 tokens) chain 0.002256 / 98.27 %, the arm 0.002261 / 98.34 %,
  noise 0.002346 and 0.002270. With the FA port also on (f16 KV, ub 1024): chain 815.9, the arm 978.5, the port 973.6,
  both **1,215.7 t/s**; the two savings add (831.6 + 813.2 ms against 1,648.2 together). At q8_0 KV on the release
  series (applied tree a52a4c2a): chain 816.6, the arm 980.5, the port 945.7, both **1,171.4 t/s**, and both together
  move the answer by 0.002125 nats against the card's own off arm, inside the one-ulp noise. The task battery at q8_0
  KV (the capital, an arithmetic chain, a JSON extraction from 4,394 tokens, a binary search after 4,095 tokens run on
  300 random cases): 8 of 8 right, the arm off and on. Details: `contrib/llama.cpp/README.md`, 0204-0207, card result
  3. State of the arm: the output norm is folded where the chain norms one mixed column; its five buffers are
  bounds-checked before every launch, not only under `GGML_OPENCL_BOUNDS=1`; unset, the graph and the dispatch are the
  chain's, node for node (the dispatch still counts the graph's depth-mix nodes once, no launch). Provenance: every
  card number here ran the published GGUF; the CPU numbers in the history below (the knob-on KL 0.0015, 381 tokens) ran
  a re-quantized variant with a Q6_K output tensor and compare arms of that one file only. Not run at the units' flags
  or on the B70. The open list (two wrong comments in 0205, `GGML_OPENCL_DEPTH_MIX_OPTS` as a test hook in the
  production dispatch, the reference readings without their tree) is at the end of the patch section.
  - *History of this arm (superseded, kept as the record; what each entry says about the state describes that
    revision only):* see the three entries at the end of this release's list.
- **Inkling 2 Mini decode kernels** (patches 0156, 0157, 0158; **on, no switch**). 0156: Q8_0 `MUL_MAT_ID` on the int8
  dot for a decode batch (the four coda layers' experts). 0157: split-K for one-column matvecs of few output rows (f32
  and flat q8_0). 0158: the three norm clips as one op (`GGML_OP_NORM_CLIP`). Inkling on the B60, three interleaved
  rounds: decode 36.59 -> 38.93 t/s (+6.4 %) at depth 0, 33.72 -> 35.69 (+5.8 %) at 4k, prefill +0.6 %. KL to the CPU
  reference inside the bar on every production model, also at micro-batch 1: the agent 27B 0.01039 -> 0.01035,
  Inkling 0.00201 -> 0.00208 (ub 1), the coder 0.005796 -> 0.005664 (toward the CPU: 0157 takes its 1-D shared-expert
  gate), Dory and Flash-Next bit-identical; a served Flash-Next greedy A/B with MTP gives 6 of 6 identical texts.
  0157's two card-only defects were found and fixed before this: a kernel-argument count, and an f32 slice start in
  floats on float4 pointers (the 27B's KL had gone to 0.54). test-backend-ops carries the production shapes the split-K
  reaches (the 27B's ssm_alpha/beta, the coder's routers, Flash-Next's MTP injects); the red builds fail them on the
  card.
- **`--llama-swa-window`: a window-sized sliding-window KV cache (opt-in, default off).** The library's default sizes
  every SWA layer to the whole context (`swa_full`); the flag sets `swa_full = false`, so the SWA layers keep
  `n_swa + n_ubatch` cells (padded to 256). CPU: Inkling 2 Mini f16 8k 1,536 -> 496 MiB, 32k 6,144 -> 1,264, 131k
  24,576 -> 4,336 (q8_0:q4_0 131k 9,984 -> 1,762; 262,144 at q8_0:q4_0 19,968 -> 3,426); Dory1.0-4B `per_loop` 8k
  3,072 -> 1,200, 32k 12,288 -> 3,504, 131k 49,152 -> 12,720; Gemma 4 E4B 8k 448 -> 168, 32k 1,792 -> 552, 131k 7,168
  -> 2,088. A SWA cache cannot be trimmed to an arbitrary prefix; the context checkpoints already carry its cells under
  `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` (163.7 MiB a full Inkling window at f16), and patch 0153
  (`llama_memory_attn_seq_pos_min`) exposes the attention part's oldest retained position — a hybrid's `seq_pos_min`
  is the max over its parts and the recurrent cell masks it. `src/core/swa_window.h` resumes from the newest checkpoint
  when the retained history starts above the next query's window. Red first: `tests/test_swa_window.cpp` (old
  always-true rule, red 4 of 7) and `tools/swa_ckpt_probe.cpp` (trim-only arm: Dory 5.887903 nats, Gemma 22.814130,
  top token differs; the resume arms same top, mean KL 0.001496 / 0.011592 / 0.022537, inside the answer bar). Dory's
  `last_loop` is refused with the flag: its prefill is chunk-boundary dependent (0.026827 nats floor on the same
  prompt in another batch shape), so a resume cannot be held to the same logits; `per_loop` serves with it. Off by
  default: at the full-size SWA cache prefix reuse is exact without the rule. A build without patch 0153 fails at
  configure. Card (B60, q8_0 KV): 49,152 cells VRAM 21,334 -> 17,382 MiB; decode after a 15,790-token prompt 20.6 ->
  30.5 t/s (+48 %), prefill 333 -> 370; 131,072 and 262,144 cells decode 30.4, needles at 120k and 250k right (262k:
  20,918 MiB after load, 22,031 after the needle); an edited follow-up resumed from its checkpoint (10,836 of 11,351
  tokens reused, 1.6 s instead of 30.3 s; token reuse and time, not logits: that resume restored no sliding-window
  bytes, see the first item, and 1.8.1 refuses it at q8_0 / q4_0, so at the units' q8_0 such a follow-up takes the
  30 s); the agent's checkpoint resume unchanged. CPU depth cost at 16,384
  (llama-bench, one repetition each, f16): Gemma 4 E4B pp 48.33 -> 61.56 t/s, tg64 8.67 -> 12.56 with the window
  (+27 %, +45 %); Inkling pp 18.79 -> 19.87, tg16 7.34 -> 7.94 (its 16-token CPU decode is weight-bound, no separable
  effect; the card's 30.4/31.9 at depth 16,384 against 20.5 q8_0 / 24.3 f16 served full-size is the device evidence).
  Dory and Gemma have no card row with the flag.
- **Inkling 2 Mini's SIGMOID MoE router as one launch** (patch 0159; **on**, `GGML_OPENCL_FUSE_TOPK_MOE=0` turns it
  off together with the softmax arm): 0064's fused top-k kernel gains a sigmoid arm (with the selection bias and the
  renormalised weights); softmax routers keep their kernel. The op test reaches the fused arm (counted) and its red
  build fails 24 cases; Inkling KL to the CPU reference 0.001950 (default batch) and 0.001988 (micro-batch 1), against
  0158's 0.001999 / 0.002078; decode at 4k +0.6 to +1.2 %, prefill unchanged. The residual against the unfused chain
  (KL 0.0005-0.0007) is the sigmoid's exp evaluated in another program.
- **Dense Qwen4 27B plumbing in the llama engine** (patches 0161-0165, **on**: every `qwen4exp` load takes the new
  per-layer rule), ahead of the checkpoint. `qwen4exp` decides MoE or dense per layer from metadata
  (`mlp_only_layers`, `decoder_sparse_step`), loads dense FFN tensors, runs a full-attention layer without QSA indexer
  tensors as dense attention, and requires the GDN/QSA schedule instead of assuming 3:1; the converter writes the
  per-layer metadata, accepts a checkpoint without MTP and reads the GDN geometry from `text_config`. A numpy fixture
  (no transformers model classes, no remote code) stands in for the weights. Evidence: the converter on a torch host
  (CPU only) matches the fixture's GGUF in every tensor and key, with and without an MTP block; on the card (B60) the
  shape suite at the published 27B shapes passes (HC 4 x 5120 rank 640, QSA 24/4 heads at 256 over 2048 cells, GDN
  16/48 at 128, the dense FFN at 14336 and 17408) and the fixture's OpenCL logits match the CPU's (mean KLD 0.000137,
  0.000001 without QSA, also at micro-batch 1); Flash-Next's MoE path keeps its logits (mean KLD 0, same top p 100 %,
  on a synthetic qwen4exp MoE model) (the real Flash-Next file loads and answers identically to 1.8.0 in the release gate above). The real checkpoint decides the layer count, the schedule and the MTP layout.
- **Q8_0 expert prompt batches on the int8 DPAS tile** (patches 0167-0169; **on**, `GGML_OPENCL_Q8_MM_ID=0` or `off`
  turns it off): Inkling 2 Mini's four Q8_0 coda layers took a prompt batch on the flat float matvec (23.2 % of a
  pp4096 profile); they now take the tile the IQ4_NL experts use, with the experts routed into 32-pair tiles and the
  activations quantized per column. Because it shares the int8 expert program, that program is now built at start on
  every sub-group-16 card whether or not `GGML_OPENCL_KQ_MM_ID_I8` is set. Evidence (Inkling IQ4_NL, two rounds):
  pp4096 at ub 512 410.6 -> 522.4 t/s (+27.2 %); the arm's profile share 23.2 % -> 2.1 %; KL to the CPU reference
  0.001952 (same top p 98.50 %) against 0.001950 (98.34 %), and identical at micro-batch 1; the op cases pass and the
  red build (scale dropped) fails 47 of them.
- **The spill guard and the admission tiers** (patches 0160, 0173; **on**, `--llama-allow-spill` opts out of the
  refusal). At start the guard bounds the device demand against the driver's card figure (xe's region total: the B60
  24,480 MiB, the B70 32,656; OpenCL's global size reads 23,256 on the B60 and the agent runs above it, so without the
  xe figure the guard warns and bounds by the smaller number). The demand is libllama's breakdown (weights, context,
  compute), the expert cache's on-card slots and banks from its own accounting, a draft model or in-model MTP context
  from its own breakdown, the process's other device bytes, the other clients, and a 422 MiB growth margin (the worst
  measured growth beyond that prediction, 294 MiB at the agent's 255k needle, plus 128). Host memory placed on purpose
  (a pinned expert bank) is logged and never counted. A start that does not fit is refused with every part named and
  the `--n-ctx` (or expert cache, projected through the cache's own accounting, 0173) that would fit;
  `--llama-allow-spill` keeps the old behaviour with a warning. `/props` carries the accounting (`device_memory`) and
  the verdict. Admission is by tier (`admission_tier` in `/props`): "optimized for" (Inkling 2 Mini, the Qwen3.8 27B
  agent, Flash-Next), "verified" (the coder, Dory1.0-4B, Llama 2 7B for completions, Qwen3-TTS, Qwen2.5-VL-7B) and
  "runs" (any other model libllama loads that passes the guard — **Gemma 4 E4B, Granite 4.2 8B and Mistral Small 3.2
  24B included, which 1.8.0 admitted with the full surface** —: no token mode, `--tool-grammar` refused at start and
  per request, chat routes refused without a template, a start warning with the downgrade count; a model the table
  names keeps its known dialect, any other gets a neutral one). A template-less runs model serves `/v1/completions`
  and answers chat with 400. Before 1.8.1 an architecture or size outside the table was refused at load. Card
  evidence: every production unit starts on its own flags and the prediction lands within 106-172 MiB of the VRAM
  after the first request (agent 23,902 / 24,027, Flash-Next 26,122 / 26,294); Inkling at 65,536 cells with the full
  SWA cache fits (23,459 / 23,585, and a 60k needle answered with GTT at 308 MiB); Inkling at 131,072 full SWA
  (30,834) and Flash-Next with a 40,000 MiB expert cache (53,627) are refused; the latter suggests
  `--llama-expert-cache 19107`, and the restart with it starts and measures 32,402 of the B70's 32,656 MiB after the
  first request (32,192 predicted). A "runs" model on a card: not on record.
- **Request fields and the multi-GPU warning.** `cache_prompt: false` is honoured (it was ignored: two identical
  requests reused 4,092 of 4,096 prompt tokens); `n_predict` is an alias of `max_tokens` (-1 = unset; 0 is refused);
  `arcint: {timings: true}` returns timings on `/v1/completions`. **Fields that would change the result and that
  arcint cannot honour are refused with HTTP 400 naming the field and a reason, instead of being dropped silently**
  (one table, `kRequestFieldRefusals` in `src/core/chat.cpp`; README "Running" lists them); their default values stay
  accepted (an OpenAI SDK's `response_format: text`, `logprobs: false`, `n: 1`, `top_logprobs: null` or `0`, also on
  `/v1/responses`). A load warning names the visible GPUs when there is more than one and no `--device` (and no
  `ZE_AFFINITY_MASK`) was given, and says the model loads on GPU.0 (arcint has loaded on one card since 1.8.0; the
  layer split over several cards is llama.cpp's own tools'; GitHub issue #9). Card evidence (B60, Inkling):
  `cache_prompt` true/true/false/true gives `cache_n` 0/1,397/0/1,397 (prefill 3,024/144/2,926/143 ms), the chat
  route the same; the warning lists both cards without `--device` and is absent with it.
- **Docs: the runtime the numbers need** (GitHub issue #8). README and `docs/docker.md` state the compute runtime,
  kernel and xe module behind the measurements, and the image against native with the same `llama-bench` command on a
  B70 (0.5-2 % slower decode in the image); README says arcint loads on one card and how llama.cpp's tools are pinned
  to one.
- **Inkling 2 Mini's depth mix off the generic F32 GEMM** (patches 0170-0172, 0175-0180). The depth-mix products (a
  tiny-K product batched over the tokens on an 8-slot view, and a 2x4 product per token) ran on the generic and the
  tiled F32 GEMM at about 1-2 ms a call; they now take a batched tiny-K kernel (0171, 0175-0177, 0179) and 0157's
  split-K GEMV in a batched dispatch (0178), **on by default** (0180; `GGML_OPENCL_F32_SMALLK=0` / `GGML_OPENCL_F32_SMALL_M=0`
  turn them off); 0170's wide-N GEMM stays off (`GGML_OPENCL_F32_WIDE_N=1`; no measured gain). The tiny-K and small-M
  dispatches carry a host-side bounds check (`GGML_OPENCL_BOUNDS=1` aborts before a launch that would read or write
  past its backend buffer). Evidence (Inkling IQ4_NL, two rounds): pp4096 at ub 512 522.5 -> 628.2 t/s (+20.2 %; 676.6
  with the int8 expert tile `GGML_OPENCL_KQ_MM_ID_I8=1`), ub 1024 552.0 -> 712.2 with both; decode at 4k 36.0 -> 36.4;
  KL to the CPU reference 0.001979 against 0.001952 (same top p 98.50 %), 0.001949 at micro-batch 1; the op cases pass
  with the bounds check on and the red builds fail them; the agent 27B and Flash-Next (its experts on the CPU, so this
  covers the F32 arms only) give identical logits with the arms on and off; with Flash-Next's layers 28-47 keeping
  their experts on the card (`-ncmoe 28`, 512-token ubatches, the defaults: `GGML_OPENCL_Q8_MM_ID` and the F32 arms on,
  `GGML_OPENCL_KQ_MM_ID_I8` unset) neither 0167-0169's Q8_0 expert tile nor 0171-0179's F32 arms is reached: their red
  builds give the same logits as the green ones.
- **The wide int8 expert tile (opt-in, `GGML_OPENCL_KQ_MM_ID_I8_WIDE=1` or `on`; unset = off)** (patches 0190-0192).
  It runs the int8 expert tile (`GGML_OPENCL_KQ_MM_ID_I8`, IQ4_NL, and 0167-0169's Q8_0 prompt arm, which is on by
  default, so `_WIDE` alone widens that arm) at one work-group a 512-column band instead of 128, so a route tile's
  activations are staged 5 times for a 2,304-row expert instead of 18. Unset compiles nothing new. Evidence (Inkling
  IQ4_NL, I8 on in every arm):
  - Kernel ms a visit (narrow -> wide; the reference stack's per visit beside it):
    - ub 512: gate/up 31.32 -> 26.46 (reference 25.4), down 16.87 -> 13.56 (reference 9.8; trellis-serve @8f8e2fcc on
      the same card, a PTI profile);
    - ub 2048: gate/up 26.12 -> 21.21 (20.3), down 15.26 -> 11.03 (7.5).
  - llama-bench pp4096: ub 512 676.5 -> 722.2 t/s, ub 1024 712.1 -> 765.7, ub 2048 672.4 -> 723.4.
  - Served on the planned unit flags at ub 1024: prefill 671.4 -> 718.4 t/s; decode unchanged (35.17 at 4k, 38.94 at 0).
  - Logits knob on = off: Inkling at ub 512 (direct, mean KLD 0); at ub 1024 / 2048 the same KL and top p against the
    CPU reference. Flash-Next on the B70 (220 W), with its layers 28-47 experts on the card and no expert cache:
    reached (its red gives 0.96). The 27B: no MUL_MAT_ID.
  - With the expert cache on Flash-Next's unit flags: the same greedy texts on and off (bounds on, no abort). Reach on
    that route is not shown.
  - Op cases with bounds on, on the series itself (apply-series.sh on the pin, the applied tree `git write-tree`
    a5610fc1): Inkling's 16 distinct real-shape MUL_MAT_ID cases (0192's 10 IQ4_NL and 0169's six Q8_0) pass 16/16
    with the knob on and off; 0192's two Q8_0 cases that take the Q8_0 prompt arm's fallback (520 rows, not a multiple
    of 16; 520 experts, more than 512) pass 2/2; the run logs the generic path once for their shared key
    (`DOWNGRADE src=opencl op=MUL_MAT_ID type=q8_0 k=256 path=generic reason=no-fast-path`, logged once a key), so a
    per-case path is not shown; the MUL_MAT_ID suite gives 554 of 628 with the knob on (the 74 failures are the known
    mxfp4 set); the red build fails all 16 with the knob on; KL to the CPU reference (`-c 2048 --chunks 3`) is the
    same with the knob off and on at ub 512 (0.001932, same top p 98.208 %) and ub 1024 (0.001917, 98.403 %); no
    bounds abort.
  - The rows above the op cases (kernel times, llama-bench, served, logits, expert cache) ran on a development worktree,
    not the applied series, and were not re-measured on it. That worktree differed from the series in two refusal
    conditions of 0168 (which pass for every shape it ran), in patches 0161-0165 and in a comment.
  - The bounds check follows the weight arguments the kernel is given (the SoA planes or an expert cache's gathered
    stage).
- **The transposing copies as a tiled transpose (opt-in, `GGML_OPENCL_CPY_TRANSPOSE=1`; unset = off)**
  (patch 0187). Inkling's relative-bias table (`ggml_cont(ggml_permute(table, 1, 0, 2, 3))`) and the depth mix's
  `cont(transpose(states))` swap dims 0 and 1, and the pack kernel gathered one side at a 4,100-B stride (74-76 GB/s).
  `kernel_cpy_f32_f32_t01` moves 16 x 16 tiles through local memory. The eligibility is a pure function with a unit
  test fed the graph's real strides (`tests/test_opencl_cpy_t01.cpp`; the first predicate was false for every real
  source and the path never ran — found on the card, red on the CPU since). B60: op 1,334 -> 415 us at
  `[1025, 24, 512]`, 5,306 -> 1,660 at `[1025, 24, 2048]`, 441 -> 356 at `[2304, 4, 512]` (the prediction missed on
  all three); Inkling pp4096 (I8 + WIDE on) 720.6 -> 769.7 t/s at ub 512 (+6.8 %), 763.6 -> 816.1 at ub 1024
  (+6.9 %), 718.5 -> 764.3 at ub 2048 (+6.4 %), three interleaved rounds; at q8_0 KV ub 1024 763.5 -> 816.3. Logits
  knob off against on: mean KLD 0, top p 100 % on Inkling, the 27B and Dory at ub 512 / 1024 / 1; CONT suite off and
  on; the red fails 5 cases. Reach: 0 eligible copies in the exports of Flash-Next, the 27B and Dory; Inkling only.
  Decode: eligible at T = 1 by the export, not measured. `GGML_OPENCL_CPY_TRANSPOSE_DEBUG=1` names the failing term.
  Record: `contrib/llama.cpp/README.md`, 0187.
- **Test only:** patch 0208 adds Inkling's expert DOWN against the fused GATE_UP to test-backend-ops' perf
  list; nothing in a served path changes.

**Known limits** (see the README's "Known limits"):
- Inkling 2 Mini needs every layer on the card: a partial offload faulted at `-ngl 12` (the depth mix's state store is
  a graph leaf that CPU layers write through views; measured on the development tree, by code also in 1.8.0, patch
  0148).
- The opt-in Inkling prefill switches are measured on the B60 only. Served once at an Inkling unit's own flags
  (262,144 cells, `--llama-swa-window`, q8_0 KV, ub 1,024, the 400a7dd1 fixture): prefill 764.3 t/s with the switches
  off, 1,067.5 with `GGML_OPENCL_DEPTH_MIX=1` and `GGML_OPENCL_FA_PORT=1`, decode level, the answer right.
- `GGML_OPENCL_DEPTH_MIX` takes `0` or `1` (and `nofold`); any other value currently turns it on.
  `GGML_OPENCL_FA_PORT_PROBE`, `GGML_OPENCL_FA_PORT_RED`, `GGML_OPENCL_CPY_TRANSPOSE_RED` and
  `GGML_OPENCL_DEPTH_MIX_OPTS` are debug arms (the probe and the reds give wrong answers by design); none acts unless
  its feature's switch is on. Do not set them on a serving unit.
- `set_tensor`'s q8_0 / q4_0 conversion to the split layout is keyed on a whole-tensor write, not on weights: a
  whole-tensor write into a non-weights q8_0 tensor would convert it. No served path does that today (a cache restore
  writes views and at most the window's cells); a weights-only rule is owed for 1.8.3.
- The CPU-miss staging buffers of the expert cache are allocated once; a layer registered later would launch without
  them (code reading; not shown to happen).
- With more than one KV stream (unnamed lanes, `kv_unified` off) an f16 restore into a stream other than the first
  lands in the first stream's rows: the generic write omits the view offset that the read adds (code reading; any
  multi-lane start with a non-unified cache). The fix is planned for 1.8.3 with the q8_0 / q4_0 write.
- The checkpoint refusal keys on the model's sliding window as libllama reports it (`llama_model_n_swa`). DeepSeek4
  reports 0 although its cache is sliding-window and hybrid, so a DeepSeek4 start (tier "runs", not served here) is
  not covered (code reading).
- A Qwen4exp GGUF that carries neither `attention.recurrent_layers` nor `full_attention_interval` now fails to load
  (1.8.0 assumed an interval of 4).
- 1.8.0's S3 (the bias dispatcher's GQA decode variant has no fallback if it fails to build) is still open; the 1.8.0
  known slow paths in `tests/acceptance/expected-downgrades.json` are unchanged.

History of the depth-mix arm (superseded by the current entry above; kept as the record; what each says about the
state — "no speed row is claimed", "the model no longer folds the norm", "bounded under `GGML_OPENCL_BOUNDS=1`", "no
card run of this revision", "the card arm decides" — describes that revision only):

- **Inkling 2 Mini's depth mix as one op** (patches 0204-0207, opt-in `GGML_OPENCL_DEPTH_MIX=1`). The prefill's depth
  attention (`src/models/inkling2.cpp:191`) ran as 8-12 nodes a mix call: a copy of the k+1 states as a transposed view
  (341 ms of a pp4096 pass), the first product on 0178's split-K GEMV (309), the weighted sum on 0171's tiny-K kernel
  (82) and the query repeat (33) — 765 ms, 12.7 % of the 6,042 ms pass (`measured-here`, B60, ub 512, before this
  series). `GGML_OP_DEPTH_MIX` is the reference's `_mix_kernel` form in this tree's OpenCL: a token a work-group, fp32,
  the states read once into registers, the softmax and weighted sum on that copy, an output RMSNorm folded where the
  chain norms one mixed column with one weight (an SWA layer without messages, the ffn, the output); the store's last-row
  cpy, the repeat and the per-column cont go with it. The first card run (`measured-here`, B60) showed the path
  never running - every op case "not supported [OpenCL]", no TAKEN line, no DOWNGRADE line: `supports_op` had also
  required each tensor's device storage, which is null there by design, so the node went to the CPU silently. The
  decision is now types, shapes and strides only (the shared rule), device storage is the dispatch's assert, every
  refusal logs a DOWNGRADE line and a graph that takes fewer nodes than it was handed says so at WARN; the device-free
  test now reads that `supports_op` case as text and fails on a `->extra` or a missing refusal line, and its stride
  literals are the exported graph's (store `[2304, 5, tokens]`, row step 9216, slab step 46080, k 1..4). The second card
  run (`measured-here`, B60) executed the suite: 16/19 OK, the red 19/19 failing, and the 3 failures were exactly the
  folded-norm cases (ERR ~2), while the model run page-faulted (446 read faults at a [2304,512]-slab spacing, ~57 slabs
  - the folded calls' count). Two defects are named: the folded-norm path's local slots aliased the first reduction's
  results (a sub-group race, fixed: the norm's quantities sit past them and the reduce takes a base offset), and a norm
  weight through a `reshape_2d` view is storage this tree cannot verify on the host (now refused, `nw-view`). **The model
  no longer folds the norm** - the norms stay the chain's nodes, and the op suite carries no `with_norm` case until that
  path has its own card evidence - so the arm's taken path is the one the card proved 16/16, and the arm's bounds are
  always on, aborting with the buffer's name instead of faulting. **No speed row is claimed for these patches yet**: the
  plan, the predicted numbers against both of 0187's baselines and the card command list are
  `contrib/llama.cpp/README.md`'s 0204-0207 section. Unset, the
  graph is today's node for node, decode and every other model untouched; `DEPTH_MIX` leaves a `DOWNGRADE` line with its
  reason, one fixed `TAKEN` line marks the first taken call, `GGML_OPENCL_DEPTH_MIX_STATS=1` counts the graph's calls, and
  every launch is bounded under `GGML_OPENCL_BOUNDS=1`.
- **The depth mix's two card failures, named and fixed** (patches 0204-0207, still opt-in `GGML_OPENCL_DEPTH_MIX=1`;
  `code`, and `measured-here` on the recipe host for the replays - no card run of this revision yet). *The page fault*
  was not in the arm's kernel: Inkling 2 Mini is the loop model, its cross-pass `messages` are a mix result (the bank
  store, k 1, four query columns), the arm took that call, and `build_layer`'s `message()` read the arm's
  `[n_embd, n_tokens, 4]` dst with the chain's `[n_embd, 4, n_tokens]` strides - a row step of 4,718,592 bytes at ub 512,
  one row at the start of each `[2304, 512]` slab, in a tensor four slabs long; the copy behind it read past the buffer.
  Every reader of a mix result's columns now goes through one function that knows both layouts and asserts the view
  stays inside its source (`ggml_view_within_src`, new). *The three folded-norm op failures* were one missing line:
  `depth_mix.cl` never added the norm weight's offset. The entry above's second "named defect" (a norm weight through a
  view) and its reading of the fault are **retracted**; the fold is back (`=nofold` keeps the norms nodes, for a card
  bisect), the `nw-view` refusal is gone. New device-free test `depth-mix` in the recipe's unit set: the rule on 69
  lines of the exported graph (39 prefill calls accepted, the decode lines and ten variants refused, red first against
  the handed-over rule and an accept-all rule), the launch plan the dispatch binds from, `depth_mix.cl`'s own text run
  on host threads against the CPU op (nmse <= 2e-14; the red build without the offset > 100), and the fault's read
  (flagged before, clean after; `fault-before` crashes with a READ in the copy under ASan). The op cases are the
  exported shapes only (45), with the bank's four columns and their readers. The prediction is revised to 150-300 us a
  call, 145-290 ms a pass against the chain's 765 and the reference's 399 (`inference`); card commands in
  `contrib/llama.cpp/README.md`.
- **The depth mix mixed raw states** (patches 0204, 0205, 0207; found by an independent code read, `code` and
  `measured-here` on the recipe host). The chain and the reference mix the NORMALIZED states (the chain's `rms_norm`
  output feeds the score product and the weighted sum; the reference's `pw = p / sum(p) * inv`); the kernel and the CPU
  op weighted the raw rows by `p` alone - a per-state reweighting a following norm does not undo, and one the op cases
  and the replay could not see, since both compared the op with its own CPU twin. The unit test now builds the model's
  chain node for node on the exported shapes and compares the op with it, the states at different scales: the previous
  revision fails 16 of 16 calls (nmse 0.0091 .. 0.64), the fix agrees to 2e-13. Knob on against knob off on the CPU
  (llama-perplexity, 381 tokens): mean KL 0.0015 nats, same top p 98.95 % folded and 99.21 % with `=nofold`
  (knob off twice: 0, 100 %) - the KL well inside the bar, the folded arm's top p at its 1-point edge on too few tokens
  to decide; the card arm decides. `-DDEPTH_MIX_RED` now doubles one state's weight (every case must fail; the old red
  was cancelled by the folded norm on 12 cases), `-DDEPTH_MIX_RED_RAW` is the red of this defect.

## 1.8.0 — 2026-11-22

Release gate against 1.7.0 (`measured-here`, 2026-11-22, RC 64ad74b0 = the release code; the 1.7.0 package and its llama tools against the RC's; B60 at a 165 W cap, B70 at 220 W). **The existing models** (0147, 0149 and 0150 touch generic OpenCL ops): the agent's 27B Q4_K_M at micro-batch 1 against the CPU Q8_0 reference, mean KL 0.010389 / 96.313 % top-1 on both (1.7.0's own gate figure); the iwo4 coder file and Dory against a 1.7.0 run, KL 0 and 100 % top-1 (the same logits); Flash-Next (experts on the CPU) against a 1.7.0 run, KL 0, 100 %. llama-bench pp512 / tg128 old / new, alternating: the agent 1024.3-1024.8 / 1025.1-1026.1 and 19.72-19.74 / 19.73-19.74; the coder 1807.9-1808.9 / 1808.0-1808.7 and 70.14-70.21 / 70.12-70.13; Dory 1941.3-1944.7 / 1920.5-1932.5 (spreads of 4-22 t/s) and 34.47 / 34.37-34.41. The agent's 12-answer arms on its unit flags (MTP 5): 48.25, 46.01 / 47.13, 47.64 t/s, identical texts, draft acceptance 49.3 % in every run. Flash-Next's 12-answer arms on its unit flags (B70, IQ3_S, MTP 3): old 42.50 / new 42.95, 43.56 t/s, identical texts, draft acceptance 73.0 % in every run (a first old run was lost to a port collision with a parallel window; a rerun's new arms read 44.84 and 43.99 with the same texts, its old arms ran beside a recipe build on the shared host and are not counted); its downgrade keys are the accepted ones on both. No downgrade line new. The op suites on the B70 with the release tools: CONCAT 123, REPEAT 15, SCALE 6, SIGMOID 8, SWIGLU 24, SITU 6, FLASH_ATTN_EXT 3,173 (B70; the two new 0152 cases red on 0150). **Inkling 2 Mini:** mean KL against the CPU reference at 32,768 tokens 0.005965 / 98.065 % top-1 with q8_0 KV (f16 0.005306); the needle found at 64,000 and 120,000 tokens with q8_0 KV on the B70 (131,072 cells), and on the B60 unit's own arguments (q8_0 KV, 49,152 cells) at 45,000 and 8,000 tokens (21,935 MiB, GTT 260 MiB); the acceptance task 10/10 at effort low; two concurrent lanes answer right. The xe kernel log counts no new wedge, CAT error or job timeout in the gate windows.

- **New: Thinking Machines' Inkling 2 Mini** (`inkling2_loop`: 26.4B total / 3.4B active, 24 physical blocks with the core 6-17 run three times, a learned relative-position attention bias, per-head sinks, a short-conv state, 128 experts top-8; the GGUF from ggml-org's conversion). The port is patches 0133-0139 and 0145 (the CPU gate against mainline llama.cpp: mean KL below 5e-7); arcint admits the architecture and serves it with its own chat dialect (the shipped template rendered by minja, byte for byte as mainline's; tool calls as JSON objects; the reasoning block parsed). Served on the Arc Pro B60 (165 W cap) and the B70 (220 W), IQ4_NL, `measured-here`: B60 pp512 429.1 / 397.4 / 337.5 and tg128 36.6 / 33.7 / 29.9 t/s at depth 0 / 4,096 / 32,768; B70 pp512 671.9 / 640.6 / 561.4, tg128 45.3 / 41.6 / 39.0; mainline llama.cpp's Vulkan backend on the B60: pp512 33.3 / 32.3 / 30.1, tg128 8.3 / 10.1 / 10.2. The acceptance task 10/10 at effort low and medium; mean KL against the CPU reference 0.0019 at 2,048 tokens, 0.0053-0.0059 at 32,768 (f16 and q8_0 KV); the needle found at 64,000 tokens.
- **Flash attention with an indexed relative-position bias and sinks** (0140-0144, 0146): a bias table and a per-(query, key) bin index as extra sources of `FLASH_ATTN_EXT` (arcint's own slots), with a CPU reference, tests, and the OpenCL decode (GQA and split kernels) and prompt (XMX, dpas and dpas2) kernels. The 9-64-row single-batch shape is declined on purpose (a known slow path).
- **Fixed before release (0152): the bias in the quantized pairs' prompt path.** A quantized K/V is dequantized to f16 in blocks of 16,384 keys and run by the f16 prompt kernel with the softmax carried between the blocks; the kernels advanced the mask by the block's first key but read the bias bins at the block-relative key, so every block after the first took the first block's bins. With q8_0 K and V the mean KL at 32,768 tokens was 0.0370 (same top 94.6 %) against 0.0053-0.0059 for f16 or one quantized side, and the needle at 64k and 120k was missed. After the fix 0.005965 / 98.065 % (the CPU's own q8_0/q8_0 0.005908), and the needle is found at 64,000 and 120,000 tokens. Two new test-backend-ops cases run the quantized prompt path with the bias in one and in two blocks.
- **Speed work for Inkling, all on the B60** (`measured-here`): 0147, small CONCAT/REPEAT kernels (tg128 23.4 -> 28.5 t/s); 0148, the depth mix as one stack instead of concat chains (CONCAT 548 -> 288 and REPEAT 120 -> 0 nodes a decode graph; +1.4 %); 0149, OpenCL SIGMOID on a strided f32 input — the expert activation's gate (a view) had been a CPU split per expert layer, 48 blocking round trips a token: pp512 185 -> 418 t/s, tg128 29.5 -> 34.9; 0150, the SITU activation as one GLU op (-384 kernels a token; tg128 +4.9 %). 0147 and 0149 touch generic OpenCL ops (see the release gate for the other models).
- **`reasoning_effort` for templates with their own effort map** (Inkling's): "off" and `enable_thinking=false` without a level render as none; a number or a numeric string ("0.45") in [0, 0.99] reaches the template as the number; any other name is a 400 that lists the allowed set, instead of the template's exception; a request without a level gets the template's default (0.9). Other templates unchanged. The effort curve (8 points x 5 tasks x 2 runs, `docs/campaigns/inkling2-mini-b60.md` on the `qfndev` branch): only long tasks scale with the level; 0.0 does not minimise reasoning.
- **Known slow paths for Inkling (accepted by the operator, listed in `tests/acceptance/expected-downgrades.json`):** the FA row-block shape, the small f32 loop-control products, the coda layers' Q8_0 `MUL_MAT_ID` on the generic path. **Not in 1.8.0:** image input (the GGUF carries no projector); the full-size sliding-window cache (about 99.6 KB of KV a token at q8_0) limits the B60 unit to 49,152 tokens. **Known issue (the release review, S3):** the bias dispatcher asks for the GQA decode variant for 4-8 query rows and aborts if that kernel failed to build on a card (both cards here build it); a fallback to the split kernel is owed for 1.8.x.
- **Sampling with top-k off no longer sorts the vocabulary.** With top-k 0, top-p 1.0 and min-p 0 (the pi adapter's card settings, for one), every sampled position sorted all 248,320 candidates: a served pi session at temperature 0.8 spent 354.9 s of 900.4 s of decode in the sampler (`measured-here`, B60). That case now draws in one pass over the row in token order (the same softmax, so the same distribution; for a given seed the token can differ from the old order). Per draw on the recipe host's CPU: 18,278 us before, 728 us after (top-k 20: 193 us). Every other setting (top-k > 0, top-p < 1, min-p, greedy) gives the same tokens for a seed as before, pinned by golden sequences recorded on the previous commit; a 200,000-draw chi-square over 63 equal-mass bins checks the distribution (58.1 against a 0.999 threshold of 103.4; a walk that skips every 16th token reads 51,709). Implemented by Inkling 2 Mini (Thinking Machines, via a cloud provider), briefed and reviewed by Claude.
- **The patch series applies in byte order whatever the locale** ([GitHub issue #6](https://github.com/marfrit/arcint/issues/6), reported against 1.7.0). The recipes applied `contrib/llama.cpp/patches/*.patch` in the shell's glob order, and that order follows the locale: under en_US.UTF-8 the collation ignores punctuation, puts `0129-` after `0129k-` and `0130b1-` before `0130b-`, and the series stopped at `0129b` (`measured-here` on the recipe host with the v1.7.0 series: en_US.utf8 applied 55, C all 98). The build hosts ran a C locale, so no release build saw it. `contrib/llama.cpp/apply-series.sh` now applies the series one patch at a time with `LC_ALL=C`; the arcint, arcint-stt and arcint-imggen recipes, `flatten-release.sh`, `contrib/llama-loan-kld/build-tools.sh` and the README instructions use it. `tests/python/test_patch_series_order.py` checks the order under en_US (red with the `LC_ALL=C` lines removed).
- **`--device` picks a card, not a platform.** Two Battlemage cards share one OpenCL platform, and arcint assumed a platform per card: `--device B70` matched nothing, and with one card named, libllama spread the model over every GPU of the platform (the agent held 14.8 GB on the B70 and 10.3 GB on the B60 while its log named the B60). Now a name word must match exactly one GPU, `GPU.N` counts GPUs over all platforms (the old layout's answers are unchanged), `GGML_OPENCL_DEVICES` is set for one card too, libllama, the MTP head and the DFlash drafter get exactly the picked device, and a ggml device list that is not the pick refuses the start. Card runs without `ZE_AFFINITY_MASK` (`measured-here`, B60 + B70): `--device B70` and `GPU.1` hold memory on the B70 alone (5,703 MiB, 2 MiB on the B60), `B60` on the B60 alone, the agent's and Flash-Next's own unit arguments load on their card only and answer, a conflicting `GGML_OPENCL_DEVICES=0:0` is named and replaced; 1.7.0 refuses `--device B70` (the red case). Implemented by meseeks (a private DeepSeek-V4.1-Flash quant) with a test-writing second session; 9 unit cases, 7 red mutations.
- **The B70's own 2D GEMM tiles** (patch 0132, `GGML_OPENCL_KQ_2D_DEVICE=0` turns it off): searched on the card and selected by its device id; the dense 27B's prompt +0.66 % at 4,096 tokens on the built patch (+0.36 % at 512), the same logits to the last digit, MUL_MAT 2941/2941 (`measured-here`, the record in `docs/campaigns/kernel-autotune-ga.md`). Any other card is unchanged.
- **Alchemist (the Arc A770) is untested from this release on.** The A770 left the development host on 2026-11-19, so 1.7.0 is the last release gated on one. Its paths stay in the kernel series (int8 DPAS without local memory, 0099 and 0102-0104; the sub-group 16 tiles); no gate runs them on a card. Its last measured state, on the 1.7.0 package with the coder it served: `docs/a770-reference.md` (`measured-here`: the needle at 104,000 of 192,000 at the service's full 196,608 context, decode 76.4 t/s at 4k and 17.2 at 192k, the acceptance task 10/10, mean KL 0.0406 / 0.0571 nats against the F16 model on two panels, the same file on the CPU 0.0413).

## 1.7.0 — 2026-11-18

Release gate against 1.6.2, same window (`measured-here`, 2026-11-18, RC 8588e41f = the release tree, the deployed units' flags, A770 GT at 2000 MHz; card windows on the earlier trees found 0131k and the overlap defects below). Llama-bench-style rows of the candidate (pp512 / tg128), Llama 2 7B Q4_0: A770 2608.53 / 70.21, 2375.13 / 66.00 at q8_0:q4_0; B60 3986.91 / 80.69, 3802.60 / 78.88. The coder and the agent A/Bs pass (figures as 1.6.2 / candidate). The coder (the unit's iwolucion v4 model with the GDN replay; the baseline arm its own 1.6.2-era build): prefill at 41k 892.30 / 892.35, decode means 50.80 / 50.80, 54.45 / 54.45, 48.75 / 48.70 with identical texts in every run of both arms, 12 answers 75.52-75.85 / 76.25-76.32 t/s, the task 10/10 x3. Flash-Next (IQ3_S, 4 rounds): prefill at 20k 538.72 / 538.67; the decode cell is **red, accepted, variance class (precedent 1.5.2/1.5.4)**: decode means 33.45 / 33.38, spreads 5.68 % / 7.79 %, the sampled answers 3 / 3 distinct texts across the arms' 4 runs each, so no run carries a majority answer and every run is gated; in a card window the same cell read 33.60 / 33.90, spreads 3.87 % / 0.59 %, 2 / 3 distinct texts, gated on the majority answer. Flash-Next does not run the KV window. The agent (with the replay): prefill at 55k 706.85 / 707.75, at 138k 499.70 / 500.15, identical texts, 12 answers 48.76-48.88 / 50.35-50.36 t/s (the texts differ, 56.3 / 56.2 ms a verify); at the unit's full context (262,144) the needle at token 104,000 of a 256,144-token prompt found, prefill 346.8 t/s, decode 12.68 t/s, a peak of 24,196 MiB; the server logged 4 lines `seq_rm: cannot roll back 1 (2) tokens, only 0 kept` on that request, as in a card window (a known item, the answer unaffected). Answers: mean KL to the CPU reference identical to the last printed digit for Llama 2 7B Q4_0 on both cards (A770 0.001041 / 98.652 % top-1 at batch 512, 0.000375 / 99.118 % at batch 1; B60 0.001046 / 98.824 %, 0.000375 / 99.118 %) and for the agent's 27B Q4_K_M at micro-batch 1 on the B60 (0.010389, 96.313 %, per chunk too). The op suites pass on both cards (Q4_0 223, Q8_0 213, Q4_K 132, Q6_K 81, `GET_ROWS` 53, `GATED_DELTA_NET` 68 with the replay); FLASH_ATTN_EXT on the release tools: B60 3154 of 3154 (1.6.2's tools 3077), A770 3133 of 3133 with the 21 paged cases declined (on RC a6aae398 it aborted at the first of them: 0131k below). Downgrade lines: none new on the coder, the agent and Flash-Next. Dory's checks (11 of 11), AREX's tool call and the agent's thinking budget pass. The KV window refuses a start without `LLAMA_KV_STREAM_UNSAFE=1` and, with it, answers the capital before and after and finds the needle at 120,000 tokens of 131,072 with a 1,024 MiB window: 170.5 ms a decode step (22.00 t/s), the overlap 1,591 nodes issued ahead, none fallen back. The xe kernel log on the card host counts no wedge, CAT error or job timeout.

- **New, opt-in and experimental: the KV window (KV streaming), so a context larger than the card's free memory can be served** (patches 0119-0123, 0125, 0126 and 0129-0131n; the design and its increments I1-I5 in `docs/campaigns/kv-streaming-design.md` (on the `qfndev` branch), the patch record in `contrib/llama.cpp/README.md`). A fixed pool of KV-cache pages stays on the card (`--llama-kv-resident MiB`); the rest of the cache lives in USM host memory, and before each attention layer reads it, that layer's streamed pages are copied into one of two ring slots. Flash attention reads the pool and the ring through a page table (`ggml_flash_attn_ext_set_pages`, `ggml_flash_attn_ext_set_host`). With `GGML_OPENCL_FA_PAGED_OVERLAP=1` the copies run on a second (copy) queue beside the attention of the layer before, ordered by events: a copy into a slot waits for that slot's last reader, and an attention waits for its slot's copy. The next step's first layer is copied during the current step's last attention layers.
  - **Turning it on:** `LLAMA_KV_STREAM_UNSAFE=1` in the environment *and* `--llama-kv-resident MiB` (1-4095) on the command line; on the 24 GB card only, with `--llama-kv q8_0:q4_0` and flash attention. Without the environment switch a start with a budget is refused (`src/config.cpp`); a card or a KV type it cannot serve is refused before the model loads (`src/exec/kv_stream_refusal.h`). Nothing streams without the flag: the default path builds no page table and enqueues no extra command (`code`, the release review).
  - **Why opt-in:** it is measured, not production-proven. No unit serves it; every number below comes from development windows on one card, and the link it streams over decides its worth (the 24 GB card on PCIe 4.0 x8 here).
  - **Measured** (`measured-here`, the release tree, the B60 on PCIe 4.0 x8, Qwen3.8-27B UD-Q5_K_M, q8_0:q4_0, MTP 5, greedy 256-token answers after a prefix of public source code): with the overlap the answers are the serial stream's bit for bit (the full answer's md5, accepted and proposed drafts, verifies) in every run at full speed and with the host's timing varied, and `GGML_OPENCL_FA_PAGED_VERIFY=1` (every streamed row an attention reads, hashed against the host store; 1,232 nodes) and `=4` find no mismatch. At 30,000 tokens with a 256 MiB window 92.5 ms a decode step with the overlap against 127.0 without; at 120,000 of a 131,072 context with a 1,024 MiB window 170.6 against 292.6 (22.0 against 12.8 t/s), the needle at token 104,000 found. Answer level at micro-batch 1 (every token its own decode): context 8,192 with a 64 MiB window, KL against the CPU Q8_0 reference over 8,192 scored tokens equal with and without the overlap to the last printed digit (mean KL 0.003293, top-1 98.266 %). The development windows' overlap figures before 0131m/0131n (262 against 453 ms at 261,000 tokens; 116 against 161 at 65,536) were taken with the two ordering defects below and are withdrawn; 261,000 tokens were not re-measured.
  - **Diagnostic and test switches** (development only; each says its value in the log and counts its effect): `GGML_OPENCL_FA_PAGED_VERIFY=1..4` (hashes of the copied pages before and after the reads; 4 checks without a host wait), `GGML_OPENCL_FA_PAGED_VERIFY_SELFTEST` (writes a byte so the detector must fire), `GGML_OPENCL_FA_PAGED_DELAY` / `_DELAY_AT` (lengthens the reads to widen a race window), `GGML_OPENCL_FA_PAGED_NOFIX` / `_NOCONSUME` / `_OVERLAP_NOWAIT` (red arms: drop one ordering), `GGML_OPENCL_FA_PAGED_TIMELINE` (device timestamps of the request's first split-decode graph), `GGML_OPENCL_FA_PAGED_SYNC`, `_DEBUG`, `_DUMP`. Kernel variants tried for the streamed decode and kept behind switches as measured negatives: `GGML_OPENCL_FA_DECODE_V2` (double-buffered V stage, +8 % ms a step), `GGML_OPENCL_FA_DECODE_PRE` (V register prefetch, +17.7 %), `GGML_OPENCL_FA_GQA_NOPRIV` (no private memory, neutral to +1.5 %); their `_BROKEN` forms are red arms. Set, V2/PRE/NOPRIV replace the production GQA decode kernel for every model.
  - **Known gaps:** the timeline records no copy stamps on the build that stamps the commands' own events, so its copy-versus-read ordering is not shown on a card yet; VERIFY=4's "read vs re-hash" counter is high on every arm, the red included, and is not explained; the request-end totals lag by one graph, and VERIFY=4's counts print on the next request's line (or never for the last); NOPRIV skips the work-group and local-memory check V2 and PRE make; the three overlap orderings 0131j closes (below) were found by reading the code, not seen failing, and no card arm exercises them. Bytes over the link are not hidden on a prefill. The budget is a 32-bit byte count (below 4096 MiB). The request-end summary's totals lag one graph, so a mismatch in a request's last graph is counted in the next request (a card window showed a mismatch line beside a summary of 0). A served lane layout (`--parallel` or named lanes) with the KV window fails at the first decode, not at the start (`kv_stream_refusal.h` has no lane rule).
- **0131j: the overlap keeps each slot's last reader across a graph, flushes the marker the copy queue waits, and keys the next-step prefetch by the layer** (the 1.7.0 release review, `code`). Node 1's copy in the reused-prefetch branch had no wait once the previous graph's readers were dropped at a new graph, so a graph that follows without a host drain could overwrite a slot its predecessor's last attention still read; a decode step drains through the logits read, which is why the windows above could not meet it. Device-free cell `fa-paged-overlap-order`, red on the series up to 0131i.
- **0131k, found and fixed before release: the paged attention predicate accepted shapes the dispatcher aborts on or runs without the page table, and read the split-decode kernels from the wrong slot** (the 1.7.0 gate, `measured-here`, and its review, `code`). The release tools' FLASH_ATTN_EXT suite aborted on the A770 at the first paged case. A 1-8-row paged decode runs on the GQA kernel; the predicate checked only the split decode that opens the path, so a card with the split but no GQA kernel (the A770) was accepted by `supports_op` and aborted in the dispatcher. Every other 1-8-row shape counted as the f16 conversion, which takes 9+ rows only, so on the B60 such a call (reachable with `GGML_OPENCL_FA_GQA=0`, `GGML_OPENCL_FA_INTEL_SPLIT=0`, or a model with 16 query heads per KV head) ran the split kernel (or, with the split off, the generic decode kernels) over the pool rows without the table, silently. Both callers also indexed the split-decode array (q8q8, q8q4, q4q4) with the GQA arrays' index, which starts at f16: the agent's q8_0/q4_0 pair read q4q4's kernel, q4_0/q4_0 read past the end of the array, and `supports_op` saw none of these kernels before the dispatcher's first lazy build. Serving could reach none of it: arcint refuses the KV window off the B60, and with the agent's shapes and no switch set both predicates accept the same shapes and dispatch them the same way. The predicate now follows the dispatcher's order (GQA decode for 1-8 rows, the wide call or 0028's row blocks for 9-64, the conversion for the rest, which needs the pair's prompt kernel); declined shapes go to the CPU, which reads the table. The caps read each kernel by its own slot after the same lazy build. Any paged call that still reaches a kernel without the table aborts. Device-free cell `fa-paged-predicate`, its new cases red on the 0131j header. On the release tree: A770 FLASH_ATTN_EXT 3133 of 3133, the 21 paged cases declined; B60 3154 of 3154.
- **0131m and 0131n, found and fixed before release: the overlap changed served answers with timing** (the 1.7.0 gate, `measured-here`; the mechanisms `code`). At 30,000 tokens the overlap's answer differed from the serial stream's (md5 1759821941af against 5f932b72915b) and moved between runs. Two defects: (0131m) 0028's row blocks split a 9-64-row call that does not fit the wide GQA call into 8-row calls that re-enter the dispatcher with a copy of the node, so for a paged call (a question's prefill of about 20 tokens) the copies ran outside the overlap's chain, and the next graph reused a ring slot the blocks had overwritten (`VERIFY=1`: node 0's ring row 0 wrong in all 8,216 chunks); paged calls now take the conversion instead, in both streams, and the wide call also requires the merge kernel it launches. (0131n) the overlap's after-step, which arms the slot's last-reader event and issues the next layer's copies, ran only on two of the dispatch's exits, and the prompt conversion returned without it, so a copy two layers on waited nothing while the conversion could still read the slot; it now runs on every exit. With 0131m alone the answer still moved at full speed (0131m without 0131n: md5 5f932b72915b and c1da3368f9af against the serial 98d05d0226bc at full speed, equal only under VERIFY=1's host waits); with both it equals the serial stream. A store-generation guard tried first refused nothing and is not in the release.
- **`--kv-resident MIB` for llama.cpp's common tools** (0131i): `llama-perplexity` and the other common tools take a KV window, which is how the answer-level arm above ran. It has no opt-in gate (libllama's own refusal went with 0123zzzzz3); the tools are not in the package.
- **`GGML_MAX_SRC` is 12** (0126): the paged attention node carries the page table, the plan and the two host stores as sources. Every `ggml_tensor` grows by 16 bytes.
- **Verify rows 9 to 64 run as one call on the B60's GQA kernel** (patch 0124, on by default; `GGML_OPENCL_FA_WIDE_VERIFY=0` keeps 0028's blocks of 8 rows). A verify of several sequences in one ubatch, or a short prompt tail, took the GQA kernel once per 8 rows and staged K/V once per block. Measured on the B60 (`measured-here`, the agent's command line, a 122,880-token prefix): a 10-token tail 561 / 560 ms against 653 / 652 switched off (-14 %); answers (the 27B Q4_K_M at ubatch 10, 32 chunks of 512 against the CPU Q8_0 reference) mean KLD 0.009329 against 0.009322 switched off, top-1 96.752 % against 96.777 %; the op suite's red copy fails exactly the wide cases. The A770 builds no GQA kernel: no change there. A 16-tile build (128 rows) is left out, its trade against every decode step unmeasured.
- **The GDN replay (`LLAMA_GDN_REPLAY=1`) is right on both cards, and the coder can use it** (patches 0127, 0128 and a fix in 0000-07's qwen35moe builder). The replay kernel carried no sub-group size declaration, and its block reads and `m*SG` indices hold only at that size: the replay state was wrong from the first launch on the A770 and the B60 alike (`measured-here`, a card window: 58/66 `GATED_DELTA_NET` cases, the 8 replay chain cases failing with max |diff| 1.3-1.6). The dense agent's served replay arms had passed the answer-level bar regardless (their KL and needle did not reach the state), which is how the defect survived 1.6.x; the chain cases had never run on a card. qwen35moe (the coder) left the replay rows input unread and asserted on the first decode. With the fixes: 68/68 on both cards (a card window; without 0127 the same 8 fail again); the coder with replay on the A770 answers the capital, prefills 32k at 1,031.5 t/s (1,065.9 without), decodes at 65k at 34.6-39.7 t/s and scores the acceptance task 10/10. 0128 puts the coder's head geometry in the op suite.
- **A checkpoint's bytes are allocated, not zero-filled** (`src/exec/bytes.h`). The slot checkpoint (about 150 MiB on the 27B agent, inferred from the state's size) and the drafter's carried state were value-initialised before llama.cpp overwrote every byte; `Bytes` default-initialises instead (same interface, same bytes at every call site; `tests/test_bytes.cpp`, red on `std::vector<uint8_t>`).
- **Documents:** llama.cpp forks and engines read at source against arcint (an RDNA4 fork, inferzero's Level Zero kernels, Strata's pull request #4185, with the IQ4 select tree timed on the B60: not adopted); `docs/llama-engine.md` names Flash-Next's default quant (IQ3_S since 2026-10-20, IQ3_XXS the rollback).
- **Dory's start-time card memory forecast is rebuilt from a measurement, and every Dory start logs it.** Up to and including 1.6.2 the forecast was the file's tensor bytes plus the KV cache against 92 % of the card's OpenCL memory. Measured against the driver's resident VRAM (`measured-here`, 2026-11-12, the A770, 1.6.2, the Q5_K_M file, 2 loops, `last_loop`, `q8_0:q4_0`, one lane, contexts of 8,192 / 32,768 / 65,536 / 131,072 cells with prompts to 90 % of each at micro-batch 512; at micro-batch 256 the load lines at 8,192 and 131,072 cells and one filled peak at 8,192) that figure was 269 / 325 / 405 / 533 MiB below the four peaks: it counted 642 MiB of the file that libllama keeps in a host buffer (`code`: the input layer with the token embedding), and had no term for the compute buffer or for the memory the card holds outside libllama's buffers; the 8 % margin covered the difference. The terms now: the weights libllama placed on the card, read from the load's own "model buffer size" lines (2,854 MiB); the cache as before (59,904 bytes a cell here, which libllama's KV lines match to 0.04 MiB at 131,072 cells); the compute buffer, micro-batch x (127,020 + 4 x cells) bytes, which reproduces libllama's four figures (39.01 / 78.02 MiB at 8,192 cells and 159.01 / 318.02 at 131,072 for micro-batch 256 / 512) and whose context part is two f16 attention masks over one sequence's cells (`code`; a lane's share with `--parallel N`, not run; the cell counts are the ones libllama allocates, padded to 256, and with `--llama-reserve-cells R` the mask spans R cells at most, because libllama then keeps the buffer there and cuts deeper batches into smaller micro-batches: `code`, not run for Dory; at micro-batch 512 a batch deeper than 256 x R cells is the exception in that code and is not modelled); and 858 MiB of backend memory, the largest of the six measured values (833.1 / 841.2 / 857.3 / 857.4 at the four peaks, 825.6 at micro-batch 256, 857.8 in the later run at 196,608 cells: 134 at load, 678 more with the first request, 14 to 46 more by the deepest fill, 14 being the micro-batch 256 run; its origin is not measured). The sum gives 4,258 / 5,710 / 7,646 / 11,518 MiB against measured peaks of 4,233 / 5,693 / 7,645 / 11,517: never below one, 24.9 / 16.8 / 0.7 / 0.6 MiB above, so under 1 MiB at the two deepest points of the series the constants come from. Served (`measured-here`, 2026-11-12, the A770, a build of this change with the arguments of a served Dory start, micro-batch 512), the start line read `dory: card memory forecast 15390 MiB at the peak of the card's 15474 MiB (OpenCL's figure): weights 2854 (libllama's card buffers), KV 11232, compute 446 at micro-batch 512, backend 858 (measured on an A770)` at 196,608 cells, and the process held 15,389.1 MiB resident (peak 15,389.4) with prompts of 49,096 / 98,250 / 176,888 tokens, the needle found at each and no line of the process' log matching `RESOURCES`, `ALLOCATION_FAILURE`, `alloc.*fail`, `out of memory`, `CL_OUT`, `CL_MEM` or `error`: the peak is 0.2 MiB under the forecast's 15,389.6, the resident figure 0.5 under; it is the one point measured after the constants were set, and no prompt deeper than those 176,888 tokens has been run. At 8,192 cells the line read 4258 MiB against a filled peak of 4,232.7. The binary of that window and this commit differ in comments, tests and `dory_start_forecast`, one function composing the same calls that the start and the tests now share (`code`, a diff of the two sources); the arithmetic is the same and the tests hold the window's forecast lines at 196,608 and 204,800 cells and its warning character for character. The card figure is Intel's `CL_DEVICE_GLOBAL_MEM_SIZE`, the query the start itself makes, read with clinfo on the card host as 16,225,243,136 bytes (15,473.6 MiB; ggml prints it truncated as 15473 MB, the line rounds it to 15474) of the A770's 16,288 MiB, and the warning is raised when the sum passes it. **The new rule warns later than the old one**: against that figure from 198,030 cells at micro-batch 512 (201,892 at 256) by the arithmetic, which with libllama's steps of 256 cells is any `--n-ctx` above 197,888 (201,728 at 256), where the old rule warned from about 187,996, a point at which the new forecast stands 593 MiB under the figure at micro-batch 512 (807 at 256). The new rule has no margin of its own. Between OpenCL's figure and the card's memory by the driver's count lie 814 MiB on the A770. 196,608 cells forecast 15,390 MiB (84 MiB under the figure), 204,800 cells 15,874, 262,144 cells 19,262 (`code`, the forecast's arithmetic). Still a warning and not a refusal: in the same window a start at 204,800 cells logged the warning, loaded, and answered prompts of 18, 600 and 2,000 tokens with 15,838.9 MiB resident, 365 MiB past OpenCL's figure and 449 MiB under the driver's count; a deep prompt at that size has not been run. The two constants are the A770's at 2 loops `last_loop`; other loop counts, `per_loop`, f16, more than one lane and the B60 are not measured and take the same constants. `tests/test_dory.cpp` pins the compute figures, the distance to each of the six peaks, the first warning cell count, libllama's padding, the reserve cap, the load-line parser and the served forecast lines and warning through the function the start calls; a build with the seven computations bent (no compute term, the host buffer counted as the card's, no backend term, the 92 % rule, no padding, no reserve cap, the start's cache term on the unpadded pool) compiles and fails 54 distinct lines of that file, a build with only the start's cache term bent fails 5, and the change passes the recipe's 36 of 36 tests (the recipe host).
- **`--llama-dory-max-loops N` lets a Dory request choose its loop count by its reasoning effort** (opt-in, contrib/llama.cpp 0118). The count comes from the same source as the effort the chat template is rendered with (the template may receive a mapped name while the count comes from the unmapped one; each mapped pair has the same count) (an explicit `chat_template_kwargs.reasoning_effort` over the typed `reasoning_effort` / Responses `reasoning.effort`, which carries the unit's `--chat-template-kwarg reasoning_effort` default). The names are exact and lower case: 1 loop at none, off, minimal or low, 2 at medium, 4 at high or xhigh, capped at N. Any other effort, or a kwarg that is not a string, is a 400 that names the accepted levels; a typed empty string and a kwarg `null` read as no effort for the count and for the template's effort value (a typed empty string still switches thinking on, as it does with the flag off), and a kwarg that is the empty string is a 400. A request with no effort runs the unit default effort's count when one is set, else `--llama-dory-loops`; `/v1/completions` has no effort and runs `--llama-dory-loops`; with the flag off every request runs the unit's count and nothing is checked. The recurrent KV must resolve to `last_loop` (given, or the file's own) and N must be at least `--llama-dory-loops`; the load reads the tables' maximum back and refuses the start on a mismatch, and refuses a non-Dory model, a drafter, `--mmproj` and `--tts`. A slot whose cache was written at another count is prefilled again, because continuing it moves the answer's distribution (mean KL +0.001 to +0.006 nats over the floor, argmax agreement down 0 to 1.6 points; six count transitions, 724-765 rows each, six conversations; the worst single conversation lost 5.0 points (1->4); under the 0.03-nat bar in mean KL, past the 1-point agreement bar for three of six transitions (1->4 -1.3, 2->1 -1.05, 4->1 -1.6 points); table in the 0118 section of `contrib/llama.cpp/README.md`; `measured-here`, CPU, Dory1.0-4B Q5_K_M, f16 cache, context 4,096, micro-batch 512, 8 threads). With the flag on a response carries `dory: {loops, reprefill}` (`arcint.dory` on the Responses API); `/props` `dory` always carries `max_loops` (0 when off) and `effort_loops` (null when off); `executed_layers` is unchanged. With the flag off a Dory start that inherits `LLAMA_DORY_MAX_LOOPS` above the unit's count is refused when the recurrent cache is `last_loop` (with patch 0118 the library would build larger tables than the unit asked for; with `per_loop` the library ignores the variable and the start proceeds); nothing else a request or response sees changes. Measured on the 16 GB card (OpenCL, `measured-here`, 2026-11-12): 20 of 20 greedy answers on the flagged process equal those of a process loaded at that count (the reference answers differ between counts in only 2 of 5 prompts), chat, chat stream, Responses and token mode name their count, a changing effort re-prefills on each change, and card memory equals a load at 1, 2 or 4 loops; details in the same README section. Not measured: a deep prompt, the B60, KL on the card, any sampled run; no served unit carries the flag.

## 1.6.2 — 2026-11-12

Release gate against 1.6.1, same window (`measured-here`, 2026-11-12, RC 9c0c730e, the deployed units' flags, A770 GT at 2000 MHz): llama-bench-style rows of the candidate (pp512 / tg128), Llama 2 7B Q4_0: served A770 2610.20 / 70.43, 2378.36 / 65.97 at q8_0:q4_0, B60 3982.85 / 80.70, 3806.42 / 78.89. The three A/Bs pass (figures as 1.6.1 / candidate). The coder: prefill at 41k 962.35 / 962.70, decode means 60.15 / 60.20, 56.65 / 56.60, 53.95 / 53.90 with identical texts in every run of both arms, 12 answers 85.65-87.08 / 86.30-87.31 t/s, the task 10/10 x3. Flash-Next (IQ3_S, 4 rounds): prefill at 20k 538.38 / 539.35, decode 34.05 / 34.38, the answers differing within both arms. The agent: prefill at 55k 706.70 / 706.60, at 138k 499.75 / 499.70, identical texts, 12 answers 48.91-49.05 / 49.33-49.80 t/s, its 255k needle right at a peak of 24,191 MiB. The writer and the VLM give the same text in both arms. The op suites pass on both cards (Q4_0 223, Q8_0 213, Q3_K 186, Q2_K 193, `GET_ROWS` 53 cases); the Q2_K and Q3_K red builds fail every case (193 and 186; the B60 in this window, the A770 in a run of the same candidate the evening before), and with both types' break switches set the card declines every case (437 of 437 on the B60, none run on it) and reports the `not-built` keys of both types (8 on the B60, 6 on the A770). Llama 2 7B, mean KL to the gate's reference logits for that model (512-token chunks): Q2_K 0.18746-0.18749 on both cards at ubatch 512, 8 and 1, the CPU on the same file 0.18828; Q3_K_S 0.08300-0.08304 at 512 and 8, the CPU 0.08416; Q4_0 0.00104-0.00105 at 512 and 0.00043 at 1 (no CPU arm). llama-bench pp512 / tg128 on those files: A770 Q2_K 1952.29 / 77.95, Q3_K_S 1928.99 / 74.86, Q4_0 2811.57 / 70.60; B60 Q2_K 3491.61 / 98.54, Q3_K_S 3389.67 / 79.64, Q4_0 4411.88 / 81.85. Dory on the candidate: 11 checks pass (the promoted reasoning arrives on a stream as one content delta, no tool-call delta, finish `length`; the non-streamed answer parses a call, as the reference does). AREX-2 with `--tool-grammar`: one tool call with a listed value, right (the server log names the tool-call grammar, 0 draws masked). No new downgrade: the coder 0, the agent 0, Flash-Next 0 with each of its accepted keys seen (12 answers 34.58 t/s on the candidate; the gate script failed to start that leg, a quoting defect, and it was re-run alone on the B60 right after the window).


- **`chat_template_kwargs.force_nonempty_content: true` is acted on, as vLLM's Nemotron-V3 parser does.** NVIDIA's Dory1.0-4B model card tells coding agents to send it; the model's chat template does not contain the name (`measured-here`, the card file and the GGUF's embedded copy are byte-identical), the reference consumes it in the server's reasoning parser (`code`, vLLM main 1479deb0392f `vllm/parser/nemotron_v3.py`, `abstract_parser.py::finalize_generation`). The effective kwarg (the request's, else the unit default from `--chat-template-kwarg`) must be the JSON boolean `true`; the string `"true"` and `1` do not trigger. Non-streaming (`finish_chat_generation`, so chat and Responses alike): after the reasoning split an empty or whitespace-only answer with reasoning text takes the reasoning as the content, and the tool-call parse then runs on the promoted content, the reference's order; `reasoning_content`/`reasoning_closed` are not sent for it. Streaming (chat; Responses outside token mode): a think block that never closed sends the whole reasoning text once as a `content` delta (output_text for Responses) before the final chunk, through the UTF-8 hold-back, as text: the stream runs no tool-call parse on the promoted text, as the reference's does not (`code`, `finalize_generation` appends it to the delta's content), so call markup the model wrote inside a thinking block that was cut is never a `tool_calls` delta or a `function_call` item and the finish reason stays the generation's own (operator, 2026-11-11, after the served check on the A770 turned a call the model quoted in its thinking into a real `tool_calls` delta, `measured-here`; a first version of this change parsed it); the two paths therefore differ on a call inside a block that never closed, as in the reference, and agree on the promotion decision for blank reasoning, which is never promoted (what each path then sends for a blank block is what it sends without the kwarg: the stream its reasoning deltas, the non-streaming result an empty answer; `tests/test_force_content.cpp`, `force_content_stream_a_tool_call_inside_the_unclosed_block_stays_text`, `force_content_stream_a_tool_call_after_a_closed_block_is_still_a_call`, `*_only_reasoning_is_not_promoted`, `force_content_stream_blank_reasoning_is_not_promoted`); the Responses stream closes the reasoning item before it adds the message item, as on the closed-block path, and token mode is exempt; the reasoning deltas already sent stay, and a block that closed with a blank answer is not promoted on the stream, as in the reference. One pure decision, `promote_reasoning_to_content`, serves all paths. Deviations from the reference, by design: no swap when the reasoning is blank (nothing to promote; the reference swaps None and whitespace), blankness is ASCII whitespace only (a non-ASCII space such as U+00A0 counts as text, the reference's `str.strip()` reads it as blank; `code`, `text_is_blank`, no test pins it), the blank old content is dropped instead of becoming `reasoning_content`, `reasoning_tokens` is counted before the swap and stays (a non-streaming Responses resource can report reasoning tokens with no reasoning item), the non-streaming content has its edge newlines stripped by the split while the stream sends the reasoning as streamed (`code`, `strip_edge_newlines` in `src/core/reasoning.cpp`; no test pins it with non-blank reasoning; pinned: the Responses stream of a promoted turn cut short by the token budget is a `reasoning` item then a `message` item, both `incomplete`), and the `enable_thinking is False` trigger is not built (arcint's split starts a non-thinking turn in content with empty reasoning, so there is nothing to swap: `code`, `prompt_ends_after_think_block` in `src/api/handlers.cpp` reads the card template's `<think></think>` generation prompt as a closed block, and `ThinkStart::Closed` keeps every byte as content, cased in `tests/test_think_lead.cpp`). A unit default of `force_nonempty_content` must be the JSON boolean `true` or `false`; `1`, `True` or `yes` stop the start (they were accepted and never fired). Red (recipe log): 7 cases in `tests/test_force_content.cpp` on the stubbed decision, and the 2 Responses cases in `tests/test_responses.cpp` with the Responses stream and the shared extraction reverted; the unchanged-behaviour cases pass on both by design. Review fixes, red on the commit's tree with only the new cases added: the Responses stream's item order (`tests/test_responses.cpp`) and the boolean-only default (`tests/test_config.cpp`, `tests/test_chat.cpp`); the token-mode exemption, `reasoning_tokens` after a swap, the unit default end to end, the tools-without-markup case and the markup-without-tools case (`force_content_stream_markup_without_tools_declared_is_promoted_verbatim`) are by-design pins, green with their fix reverted, and count in no red figure. Second review: blank reasoning is never promoted, on any path (the non-streaming split strips edge newlines, the streams send the reasoning as streamed, so they disagreed on a whitespace-only block); red with the new cases added (recipe log): `force_content_promotes_only_empty_or_blank_content_with_reasoning`, `force_content_nonstream_spaces_only_reasoning_is_not_promoted`, `force_content_stream_blank_reasoning_is_not_promoted` and `responses_force_nonempty_content_stream_newline_only_reasoning_is_not_promoted` failed; `force_content_nonstream_newline_only_reasoning_is_not_promoted` is green on the old code (the split already strips newlines) and is a pin. `responses_force_nonempty_content_stream_promoted_turn_cut_by_length_is_two_incomplete_items` pins the item order and both statuses of a promoted turn that did not end with Stop, green by design. Served (`measured-here`, the A770, Dory1.0-4B, the unit default `force_nonempty_content=true`, 2026-11-11): a stream turn with tools whose thinking block quoted a call and was cut by the token budget sends 48 reasoning deltas and one content delta holding the markup, 0 `tool_calls` deltas, finish `length`; the Responses stream of it is a `reasoning` and a `message` item, no `function_call` item, status `incomplete`; the same request without streaming returns 1 tool call with finish `tool_calls` (the reference's non-streaming order); the control (thinking off, a tool question) is 1 `tool_calls` delta, finish `tool_calls`; with the kwarg `false` there is no content and no call. Cased after the served check: `force_content_stream_a_call_in_a_block_cut_by_length_keeps_the_length_finish` (red on the version that parsed the promoted text) and the Responses control `responses_force_nonempty_content_stream_a_call_after_a_closed_block_is_still_a_call` (a pin, green on both).
- **`--chat-template-kwarg KEY=VALUE` is a generic unit default for chat_template_kwargs.** Repeatable. `enable_thinking=BOOL` keeps its typed meaning (`Config::think_default`). Any other key: the value is JSON when it parses as JSON (`true`, a number, a quoted string, an object), else the bare text is a string; `null` is refused, as are the engine's reserved context names (the check a request's `chat_template_kwargs` gets), a non-boolean `preserve_thinking` and a repeated key (including a repeated `enable_thinking`, which was silently last-wins before). The default is added in `prepare_from_chat` for every key the request's own `chat_template_kwargs` does not carry (a null reads as absent); the request's value wins, an explicit `false` included. Every route that prepares through it gets the defaults: chat, `/v1/responses` and the chat form of `/tokenize` (`code`, `src/api/handlers.cpp`). `/props` `chat_template_kwargs_default` lists them. Red on the tests-and-stubs commit (recipe log): 10 cases (`tests/test_chat.cpp`, `test_config.cpp`, `test_props.cpp`, `test_sampler_modes.cpp`, `test_responses.cpp`); the request-wins and none-configured cases pass on a no-op by design.
- **Review fixes to `--chat-template-kwarg`.** A unit default `reasoning_effort=LEVEL` (none, off, minimal, low, medium, high, xhigh) is a level, not a passthrough value: a request that states its own, by the top-level `reasoning_effort`, the Responses `reasoning.effort` or the kwarg, keeps it; the default goes through the mapping a request's level gets (`template_context`), and for a request that states neither a level nor the thinking switch it also sets the switch: `none` and `off` turn thinking off, every other level turns it on (on a template that does not think by default, a non-off unit level makes every silent request a thinking turn, as a request's own top-level `reasoning_effort` or Responses `reasoning.effort` does; a level a request sends inside `chat_template_kwargs` sets no switch); it must agree with `enable_thinking=BOOL` when both are given (a start failure otherwise). `/v1/responses` has no `chat_template_kwargs` field, so a Responses client cannot turn a unit default off. A bare value that is not valid UTF-8 is a start failure (it was an uncaught exception). Token mode: a gateway that renders the prompt itself must apply `/props` `chat_template_kwargs_default` when a default names a key the template reads, and the thinking default too, or its prompt hash differs and the turn answers 409. A `reasoning_effort` default is the exception to "added to the request as a kwarg": the engine applies it as the request's own top-level `reasoning_effort` when the request states no level by any route (top-level, Responses `reasoning.effort`, or the kwarg), so it goes through the template's level mapping and sets the thinking switch; the gateway must apply it the same way, as a top-level level, not as a raw kwarg, or its prompt hash differs and the turn answers 409. `/props` lists the level as configured, not as mapped. Review fixes, red with only the new cases added: the reasoning-effort cases (`tests/test_chat.cpp`, `test_config.cpp`, `test_responses.cpp`: a unit default beat the request's own level and skipped the mapping) and the invalid-UTF-8 value (the process aborted on an uncaught exception). `chat_template_kwarg_default_reasoning_effort_loses_to_the_requests_kwarg` (`tests/test_chat.cpp`) is a by-design pin, green with its fix reverted, and counts in no red figure.
- **`--tool-grammar` enforces a string parameter's listed values** (operator decision 2026-11-09, a deviation from llama.cpp's Qwen3-Coder grammar, which leaves every string value free). A call arrived as `"kind":"<parameter=class>\nunclear"` (`measured-here`, served, AREX-2, `--tool-grammar` on): the model opened `kind`, wrote no value and opened the next parameter, which the free-text value took as data. A string value whose schema lists its strings (an enum's string members, a const string, also inside anyOf / oneOf, a "type" array such as `["string","null"]`, or a `$ref`) is now exactly one of them, then the parameter closer in either form; listed strings are raw text (`<` and newlines as is), values that are prefixes of each other are told apart by the closer, and non-string alternatives keep their JSON values. Only the string members of a list are enforced: in a mixed list such as `{"enum":["a",1]}` the non-string types stay unlisted (any number is accepted, as before). Free as before: plain strings, a schema with an unlisted string branch (allOf, no type), a schema declared `nullable: true` (itself or in an anyOf / oneOf branch), and a list holding the closer text itself (`</parameter>`, `</function>` or `</tool_call>`) or a NUL. Recorded in `src/core/toolgrammar.h`; the parser is unchanged. Red on b669f57c with the new cases added (886 run, 4 failed): the skipped-value served form, the prefix values, the out-of-list values and the out-of-enum line of `toolgrammar_llama_refuses_the_malformed_calls`, which until now asserted the reference's free value; the inline and canonical closers after a listed value, the unlisted parameters and the parallel cases are green on both (`tests/test_toolgrammar.cpp`, `toolgrammar_llama_enum_*`).
- **`--tool-grammar` lets a call end when the model closes a parameter inline.** The grammar took only the canonical `\n</parameter>\n` as the parameter closer, as llama.cpp's Qwen3-Coder grammar does; AREX-2 27B closes short values inline (`<parameter=kind>\nfinding</parameter>`, `measured-here`, a served raw trace), so the rest of the call stayed inside the value, the grammar never completed and masked the end of generation, and the turn ran to max_tokens or repeated the call, which the parser returned as 67-96 calls. The closer is now `</parameter>` with or without the newline before it, then an optional newline, for free-text and JSON-typed values alike; a free-text value ends at its first `</parameter>`, where the parser has always ended it (so a value cannot carry that text). A deviation from the reference, recorded in `src/core/toolgrammar.h`. The canonical form is accepted as before and the parser is unchanged. Red on b4a5deef with the new cases added (871 run, 4 failed): 4 of 5 new cases in `tests/test_toolgrammar.cpp` (the inline-closed served call, mixed closers, `<` in inline-closed values and the literal closer, the parallel and non-parallel end); the canonical case is green on both.
- **`ARCINT_RAW_TRACE=<file>` writes one JSON line a chat or Responses turn** (streamed or not, token mode included): the generated text exactly as the reasoning split received it, before the split and the tool-call parse, next to the split's reasoning, the parser's input, the parsed calls with their arguments, the content that remained and, for a turn that threw, the error, so a malformed call body (such as a parameter opened inside another one's value, which the parser turns into that opener's text as the value) is told from a parser defect on served traffic, with `--tool-grammar` on or off. Unset, nothing is built or opened and the responses are the same bytes (`docs/switches.md`). The file is created with mode 0600, since it holds generated text and call arguments (an existing file keeps its mode), and the writer does not throw: three of its call sites sit outside a try block, where a line that could not be built would have turned a finished turn into an error (review, `code`; the mode test red on the recipe host with 0644).
- **A think closer the model repeats at the start of the answer no longer reaches `content`.** With thinking off the Qwen templates end the generation prompt with an empty, closed think block; AREX-2 27B wrote the closer once more and its answer began with it and two line breaks (`measured-here`, served, a needle request with `enable_thinking=false`; the base Qwen3.8-27B on the same flags answers clean). Its embedded template renders thinking on and off exactly as the base model's (`code`, the GGUF headers: the generation-prompt branch is identical; the diff is Unsloth's system-message merge and tool-call argument checks), and the think tags are the same added tokens, so the cause is the fine-tune's output, not its template (`inferred`). The split now knows a prompt that ends right after a closed block (`ThinkStart::Closed`, from `prompt_ends_after_think_block`), and after any closed block, the template's or the model's, a closer at the answer's lead is dropped with the layout around it, on the chat route (streamed and not) and the Responses route. Where the vocabulary spells the closer as one token it is matched by that id alone, so the same text from ordinary tokens stays answer; without such a token its text is matched, also across pieces, and the lead is held while it is still a prefix of the closer. The sampler's think tracker gets the same start and the same rule (`repeated_closer_step`), so a block the model opens after a dropped closer is masked and watched as the split reads it. A closer later in the answer stays content. Answers without the repeat are unchanged byte for byte. Red on 988f25cd: 8 cases in `tests/test_think_lead.cpp`, among them the measured content exactly; tool calls with `<` in an argument (a SQL comparison and `<>`, markup, a trailing `<`) and reasoning that holds `<` were already right on the parser, the stream and the grammar, and have regression cases now.
- **Q4_0, Q8_0, IQ4_XS and IQ4_NL at 2 to 16 columns read each weight once** (patch 0115). A verify took Q8_0 one column at a time below 16 columns, Q4_0 from 5, and IQ4_XS / IQ4_NL from 5 on a tile GEMM that costs the same at 5 columns as at 512 (`measured-here`, B60, 4096 x 14336, 8 columns: Q8_0 972, Q4_0 415, IQ4_XS 974 us against Q4_K's 92; an AREX-2 27B mix verified MTP 5 in 184 against 56 ms, 16 against 49 t/s). A few-column kernel on int8 DPAS (the K-quants' few-column shape with the matvec's two-term int8 activation) takes them on both cards; `GGML_OPENCL_FEWQ=0` keeps the old paths. Paths that are still slow below 16 columns now report DOWNGRADE keys, `path=matvec-per-col` (2-15 columns) and `path=gemm` (5-15), `reason=no-few-col`; the coder's Q8_0 shared experts at its 5-column verify were one such path, unreported; a product the size and window rules keep on its old path by choice reports no key, which is the coder's case below. Strata's form (an integer-dot matvec up to 8 columns) is an arm, `GGML_OPENCL_KQ_MV_NCOLS=8`. On the cards (`measured-here`, first build, 4096 x 14336, 8 columns): B60 Q8_0 963 -> 153, Q4_0 415 -> 83, IQ4_XS 974 -> 153 us; A770 Q8_0 963 -> 197, IQ4_XS 674 -> 195. The column windows are per card and type so that no width is slower, and Q8_0 / Q4_0 weights too small to pay their activation prep (the coder's 1 MiB shared experts: verify 24.6 -> 25.6 ms with them on the kernel) keep the old path; On the tuned build (`measured-here`): the op suites 638/638 on both cards with the size rule on and off, no width slower than before on either card; the coder still took the kernel on its gate / up products (decode 86.72 / 86.13 / 86.95 -> 84.96 / 85.33 / 85.33 t/s, -1.6 %, the task 10/10 in both), because the size rule counted the products sharing a prep by the activation's buffer and offset, which the graph allocator reuses a layer. The count is keyed by the activation tensor now (`code`, `ggml_cl_fewq_key`), so the coder's three Q8_0 shared-expert products keep the old path at every verify width; `GGML_OPENCL_FEWQ_TRACE=<file>` writes each shape's path once. In the 1.6.2 gate (`measured-here`, A770, the unit's flags) the trace shows the three shared-expert weights of all 40 layers "declined by choice" at 2, 3, 4 and 5 columns, and the A/B against 1.6.1 is equal with identical texts (the figures in the gate paragraph).
- **Dense Q3_K runs on the OpenCL backend at every column count** (patch 0116). Q3_K was "not supported" at 1 to 512 columns, so a Q3_K tensor ran on the CPU in a served graph (`measured-here`, B60, `test-backend-ops perf -o MUL_MAT`, 4096 x 14336); upstream's OpenCL backend has no Q3_K kernel either (`code`). The weights are kept in planes (d, hmask, qs, scales); 1 to 4 columns take an integer-dot matvec on the two-term int8 activation, 2 to 16 columns 0009's few-column fp16 DPAS product, more columns on Xe2 a 2D-block GEMM and elsewhere a dequantizing tile GEMM, and `GET_ROWS` has a kernel; `MUL_MAT_ID` stays on the CPU with its key. DOWNGRADE keys name what is declined: an odd block count a slice, a view, a shape, missing kernels, and the tile GEMM on Xe2 (`reason=2d-shape`). A compile failure of the Q3_K text costs Q3_K alone. `GGML_OPENCL_Q3K_OPTS=-DQ3K_RED` is the red case. Strata's single q8_1 term (`-DQ3K_ONE_TERM`) and its integer-dot matvec up to 8 columns (`GGML_OPENCL_KQ_MV_NCOLS=8`) are arms. On the cards (`measured-here`, the operator's windows): a card window (aa0720c3), both cards, Q3_K `MUL_MAT` 178 OK / 0 FAIL, the full `MUL_MAT` 2,725 OK / 0 FAIL to completion, `GET_ROWS` green, `-DQ3K_RED` 179 FAIL, no engine reset. A card window (b6d0e532), B60, us a product, Q3_K against Q4_K at 4096 x 14336: 78 / 78 at 1 column, 78-79 / 85-87 at 2-8, 97-99 / 136-140 at 9-16; the first prompt path, the tile GEMM, took about 2x Q4_K at 512 columns (1,816 / 826), which the Xe2 2D GEMM is meant to close; the Strata matvec arm took 145-475 us at 2-8 columns and stays an arm. In the 1.6.2 gate (`measured-here`): the op suite 186 of 186 on both cards, the red build 0 of 186 (the A770's the evening before, the same candidate), KL on Llama 2 7B Q3_K_S 0.0011-0.0012 below the CPU's on the same file, llama-bench 1928.99 / 74.86 (A770) and 3389.67 / 79.64 t/s (B60; Q4_0 on the same card 4411.88 / 81.85). The 2D GEMM's per-shape curve against Q4_K is not measured, and no Q3_K model was run through the server.
- **Dense Q2_K runs on the OpenCL backend, on by default** (patch 0117, in 0116's structure). Before, `supports_op` declined Q2_K `MUL_MAT` and the tensor ran on the CPU (`code`); Strata has no Q2_K kernel (`code`), so the forms are arcint's own: Q3_K's lane map and per-16 scales with Q4_K's min term (the q8_1 matvec at 1 to 4 columns, the few-column fp16 DPAS product at 2 to 16, the Xe2 2D GEMM or the tile GEMM for prompts, `GET_ROWS`). The switch is `GGML_OPENCL_Q2K_OPTS` (`-DQ2K_RED`, `-DQ2K_BREAK_BUILD`); 0116's build fallback now drops Q2_K's text, Q3_K's or both. What is measured (`measured-here`, the recipe host and Python, no device): the unit tests, `tools/q2k_layout_emul.py` PASS with `--red` FAIL, and `tests/test_planes.cpp` with the Q2_K planes against `block_q2_K`, its red case failing. On the cards (`measured-here`, the 1.6.2 gate above): the op suite 193 of 193 on both cards, the red build 0 of 193 on both (the A770's the evening before, the same candidate), the break build (run with Q3_K's break switch as well) declined on the card with both types' keys, KL 0.0008 below the CPU's on the same file, llama-bench on Llama 2 7B Q2_K 1952.29 / 77.95 (A770) and 3491.61 / 98.54 t/s (B60). The 1-16 column curve against Q4_K is not measured, and no Q2_K model was run through the server.
- **A view of a planar low-bit weight that is not a whole slice of its parent is declined to the CPU** (patch 0116's second review, `code` and `measured-here`). 0022's IQ2_XXS, IQ2_XS, IQ2_S, Q2_0 and IQ3_S, and now Q3_K and Q2_K, keep their weights in planes laid per slice of the base, while their kernels take a slice's block count from the view; a contiguous offset-0 view of fewer rows, or a `[K, N, E]` reshape to `[K, N E]`, was accepted as `MUL_MAT` src0 and read the planes wrongly. It is now declined with the key `op=MUL_MAT type=<t> k= path=cpu reason=view`; one whole slice at a slice-aligned offset is still accepted. `GGML_OPENCL_LB_VIEW_RED=1` accepts the views again (the red case of `test_mul_mat_reshape3d`, which runs for every planar type). The same review made `set_tensor` / `get_tensor` convert planar tensors through their base (a permuted view was converted through its own shape, 57,671,680 bytes touched for a 225,280-byte write under AddressSanitizer, and crashed test-backend-ops on both cards in a card window), and moved the layout to `ggml-opencl-planes.h` with a host test.
- **Dory's forward has a third fewer graph nodes and about half the OpenCL launches** (patches 0113, 0114; a deviation from the upstream pull request's graph, which the operator allowed for Dory). The scale vectors' constant chains are computed once at load (217 vectors, 4.3 MiB F32), the q norm's scale moves into its vector, the SwiGLU is one node, a residual that is already normalised is not normalised again, and OpenCL runs the nGPT residual update (seven nodes) as one kernel. Launching nodes a forward (`measured-here`, the CPU graph builder): 2 loops q8_0:q4_0 3,771 -> 2,535, f16 3,547 -> 2,311, 4 loops 6,461 -> 4,341; OpenCL launches about 3,151 -> 1,580 at 2 loops and 5,397 -> 2,704 at 4 (`inferred`). On the CPU the folded vectors give the PR graph's logits exactly, and dropping the repeated norms gives KL 0.0080 against it, below the 0.0090 of a one-ulp control (`measured-here`). `LLAMA_DORY_FOLD=0` builds the PR's graph, `GGML_OPENCL_FUSE_NGPT=0` keeps the separate kernels. On the cards (`measured-here`, served, decode from the slot's own timing, base 0111/0112 against the new build, interleaved): B60 2 loops q8_0:q4_0 28.6 -> 39.1 t/s decode (+37 %), prefill 2,522 -> 2,731; 4 loops 17.2 -> 23.6 (+37 %); 2 loops f16 30.5 -> 42.8 (+40 %, the same answer); A770 2 loops q8_0:q4_0 19.1 -> 28.5 (+49 %), 4 loops 11.5 -> 17.2 (+50 %); prefill +6-9 %. The fold alone gives 38.4 t/s on the B60 and the fused update alone 38.1, so the fold carries most of it. KL against the CPU running the PR graph, base -> new: B60 2 loops f16 0.00787 -> 0.00787 (ubatch 1 0.00792 -> 0.00792), 4 loops 0.01128 -> 0.01153, A770 0.00796 -> 0.00792 and 0.01126 -> 0.01125; q8_0:q4_0 0.0126 (B60), 0.0123 (A770); top-1 within 0.05 points. `test-backend-ops -o NGPT_SLERP` 9/9 on both cards; the red switch fails exactly the 6 fused cases.
- **A weight the card declines at load is reported** (patch 0111). When the device's `supports_op` declines a weight's op, libllama's loader puts the weight in host memory and the graph splits around it; nothing said so (Dory without 0109: 14.7 instead of 23.7 t/s decode, no DOWNGRADE line). Now the loader logs `DOWNGRADE src=llama op=<op> type=<type> weight=<pattern> buft=<buffer type> reason=device-declines` once a key and counts the weights, and `/props` `downgrades` carries the keys, so the release check sees them. Overrides (`--llama-cpu-moe`, the expert cache), lazily read tensors and the input layer (`token_embd`, `per_layer_token_embd`) are placements on purpose and not reported; device memory is told by the buffer type's owner, not by `is_host`, which the CPU's repacking buffer type leaves unset (ruling on it reported every input embedding on the cards). Red on the card (`measured-here`): Dory without 0109 reports its six BF16 scale keys, 217 weights. Served in the 1.6.2 gate (`measured-here`): the coder and the agent report no key at all, Flash-Next no `src=llama` key (its accepted OpenCL keys only); expected from the headers (`code`, not run): Gemma 4 E4B and Granite 4.2 8B none. The one key it found is fixed in patch 0112: Flash-Next's f16 PLE conv kernel (`blk.N.ple_conv1d.weight`) was probed as `SSM_CONV`, which the card declines for f16, and so sat in host memory with its four casts a forward on the CPU; the graph only casts column views of it, so it is now probed as that cast and lives on the card (80 KiB). No A/B isolates it; the 1.6.2 gate's Flash-Next A/B against 1.6.1 carries it with the rest of the range (prefill 538.38 / 539.35, decode 34.05 / 34.38 t/s).
- **`--chat-template-file PATH` replaces the GGUF's embedded chat template** (llama.cpp's flag of the same name, `code`, `common/arg.cpp`: the file's text is read verbatim and becomes the template). The text replaces the embedded one at the one place the backend reads it (`llama_model_chat_template`, `src/exec/backend_llama.cpp`; a source scan in `tests/test_template_file.cpp` counts the reads), so the render, the capability scan and the renderer material with its hash all use the file; the source reads `file` in `chat_template_caps.template_source` and in the material. `parse_args` reads the file and parses it with the vendored minja before any model load: a missing or non-regular path, an empty or blank file and a template minja cannot parse stop the start with a message that names the path; there is no fallback to the embedded template, and `--stub` refuses the flag (it has no template to replace). The model's dialect is chosen from its architecture, not from the template text (`code`, `dialect_of`), so it is unaffected. Served (`measured-here`, the A770, Dory1.0-4B, 2026-11-11, a file that adds a system text to the embedded template): `template_source` reads `file`, the prompt of `Hello.` takes 30 tokens against 18 with the embedded template, and the model answers the word only the file's system text names. Not tested: that a template which parses renders correctly for a model it was not written for. A repeated `--chat-template-file` is a start failure ("given twice"), as a repeated kwarg is. Red (recipe log): `chat_template_file_*` x4, `config_chat_template_file` and the backend source scan; review fix, red with the new case added: `config_chat_template_file_given_twice_fails`.

## 1.6.1 — 2026-11-07

Release gate against 1.6.0, same window (`measured-here`, RC c75e3bb2, the deployed units' flags): llama-bench-style rows, Llama 2 7B Q4_0, A770 GT at 2000 MHz: served A770 2604.13 / 70.42, 2375.99 / 65.95 at q8_0:q4_0, B60 3987.90 / 80.74, 3807.50 / 78.81. The agent passes, its 255k needle right at a peak of 24,190 MiB. The coder and Flash-Next fail on the spread rule only, by the operator's acceptance: the coder's prefill at 41k 959.9 / 959.5, decode means 59.10 / 59.60, 55.75 / 55.80, 53.45 / 53.20 with identical texts in every run, 12 answers 81.68-82.30 t/s in both arms, the task 10/10 x3; Flash-Next's prefill at 20k 537.3 / 538.4, decode answers differing in every run of both arms. The writer and the VLM give the same text. No unit reports a new downgrade.


- **Gemma 4 E4B is on the fast path at both KV types** (patches 0106, 0107, 0110; `measured-here`, 2026-11-07, B60, ctx 16,384, a 6.5k-token prompt, against 1.6.0). Flash attention at head size 512 on Intel (0106) moves the seven full-attention layers off the CPU (q8_0:q4_0) or off the generic GEMM (f16): q8_0:q4_0 prefill 176-246 -> 1,905-2,053 t/s, decode about 65 -> 75.5 t/s; f16 prefill 1,276-1,294 -> 2,113-2,381 t/s, decode 79 -> 81 t/s. The f16-KV decode defect is fixed (0107, upstream's `kernel_mul_mat_f16_f32_l4_x8` staged a 256-column vector with 32 lanes): the flash-attention-off arm at ubatch 1 went from KL 3.37 (top-1 35.5 %) to 0.0044 (98.5 %), and the thinking answers with f16 KV, broken in 2 of 3 runs, are right in 3 of 3. KL against the CPU reference: f16 ubatch 512 0.0079 (B60) and 0.0095 (A770), q8_0:q4_0 0.019. The F32 per-layer projections multiply through an f16 copy (0110): op and KL gates pass (f16 ubatch 512 0.0079 -> 0.0095, q8_0:q4_0 0.0192 -> 0.0190), served prefill is within the run-to-run spread; llama-bench (B60, pp4096 / tg128, 5 repetitions, two interleaved rounds) gives +3.9 % prefill at f16 KV and +3.7 % at q8_0:q4_0 with decode equal when the copy serves prompts only, the default (`GGML_OPENCL_F32W_F16=2`), while the copy at every column count costs 0.7 % decode. The one downgrade key Gemma still reports is `type=f32 k=512` (the K Hadamard at 512, q8_0:q4_0 only). Granite 4.2 8B is unchanged (0 downgrades, prefill 1,591-1,704 t/s).
- **Dory1.0-4B is admitted and has run on both cards** (`dory`, NVIDIA's looped nGPT, 72 physical blocks x 2560, 16/4 heads, key length 256; `measured-here`, 2026-11-07, build 6fa32c1e, decode over 400 tokens including the prefill). A770, 2 loops, q8_0:q4_0: 23.7 t/s decode, prefill 512-665 t/s at 5.9k tokens, peak 5.2 GiB; f16 24.9 t/s, 727 t/s, 7.1 GiB; 4 loops 14.3 t/s, 396 t/s, 6.2 GiB; 4 loops `last_loop` 14.3 t/s, 392 t/s, 4.7 GiB. B60: 2 loops q8_0:q4_0 36.4 t/s / 1,287 t/s, 2 loops f16 37.9 / 1,592, 4 loops q8_0:q4_0 22.0 / 742. The KV layer count at start was 56, 96 and 36 as forecast, the answers are right in every cell (a capital, a sum with thinking, a tool call), KL against the CPU reference on the A770 is 0.0091 at 2 loops (0.0091 at ubatch 1), 0.0107 at 4 loops and 0.016 with q8_0:q4_0, with 0 DOWNGRADE lines. Patch 0109 is worth 14.7 -> 23.7 t/s decode and 540 -> 665 t/s prefill (A770, 2 loops, q8_0:q4_0, same window); the arm without it printed no DOWNGRADE line, because a weight-fed op declined by `supports_op` lands on the CPU invisibly, which is an open gap in the downgrade accounting. Patch 0108 ports llama.cpp PR 30306 (the architecture); patch 0109 lets the OpenCL `CPY` read a BF16 tensor, which the model's 217 BF16 scale vectors need to stay on the card. `--llama-dory-loops N` (1 to 4) and `--llama-dory-kv per_loop|last_loop` set the loop count and the recurrent KV layout; without them the file's own values serve, and the load log and `/props` `dory` say which value and where it came from. `--llama-mtp`, `--llama-dflash-gguf` and `--llama-layer-split` are refused for it at start. The start counts the KV cache layers libllama built (96 or 36 at 4 loops) and fails when the KV mode did not take effect; a context that is forecast not to fit the card logs a warning. The Qwen dialect covers its template.

## 1.6.0 — 2026-11-07

Release gate against 1.5.4, same window (`measured-here`, RC 85f21213, 0105 measured in its own windows): llama-bench-style rows, Llama 2 7B Q4_0, A770 GT at 2000 MHz: served A770 2603.70 / 70.45, 2370.99 / 66.08 at q8_0:q4_0, B60 3987.50 / 80.73, 3802.14 / 78.82. Flash-Next and the agent pass; the agent's 255k needle is right at a peak of 24,133 MiB. The coder fails one cell, by the operator's acceptance: prefill at 41k 845 -> 962 t/s; decode a +5.6 %, b -6 %, c equal, with different texts, a verify's cost level, and draft acceptance equal over 24 prompts x 2 rounds; 12 answers 82.66 -> 81.95 t/s; the task 10/10 x3. KL against the file's CPU reference .00585 -> .00803, inside the bar.

- **The coder's prompt expert products on int8 DPAS, on Alchemist** (patches 0102-0104). No local memory. A sub-group owns two sets of 8 weight rows and reads each activation tile once for both; half of the first form's kernel time was those reads. Prefill at 4,096 tokens 1,915 -> 2,150 t/s, at 41k 845 -> 962. The B60 does not change.
- **A head file with no `output.weight`** (patch 0105). With `--llama-mtp-vocab` the MTP context returns rows, not logits, and the draft rows come from the served file. `tools/coder_mtp_gguf.py` builds one. The coder's own head had been pruned with its trunk, 184 of 256 experts, and never refit: the base model's unpruned head on the pruned trunk gives +4.7 % tokens a ms on identical text under the cost policy, and served at 98,304 context +3.3 % under deployed sampling and +2.2 % at a 93.7k prompt (`docs/campaigns/mtp-head-fit.md`, on the `qfndev` branch). The head file is not shipped.
- **Gemma 4 E4B and Granite 4.2 8B are admitted**, by architecture and geometry; not yet served by a unit, with no card numbers. Gemma 4 has its own reasoning channel and tool-call parser. minja accepts `tojson(ensure_ascii=...)`.
- **Sampling defaults come from the model card**, the GGUF's `general.sampling.*`; `/props` reports provenance `card`. A unit that passes no flags moves to its card: the shipped Flash-Next and TTS units pin the row they have served at. **`--llama-checkpoints N` above 0 is refused** at start on a model with no recurrent memory.
- **`ARCINT_MTP_CAPTURE`**, off by default, with `tools/mtp_capture_replay.py` and `tools/mtp_fit.py`: the target's and the head's rows over a replayed text, for evaluating or refitting a head offline.
- **`docs/concepts.md`**: what arcint implements for Intel Arc inference, what it gained on which card, where the code is, and what was tried and not adopted. The branch `flattened` holds the pin with the released series applied, so the code reads as files.

## 1.5.4 — 2026-11-06

Release gate against 1.5.3, same window (`measured-here`, llama-bench-style rows: Llama 2 7B Q4_0, A770 GT at 2000 MHz): served A770 2608.04 / 70.32, B60 3989.70 / 80.72 with f16 KV; 2380.66 / 66.01 and 3800.06 / 78.83 with q8_0:q4_0. llama-bench on the exact tree: A770 2812.72 / 70.56, B60 4414.01 / 81.86. `MUL_MAT` q4_0 161/161, q8_0 151/151 on both cards; mean KL 0.00105 whole chunks, 0.00043 one token a ubatch. The coder A/B PASS, the same texts (prefill 41k 845.15 -> 845.20), acceptance 10/10 x3. The agent A/B PASS, the same texts (prefill 55k 706.55 -> 706.75, 138k 499.75 -> 499.80), the needle right at 254,970 tokens of 262,144, peak 24,133 MiB, GTT 64 MiB. Flash-Next: prefill 20k 515.33 -> 538.58 (one old run at 445.6, not explained), decode 33.88 -> 33.65, 4 rounds; its A/B reads FAIL on one cell only, the new arm's spread above the old's (11.59 % against 8.27 %), the cell the operator accepted for 1.5.2. **Paths:** after long prompts and answers, the coder 0 new keys, the agent 0 new, Flash-Next 0 new against its 8 accepted. No reset on either card.

- **A downgrade says so** (patch 0100, operator). A path other than the one a weight's type promises logs one `DOWNGRADE src=opencl <key>` line the first time the key occurs in a process and counts on `/props` `downgrades`: an optional kernel not built, a product sent to the CPU, ggml's generic GEMM, and the per-column matvec at 16 or more columns. The coder's Q8_0 ran the generic kernel for months with no sign of it, and token mode fell back on every effort-bearing agent turn with one log line. Served, prompts up to 19,521 tokens (`measured-here`): the coder and the agent report nothing; Flash-Next 8 keys, at most 0.67 % of its kernel time, accepted by the operator. The list does not cover expert GEMM selection or flash attention's shape limits yet.
- **The release gate checks the path, not a readiness flag.** `tools/downgrade_check.py` fails a unit on a key outside `tests/acceptance/expected-downgrades.json`, and on a unit not reporting the field; `tools/ft_gate.py` runs real token-mode turns through the gateway at every effort, and a turn passes only on the token path with the right answer. `/props` `token_mode: ready` was a pre-flight that had been read as a pass.

## 1.5.3 — 2026-11-06

Release gate against 1.5.2, same window (`measured-here`, llama-bench-style rows: Llama 2 7B Q4_0, A770 GT at 2000 MHz): served A770 2611.39 / 70.45, B60 3986.35 / 80.72 with f16 KV; 2380.84 / 66.05 and 3805.96 / 78.81 with q8_0:q4_0. llama-bench on the exact tree: A770 2816.12 / 70.60, B60 4413.44 / 81.86; `MUL_MAT` q4_0 161/161 and q8_0 151/151 on both cards; mean KL 0.00105 whole chunks, 0.00043 one token a ubatch, on both. The agent A/B PASS (prefill 55k 706.65 -> 706.55, 138k 499.75 -> 499.85, the same texts), the needle right at 254,970 tokens of 262,144, peak 24,190 MiB, GTT 64 MiB. Flash-Next A/B PASS (prefill 20k 538.67 -> 538.50, decode 34.00 -> 33.52, 4 rounds). The coder: prefill 41k 783.35 -> 845.35, acceptance 10/10 x3; its A/B reads FAIL on decode-a (58.75 -> 56.65) and decode-c (55.85 -> 53.80), with decode-b 59.65 -> 60.10: the texts change with the prefill's rounding, the time a verify does not, and the operator accepted it before the gate. 12 answers on the deployed flags: coder 83.09, 83.11 -> 82.52, 82.54 t/s, agent 48.81, 48.69 -> 49.75, 49.78 t/s. No reset on either card. **This gate has no token-mode leg:** `token_mode: ready` on `/props` is a pre-flight, not a served turn; the real check runs against the gateway's release (below).

- **Dense Q4_0 and Q8_0 weights on int8 DPAS without local memory** (patch 0099, found by pricing IPEX-LLM's lead on Llama 2, `docs/campaigns/research-concept-mining/ipex-llm/`). On Xe2 Q4_0 takes the K-quants' 2D-block GEMM, on Alchemist int8 DPAS with the activations packed once a graph. Q8_0 on Alchemist had no fast path at all: its XMX tile was sub-group 16 only, so the coder's shared experts ran ggml's float kernel. Served Llama 2 rows, f16 KV (`measured-here`): B60 2339 -> 3990 t/s, A770 1963 -> 2611; q8_0:q4_0 KV 2280 -> 3807, 1848 -> 2382; decode level. The coder: prefill at 41k tokens 784.5 -> 845.4 t/s, acceptance 10/10 x3, KL against the file's CPU reference 0.00554 -> 0.00572 (same top 97.01 -> 96.91 %). Its greedy text changes through the prefill's rounding, and with it the draft acceptance answer by answer: of 3 answers 1 rises, 2 fall, time per verify unchanged (30.41 against 30.48 ms); 12 answers 82.95 -> 82.42 t/s with acceptance 71.5 -> 73.0 %. The operator took the prefill with that recorded. `GGML_OPENCL_Q40_2D`, `GGML_OPENCL_Q8_I8` (`docs/switches.md`).
- **Found, not fixed here:** a gateway's token mode lost every turn carrying a reasoning effort on a template that reads the level, Qwen3.8's among them, since 1.5.1's effort pass-through: the engine hands the level to the template, the gateway's render did not, the prompts differ, and the gateway fell back to the text path with a log line. The fix is in llm-proxy 1.3.3, which also makes a token-mode model name fail instead of falling back (operator). Answers were right; the label on such turns was not.
- `tools/expert_cache_replay.py --curve-table-only`: the training curve's draft-id table per step, for a history that does not fit the dense arrays. Over one day of production trace it saturates at +0.12 points against the usage baseline (`docs/campaigns/expert-foresight.md`).

## 1.5.2 — 2026-11-06

Release gate against 1.5.1, same window (`measured-here`, llama-bench-style rows: Llama 2 7B Q4_0, A770 GT at 2000 MHz): A770 1963.15 / 70.29, B60 2339.05 / 80.70 with f16 KV; 1848.22 / 66.10 and 2280.25 / 78.92 with q8_0:q4_0. The coder A/B PASS (prefill 41k 783.75 -> 784.25, decode level), acceptance 10/10 x3. The agent A/B PASS (prefill 55k 707.05 -> 706.65, 138k 500.05 -> 499.85), the needle right at 254,970 tokens of 262,144, peak 24,133 MiB, GTT 64 MiB. Flash-Next: prefill 20k 538.27 -> 538.65, decode mean 32.83 -> 33.33, 4 rounds; its A/B reads FAIL on one cell only, the new arm's spread above the old's (11.10 % against 4.27 %, one run at 61 % draft acceptance beside one at 73 %). Accepted by the operator as the variance rule's cell for this patch (9.57 % against 9.02 % on the quiet run before the gate); the answers' texts differ between runs of both arms there. 12 answers on the deployed flags: coder 82.72, 83.07 -> 82.88, 82.99 t/s, agent 48.52, 48.79 -> 49.37, 49.16 t/s. No reset on either card.

- **`--think-budget N`, request field `think_budget`** (default 0, off): at most N reasoning tokens a turn; at N the think block's closer is forced by id through the context guard's own seam and the model answers. A long reasoning that does not repeat is what the loop guard cannot see (a 20-minute block of about 41,500 tokens, repeat share 0.185 against 0.8, `measured-here`). A request on chat or completions may set its own or turn it off with 0 (not `/v1/responses`); `/props` reports the served value, and a forced close is `loop_guard.think_closes`. `tests/test_context_guard.cpp`.
- **`http`: the listening socket uses `SO_REUSEADDR`, not cpp-httplib's Linux default `SO_REUSEPORT`.** Two instances of one user could share a port silently and split its requests, and a start right after another server that used `SO_REUSEADDR` failed with "could not bind" for up to 60 s. Now a second instance is refused, and a restart of the same build binds at once. One transition stays: the first start after upgrading from 1.5.1 or older can fail to bind for up to 60 s if the old server just closed connections, and a unit with a restart policy recovers by itself (`measured-here`, raw sockets). `tests/test_disconnect.cpp`.
- **Patch 0098**, `contrib/llama.cpp/README.md`: decode attention's split by card and depth (the coder +2.9 % at ~3,300 keys, +4.5 % at ~7,000; the agent level), and the plain K-split kernels' work-group on Intel, a defect at heads of 64 and 96 on the A770 that no served model reaches. Flash-Next's A/B reports FAIL on its variance rule only (9.57 % against 9.02 %), its mean up 0.6 %: accepted by the operator.

## 1.5.1 — 2026-11-05

Faster decode on the coder, and arcint on llama.cpp's community GPU tables. The README's "arcint measured the llama-bench way" has the rows, next to stock SYCL measured on the same cards.

- **Decode attention's keys per split follow the KV's length** (patch 0097; `GGML_OPENCL_FA_INTEL_KV_PER_SPLIT` fixes a value, 128 is the old default). `measured-here`: the coder on its deployed flags 74.65 -> 82.78 t/s (+10.9 %), the release A/B's decode 53.70 / 51.50 / 47.40 -> 58.70 / 59.65 / 55.90; the task 10/10 x3. The agent equal, because its verify rows take the GQA kernel.
- **The KV rotations as a fast Walsh-Hadamard transform** (patch 0095, `GGML_OPENCL_FWHT=0` keeps the dense product): the coder +4.0 % and the agent +2.7 % decode, KL inside the bar. Reviewed by Qwen3.8-Flash-Next.
- **Dense Q4_0 on the Intel integer-dot matvec and XMX GEMM** (patch 0096, `GGML_OPENCL_Q40_XMX=0` keeps the float kernels). No served model uses dense Q4_0; Llama 2 7B prefills at 5.4x on the A770 and 5.5x on the B60.
- **Llama 2 7B is admitted**, and `tools/llama_scoreboard.py` measures arcint the way llama-bench does: 5 repetitions, random token-id prompts, rates from the engine's own counters, through the served path.
- **`reasoning_effort` reaches the template** on Chat Completions and Responses, passed through where the template quotes the level; `minimal` keeps thinking on, at low; `/props` publishes `reasoning_effort_levels`.
- **Corrected docs:** SYCL works under the xe driver on both cards. The record's "SYCL aborts under xe" came from a note on runtimes older than the xe transition and is retracted in `DESIGN.md` §2; the Vulkan and vLLM lines are corrected too.

Release gate (`measured-here`, the RC against 1.5.0's package in one window): the A/B passes on all three units. The coder's decode 52.50 / 53.70 / 46.10 -> 58.75 / 59.65 / 55.85 t/s and prefill at 41k 777.75 -> 784.05; on its deployed flags over 12 answers 71.73 -> 82.99 t/s (+15.7 %), the task 10/10 x3. The agent's prefill 696.15 -> 707.10 at 55k and 494.55 -> 500.00 at 138k, decode over 12 answers 46.26 -> 48.44 t/s (+4.7 %), the needle right at 254,970 tokens, peak 24,190 of 24,480 MiB. Flash-Next's prefill 535.13 -> 538.83 and decode 32.17 -> 33.33 t/s. Writer 20.9 -> 21.93 t/s and vision 57.9 -> 62.2. Sanitizers clean; 33/33 on the recipe. One red cell on the way, accepted by the operator: against the 0095 build, Flash-Next tripped the A/B's variance rule with its mean equal, its answers differing in every run.

## 1.5.0 — 2026-11-03

Faster by default on the coder, the full trained context on the agent, and a
batch of opt-in mechanisms from the arc-b580 fork's concept mining
(`docs/campaigns/research-concept-mining/`).

- **On by default** (patch 0094; `=0` restores either): the MTP head's prompt
  pass builds only its layer's K/V (0080, `LLAMA_MTP_KV_ONLY`), and the
  KV-cache rotation matrices stay on the card (0083 bit 2, `LLAMA_SYNC_TRIM`
  now 2). A card window (`measured-here`, 2 rounds an arm): the coder (A770)
  decode +1.8 / +2.0 / +1.8 %, prefill at 41k +6.6 %, texts identical; the
  agent and Flash-Next equal.
- **Rollback by replay** (0086/0087, fixed for hybrid models in 0091;
  `LLAMA_GDN_REPLAY=1`, per unit): the gated delta-net keeps one base state and
  small per-token records instead of whole state copies for MTP rollbacks.
  On the agent 576 MiB less VRAM at equal decode (prefill -1.6 to -3.5 %), which
  buys the model's trained length: the sample `arcint-agent.service` serves
  262,144 tokens (a card window: the needle right at 254,970, peak 24,199 of
  24,480 MiB, nothing evicted, the acceptance task 10/10, a verify's cost
  unchanged).
- **`--llama-mtp-depth-max`** (default 0, off): stop drafting past a context
  depth. Measured on the agent at 115k: drafting still doubles decode there
  (21.0 against 10.1 t/s), so no unit sets it.
- **Opt-in, measured without a gain** (kept for further work, off): the GDN
  state read from cache rows (0081, fixed in 0090), the joint q/k l2_norm
  (0082), the other round-trip trims (0083 bits 1 and 4), fast top-k (0084),
  int8 Q Kᵀ from the q8_0 cache on DPAS (0088) and its 1-3-row staged form
  (0089): the last two cost the agent 25 % and 9 % decode at 115k.
- **Fixes in the series' own tests** (0092, 0093): two test-backend-ops cases
  that could not complete on a card, which is how 0081's write-layout defect
  passed them.
- **`GET /slots`** (`--slots`, off by default): what the slots are doing, as state.

- **`GET /slots`** (`--slots`, off by default; `measured-here`, `tests/slots.sh`,
  `tests/test_slots.cpp`): one entry per slot with `id`, `lane`, `n_ctx`,
  `is_processing`, `n_cache` (the KV cells that slot's sequence holds) and,
  while the slot serves a request, `id_task` carrying that request's
  `X-Request-Id` (1.4.2's id). State only: llama-server's `/slots` also dumps
  the prompt (detokenized), the generated text and the sampling parameters of
  whatever is running; this route names none of it, and `slots.sh` puts a unique
  marker in the busy request's prompt and asserts it is absent from the body.
  Behind the same `--api-key` as every other route; `/props` lists it only when
  it is served. The read is lock-cheap by construction: the slot pool's mutex is
  held only to copy its busy flags and per-slot request ids, the backend's lock
  only for the per-sequence cell high-water (the lock `/props` already takes for
  the loan state), and the document is built outside both.

The series 0080-0089 and `--llama-mtp-depth-max` were implemented by meseeks (a private
DeepSeek-V4.1-Flash quant, run locally) from the concept mining; briefed and reviewed by
Claude, who wrote the fixes 0090-0094.

Release gate (`measured-here`, the release candidate against 1.4.2 in the same window):
the coder's decode 51.50 / 52.70 / 45.25 -> 52.50 / 53.65 / 46.10 t/s and its prefill at 41k 730.25 ->
778.10 t/s (two rounds), its answers byte-identical, the acceptance task 10/10 greedy x3; Flash-Next
equal (three rounds); the writer and the VLM byte-identical at equal speed. The agent with replay:
answers byte-identical, prefill 716.60 -> 695.75 t/s at 55k and 503.50 -> 494.30 at 138k (replay's
price for the context it frees); at 262,144 tokens the needle at 254,970 right, VRAM peak 24,164 of
24,480 MiB, nothing evicted.

Runtime dependency unchanged: llama.cpp 3e4dfa8 with `contrib/llama.cpp/patches`
0001-0094 (0031, 0055, 0061, 0073, 0076, 0078 not carried; 0085 never assigned).

## 1.4.2 — 2026-11-02

One HTTP-surface addition: every request carries an id, so a gateway's log line
and arcint's log lines for the same request can be matched.

- **`X-Request-Id`** (`measured-here`, `tests/reqid.sh`, `tests/test_reqid.cpp`):
  a value the caller sends is taken over when it is 1..128 characters from
  `[A-Za-z0-9._:-]`; absent, empty or anything else becomes a generated `req-`
  plus 16 lowercase hex characters (one 64-bit draw per thread, not a counter).
  A replacement is not an error — the request is served — and the bytes the
  caller sent reach neither a response header nor a log line: that is what the
  narrow grammar buys, since CR, LF, SP, HTAB, every non-ASCII byte and every
  log-field separator fall outside it. The header is on successes, on
  400/401/404/409/500, on the pre-routing auth refusal, on a CORS preflight and
  on SSE responses before the first chunk (`code`, httplib's pre-routing handler
  runs before routing, so the id is resolved once for every request). A request
  refused by the `Expect: 100-continue` handler -- which runs above routing, so
  the pre-routing handler never sees it -- resolves the id there instead, so its
  401 carries the caller's id and not a fresh one (`measured-here`).
- **` rid=<id>` on the request's own log lines** (`measured-here`): the http
  logger line, the refusal lines, the per-request prefill/decode summary and its
  abort line. The id rides on the prepared request struct the handlers already
  pass down; no globals, and the lines outside a request keep their old shape.
  JSON bodies, the Responses objects and `/metrics` are unchanged — no new
  field, no id label (cardinality).
- **CORS**: with `--api-key` on, `X-Request-Id` joins `Access-Control-Allow-Headers`
  and is named in `Access-Control-Expose-Headers`, so a browser client can read
  it back.

Implemented by Qwen3.8-Flash-Next, served by arcint itself in token mode (HTTP
plumbing only; no generation, sampling or template path). The gateway half (llm-proxy 1.3.2:
one id per request, sent and logged) follows this release.

Release gate (`measured-here`, the release candidate against 1.4.1 in the same
window): Flash-Next prefill 534.93 against 535.33 t/s and decode 34.03 against 32.83 t/s
(three rounds, inside the old arm's spread); the coder's decode equal and its answers
byte-identical, the acceptance task 10/10 greedy x3; the agent's prefill equal and its
answers byte-identical. On the release candidate: a caller's id is echoed, an absent one
generated, an invalid one replaced, and a chat request's id is on its prefill and decode
lines.

Runtime dependency unchanged: llama.cpp 3e4dfa8 with `contrib/llama.cpp/patches`
0001-0079 (0031, 0055, 0061, 0073, 0076, 0078 not carried).

## 1.4.1 — 2026-11-02

One patch dropped, nothing added: Flash-Next decodes at 1.3.0's rate again.

- **0078 dropped** (the graph-input staging bound, on in 1.4.0). 1.4.0's release
  gate measured Flash-Next's decode 2.2 % below 1.3.0 (32.97 against 33.70 t/s,
  nine runs of each build). The bisect (`measured-here`, four rounds
  each against the 1.4.0 package) named 0078: 1.4.0 without it decodes 33.75
  against 32.85 t/s, back at 1.3.0; dropping 0077 as well adds nothing, and
  dropping 0075 gains nothing. The mechanism is not measured; the likely path is
  0078 staging the CPU-island copies (Flash-Next is the only unit with CPU
  islands). The coder's small checkpoint-restore gain from 0078 goes with it.
  `GGML_OPENCL_STAGE_MB` is gone; `GGML_OPENCL_STAGE_INPUTS` works as in 1.3.0.

Release gate (`measured-here`, the release candidate in the same window):
- Flash-Next (B60) against 1.3.0, four rounds: decode 34.20 against 34.15 t/s on the
  runs with the majority answer, back at 1.3.0; prefill 534.77 against 535.45 t/s,
  ab.py's verdict a spread FAIL (one run at 531.2), no slowdown in the mean.
- Coder (A770) against 1.4.0: decode equal, the answers byte-identical; the
  acceptance task 10/10 greedy x3.
- Agent (B60) against 1.4.0: prefill at 55k / 138k 716.55 / 503.70 against
  714.15 / 502.55 t/s, the answers byte-identical.

Runtime dependency unchanged in kind: llama.cpp 3e4dfa8 with
`contrib/llama.cpp/patches` 0001-0079 (0031, 0055, 0061, 0073, 0076, 0078 not
carried).

## 1.4.0 — 2026-11-01

Token mode for gateways, the serving-ops package and thinking replay across a
steering message. Every new surface is off or inert until a request or a flag
asks for it; without them the chat route's bytes are unchanged (golden
captures 12/12 byte-identical, `measured-here` on the stub).

Part of the feyntalk chain, released together: llm-proxy 1.3.0 (the gateway
that renders and translates token mode), feyntalk-render 1.0.0 (the client-side
renderer), and `docs/feyntalk.md` (how the three fit and how to run them).

**Contract change (operator decision): Chat Completions validates `arcint`
strictly.** A non-object, an unknown key, a non-boolean `timings`, or a `v`
other than 1 is now a 400. Before 1.4.0 the field was ignored on this route,
so a client that sent an unrelated `arcint` object must remove it or send only
`timings` (and optionally `v: 1`); `/v1/responses` already validated its own
`arcint` object. The operator chose the strict behaviour over silently
dropping unknown keys. `chat_template_kwargs` is not part of this contract (see
thinking replay below).

- **Token mode, the engine side** (`docs/campaigns/feyntalk.md`, "Token mode,
  revised"), per request on `/v1/responses`:
  - `GET /v1/responses/renderer` serves the unit's renderer material (decode
    pieces, special tokens, the chat template and its source, the think-tag
    geometry) and its canonical hash. The material is built once, on the first
    GET; a build that fails leaves the unit serving with token mode off and
    says why in the log.
  - `arcint.token_mode: true` with `arcint.renderer_hash` and
    `arcint.render.prompt_sha256`: a stale hash or a prompt the unit would
    render differently is a 409 before a slot is taken. Token mode needs
    `stream: true` and is text-only (an image part is refused). The stream carries
    an `arcint:token` event per accepted output token before the unchanged text
    event, and `arcint:span` events for thinking, tool calls, the loop guard and
    the context guard.
  - `/props` reports `token_mode: "ready"` on every llama unit whose material
    pre-flight passed (no flag; the GGUF's template), `"off"` on TTS units and
    where the build failed.
  - `arcint.input_ids` is schema-checked and refused as not served yet.
- **A run of function calls is one assistant turn** (W6g): Responses input and
  the stored output behind `previous_response_id` map
  `[reasoning]? [message]? [function_call]+` to ONE assistant message, so
  parallel calls round-trip as the turn the model produced (no prefix-cache miss
  from that turn on), and a continuation renders byte-identically to the same
  history sent inline. A duplicate `call_id` inside one run is a 400.
- **Thinking replay (`preserve_thinking`)**: `chat_template_kwargs.preserve_thinking`
  on Chat Completions and `arcint.preserve_thinking` on Responses keep every
  assistant turn's thinking, not only the turns after the last user query, so a
  steering message does not drop a running tool loop's reasoning (a UAT
  measured a 10.6 % prefix-cache hit without it, `measured-here`). Absent
  renders exactly as before; the token-mode prompt hash covers the flag.
  Templates differ in the default: the Qwen3.6 coder template drops replayed
  thinking unless the flag is true, the Qwen3.8 templates keep it unless the
  flag is false (`code`, the GGUFs' templates). `/props`' `chat_template_caps`
  reports `supports_preserve_thinking` beside `supports_preserve_reasoning`.
  `chat_template_kwargs` stays a passthrough (llama-server's dialect):
  `enable_thinking` and `preserve_thinking` must be booleans, the names the
  template context sets itself (`messages`, `tools`, `add_generation_prompt`,
  `bos_token`, `eos_token`, `strftime_now`) are a 400, and every other key
  reaches the template unchanged (`code`, `src/core/chat.cpp`). A token-mode
  gateway must render with the same keys, or the prompt hash is a 409.
- **`POST /tokenize` and `POST /detokenize`** (llama-server-compatible, behind
  the same key as every other route): `/tokenize` takes
  `{content, add_special?, with_pieces?, model?}` and returns `{tokens}`; with
  `with_pieces` it returns `{id, piece}` objects, and a piece that is not valid
  UTF-8 on its own is the array of its byte values. `content` must be a
  string: llama-server's mixed array of strings and ids is a 400. A chat body
  (`messages`, `tools`, …) or a Responses body (`input`, `instructions`,
  `tools`, …) is counted through the request's own prepare path, BOS included
  where the generation adds it, and returns `{tokens, count}`, so the count is
  the prompt the same request would decode; an image part is a 400 (the
  generation counts image tokens through the projector, which this route does
  not run). `/detokenize` takes `{tokens}` (integers in the vocabulary, each
  checked) and returns `{content}`, special tokens rendered as text
  (llama-server's default `unparse_special=true`). The `model` field picks the
  lane exactly as the generation routes do.
- **`--metrics`**: `GET /metrics` in the Prometheus text format (requests by
  route and status, tokens, prefill and decode seconds, cache hits, drafts,
  per-lane queue and slots, model loaded). `arcint: {timings: true}` returns the
  per-response timings on Chat Completions and Responses.
- **`--api-key` / `--api-key-file`**: a bearer key on every route except
  `GET`/`HEAD /health` and a real CORS preflight, checked before any body is
  read (an unknown path is 401 too, `Expect: 100-continue` is answered 401),
  compared as SHA-256 digests in constant time; the server keeps only the
  digest. A key that is empty, has a control character, DEL or a leading or
  trailing space refuses to start; a group- or world-readable key file warns.
- **`--tls-cert` / `--tls-key`** behind the CMake option `ARCINT_TLS` (default
  OFF; the OFF build links no OpenSSL, and the Debian package is the OFF
  build). The certificate and key are loaded before the model, so a bad pair
  is refused before the model load. One local patch to the vendored cpp-httplib honours a
  handler's `Connection: close` (`third_party/httplib-arcint.patch`,
  `THIRD_PARTY.md`).
- One tokenisation per request: the prompt count and the backend's prompt ids
  share one encode, one pass with a bounded buffer and an exact retry; a
  188,900-byte text costs 40.36 ms instead of about 161 ms (`measured-here`,
  off the cards, `tools/tokenize_cost.cpp`).
- llama.cpp series:
  - 0077 (on, `LLAMA_EXPERT_CACHE_ALIAS=0` turns it off): Strata's
    VRAM page-alias tripwire (`code`, Strata's source), sampled — a write/read-back over up to 16 blocks
    of each bank-ring allocation and one whole slice of each expert-slot
    tensor; a finding warns and the load proceeds. About 53.8 MiB written and
    read back once on the IQ3_S Flash-Next artifact (`code`), instead of
    Strata's full scan (about 24 GiB at a 12,000 MiB slot budget).
  - 0078 (on): a graph input is staged only when the whole copy fits the
    staging ring without a wrap, otherwise one blocking write; the ring size is
    `GGML_OPENCL_STAGE_MB` (8-1024, default 32). The coder's checkpoint restore
    does not regress: time to first token 2.07 / 2.07 s against 1.3.0's
    2.17 / 2.37 s (A770, `measured-here`).
  - 0079: under the compute runtime's LEO mode on a DG2 card (the A770) an
    image1d_buffer above 16,384 texels aborts in the runtime; arcint now skips
    such an image and takes the buffer kernel. With it the A770 runs under LEO
    (test-backend-ops 12,867 of 12,881, the default driver's pass set); the
    coder under LEO decodes +6 % and prefills -5.6 % against the default
    driver, so the units stay on the default driver (`measured-here`;
    `docs/campaigns/vram-user-space.md`). The default driver and the B60 take
    the same images as before.
  - 0074 (the q/k norm + IMRoPE in one kernel) and 0075 (the CPU miss rows'
    prefetch) are in the series, off: 0074 is correct on both cards and buys no
    decode, 0075's levels buy nothing or cost (`measured-here`, card windows).
    0076 is retired, 0073 (the prefill expert gather) is not in 1.4.0.
- `docs/switches.md`: every environment switch of 0059-0079 and of the tools,
  with its default and the code line it is read at.
- The container image's builder stage carries diffutils (the 1.3.0 image build
  failed on the golden compare).

Release gate (`measured-here`, the release candidate against 1.3.0 in the same
window):
- Coder (A770): decode 51.55 / 52.75 / 45.25 t/s on both builds, prefill at 41k 729.3 against
  730.5 (inside the spread), the answers byte-identical; the acceptance task 10/10 greedy x3,
  10/10/9 at 0.7. `/tokenize` ids equal `llama-tokenize` on three texts; the count equals the
  generation's `usage.prompt_tokens` with thinking on, off and with tools. A steering turn's
  prefix-cache hit: 13.4 % without `preserve_thinking`, 99.6 % with it (prefill 1,476 -> 229 ms).
- Agent (B60): prefill at 55k / 138k 712.8 / 501.85 against 715.4 / 503.0 t/s (inside the
  floor), the answers byte-identical.
- Flash-Next (B60): prefill equal (533.75 against 535.73 t/s in four rounds); **decode 2.2 %
  slower**, 32.97 against 33.70 t/s pooled over nine runs of each build in three passes, with the
  same draft acceptance (each verify step slower). The cause is not isolated yet (suspects: 0078's
  staging of CPU-island copies, 0077's bank-ring rescan on a relearn); the operator accepted it
  for 1.4.0, the fix is owed for 1.4.1. 0077's load cost is inside load-to-load noise (alias
  check on 61.6 / 56.6 s, off 52.1 / 64.2 s to `/health`; 60.5 MB written and read back).
- Token mode `ready` with the renderer material served on all three (`/props`, the material's
  hash, the load log).

Runtime dependency unchanged in kind: llama.cpp 3e4dfa8 with
`contrib/llama.cpp/patches` 0001-0079 (0031, 0055, 0061, 0073, 0076 not
carried).

## 1.3.0 — 2026-10-31

The Open Responses API, an adaptive MTP window on the coder, and the prefill slot
loan for Flash-Next; answers checked at the answer-level bar (all `measured-here`
unless marked):

- **`POST /v1/responses`** (`docs/campaigns/feyntalk.md`): the Open Responses
  request and resource, non-stream and SSE streaming, an in-memory store with
  `previous_response_id` continuations and slot affinity,
  `POST /v1/responses/{id}/cancel` (cancel-by-id stops a 14k-token prefill in
  1.28 s, the same bound as closing the socket), the official compliance suite
  7/7. The chat route's bytes are unchanged (golden captures).
  - Prior reasoning is replayed by the chat template's own rule (Qwen3 keeps
    the reasoning of assistant turns after the last user message): in a tool
    loop the prefix cache now reuses the previous turn's output (median 100 %
    of it per step, before: re-prefilled every step), the task 4/4 in both arms.
  - `--think-ctx-reserve N` (default 0, off): when a turn's reasoning would run
    past the context minus N tokens, the think block's closer is forced so the
    answer or tool call fits; on the agent it fired exactly at the budget,
    the answer and a tool call after it parsed.
  - `truncation: "auto"` drops replayed reasoning oldest-first (never a
    message) and never refuses a prompt that `disabled` serves.
- **MTP width policy** (`--llama-mtp-policy cost`, `--llama-mtp-cost-seed`,
  default off; `docs/campaigns/research-mtp-width-policy.md`): Strata's
  cost-aware window in the serving path, seeded with the card's measured round
  times. Coder on the A770: decode on the six-answer set 56.27 -> 64.92 / 65.42
  t/s (+15.8 %), the acceptance task 10/10 x3 at 90.1/90.0/90.1 -> 92.8/90.9/93.5
  t/s; a sampled battery 10/10 x9 and 9/10 x1. Not adopted on Flash-Next
  (-2.6 %) or the agent (the greedy task flipped). The round trace
  (`ARCINT_MTP_TRACE`) and `tools/mtp_width_replay.py` price a width rule
  offline.
- **Prefill slot loan** (`--llama-slot-loan MIB`, `--llama-loan-chunk N`,
  default off; `docs/campaigns/prefill-slot-loan.md`): the expert cache lends its
  tail layers' slots to a long prompt's compute buffers and gets them back
  before decode. Flash-Next on the B60: prefill at 103,638 tokens 217.7 ->
  347.9 t/s (+59.8 %), +18 to +19.5 % at 18.8k; KL inside the twin floor; no
  margin to the card's total beyond an eviction guard.
- Expert route trace (0069) and the per-card expert profile save (0070), opt-in
  (`docs/campaigns/expert-foresight.md`).
- 0071: int8 DPAS for the prompt's grouped expert GEMM on sub-group-16 devices,
  opt-in (`GGML_OPENCL_KQ_MM_ID_I8`, off): 2.0x on IQ3_S and 1.3x on IQ4_NL in
  test-backend-ops, +1.2 to +3.2 % served prefill on Flash-Next; not adopted
  (argmax agreement -2.5 to -4.3 points against bit-identical fp16 twins); the
  GEMMs it covers are 7-11 % of Flash-Next's prefill.
- 0072: the OpenCL backend's launches use uniform work groups (each ragged
  launch rounded up, the kernels bounded): the full test-backend-ops is identical
  with and without it under the default driver on both cards (B60 12,724 /
  12,881, A770 12,867 / 12,881, the same failure sets), and the runtime's LEO
  mode (OpenCL on Level Zero, `EnableLEO=1`) no longer rejects them
  (`docs/campaigns/vram-user-space.md`).
- Tools: `tools/fn_sweep.py` --unit agent|coder|flashnext, --device, --reverse,
  --no-mtp, --prompt-max; the KL tools mask the assistant's tokens
  (`tools/capture_vs_capture.py --spans`, `tools/tokenize_turn.py`) and report the
  twin floor's verdict.

The KL tools in detail: the quality instruments that shipped in 1.2.7 — `tools/capture_vs_capture.py`'s
twin baseline (`--baseline A B --candidate C`) and its `--mask` token ranges —
gain three things:

- `--spans`: the assistant mask from a chat request's role ids
  (`tools/kld_served.py`'s `assistant_spans`), so a served arm is scored on the
  positions the model writes, masked beside unmasked. A plain-text corpus arm
  has no roles, and the tool says so instead of inventing one.
- the twin's floor as TWO numbers per metric — mean KL and argmax agreement,
  each with the two runs' own spread — with the candidate flagged inside or
  outside that spread per metric. `CLAUDE.md`'s answer-level bar (0.03 nats, 1
  point) prints beside it, unchanged: a card's floor is no bar.
- the row convention: a capture row scores the NEXT token (row position p holds
  the prediction of token p+1), so a token range is masked as the row range
  [start - 1, end - 1) — the reply's first token's prediction is inside, the
  token after the reply outside.

A turn's ids are tokenised with its closing marker (a merge rule, no measured
case here), and `tools/tokenize_turn.py` writes the transcript with
`parse_special=false`, the setting the capture tokenises at. The single mode's
output labels its two lines `unmasked:` and `masked:` and states the row
convention; a run without a mask prints the no-roles note.

Unit changes, not defaults: the coder runs `--llama-mtp-policy cost` with the
A770's seed; Flash-Next runs the slot loan (`--prefill-chunk 8192
--llama-slot-loan 6400 --llama-loan-chunk 8192`).

Runtime dependency unchanged: llama.cpp 3e4dfa8 with `contrib/llama.cpp/patches`
0001-0072 (0031, 0055, 0061 dropped).

## 1.2.7 — 2026-10-30

Faster decode on every unit and faster prefill on the coder; answers checked
at the answer-level bar (`docs/campaigns/fusion-coder-night.md`, all
`measured-here`):
- 0064: the MoE router kernel on one sub-group a token, 2.5x faster;
  KL 0.023656 -> 0.023594, the task 10/10; the greedy texts change (sum order).
- 0065: a verify's conv-state snapshots in one launch (+1.8 % coder decode,
  the same answers).
- 0066: the delta-net generation kernel for verify batches up to 8 tokens, on by
  default (+1.1 % coder, +2.3 % agent with 0065, the same answers).
- 0067 + `llama_spec`: with `--llama-mtp-vocab` the draft context's unread
  rows stay on the device (the vocabulary's -0.8 % prefill on the coder gone).
- `--prefill-ubatch N`: llama.cpp's n_ubatch (default unchanged, 512). 1024 on
  the A770 coder: prefill-41k +15 %, the same answers, +219 MiB VRAM.

Unit changes, not defaults: `--llama-mtp-vocab` on the coder (+10 to +13 %
decode, the task 10/10) and Flash-Next (+2.9 %), and `--prefill-ubatch 1024`
on the coder (the production units run them since 2026-10-26, coder task 10/10
twice). The coder with all of it against 1.2.6: decode +13.6 / +21.9 / +14.7 %,
prefill-41k +15.7 %.

Request cancellation (DESIGN §3.7): a client that leaves and a stop signal end a
request at its next token or prefill batch, also while nothing is written (a
long prompt's prefill, a buffered tool call). A zero-timeout socket peek on the
request's own connection (cpp-httplib built with poll; one `Request::socket`
field in the vendored header); the slot line names the cause and the tokens
actually prefilled; a non-streamed request answers a stop with 503
`server_stopping` and gets no body when its client is gone. Measured on the
A770 with the coder and a 37,723-token prompt, against the parent binary
(`tools/cancel_check.py`, `measured-here`): the slot is free 1.8 s after a
streamed client leaves (42.6 s before), 1.6 s non-streamed (42.3 s), SIGTERM
exits after 1.8 s (42.7 s), and the same needle prompt sent right after the
abort is answered correctly. Speech and transcription do not cancel yet.

Quality instruments: `tools/capture_vs_capture.py` compares a candidate against
a baseline's own run-to-run twin (`--baseline A B --candidate C`) and restricts
the KL to given token ranges (`--mask`).

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (64
patches: 0064-0067 new); dependencies unchanged. `arcint-stt` (1.2.0) and
`arcint-imggen` (1.1.1) are unchanged. Release check: the install of the
published package in a fresh container (the operator's call: the unit and
card ladders had run on the tree).

**Published** (2026-10-30): `arcint` 1.2.7-1 built by its recipe from the
v1.2.7 tag tarball (sha256 `da561b3d…`, deb `2e9d44b5…`) and published to the
trixie repository (index verified); installed from the public repository in a
fresh trixie container, where the coder answers on the A770 and `/props` names
1.2.7 (`1d93d5d`). Container image `ghcr.io/marfrit/arcint:20261030T052224`
(`:edge`) from main. `arcint-stt` stays at 1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.6 — 2026-10-25

The loop guard's last 1.2.5 residual fixed, and the release A/B reads decode
rates on the majority answer. Every switch stays **off by default**; with none
set a request is served as in 1.2.5.


- **A stretch's budget point judges recovery on the tokens** — 1.2.5's
  residual: a budget point the door reaches by 64-token stretches (no counted
  line) decided on the last counted line share, so a loop the line detector
  cannot count (lines of 20 characters or less, or no newline) after a varied
  stretch was lifted rather than escalated. Such a point now reads a token
  repeat share: the share of 8-token grams in the stretch that occurred
  earlier within the last 2,048 generated ids, recovered when it is below the
  low mark. A point reached by a counted line keeps the line share; every
  decision, the counted line's too, starts the next span, so a counted-line
  loop's repeats are not carried into a later stretch's share. The
  tracker records only while the door is open; with the door shut or the
  guard off nothing is computed. Loops with a period up to the window
  (2,048 ids) are caught. Residual (`code`): a short-line loop with one
  varying token per cycle (a counter in lines of 20 characters or less) has
  few exact 8-gram repeats and is still read as recovered; a long stretch of
  legitimately repetitive text without counted lines (a table of short
  lines, a long newline-free JSON) can read as looping once the door is
  open. (`code`)
- **The release A/B reads decode on the majority answer** —
  `tests/acceptance/ab.py` gates a decode rate on the runs whose answer has
  the majority md5 across both arms, and lists the other runs with their md5,
  tokens, draft acceptance, verifies and rate; with fewer than two such runs
  in an arm, or a tie, every run is gated, as before (operator, 2026-10-25).
  Every decode answer of the served check runs to its 300-token cap, so a run
  with another answer is another workload: its draft acceptance differs under
  speculation (`measured-here`, the coder's and Flash-Next's served logs).
  `cells/served_check.py` prints an `ACCEPTANCE-DECODE` line per answer for
  it. A fixed-length decode arm was considered and dropped: the answers are
  already fixed in length. Read this way, 1.2.5's first Flash-Next window
  passes (its one slow run was the one with another answer) and its second
  still fails (slower on the same answer).

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (60
patches), unchanged from 1.2.5; dependencies unchanged. `arcint-stt` (1.2.0)
and `arcint-imggen` (1.1.1) are unchanged.

**Release check** (`measured-here`, 2026-10-25, the pre-tag package): the
device-free suite 340 cases and `ctest -L unit` 6/6; the branch's mutations
red. The Flash-Next speed A/B against 1.2.5 (the B60, IQ3_XXS with the served
check's flags, 4 rounds), the first under the majority reading, failed the
gate as written on decode spread while faster: on the majority answer (2 old
runs, 4 new) 38.20 against 38.33 t/s, the new arm's spread 1.83 % (its
fastest run, 38.8 t/s) against the allowance of 0.52 % from the two old runs;
prefill equal (618.5 / 618.7 t/s). On the same answer the draft acceptance
still varies 65.5-67.6 % between runs, so two runs do not measure an arm's
spread. The operator accepted the result (2026-10-25); a spread rule that
fails only a slower candidate, and a minimum of majority runs per arm, are
on the 1.2.7 list. Not run: the coder's and the agent's A/B (their paths
change only with the loop guard's door open, which the agent never opens;
`code`); the token-share rule is unit-tested only.

**Published** (2026-10-25): `arcint` 1.2.6-1 built by its recipe from the
v1.2.6 tag tarball (sha256 `efc0e4fa…`) and published to the trixie
repository (index verified); installed from the pool on the card host, where
the coder (`--loop-guard ladder`) and the agent run it and answer the
stop-string check. `arcint-stt` stays at 1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.5 — 2026-10-25

A fixes and clean-up release: the 1.2.4 release review's three loop-guard
items, the round-1 follow-ups on the door's budget, and seven review leftovers
from 1.2.2/1.2.3 on the serving path. Every switch stays **off by default**.
With none set two things still change for clients: a streamed answer no
longer starts with the line breaks that follow the think block's closer (as
the non-streaming answer never did), and a `/v1/completions` prompt that ends
inside an open think block starts the turn in the block, as chat does.

- **The door's budget ends every open door (ladder)** — 1.2.4's ladder
  escalated only on a line at or above the threshold, so a door opened at
  detection whose share then fell below it held its masks to the token cap.
  The ladder now decides at two budget points, `door_grace` counted lines
  after the detection (the nudge point) and `grace` more (the slap point): a
  share still at or above the low mark (threshold - 0.1) nudges, then slaps,
  as before; a share below it means the model recovered, and the door lifts
  its masks (latched) instead, with no nudge or slap, so a recovered turn
  keeps its reasoning (operator, 2026-10-25). After a lift the door stays
  shut and a renewed loop follows `ladder-nodoor`'s rule: a turn lifted at the
  nudge point is nudged at the new detection and slapped on over lines; a turn
  lifted at the slap point was already past its nudge, so the new detection
  slaps at once. The answer stays watched in a turn whose door opened (also
  after a lift), and `self_closes` counts only a close while a mask was
  active. A lift is logged, with no counter of its own. `ladder-nodoor`,
  `detect`, `nudge` and `slap` keep 1.2.3's semantics. (`code`)
- Known residual (`code`, from the release review): a budget point reached by
  the 64-token stretches (no counted line) decides on the last counted
  share. A loop the detector cannot count (lines of 20 characters or less, or
  no newline) after a varied stretch can therefore be lifted rather than
  escalated and run on to the token cap, with the masks off, so the model
  can still end the turn. 1.2.4 held the masks in that case.
- **A ladder whose closer has no id lifts at the slap point** — on a
  vocabulary whose closer is text the slap has nothing to force; the ladder
  now lifts the door there instead of holding the masks. No served model is
  affected (their closers are single tokens). (`code`)
- **One opener check for chat and completions** — whether a rendered or raw
  prompt ends inside an open think block is decided by one helper on the
  shared tag table (every family when the artifact sets the extended tags,
  the default family otherwise); no literal tag is left in the handlers, and
  the chat path sets the extended flag before the check. The served templates'
  result is unchanged, which a test pins. (`code`)
- **`door` mode's budget** — `door` is the mask alone and has no nudge or slap,
  so a mask could hold a turn to the cap on its own. After `door_grace +
  grace` counted lines without a close, the door lifts its masks (the
  multi-newline ids and the turn-ending ids it added) and says so once in the
  log; the turn continues unguarded, as with the switch off. No new response
  key, and a later detection does not reopen the lifted mask. (`code`)
- **Door counters measure the sampled candidate set** — `door_masked` and
  `door_eog_masked` count a step when a masked id would have been a candidate
  of the draw. `candidate` is now the set the draw actually samples from, after
  the row's truncation (top-k, top-p, min-p), for every `top_k` value: at
  `top_k` 0 a top-p cutoff could exclude a finite masked logit and the old
  code still counted it against the whole row. Observability only: the draw is
  byte-identical, which a fixed-seed test pins. (`code`)
- **The door's budget advances by tokens** — the budget counted ended lines
  only. `loop_observe_` never ends a line without a newline and past its line
  cap it truncates and keeps the line open, so a model that switched to
  newline-free text never advanced the budget and the masks could again hold
  the turn to the cap. Each stretch of 64 generated tokens with no counted
  line now counts as one line-equivalent for the door's budget only — never
  for the detector's window. 64 is conservative against the 15–25 tokens a
  counted line costs, so a turn with lines keeps the line budget exactly.
  (`code`)
- **A lifted door is not reopened** — in `door` mode the budget's lift is
  latched: a later detection leaves the masks off and the door counters do not
  grow (the round-1 mutant that deleted the latch survived; the test now reds
  with it deleted). The door's grace also starts at its opening, so a reopened
  door cannot inherit a spent budget. (`code`)
- **A stop string splitting a tag keeps the tag's id** — a stop string that
  begins with the last bytes of the closer's text splits the closer's piece;
  the released first part carries no id (ordinary text), and the id rides on
  the part that stays held. Before, the held tail reached the tracker with id
  -1, so the block stayed open and the answer came back as reasoning (1.2.2's
  residual). Residual: the closer's released first part is text, so it shows at
  the end of `reasoning_content`; the block closes and the answer is clean.
  Avoiding it needs a stop matcher that knows the tags. (`code`)
- **Streaming drops the line breaks after the closer** — the non-streaming
  split (the reference) dropped them; the streamer kept them, so the two paths
  disagreed on the same token stream. The streamer now drops leading line
  breaks at the content's start, and only there: a reply with no block keeps
  its content as generated. (`code`)
- **The positional id fallback refuses a lossy pairing** — the flattened
  open/close id lists are id sets; the backend drops a role's -1 entry, so an
  id's index stops being its tag pair's index and zipping the two lists paired
  an opener with another family's closer. The zip now only builds when every
  pair contributed both ids, otherwise no pairing is built; the per-pair field
  is the lossless source. (`code`)
- **The detector and a closer in one piece** — on text-fallback vocabularies
  the detector ran before the closer check: a piece that carried a counted
  line and then the closer tripped the ladder and closed in the same call, so
  the nudge landed in the answer. Only the bytes before a completing closer go
  to the detector, and a detection or escalation on that line is counted but
  does not act. (`code`)
- **The slap forces the open family's closer** — its fallback forced the
  flattened first close id, i.e. another tag family's closer, when an extended
  pair had been opened by text. The slap now forces the closer of the family
  that is open, or none when that family's closer is text. (`code`)
- **`/v1/completions` gets the chat path's start state** — a raw prompt that
  ends inside an open block starts the turn in the block, so the masks and the
  loop guard watch it from the first sample; before, completions always started
  undecided and such a turn ran unwatched. (`code`)
- **Dead branch and log wording** — `loop_on_detect_`'s content branch was
  dead (its only caller passes false; the content phase aborts elsewhere) and
  is gone with its parameter. The loop-guard log lines said "lane:" without a
  lane number; the sampler does not know the lane, so the word is gone.
  (`code`)
- **Clean-up, no behaviour change** — the dead `inclusive` parameter of the
  two door counters removed, the unread id dropped from the stored masked
  logits, one helper for the closer-strip warn/latch, the counter list in
  handlers.cpp in one place, the `n == 0` draw spends the counters like the
  greedy path, and `loop_guard_door_ladder` reads the door branches instead of
  `loop_guard_is_ladder` carrying a second invisible condition. (`code`)
- **The `loop_guard` object on the wire** — `loop_guard_json` returns a plain
  `json` instead of an `ordered_json`: the response body is a plain `json`, so
  the keys already landed alphabetically and the "last key" test checked a
  property no client saw. The order test is replaced by one on the object as
  it goes out: the serialized non-streaming response and the stream's finish
  frame each carry all seven keys with their values. No change for clients.
  (`code`)
- **Tools** — `tools/clean_turns_gate.py` sends each arm's temperature (it
  only printed it, so both arms ran at the unit's default row). The speaker
  similarity tool `tools/tts_voice_sim.py` has a clean-room ECAPA-TDNN head,
  `tools/speaker_head.py`, written from a behavioural specification and the
  paper; the tool is Apache-2.0 again (it carried a CC BY-SA 3.0
  transcription), and its gate number is unchanged: 0.598038 over the 46
  clips, the cross pair 0.262419 (`measured-here`). `THIRD_PARTY.md` records
  both the recipe and the checkpoint's licence.

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (60
patches), unchanged from 1.2.4; dependencies unchanged. `arcint-stt` (1.2.0)
and `arcint-imggen` (1.1.1) are unchanged.

**Release check** (`measured-here`, 2026-10-25, the pre-tag package): the
device-free suite 329 cases and `ctest -L unit` 6/6, the package build's tests;
the branch's mutations red (each new test against its named mutation). The
Flash-Next speed A/B against 1.2.4 (the B60, IQ3_XXS with the served check's
flags, 4 rounds, twice) failed the gate as written, both times on decode:
first on spread (the one slow run, 37.3 t/s, was the one run with a
different answer), then on speed, 38.52 against 38.05 t/s (38.50 against
38.10 on the runs with the same answer); prefill equal in both (618.4 /
618.8 and 618.3 / 618.6 t/s). The decode split of four more runs, old / new /
old / new: the sampler 0.03 s an answer on both binaries, draft acceptance
65.2-65.8 % and 116-117 verifies on both, the difference in the GPU verify
time, and the old binary's own runs spanning 37.7-38.3 t/s against the new
binary's 37.9-38.0. Read as run-to-run variation of the forward, not a cost of
the release's code; the operator accepted the 1 % (2026-10-25). The guard's
budget and lift are unit-tested only, not run on the card.

**Published** (2026-10-25): `arcint` 1.2.5-1 built by its recipe from the
v1.2.5 tag tarball (sha256 `acfa0516…`) and published to the trixie
repository (index verified); installed from the pool on the card host, where
the coder (`--loop-guard ladder`) and the agent run it and answer the
stop-string check, the streamed answer now without the line breaks after the
closer. `arcint-stt` stays at 1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.4 — 2026-10-25

The loop guard gains a door rung; every switch stays **off by default**, and
with none set a request is served as in 1.2.3. The coder unit's ladder now
includes the door (operator, 2026-10-24).

- **Door rung** — `--loop-guard door|ladder|ladder-nodoor`, with
  `--loop-guard-door-grace` (20) and the same three names in the request
  field. At detection, while the think block is open, the sampler masks every
  vocabulary id whose decoded piece consists only of newline characters and
  has two or more of them; the single-newline token stays legal. Nothing is
  injected and no token is forced: the model draws normally and may close by
  its own draw. The order is detect → door → nudge → slap → abort; the
  door opens at detection and stays open through the nudge (after the door
  grace) and the slap, and is gone once the block closes. `door` is the mask
  alone (never nudge or slap); `ladder` includes the door; `ladder-nodoor` is
  1.2.3's ladder exactly (nudge at detection, no mask), so one binary can
  compare both. The door ids are scanned once at model load from the
  vocabulary the backend owns. In a speculative lane the mask applies inside
  `sample()`, so a draft the mask forbids is a mismatch and drops the rest.
  The response's `loop_guard` object and the decode line count `self_closes`
  (the model's own close while the mask was open, not a slap) and
  `door_masked` (draws at which a masked token sat in the row's candidate
  set). `/props` reports the mode and `door_grace`.
- **Answer watched after a door self-close** — after a turn in which the door
  opened, the content phase feeds the detector too, and a looping answer ends
  on `finish_reason` `loop` exactly as after a slap. The answer starts from a
  clean window at the block's close, so reasoning lines (including the loop
  that opened the door) do not count against it; an answer that restates a
  line or two of its reasoning once stays normal. A turn whose door never
  opened keeps 1.2.3's unwatched answer, and `detect`/`nudge`/`slap` never
  open the door.
- **No end of turn inside the open block** — while the door is open and the
  think block is open, the turn-ending ids are illegal next tokens, applied to
  the logits in the same place as the newline mask (before penalties and the
  draw); the closer is never masked, and `ignore_eos` turns it off. With
  `think_eog_mask` set the mask is the same one and applied once. The
  `loop_guard` object and the decode line add `door_eog_masked`, last after
  `door_masked`: draws at which an end-of-generation id was a finite candidate
  the door removed.
- **The door on the card** (`measured-here`, the coder on the A770, its
  model card's thinking row, seed 1, 64k cap). On the 9 tasks that had hit
  the cap in the screening, with the door in the ladder all 7 looping runs
  ended fully correct; all 7 closed by the model's own draw, 5 by the door
  alone within seconds of opening and 2 after the nudge, and no forced token
  was needed in the whole round. The same set without the door needed the
  slap 4 times. README, "New: loop guard for small models".
- `ladder` now includes the door. On a unit that set `ladder` in 1.2.3 a
  detection now (a) waits the door grace (20 counted lines) before the nudge
  instead of nudging at once, (b) masks the multi-newline tokens until the
  block closes, (c) with `think_eog_mask` off also masks the turn-ending ids
  in the open block, and (d) watches the answer after the model's own close,
  so a turn that 1.2.3 recovered with the nudge and an unwatched answer can
  now end on `loop`. `ladder-nodoor` restores 1.2.3's ladder.
- Known residual (`code`, from the release review, not observed): the nudge
  and the slap fire only on a line where the repeat share is at or above the
  threshold. If the door is open with `think_eog_mask` off and the share then
  falls below it without the model closing the block, nothing escalates and
  the turn-ending ids stay masked, so the turn runs to the token cap where
  1.2.3 could have ended it (fixed in 1.2.5). The counters `door_masked` and
  `door_eog_masked`
  count against the whole row when `top_k` is 0 (observability only; fixed in
  1.2.5).

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (60
patches), unchanged from 1.2.3; dependencies unchanged. `arcint-stt` (1.2.0)
and `arcint-imggen` (1.1.1) are unchanged.

**Release check** (2026-10-25): the device-free suite 305 cases and `ctest
-L unit` 6/6 on the tagged tree, the package build's own tests; the
mutations of the gap fixes red (`measured-here`, on the branch). The card
numbers above and the answer watch's offline replay (0 of 391 recorded
non-loop answers would abort) are from dev builds of the same mechanism. Not
run on the release candidate, by the operator's decision: the same-window
speed A/B against 1.2.3 and the acceptance task; every switch off is 1.2.3's
path (`code`).

**Published** (2026-10-25): `arcint` 1.2.4-1 built by its recipe from the
v1.2.4 tag tarball (sha256 `a12aabde…`) and published to the trixie
repository (index verified); installed from the pool on the card host, where
the coder runs it with `--loop-guard ladder` (now with the door) and the
agent with the switches as before, each answering the stop-string check.
`arcint-stt` stays at 1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.3 — 2026-10-24

A loop guard for small models and two sampling rows by phase, all behind
switches that are **off by default**; with none set, a request is served as
in 1.2.2. The coder unit turns on the loop guard and the non-thinking row
(operator, 2026-10-24).

- **Loop guard** — `--loop-guard off|detect|nudge|slap|ladder` (request
  field `loop_guard`; `/props` `sampler_defaults.loop_guard`). A detector on
  the reasoning's lines (stripped, longer than 20 characters) keeps the share
  of repeated lines over the newest `--loop-guard-window` 200; a line repeats
  when it equals an earlier one or, under `--loop-guard-match near` (the
  default; `exact` the alternative), has a character-3-gram Jaccard of at
  least 0.8 with one of the last 400 distinct lines. At
  `--loop-guard-threshold` 0.8 (hysteresis 0.7) the ladder climbs: a fixed
  sentence is injected into the reasoning once (nudge); after
  `--loop-guard-grace` 40 more looping lines the think block's closer is
  forced by token id (slap); a looping answer after the slap ends the turn
  with `finish_reason` `loop` (abort). A forced token ends a speculative
  verify walk at its position. The response's `loop_guard` object and the
  decode line count detections, nudges, slaps and aborts. The test and what
  it does not heal: README, "New: loop guard for small models".
- **Non-thinking row** — `--nothink-temp`, `--nothink-top-p`,
  `--nothink-top-k`, `--nothink-min-p`, `--nothink-presence-penalty`: a
  request that resolves to thinking off starts from this row instead of the
  thinking row; the request's own fields still win; `/props` reports it.
  On the coder the card's non-thinking row (0.7 / 0.8 / 20, presence 0 as
  measured) lifted the sampled acceptance task from a mean of 9.056 (7 of 90
  runs at 0/10) to 9.922 (none of 90 at 0), the shortfall 1.2.2's release
  check named.
- **Answer row** — `--answer-temp`, `--answer-top-p`, `--answer-top-k`,
  `--answer-min-p`, `--answer-presence-penalty`,
  `--answer-frequency-penalty`: in a thinking turn, the sampler switches to
  this row once the think block closes (the presence and frequency penalties
  count the answer only). Measured without effect on the coder after a full
  reasoning (the answer follows the reasoning); shipped as a switch, not set
  on any unit.
- The loop guard's nudge no longer leaves its last piece at the start of the
  next reasoning line the detector judges.

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (60
patches), unchanged from 1.2.2; dependencies unchanged. `arcint-stt` (1.2.0)
and `arcint-imggen` (1.1.1) are unchanged.

**Release check** (`measured-here`, 2026-10-24, the pre-tag package): the
device-free suite 286 cases and `ctest -L unit` 6/6, the package build green.
Same-window speed A/B against 1.2.2 with every switch off: the coder (A770)
and the agent (B60) pass with byte-identical texts. On the coder with its
1.2.3 flags (the ladder, the non-thinking row): the acceptance task 5/5 at
10/10 greedy and 30/30 at 10/10 at temperature 0.7; the agent 3/3 at 10/10.
The loop guard's false-positive run completed: 21 of 21 tasks, 19 fully
correct, 1 wrong with no guard event, 1 ended on `loop` after a real loop in
the reasoning and again in the answer. Not run: Flash-Next's A/B (its sampler
path is the agent's, every switch off; `code`).

**Published** (2026-10-24): `arcint` 1.2.3-1 built by its recipe from the
v1.2.3 tag tarball (sha256 `bf0f02f4…`) and published to the trixie
repository (index verified); installed from the pool on the card host. The
agent runs it with the switches off (the stop-string check, the acceptance
task 10/10); the coder's unit carries `--loop-guard ladder` and the
non-thinking row and takes them at its next start. `arcint-stt` stays at
1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.2 — 2026-10-24

Agent turns gain two opt-in guards: an open think block no longer offers the
tokens that end the turn, and a tool call can be constrained to the declared
schemas. Both are switches, **off by default**; a unit or a request turns them
on. The reasoning split by token id below is not a switch: it is on for every
artifact whose tags are single special tokens.

- **Think-block mask** — `--think-eog-mask` (also the request field
  `think_eog_mask`; `/props` reports it). While a think block is open, the
  end-of-generation ids (unless the request sets `ignore_eos`), the request's
  `stop_token_ids` (the same set the stop check ends on) and a second opener
  are masked in the sampler, so an empty or mid-block stop cannot happen; the
  block's closer is never masked. Fed in all three llama decode loops (plain,
  multimodal, speculative verify).
- **Tool-call grammar** — `--tool-grammar` (request field `tool_grammar`). A
  GBNF built from the declared tools makes an unterminated or malformed call
  unreachable: the opener, a declared function, its required parameters in any
  order, the optional ones, values typed by their schema, the closer. Dormant
  while a think block is open; a non-object or unconfinable schema is the
  client's 400. A lost sync is counted on the decode line and fails open (the
  rest of the turn runs unconstrained) instead of escaping as a 500.
- **The think block decided by the closer's token id.** The reasoning split
  and the stream now see the generated token ids: a closer spelled from
  ordinary tokens stays reasoning, the special-token closer ends the block,
  and the streaming and non-streaming paths run the same splitter. Text a
  request's stop strings hold back is released cut at the generated pieces,
  each whole piece with its own id, so the closer and the opener keep theirs:
  before this, a stop string beginning with a line break (a role prefix after
  a newline, as agent frameworks send) cost the closer its id, the block never
  closed and the answer came back as reasoning with empty content; it reached
  the dev build that ran this content in production, not a package. A line
  break ahead of a self-opened block keeps the split undecided, as the mask
  is, and the non-streaming split drops the line breaks around the tags as the
  text split does. Residual (`code`, untested): a stop string that begins with
  the tail of a tag's text splits that tag's piece, and a split piece carries
  no id, so such a block stays open.
- **The reasoning stream holds back a torn UTF-8 code point**, as the content
  path already did, so no reasoning delta is invalid UTF-8 (DESIGN §3.7).
- **`reasoning_closed` on the stream:** the chunk that carries `finish_reason`
  says whether the think block was closed when the turn ended, as the
  non-streaming message does.
- Review fixes riding with them: the mask's block tracker settles instead of
  re-opening (B1), the mask covers exactly the stop check's set (B2), the
  closer guard (B3), a guarded grammar mask (B4), tests that can go red for
  the stream order and `reasoning_closed` (B5, B6).

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (60
patches, 0001-0063 without 0031, 0055 and 0061), unchanged from 1.2.1;
dependencies unchanged. `arcint-stt` (1.2.0) and `arcint-imggen` (1.1.1) are
unchanged.

**Release check** (`measured-here`, 2026-10-23, the build of this content):
the device-free suite 228 cases and `ctest -L unit` 6/6, the libllama build
green, the operator's mutations of B2/B3, B4b and the token-id change red as
predicted (4/4 each). Tool-call grammar gate on the coder (A770): off 11 of 12
malformed, on 0 invalid, a non-object schema 400, the CSV task through a tool
call 10/10 ten times, the T=0 answers byte-identical off and on, decode 79.2-79.3
against 79.3-79.4 t/s. Think-block mask on the agent (B60): the empty stop with
the mask off, answered with it on. Acceptance task 5/5 at 10/10 greedy on the
coder and on the agent. Same-window speed A/B against 1.2.1: coder and agent
pass with byte-identical texts, Flash-Next passes in four rounds (33.38 ->
34.23 t/s; two rounds under-sample the old binary's spread). The coder's
sampled bar at 0.7 (mean 9.056 over 90 runs, upper bound 9.62) fails on the
unit's thinking-row sampling for thinking-off requests, not on 1.2.2's code
(the instruct row: 9.900 over 30); the fix is a later release's.
The stop-string fix (`measured-here`, 2026-10-24): the device-free suite 239
cases and `ctest -L unit` 6/6, eight one-line mutations of it each red, the
pre-tag package build green; on the coder (A770, T=0) a request with a stop
string beginning with a line break gave an empty answer with the block open
on the dev build that ran this content, and closes the block and answers on
the fixed build, streaming and non-streaming, as without the stop.

**Published** (2026-10-24): `arcint` 1.2.2-1 built by its recipe from the
v1.2.2 tag tarball (sha256 `95392892…`) and published to the trixie
repository (index verified); installed from the pool on the card host, where
the agent and the coder ran it (the stop-string check answered on both, the
acceptance task 10/10 on the agent) until 1.2.3. `arcint-stt` stayed at
1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.1 — 2026-10-20

Flash-Next decodes faster: the expert cache's CPU miss path gets Strata's
multi-token rows for the remaining expert types, and every miss of a verify
window goes to the CPU.

- **0063** (`contrib/llama.cpp/README.md`): Strata's multi-token AVX2 rows
  (`src/kernels/cpu/iq_avx2.cpp`) for IQ2_XS, IQ3_XXS, IQ3_S and IQ4_NL, so
  every layer of the served Flash-Next GGUFs takes the fast path (before,
  only layers whose three projections were IQ2_S, IQ2_XXS or Q2_0 did; the
  rest ran ggml-cpu's single-token dot products). `GGML_OPENCL_CPU_MISS_MAX`
  defaults to 64 (was 16): with 10 experts a token and at most 4 tokens a
  verify window that is every miss on the CPU, as Strata does.

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (60
patches, 0001-0063 without 0031, 0055 and 0061); dependencies as in 1.2.0.
`arcint-stt` (1.2.0) and `arcint-imggen` (1.1.1) are unchanged.

**Release check** (`measured-here`, 2026-10-20, the B60, the pre-tag
package with the Flash-Next unit's flags): IQ3_XXS decodes **38.08 / 38.02
t/s** on six answers (1.2.0: 33.85 / 33.87), prefill 622 t/s at 20k, KL as
served 0.2173 against Q8_0 (1.2.0: 0.2191), Paris and the needle right.
Measured the evening before on dev builds (Flash-Next campaign, stage 10):
each kernel equal to ggml-cpu's dot product on test data and 1.8-2.9x
faster at four tokens; the old path forced back on the patched build at the
baseline (so the gain is the new rows); UD-Q3_K_XL 12.5 -> 16.7 t/s, below
the operator's 20 t/s line for switching quants, so IQ3_XXS stays. The
other services do not use the miss path (`code`); their 1.2.0 checks stand.
A byte tripwire, reported: three of IQ3_XXS's eight answers change wording,
and the forced-old-path control also differs from the base build, so the
difference is not only the new rows; not explained; the answers and the KL
are right.

**Published** (2026-10-20, recorded with 1.2.2): `arcint` 1.2.1-1 built by
its recipe from the v1.2.1 tag tarball (sha256 `a3779bd9…`) and published to
the trixie repository (index verified); installed from the pool on the card
host, the agent and the coder restarted on it. Not run: a fresh-container
install (the Depends and the recipe were unchanged from 1.2.0). `arcint-stt`
stayed at 1.2.0-1, `arcint-imggen` at 1.1.1-1.

## 1.2.0 — 2026-10-19

Voice and vision (`docs/milestone-1.2.0.md`, the units' contract
`docs/speech-service.md`): three on-demand units on the Arc Pro B60, each
with `Conflicts=` against the card's language, image and other speech units.

- **Vision input**, `arcint-vlm` on :8083: Qwen2.5-VL-7B-Instruct (Q4_K_M,
  Q8_0 projector) through llama.cpp's `libmtmd`, now linked into arcint.
  `/v1/chat/completions` takes OpenAI `image_url` parts as
  `data:image/...;base64` URIs (a file path or a remote URL is 400), at most
  8 images of at most 16.8 M pixels a request; an image prompt over the lane
  is the usual 400 `context_length_exceeded`. `/props` reports the
  projector's vision and audio halves.
- **Text to speech with voice cloning**, `arcint-tts` on :8084: Qwen3-TTS
  12Hz 1.7B Base, German. `--tts --tts-profiles DIR`; `/v1/audio/speech`
  takes a voice **name** from the server's enrolled profiles
  (`/v1/audio/voices`) and refuses any reference-audio field: a voice is
  enrolled on the host with `tools/tts_enrol.py` (shipped in
  `/usr/share/arcint/`), never through the API. `--tts-gen-device cpu`, the
  unit's placement (operator's decision): the backbone on the card, the
  projector's speaker encoder, code predictor and acoustic decoder on the
  CPU. The production projector is Q8_0 with the code head and embedding at
  f16. A TTS unit refuses chat with 400.
- **Speech to text**, `arcint-stt` on :8091, the new package `arcint-stt`:
  whisper.cpp v1.9.5's server (`arcint-whisper`) built against the ggml
  installed from arcint's patched tree, Whisper large-v3-turbo,
  `/v1/audio/transcriptions`; its patch adds `/props` (the model, the
  decoding defaults, the GPU device in use, the build) and stops serving
  upstream's `/load`.
- **0062**, `libmtmd`'s Qwen3-TTS acoustic decoder decodes the frames it is
  given instead of a padded 72-frame window (`tools/mtmd` only).
- The arcint package ships the `arcint-vlm` and `arcint-tts` unit
  templates beside `arcint.service`.

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (59
patches, 0001-0062 without 0031, 0055 and 0061), compiled in, with
`libmtmd`; dependencies as in 0.8.0. `arcint-stt`: whisper.cpp `d1be6fde`
on the same tree. `arcint-imggen` is unchanged (1.1.1).

**Release check** (`measured-here`, 2026-10-19, the pre-tag packages;
milestone §9.11): the release gate `tests/acceptance/ab.py` against 1.1.1's
binary, alternated: the coder 51.10 / 47.60 / 44.10 t/s and 725.20 at 41k
(1.1.1 the same decode, 725.45), the agent 709.35 / 498.90 t/s at 55k /
138k (equal to 1.1.1), every answer right and the same bytes in every run of
both binaries on both cards; the acceptance task 9/10 (coder) and 10/10
(agent). No KL arm: the llama.cpp trees differ only in `tools/mtmd`. VLM
gate 9/9 (floor 1.0, whole-word matching; its red, wrong expectations, 0/9);
TTS real-time factor 1.1167 (floor 1.0) and round-trip WER 0.0264 (floor
0.10, worst sentence 0.333, floor 0.5) on 46 Tatoeba sentences; STT WER
0.0547 on 12 FLEURS `de` clips (floor 0.08, equal to the CPU run). The image
input fixes against the pre-fix binary as their red: a file path in
`image_url` was opened, a streamed bad image ended the process; on 1.2.0
both are 400 / an error event, and the process serves on.
Open after the release: the voice-similarity floor (C5) needs the household
speakers' own recordings, two each; naturalness is judged by ear.

**Published** (2026-10-19): `arcint` 1.2.0-1 and `arcint-stt` 1.2.0-1 built
by their recipes from the v1.2.0 tag tarball (sha256 `b88acd5d…`) and
published to the trixie repository (index verified). A fresh trixie
container installed both from the pool and ran each new service once from
the shipped unit flags on the B60: an image question ("Cat", and "Paris"
for text), a WAV in an enrolled voice, and that WAV transcribed back word
for word. One release build failed the round-trip test's named-lanes
`/health` check (a sampling race in the test, not the server; the rebuild
passed, and the check now waits for the whole state).

## 1.1.1 — 2026-10-18

More image models (`docs/milestone-1.1.1.md`, the units' contract
`docs/imggen-service.md`): **Qwen-Image** for lettering (German included),
**FLUX.2 klein 4B** with image editing, and **ESRGAN 4x** upscaling for print,
each model its own on-demand unit next to `arcint-imggen` on the Arc Pro
B60: `arcint-imggen-qwen` on :8081, `arcint-imggen-flux` on :8082, both
with `Conflicts=` against the card's language units and the other image
units. `arcint-imggen` (Z-Image Turbo, :8085) is unchanged.

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (58
patches, 0001-0060 without 0031 and 0055); the `arcint-imggen` package's
`arcint-sd-server` must be 1.1.1 for the new units (0059, 0060).

**Release check** (`measured-here`, 2026-10-18, the release build, the
1.1.1 session's arms replayed and its CPU references reused): Qwen-Image
512² PASS (cos worst 0.998676, 26.26 dB) at 0.95 s a step, 1024² 20 steps
in 158.9 s at a peak of 18,827 MiB; the klein edit PASS (0.999539,
32.43 dB); the served edit (`/v1/images/edits`, init image +
reference) 17.2 dB from a CPU sd-server running the same request, below the
proposed 20 dB floor (a local divergence, not the VAE; released with that gate open by the operator's decision,
`docs/campaigns/imggen-served-edit-divergence.md`); the upscale route 512² -> 2048² in 27.9 s; the
red cases of 0059 (by the new final floor) and of the op suites FAIL.
Unchanged paths: Z-Image Turbo 512² seed 42 pixel-identical to 1.1.0's;
the 1.1.1 language binary answers the capital question on
both cards (its new OpenCL programs build at start on the B60 and the A770). No full A/B against 1.1.0: the language path's code is
unchanged but for two OpenCL programs it builds at start.

- **0059, `CONV_3D` on OpenCL** (implicit GEMM, the depth folded into the
  reduction): Qwen-Image's Wan VAE decodes on the card (2.2 s at 512²); before
  it the graph crashed. Op cases at the VAE's own shapes; a 32-bit bound.
- **0060, `LEAKY_RELU` on OpenCL**: the ESRGAN upscaler runs on the card
  (before it segfaulted). Contiguous input only: the strided kernels
  measured wrong in the suite and stay off.
- **The image gate's tolerances (D6, operator, 2026-10-18)**: per model,
  `tools/imggen_gate.py`'s `MODEL_TOL`: Qwen-Image and FLUX.2 klein 0.003,
  Z-Image Turbo 0.001; without a baseline arm the final image is held to a
  per-model PSNR/SSIM floor (the previews never pass the VAE, so a VAE
  defect passed the per-step gate), and a missing final image fails.
  Parity also covers `--flow-shift`, `--ref-image`, `--init-img`,
  `--strength`, the mask and the upscaler.
- **The units**: `/v1/images/edits` on the flux unit uses the uploaded image
  as init image (strength 0.75, per request through the prompt suffix) and
  as FLUX.2's reference; `/sdcpp/v1/upscale` on both new units from
  `--hires-upscalers-dir`. The package installs all three unit templates.

## 1.1.0 — 2026-10-18

Image generation (`docs/milestone-1.1.0.md`): text-to-image with Z-Image
Turbo on the Arc Pro B60, on demand, served by stable-diffusion.cpp's own
`sd-server` built against arcint's patched ggml tree, as the new package
`arcint-imggen` and the unit `arcint-imggen.service`. arcint is no longer a
language-only server (charter D1); multimodal input stays out.

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (56
patches, 0001-0058 without 0031 and 0055), compiled in; dependencies as in
0.8.0. `arcint-imggen`: stable-diffusion.cpp `f0aac52` in upstream mode on
the same tree, the OpenCL ICD loader and Intel's compute runtime.

**Pre-tag check** (`measured-here`, 2026-10-18, the packages): the release
gate `tests/acceptance/ab.py` against 1.0.0's binary, alternated: the agent
708.65 / 498.45 t/s at 55k / 138k (1.0.0 695.65 / 491.9; 0058 takes its MTP
head in the prompt pass), the coder 51.05 / 47.45 / 43.95 t/s and 724.25 at
41k (1.0.0 51.10 / 47.50 / 44.10, 724.70), Flash-Next 617.17 / 35.27
(1.0.0 595.17 / 35.30) in three rounds, after a two-round A/B that failed on
the decode spread alone (the low runs occur in both binaries; tagged on the
three-round pass by the operator's decision); every answer right and the
same bytes in every run; the equivalence and concurrency suites, the
sanitizers, the acceptance task 10/10 (agent) and 9/10 (coder).
The image service in the same window, 1024², 8 steps: 2.14 s a step against
10.95 with upstream's q8_0 GEMM and 4.77 with sd.cpp's generic RoPE, the VAE
decode 6.33 s, peak VRAM 13.4 GiB, the image gate PASS against a CPU
reference (cos worst 0.999926, 42.59 dB) within the baseline arm's
tolerance, both red cases FAIL; 512² 0.476 s a step. sd.cpp's own Vulkan backend on the same card and files: 7.64 s a step at 1024², 1.78 at 512².

- **0057, the fused `ROPE_APPLY` op** (CPU and OpenCL), ported from
  stable-diffusion.cpp's ggml fork with an original OpenCL kernel; the sd.cpp
  patch `contrib/sdcpp/upstream-rope-apply.patch` lets upstream mode use it.
  `ggml-rpc.h`'s op count follows it. Unreachable from libllama.
- **0058, the q8_0 GEMM on the XMX units** (the B60; the A770 does not build
  it): a 1024² DiT step 5.1x faster. It also takes the language models'
  Q8_0 weights in batches of 16 or more on the B60, which in the served
  GGUFs are only the MTP draft heads (the agent's and Flash-Next's); the
  answers cannot change, the speed is in the A/B above.
  `GGML_OPENCL_Q8_XMX=0` is its off switch, `GGML_OPENCL_Q8_XMX_RED=1` its
  red case.
- **`test-backend-ops`** carries `test_rope_apply` (with a cross-check
  against sd.cpp's own decomposition) and Q8_0 `MUL_MAT` cases for 0058.
- **`contrib/sdcpp`**: the recipe `build-sdcpp.sh` (a pristine export of
  sd.cpp `f0aac52`, the series asserted in tree and binary) and two sd.cpp
  patches: the RoPE guard, and `/health` and `/props` for `sd-server` (model,
  encoder, VAE, backend and card, defaults, build).
- **`arcint-imggen` package** (`contrib/packaging/arcint-imggen`):
  `/usr/bin/arcint-sd-server`, `/usr/bin/arcint-sd-cli`, the unit template
  and the gate tool. The unit: port 8085, `Conflicts=` with the B60's
  language units, the DiT as q8_0, the VAE with the direct conv
  (`--conv-direct auto,vae=on`: 2.43x faster than im2col with the same image;
  sd.cpp's `auto` picks im2col on OpenCL).
- **`tools/imggen_gate.py`**: the image gate, per-step latent previews and
  the final image against a CPU reference, comparative against a baseline
  arm; it refuses arms whose prompt, size, steps, seed, sampler or models
  differ. **`tools/imggen_profile.py`**: kernels ranked by device time.
- The development record's two "defects" were arms that differed in prompt
  or steps (`docs/campaigns/imggen-attention-path.md`, closed).

## 1.0.0 — 2026-10-16

arcint 1.0: the charter's criteria met (`docs/milestone-1.0.0.md`): the
three services on the libllama engine from the released package, Flash-Next
on one card plus host RAM, MTP drafting with recurrent rollback, the
deployed contexts with their needles, every reference mechanism built,
measured or set aside, the switches documented and the 1.x promise stated
(the HTTP surface, the command-line flags and the operational switches).

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (54
patches), compiled in; dependencies as in 0.8.0.

**Pre-tag check** (`measured-here`, 2026-10-16, the package): the release
gate `tests/acceptance/ab.py` against 0.8.1's binary, alternated, two runs
each: the agent 695.5 / 491.9 t/s at 55k / 138k (0.8.1 695.5 / 491.75), the
coder 51.2 / 47.6 / 44.2 t/s and 725.6 at 41k (0.8.1 51.05 / 47.55 / 44.1,
725.4), Flash-Next 595.25 / 34.7 (0.8.1 595.1 / 34.6): every metric equal
within the window's spread, every answer right, the agent's and the coder's
the same bytes; the equivalence and concurrency suites, the sanitizers, the
acceptance task 10/10 (agent) and 9/10 (coder); DFlash2 opt-in answers and
drafts from the package.

- **DFlash2 drafting on the libllama engine, opt-in** (charter B2,
  `docs/campaigns/dflash2-agent.md`): `--llama-dflash-gguf FILE` drafts with
  a DFlash2 drafter in place of the MTP head, `--llama-dflash N` (1-7,
  default 7) drafts a verify, `--llama-dflash-min-p P` is the selector's
  stop, `--llama-dflash-ubatch N` (default 64) the drafter's batch (a
  512-row reservation cost ~480 MiB of logits). llama.cpp's `draft-dflash`
  at the pin rebuilt on libllama (`src/exec/llama_dflash.cpp`): the target's
  layer inputs injected into the drafter's 2,048-position window after
  every target decode, one drafter pass a block, its selector's lattice
  walked greedily (`src/exec/dflash_walk.h`), the verify walk and the
  recurrent rollback the MTP path's; a context checkpoint carries the
  drafter's window; a prefill injects only the last 2,560 prompt rows and
  the window before each checkpoint (the operator's call, beyond the
  reference). Refused with `--llama-mtp` and under `--llama-layer-split`.
  Measured on the B60 (`measured-here`, 2026-10-16, the agent's Q4_K_M at
  212,992 tokens, the Q4_K drafter, against MTP 5 in the same build): +27 %
  on a code answer, -5 % prose, -8 % at 4k, -2 % at 55k, -33 % at 130k,
  -36 % at 200k; the reference's own server loses past ~60k too (+30 % at
  4k, +15 % at 58k, -26 % at 135k); below ~60k the reference gains and the
  port does not (open). At 212,992 tokens its acceptance task scored 0/10,
  twice the same bytes, where MTP 5 and MTP 7 scored 10/10 and plain
  decoding 8/10 in the same build (at 32,768 tokens DFlash2 scored 10/10):
  the target's greedy text depends on how many rows each verify carries,
  but MTP 7's verifies carry 8 rows too; not attributed further (open). Not
  on the agent unit, which keeps MTP 5 at 245,760 tokens (operator,
  2026-10-16): its sessions are long, and the drafter's VRAM would cost
  ~32k of context (arithmetic from file sizes and the measured peaks: it
  fits at 212,992, not at 245,760). `/props` reports the drafter's own draft
  count (`dflash.drafts`: `--llama-dflash` capped by the drafter's trained
  block). The red builds (`tests/dflash/`)
  catch shuffled features, a stale block, kept rejected rows and unverified
  drafts; three mutants (wrong layers, a block off by one, no checkpoint
  state) did not move the measurements and need stronger forms.

**Release speed gate:** `tests/acceptance/ab.py` serves the last release's
binary and the candidate alternately in one window (old, new, old, new) and
fails the candidate if it is slower than the old binary beyond the old
arm's run-to-run spread (at least 0.5 %), if its own spread exceeds the old
arm's by more than 0.5 %, or if an answer is wrong (operator, 2026-10-16;
DESIGN §5). Each binary is named with its sha256. The
`*-served` cells' references carry `"gate": "report"`: run.py still prints
REGRESSED against the recorded floors but they no longer fail the run.

## 0.8.1 — 2026-10-16

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` (54
patches: 0001-0056 without 0031 and 0055), compiled in; dependencies as in
0.8.0. The pin move's step 3 (every patch's red case and the KL arms of one
and four sequences a batch on the new base) is done (charter C3).

**Pre-tag check** (`measured-here`, 2026-10-16, the package, two processes a
service): answers, needles, the equivalence and concurrency suites and the
sanitizers pass; the acceptance task 10/10 (agent) and 9/10 (coder). The
speeds sat 0.1-1 % under 0.8.0's floors (agent 694.3 / 490.9 t/s, coder
50.6 / 47.2 / 43.8, Flash-Next 594.1 / 34.7-34.8); 0.8.0's binary,
alternated with the package in the same window, measured the same and missed
the same floors (the dev host's drift over a day). Tagged on that A/B, and
the speed gate is now the same-window A/B against the last release, the
floors a report (operator, 2026-10-16; DESIGN §5).

- **The opt-in alternatives are out of the llama.cpp series** (operator,
  2026-10-16): the mechanisms that measured slower or neutral and were left
  behind a switch (the hyper-connection fusion, the K-split F16 matvec, the
  per-pair gather grid, the two grouped MoE matvecs, one activation term,
  the bank prefetch) are removed from the patches that added them (0022,
  0023, 0030, 0035, 0049; the context of 0032, 0044, 0050, 0051 and 0056
  follows), with their red-case and debug switches and the `FUSE_RMS_SCALE`
  alias; patch 0031 (fixes to the grouped matvec) and patch 0055
  (Infernix's LFRU policy, +1.6 % on the gate set and -2.1 % on six other
  prompts) are dropped, the other patches keep their numbers. The default
  paths' code is unchanged except for the prefetch's dead kernel arguments,
  its per-launch bookkeeping, and the MoE GEMM's expert bound back at 512
  (raised to 1024 only for the grouped matvec). Measured against the
  deployed 0.8.0 (`measured-here`, 2026-10-16): test-backend-ops on both
  cards over the series' op families gives the same counts and the same
  failing cases (the pin's 74 MXFP4 MUL_MAT_ID cases on the B60, three
  head-64 FLASH_ATTN_EXT cases on the A770); served with the units' flags,
  old/new/old/new, the three services answer with the same bytes (md5) and
  the same rates (Flash-Next 595.0 / 594.6 -> 594.7 / 594.7 t/s at the 20k
  needle, 34.3 / 34.9 -> 34.4 / 34.4 t/s; the agent 695.7 / 695.4 -> 695.8 /
  695.3 at 55k, 491.9 / 491.8 -> 491.9 / 491.7 at 138k; the coder 51.0-51.1 /
  47.5-47.6 / 44.1 -> 51.1-51.2 / 47.5-47.6 / 44.1, prefill 725.3 / 725.5 ->
  725.1 / 725.8 at 41k); the coder's peak VRAM 15,950 -> 15,885 MiB, cause
  not measured. `docs/switches.md`
  lists 86 switches in five classes.
- **0036's support check builds the kernels first**: since the pin move to
  `3e4dfa8` they load at the first buffer allocation, and a q8_0 GET_ROWS
  support query before it answered no. Found by the pin move's red-case
  run (a filtered test-backend-ops run tested nothing); serving was not
  affected.
- **Flash-Next serves IQ3_XXS by default** (operator, 2026-10-15, for its
  accuracy: KL 0.218 / top-1 89.7 % against IQ2_XS's 0.294 / 87.1 % vs
  unsloth's Q8_0). `contrib/systemd/arcint-flashnext.service` takes the
  IQ3_XXS file with 12,000 MiB of expert slots and the CPU misses; IQ2_XS
  stays an option, run from the same unit with its file and 13,400 MiB of
  slots. Measured with the 0.8.0
  package (`measured-here`, B60, the files on the NVMe, two processes):
  595.2 / 595.0 t/s at the 20k needle, 35.6 / 34.5 t/s decode, Paris and the
  needle, peak VRAM 23,312 MiB; the `flashnext-served` cell's floors follow.

## 0.8.0 — 2026-10-15

**Runtime:** llama.cpp `3e4dfa8` with `contrib/llama.cpp/patches` 0001-0056,
compiled in; the package depends on the OpenCL ICD loader and recommends
Intel's compute runtime. **`marfrit-openvino` is no longer a dependency**:
a host upgraded from 0.7.x may keep it installed as the way back to 0.7.12.

- **The OpenVINO engine is retired** (operator, 2026-10-15; charter A6).
  The documentation and the design were rewritten for the libllama engine
  first (README, DESIGN, llm.txt, DEVELOPMENT, docs/history.md); then the
  executor, its allowlist, the GPU-plugin patch series and its recipe, the
  IR exporters and the OpenVINO-only tests left the tree. Everything of the
  era is at the tag `openvino-history` (`docs/history.md`).
- **Interface** (DESIGN §8.7): the OpenVINO engine's flags (`--model`,
  `--paged-kv`, `--prefix-cache-mib`, `--offload-ratio`, `--dflash`, ...) and
  `--model-id` are refused by name; `--engine ov` is refused; `/props` and
  `/health` lose the reservation, the prefix cache and the paged-KV fields;
  `/props` gains `model.architecture`; `quant` is the GGUF's file type;
  `cache.kv_dtype` reports `--llama-kv` (it read "f16" whatever the flag
  said); the 503 bodies lose `reservation` and `kv_blocks_free`; the stub
  serves as `stub`.
- **Gates** (operator, 2026-10-15; DESIGN §5): the equivalence and
  concurrency suites run on `--engine llama` with the answers gated and
  byte equality a reported tripwire; per-service served floors at the last
  release's pre-tag numbers minus their spread (`*-served` cells); the
  acceptance task at least 9/10, 10/10 the target, for the coder and the
  agent.
- **Patch 0056: IQ4_NL banks on the CPU-miss slow path.** The slow path
  read an IQ4_NL bank's split scales and quants as GGUF blocks; Flash-Next's
  IQ3_XXS file (18 IQ4_NL down projections) faulted at its first request
  with the CPU misses on. Fixed; IQ3_XXS with the misses decodes 30.6-37.5
  t/s on six answers against 18.5-28.9 without, KL +0.0044 nats
  (`measured-here`, B60; `contrib/llama.cpp/README.md`, 0056).
- **Flash-Next quant options** (operator, 2026-10-15; charter A2): IQ2_XS
  stays the shape; ISTA-DASLab's IQ3_XXS serves on demand on the same port
  (`contrib/systemd/arcint-flashnext-iq3xxs.service`, 12,000 MiB of slots,
  the CPU misses); UD-Q3_K_XL waits for the host's 96 GB.
- **Measured before the tag** (`measured-here`, the 0.8.0 package, each
  model staged on the NVMe, two fresh processes a service): the agent
  695.3 / 695.1 t/s at 55k and 491.9 / 491.6 at 138k, the acceptance task
  10/10; the coder 51.1 / 47.5 / 44.0 t/s decode and 725.5 at 41k, the task
  9/10; Flash-Next 665.8 / 665.4 t/s at the 20k needle asked right after the
  capital and 42.2 / 42.3 t/s decode; the equivalence and concurrency suites
  pass on the agent and the coder; the sanitizers pass. These are the
  served cells' floors from now on.
- **Package and image**: the recipe builds the one engine and refuses to
  build a 0.7.x tag; the image is one Fedora 43 image with Intel's compute
  runtime (`docs/docker.md`); the 0.7.12 images were published on
  2026-10-15 (`ghcr.io/marfrit/arcint:20261015T141859`).

## 0.7.12 — 2026-10-15

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp **`3e4dfa8`** (upstream master of 2026-10-15; until now
`bed0a85`) with `contrib/llama.cpp/patches` 0001-0056. Every number is
`measured-here` on the named card with the units' flags; dev builds of the
old and the new base, alternated for Flash-Next; the record is
`contrib/llama.cpp/README.md`, "Moving the pin", and
`docs/campaigns/research-upstream-llama-2026-10.md` (on the `qfndev` branch).

- **The llama.cpp base moved** 288 commits forward. 46 patches applied
  unchanged, ten were resolved by hand. Running it found two semantic
  changes: upstream builds Flash-Next's indexer as `ggml_lightning_indexer`,
  which OpenCL has no kernel for, with its support probe off (0052 turns the
  probe on and keeps the unfused graph on such a device); and an MTP
  context's hidden state is now a state embedding (arcint's draft batch
  moved to `llama_batch_ext_set_embd_state`). Suites (12 op families) pass
  on both cards; KL as served: Flash-Next 0.3700 -> 0.3693, the dense agent
  and the coder identical. Served: Flash-Next +1.3 % on six answers, the
  dense agent's prefill 697.7 / 493.4 -> 695.5 / 491.9 t/s at 55k / 138k,
  the coder 51.2 / 47.5 / 44.1 -> 51.1 / 47.6 / 44.1 t/s with the same
  texts; the needles, the facts and the acceptance task unchanged. Owed for
  this move: the patches' own red cases and four-sequence KL arms.
- **The package's ggml-cpu is native.** The recipe exports
  `SOURCE_DATE_EPOCH`, which ggml reads as a reproducible build and answers
  with `GGML_NATIVE=OFF`: every package's ggml-cpu since 0.5.5 was SSE-only. With
  Flash-Next's CPU misses that cost 7.7 % (45.6 against 49.4 t/s on one
  answer; a dev build configured as the package otherwise decoded 49.3-49.4,
  and without the CPU misses the package matched it). The
  recipe now asks for `GGML_NATIVE=ON` and checks the CMake cache.
- **Flash-Next's draft head Q4_K** (a unit change, measured on 0.7.11): the
  MTP file with its LM head Q4_K and the rest as before decodes +1.5 % on
  six answers with 156 MiB less VRAM; `tools/flash_next_mtp_gguf.sh` writes
  it.

## 0.7.11 — 2026-10-15

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0056. One
llama.cpp patch, for Flash-Next; the dense agent and the coder have no
expert cache and are unchanged. Every number is `measured-here` on the B60
with the Flash-Next unit's flags and Strata's adapt rule, one binary with
the switch off in the other arm, fresh processes, except the kernel times
(one thread on the host's CPU, seeded data) and the coder's line (its own
unit on the A770 while Flash-Next decodes); the details are
in `contrib/llama.cpp/README.md` (0056) and
`docs/campaigns/flash-next-llama-engine.md` (on the `qfndev` branch).

- **Patch 0056: the expert cache's decode misses on the CPU.** Strata's
  doorbell tier with Strata's CPU kernels: at a decode layer's first expert
  projection the first 16 missed (token, expert) pairs go to a CPU pool
  (8 threads) that computes them from the bank in host memory with
  multi-token AVX2 rows (each 32-value chunk decoded once for the tokens of
  a verify), while the card computes the hits and reads the other misses
  over the link. Opt-in with `LLAMA_EXPERT_CACHE_CPU_MISSES=1`. On Strata's
  request, the two gate answers, a Python function, a German explanation and
  a story: 38.7-39.0 / 38.6-38.8 / 41.7-41.8 / 34.7-34.9 / 31.8-31.9 /
  31.5-31.6 -> 43.8-44.0 / 43.1-43.3 / 43.7-43.9 / 45.8-46.1 / 38.9 /
  35.0-35.1 t/s (+15.2 % on the mean). KL as served 0.3700 against 0.3673
  (the bar allows +0.03), top-1 +0.05 points; Paris and the needle right.
  A prototype on ggml-cpu's dot products did not pay: ggml-cpu's Q2_0 dot
  product has no SIMD form (661 against 72 us a matrix). The coder decoding
  on the A770 at the same time loses ~1 %.
- **0.7.10's LFRU policy** stays opt-in and off on the unit: measured after
  that tag on six other prompts it decodes -2.1 %.

## 0.7.10 — 2026-10-15

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0055. Three
llama.cpp patches, all for Flash-Next; the dense agent and the coder have
no tensors of the types 0053/0054 touch and 0055 is Flash-Next's expert
cache. Every number is `measured-here` on the B60 with the Flash-Next unit's
0.7.9 flags, one binary with the patch's switch off in the other arm, except
the kernel times (test-backend-ops perf, MUL_MAT_ID with 512 experts and top
10) and the series line (the installed 0.7.9 package against the head); the
details are in `contrib/llama.cpp/README.md` (0053-0055) and
`docs/campaigns/flash-next-llama-engine.md` (on the `qfndev` branch).

- **Patch 0053: the low-bit expert decode by multiplies, the same values.**
  Flash-Next's expert matvecs are bound by integer issue. The IQ2_S / IQ3_S
  sign bits spread to four bytes by one multiply
  (`((b & 0xF) * 0x00204081) & 0x01010101`), Q2_0's four 2-bit fields by
  two; both identities hold for every byte (checked exhaustively). IQ2_S
  at three tokens 70.9 -> 63.6 us; decode +0.9 %, the same texts.
- **Patch 0054: the same decode in the prompt GEMM's copy.** The 20k
  needle's prefill 664 -> 665-666 t/s (+0.2 %).
- **Patch 0055: Infernix's LFRU expert-cache policy, opt-in.**
  `LLAMA_EXPERT_CACHE_POLICY=lfru` scores an expert uses / (now - last + 1),
  protects the round's experts and admits a miss only over a lower-scoring
  victim, up to `LLAMA_EXPERT_CACHE_LFRU_BUDGET` (4) a layer at each adapt;
  `LLAMA_EXPERT_CACHE_LFRU_EXACT=1` is the reference's clock and candidates.
  Decode +1.6 % over Strata's adapt rule on the means (40.4 against 39.8 t/s;
  per answer +0.6 / +3.2 / +1.1 %; the exact form +1.4 %), 0.6-1.8
  points more experts served from the card, the same texts, on Strata's
  request and the two gate answers. Measured after the tag (2026-10-15,
  `measured-here`, B60, the unit's flags): on six prompts outside that set
  (a Python function, a German explanation, a history summary, a Bash
  script, a story, public-key cryptography; the 0.7.10 package, fresh
  processes, two an arm) LFRU decodes 32.6 against Strata's 33.3 t/s (-2.1
  %, per prompt -6.5 to +1.2 %), 85.2 against 85.7 % of the experts on the
  card: the gain is the gate set's, not general. Strata's rule stays the
  default.
- **The series against 0.7.9:** Flash-Next with 0001-0055 and the policy
  decodes 39.4 / 40.2 / 42.5 t/s against the 0.7.9 package's 38.5-39.0 /
  38.4-38.8 / 41.4-41.7 (+2.7 %) on Strata's request and two 300-token
  answers, the same texts, the needle right. One head process's first answer
  ran at 25.5 t/s with the same hit rate (all of it in verify, nothing in the
  kernel log): not explained, not counted.

## 0.7.9 — 2026-10-14

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0052. Four
llama.cpp patches and one arcint flag. Every number is `measured-here` on
the named card, the units' flags (0052 and the Strata comparison: 3 drafts
with the stop at 0.5 on Strata's long request), one binary with the patch's
switch off in the other arm; the details are in `contrib/llama.cpp/README.md` (0049-0052)
and `docs/campaigns/flash-next-llama-engine.md` (on the `qfndev` branch).

- **Patch 0049: fewer decode kernels, the same bits.** llama.cpp CUDA's
  rms_norm+scale, ssm_conv+silu and sigmoid+mul fusions in the OpenCL
  backend, and Flash-Next's rollback snapshots without a cont. Flash-Next's
  verify graph 12.35-12.41 -> 11.67 ms; decode +0.5-1.1 % (Flash-Next),
  +0.3-0.5 % (the dense agent), +0.8-1.2 % (the coder). An always-zero
  operand keeps the fused norm's two roundings: regrouped, it had passed
  the KL bar and cut the coder's draft acceptance.
- **Patch 0050: the delta net's rollback snapshots in the cache.** The
  Intel gated-delta-net kernels write the speculative rollback snapshots
  straight into the recurrent cache, as vllm-xpu-kernels' delta stage
  updates its state in place; the copy after the op is gone. Decode: the
  dense agent 37.3 / 39.9 / 37.7 -> 39.2-39.3 / 42.0 / 39.6 t/s (+5.1-5.3 %),
  the coder +1.8-2.0 %, Flash-Next +1.2-1.9 %. Every md5 equal.
- **Patch 0051: the delta net's gating in its kernel.** The gate
  (softplus(alpha + dt) x A) and beta (sigmoid) computed inside the Intel
  kernels from the raw projections; four launches a layer gone. The coder
  +0.9-1.2 %, the agent +0.3 %, Flash-Next neutral; every md5 equal. The
  raw inputs are kept alive as extra sources of the op: without that, the
  first build read memory the allocator had reused and still answered
  right.
- **Patch 0052 and `--llama-reserve-cells N`: compute buffers to a
  budget.** The scheduler reserved Flash-Next's buffers for a 2,048-token
  prompt chunk at a full 131,072-cell cache (3,048 + 770 MiB for the whole
  session). The QSA indexer's ReLU now runs in place (~1 GiB, the same
  bits), and with `--llama-reserve-cells N` the reservation covers N cells
  while deeper prompt chunks are cut to fit. At 131,072 tokens, N = 20,480
  and 13,400 MiB of expert slots: decode 34.8 / 38.0 -> 38.4 / 43.0 t/s on
  Strata's request with 3 drafts and the stop at 0.5, the 20k needle's prefill unchanged (657 -> 662 t/s), a
  72k prompt 128.7 -> 173.0 s, peak VRAM 23.82 -> 23.35 GiB; the same text.
- **Flash-Next against Strata** (the charter's B3): on Strata's own request
  and card a round costs the same at Strata's draft setting, 2 drafts with
  the stop (63.1 against 63.4 ms); with 3 drafts and Strata's stop at 0.5
  (`--llama-mtp 3 --llama-mtp-min-p 0.5`) arcint decodes 37.9 t/s against
  Strata's 37.8 on the warm run (the first run 35.1 against 37.2), and 43.0
  with 0052.

## 0.7.8 — 2026-10-14

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0048. Three
llama.cpp patches; no change to arcint's own sources. Every number is
`measured-here` on the named card; the details are in
`contrib/llama.cpp/README.md` (0046-0048),
`docs/campaigns/flash-next-llama-engine.md` and
`docs/campaigns/dense-prefill-attention.md` (both on the `qfndev` branch).

- **Patch 0047: a graph's inputs without a wait each.** With one GPU the
  scheduler synchronized the backend and wrote each user input blocking
  (positions, masks, ids). The scheduler now waits once a split, and the
  OpenCL backend copies writes of up to 4 MiB into non-weight buffers to a
  USM host ring and enqueues them without a wait.
  `GGML_SCHED_INPUT_SYNC_EACH=1` and `GGML_OPENCL_STAGE_INPUTS=0` restore
  the old behaviour.
  - The coder (A770, behind the chipset's PCIe 3.0 x4 link): input copies
    ~2.0 -> 0.13-0.25 ms a graph, decode 42.9-43.0 / 39.9 / 36.9-37.0 ->
    49.3-49.4 / 45.9-46.0 / 42.6 t/s on three answers (+14-15 %).
  - Flash-Next (B60): a verify's inputs 926-949 -> 582-593 us, a draft's
    395-404 -> 134-141; decode 31.6 / 36.8 / 35.3 -> 32.0 / 37.3 / 35.7-35.8.
  - The dense agent (B60): decode +0.8-1.3 %.
  - The same text in every arm; with the ring's bytes left stale (the red
    case) Flash-Next answers "!!!!!!!!".
- **Patch 0046: an expert cache's tables in one write.** Every layer's
  residency tables are rows of one tensor, uploaded in one call per adapt
  step, after Strata's one residency table (`code`). Flash-Next decode
  +0.1-0.6 % an answer, the same text; a table check at load and at the
  first adapt.
- **Patch 0048: the A770's prompt attention with f16 V.** V is staged a key
  pair a work-item, and P's operand needs no shuffles: the kernel 20-28 %
  faster, the coder's model with f16 KV +11 % at a 41k prompt, KL and the
  acceptance task alike. Quantized V keeps the old staging, so the deployed
  coder (q8_0:q4_0) is unchanged by it.

## 0.7.7 — 2026-10-14

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0045. Two
llama.cpp patches; no change to arcint's own sources. Every number is
`measured-here` on the B60 (the A770 check excepted); the details are in
`contrib/llama.cpp/README.md` (0044, 0045), `docs/campaigns/flash-next-llama-engine.md` and
`docs/campaigns/dense-prefill-attention.md` (stage 5; both on the `qfndev`
branch).

- **Patch 0044: Flash-Next's prompts below 256 tokens.** The bank stream
  (`GGML_OPENCL_BANK_STREAM=1`, as the Flash-Next unit runs) costs ~1.84 s
  a graph at Flash-Next's sizes up to ~1,000 tokens, whatever its tokens.
  It now runs from 256 tokens a ubatch (`GGML_OPENCL_BANK_STREAM_MIN_TOK=N`
  overrides; 0 streams every GEMM ubatch as before); below that a MoE GEMM
  gathers its routed bank experts into the card-side mirror.
  - Prefill (the unit's flags): 77 tokens 1.84 -> 1.11 s, 173 tokens 1.83
    -> 1.54 s; 269 tokens and up, the 20k needle and decode unchanged.
  - The same tokens: the gather fills the mirror in the bank's layout and
    the GEMM reads the same bytes (`code`); the answers and the draft
    acceptance identical.
- **Patch 0045: the dense agent's prompt attention.** The B60 runs 20 of
  the attention kernel's 256-row work-groups at a time, so the agent's
  512-token ubatch (48 work-groups) ran three waves, the last 40 % full.
  A call's keys are now split across work-groups when a wave would run part
  empty, with llama.cpp CUDA's rule (`parallel_blocks`, `code`), and a
  merge kernel combines the partial states. `GGML_OPENCL_FA_DPAS2_SPLIT=N`
  caps the splits (1 turns them off).
  - Prefill (the agent's flags, 245,760 ctx, q8_0:q4_0): 54,895 tokens
    668.0 -> 690.6 t/s, 138,028 tokens 461.6 -> 490.1, 228,120 tokens
    342.9 -> 370.1 (+7.9 %).
  - Answers: the capital and both needles right; the acceptance task 10/10
    three times (a different program: the merge reorders the softmax sums).
  - KL (16 x 512 at 512 rows a call): 0.005652 / 97.475 % against
    0.005950 / 97.304 % without splits. VRAM peak +20 MiB (24,291 MiB).
  - The A770 does not use this kernel; its test-backend-ops results are
    unchanged.

## 0.7.6 — 2026-10-13

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0043. One
llama.cpp patch; no change to arcint's own sources. Every number is
`measured-here` on the B60; the details are in `contrib/llama.cpp/README.md`
(0043) and `docs/campaigns/flash-next-llama-engine.md` (stage 8, on the
`qfndev` branch).

- **Patch 0043: Flash-Next's short prompts.** A prefill ubatch on the
  GEMM path with the bank stream (`GGML_OPENCL_BANK_STREAM=1`, as the
  Flash-Next unit runs) copies every bank tensor whole over the link,
  whatever its tokens: a 24-token follow-up prompt took ~1.9 s to prefill.
  An expert cache's tensors now take the GEMM from 64 tokens
  (`GGML_OPENCL_KQ_MM_ID_CACHE_MIN_TOK=N` overrides, not below the 16;
  every other MoE tensor keeps 16).
  - Prefill (the unit's flags: 131,072 ctx, q8_0 KV, 11,300 MiB of slots,
    MTP 2, the bank stream): 24 tokens 1.86-1.87 -> 0.64-0.65 s, 28 tokens
    1.82-1.83 -> 0.57 s; 64 tokens and up unchanged (694 tokens 1.93 s, the
    20k needle 29.7 s either way; a 166-token cell at 1.51 s in the
    README's table is the stream's learning graph, gathered, not a gain).
    Prompts of 64 tokens and up still stream the whole bank, ~1.8 s a graph
    up to ~1,000 tokens; gathering would win below ~250 tokens by at most
    ~0.3 s (priced in the README, not built).
  - The prompt's tokens take the matvec's arithmetic (decode's), so the
    text after a short prompt can differ: KL against the CPU reference 16 x
    512 with 32-token ubatches 0.294000 / 87.181 % against the GEMM's
    0.293562 / 87.279 % (+0.0004 nats, -0.10 points), answers right.
  - The dense agent and the coder have no expert cache and do not take
    this branch (`code`).

## 0.7.5 — 2026-10-13

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0042. One
change to arcint's own sources and two llama.cpp patches. Every number is
`measured-here` on the B60; the details are in `contrib/llama.cpp/README.md`
and `docs/campaigns/flash-next-llama-engine.md` (stage 8, on the `qfndev`
branch).

- **Flash-Next's n-gram table is read lazily** (arcint, the libllama
  engine).
  - llama.cpp resolves its AUTO lazy mode to OFF for a device without mmap
    support, the OpenCL device among them. The 27 GiB per-layer n-gram
    table was then an ordinary mapped weight: each row a synchronous page
    fault with readahead around it, 2.0-7.7 ms of CPU work before every
    verify while the GPU waited.
  - `--llama-cpu-moe` (the memory-mapped load) now requests lazy mode ON:
    `MADV_RANDOM` and each graph's rows prefetched together. It applies only
    to tensors an arch marks for lazy reading (qwen4exp, gemma4). The dense
    agent and the coder do not take that path (`code`: the flag is set only
    under `--llama-cpu-moe`, and their archs mark no tensor lazy).
  - The CPU split takes 0.3-0.6 ms; decode +3.7 % on three 300-token
    answers (30.5-31.8 / 33.8-35.7 / 32.6-34.0 -> 32.2-32.3 / 36.2 /
    34.4-34.5 t/s); the shard is no longer `MAP_POPULATE`d, so loading
    takes ~40 s less (137 / 126 -> 92 / 86 s to listening).
- **Patch 0042:** the expert cache's swaps run on their own queue
  (Strata's adapt stream). A victim is copied out of its slot into a spare
  bank entry (4 a layer, `LLAMA_EXPERT_CACHE_SPARES=N` sets it; ~263 MB more
  pinned host memory at Flash-Next's sizes, by size) and served from
  there; the newcomer is copied into the freed slot and served from it once
  the copy has landed. The copies go out right after a graph, so they run
  while it computes instead of holding up the next verify's inputs on the
  copy engine. The verify's input wait 2.6-6.0 -> 0.94 ms; decode +2.4 %
  (32.3 / 36.2 / 34.5 -> 33.1 / 36.9-37.0 / 35.3 t/s), at ~1 point fewer
  experts on the card (newcomers land two verifies later).
  `LLAMA_EXPERT_CACHE_NB=0` restores the exchange.
- **Patch 0041:** the B60's prompt attention (0038) reads Q two 16-dim
  chunks at a time, each DPAS chain in its old order: bit-identical, the
  kernel 30.46 -> 28.41 ms at 65,536 keys (f16) and 56.55 -> 53.78 ms
  (q8_0:q4_0). The dense agent's acceptance answer is the same file. No
  runtime switch (`-DFA2_Q1` at build time keeps the old reads).
- **Together, Flash-Next** (IQ2_XS, the unit's flags: 131,072 ctx, q8_0 KV,
  11,300 MiB of slots, MTP 2, the bank stream): decode 30.5-35.7 -> 33.1-37.0
  t/s on the three answers (two A/Bs chained: the package against the lazy
  table, then 0042 on and off; the shared arms agree), the 20k needle
  prefill 661-663 -> 672-674 t/s; the packaged 0.7.5 pre-tag build 33.1 /
  37.0 / 35.4 and 673.1;
  answers right, the draft acceptance counts identical (the same tokens).

## 0.7.4 — 2026-10-13

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0040. No
change to arcint's own sources: the release is five llama.cpp patches, four
for prompt attention (0037-0040) and one gather (0036). Every number is
`measured-here`; the details are in `contrib/llama.cpp/README.md`.

- **Patch 0036:** OpenCL GET_ROWS takes q8_0 sources.
  - Flash-Next with `--llama-kv q8_0` gathered its QSA indexer keys on the
    CPU in every graph.
  - On the B60 (IQ2_XS, 131,072 ctx, MTP 2, the bank stream, 11,300 MiB of
    expert slots), decode went 13.3 -> 30.9-31.0 t/s. That is f16 KV's
    speed, which needs 1,800 MiB less for slots.
- **Patch 0037:** a quantized prompt's K/V go to f16 in blocks of 16,384
  keys on Xe2 (llama.cpp CUDA's conversion, blocked to fit), instead of
  every work-group dequantizing them again.
- **Patch 0038:** `flash_attn_dpas2.cl`, the B60's prompt attention.
  - What it is: vLLM's head-256 shape; K/V read straight into registers by
    2D block reads, with no local memory; a mask pre-pass by 8 x 32 blocks.
    Blocks with nothing visible are skipped, and all-zero blocks skip the
    mask reads.
  - With 0037, the dense agent's prefill with q8_0:q4_0 KV:
    - 425.9 -> 641.2 t/s at 58k tokens (n_ctx 131,072);
    - 249.0 -> 451.6 at 133k (n_ctx 245,760);
    - 324.2 at 232k, against 0.7.3's record of 157.2 at 237k (a different
      prompt).
  - Needles, the acceptance task (10/10) and KL unchanged.
- **Patch 0039:** the A770's prompt attention keeps Q out of local memory.
  - A work-group now takes 16 sub-groups instead of 8: the old layout left
    one 8-thread work-group per core.
  - The coder (q8_0:q4_0, n_ctx 98,304, MTP 4, the A770 pinned at
    2000 MHz): 476.6 -> 685.5 t/s at 44k tokens, 410.1 -> 616.2 at 57k.
    Needles and KL unchanged.
- **Patch 0040:** the A770's dequantization by word operations, ~1 %.
- **Switches** (each defaults to on):
  - `0` restores 0.7.3's kernels for `GGML_OPENCL_FA_DPAS_F16KV`,
    `GGML_OPENCL_FA_DPAS2` and `GGML_OPENCL_FA_SG8_QG`;
  - `GGML_OPENCL_FA_DPAS2_MCLS=0` runs 0038's kernel without the mask
    classes.
- **The acceptance task on the coder** scores 9/10 with this release and
  with 0.7.3 alike, the identical answer. It was 9/10 at 0.6.0 as well.

## 0.7.3 — 2026-10-11

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0035. No
change to arcint's own sources: the release is the six llama.cpp patches.
Every number is `measured-here`; the details are in
`contrib/llama.cpp/README.md`.

- **Patch 0030:** IQ2_XS on the card (matvec, MUL_MAT_ID, the grouped paths
  and the XMX GEMM), so the expert cache takes it. Flash-Next's GSQ-RCO
  IQ3_XXS quant carries IQ2_XS gate/up experts in 10 of its 48 layers; they
  ran on the CPU before. Its KL as served is 0.2180 nats, within the error
  bars of the CPU's (0.2211).
- **Patch 0031:** the opt-in grouped MUL_MAT_ID matvec
  (`GGML_OPENCL_KQ_IDG=1`) no longer aborts for the low-bit types, and it
  zero-fills the pairs another branch serves (KL 6.38 -> 0.2175 on that
  path). The default path is unchanged.
- **Patch 0032 (opt-in, `GGML_OPENCL_BANK_STREAM=1`):** prefill copies the
  expert cache's bank tensors whole, on a second in-order queue, into a ring
  of VRAM slots ahead of the GEMMs that read them (`_RING`, default 4). The
  ring costs ~750 MiB of VRAM at Flash-Next's sizes, so it stays opt-in.
- **Patch 0033:** the B60's MUL_MAT_ID tile is 4,4,2,4 (was 2,2,1,1); the
  A770's is unchanged. With 0032, Flash-Next IQ2_XS's 20,045-token needle
  prefills at 640-645 t/s on the B60 (9,500 MiB of slots, 131,072 context),
  against 408 in 0.7.2; decode equal, nothing evicted, KL unchanged
  (0.294050). The coder's prefill on the B60 is unchanged.
- **Patch 0034:** the IQ and low-bit kernels do their per-byte weight
  arithmetic on 32-bit words; IGC had split the `char4` arithmetic into
  per-byte moves. B60 kernels 22-39 % faster, Flash-Next decode ~5 % at
  13,000 MiB of slots (31.7-33.5 against 30.7-31.9 t/s), the coder equal.
  Bit-exact.
- **Patch 0035:** the IQ4 codebook as four pre-shifted tables in local
  memory, on both cards (the A770's register selects and the B60's
  constant-memory lookups before). Dense IQ4_XS kernels 22-43 % faster on
  the B60, 21-27 % on the A770 at one column (one three-column case 5 %
  slower); the coder (A770) 41.0-42.1 -> 42.0-43.0 t/s; Flash-Next's kernel
  time per token -3 %, its wall decode inside the run-to-run spread.
  Bit-identical outputs.

## 0.7.2 — 2026-10-09

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0029.

- **Lanes in one decode.** With `--llama-mtp`, two busy lanes no longer take
  turns: a step combiner takes each lane's step, and the lane that arrives
  first drafts for every waiting lane in one MTP draft loop and verifies
  them in one target `llama_decode`, as llama.cpp's server batches its
  slots. Accept and rollback stay per lane; a failed shared decode is
  retried lane by lane. Without MTP the lanes take turns as before.
  - **Measured** (`measured-here`, the dense agent, Qwen3.8-27B Q4_K_M, MTP
    5, the B60): 21.6 + 21.7 t/s with both lanes busy, against 15.9 + 15.8
    taking turns (+37 %); a lane alone 31.7-31.8 t/s, unchanged; the
    capital, the 20k needle and the acceptance task as on one lane (8/10
    greedy; 10, 10, 10 sampled).
  - **KL** of the mixed path against the Q8 reference equals one
    sequence's (0.004099).
  - **Release review** (an outside model): a lane that misses a round's
    deadline (a client stalling the stream) is no longer waited for until
    it posts again. With the subagent's emit slowed by 50 ms a token, the
    agent lane decodes 24.2 t/s against 21.7 before. The lane-by-lane retry
    of a failed shared step was suspected of decoding twice; an injected
    failure showed llama.cpp refusing positions the target already holds,
    so the retry stays.
- **Patch 0028:** Intel OpenCL flash attention with 9-64 query rows runs in
  blocks of 8 on 0016's verify kernel instead of the prefill kernel (a
  shared verify's 12 rows took 4.3 ms a call there).
  `GGML_OPENCL_FA_ROW_BLOCKS=0` turns it off. It also speeds up a short
  follow-up over a deep context: 17-25 new tokens over 122k prefill in
  0.65-0.88 s, against 1.35-1.59 s.
- **Patch 0029:** in a ubatch that mixes sequences, each sequence's
  contiguous run of rows attends over its own KV window (0026), one flash
  attention per run, instead of the whole pool's view. A graph is reused
  only for the same runs. The slot search starts each window at its last
  used cell (release review): without it a lane's cells spread to twice
  its tokens over a long answer (3,070 for 1,525), and both lanes' 1,500
  tokens took 53.4 s against 43.6.

## 0.7.1 — 2026-10-08

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0027.

- **Patch 0027** fixes the known defect of 0.6.0 and 0.7.0.
  - **The cause:** 0022's flat-columns path multiplies a 3D / 4D activation
    through a stack copy whose address repeats on every call, and the Intel
    K-quant activation cache keys on that address. In a llama.cpp batch whose
    ubatches mix sequences, layer N+1's recurrent output projection reused
    layer N's converted activation.
  - **Measured** (`measured-here`, B60, the dense Qwen3.8-27B, four sequences
    a batch): KL 0.2438 / top-1 81.96 % before; 0.004099 / 97.745 % after,
    equal to one sequence.
  - **Not affected** (`measured-here`, with and without the patch): arcint's
    served path decodes one sequence per call.
    - The dense agent with MTP 5: the same text, the same draft acceptance
      and the same acceptance-task code (10/10 at 32k).
    - Flash-Next: the capital, the 20k needle and a 300-token answer
      byte-identical.
  - **The Adreno build:** its broadcast loop takes the same kind of stack
    temporary and is covered too.
- **A patch's KL check** now has a four-sequence arm
  (`contrib/llama.cpp/README.md`).

## 0.7.0 — 2026-10-08

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0026.

An agent and a subagent on one set of weights, and one model across two
different Arc cards.

- **Named lanes** (`--served-model-name A,B --lane-ctx CA,CB`): one process
  serves lanes of different context, picked by the request's `model` field
  (an empty name goes to the first lane, an unknown one gets a 404; DESIGN
  §4.2 amended). Each lane has its own cap, slot pool and 503; `/v1/models`
  lists each at its `n_ctx`. The lanes share one KV pool, in which patch
  0026 gives each lane its own window of cells, so a lane attends over its
  own cells only.
- **Two cards** (`--device GPU.0,GPU.1 --llama-layer-split K`,
  `--llama-expert-cache A,B`, `--llama-mtp-card N`; patches 0023, 0024):
  llama.cpp's layer split across an Arc Pro B60 and an Arc A770, which
  Intel's runtime lists as two OpenCL platforms. Each card has its own
  context, kernels, KV and expert cache.
- **Patch 0025:** a row-parallel copy for the MTP snapshot write. With two
  sequences configured and one busy it had taken a generic kernel, one
  work-group a row.
- **Patch 0026:** KV cell windows (`llama_memory_seq_windows`), set by
  arcint for named lanes on the target and the MTP draft context.
  Flash-Next's indexed memory refuses them and keeps the whole-pool views.

Measured (`measured-here`, 2026-10-08; B60; the dense Qwen3.8-27B Q4_K_M,
q8_0 KV, MTP 5):
- **One lane busy, two configured:** 10.9 t/s before 0025, 40.9 after,
  against 41.0 with one lane configured.
- **The subagent lane** (32,768) with the agent lane (131,072) holding about
  20k, 64k or 118k tokens: 32.1 / 32.0 / 32.0 t/s on a 300-token answer,
  the same text as the agent lane alone. Before 0025 and 0026: 7.7 / 7.3 /
  6.5. Both lanes at once share the card: 15.9 + 15.8 t/s.
- **Answers:** the capital and the 20k needle are right on both lanes. The
  acceptance task on the agent lane scores 8/10 greedy, as the one-lane
  unit does; sampled, 10, 8, 10.
- **KL** against the Q8 reference: four sequences decoded one at a time in
  a shared pool, with windows and without, equal one sequence's (0.004099,
  top-1 97.745 %).
- **Depth on one lane:** 36.6 / 32.3 / 19.3 t/s at 4k / 29k / 130k prompt
  tokens with MTP, 18.4 / 15.1 / 9.7 without; prefill 252-272 t/s at 130k.
- **Two cards:** Flash-Next at 131,072 tokens, split at layer 36 with the
  draft on the B60, decodes 21.7 t/s against 19.8 on the B60 alone.

**Known defect, open:** with patch 0022 (since 0.6.0), a llama.cpp batch
whose ubatches mix sequences (`llama-server -np N` or `llama-perplexity`
built from these patches) gives wrong logits on the B60: KL 0.2438 against
0.0041 for one sequence. Pin + 0001-0021 is right. arcint decodes one
sequence per call and is not affected; the bisection is in
`docs/campaigns/lanes-agent-subagent.md` (on the `qfndev` branch).

## 0.6.0 — 2026-10-07

**Runtime:** `marfrit-openvino +p25` remains the floor; the libllama engine
builds llama.cpp `bed0a85` with `contrib/llama.cpp/patches` 0001-0022.

Qwen3.8-Flash-Next on the libllama engine (`docs/llama-engine.md`,
"Flash-Next"). It serves on the B60 from ISTA-DASLab's IQ2_XS GGUF, with
every expert computed on the card and the checkpoint's MTP layer drafting.
0.6 opens the line of 2-bit expert builds.

- **The expert cache** (`--llama-expert-cache MIB`, `--llama-expert-profile`,
  patch 0021): hot experts in VRAM slots filled from Strata's decode profile
  and swapped as decode's usage moves; the rest in a USM bank in host memory,
  read by pointer over the link in a decode step.
- **MTP from a separate MTP-only GGUF** (`--llama-mtp-gguf`), built by
  `tools/flash_next_mtp_gguf.sh` from the checkpoint's 31 `mtp.*` tensors;
  `--llama-mtp-min-p` stops drafting below a probability (Strata's
  `--spec-min-p`).
- **Patch 0022**, Intel kernels for the low-bit IQ types and Q2_0 (planes
  per slice), F16/BF16 products on XMX, the hyper-connection and router
  fusions, and the QSA indexer's ops on the card (without them a verify
  graph ran 48 CPU islands).

Measured on the B60 (`measured-here`, the release tree, 2026-10-07): the
20,045-token needle prefills at 422 t/s, the 500-token long answer decodes
at 33.0-34.8 t/s with MTP 2 (72-74 % of drafts accepted); the capital, the
needle and the long answer right. Strata's own engine reaches 37.2-37.8 /
620 t/s on the same card. The KL of IQ2_XS against a reference is owed
(the existing CPU reference is the UD-Q3_K_XL file).

The residents gain from 0022's general kernels (the release tree against
the installed 0.5.12, one window, `measured-here`): the agent (dense 27B,
B60, MTP 5) 35.5 -> 38.3 t/s with an identical long answer; the coder
(A770, MTP 4) 40.5 -> 43.3 t/s, the acceptance task 9/10 in both (the same
case, LF-only input, over its instruction budget), and the
answer-level bar met: mean KL 0.0236 against 0.0234 nats, the same top-1
95.50 against 95.43 % (64 chunks against the Q8 reference, A770).

Opt-in switches measured and left off: `GGML_OPENCL_KQ_ONE_TERM=1` (the
activation as one int8 term: Flash-Next +2 %, the coder -6 %),
`GGML_OPENCL_FUSE_HC_MIX`, `GGML_OPENCL_MOE_PREFETCH`,
`GGML_OPENCL_KQ_GROUPED`; measurement timers `LLAMA_DECODE_TIMING`,
`GGML_SCHED_TIMING`.

## 0.5.12 — 2026-10-05

**Runtime:** `marfrit-openvino +p25` remains the floor.

Context checkpoints on the libllama engine (`--llama-checkpoints N`,
`--llama-checkpoint-step T`, defaults 32 and 8192; `docs/llama-engine.md`).
A hybrid model's recurrent state cannot be cut back, so a request sharing
only part of a lane's tokens used to re-prefill from 0. Two common cases:
a follow-up after a thinking turn (the template drops the reply's think
block) and an edited message. Lanes now keep checkpoints where llama.cpp's
server takes them: at the last user message, and 4 and 4 + n_ubatch tokens
before the prompt's end. Only hybrid and recurrent models take them.

Measured on a 24.3k-token conversation, thinking on, T=0 (`measured-here`):
- **Dense 27B, B60, MTP:** a follow-up prefills in 0.61 s instead of
  38.75 s, an edited question in 0.48 s instead of 38.73 s. Taking the
  checkpoints costs about 2 % on the first turn.
- **Coder, A770, the production flags:** 34.06 -> 0.54 s and 34.06 ->
  0.48 s.
- **Memory:** a checkpoint is 149.6 MiB on the dense 27B, 62.8 MiB on the
  coder, in host RAM; at most 32 a lane.
- **Quality:** the answers were right in every arm. Against a full re-prefill
  with the same batch layout, the thinking and answer text were
  byte-identical. A mutant that restored the wrong state diverged.

The coder service now runs this engine with a searched GGUF (98,304 tokens
on the A770, acceptance 10/10; `docs/llama-engine.md`).

## 0.5.11 — 2026-10-05

**Runtime:** `marfrit-openvino +p25` remains the floor.

The libllama engine on the Arc A770 (`contrib/llama.cpp` patch 0020,
`docs/campaigns/kernel-autotune-ga.md`). The A770's prompt attention and
K-quant GEMM were rewritten by two LLM mutation agents over a day, every
candidate measured on the served case. Every change sits under
`#if SG == 8`: the B60's kernels compile byte-identical.

Measured on the A770 with the coder (Q4_K_M) and q8_0 KV (`measured-here`):
- **Prompt attention:** pp512 after 16k 496 -> 692 t/s (+39.5 %), after 4k
  1,116 -> 1,347 (+20.7 %). The GEMM adds +3-4 %.
- **Served at a 15k-token prompt:** prefill 762 -> 1,008 t/s. The OpenVINO
  path reached 1,025 t/s the same day.
- **Decode:** each draft-verify cycle costs the same as before. On the one
  answer measured, decode was 41.5 -> 39.5 t/s, from lower draft
  acceptance.
- **Quality:** the acceptance task scores 10/10 on both arms. KL is within
  0.00007 nats.

## 0.5.10 — 2026-10-05

**Runtime:** `marfrit-openvino +p25` remains the floor.

The libllama engine's attention on the Arc Pro B60 (`contrib/llama.cpp`,
patches 0018 and 0019; `docs/campaigns/kernel-autotune-ga.md`). Measured on
the B60 with the dense 27B Q4_K_M and q8_0 KV (`measured-here`):

- **0018, decode / MTP verify, from a structural search:** the two sides
  of an 8-row tile split Q K^T and exchange S through local memory. The
  kernel's own split size is 512 keys.
- **0019, both kernels as two LLM mutation agents rewrote them overnight:**
  - the prompt kernel keeps Q in registers and shares one local buffer
    between K and V (96 KB -> 16 KB a work-group);
  - the verify kernel stages quantized K and V 64 values a work-item.
- **Gains, each pair measured in one run** (32k deep, llama-bench):
  - prompt chunk pp512: 297 -> 429 t/s. 0018 leaves it unchanged, so this
    is 0019's gain;
  - 6 rows, 0.5.9 -> 0018: 52.6 -> 64.2 t/s;
  - 6 rows, 0018 -> 0019: 64.2 -> 71.2 t/s;
  - 8 rows: 62.1 -> 78.5 -> 87.3 t/s.
- **Served, 0018 -> 0019:** a 62.6k-token prompt prefills at 287 -> 408
  t/s, and the answer decodes at 18.7 -> 21.6 t/s.
- **Quality:** KL is within 0.00014 nats of the previous kernels'. The
  acceptance task gives the same score on both arms of each A/B (8/10 at T=0
  in the 0019 window).
- On the A770 nothing changes: its sub-group-8 prompt kernel builds
  byte-identical binaries, and it does not build the GQA kernel.

## 0.5.9 — 2026-10-04

**Runtime:** `marfrit-openvino +p25` remains the floor.

- **min-p sampling** (operator, for role play): request field `min_p`, flag
  `--min-p`, reported on `/props`. It follows llama.cpp: keep p >= min_p ·
  p_max on the logits before temperature, after top-p. DESIGN §3.6
  amended.
- **Think blocks of the Mistral Small 24B family:** `<thinking>` (Cydonia
  24B) and `[THINK]` (Magistral tunes) go to `reasoning_content` like
  `<think>`, each closed only by its own closer. The Qwens keep `<think>`
  alone.
- **Sampler fix:** with top-k 0 (off), top-p was normalised over the
  2,048-token probe instead of the vocabulary. It cut earlier than asked,
  and the full-sort fallback never fired. A fallback also stayed on for the
  rest of the request. Both are fixed. The services' defaults (top-k 20)
  never took that path.
- The writer unit serves bartowski's imatrix Q4_K_M of Cydonia 24B v4.3.
  Against the model's own Q8_0, KL is 0.016918 against the static quant's
  0.020316 (q8_0 KV), top-1 equal (`measured-here`, B60).

## 0.5.8 — 2026-10-04

**Runtime:** `marfrit-openvino +p25` remains the floor.

**Mistral Small 3.2 24B on the libllama engine** (operator, 2026-10-04: for
creative writing; tool calls and speculation out of scope).
- The engine admits the `llama` architecture at that model's geometry only:
  40 layers × 5120, 32 query heads on 8, head size 128, vocabulary 131,072.
  Cydonia 24B v4.3, a finetune of it, is the served artifact. Others of
  that family load too; their `[THINK]` blocks are not split and their tool
  calls are not parsed. A prompt whose template wrote no BOS gets one when
  the vocabulary asks for it.
- `contrib/llama.cpp` 0017 builds the XMX prompt-attention kernel (0008)
  and the verify kernel (0016) at head size 128 as well. All 40 layers
  attend, so prompt attention dominates long prompts.

Measured (`measured-here`, B60, Cydonia 24B v4.3 Q4_K_M):
- llama-bench prefill:
  - 1,099 -> 1,407 t/s at 512 tokens;
  - 472 -> 1,225 at 4,096;
  - 168 -> 451 at 16k depth (q8_0 KV);
- decode 25.2 t/s, unchanged;
- served at `--n-ctx 98304` with q8_0 KV: an 89,265-token prompt in 404 s
  (221 t/s), then decode at 8.4 t/s at that depth;
- KL against the model's own Q8_0 on the CPU: 0.019742 before, 0.019850
  with 0017, 0.020316 with q8_0 KV (top-1 94.76, 94.83, 94.85 %);
- FLASH_ATTN_EXT 2,805 of 2,806 on the B60 and 2,804 of 2,806 on the
  A770, with 48 cases added at that geometry;
- a red case (BK=24 in both kernels) fails every case those kernels serve
  at that geometry.

## 0.5.7 — 2026-10-04

**Runtime:** `marfrit-openvino +p25` remains the floor.

**Verify attention in one pass per KV head on the B60** (`contrib/llama.cpp`
0016; campaign `docs/campaigns/gqa-small-t-decode.md`, after NInfer's small-T
kernel). Calls of 4-8 query rows (MTP verifies) go to a kernel that takes a
KV head's query heads and rows together, on the XMX units. Calls of 1-3 rows
stay on 0015's split kernel. The A770 is unchanged. Measured on the B60
(`measured-here`), dense 27B:
- one attention layer at 131k keys, 6 rows: 10.3 -> 4.83 ms (f16);
- served with the agent's flags (131,072 tokens, q8_0, MTP 5) at 62,597
  tokens of depth: decode 11.0 -> 15.6 t/s, identical draft statistics,
  prefill and shallow decode unchanged;
- KL through the kernel (q8_0, 6-token ubatches) 0.003593 -> 0.003589;
- the acceptance task 10/10 greedy, sampled mean 7.6 over 10.

Still open: a 6-row call costs 2.5x a 1-row call at 131k (the campaign's
bar is 2x). Code-level genetic search over the kernel's structure is the
next lever (`docs/campaigns/kernel-autotune-ga.md`).

## 0.5.6 — 2026-10-04

**Runtime:** `marfrit-openvino +p25` remains the floor.

**Quantized KV on the libllama engine (`--llama-kv K[:V]`).** `q8_0`,
`q8_0:q4_0` for the attention cache, on Intel attention kernels of
arcint's own (`contrib/llama.cpp` 0015): prompt attention on the XMX units
and the K-split decode both read the blocks directly.
- Upstream, a q8_0 cache on these cards decodes on the basic per-row
  kernel. On the dense 27B (B60, `measured-here`) that is 4.65 t/s at 16k
  depth; with 0015 it is 17.1 (f16: 17.95).
- The MTP draft context takes the same types.
- Pairs without a kernel are refused: they would dequantize all of K and V
  to f32 on every call.

What it buys (`measured-here`): the dense 27B serves 131,072 tokens with MTP
on the B60 with an 8:8 cache:
- peak VRAM 23.06 of 25.7 GB;
- a 128,133-token prompt in 772 s, then decode at 7.5 t/s at that depth;
- the acceptance task 10/10 in the probe's one greedy run. The deployed
  unit scores 8/10 greedy. Sampled (30 runs, 65,536 tokens) q8_0 averages
  7.4 against f16's 8.13, within the noise (`docs/llama-engine.md`).

KL against the CPU reference:
- 8:8 is unchanged within the noise: 0.003966 against f16's 0.004034;
- 8:4 is within the answer-level bar;
- 4:4 drops top-1 by 1.2 points (dense) and 1.05 (coder), and arcint
  refuses it.

8:8 costs 4 % of prefill at 4k, 8 % at 16k, and 4-5 % of decode.

**The agent service moves to the libllama engine** (operator, 2026-10-04):
the dense 27B at 131,072 tokens, MTP and an 8:8 cache. Its prefill is
slower than the OpenVINO service's (896 against 1,141 t/s at 4k), and its
MTP decode about twice as fast.

The coder stays on OpenVINO. Two IQ3_XXS-mixed coder GGUFs fit 98,304 tokens
with MTP on the A770 and pass the acceptance task, but miss the top-1 bar
by 3.2 and 2.6 points (`docs/llama-engine.md`).

## 0.5.5 — 2026-10-04

**Runtime:** `marfrit-openvino +p25` remains the floor; nothing 0.5.5 does by
default needs more. Plugin patches 0076 (`+p26`) and 0077 (`+p27`) serve the
Flash-Next tier's opt-in switches `MOE_CPU_TIER_ADAPTIVE` and
`MOE_DOORBELL`, which need a `+p27` runtime built from
`contrib/packaging/marfrit-openvino/`.

**A second engine: libllama (`--engine llama --gguf FILE`).** arcint serves
a GGUF through llama.cpp, pinned at `bed0a85`, with ggml's OpenCL backend
and Intel kernels of its own, carried as `contrib/llama.cpp/patches`
0001-0014:
- K-quant matvec and XMX GEMMs;
- the IQ types, the gated delta-net and the MoE GEMMs;
- decode and prompt attention;
- the few-token verify;
- a 2D-block GEMM on the B60 with packed decode and int8 DPAS;
- tiles found by a genetic search (`tools/kq_tune`).

It drafts with the GGUF's own MTP head (`--llama-mtp N`), optionally from a
vocabulary subset (`--llama-mtp-vocab`). Served (`measured-here`, the
acceptance task 10/10 at temperature 0 on both):

| | decode, MTP | prefill, 4,096 tokens (llama-bench) |
|---|---|---|
| coder, A770 | 79.3 t/s | 1,431 t/s |
| dense 27B, B60 | 52.6 t/s | 935 t/s |

The OpenVINO services: coder 43.9 / 1,379 t/s, agent 24.6 / 1,141 t/s, on
their own int4 IRs.

Context, with f16 KV (`--n-ctx`, default 32,768):
- the dense model serves 122,880 tokens on the B60 without paging;
- the coder's 14.9 GiB of weights on the A770 leave it ~16k before VRAM
  pages.

The libllama engine has no shared prefix cache yet. **The services stay on
OpenVINO** (operator, 2026-10-04; README "Two engines"). The .deb carries
both engines.
`docs/llama-engine.md`, `docs/campaigns/llama-engine-kernel-gap.md`,
`docs/campaigns/mtp-cycle-wall.md`, `docs/campaigns/kernel-autotune-ga.md`.

The build order after 0.5.4 (operator's architect, 2026-10-01) and its
first two items, landed in this release:
- the adaptive expert cache with its miss split and the pinned bank;
- the doorbell hand-off.

Multi-draft MTP for Flash-Next (ROMA) and prefill on the GPU are still
open.

- **Tier hand-off doorbell (plugin patch 0077, runtime `+p27`): gate
  passed.** `MOE_DOORBELL=1`: the decode MoE layers route on the device
  through a residency table, publish the CPU tier's work to host memory and
  wait for its rows with a GPU-side poll, while the tier's host half runs on
  a coordinator thread; the enqueueing thread submits the whole decode step
  ahead (Strata's doorbell, FreeToken's flag handshake). Dense `d48q8`, B60,
  on top of patch 0076, 20,085-token needle: needle decode 10.7 -> 12.7 t/s,
  500-token decode 14.0 -> 16.0, prefill 63.5 -> 60.8 (inside the spread of
  the day's arms, 60.8-67.0), needle right, window-0 KL 0.409 vs 0.412 nats
  over three arms each. On this card a kernel sees a host-written flag only
  through an L1/L3-uncached LSC load with an acquire fence in the poll loop.

- **Adaptive expert cache (plugin patch 0076, runtime `+p26`): gate passed.**
  Strata's mechanisms for an expert set larger than RAM, built from its
  source (`docs/campaigns/expert-hot-set-lru.md`):
  - the GPU's pinned expert slots follow the conversation: decayed usage
    counts, up to 96 swaps every 12 decode tokens, none planned while swaps
    are in flight (`MOE_CPU_TIER_ADAPTIVE=1`);
  - non-blocking admission: a background reader prepares the newcomer, the
    victim serves until the bytes are ready, then one copy is enqueued on the
    in-order compute queue with no wait;
  - the RAM exchange: the newcomer's host-bank slot is re-keyed to the
    demoted expert, so the bank keeps holding what the card does not;
  - a fixed host bank (`MOE_CPU_BANK_FIXED=1`): a miss reads the mapping
    through the page cache and takes no bank slot;
  - the router lookahead (`MOE_CPU_TIER_LOOKAHEAD=<routers>`, written by
    `tools/export_router_lookahead.py` from the GGUF): layer L+1's router on
    layer L's MoE input warms the predicted experts' pages.

  Served gate (dense `d48q8`, B60, ratio 75 + census128, 15.4e9 device pool,
  30 GiB bank, 20,085-token needle, fresh process per arm): static prefill
  64.0 / needle decode 7.5 / 500-token decode 10.8 t/s; all of the above
  65.5 / **10.3** / **12.4** t/s; needle right in both; window-0 KL 0.577 vs
  0.386, argmax 73.2 vs 81.5 % (the adaptive arm is the better one by 0.19
  nats and 8.3 points, so the bar is met; the gap is not the card's floor:
  the arms split the experts differently between u4 card slots and the
  IQ3_XXS/IQ4_NL tier, which moves KL). Also opt-in and not part of the served configuration:
  `MOE_CPU_BANK_PINNED=1` (the bank as USM-host chunks; O_DIRECT reads go
  through a bounce buffer, since they cannot target the driver's mapping) and
  `MOE_CPU_TIER_SPIN_US` (the tier pool spins before sleeping; within the
  spread at 2k).

- **Tier hot loop, part A (zero-copy tier I/O + hot pool): gate FAILED, not
  adopted.** Patch 0075 compiled clean (tier suites 27 passed / 3 skips) and the
  served A/B on dense `d48q8` (B60, 20,085 tokens) read base 62.8 / 6.4 t/s,
  zero-copy 63.7 / 6.5, spin 66.8 / 6.4, both 64.5 / 6.2 -- the decode bar
  (> 6.5 t/s) is not cleared, so the patch is not added to the packaging series.
  Prefill improves with the spin (+6.4 %), but the gate is decode-first.

- **Tier hot loop, part A: zero-copy took effect, decode did not move; 0075
  dropped.** One 16-vs-80 pair per arm (dense `d48q8`, B60) shows the
  staging-ring HtoD copies fall from **304.2 to 11.5 per decode token**
  (-292.7), while DtoH 98, MtoH 48, MtoD 12 and DtoM 48 are unchanged; decode
  stays flat (5.8 vs 5.2 in the pair; 6.4 vs 6.5 in the gate A/B). The copy
  idle was therefore the host waiting on the tier, not the copies. Bank misses
  are **4.17 per decode token** (1.35 % of the 308 tier experts) and
  **9.55 MiB/token** read from disk. Under the per-phase gate adopted on
  2026-10-01 (`CLAUDE.md`) the spin's +6.4 % prefill with decode unchanged
  qualifies; it is to be re-landed on its own (DESIGN §8.8).

- **Adaptive expert cache with the miss split: design and gate pinned, build
  not started** (operator amendment 2026-10-01, house rules `b0447b8`;
  design restated by the operator's architect the same day, following
  Strata alone). Per-layer slot budgets fixed at start, slots sized in bytes
  per layer, budgets from one global decode-built usage profile; swaps
  batched within each layer from decayed counts (usage >= 2.0, gain > 1.5,
  the top 96 by gain across layers, decay 0.7 per adapt call), every 12
  decode tokens until Flash-Next MTP lands; evict at once, admit when the
  copy lands, never wait. Miss split: a share of each layer's misses read by
  the GPU directly from the pinned bank (not cached), the rest on the CPU
  tier, concurrently; the share is Strata's link probe for i-quant packs,
  `min(0.55, max(0.05, 0.55 x link_GBps / 26))`, about **0.29** at the B60's
  13.9 GB/s pinned link. Pinned 30 GiB USM-host bank (40 GiB TTM cap).
  Replaces `MOE_CPU_TIER_PARTITION=lru`; keeps the slot pool (0005-0007,
  0070); lands as plugin patch 0076. Gate is the answer-level bar (KL +0.03
  nats, argmax -1 point, answers right). Campaign
  `docs/campaigns/expert-hot-set-lru.md`, which now also owns the miss split
  (`hybrid-expert-fetch` merged into it).

## 0.5.4 — 2026-10-01

The 0.5.1-0.5.4 acceptance is closed against the readable rows: BERLIN-001
(`docs/window-051.md`), VENICE-001 (`docs/window-052.md`), LISBON
(`docs/window-053.md`) and LYON-001 (`docs/window-054.md`). Rows that cannot
be read on the B60 (BERLIN's original bar, a dense-`d48q8` Paris cell, LISBON's
cold start with nothing prebound, LYON's above-2,051 KLD) are marked owed with
their reasons. Runtime dependency: `marfrit-openvino` `+p25`, patches 0003-0074
on the pinned nightly `71640275`. The four dots ship together in this release;
0.5.5 ROMA is next.

- **The GGUF feed read BF16 tensors as their raw bytes** (`q4e.gguf_feed`,
  since its first commit): gguf-py hands BF16 over as uint8 at twice the row
  width, and the feed cast the bytes to f32. In Flash-Next's GGUF that hits
  exactly the 24 sparse-attention indexer projections. The fix goes through
  `gguf.quants`, and the feed now refuses a tensor whose shape differs from
  its header's. As a consequence, the full-depth f32 reference captures
  (`tools/ref_forward_stream.py`) ran every indexer on garbage: their rows
  at or above position 2,051, and every whole-window figure read against
  them (the served artifact's 0.37 / 0.18 / 0.83, llama.cpp's 0.34 / 0.065 /
  0.80, the "0.45 above the boundary" of 0.5.0.1), are void as quoted until
  a re-capture. The rows below 2,051 stand (`docs/campaigns/qsa.md`).
- **QSA cells: the indexer's norm gammas were applied twice** (the test
  fixture read the GGUF's folded (1 + w) and the pin adds the 1 again). The
  fixture now reads them through the feed and asserts the convention; steps
  1–2 re-measured, parity unchanged up to exact ties.

- **QSA served: the model's own selection reaches PagedAttention** (plugin
  patch 0073, qsa step 3 T2+T3+T3b). `PagedAttentionExtension` gains an optional
  LAST input, 28, a `[T_new, past + T_new]` u8 visibility mask; absent keeps
  the node at 28 inputs, so every existing artifact and arch hash is
  untouched. `SDPAToPagedAttention` wires an indexer mask tagged `rt_info
  arcint = "qsa_selection"` into it -- and drops any other (causal) mask
  exactly as before -- and the GPU plugin's opt kernels read it (single, GQA
  single, multi-token), setting a dropped key's score to
  `SOFTMAX_ACCUMULATOR_VAL_MIN`. A route gate keeps the below-2,051 invariant
  by construction: the exporter writes the boundary `block_topk * ratio +
  ratio - 1` (2051) on the mask, the pass copies it to the node, and at or
  below it the impl keeps today's route (micro included, the mask a no-op), so
  the 29-input graph is byte-identical to the dense 28-input one; above it,
  micro is taken away and a QSA prefill is routed through MIXED. Measured: the
  GPU unit suite's QSA cells report 8 passed / 2 skipped on both cards (the
  below-boundary pruned-mask case is not valid and is skipped; the above
  cases pass), the causal-equal control is byte-identical on every
  below-boundary param, and the whole `*paged_attention*` filter has no
  failures on either card. T7 adds a decode-only chunk-uniform skip: a chunk of
  `SUBGROUP_SIZE` keys with no selected key skips both its key reads/dot
  products and its value reads, so a long-context decode reads the selected
  keys instead of every past key (the predicate is `sub_group_any`, so lanes
  never diverge around the collectives; prefill/MIXED stay masked dense).
  Measured 8 passed / 2 skipped on both cards and 276/276 in the PA filter;
  staged plugin sha256 prefix `ffc34950d4658cf3`. Needs a `marfrit-openvino`
  `+p24` for release.
- **QSA prefill cost, profiled by kernel: not the attention route and not a
  device TopK.** One 2,048-token chunk at past 20,000 (the engine's own
  per-node capture, warm-up plus a dumped second pass, pseudo-random tokens so
  the MoE routes like a real chunk), both artifacts, same config, `--mtp off`.
  The QSA capture totals 790.60 ms of node time against the dense 882.40 ms;
  attention (`paged_attention::opt__f16`, 12 nodes) is 253.02 ms against
  302.41 ms; and no TopK row appears in the QSA capture at all, while the dense
  one executes its 48 MoE-router TopKs as `arg_max_min_axis__f16` (14.85 ms).
  The QSA device graph is therefore not the source of the 3.6x served-prefill
  wall gap, and the indexer's selection is not on the device path in this
  capture (the decode-step per-node dump lists zero TopK lines; the only topk
  kernel compiled is the MoE router's). A micro-mixed route cannot carry the
  selection (`code`: the micro stages ignore input 28), so today's OCL route
  above the boundary stands. `d48q8qsa` stays non-default; dense stays the
  artifact to serve, and the remaining candidate is the indexer's host-side
  term, not a kernel. The full record is in `docs/campaigns/qsa.md`.
- **QSA served: the selection never reaches the attention -- a correctness
  bug.** The exporter tags the indexer mask with custom rt_info
  (`arcint = "qsa_selection"`, `qsa_boundary`), but OpenVINO's serializer
  writes only a fixed set of rt_info keys, so `ov.save_model` drops them: the
  artifact XML has zero occurrences of either, and a serialize -> read-back
  round-trip of a node carrying them returns an empty rt_info. At load the
  pass therefore sees an untagged causal mask and drops it, and the served
  `PagedAttentionExtension` keeps 10 inputs (no `qsa_selection`), with zero
  TopK in the compiled graph. `d48q8qsa` has been serving dense attention, so
  the T6 "the selection pruned" conclusion is void. The prefill gap is not
  per-shape compilation either: the profiled 2,048-token chunk at past 20,000
  runs 188.46 s then 185.13 s (first-shape 3.33 s) against dense's 78.42 and
  75.78 s (2.65 s), and the plugin reports 143 source kernel builds with no
  cache hits. `perf` is unavailable (not installed, host
  `perf_event_paranoid=4`), and the stripped Release plugin resolves gdb's hot
  frames to `??`; the measured signature is a single-threaded host workload
  (1835 CPU-s over a 1898.8 s wall, 19.4 GiB read) against dense's 12.5 busy
  cores (6464.9 CPU-s over 516.9 s, 6.0 GiB). No fix was written: the marker
  must reach the runtime first.
- **QSA served: the marker now reaches the runtime, and a silent drop is
  refused.** The exporter writes `qsa = {boundary, mask_nodes}` into MODEL
  rt_info (which the IR serializes) in addition to the node tags; `load_paged`
  re-applies the node tags by friendly name before SDPAToPagedAttention, then
  counts the 29-input PagedAttention nodes and refuses to load when that is
  not the declared `n_qsa_layer`. The red-first cell
  `test_qsa_marker_survives_serialization_and_wires_the_29_input` fails on the
  pre-fix exporter (no model rt_info) and passes after. T6's "the selection
  pruned" and T7's timing row are void -- the pair differed beyond `--qsa`
  (tree and expert format) and the QSA arm was dense -- so the artifacts are
  re-exported from one tree/flags and re-measured.

- **QSA decode: a compressed block-key indexer cache, not yet servable.**
  The indexer pools, norms and ropes each completed ratio-token block ONCE
  into a fixed `[8192, dh]` state row, plus the <= 3 raw tail keys and a token
  counter; rows past the valid count score -inf and every Range is
  constant-bound. The CPU cell is bit-identical to the recompute path over
  [2048, 40] + [1]x12 and the named mutants red it; T4 charges `dh*4/ratio`
  per token with the tail/counter/capacity fixed. But the re-exported native
  `d48q8qsa` does NOT load on the GPU plugin -- `[GPU] Count is called for
  dynamic shape` at executor bring-up, while the standalone indexer runs on
  GPU.0 and the recompute artifact serves -- so the registry keeps the
  recompute artifact and the gate is not met.

- **QSA cache loads and serves; the 20k no-loss gate is missed.** The load
  failure was a rank-1 `position_ids` problem: after SDPAToPagedAttention
  rewrites `position_ids` to `[-1]`, the indexer's `Squeeze(pid,[0])` +
  `Unsqueeze(...,1)` is out of range, so shape inference failed at executor
  bring-up. `Reshape(pid,[-1,1])` fixes it (named on GPU.0: the rank-1
  squeeze+unsqueeze toy fails, the reshape toy runs), and the re-exported
  native `d48q8qsa` (`b21359a42c2c8633`) loads. Measured at 20,085 tokens on
  the B60: dense 65.6 t/s prefill / 5.9 t/s decode; QSA 51.6 t/s prefill
  (1.27x) / 5.1 t/s decode. The cache lifted QSA decode from 1.7 to 5.1 t/s
  (3x), but it is below dense and prefill misses the 1.2x bound. Dense stays
  the artifact served.

- **QSA step 3 closed.** Served and correct at 20,085 tokens; decode 0.87x
  dense (5.1 vs 5.9 t/s), prefill 1.27x (qsa-pair-007, B60). Non-default;
  `n_ctx <= 32,768` until the block cap is raised or bucketed. Reopen on T8's
  quality above 2,051, or if attention becomes a larger share of decode after
  the CPU-tier work; the >=64k measurement is deferred.

- **The tier's reference bar: llama.cpp's AVX2 CPU experts are ~2.6x faster.**
  A microbenchmark of `ggml_mul_mat_id` at Flash-Next's decode shapes
  (IQ3_XXS gate/up, IQ4_NL down; hidden 2560, width 640, 512 experts, 8 used,
  one token) reads ~444 us per layer at 8 threads, against the tier's recorded
  1.14 ms per layer all in RAM. ggml is >= 1.5x faster, so the next build is
  the tier hot loop (ggml's `vec_dot` for those types first, then threading
  and pinning). Pinning to physical cores buys < 6 % at this shape.

- **QSA runtime: option A accepts the indexer state and refuses what it cannot
  honour** (campaign qsa step 3 T4; arcint-side, no plugin patch). The loader
  reads the indexer's raw-key geometry off the served graph (6 KiB/token at
  Flash-Next's 12 x 128 f32) and charges it to the fit ledger next to the KV
  term. A QSA artifact refuses, loudly, before any compile: `--parallel` > 1,
  a prefix cache (its blob does not carry the indexer Variable), and paged
  speculation (a rejected draft appends raw keys the rollback does not trim).
  A paged lane now resets the graph state at `past == 0`, which is what clears
  the new Variable; `/props` reports `qsa` and `n_qsa_layer`.

- **QSA artifacts: the depth-4 and full-depth d48q8 `--qsa` exports** (campaign
  qsa step 3 T5). `qwen38-flash-next-d4qsa-ov` (one QSA layer) and
  `qwen38-flash-next-d48q8qsa-ov` (12 QSA layers, on the NVMe for the card
  window) are registered in the allowlist and the model registry; the registry
  ladder reads 27 ids. Their Paris-cell boots are owed to the T6 window.

- **CPU tier: AVX2 row decode and a row-per-lane single-job dot** (plugin
  patch 0068, DESIGN §7.0.2cx): the same f32 bits, by two bitwise cells. On
  the dev host's CPU (a standalone build with the plugin's flags) a
  Flash-Next expert's single job, a decode step, drops from 15.3 to 0.97 ms.
  Served, the Flash-Next `d48n` hybrid on the A770 decodes 1.8–2.2x faster
  (0.5–0.6 -> 0.9–1.3 t/s) with byte-identical greedy text (four arms,
  alternating runtimes); the host still reads heavily from disk. Needs a
  `marfrit-openvino` `+p21` for release.

- **Native IQ3_XXS gate/up and IQ4_NL/IQ4_XS down decode whole blocks** (plugin
  patch 0069). On the A770, a Flash-Next-geometry block with its weights in
  device memory runs its decode kernels at 280.9 -> 79.0 us (gate/up) and
  74.3 -> 34.3 us (down) per call, and its grouped prefill kernels at 3.1x and
  1.6x. The bytes change inside the CPU-oracle band (a new summation order).
  The served Flash-Next decode is unchanged (2.1 / 2.0 t/s at ratio 75): its
  resident slots sit in host memory and are read at the card's link rate.
  Needs a `marfrit-openvino` `+p22` for release.

- **Per-expert dispatch keeps its resident slots in device memory under a
  budget** (plugin patch 0070, `ARCINT_MOE_DEVICE_POOL_BYTES`). Before, that
  route's slot pool sat in host memory whatever the budget. On the A770 with
  Flash-Next at ratio 92 it moves decode 297.9 -> 291.7 ms per forward (GPU hit
  rate 12 %). Needs a `marfrit-openvino` `+p22` for release.

- **CPU tier: a decode step's experts are spread over the pool** (plugin
  patch 0071): each missed expert runs as gate/up row chunks and then down
  column chunks instead of one task, the same bytes (four bitwise cells). On
  the A770 with Flash-Next `d48s2` at ratio 75 + tier + dispatch, 257 greedy
  tokens decode in 83.6 s against 87.8 / 88.2 s with the 0070 plugin (tier
  time per layer call 3.4 -> 2.9 ms), with byte-identical text.
  `MOE_CPU_TIER_SPLIT=0` keeps one task per expert. Needs a `marfrit-openvino`
  `+p22` for release.

- **CPU tier: expert bytes from a host RAM bank filled at load** (plugin
  patch 0072, `MOE_CPU_BANK_BYTES`, `MOE_CPU_BANK_SEED`,
  `MOE_CPU_BANK_FILL_PER_LAYER`): the host tier's experts are read once at
  load, sequentially with O_DIRECT, into anonymous memory, and misses are read
  whole instead of page-faulting on the workers. On the B60 with Flash-Next
  `d48s2` (ratio 78 + tier + dispatch), the first 257-token answer of a fresh
  process decodes in 38.2–39.7 s against 48.6 s from the page cache, with
  byte-identical text; loading takes ~21 s longer. Off unless the budget is
  set. Needs a `marfrit-openvino` `+p23` for release.

- **Flash-Next exports carry the dense projections in the checkpoint's form**
  (`tools/export_serving_artifact.py --dense-q8`, with `--dense-u8` now open
  to the qwen4_exp family): Q8_0 projections as i8 group-32 and the Q6_K head
  as u8 group-16, instead of f32 constants served as f16. The full-depth
  `qwen3.8-flash-next-d48q8` is admitted: lm `.bin` 72.2 -> 60.7 GiB, device
  weights on the B60 19.2 -> 15.8 GiB, dense GEMM device time 23.7 -> 17.2 ms
  per decode token. On the same configuration the first answer decodes in
  36.6 s against d48s2's 38.2–39.7 s; with the freed VRAM holding 128
  resident experts per layer instead of 112, 35.8 s. The text differs from
  d48s2's. The quality A/B row is closed device-free (a CPU logits A/B is
  bit-identical; red on a 1.001 scale mutant); the served KL/argmax row is
  blocked on the f32 reference re-capture.

- **Tier hot loop: the native expert dot in the quantised domain.** Patch 0074
  replaces the tier's f16->f32 row decode + f32 dot for IQ3_XXS / IQ4_NL /
  IQ4_XS / Q8_0 with ggml's approach -- a per-stage int8 activation (one scale
  per 32 values) dotted against the packed weight via `maddubs`/`madd`.
  Measured at the served shape (8 experts x one job, H=2560 I=640, pool of 7):
  **651 us per layer call**, 1.21x llama.cpp's `mul_mat_id` (~540 us), inside
  the 1.3x microbench bar; the old path was ~1.4 ms. Numerics are tolerance-
  bound now, not bitwise; `MOE_CPU_TIER_Q8_DOT=0` restores the old routing.

- **The 0074 served gate fails on prefill.** On the dense arm at 20,085 tokens
  (B60, bank 30 GiB), decode improves 10 % (6.0 -> 6.6 t/s) but prefill
  regresses 28 % (68.4 -> 49.5 t/s); 8 pinned threads are a wash. The per-row
  quantised dot is ported, ggml's batched prefill path is not. 0074 is not
  adopted; the served default stays the pre-0074 routing.

- **Flash-Next decode decomposition (CLIntercept).** Baseline dense arm at
  20,085 tokens on the B60: device busy is 26 % of wall (74 % idle), dominated
  by the GPU expert GEMMs; host `clWaitForEvents` is 36 s and there are 5.8 M
  `HtoD` expert-weight copies (326 per decode token). Decision: take the CPU
  tier off the critical path (overlap host experts with GPU work, join late).

- **0074 adopted, shape-routed.** The quantised-domain dot is now the decode
  kernel only (tier calls of <= 8 jobs); prefill-shaped calls keep the old f32
  path. Dense arm at 20,085 tokens on the B60: prefill 63.1 t/s (base 64.2),
  decode 6.5 t/s (base 5.9) -- prefill back to base, decode +10 %. Served
  runtime prefix ov-0074, plugin 55c432880f2d5ed0.

- **KL replay harness fixed.** The gate must replay the capture's own window
  through the served arm (`ARCINT_LOGITS_DUMP` + `--no-logits-slice`, then
  `tools/kld_served.py --replay`), not reuse the leg's request dump. With that,
  window 0 below-2,051 mean KL is 0.3003 (base) vs 0.3186 (shape-routed 0074) on
  the B60; the floor was not measured this leg.

- **Decode-only decomposition and its decision.** Short-prompt 512-token
  decode delta (314 tokens) on the shape-routed 0074: per token wall 136 ms,
  device busy ~73 ms, idle ~46 %, 308 HtoD + 48 DtoM calls (KB-sized, ~4 MB),
  761 launches, 362 syncs. The dense qwen3.8-27b control is ~87 % device-bound,
  so the idle is MoE-specific. Decision: decode overlap (tier off the critical
  path, join late).

- **Idle split on the shape-routed 0074 (decode).** Chrome trace, 18 s decode
  phase: 50.2 % idle. Tier writeback wait 47.2 ms/token plus tier readback/
  staging roundtrips 31.3 ms/token dominate; the post-sync gap is 1.3 ms/token
  (~1 %). Shared-expert device time is ~132 us/layer (6.3 ms/token overlap
  ceiling). Tier/miss split: 308 CPU-tier experts vs 170 GPU hits per token
  (36 % hit rate). Decision: tier wait dominates -- no async restructuring;
  work the tier time and residency.

## 0.5.0.1 — 2026-09-27

Requires `marfrit-openvino 2026.4.0~dev20260821+p20` (patches 0003–0067).
The floor rises from 0.5.0's `+p15`: the native per-expert route needs
patches 0044–0067.

### Scope: a served-performance release on the 0.5.0 line

No 0.5.x dot's acceptance gate is closed by this release. BERLIN-001's
rows, VENICE, LISBON's open sub-row and LYON rows 2, 3a and 3b stay as the
roadmap records them, and the dots keep their numbers. What ships is the
speed of the native MoE route and the fixes that made it measurable:

- the full-depth Qwen3.6-35B-A3B native packed u8 artifact serves
  all-resident on the 16 GiB card: prefill 12.5 -> about 960 t/s at 4096
  tokens, decode about 20 -> 28 t/s (patches 0059–0067);
- Flash-Next (the 48-layer native artifact, ratio 75 + CPU tier + dispatch)
  prefills 1.04 -> about 15 t/s (patches 0065–0066); a 32k prompt
  prefills in 36 minutes (LYON row 1);
- the served coder (fused int4) and agent (dense) routes are unchanged.

Known: the expert-offload route without the CPU tier (`--offload-ratio`
without `--moe-cpu-tier`) reads missed experts from disk unless the host
page cache holds them. On a host whose cache cannot hold the artifact, the
35B int4 decodes at about 1 t/s at ratio 50 (12.5 t/s with the bytes
cached); use `--moe-cpu-tier` (18.3 t/s) or the all-resident native route.
`ctest -L unit` now names the second real-shard case as an allowed skip.

### Changes

- **The exact reference at full depth** (`tools/ref_forward_stream.py`,
  run on a GB10): the pin's own model with every weight from the GGUF,
  the experts streamed per layer and the n-gram table gathered lazily;
  writes captures in llama.cpp's own format (`tools/kld_vs_capture.py`,
  `tools/capture_vs_capture.py` read them). Against the model's own f32
  arithmetic the native artifact is exact to 0.2% through 24 layers and
  its short-prompt logits sit at KL 0.017 nats (llama.cpp: 0.053); at long
  context the served artifact reads mean 0.37 / median 0.18 / argmax 0.83
  on the capture's window 0 where llama.cpp itself reads 0.34 / 0.065 /
  0.80. The remaining term is the artifact's own long-context floor, with
  the f16 recurrent state, the prefill chunks and the long-context f16
  attention as the candidates; the sparse-attention boundary now shows
  its dense-for-sparse price (0.28 below, 0.45 above).

### The native expert formats (campaign: sub4bit-vram-kernel)

- **The residual, named**: with the fill's three provenance defects fixed
  the depth-48 artifact answers Paris and sits at 0.73 nats KLD against the
  model's own llama.cpp logits; the residual is the u4 grouped-affine
  repack of the checkpoint's IQ3_XXS / IQ4_NL experts (0.10–0.13 relative
  RMS per tensor, `measured-here`; finer groups do not help: G16 still
  0.077). The experts are therefore carried in their own formats.
- **What the checkpoint ships** (read off all 48 layers, not assumed):
  43 layers IQ3_XXS gate/up over an IQ4_NL down; layer 2 IQ4_XS gate/up
  over a Q8_0 down; layers 4, 30, 46, 47 IQ3_XXS gate/up over a Q8_0 down.
- **Tools**: `q4e.native_blocks` re-lays the GGUF's expert blocks per
  role (IQ4_NL: u4 codes in linear order + per-32 scale; IQ4_XS: the same
  layout with the 6-bit sub-block scale folded in; IQ3_XXS: grid indices,
  7-bit sign indices, per-32 scale; Q8_0: i8 codes + scale), bit-exact
  against gguf-py on the real shards; `serving_shape._native_expert` emits
  each as Constants in the fused op's rank-4 group-32 layout decoded in
  standard ops (exact on the CPU plugin; the block scale an f16 Constant,
  exact for IQ4_NL / Q8_0, one f16 rounding ≤ 2⁻¹¹ for the two others);
  `export_serving_artifact.py --expert-format native` fills from them
  (`NativeExpertFiller`); `src/core/gguf_dequant.cpp` decodes IQ4_NL,
  IQ3_XXS and IQ4_XS rows, pinned to gguf-py on the real shards.
- **Runtime dependency: `marfrit-openvino +p19` (patches 0003–0043).**
  Patch 0043 lowers the native chains straight to `MOECompressed` with a
  `weight_format` per projection and executes every routed expert on the
  CPU tier through three row decoders; the fused kernels are never
  launched under a native format (the OpenCL decode is the next patch).
  On the card: the pass fires (the compile reached the op translation);
  the cell that runs its output is owed — the B60 wedged at its first job
  on the second attempt (a kernel oops in the xe scheduler's timeout path)
  before any of the patch's device code ran; the stock-affine control cell
  through the same harness is the first leg after the host is back.
- **Native artifacts** exported, not registered (the registry entry comes
  with the served reading): depth 4 (`qwen38-flash-next-d4n`, 9.5 GiB, for
  the cut ladder against llama.cpp's whole tensors) and depth 48
  (`qwen38-flash-next-d48n`, 77.5 GB, 144 expert bodies native, built in
  468 s against the quantising fill's 3,583 s, peak host 39.4 GiB under
  the 40 GiB fence).
- **Reviewed** before packaging: the plugin patch's first form had the
  native-format members missing from the impl's clone field list and read
  the flag before assigning it — the executing impl would have run affine
  on native bytes; fixed, with three host-only decoder cells in the
  plugin's tier tests.

- **The first native serve, and the gate's reading** (B60, ratio 99 +
  tier, KV u8, f16): the full-depth native artifact answers Paris and
  continues coherently, at 0.5–0.8 t/s on the scalar tier (every routed
  expert decoded per token pair on the CPU; the OpenCL decode is the next
  patch). KLD against the model's own llama.cpp capture, window 0: mean
  0.42 / median 0.20 nats, argmax 0.79 — the u4 artifact on the same
  window 0.54 / 0.24 / 0.73; an f16 KV cache changes nothing (0.40 /
  0.21). The remainder is measured to its mechanism, not a defect: this
  model's router is nearly flat (the top-10 hold 6–27% of the mass at
  margins of 1e-4…1e-6), and the ~1% activation difference any forward
  has against llama.cpp's Q8-activation arithmetic re-routes specific
  tokens to a different expert — exact experts with llama's own input
  match llama's routed sums at 1%, a 2% input perturbation moves them
  15–29% on exactly the tokens the artifact gets wrong. The block-level
  arithmetic (GDN, hyper-connections, the native experts) sits at that
  1% floor everywhere; the gate's 0.06-nat bar needs a reference that
  shares this model's routing noise.
- **The served per-expert path: the fault, the fix and the first reading**
  (patch 0047). The native OpenCL decode (patch 0045) compiles, but the
  served `--moe-per-expert-dispatch` path faulted on the 24 GB card before
  the HTTP server started — a host memcpy past a buffer end in
  `libc.so.6` plus a blit-engine page fault (`Faulted Address
  0x0000d556aa740000`, `-ENOENT`). The localisation is patch 0041: when
  per-expert dispatch is on it gives each routed-expert Constant a
  **1-expert placeholder**, but that buffer is the slot pool —
  `fill_weights_memory` copies each resident expert to `slot × per-expert
  bytes` and the per-expert kernels index it by `slot_index`, so the first
  slot past 0 writes out of bounds. The engine/plugin slot-count off-by-one
  (ceil 6 vs integer 5 at ratio 99) is **disproven**: at ratio 75 both give
  128 and the same fault recurs. Patch 0047 allocates the resident slot pool
  in the per-expert branch while still skipping the constant data
  (`upload_bytes = 0`, `skip_evict`, no device-pool charge). Served on the
  24 GB card (native `d48n`, ratio 75, KV u8, chunk 128):
  `per_expert_gpu_invocations=135874`, hit 14.68%, 16 greedy tokens 28.21 s
  (**0.6 t/s**), answer ` Paris. Paris is the most populous city in France` —
  the counter and the served native route the campaign owed. The 16 GiB card
  serves the same cell too (load 675 s, 0.44 t/s,
  `per_expert_gpu_invocations=135634`, hit 14.89%), so both cards are
  unblocked. The remaining
  load-time delay is the CPU tier's scalar native decode (seven
  `moe_cpu_expert` threads at ~90% CPU during the load probe), not a JIT and
  not a deadlock; it terminates. The rate win stays open (resident fraction,
  hot-set/LRU HELD).
- **The rate leg: V1 at the ratio-99 budget, 1.81x at ratio 75.** The
  VENICE speed gate (G = 1.10) is measured on the serving native route:
  at ratio 99 the census-seeded route decodes 0.556 t/s on the 16 GiB card
  against a 0.579 t/s bar (same-day host-tier comparand 0.526) and
  0.555 t/s on the 24 GB card against 0.88 — **V1 fires, the speed row
  stays EMPTY**. The residency sweep locates the win: ratio 75, census
  top-128, 0.842 t/s against the same-config host control 0.465 t/s =
  **1.81x** (`rho = 0.073 [derived]`: the card ~13x the host per resident
  expert pair). The prediction commit's `rho` was corrected in place — the
  ratio-99 shortfall is a hit-fraction limit, not a per-pair limit. **A new
  §3.4/V4 finding:** on the dispatch route the greedy answer depends on the
  resident seed (splitmix64 vs census), because the GPU per-expert kernel
  and the host tier are not bit-identical — **V4 FIRES (RED) on that
  route**; the earlier no-V4 quality PASS was measured without the dispatch
  flag and does not cover this route. The
  `--fit-ledger-dir` probe skip reproduces the same greedy answers; the
  affine per-expert path (u4 `d48g`) serves under 0047 with a non-zero
  counter (rate not comparable: cold disk). Ratio 50 is refused on the
  16 GiB card and did not return on the 24 GB card.
- **The V4 divergence, quantified (2026-09-22).** The dispatch route's
  card-vs-host arithmetic is measured on a one-layer native MoE block
  (E = 64, top-2): the **affine** per-expert kernels are bit-identical to the
  host tier (0 elements moved, `per_expert_gpu_invocations=40`), the
  **native** ones are not (12.5 / 37.5 / 75.0 % of output elements move as
  the resident fraction grows to 1 / 16 / 32 slots; max |diff| 8.3e-3…1.1e-2,
  mean |diff| 1.8e-4…1.1e-3 against a reference rms of 3.55e-3), deterministic
  across compiles and identical on both cards. The served text consequence:
  the two ratio-99 answers branch at greedy token index 3 of 64 (61 of 64
  token positions then differ), and each resident seed reproduces its own
  digest. The block decode and slot indexing are exonerated (IQ4_NL delta
  GEMV and IQ3_XXS serial dump match `native_expert` exactly; the affine
  route is bit-identical); the named suspect is the native gate_up's
  one-stage f16 cast of `up·act(gate)` and its f32 subgroup reduction against
  the host tier's staged f16 rounding — bounded, not yet confirmed. DESIGN
  §7.0.2cf. No acceptance row moves: V1 stands, the ratio-75 point stays a
  sweep point, and the native dispatch route's quality is OPEN. The
  plugin/engine 5-vs-6 slot divergence is **CLOSED as intentional**: the
  plugin's integer division (5 slots/layer at ratio 99) is the served truth
  and the engine's `ceil` (6) is a fit-side ledger ceiling only.

### The serving-shape MoE block fuses (campaign: sub4bit-vram-kernel)

- **Emitter** (`tools/q4e/serving_shape.py`): the MoE block now carries the
  three anchors the GPU plugin's tiled matcher requires and the fusing
  35B export has — the two Reshapes around the router-weight Multiply, a
  one-input Swish (the Python binding's `op.swish` adds a beta input the
  C++ matcher rejects), and an f16 dequant chain with a trailing Convert
  so the scale reaches the fused op as a direct Constant. Before this no
  Flash-Next serving-shape artifact ever compiled to a MoE primitive: the
  expert layers ran as batched FullyConnected, every expert for every
  token, at full residency, and the whole offload series was inert.
- **Measured** (B60, depth-12 artifact, KV u8, f16): 0 → 12
  `moe_3gemm_fused_compressed`; device residency 17.73 → 3.00 GiB at
  `--offload-ratio 99 --moe-cpu-tier`; served decode 18.3 → 80.5 t/s at
  full residency; 26.6 t/s warm at ratio 99 with the tier on the A770.
  The tier's first forward page-faults on the B60 (a card/driver-side
  fault, 30-second reproducer with the 35B); it serves on the A770.
- **Tools**: `tools/moe_tiled_rewrite.py` makes a pre-fix artifact
  conformant in memory or on disk; `tools/check_tiled_pattern.py` checks
  argument counts; the boot driver gained `--rewrite-tiled-moe` and
  `--census` (the runtime graph's primitive types, the loud check for a
  fusion that silently did not happen); the CPU plugin runs the same
  tiled pass and serves as a device-free oracle in the suite.
- **Registry**: `qwen3.8-flash-next-d12r`, the fused-MoE rewrite of the
  depth-12 rung (a measurement artifact); the 48-layer artifact of the same
  day (`d48f`) was withdrawn before release — its fill was wrong (below)
  and `qwen3.8-flash-next-d48g` took its slot.
- **Runtime dependency: `marfrit-openvino +p18` (patches 0003–0042).**
  Patch 0042 fixes patch 0037's page fault on the Arc Pro B60: the hybrid
  prefill's grouped-GEMM gather ran over every token-expert pair while
  the tables held only the resident pairs, reading through a wrapped
  offset ~8 GiB past the activation buffer. Bisected on the served binary and measured fixed
  (the 35B with the CPU tier serves on the B60 at ratio 99, 23.6 t/s decode,
  KV u8, f16 inference).
  Patch 0041 measured inert on the fused offload route at compile.
- **Full depth compiles and serves**: the 48-layer artifact in the fused
  shape compiles on the 24 GiB card at `--offload-ratio 99 --moe-cpu-tier`
  with 8.06 GiB device-resident and serves from an NVMe copy; with the
  corrected fill (`qwen3.8-flash-next-d48g`, below) it answers the Paris
  line.


### The Flash-Next fill, corrected three ways (campaign: serving-shape-logits)

- **Feed** (`tools/q4e/gguf_feed.py`): the GGUF converter's folds are undone
  at the feed — every plain-RMSNorm gamma is stored as (1 + w) and `ssm_a`
  as −exp(A_log), and the pin applies both transforms itself. Fed as stored,
  the first hyper-connection mix was 1.69× too large and the served
  full-depth logits carried no information about the model (KL 12.4 nats).
- **Emitter** (`tools/q4e/gdn.py`): the GDN output gate follows the config
  (`output_gate_type`, sigmoid for this checkpoint as llama.cpp hard-codes
  it) and the key-head pairing follows `gdn_key_head_map` (tiled: value
  head h reads key head h % 16, as llama.cpp computes this GGUF; the pin
  interleaves). Both keys are written into the exported `config.json`.
- **Instruments**: `tools/ref_forward_real.py` (the pin's modules at the
  real geometry, fed from the GGUF, tapped per block, with experiment
  flags for each finding); `boot_serving_shape.py --cut-prune` (a cut keeps
  only the ports it reaches, so a layer-0 cut binds no 26.8 GiB table).
- Measured on the dev host against llama.cpp's whole tensors (France ids,
  layer 0): the three fixes take the layer's output from corr 0.80 to
  0.9999; the depth-4 re-export agrees at every cut on the card (layer 3
  corr 0.9987). DESIGN §7.0.2bz.
- **Registry**: `qwen38-flash-next-d48g-ov` (the full-depth re-export)
  supersedes d48f. Served on one 24 GB card at `--offload-ratio 99
  --moe-cpu-tier` it answers the Paris line; its KLD against the model's own
  llama.cpp capture reads 0.73 nats (from 12.4); the residual is the u4
  repack of the IQ3_XXS / IQ4_NL experts (0.11–0.13 relative RMS per
  expert tensor), the `sub4bit-vram-kernel` campaign's premise, not the
  card, the precision, the KV cache or the route.

### Fit ledger and pre-warm lever (campaign: static-partition-cold-start)

- **Fit ledger** (`--fit-ledger-dir`): persists the plateau-probe and
  activation-fit results per (artifact, device, flags, runtime) as JSON.
  On a matching key, probes are skipped entirely (~170 s saved on tier-ON
  loads). Key includes `prefill_chunk` and `ARCINT_PREFILL_CHUNK_CAP` to
  prevent cross-configuration hits.
- **Pre-warm lever**: after `load_paged()`, when `offload_ratio_ > 0` and
  the fit ledger hit (probes skipped), runs one 128-token forward on
  lane 0 to fill pinned expert slots before the first real request.
  Gated on `ledger_hit` because probe forwards fill slots as a side effect.
  Wrapped in try/catch so a failure degrades to a cold first request
  instead of aborting the load.
- **Forced-slot guard**: `ARCINT_FIT_SLOT_BYTES` (the debug override) no
  longer writes its forced value into the fit ledger, preventing a debug
  run from poisoning subsequent production starts.
- **Log harmonization**: paged path now logs `"language model ready in N s
  (paged)"` instead of `"paged model ready"`, matching the stateful path's
  grep pattern.

### Hybrid prefill split (campaign: static-partition-prefill)

- **Plugin patch 0037**: under the static half-partition, the grouped-GEMM
  prefill path refused every MoE layer's batch (at least one non-resident
  expert per batch), falling back to the serial per-expert loop on all 40
  layers (`grouped_fallbacks=400` per process). The fix wires
  `cpu_tier_misses` into both grouped-GEMM callers; resident experts run
  through the batched grouped-GEMM, non-resident experts are dispatched to
  the host after the GEMM completes. New OTD perf counter:
  `hybrid_prefill_layers`.
- Requires `marfrit-openvino 2026.4.0~dev20260821+p16` (patches 0003–0037).

### Census-seeded expert residency (campaign: expert-hot-set-lru)

- **Plugin patch 0046**: the static partition's resident expert set can be
  seeded from a measured served-routing census instead of patch 0018's
  frequency-free `splitmix64` rank (measured at chance at every budget,
  0.92–1.10x `slots/512`). A seed file emitted by `tools/hot_set_census.py
  select --census` — one `<layer_key> <expert> <expert> ...` line per layer,
  with a mandatory `# space=layer_key` header — is read at provider
  construction via `MOE_CPU_TIER_SEED=<path>`, validated there (malformed or
  budget-mismatched seeds REFUSE the load), and applied at `bind()`. With the
  env var unset, patch 0018's behaviour is unchanged.
- **Measured quality row (A770, native d48n, `--offload-ratio 99
  --moe-cpu-tier`)**: incumbent vs census seed on the same 256-token prompt
  and greedy settings produced byte-identical greedy text (sha256
  `2169836b…336f`). Under the native artifact every routed expert runs on the
  host tier (patch 0043), so residency moves bytes, not arithmetic; the
  quality row reads PASS, no V4.
- **Finding**: the plugin's pool at ratio 99 is 5 slots/layer (integer
  division), while the fit ledger prices 6 (`ceil`); the S = 6 seed is
  therefore refused, and the served seed uses the corpus top-5.
- The speed row stays EMPTY and G UNPINNED; the resident-compute path is
  `sub4bit-vram-kernel` step 3. Requires `marfrit-openvino …+p19` (patches
  0003–0046); note `p19` is ALSO the 0003–0043 stamp (deliberately not
  renumbered — the 0046 build is identified by its seed env/parse symbols,
  as `contrib/packaging/marfrit-openvino/patches/README.md` discloses).

### The n-gram table, staged from disk (campaign: ple-disk-backend)

- **The 26.82 GiB pin is off the ledger.** The served path bound the
  Flash-Next n-gram table as 26.82 GiB of USM host memory for the life of the
  process. A single `ngram_table.0` port whose row count is BELOW the source
  tensor's is now recognised as a per-forward STAGING WINDOW:
  `bind_ngram_ports` validates it (`check_staging_geometry`) and skips the
  full copy, and `feed_ngram_ports` stages exactly the rows the forward names
  straight from the GGUF (`pread`), slot `i` = the `i`-th named row. Declared
  by the emitter via `build_serving_shape_ir(..., ngram_staging_rows=N)`, and
  exposed as `--ngram-staging-rows N` on
  `tools/export_serving_artifact.py`.
- **Measured served gate (A770, ONE binary for both arms, one fresh process
  per arm, depth 4 of 48)**: staged against a pinned TWIN exported from the
  same tree (the two `config.json` files identical, so the comparison is the
  n-gram ports and not the backbone) → answer sha256 `d7f998cd…2ea5b8f` on
  BOTH arms, byte-identical; n-gram resident 26.82 GiB with a 37.5 s copy →
  2.884 MiB staging with no copy; container VmRSS peak 19.79 → 4.93 GiB
  (Δ 14.86); physical MemAvailable min 9.89 → 32.91 GiB (Δ 23.02). A staged
  repeat reproduced the same digest.
- **Caveat**: depth 4 of 48 — the mechanism and the freed term are
  depth-independent, and the full-depth window remains open. The staging bound
  is `max_tokens × Hn` (33600 rows at the served geometry); the table still
  exists at full size on disk, which admission owns.
- **No plugin patch**: the change is arcint-side, and the runtime dependency is
  unchanged.

### The NVMe expert tier inside the served loop (campaign: nvme-direct-expert-tier)

- **Ships arrive from disk.** The static partition's pinned expert set is now
  brought onto the card straight from the NVMe expert store at load, through
  arcwell's batch surface (`AW_IOC_SUBMIT_BATCH` / `AW_IOC_BATCH_WAIT`), one
  batch per MoE layer, four batches in flight, collected and marked filled
  before the first routed call. A pinned expert not landed by the load barrier
  is a **load failure**, never a silent demotion to the host tier. Plugin patch
  `0049` supplies the transport (`moe/pinned_nvme_transport.hpp`: raw xe VRAM
  BO, dma-buf export, peer-to-peer mapping) and the OpenCL import that replaces
  each layer's host-mapped expert memories with the BO; the six scale/zp
  tensors stay on the transposing host path. There is **no fetch on the decode
  path**.
- **Why pinned at load, not a miss tier**: the routing warning horizon is zero
  layers — a layer's top-k ids become host-visible only inside that layer's own
  MoE hook — so a router-driven fetch cannot hide arcwell's 1.125 ms (arcwell's
  number, not ours). The runtime miss tier stays the host hop.
- **Measured served gate (B60, ONE window, one artifact, ratio 86, depth 4 of
  48)**: cold TTFT arcwell **92.492 s** vs host-fed **99.679 s** — the arcwell
  arm is at or below host-fed and both are ≤ the pre-pinned `X = 139.5 s`;
  prefetch depth **4 batches in flight** (one per layer); `AW_IOC_STATS` arcwell
  delta `bytes +697,958,400` exactly, `reads +852`, `segments +871`,
  `batches +4`, `via_host_bounce 0→0`, `max_inflight 220`; host-fed delta
  `bytes +0`. Decode 4.1 t/s vs 3.4 t/s — no regression. `os.wait4` child
  `ru_maxrss` **3.697 GiB** both arms (≤ 32 GiB); physical sampler minimum
  45.86 GiB, 0 watchdog trips.
- **Restart determinism**: A770 host-fed arm (the bit-readable card), two cold
  boots byte-identical (`9a7e2e77…9f`). **The arcwell arm's restart
  determinism is OWED** — `~/src/arcwell` excludes the A770, so arcwell is
  **B60-only** and no bit-readable card can run it; that arm is governed by the
  load barrier, not by cross-boot byte-identity.
- **PLE-disk attachment**: the n-gram table staged from disk (subsection
  above) is the other half of the 0.5.3 "ships arrive from disk" milestone;
  both take host memory off the ledger (the LISBON gate reads the PLE term at
  2.884 MiB staged).
- **Caveat**: depth 4 of 48 — the byte path is depth-independent, and a
  full-depth (48-layer) variant remains an operator decision, not assumed.
- Requires `marfrit-openvino 2026.4.0~dev20260821+p19` (patches 0003–0049);
  note `p19` is ALSO the 0003–0043 stamp (deliberately not renumbered — the
  0049 build is identified by its `MOE_OTD_PINNED_NVME_FILL` / `pinned NVMe
  fill` and `ArcwellTransport` symbols, as
  `contrib/packaging/marfrit-openvino/patches/README.md` discloses).

### The served `qwen3_5_moe` family (Qwen3.6-35B-A3B)

- **The native rung is admitted**: `qwen3.6-35b-a3b-native-d4` pins the
  depth-4 serving-shape artifact `qwen36-35b-a3b-d4n-ov` (3 GDN + 1
  attention layer, 256 experts, the checkpoint's own IQ2_S/IQ3_XXS expert
  bodies) by the hashes and `.bin` size read off its own manifest, not
  guessed. A measurement artifact: 36 of 40 layers are missing and nothing
  it says is the model's answer.
- **`weights_bytes` is now a contract**: `ArtifactInfo` carries the byte
  count the load charged and `validate_artifact` refuses a mismatch, the
  same as a pinned hash. Before this, the allowlist pinned the number and
  nothing read it.
- **No PLE / n-gram table is a first-class case**: `bind_ngram_ports`
  returns inertly when the config declares no table and the IR declares no
  `ngram_table.K` port (so `--ngram-gguf` is NOT needed for this family),
  and refuses by name when the config DOES declare a table the graph cannot
  carry (`ngram::check_declared_table`). `feed_ngram_ports` now feeds the
  GDN `conv_mask` independently of the table ports — the first form
  returned on an empty table plan and left `conv_mask` unwritten on exactly
  this family.
- **Built, not served**: the served binary compiles clean with OpenVINO and
  its full device-free suite is 609 cases, 0 failed; the GPU load of the
  native IQ2_S graph is the A770 window's.
- **Served on the A770** (depth-4 artifact, GPU.1): the native IQ2_S graph
  loads, compiles and serves through patch 0050. At ratio 50, 8 GiB pool,
  tier + per-expert dispatch, u8 KV: decode 14.2/14.0 t/s and extension
  prefill 28.6/28.8 t/s at 4096/16384; the existing 40-layer int4 artifact
  at the same flags reads 5.4/5.3 t/s decode (previously measured fused/tier
  reference 9.1 t/s at ratio 50, 15.0/15.5 tier-on). The depth differs, so
  the supported delta is per-layer (native IQ2_S ≈3.8x the int4 affine
  per-expert layer).
- **The fully-resident native arm was BLOCKED, and is now reachable**: patch
  0043's assert needed `OFFLOAD_RATIO in (0,100)` + `MOE_CPU_TIER`, arcint set
  the property only when the ratio was `> 0`, and the plugin disabled OTD at
  ratio 0 — a three-link dead end. Plugin patch
  `0051-native-fully-resident.patch` enables the offload provider at an
  explicit 0 for a native artifact (pool = all experts) and relaxes the assert
  to `is_offloaded()`; arcint gained `offload_ratio_set`,
  `moe_offload_active()`, and `expert_fill.format` parsing, with the two config
  guards relaxed. Red-first cell mutation-tested; `config` 74 cases, 0 failed.
- **The dense half is quantised, and the dispatch form lost its flag**:
  `tools/export_serving_artifact.py --dense-fp16` stores the graph's f32 dense
  Constants as f16 — the 40-layer lm `.bin` falls 23.43 → **18.14 GiB**
  (expert bodies byte-identical), and `config.cpp` auto-enables the tier for
  `--moe-per-expert-dispatch` at ratio 0, so the all-resident form is
  `--offload-ratio 0 --moe-per-expert-dispatch`.
- **The full-depth all-resident gate is BLOCKED on host memory**, measured
  three ways (cgroup OOM at 45.9 / 50.1 GiB at caps 44/48; sampler watchdog
  SIGKILL at cap 56), and the fit arithmetic shows packing alone is not
  enough: experts 10.35 + dense 1.84 + activations 3.40 + drafters 0.95 =
  16.79 > 15.11 GiB, so the runtime terms must shrink too. The expert packing
  is a new native `weight_format` across emitter + pattern block + matcher +
  CPU tier + OCL — scoped, OWED.
- **The all-resident native route is 4-5x faster**: on the A770 depth-4 rung,
  `--offload-ratio 0 --moe-cpu-tier --moe-per-expert-dispatch` loads in 4.4 s
  and serves at **49.9 / 56.8 t/s** decode and **155.9 t/s** extension prefill
  at 4096, against the tiered ratio-50 arm's 4.2 / 14.2 and 28.6
  (previously measured, same day), with **byte-identical digests** and
  `cpu_tier_pairs=0` — no expert touched the CPU tier.
- **The full-depth artifact is coherent**: the 40-layer native export (30 GDN
  + 10 attn, 14,499 nodes, lm .bin 21.82 GiB) serves coherent text at depths 1
  and 4096, so the depth-4 rung's degenerate text was depth-4 **truncation**,
  not an emitter defect. Its 120 expert bodies are the GGUF's own blocks
  (census 40 IQ2_S gate + 40 IQ2_S up + 37 IQ3_XXS down + 3 IQ4_XS down folded
  onto IQ4_NL), sampled byte-exact; **14.469 GiB** of experts against the
  GGUF's 10.346 GiB (**1.399x**; the manifest's `filled_bytes` overstates at
  ~1.55x because it sums the f32 split parts).
- **V4 does not fire here** (a negative against §7.0.2cf): served digests are
  byte-identical across resident shares 25/50/75/99 while the GPU per-expert
  route is exercised (up to 407,480 invocations, 2..192 resident slots).
  Whether patch 0050's IQ2_S kernel is bit-exact or the 4-layer artifact's
  greedy output is a degenerate attractor is not separated here; a
  logits-level A/B is owed.

- **The full depth serves all-resident on the 16 GiB card** (DESIGN
  §7.0.2ci, `docs/design-fit-levers.md`): the 40-layer packed artifact
  with its dense projections in u8 (`--dense-u8`,
  `qwen3.6-35b-a3b-native-d40packed-u8`) loads on the A770 at 13.11 GiB
  device-resident, admits 84,704 tokens of u8 KV per lane with the
  embeddings on the CPU, and decodes at 7.3–7.9 t/s (the 40-layer int4
  comparand: 5.4); prefill 12.5 t/s at 4096. 262144 is not reachable at u8
  KV. The "≈2.9× compile" that blocked it was unfused native decode chains
  being constant-folded on the host, not a compile cost (retracted); the
  compile now holds 0.47 GB.
- **Plugin patches 0054–0058** (`marfrit-openvino`, version stamp unchanged
  at `+p19` in the measurement builds; the package recipe applies the
  directory): the IQ2_S-packed block hands the fused op its `d` Constant
  (0054); the packed decoders read all eight 32-value sub-blocks (0055);
  per-expert dispatch no longer overwrites an IQ4_NL / Q8_0 scale with its
  aliased zero point, and the Q8_0 / IQ2_S down kernels get their slot
  strides (0056); the native pattern blocks accept `--dense-fp16`'s
  compressed value Constants (0057); the all-resident pool is filled at
  bind (0058). Dispatch-route readings on IQ4_NL layers taken before 0056
  are wrong and owed a re-measurement.
- **Per-expert dispatch, batched** (plugin patch 0059, DESIGN §7.0.2cj):
  one launch per stage for every (token, expert) pair instead of two per
  pair; the same output bytes. The full-depth 35B on the A770: prefill
  12.5 -> 143.9 t/s at 4096, decode 7.9 -> 15.2 t/s. Version stamp of the
  measurement build unchanged at `+p19` (like 0054-0058); the package recipe
  applies the directory.
- **Per-expert dispatch, grouped by expert** (plugin patch 0060, DESIGN
  §7.0.2ck): a prefill call's pairs are tiled by expert so each expert's
  weights are decoded once per tile; decode keeps the batched launch; the
  same output bytes, by measurement (block cell incl. a full and a split
  tile). Full depth on the A770: prefill 143.9 -> 222.9 t/s at
  4096, decode 15.2 -> 18.0 t/s. Stamp unchanged at `+p19`.
- **The logits slice on a serving-shape IR** (DESIGN §7.0.2cl): the paged
  load reads the LM head's token axis from its declared shape (1 for
  `[1, tokens, hidden]`), so the `qwen3_5_moe` serving shape no longer needs
  `--no-logits-slice`. With the slice, the activation fit frees the served chunk
  from 512 to 1024. **The CPU embedding table is read into host memory** at load
  (`--emb-device CPU`), no longer faulted in from the mapped file per prompt:
  +0.92 GiB host, 2.5 s at load. Full depth on the A770: prefill 222.9 -> 349.9
  t/s at 4096, max ctx 84,704 -> 112,288, the same digests.
- **Native per-expert kernels decode several rows per load** (plugin patch
  0061, DESIGN §7.0.2cm): gate and up together at 2 rows over a tile of 4
  pairs, and down at 4 rows. The tile-uniform indices stay scalar, and no native
  kernel spills. Same output bytes by measurement. Full depth on the A770:
  prefill 349.9 -> 625.7 t/s at 4096, decode 18.4 -> 19.8. Stamp unchanged at
  `+p19`. `tools/native_moe_block_ab.cpp` repeats the GPU run for timing
  (`ARCINT_BLOCK_AB_REPEAT`).
- **No speculative hidden-state readback on the all-resident pool** (plugin
  patch 0062, DESIGN §7.0.2cn): with every expert holding a slot, the MoE call
  reads only its top-k ids back. Full depth on the A770: prefill 625.7 ->
  653.7 t/s at 4096, the same digests. Stamp unchanged at `+p19`.
- **Weight-rounding emulation arm** (plugin patch 0063, a measurement
  instrument; default off, output bytes unchanged): `MOE_NATIVE_W_ROUND=f16|bf16`.
  It found that the served logits of the 35B carry a deterministic floor that
  does not scale with the perturbation: about 1e-4 per prefill row at depth
  4, up to 0.24 at depth 40 (`docs/design-native-dpas-expert-kernel.md`
  §6.2a). Stamp unchanged at `+p19`. `tools/native_kernel_harness.py` runs
  the plugin's captured decoders outside the plugin, in f32, against f64
  models of the exact and f16-rounded weights (§6.1a).
- **IQ2_S-packed gate/up on the matrix unit** (plugin patch 0064, DESIGN
  §7.0.2co): exact operands ((2s+1)·grid·sign in f16, d/8 per 256-value
  chain), on Xe-HPG; one route for every call size, with a K-split one-pair kernel for
  decode; down stays scalar. Full depth on the A770: prefill 653.7 -> 952.1
  t/s at 4096; decode means 0.9–2.8 % below 0062, inside the run-to-run spread, clock confounded. `MOE_NATIVE_GU=scalar`
  restores 0061's gate/up. Stamp unchanged at `+p19`.
- **CPU tier decodes a native expert once per call** (plugin patch 0065,
  DESIGN §7.0.2cp): stage-major over the expert's jobs, with the same bytes.
  Flash-Next (`d48n`) prefill on the A770 (ratio 75 + tier + dispatch, u8
  KV, chunk 512) 1.04 -> 3.13 t/s at 512 tokens, the same digests. A
  mislaid IQ2_S unit cell (failing as written) is fixed. Stamp unchanged at
  `+p19`.
- **CPU tier: native dots one job per AVX2 lane** (plugin patch 0066, DESIGN
  §7.0.2cq): the scalar dot's multiply-then-add per lane (no FMA, verified in
  the built plugin), so the bytes are unchanged. Flash-Next (`d48n`) prefill
  on the A770 (ratio 75 + tier + dispatch, u8 KV, chunk 512) 3.13 -> 6.4 t/s
  at 512 tokens. Stamp unchanged at `+p19`.
- **All-resident decode routes on the device** (plugin patch 0067, DESIGN
  §7.0.2cs): a kernel writes the decode pair table from the router's ids,
  so no MoE layer waits on a host readback at decode (prefill chunks and calls of 64 pairs or more keep it). The 35B full depth on the A770
  (all-resident, u8 KV) decodes 19.3 -> 28.1 t/s after 4096 tokens, with
  the same digests and the Prüfstand 10/10. `MOE_DEVICE_ROUTE=0` restores
  the host route. Stamp unchanged at `+p19`.
- **Instruments**: `tools/bigalloc.c` (large host allocations by call
  stack, peak-attributed), `tools/native_moe_match_probe.cpp` (the native
  matcher pass alone, device-free), `tools/native_moe_block_ab.cpp` (one
  block, CPU oracle against a GPU compile, for runtimes the Python binding
  refuses).
- **Emitter**: the re-laid IQ2_S chain's sub-block scales are no longer
  interleaved (the CPU-plugin decode of that chain was wrong; the fused GPU
  path was not); `emit_shared_expert` and the qwen3_5_moe attention name
  the weights `--dense-u8` must keep plain; `--dense-u8` compresses the
  constants it keeps to f16 before splicing its u8 chains (OpenVINO's
  `compress_to_fp16` skips a model that already has one), refuses a
  non-qwen35moe family, and keeps a projection whose f16 scale rounding
  would exceed 2^-9.

## 0.5.0 — 2026-09-13

Requires `marfrit-openvino 2026.4.0~dev20260821+p15` (patches 0003–0033) —
unchanged from 0.4.7. No plugin patch.

### Scope: the mechanism release (operator CR #2, 2026-09-13)

0.5.0 is the **mechanism release**. Paris — the served model's own token for
the capital of France at full depth — moved to 0.5.1 by operator change
request #2 of 2026-09-13; the acceptance commit `8a84598`'s Paris line carries
a dated amendment in `docs/window-050.md` (§4.6 and §8), nothing erased, and
its falsifiable clause travels to `docs/window-051.md`. What ships:

- the served path live on both cards through the runtime's own binding site
  (`--ngram-gguf`, `bind_ngram_ports`; the serving-shape IR as an artifact
  directory, depth 4 allowlisted);
- the thirteen paged ports fed (`SDPAToPagedAttention` over the emitted
  constructs; nothing declared by hand), `position_ids` at the port's rank,
  `qwen_sparse_attention` counted as attention;
- the dynamic-T serving class (the query block, the rope span, the state
  constructs);
- the IQ4_NL n-gram table as seven USM-host ports (26.8 GiB, ~1.9 s bind),
  decoded in-graph bit for bit from the GGUF's own bytes;
- the reviewers' riders and the PLE-ordinal oracle cell (the index rule gated
  by the GGUF's own stored constants);
- the KLD instrument for the served half, with its own run-to-run floor
  reported beside every mean and the bar tagged PROVISIONAL with its
  provenance — red at depth 4 as predicted (11.65 / 11.48 nats);
- the full-depth artifact built (76.3 GiB, 82 min) and its compile refused by
  the HOST, measured; the France line at full depth EMPTY by an explicit refusal;
- the C++ ladder at `--max-skips 0` with the shard, green — the count is
  generated on the tag tree and recorded in the tag-day checklist, never
  typed here.

Depth-4 output is mechanism, never an answer. The Paris line is 0.5.1's.

### The serving-shape IR as an artifact directory, and the served path on it (2026-09-13)

`tools/export_serving_artifact.py` writes what `load_artifact` requires from
the serving-shape IR at a chosen depth with real weights: the language model
(`compress_to_fp16=False`), a T-dynamic embedding model from `token_embd`, the
tokenizer files passed through from the qwen3.8 artifact after an id-for-id
comparison against the GGUF's own token list (0 of 248,077 disagree), the
GGUF's chat template, a `config.json` at the real geometry with the n-gram
keys and the hash-boundary eos the GGUF declares under
`qwen4exp.ple.eos_token_id` (248044 — not `tokenizer.ggml.eos_token_id`,
which is `<|im_end|>`), and a `serving-shape.json` manifest. The depth-4
artifact is allowlisted as `qwen3.8-flash-next-d4` (`qwen38-flash-next-d4-ov`),
hashes read off the dev-host directory; a measurement artifact, not the
model's answers.

Three things the served path needed that the probe had not: `--ngram-gguf FILE`
opens one shard for `per_layer_token_embd.weight` alone (`gguf_geometry`
refuses the `qwen4exp` architecture, so `--gguf` cannot), refused with
`--gguf` and when the IR declares no `ngram_table.K` port; `position_ids` is
fed at the port's own rank (the pass's flat `[-1]` on this IR, `[sections, n]`
on the mrope exports); the loader counts `qwen_sparse_attention` as a
full-attention layer type (red: `n_attn_layer 0` of 4).

For the KLD gate's served half: `/v1/completions` accepts the OpenAI token-id
prompt form (`prompt: [ids]`, one sequence, fed as given; batches stay
refused; `echo` needs text), and `ARCINT_LOGITS_DUMP=<path>` appends every
paged forward's logits (`"ARCLGT01"` + lane, past, n, rows, vocab + rows ×
vocab f32) — a measurement switch that reads back every prefill chunk, so a
rate under it is not the served rate. `tools/kld_served.py --replay` posts
the pinned llama.cpp capture's own token windows; `--compare` reconstructs the
capture's uint16 log-prob rows (transcribed from `perplexity.cpp`, pinned to
the quantisation step by a cell) and reports mean per-token KL below and at
or above row 2051. Report only. Two riders of the ba2d5de review: `--replay
--repeat 2` measures the served logits' own floor (KL between two replays
of the same windows: 2.1e-4 nats mean on the A770, one window bit-identical
and one with 41 of 1,367 argmaxes moved), and the 0.0599 bar is recorded
as **PROVISIONAL** — 1.5 × the Qwen3.6-35B-A3B UD-Q3_K_XL R0 of 0.0399 from
the 2026-08-11 campaign, another model's measurement, derived once in
`kld_harness.py` (pinned by a cell), its provenance printed beside every
reading and every verdict; the sentence that called that R0 a pass against
the bar is gone. The 0.5.1 acceptance commit re-derives the bar from this
model's own reference round-trip (frontier decision, 2026-09-13).

### Full depth: built, and refused by the host at compile (2026-09-13)

The same tool at `--layers 48` (window-050 §4.10): 1,030 dense tensors
(15.99 GiB f32), 144 u4 expert bodies (60.2 GiB), a 76.32 GiB `.bin`, 82
minutes of fill at 32.8 GiB peak host; allowlisted as `qwen3.8-flash-next`.
The served binary on the A770 loads it and spends six minutes in
`compile_model` staging every constant in USM **host** memory (`fdinfo`
`drm-resident-gtt` to 11.8 GiB, `vram0` flat at 7.6 MiB) until the physical
host runs out — `page allocation failure` from `xe_gem_create_ioctl` at 37 GiB
of shmem, then `[CL ext] Can not allocate 419430400 bytes for USM Host ...
error: -6` on one expert body. Refusal predicted before the fill (092df69);
the mechanism predicted was the card's allocator, the device named the host.
The B60 leg was not run (host-side, card-independent; the engineer's call,
recorded for the operator). The France question at full depth is not
reached; the KLD gate's measurement is not reached; both instruments are
ready. 69 GiB of constants against 46 GiB of host and 15–23 GiB of card
leaves one route: compiling fewer than 48 layers' experts at once
(HANDOFF's change request).

### The serving-shape IR carries the paged port contract (2026-09-13)

Nothing declares a paged serving port by hand: the load path runs
`ov::pass::SDPAToPagedAttention` over the IR it has just read
(`src/exec/backend_ov.cpp:2574`) and every port is that pass's output. The
serving-shape emitter (`tools/q4e/serving_shape.py`) now carries the three
constructs the pass converts, so all thirteen ports the served forward
classifies or feeds are produced from it: a KV Variable and a
`ScaledDotProductAttention` per full-attention layer, a rank-3 short-conv
Variable per GDN layer, and the GDN recurrence as the token-sequential
`v5::Loop` that `FuseGDNLoop` fuses into the op
`PagedGatedDeltaNetFusion` matches. The parity-gated `q4e.gdn` keeps its
chunked default and its unrolled conv — both serving forms reach it through
hooks, and it emits no different op when nobody passes them.

The suite records this as one table, `_PAGED_PORT_TABLE` in
`tests/python/test_serving_shape.py`: one row per port with its status, its
C++ citation resolved from an anchor, and the construct that produces it.
Both the inventory cell and the umbrella strict xfail read it and nothing
else; the xfail **retired** when the last row flipped, which is what
`strict=True` was for.

Residency keystone re-derived, not carried: the Loop collapses the unrolled
chunked delta rule, so 48 layers go from 84,158 nodes to 16,766 and peak RSS
from 4.52 GiB to 4.24. Every row of the ceiling's bracket was re-measured one
module per run and the ceiling tightened 5.31 → 5.12 GiB. The keystone's
child-RSS probe now reads the kernel's accounting via `os.wait4` in the parent
instead of trusting the child's self-read (**CF-KEYSTONERSS**), which was blind
to anything the child allocated after that line — measured at 2.00 GiB missed
in a deliberate demonstration.

**Not in this release:** the emitted IR still declares `input_ids`,
`ngram_row_ids` and `conv_mask`, which no serving forward feeds (the forward
feeds `inputs_embeds`); its query block is static; and the rope table spans
only that block, so a position past it reads off the end of a `Gather` that
does not throw — correct for a forward starting at position 0, silently wrong
after it. All four are gated and named, not silent.

### WP7 — Flash-Next expert-offload serving policy (windowless)

`src/exec/flash_next_offload.h`: pure-arithmetic (no OpenVINO types) residency
sizing, streaming t/s projection, regime label and load-time refusal
(`flash_next_offload_must_refuse`) for the single-A770 Flash-Next target — the
C++ mirror of `tools/flash_next_fit.py`, cross-checked numerically identical by
`tests/test_flash_next_offload.cpp` (9 cases). `tools/expert_lru_replay.py`
(+ its 6-case ladder and the committed `tools/testdata/qwen4exp_moe_trace_sample.txt`
fixture) is the reproducible, in-repo replacement for the WP6b routing-trace LRU
sweep; `--check` reproduces the WP6b hit-rate table on the sha-pinned trace
within ~1.4 points. New dry-run flag `--flash-next-offload-plan HIT` prints the
serving plan and admits/refuses (device-free). One-page config doc:
`docs/serving-config-flash-next.md`.

**Cache-model correction:** WP6b's hit-rate table is a **per-layer** LRU (the
shape arcint's own slot pool has), not a global LRU (FreeToken's shape, ~93.8 %
flat, a > 50 % t/s overstatement if adopted). **WP8:** the shipped `UD-Q3_K_XL`
GGUF carries **no MTP head** (block range 0..47, no `nextn`/`mtp` tensor across
all three shards), so MTP amortization is 1× as the model ships. The trained MTP
head is **NOT** upstream-gated, though: the HF checkpoint index lists 31 `mtp.*`
tensors across 28 shards, range-fetchable (WP8b). The live expert gather is
parked on the backbone-IR emission (FIX A); the policy, replay, dry-run and doc
land windowless. See `docs/design-qwen-flash-next.md` "WP7 … WP8".

### Plain (non-AWQ) export projection matching (option (c))

`gguf_apply_to_template` (`src/exec/gguf_graph.cpp`) now admits
`.weight`-suffixed projection Constants under `kLayerPrefix` when the
exporter's decompression chain reaches a MatMul (`matmul_of()`
non-null). This is the naming pattern produced by
`OVModelForVisualCausalLM.from_pretrained(export=True).save_pretrained()`
without an AWQ pass (NNCF int8_asym per-channel), where the FakeQuantize
subgraph is present but the primary weight has no distinguishing
suffix. A norm's `.weight` feeds the `input_layernorm` / `post_attention_layernorm`
Multiply that fans out (Q/K/V after `input_layernorm`, gate/up after
`post_attention_layernorm`), so `matmul_of` returns null on the
single-consumer walk and the norm is silently skipped. The 27B AWQ
path (`._openvino_orig_weight`) is unchanged.

Companion per-head-scalar shape admission (`n == g.linear_v_heads`) so
`linear_attn.in_proj_a` / `in_proj_b` — per-head scalars on `qwen3_5`,
one row per v-head — pass the RowsV reorder check that used to throw
`expected 0 q/k rows and V value rows`.

New synthetic-IR test
(`tests/test_gguf_graph.cpp::gguf_pass_matches_plain_export_names_and_repacks_the_same_projections`):
builds a toy with the plain naming pattern and asserts
`rep.replaced.size() == 4` against the fixture. The 12 prior
`gguf_pass_*` cases still pass on the same run.

### Qwen3.5-2B dense GGUF on the 16 GiB card

First served `qwen3_5` 2B artifact against `Qwen3.5-2B-Q4_K_M.gguf`
(Unsloth): **186 projection(s) from the file (mixed: 98 repacked, 88
native rows), Q8_0 x36, Q5_K x36, Q4_K x98, Q6_K x16**, one lane,
`--paged-kv f16`, n_ctx 4096. 186 = 18 linear-attention × 8 +
6 full-attention × 7 — every layer projection recovered from the file,
no throws. `lm_head` is not separately matched (tied embeddings on
this 2B: no `self.model.lm_head.weight` Const exists; the head serves
against the shared `embed_tokens.weight`, which the loader's embedding-
from-file path handles). Paged model ready 7.4 s, device-resident
1.34 GiB, one completion returned (temperature 0.0, greedy).

### FIX A: qwen4_exp export shim (arcint-original)

`tools/export_qwen4_exp.py` lands the CLI plumbing, config-to-arcint-
geometry translation (`translate_config()`) and output-layout writer
(`write_output_layout()`) for the `qwen4_exp` architecture. The layout
writer passes the checkpoint's HF-native `config.json`,
`chat_template.jinja` and tokenizer files through verbatim (the arcint
loader hashes `chat_template.jinja` and reads HF-native geometry keys
from `text_config`; a fabricated stand-in produces hash divergence
against every existing pin), writes an `arcint.json` sidecar carrying
the derived geometry and export knobs, and asserts every
`REQUIRED_OUTPUTS` entry after the caller's `component_writer` runs.
23 unit tests, all pass on the Python 3 stdlib (no venv). The
backbone graph (`build_backbone_ir()`) refuses at runtime with a
named `NotImplementedError` naming `tools/watch_flash_next_export.py`
and the geometry; the graph is the watcher-gated increment.

Watcher (`tools/watch_flash_next_export.py`) stays running; the shim
does not replace it. When either upstream gap clears
(`optimum-intel`'s `<5.6` transformers cap or its stale
`VisionRotaryEmbedding` import), the graph builder becomes the
next-session increment.

### FIX D Link 3: the n-gram table decode-time lookup (hashed-vocab)

`src/exec/ngram_row_ids.h` implements Qwen Flash-Next's `per_layer_token_embd`
row index — the piece the previous session deferred as a "spec hole". The
FreeToken reference (Apache-2.0, pinned commit 505477ab) shows the table is a
**hashed-vocab** store, not "one row per token id": `row_ids` XOR-multiply mixes
the last n token ids per n-gram order (int64, wrapping), floor-mods per a
per-head prime vocab size, and offsets into a concatenated global row space
(16 heads × 160 on Qwen3.8), with eos bounding every window. Verified byte-for-
byte against reference-derived vectors (`tools/gen_ngram_vectors.py` invokes the
reference's own `derive_ngram_hash_constants`; the reference test vectors are
**not** copied — Apache-2.0 fork-tax avoidance — arcint derives its own).

`src/exec/ngram_table.h::NGramLookup` implements the reference's frozen
`PLETableBackend.lookup` contract (`row_ids -> gather_dequant`) over the
host-resident mmapped table; `load_ngram_lookup` admits + mmaps + derives the
per-PLE-layer constants behind `--flash-next-ngram`, and `backend_ov.cpp` calls
it at load and holds the lookup. The Link 2 admission row-count check is
corrected from the equality `n_rows == base*(ple_embed_dim/160)` (a
pre-correction model) to a lower bound `n_rows >= ngram_required_rows` (the
hashed row space). `model_requirements.md` and the design doc are corrected in
place, dated.

Decode-time PLE injection into the residual stream (gated projections + dilated
conv, `ple.py::PLELayer.forward`) needs the trained backbone and is fork-gated
(no Flash-Next artifact exists yet); the lookup is proven against a synthetic
table (`tests/test_ngram_lookup.cpp`), not a trained one.

### Not in this release

- Full 2B AWQ export: `tools/export_2b_awq.py`'s Phase 2 (OVQuantizer)
  is blocked by `_prepare_visual_causal_lm_calibration_data` calling
  `AutoProcessor.from_pretrained(config.processor)` even when the
  caller supplies a pre-tokenized `list[dict]`; Front 3 as recorded is
  insufficient without an optimum-intel patch. Plain (int8_asym)
  export succeeds and is what the 2B GGUF work uses, via option (c).
- MoE GGUF serving stays refused at the `general.architecture ==
  "qwen35"` gate (§6). Q4_K_S of the 27B is on disk as a fetch, not
  as a served case.

## 0.4.7 — 2026-09-09

Requires `marfrit-openvino 2026.4.0~dev20260821+p15` (patches 0003–0033) —
unchanged from 0.4.4. Patches 0034–0035 are test-only in the arcint source
tree and are not part of the runtime package.

### Shared projection-head helper (FIX 7)

The two backward walks in `backend_ov.cpp` — one in `slice_logits_to_last_token`,
one in `expose_hidden_state` — are replaced by a single `find_projection_head()`
helper declared in `graph_rewrites.h`. Both callers use it; all three
`test_gguf_graph.cpp` cases pass unchanged (MatMul control, K-quant head,
negative Add node). 91 lines removed, one shared function added.

### Patch 0020's decline lifted (FIX 2b)

The full 18-case `arcint_0035_by_token_key_fill` suite ran on the corrected
instrument (patch 0035's per-dimension ramp fill): 15 pass, 3 refused at
non-16 block sizes (the plugin's own hard constraint). The 14-case
`patches_0020_paged_attention_u8i4_mixed_micro` suite — the declined pairing
of 4-bit values under by-channel keys — passes 14/14. The NaN was the
harness's own fill, not the kernel. Patch 0020 ships. DESIGN §7.0.2br.

### Stock-vs-patched A/B (FIX 9)

One window on the 24 GB card, same upstream nightly, same binary, same model.
Only `LD_LIBRARY_PATH` differs: patched (`+p15`, patches 0003–0035) vs stock
(the venv's unpatched install of the same nightly). Output byte-equal,
rates within < 0.3 % run-to-run noise (prefill ~1435 t/s, decode ~23.5 t/s
both cells). Config-eligibility caveat: the A/B deliberately excludes every
function-enabling patch — those change what the runtime can do, not what it
does on a matched configuration.

### Unsourced claim deleted (FIX 8.1)

The `~1970 t/s` prefill claim (card, prompt depth and KV precision unstated)
was removed from both `README.md` and `FURTHER-READING.md`.

### Contrib recipes updated (FIX 4, FIX 6)

- `contrib/systemd/arcint-agent.service` adds `--cache-host-mib 4096`
  (the host KV tier, DESIGN §4.4).
- `contrib/systemd/README.md` corrects the coder's `--n-ctx` from 262144
  to 131072 and documents `--cache-host-mib`.

## 0.4.6 — 2026-09-09

Requires `marfrit-openvino 2026.4.0~dev20260821+p15` (patches 0003–0033) —
unchanged from 0.4.5. No plugin patch.

### The hidden-state tap on a GGUF-opened model: it never ran

`expose_hidden_state` — the walk that publishes the base model's final hidden
state so the MTP head can be primed on a prompt — accepted only `MatMul` as
the LM-head terminator. A GGUF-opened model whose `output.weight` stays in the
file's rows has `FullyConnectedKQuant` there instead, so the walk failed at
hop 0, MTP was silently disabled, and the drafter never proposed a token.
The "0 % accepted" measured at 0.4.3 (DESIGN §7.0.2br) was the symptom; the
framing ("the drafter proposes tokens the body rejects") was wrong. Fixed: the
walk accepts `FullyConnectedKQuant` alongside `MatMul`, a failure logs the node
it stopped on, and the same configuration now measures **73.0 % acceptance**
with the greedy text byte-identical across both arms. The `gguf_mtp_inert_warning`
introduced at 0.4.5, premised on the 0 % being a pairing property, is retired
with its tests and its equivalence-suite skip path. DESIGN §7.0.2bw.

Root cause: the same backward walk existed twice in `backend_ov.cpp`, twenty
lines apart; `slice_logits_to_last_token` was taught the K-quant head at 0.4.1
and `expose_hidden_state` was not, in the same pass.

### The contrib agent recipe tracks the dense 27B agent

`contrib/systemd/arcint-agent.service` still described the 35B MoE agent
(`qwen3.6-35b-a3b`, `--paged-kv u8`, no `--mtp`, `--n-ctx 262144`). It now
carries the dense 27B agent configuration: `qwen3.8-27b`, `--paged-kv u8:i4`,
`--mtp on`, `--n-ctx 151552`, `--prefill-chunk 512`. Flags that are no-ops on a
dense model (`--gate-pad`) or already the default (`--repetition-penalty 1.0`)
are omitted; the recipe is a template, not a unit dump.

## 0.4.5 — 2026-09-09

Requires `marfrit-openvino 2026.4.0~dev20260821+p15` (patches 0003–0033) —
unchanged from 0.4.4. Patch 0034 is test-only and is in **no built package**:
it changes no kernel, so the floor does not move and the next package build is
what first carries it. The small
open items the 0.4.4 handoff carried, closed one by one; DESIGN §7.0.2bv.
Nothing here moves a served text: the agent configuration's 130-token prompt
gives 825b1747 on three requests of one process, matching §7.0.2bu, and the
equivalence suite passes on both units' configurations (24 GB card at
`u8:i4`, 13 gates; 16 GiB card at `u8`, 9 gates plus that artifact's own MTP
skip).

### `/props` reports the configuration that is served

- **The `cache` block named the stateful defaults on every server**
  (DESIGN §7.0.2bv). Both served units answered with the identical
  `kv_dtype "fp16", prefix_cache false, kv_block_size 32` while one served
  `u8:i4` with an 8 GiB prefix cache its own `/health` showed hitting, and
  the other `u8` with 2 GiB. The paged path reads none of those three fields.
- **It now reports what the load path resolved**: `path`, `kv_dtype`,
  `kv_block_tokens`, `kv_block_size`, `prefix_cache`, `prefix_cache_mib` and
  the GDN checkpoint budget. The served KV precision and whether a prefix
  cache exists are carried on `ModelStatus`, not re-derived from Config,
  because `ARCINT_PAGED_KV` can override the flag at load. A stub loads
  nothing and reports `null` for the three it cannot know rather than a
  default it never ran.
- Reporting only; no engine change. **If you parse `/props`**: `kv_dtype` now
  carries the paged pair (`"u8:i4"`) rather than always `"fp16"`,
  `prefix_cache` is no longer hardcoded false, and `kv_block_tokens` is new
  and is the paged page size — `kv_block_size` keeps its old meaning, the
  prefix cache's checkpoint granularity.

### `--mtp on` against a GGUF-opened model says it is inert

- **The server warns once at load** naming the mismatch: the MTP head served
  is the template export's own IR and its weights are not part of the GGUF
  file's body, so the drafter proposes tokens the body rejects (0 % accepted,
  measured in DESIGN §7.0.2br). Behaviour is unchanged — it warns, it does not
  disable MTP; `--mtp off` avoids the propose cost.
- **Measured on a GGUF-opened model** (24 GB card, the dense template opened
  with `--gguf` over the 15.3 GB Q4_K_M file, `u8` KV): the warning fires and
  the suite passes every gate — 12 ok, 0 failed, one `ACCEPTANCE-SKIP` at
  0.0 % accepted. The gate still fails when the head never ran: the skip needs
  both an acceptance figure and the server's own warning in the log.
- **The equivalence suite reports that as a fact rather than a failure**:
  `ACCEPTANCE-SKIP mtp-acceptance gguf-opened-head-inert`. It detects
  GGUF-openness from its own `ARCINT_EXTRA_ARGS` and takes it as implying the
  stateful-vs-paged skip that previously needed `ARCINT_SKIP_STATEFUL=1` set
  by hand. The gate stays able to fail on an IR-opened model, and the
  copy-drafter gate — which does accept on GGUF weights — is untouched.

### Plugin patch 0034: two tests, no kernel change

- **The single-query micro-SDPA tail test** (5 cases): does the output depend
  on what lies past the sequence length in the K/V allocation? Green 5/5 on
  the 24 GB card. It guards the non-paged form patch 0032 fixed on the paged
  side, and had been carried in no patch.
- **Patch 0020's declined pairing was re-measured and stays declined**
  (DESIGN §7.0.2bv). Four-bit values under BY_TOKEN keys fail as total NaN —
  but so do EIGHT-bit values under BY_TOKEN keys, which that decline does not
  govern and which run on micro SDPA rather than the generic kernel. Two
  kernels, one fill, the same all-NaN output. The fill is not the explanation
  either: at head 128 the by-token cases are exact at 36 keys and all-NaN at
  132, at both value precisions. The failure tracks the causal length and the
  head size and ignores the value precision and the kernel; no mechanism is
  claimed. The six cases that carry the finding ship as a DISABLED
  instantiation so the next reader starts from the measurement.
- **Nothing served is affected**: arcint never selects BY_TOKEN keys (the
  plugin defaults to BY_CHANNEL and forces BY_TOKEN only for graphs with
  cache-block rotation, which arcint's do not carry), and every by-channel
  case is exact.

### Plugin patch 0035: BY_TOKEN key-fill fix (test harness only)

- **Root cause found for 0034's BY_TOKEN NaN** (DESIGN §7.0.2br). The
  mixed-stage test's key fill (`std::fill_n`) gave every dimension the same
  fp16 value. `quantize_data()` hit `min == max`, used the `diff = 0.001`
  fallback, computed `scale = 255000`, and derived a zero-point that
  overflows fp16 for tokens whose base key value exceeds ~0.257 — producing
  −inf, then inf through decompression, then NaN in softmax. Every row of
  0034's measurement table matches the prediction arithmetically.
- **Fix**: per-dimension linear ramp (±0.128 over 128 dims) replaces the
  constant fill at both test bodies. All 6 cases from 0034's reproducer
  suite pass enabled; 14/14 in the 0020 regression suite pass.
- **No kernel change, no floor change.** The bug was in the test data, not the
  attention path. Patch 0020's declined combination is now re-testable.

## 0.4.4 — 2026-09-08

Requires `marfrit-openvino 2026.4.0~dev20260821+p15` (patches 0003–0033);
the dependency floor rises from +p12 because every +p14 runtime serves the
agent configuration (u8 keys, i4 values, MTP on) wrong. Five pieces of work
since 0.4.3, each with its own subsection below; the release itself changes
nothing else.

### The alternation: patch 0033 (2026-09-08)

Requires `marfrit-openvino 2026.4.0~dev20260821+p15` (patches 0003–0033);
DESIGN §7.0.2bu.

- **The agent configuration's alternating greedy text is a plugin defect,
  fixed** (patch 0033, DESIGN §7.0.2bu): with u8 keys and i4 values the
  micro-SDPA generator gave the V*S micro-gemm the f16 row's alignment (128
  bytes) for the 132-byte packed value row, so what the verify pass read
  depended on the physical pages a request happened to get. Patch 0020 had
  keyed the operand's type on the value precision and left the alignment on
  the key's. The first request of a process was already wrong; the parity of
  a stack-shaped page pool made it visible. Served on the 24 GB card, MTP on
  now gives the MTP-off text six times out of six at 130 tokens and one text
  twice at 8,005; prefill and decode rates unchanged.
- **The plugin test that should have caught it could not**: its harness built
  ascending contiguous block tables and addressed pages as start + j, and its
  fill made every page look alike. The patch makes the harness go through the
  table with a selectable page order, gives the mixed-micro tests a fill that
  distinguishes token, head and page, and adds the served geometry (24 heads,
  4 KV heads, head 256). Red on the pinned nightly plus 0003–0032 (errors of
  2.0–2.3 on a value range of 15; the served shape with three new tokens
  hangs), exact with the line.
- **Equivalence suite**: a new gate, MTP at u8:i4 with three requests in one
  process byte-identical. The suite's MTP gates ran at the default KV precision
  and could not see this class.
- **Also fixed in the harness**: it packed past tokens' four-bit values as
  (dim, dim + 16) pairs where production uses adjacent pairs, invisible while
  every dim of a token carried the same value.
- **Retracted on the record** (DESIGN §7.0.2bu): a residual of 0.11 read
  during the search as "the four-bit value path's own floor" was the first
  fill's own quantisation (eight levels per row); with sixteen levels per row
  it is gone.

### The kernel review's first pass (2026-09-08)

Requires `marfrit-openvino 2026.4.0~dev20260821+p12` as before (an
arcint-only change; measured on the installed +p14); DESIGN §7.0.2bt.

- **Every kernel on the card counted, timed and disassembled** (DESIGN
  §7.0.2bt): a census of one served request per form (233 and 117 kernel
  variants), a ranked table with what each disassembly says, and the
  levers. The big items are oneDNN strategy choices (the M=1 decode gemm
  near its bandwidth roof; the lm_head and small-M gemms at half of it,
  the grid shape the visible difference; the int8 prefill gemm at half
  the XMX roof with eighteen ALU instructions per DPAS -- readings from
  the ISA, unmeasured until a strategy-override experiment); the cheap
  ones are arcint's own.
- **Prefill: the recurrent-state rows are zeroed on the device.** A fresh
  request uploaded a zero-filled copy of every layer's state table from
  the host (48 × 6 MB on the 27B hybrid, 22 ms per request); now a resident
  zero row is copied into each row through a ROI view, and checkpoint rows
  are read and written through the same view instead of staging the whole
  table. 24 GB card, the agent unit's config: 130 tokens 667 → 770 t/s
  (+15 %), 856 tokens 1,204 → 1,250 t/s (+4 %), the prefill line's
  restore time 0.03 → 0.00 s; output-neutral; the equivalence suite's
  prefix-cache gates pass.
- Open, found on the way: the IR with MTP on gives a different greedy text
  per request index in one process, the same sequence in every process.

### The short-prompt fault: patch 0032 (2026-09-08)

Requires `marfrit-openvino 2026.4.0~dev20260821+p14` (patches 0003–0032)
for the fix below; DESIGN §7.0.2bs. arcint's own code is unchanged and
its package floor stays at +p12, as with 0031.

- **Defect found and fixed (plugin patch 0032):** a prompt of 190 to
  214 tokens killed a mixed-form process (an engine memory CAT error)
  -- and any paged-attention prefill of 129 to 255 tokens could, on any
  model, whenever the pages behind its K buffer were unmapped. The
  plugin's micro-SDPA prefill prefetched the next K tile with its
  geometry in oneDNN's transposed-K order: from inside row 0 (a
  one-element stride), 256 rows whatever the tile, so 256 − N rows past
  a K of N rows. Upstream fixed the same thing the same day
  (PR #37878); the patch is its two hunks plus a regression test that is
  red on the pinned nightly (193–217 tokens on exact buffers fault or
  hang; 256 and 856 pass, in bounds) and green with the fix. Served
  after: 190, 205 and 211 tokens six requests in one process, one text,
  no fault; the plugin's paged-attention and SDPA suites 264/264. Rates
  unchanged (856 tokens warm 1,008–1,009 t/s against 1,010; the decode
  step 54.5–54.7 ms against 54.7; the same text). The
  `--prefill-chunk 64` workaround is withdrawn. The record's earlier
  reading (the runtime's gemm as the faulting element) is retracted in
  DESIGN §7.0.2bs.

### The handoff's open items (2026-09-08)

Requires `marfrit-openvino 2026.4.0~dev20260821+p13` (patches 0003–0031)
for the fix below; DESIGN §7.0.2br.

- **Defect found and fixed (plugin patch 0031):** a GGUF-opened model
  in the mixed form was not deterministic run to run at some prompt
  lengths -- the same 235-token prompt to one process gave five greedy
  texts over twelve requests. The runtime's f16 gemm on the repacked
  set takes a k-parallel (split-K, atomic-accumulate) strategy when the
  tiling underfills the card; the patch sets oneDNN's deterministic
  attribute on that fully-connected. 4/4 one text after; rates
  unchanged (856 tokens warm 1,008 t/s / 54.1 ms, 71,727 tokens 464 t/s
  / 73.0 ms; at 85 and 145 tokens the text changes, a near-tie moved by
  the different kernel, chosen knowingly). Found by the equivalence suite, which now runs on a
  GGUF-opened model (`ARCINT_SKIP_STATEFUL=1` skips its one stateful
  section, a non-gated diagnostic).
- **Defects found and open:** (1) at 85 tokens two texts alternate on
  the GGUF path, in the native form too, not in the IR; (2) a prompt of
  about 190–215 tokens can fault the process in the mixed form at the
  default prefill chunk (an engine memory CAT error at 16.5 GiB
  resident; not at `--prefill-chunk 64`, not in the native form, not in
  the IR). A GGUF deployment that sees short prompts should serve at
  `--prefill-chunk 64` until (2) is found. (3) `--mtp on` on a
  GGUF-opened model is inert: the template's MTP head accepts 0 %.
- The load: the repack and its deviation check run across tensors in a
  bounded pool (the graph edits stay sequential); the mapping is advised
  for read-ahead. The first load of a packing (the check runs) 335 → 135
  s; warm loads inside the page-cache scatter (70–102 s). Byte-identical
  by test for 1 and 4 workers; a thread-order dependence in the
  deviation's rms sum fixed on the way.
- The 16 GiB card's random-read ceiling over incompressible bytes:
  414–418 GB/s (the probe now enumerates every OpenCL platform).
- Patch 0020's declined combination (4-bit values under BY_TOKEN keys):
  read, not run -- BY_TOKEN keys never reach arcint's served path, and
  the plugin's own code disables micro-SDPA for 4-bit BY_TOKEN keys; the
  localising test is written down in DESIGN.
- A GGUF on a production unit: the operator's call; the IR is faster on
  every axis and smaller (numbers in DESIGN).

### The Q5_K decode row measured, nothing shipped; the plan's next item, now 0.4.5 (2026-09-08)

The Q5_K decode row (DESIGN §7.0.2bq). Two row rewrites, both
bit-identical to the shipped row (the dword form checked on both cards),
and a dispatch sweep on the 24 GB card; none faster: the fifth bit and
the nibbles extracted on dwords (80 → 31 integer operations per row per
super-block, Q4_K's 16 → 6: Q5_K 69.1 → 71.3 µs, the gate 193.2 →
193.0), the dispatch (4 rows × 4 subgroups is the optimum of the 3 × 3
matrix), the header and high-bit reads through one block read (69.3 /
69.1 / 69.1 for the three forms, 69.2 / 69.2 / 72.5 repeated). The row is bound by
neither its integer work nor its dispatch nor its message count; the
served launch stays 0.129 ms (279 GB/s on 10,240 × 5,120). No patch
0031; `+p12` stays the floor. The timing test's one-row figures moved
at 0029's instrument change (Q4_K gate 141 → 217 µs, Q5_K 60 → 85)
while the served launches did not, and drift between days by a tenth on
the gate and a fifth on Q5_K:
the served per-launch figure is the decode gate, the test compares
forms on one instrument. Next lever on record: a Q5_K layout in the
card's read shape, as 0026 did for Q6_K.

## 0.4.3 — 2026-09-08

Requires `marfrit-openvino 2026.4.0~dev20260821+p12` (patches
0003–0030): 0030 is the tiled K-quant kernel's activation reads 32
rows per 2D message on Xe2, 16 subgroups per work-group there, and a
128-row tile for Q5_K -- exact, the decode kernel untouched (DESIGN
§7.0.2bp). Measured on the 24 GB card:

- The plugin's timing test in device memory, 856 / 2,048 rows: the gate
  Q4_K 3.37 / 7.18 → 2.86 / 6.16 ms, Q5_K 1.04 / 2.22 → 0.99 / 1.89,
  the 224-byte Q6_K down projection 4.40 / 9.97 → 3.59 / 8.23, the
  small Q6_K 1,024 × 5,120 0.295 → 0.250 at 856. The handoff's timing
  gate (Q6_K ≤ 3.1, the gate ≤ 2.4) is missed: −18 % and −15 % where
  30 % was asked; the sweep is on the record.
- Served, the exact mixed form (arcint 0.4.2): the warm 856-token
  prefill 940 → 1,001 t/s (first request 903 → 962), 71,727 tokens
  451 → 464; decode steps unchanged (54.8 / 73.7 ms); Prüfstand 10/10;
  greedy outputs byte-identical at both depths. The 16 GiB card's
  staged path is unchanged by construction and re-timed.
- Measured and not shipped: a prefetch of the next super-block's weight
  rows, a prefetch of the next sub-block's activations, 16-row reads, a
  split of the two matrix-unit calls over the row groups. Retracted:
  "Q5_K's six weight messages could be five" (44 dwords in 8-dword
  messages is six).

## 0.4.2 — 2026-09-07

Requires `marfrit-openvino 2026.4.0~dev20260821+p11` unchanged; no
plugin patch in this release. Measured on the 24 GB card, dense
Qwen3.8-27B Q4_K_M, `u8` KV, one fresh process per cell (DESIGN
§7.0.2bo):

- The runtime's int4 gemm on the repacked Q4_K set -- 47 % of the
  856-token prefill's device time -- runs at 86 TFLOP/s, 88 % of the
  card's f16 matrix roof, read from its disassembly beside the kernel
  the Intel int4 IR runs (int8 operands, 130 TFLOP/s). The int8 form
  measured dead on this runtime for the exact repack: at the K-quant's
  32-wide groups the int8 kernel is issue-bound on the per-group
  accumulator drain (gemm 413 ms against 420 at f16; per-token
  quantisation 411). `--dyn-quant on` stays a flag; the 0.4.2 prefill
  gate (1,100 t/s at 856 tokens) is not reachable through this gemm and
  the record says so.
- `--gguf-mins split`: the min term as a separate f16 fully-connected
  on the activation's group sums instead of augmented columns of the
  quantised one (K back to 5,120, no concat). Exact-class: the file's
  mins under one f16 rounding, refused over twice the exact bound (a
  measured bound, not a derived one: 0.0158 steps on the fixture,
  0.0187 on the served file, none over). Served: decode step 55.05 → 53.53 ms at 1k
  and 73.3 → 72.17 at 71.7k, resident 16.54 → 16.30 GiB (max context
  111,776 → 120,240 at `u8`), Prüfstand 10/10, the 1k greedy output
  byte-identical to the exact form's, the 71.7k one the shared
  packing's text; prefill 967 t/s against the exact form's 948 from
  the second request of a process on (the min term costs 40 ms on the
  device in either form), the first request of a process about 180 ms
  slower by its kernel compilation, by the served rates (every 1k
  prefill figure of 0.4.1 was a first request: 907 there is 948
  warm). The default stays exact; moving it is the operator's call.
- `ARCINT_DYN_QUANT_GROUP=<n|max>`: a measurement switch on the
  runtime's dynamic-quantisation group size when `--dyn-quant on`.
- `--help` now lists `--gguf-mode`, `--gguf-mins`, `--gguf-q6k`,
  `--gguf-embed` and `--gguf-check` (it never had, and still described
  the retired `--gguf-native` behaviour; `--gguf-native` stays as the
  alias it is).
- `tools/igadis.cpp` counts `dpas` and writes the disassembly text
  beside the binary when `IGADIS_DUMP` is set.

## 0.4.1 — 2026-09-07

Requires `marfrit-openvino 2026.4.0~dev20260821+p11` (patches 0003–0029):
0022–0025 the K-quant decode rows, 0026 the 224-byte Q6_K layout the
default `--gguf-q6k aligned` serves through, 0027 the runtime's fusion
check, 0028–0029 the prefill kernel; below `+p11` a GGUF-opened model
refuses at compile with the op named (the IR path is unchanged and runs
on `+p6`). The GGUF path opens in its mixed form by default (Q4_K rows
repacked into the runtime's compressed form with the mins as exact
columns, Q5_K/Q6_K rows native), 16.54 GiB resident for the 15.3 GB
dense Qwen3.8-27B Q4_K_M. Against the milestone's gate
(`docs/milestone-0.4.1.md`: within 1.5× of Intel's int4 IR at prefill
and 1.2× at decode, 24 GB card, `u8` KV, one fresh process per cell):
prefill 907 t/s at 856 tokens (1.77× — missed) and 451 at 71,727
(1.22× — met); decode 54.9 ms per step at 1k (1.27× — missed by the
mixed form, met by `--gguf-mode native` at 51.3) and 73.3 at 71.7k
(1.21× — at the line; native 70.3, met). Prüfstand 10/10 through every
form; greedy outputs byte-identical between the forms. What the gate
still owes is carried as three point releases: 0.4.2 the runtime's int4
gemm on the repacked set (418 of ~900 ms of the 856-token prefill's
device time), 0.4.3 the tiled kernel's next 30 % (work-group size, the
2D prefetch, a per-type tile), 0.4.4 the deferred Q5_K decode rate.

- **0.4.1, the tiled variant's operands by 2D block loads on Xe2**
  (DESIGN §7.0.2bn, plugin patch 0029, `marfrit-openvino +p11`). The
  prefill kernel reads the activation block straight from global memory
  in the matrix unit's layout and the weights by transposed block reads,
  one message per 32 bytes of sixteen rows; the decode is unchanged, so
  the result is exact: 21/21 on both cards, served outputs
  byte-identical, Prüfstand 10/10. With the loads in place the row tile
  goes to 64 in the 256-register mode on Xe2 (the tiled kernel alone is
  built in that mode; Xe-HPG keeps 32 rows and gains the mode). Served
  on the 24 GB card, the mixed form's prefill 672 → 907 t/s at 856
  tokens and 385 → 451 at 71,727 (68 % and 98 % of the operator's
  bars); the Q6_K down projection's launch at 856 rows 11.1 → 4.4 ms on
  the timing test in device memory. The native form (`--gguf-mode
  native`) on the same patch: 662 / 395 t/s prefill, decode steps 51.3
  and 70.3 ms (the decode bars met), 15.22 GiB resident, 10/10, the same
  outputs; mixed stays the default. Two forms measured and not shipped: the
  packed B operand (`f16(1024 + q)`, the scale on the sums) is 2.7×
  slower on the gate — every `dpas` starts from zero and its result is
  read at once — and hoisting the operand loads ahead of the decode is
  50 % slower served. The plugin's timing test had its activations in
  host memory since it was written; every tiled figure it produced
  before this entry timed the bus (the 2,048-row gate launch is 13.5 ms
  in device memory, not 34.6), and the row-tile sweep recorded under
  §7.0.2bm is retracted and re-measured.
- **0.4.1, the tiled variant's tile in the matrix unit's layout**
  (DESIGN §7.0.2bm, plugin patch 0028, `marfrit-openvino +p11`). The
  prefill kernel stages its activation tile so that each matrix-multiply
  operand is one block read of local memory instead of eight per-lane
  gathers; exact, 21/21 on both cards, served outputs byte-identical.
  The 2,048-row gate launch 39.5 → 34.6 ms on the 24 GB card; served,
  the mixed form's prefill 551 → 672 t/s at 856 tokens and 341 → 385 at
  71,727. The rest of the tile's time is the per-tile decode and the
  weights re-read per 32-row tile, measured next.
- **0.4.1, the mins' packing as an option** (DESIGN §7.0.2bl,
  `--gguf-mins exact|shared|nibble`, default `exact`). The repacked
  projections' mins occupy half of every augmented group under the
  exact form (+12.5 % on the Q4_K set); no exact packing shares one,
  so the inexact ones are flags with a measured price: `shared` (two
  super-blocks per augmented group under the larger `dmin`, +6.25 %)
  and `nibble` (one nibble per group under a scale shared by 32 groups,
  +3.1 %). The load reports their deviation instead of refusing it;
  the repack tests bound the error per group at half the shared scale.
  Served on the 24 GB card, mixed form: shared 15.88 GiB resident
  (exact 16.54), the u8 ceiling 131k tokens, the decode step 53.7 ms
  (54.7), Prüfstand 10/10, the 1k output byte-identical, the depth
  output a near-tie flip; nibble 15.60 GiB, 140k, 52.5 ms, 10/10 with a
  different text from the first token. An odd augmented group count
  faulted the runtime's int4 kernel; the width is padded to an even
  count for every packing.
- **0.4.1, the K-quant kernel's fused ops run** (DESIGN §7.0.2bk, plugin
  patch 0027; `marfrit-openvino +p10` = patches 0003–0027, built in 12
  minutes and installed on the dev host, 2026-09-07). The plugin's runtime fusion
  check accepted a fused eltwise on a dynamic fully-connected node only
  on two of its own kernels; every K-quant node with a fused residual
  add was executed through the unfused-subgraph fallback, whose output
  read drains the queue — 79 `clFinish` per served decode step, the
  card idle at each, the "host time per K-quant node" of §7.0.2bg. The
  check now accepts the K-quant kernel, whose fused ops take the value
  the unfused path stored, so nothing changes bit-wise; 21/21 plugin
  cases on both cards with five fused ones. Served on the 24 GB card:
  the mixed form's decode 15.5 → 17.2 t/s at 856 tokens (the step
  59.8 → 54.7 ms; Prüfstand 10/10 at 18.4 t/s) and 10.3 → 11.1 at
  71,727 (77.7 → 73.3 ms), outputs byte-identical.
- **0.4.1, the native Q6_K rows in 224-byte blocks** (DESIGN §7.0.2bj,
  plugin patch 0026, `--gguf-q6k aligned|file`, default `aligned`; in
  `+p10`). The Q6_K rows of a GGUF-opened model are laid
  out at load in 224-byte super-blocks (the file's 210 bytes then 14
  zero bytes; kquant type 114) so every block is dword-aligned and the
  decode row needs no shuffle; 6.7 % more bytes on that set (the
  reference model 16.26 → 16.54 GiB resident). Exact, 16/16 on both
  cards, served outputs byte-identical, Prüfstand 10/10 at 17.0 t/s.
  The Q6_K down projection 262 → 204 µs on the 24 GB card; served, the
  mixed form's prefill 418 → 531 t/s at 856 tokens and 291 → 335 at
  71,727, the decode step 60.8 → 59.8 and 79.9 → 77.7 ms. The K = 5,120
  Q6_K shapes, the lm_head among them, are on the short-K dispatch and
  did not move.
- **0.4.1, the Q6_K decode row without variable-index shuffles** (DESIGN
  §7.0.2bi, plugin patch 0025; in `+p10`). The ISA of
  the sixteen-row decode bodies counted (`tools/igadis.cpp`): the Q6_K
  row spent 118 of its 296 instructions per row and super-block on
  fetching words from other lanes (ten shuffles and ten run-time-index
  broadcasts, each an address-register setup and an indirect move, plus
  a variable shift per word); the Q4_K row has none of it. The row now
  reads its 2-aligned block with 16-bit block reads at the dword below
  it, which land each lane's own words directly for even blocks and one
  fixed-delta shuffle-down away for odd ones. Exact, 14/14 on both
  cards, served outputs byte-identical: the Q6_K down projection 400 →
  259 µs on the 24 GB card and 385 → 262 on the 16 GiB card; the mixed
  form's decode 13.4 → 15.3 t/s at 856 tokens (Prüfstand 10/10 at 16.7)
  and 9.6 → 11.9 at 71,727, eight milliseconds off the step at both
  depths.
- **0.4.1, the Q6_K decode rate worked through** (DESIGN §7.0.2bh,
  plugin patch 0024; `marfrit-openvino +p9` = patches 0003–0024 built in
  14 minutes and installed on the dev host, 2026-09-07). The Q6_K decode row
  reads the super-block's tail (the last qh word, the scales, `d`) as
  one block read with broadcasts instead of four per-lane gathers:
  exact, 14/14 on both cards, served outputs byte-identical, the
  16 GiB card's Q6_K down projection 510 → 385 µs, the 24 GB card
  unchanged (397 → 400). The same window measured, on the 24 GB card,
  the row's arithmetic and shuffles at ~105 µs each over reads of
  330–358, alignment and plane layouts null, the prefetch null, the
  dispatch already the best of eight, and by a probe the read shapes
  the card moves at 289 (the current), 349 (16-byte-aligned blocks) and
  383–418 GB/s (one or two wide messages per block); byte-wise block
  reads are exact only at dword addresses. The next Q6_K form is a
  load-time reorder into 224-byte blocks read in Q4_K's shape,
  predicted 183–210 µs against 400, not started.
- **0.4.1, the logits slice on a K-quant lm_head, and the decode step on
  the device timeline** (DESIGN §7.0.2bg). A GGUF-opened model whose
  `output.weight` stays in the file's rows (the mixed default, native)
  had every prefill chunk compute the head over all its rows and copy
  `[M, vocab]` f32 logits to the host (850 MB per 856-token prompt): the
  slice of §7.0.2e accepted only a MatMul head. Fixed (`exec/graph_rewrites.h`,
  a red-first test): the mixed form's prefill at 856 tokens 288 → 413 t/s
  on the 24 GB card, outputs byte-identical, the activation reservation
  3,438 → 2,129 KiB per chunk token; at 71,727 tokens 258 → 291 t/s and the
  maximum context at `u8` KV 86k → 109k tokens; Prüfstand 10/10. The device
  timeline (`tools/cl_timeline_steps.py` over an OpenCL intercept-layer
  trace) shows every form device-bound at decode (mixed: 62.7 ms of
  device time in a 71.1 ms step) with every fully-connected kernel at
  86–89 % of the card's bandwidth except the K-quant kernel on Q6_K
  (188 GB/s); the "launch sequence" and "unfused eltwise" readings of
  §7.0.2be are retracted, and `--dyn-quant on` on the mixed form is dead
  (Prüfstand 2/10, no prefill gain).
- **0.4.1, the other stacks on the same card and bytes** (DESIGN
  §7.0.2bf): llama.cpp 7b13a84 Vulkan and SYCL against arcint's GGUF
  forms and the Intel IR, dense Qwen3.8-27B Q4_K_M, 24 GB card, at 1k and
  10k. Prefill 126 / 249 / 309 (mixed) / 937 (repack) / 1,598 (IR) t/s at
  1k; decode at 10k depth 7.0 / 12.4 / 11.7 / 16.1 / 23.4. Vulkan is the
  slowest stack on this card; SYCL's decode equals the mixed form's.
- **0.4.1, the open table worked through** (DESIGN §7.0.2be). The
  served step is split on the host (`ARCINT_PROFILE_CYCLE` on the plain
  decode loop): the graph forward is 70–92 ms of a 71–96 ms step, the
  template's embedding model cost 1–7 ms per token, the first decode
  step after a prefill 2.3× and the second 1.3×, and at depth the first
  emitted piece a second on the host. The mixed form is the default for
  a GGUF-opened model (`--gguf-mode mixed`: Q4_K repacked, Q5_K and Q6_K
  the file's rows): 16.26 GiB resident, a 71.7k context at `u8` KV,
  302 / 12.7 t/s at 856 tokens and 258 / 10.2 at 71.7k, byte-identical
  outputs, Prüfstand 10/10. The embedding rows come from the file
  (`--gguf-embed file`, the default), copied to host memory at load and
  dequantised per token; the deviation verdicts are kept between loads
  (`--gguf-check once`, the default: 285 → 88 s). The activation
  reservation's carrier is measured by the mode census (the native
  K-quant op's outputs, kept rather than pooled: 11 MB per chunk token
  native, 3.5–3.9 mixed). `marfrit-openvino +p8` built (13 min) and
  deployed on the dev host; the IR path's equivalence on the 16 GiB
  card is 9/9 under it; the 16 GiB card cannot hold the GGUF-opened
  model (16.26 GiB against 16 GB). `--mtp on` on the GGUF-opened model
  serves 13.6 t/s with the same greedy output. The decode bar of the
  milestone is not met on any form; the next levers are the fused
  post-op on the K-quant kernel and the tiled variant's 2D block loads.
- **0.4.1, three root causes and a survey after the new kernel** (DESIGN
  §7.0.2bd). The timing instrument's figures were a second-execution
  regime (a network's second execution costs twice its third); at steady
  state the gate projection streams at 355 GB/s (79 % of the card's
  measured ceiling) and the narrow projections at 20–33 µs, not 84. The
  first-process stall is a driver-side effect of a cold persistent
  kernel cache (6 ms ticks on random shapes; not the disk, not the
  plugin's asynchronous compilation, not the wait mode), absent from a
  served step. The profiler's depth capture prefilled the whole depth in
  one forward and blew the card and then the host at 71.7k; it now walks
  in served chunks, and shows the kernel's forward 10–11 ms faster at
  both depths. A survey of other projects' Intel GPU kernels (four
  research agents, four language groups) yielded one measured win: a
  software prefetch of the next super-block, which hurts Q4_K/Q5_K and
  takes the Q6_K down projection from 500 to 397 µs — carried for Q6_K
  on Xe2. Served: 12.1 t/s decode at 856 prompt tokens, 10.1 at 71.7k
  (0.4.0: 9.9 and 8.5), Prüfstand 10/10, byte-identical outputs.
- **0.4.1, the native decode kernel in llama.cpp's shape** (DESIGN
  §7.0.2bc, plugin patch 0023 now carrying the kernel, `+p8` recipe,
  package not built). A work-group per group of output rows, four
  subgroups with their lanes along K; a Q4_K/Q5_K super-block's quant
  bytes are one sub-group block read and its activations another,
  shared by the group's rows, the scales decoded by eight lanes and
  broadcast; Q6_K block-reads its 2-aligned blocks as dwords with one
  shuffle. Exact (f32 over f16 activations). In isolation on the 24 GB
  card, streamed: the gate projection 156 µs against 170 (321 GB/s,
  71 % of the card's measured 453 GB/s random-read ceiling), the Q4_K
  down projection 160 against 219, the Q6_K down projection 508 against
  646, every tensor shape of the served model faster. Served, dense
  Qwen3.8-27B Q4_K_M native, `u8` KV: 12.0 t/s decode at 856 prompt
  tokens against 9.9, 8.6 at 71.7k against 8.5, Prüfstand 10/10, greedy
  outputs byte-identical to 0.4.0's at both depths. The deep step's
  stillness is open. A 16× "dispatch-bound" reading of the first form
  was a cold-kernel-cache artefact and is retracted in the record.
- **0.4.1, the native decode kernel on the integer dot: measured and not
  carried** (DESIGN §7.0.2bb). Activations quantised to int8 per 32 in
  registers, byte-parallel unpack, the 4×8-bit dot: correct, 194 µs
  against 225 for the shipped kernel in isolation — and 8/10 on the
  Prüfstand, the first score below ten on this model, at the same served
  decode rate (10.1 t/s). The timing instrument was found L2-assisted
  (ten launches of one 50 MB weight) and rebuilt to stream (plugin patch
  0023, the test only): the shipped kernel reads rows at 293 GB/s from
  DRAM; the served step's 154 GB/s effective is the 401 launches' fixed
  cost and the narrow shapes, not the inner loop.
- **0.4.1 lever 2: a GGUF-opened model is repacked at load into the
  runtime's own compressed form** (DESIGN §7.0.2ba, `docs/design-gguf-
  native.md` §3.6; the operator's decision, reversing 0.4.0's no-unpack
  rule on the condition of an equivalent projection). The K-quant rows
  become grouped u4/u8/i8 weights with an f16 scale per group and no
  zero point; Q4_K's and Q5_K's mins ride exactly as extra columns of
  the same tensor under the super-block's own f16 dmin, with the
  activation widened by its group sums (a reduce, a small matmul and a
  concat per distinct activation). Equivalence is a bound on every
  weight's deviation from ggml's value in quantisation steps (1/64 for
  Q4_K, 1/32 for Q5_K and Q6_K, 1/16 for Q8_0, the plugin's own half
  arithmetic), measured over the served file at every load (0.029 steps
  at most, none over bound) and on the host end to end. Dense Qwen3.8-27B
  Q4_K_M on the 24 GB card, `u8` KV: 1,005 t/s prefill and 16.1 t/s
  decode at 856 prompt tokens against 213 / 9.9 native and 1,609 / 23.1
  for Intel's IR; Prüfstand 10/10; resident 18.73 GiB against 14.94
  (Q6_K and Q5_K at u8), max context 46k at `u8` KV; at 71.7k tokens,
  which fits only at `u8:i4` KV, 420 / 13.4 t/s against the IR's 552 /
  16.5 at `u8`. The runtime's per-token int8 activation quantization is
  off for a GGUF-opened model (it flipped a near-tie token; with f16
  activations the greedy output is the native path's byte for byte at
  the same rate). New flags: `--gguf-native` (the 0.4.0 path),
  `--dyn-quant on|off`.
- **0.4.1 lever 1: the K-quant decode kernel on the matrix unit** (DESIGN
  §7.0.2az, plugin patch 0022, `marfrit-openvino +p8` recipe, package not
  built). The quantised integers become f16 bit patterns for the subgroup
  matrix multiply on Xe-HPG (the 16 GiB card's decode launch 509 → 179
  µs); on Xe2 a one-row matrix multiply costs like an eight-row one, so
  the fused path stays; the decode work-group is sized by the
  projection's width on both. The served decode rate on the 24 GB card
  did not move (10.0 against 9.9 t/s at 856 tokens); three readings were
  refuted by measurement and are on the record.

## 0.4.0 — 2026-09-06

Requires `marfrit-openvino 2026.4.0~dev20260821+p7` (patches 0003–0021):
patch 0021 is the K-quant kernel `--gguf` serves through; below `+p7` the
op is unknown to the plugin and a GGUF-opened model cannot serve (the IR
path is unchanged from 0.3.1 and runs on `+p6`). Stage 1 of the 0.4.0
charter ships; what it owes is carried into `docs/milestone-0.4.1.md`
(the rates: decode at bandwidth, the prefill tile's activation reads, the
activation reservation that pins the GGUF arm at chunk 256) and recorded
as items there (the embedding gather from the file, the MTP layer from
the file). Stage 2 (MoE files) and stage 3 (sub-4-bit) stay in the 0.4.0
milestone record as later stages.

- **0.4.0 stage 1: a GGUF opens in process and serves** (DESIGN §7.0.2ay,
  `docs/design-gguf-native.md`). `--gguf FILE` with `--model` naming the
  served IR of the same architecture as the topology template: the
  file's K-quant rows (Q4_K, Q5_K, Q6_K, Q8_0) replace the template's
  projections as u8 constants aliasing the file's map, and plugin patch
  0021 (`marfrit-openvino +p7`, recipe bumped, package not built) decodes
  the super-blocks inside its fully-connected kernel — no unpack at load,
  no reorder at compile. The dense Qwen3.8-27B Q4_K_M scores 10/10 on the
  Prüfstand through the GGUF-opened model on the 24 GB card. Benchmark
  against Intel's own int4 IR export of the same model, same card and
  flags, one process per cell (`u8` KV, one lane, MTP off, the chunk the
  fit's choice — 256 for the GGUF arm, 2048 for the IR): 213 / 9.9 t/s
  prefill / decode at 856 prompt tokens and 173.8 / 8.5 at 71,727,
  against 1,609 / 23.1 and 552 / 16.5 — prefill 3.2× to 7.6× slower,
  decode about 2×. The kernel is the eighth of a measured ladder (one
  lane per output column; decode with a broadcast activation read and a
  K split over four subgroups; prefill on the subgroup matrix multiply
  with the activation tile staged in local memory per work-group) from
  a first version that served at 28.8 / 3.5. The template's AWQ
  activation scales are set to one
  (they compensated weights now raw), its norms are compared with the
  file's (identical), its embedding, GDN state tensors and MTP layer stay.
  Stage 0 beneath it: a GGUF reader, ggml's dequantizers as the host
  reference, a fixture with gguf-py's decoding, exact-equality tests, and
  `tools/gguf_ir_compare.py`, which checks the tensor map and the
  value-head un-reorder on the host.

## 0.3.1 — 2026-09-05

Requires `marfrit-openvino 2026.4.0~dev20260821+p6` (patches 0003–0020)
— the floor moves from `+p4` on the operator's decision:
below `+p6` the mixed `--paged-kv u8:i4` cache is possible but pointless
(prefill at +55 % to +90 % of u8's time, a depth-scaled scratch charge);
at `+p6` it prefills on micro-SDPA, the charge is gone and the depth
ladder is green on both cards. Deployed 2026-09-05 (DESIGN §7.0.2aw):
`+p6` and `arcint 0.3.1-1` on the dev host's two units; the coder serves
it, Prüfstand 10/10 through the deployed endpoint; the dense agent unit's
configured context (155,648 with MTP on, set under 0.2.12's accounting)
was refused by the 0.3.x fit — the MTP layer's KV state and the drafters
are charged since 0.3.0 (§7.0.2ag) and the reservation admits 127,536;
on the operator's decision it now serves `--paged-kv u8:i4` at chunk 512
and 151,552 tokens (§7.0.2ax: 30.5 t/s on a short request; 377 t/s
prefill and 2.2 t/s decode with MTP on at 71.7k tokens, the
`mtp-cycle-wall` defect on the served unit, no fault).

- **Unit and acceptance tests differentiated** (0.3.1's lead item,
  `docs/design-0.3.1-test-ladder.md`): bare `ctest` is the unit set by
  construction; `ARCINT_ACCEPTANCE` registers sixteen enumerated cells
  (`tests/acceptance/cells.json`) that `tests/acceptance/run.py --all` runs,
  failing on any skip or regression not named; references with gates
  derived from the runners' own samples (three gated, nineteen report-only
  as of the fill) and declared expected skips; `docs/release-checklist.md`
  and DESIGN §5.1's row are generated from the enumeration with a drift
  check that runs as a unit test. The first real runs corrected the
  enumeration nine times (six and a schema form in §7.0.2aj, two in
  §7.0.2ak) and are on the record (DESIGN §7.0.2aj–§7.0.2al).
  The package recipe's unit gate covers the whole unit set.
- **Campaigns**: every open defect after 0.3.0 is one document under
  `docs/campaigns/` with the prior art surveyed; the milestone document's
  backlog rows are frozen.
- **Unit tests no longer time their threads** (`turnstile-wall-time`
  closed, DESIGN §7.0.2am): the turnstile cases synchronise on the
  ticket count (`Turnstile::issued()`, test-only) instead of 30/50 ms
  sleeps, shown red with a slowed contender first; `roundtrip.sh`'s
  cancellation check polls for the abort line instead of sleeping 0.5 s.
  `ctest -L unit` twenty times and `roundtrip` forty more (sixty in all)
  green under a continuous parallel build on the aarch64 build host. The
  0.3.1 window's roundtrip flake then reproduced on the x86_64 dev host
  and was measured (DESIGN §7.0.2an): two of the script's four servers
  took ports derived from the first one's (+3, +4), never probed, and a
  derived port can be a previous run's curl source port still in
  TIME-WAIT. Every server now probes its own port; red first with a
  planted listener, green at the density that failed. No served
  behaviour changed.
- **The Prüfstand cell runs from the dev host** (`pruefstand-cell-remote`
  closed, DESIGN §7.0.2ao, `docs/design-pruefstand-cell.md`): the
  acceptance target's one external cell takes its command from the run
  manifest's `pruefstand` key (`-DARCINT_ACCEPTANCE_PRUEFSTAND=<operator
  wrapper>`, empty by default), not from an environment variable; the
  wrapper prints `ACCEPTANCE-METRIC score <n> points` and the cell's
  reference gates it at 10 — the old `score_parse` contract was never
  read. First real run through the cell: 10/10 on the deployed package.
  `run.py --all` on a host with the wrapper configured needs no
  `--allow-skip pruefstand`.
- **Plugin patch 0019, recipe at `+p5`** (`prefill-fallback-tristate`
  closed, DESIGN §7.0.2ap): the MoE per-expert prefill fallback's
  weight-side answer is three-way (no offload tier / device slot / host
  tier); under 0018 a resident-only load with both fast prefill paths
  forced off took the host branch for device weights through a downcast
  of the wrong provider type, dormant in every configuration arcint
  drives. Red first with a new plugin unit test, green with the patch on
  both cards. The `+p5` package is built and not deployed; arcint's
  dependency floor stayed at `+p4` for this patch, since nothing it
  drives reaches the branch (it moves to `+p6` below).
- **Plugin patch 0020, recipe at `+p6`: the u8:i4 prefill price is gone**
  (`u8i4-prefill-price` closed, DESIGN §7.0.2ar–§7.0.2as). At a held
  chunk the format cost +55 % and +90 % of u8's prefill time at 37.7k
  and 71.7k tokens on the 16 GiB card because the mixed stage ran the
  generic paged-attention kernel; 0020 runs it on micro-SDPA with the
  values still four-bit in VRAM — 459 against 457 t/s and 401 against
  398, parity, outputs byte-identical to the generic path's, Prüfstand
  10/10. u8-against-u8:i4 byte-identity does not hold at depth (recorded
  in §7.0.2ar; the invariant is u8:i4 against itself). `+p6` is the
  level to serve u8:i4 at; the package is built (2026-09-05) and not
  deployed.
- **The fit stops charging the generic kernel's prefill scratch from
  `+p6`** (`u8i4-deep-prefill-fault` status, DESIGN §7.0.2at): measured
  with the host VRAM sampler, a 71.7k-token u8:i4 prefill on the 16 GiB
  card consumes ≤ 9 MiB on the patch-0020 plugin against 573 MiB on
  `+p4`'s generic kernel, so a load with eight-bit keys and four-bit
  values on a plugin whose build number names patch level 6 or later
  charges no scratch term and keeps only the measured chunk cap (128).
  Auto-fit at u8:i4 on that card goes from 101,824 to 171,392 tokens; a
  118,454-token prefill ran on that pool with free VRAM flat, no fault
  (the package's libraries on the process's path for the window; nothing
  deployed).
  The detection is the plugin's own build stamp (`marfrit-p<N>`), read
  from the GPU plugin, not the core library. Every other pairing and
  every older plugin keep the belt and the charge.
  The depth ladder then ran against `+p6` on both cards at both
  precisions (DESIGN §7.0.2au): green, u8 prefill unchanged within
  0.1 t/s (one u8 decode reference on the 24 GB card, 20.8 t/s, did not
  reproduce: 45.7, recorded), u8:i4 prefill at 98k tokens 450 / 365 t/s
  on the 24 GB / 16 GiB card against 121 / 170 at `+p4` with the engine of
  that fill — still under u8's 1,026 / 621, consistent with the belt's
  measured chunk cap holding 4-bit values at 128 where u8 runs 2,048;
  the chunk ladder ran the same evening (DESIGN §7.0.2av): with the cap
  off, every chunk from 128 to 2,048 prefilled 118k tokens at u8:i4 on
  `+p6` without a fault on the 16 GiB card (342 → 592 t/s), and 2,048 /
  1,024 on the 24 GB card (780 / 723 t/s). The microkernel path now has
  its own measured cap of 2,048 — the engine's default chunk — so u8:i4
  on `+p6` prefills at the same chunk as u8; the generic path keeps 128.
  The depth ladder at the new default is green on both cards: u8:i4
  prefill 915 / 665 t/s at 98k tokens on the 24 GB / 16 GiB card against
  u8's 1,025 / 621. The ladder cell now prints each server's load banner,
  so the served chunk is on the record.
- Known, open, on the record: one follow-up window had two tier-ON
  processes disagree on the same prompt (§7.0.2ak); a diagnostic rerun did
  not reproduce it (§7.0.2al); the runner now prints every output's hash.
  The u8:i4 deep-prefill fault on the 24 GB card reappeared once, with a
  third deep prefill in one process and a second client on the card
  (§7.0.2aj), and did not reproduce with one prefill per process on a quiet
  card (§7.0.2al).

## 0.3.0 — 2026-09-05

Requires `marfrit-openvino 2026.4.0~dev20260821+p4` (patches 0003–0018),
built and verified 2026-09-04 (the GPU plugin carries
`MOE_CPU_TIER_STATIC_PARTITION` and patch 0017's counters), not yet deployed.
The measurements attributed to patches 0017 and 0018 below were run against
a plugin built from this tree's `patches/` on the dev host, the same source
the package was built from.

### Scope
- M10 (sub-4-bit expert weights) is re-scoped (DESIGN §7.0.2ah): the
  context claim the row was written to buy is discharged by `--paged-kv
  u8:i4` (+28% on both served configurations, §7.0.2y); the per-expert
  GEMM kernel with in-kernel dequant -- bypassing the MoE fusion for
  routing-aware expert execution (GPU LRU cache, compute only the routed
  experts, host miss tier) -- is a new GPU-kernel milestone, backlogged
  to 0.3.1 with its entry criteria in `docs/milestone-0.3.0.md`.
  Sub-4-bit precision is one cache-headroom lever, not a gate.
  No M10 code in this release.

### Release gate
- The §5/§5.1 acceptance set, run on these bits with the built `+p4`
  package's libraries loaded in every process and the runtime string
  checked per process (DESIGN §7.0.2ai has the full record): the coder at
  M9's offload cell (ratio 20, u8:i4, 24 GB card) passes the equivalence
  suite at one and two lanes and the concurrency suite; the coder exactly
  as served (16 GiB card, u8) passes both suites and the acceptance task
  10/10 twice with byte-identical greedy answers; the dense agent (24 GB
  card) passes both suites including the MTP section and, after the
  chunk-1 fix below, the full chunk sweep; the 35B host-tier cell under
  the static partition passes E2 and is byte-identical to tier OFF across
  six processes; the n-gram determinism flake did not reproduce in six
  fresh processes; the coder decodes at 69.2 t/s warm on the 24 GB card
  (the ≥ 60 bar) and 48.0/49.5 on the 16 GiB card. Two things the gate
  found are fixed in this release: the static partition's device-pool
  over-charge (M9, above) and the chunk-1 slice check (Fixed, below). Two
  it found are 0.3.1's: the host tier's prefill under the static
  partition (26.6 vs 87.5 t/s on the second request, every layer on the per-expert fallback) and
  a cold sequence's first requests (loads of 215–585 s, first requests at
  minutes) — `docs/milestone-0.3.0.md`, backlog. The dense 27B does not
  fit the 16 GiB card on this artifact, so §5's old A770 bar for it is
  recorded as not measurable there. Device-free: 409 unit cases (413 with
  the OpenVINO backend, one container-restricted affinity case), the
  64-check round-trip and the lane-accounting stress; the same three
  under UBSan on the aarch64 build host, and under ASan+UBSan on the
  x86_64 dev host with zero sanitizer reports.

### Added
- Plugin patch 0017 (`patches/0017-moe-cpu-tier-readback-decomposition.patch`,
  carried by `marfrit-openvino +p4`): the CPU tier's per-layer readback decomposed
  into counters (topk_id, enqueue, wait, drain, warm/steady split), its
  x/routing-weight destinations moved from pageable memory to `usm_host`, the
  three reads merged into one wait, and two switches
  (`MOE_OTD_READBACK_PROBE`, `MOE_OTD_READBACK_NOHOIST`). MEASURED on the 16
  GiB card at the M14 tier cell (DESIGN §7.0.2af; a 1,198-token prompt, not
  §7.0.2x's 897): the 283 µs on record was the x read into pageable memory
  after the queue had drained on the blocking topk_id read; `usm_host` cuts it
  to 53 µs (about +4% decode); the hoist is a null; the 3.5 ms per layer is
  the tier waiting for the GPU to reach that layer's router, so host-visible
  residency for the decode input (the candidate the M14 design named) is
  retired unbuilt. RETRACTED: the cell's own decode rate (a third of the
  2026-09-02 record) was void -- every process that window ran the plugin's
  own default device pool, not the intended 8 GiB one, because
  `ARCINT_MOE_DEVICE_POOL_BYTES` (renamed at M7) was never exported; the
  expert slots lived in host memory throughout, the same GTT-spill regime the
  2026-09-02 record already prices. The in-build comparisons above are
  unaffected (every arm shared the same wrong pool). REPRODUCED at the true
  pool (solo run, both production units stopped, files pre-read): tier OFF
  9.2/9.4 t/s, tier ON 11.0/15.3, byte-identical to each other -- within the
  run-to-run spread of the 2026-09-02 record (10.4/10.6 / 15.0/15.5); the
  discrepancy is closed.
- `ARCINT_PROFILE_CYCLE=1`: one line per served drafting cycle on the paged
  path naming every segment (propose with its MTP embed/mask/layer/head
  split, verify embed, the forward's index/infer/logits/hidden split, the
  accept loop, the turnstile wait, the cycle wall, block-table
  fragmentation). The served decode line now carries `propose` and `verify`
  as their own terms and subtracts both from `other` (it used to fold the
  whole verify forward of every drafting cycle into `other` unlabelled, and
  never timed the drafter's own forward); the stateful path no longer counts
  the verify forward twice. `GenerationStats::draft_propose_seconds` added.
  No behaviour change; red-first tests in `tests/test_decode_stats.cpp` and
  `tests/test_profile_cycle.cpp`. The owed M11 step profile at depth runs on
  this instrumentation (DESIGN §7.0.2af when measured).
- `--paged-attention-max-partitions N` (default 0, unbounded): engine side
  of plugin patch 0015. The plugin side is patch 0015
  (`patches/0015-paged-attention-bounded-partials.patch`), carried by
  `marfrit-openvino +p3` (built 2026-09-04, not yet deployed), so the bound
  is inert on every plugin level before +p3. Passed to the GPU plugin as its own
  RW config key `PAGED_ATTENTION_MAX_PARTITIONS` when a 4-bit-values load's
  compiled plugin accepts it -- detected by reading the key back before
  compile (an unrecognised-key throw is the ORDINARY case on every
  released plugin today, not a rare failure: this is not the same
  situation as the two known, typed GPU properties this file already reads
  elsewhere, which essentially never throw; logged ("plugin does not carry
  the bound; scratch term stays depth-scaled") and N is ignored, the load
  proceeds exactly as it does today) rather than the
  VALUE_CACHE_PRECISION pattern of setting-and-letting-compile-fail, since
  the default (0, no bound requested) must never refuse a load against an
  unpatched plugin. A compile failure with the key accepted names
  PAGED_ATTENTION_MAX_PARTITIONS explicitly now (and the compound case,
  together with an accepted VALUE_CACHE_PRECISION, names both rather than
  guessing which the plugin actually rejected) -- an earlier version of
  this catch could misattribute that failure to VALUE_CACHE_PRECISION
  alone. DETECTION CONTRACT: `element_bytes` follows the RW bound key's
  own acceptance directly, not a second probe -- a plugin exposing
  `PAGED_ATTENTION_MAX_PARTITIONS` carries the f16 host-sizing fix too,
  both ship together in patch 0015; a plugin with the key but without the
  sizing fix would be under-charged by half (4-byte elements priced as
  2-byte), and no such plugin exists in this series. (A round of review
  tried a second, independent read-only key for this and retracted it: the
  plugin implementer keeps 0015 as one unit and will not carry a separate
  key.) The plugin declares `PAGED_ATTENTION_MAX_PARTITIONS` as
  `Property<size_t, RW>`; the value handed to the compile-time property
  map is now cast to `size_t` explicitly (`cfg.paged_attention_max_
  partitions` is `int`, and an `int` payload inside `ov::Any` can fail
  this plugin's own typed read-back where the same bit pattern read as
  `size_t` succeeds -- the device run that accepted this property predates
  the explicit cast, so its success is not evidence an `int` payload is
  safe on a future plugin build).

  UPGRADE NOTE: this plugin level changes the GPU model-cache blob schema
  -- 0015 inserts an option into a positionally-serialised property list --
  so clear the GPU model cache (`--cache-dir`, if set) when upgrading to a
  plugin level carrying patch 0015. (This engine build itself always
  compiles with `ov::cache_dir("")`, i.e. the blob cache is off for the
  paged graph regardless -- see backend_ov.cpp -- so this note is for any
  operator-set `--cache-dir` on a non-paged path sharing the same plugin
  install.)

  `exec/fit.h`'s packed-4-bit-values scratch term (`packed_values_prefill_
  scratch_bytes`, `prefill_chunk_cap_for_packed_values`) is generalized to
  take `partitions` and `element_bytes` directly instead of deriving
  `ceil(n_ctx/256)` and hardcoding 4 bytes unconditionally -- `_ex`
  variants carry the new parameters, and the old signatures are thin
  wrappers reproducing today's unbounded, 4-byte behaviour byte for byte
  (regression-tested directly against the already-established fixtures).
  A second additive term joins tmp_out: exp_sums + max_logits, two f32
  buffers (`2 x chunk x heads x 4 B x partitions`, NOT scaled by the 1.5x
  margin -- that margin covers tmp_out's own measured resize alone),
  charged in both arms. When the plugin accepts the bound key: partitions
  = `min(ceil(n_ctx/256), N)` when N > 0, else unbounded. Bounded, the
  whole term (tmp_out + the exp/max pair, at the bound) is a FLAT amount
  once served depth passes a small, fixed partition count (8,192 tokens at
  N = 32) instead of scaling with `n_ctx` forever -- the reservation still
  always charges the 1.5x margin over the buffer's own true size (nothing
  here is "exact" to the byte; what changes is that the MARGINED value
  stops growing past the bound) -- and, because the buffer is per infer
  request rather than per compiled model, the flat charge is multiplied by
  `lanes` explicitly (an earlier version of this term charged it once
  regardless of lane count). The belt (`prefill_chunk_cap_for_packed_
  values`) is generalized the same way and now prices the SAME bounded
  buffer the term charges at both call sites (the fit's own climb and the
  post-Phase-E belt call), or it would halve the chunk for a buffer that no
  longer exists at that size.

  Worked example (N = 32, n_ctx 171,312, chunk 128, the coder's
  16-query-head/256-head_dim shape, one lane): tmp_out alone, bounded --
  32 partitions x 128 x 16 x 256 x 2 = 32 MiB, x1.5 = 48 MiB -- against the
  UNBOUNDED path's tmp_out at the same depth, 1,340 MiB before the 1.5x
  margin and 1.96 GiB after it; comfortably under the 512 MiB belt proxy
  budget at chunk 128 either way the bounded arm counts it, so the fixed
  point never needs the belt to shrink chunk at all (an engineered
  fixture, tmp_out + exp/max together: 1,227,936 tokens/chunk 32 unbounded
  -> 1,643,200 tokens/chunk 128 bounded, same budget). Logged at load when
  the key is accepted: `"4-bit values: plugin bounds attention partials at
  N (f16 partials); scratch term X MiB at chunk C"` when N > 0,
  `"...plugin carries the bound key; N = 0 leaves partials unbounded (f16
  partials)..."` when N = 0 (an earlier version read "bounds attention
  partials at 0," which is not what N = 0 means). Key absent: verified
  byte-for-byte identical to the pre-0015 unbounded path (the engine's own
  arithmetic -- the bound is inert on every plugin level before
  `marfrit-openvino +p3`, which carries patch 0015). The design note's own §B recon -- the
  plugin's mixed-stage buffer is already f16 in the kernel, only the
  host-side sizing hardcodes 4-byte elements -- is read from the plugin
  source, not measured; nothing in this engine-side change measures it
  either, only prices what the note claims.

  MEASURED (2026-09-03, 16 GiB card, coder, u8:i4, the patched plugin
  under device test, `--paged-attention-max-partitions 32`): auto-fit
  lands at n_ctx 165,680 with chunk 128, 48.5 MiB of scratch charged --
  against 101,824 at chunk 64 unbounded on the same card, same binary. An
  8,417-token and a 17,126-token prompt both prefill and decode. A longer
  prompt run is still under investigation (a host-side crash, not a memory
  fault) -- 165,680 is NOT yet confirmed usable at that full depth;
  report it as measured-so-far, not as a cleared ceiling.

### Fixed
- `--prefill-chunk 1` on an artifact with an MTP head refused at load
  ("logits slice did not take: 1 row(s) for a 1-token forward ... the token
  axis is not where the slice assumed"). The load-time check that verifies
  the logits slice runs a probe forward of `--prefill-chunk` tokens and
  expected the slice's full row count (2 for MTP's verifier) from it; a
  forward cannot return more rows than it was given tokens, and every
  serve-time read indexes by the tensor's actual row count, so the
  configuration served correctly and only the check was wrong -- and it
  blamed the wrong thing. The expectation is now `min(slice rows, probe
  tokens)` (`logits_slice_rows_expected` in `exec/fit.h`, red-first in
  `tests/test_fit.cpp`); chunk 1 with MTP loads and logs "logits slice
  verified: 1 row(s) for a 1-token forward (the slice keeps the last 2)".
  Found by the 0.3.0 release gate, where it aborted the equivalence suite's
  chunk sweep on the dense agent (DESIGN §7.0.2ai). Not a served
  configuration.
- After the tag, test-only: the affinity pin unit test pinned to CPU 0 by
  literal and failed on a package-build host whose cpuset excludes it
  (`tests/test_affinity.cpp`); it pins to the first allowed core. The 0.3.0
  package is built from that commit, whose engine sources are the tag's.
- Drafters at depth (DESIGN §7.0.2ag). Two defects, both measured on the
  dense 27B agent artifact on the 24 GB card. (1) Zero acceptance past
  65,504 tokens for MTP and DFlash alike: both drafter graphs compute their
  rotary in-graph from the position parameter and ran under the plugin's
  default f16 precision, where the absolute position overflows; the base's
  own rotary survives because its position chain is ShapeOf-derived and stays
  f32. Fixed by marking each drafter's rotary subgraph to stay f32 after
  read_model (16 nodes in the MTP layer, 6 in DFlash; `ARCINT_DRAFT_ROPE_F16=1`
  disables it for the A/B; `ARCINT_DRAFT_F32=1` compiles the whole drafter
  f32 as the coarse discriminator). MEASURED: 60k → 70k tokens was 78% → 0%
  accepted before; with the fix 80.5% (MTP) and 27.5% (DFlash) at 70k, 90.8%
  and 40.6% at 76k, output byte-identical to plain decoding. (2) The MTP
  layer's own unpaged KV state (8 KiB per token) was not charged by the
  reservation, so the MTP arm sat at the card's ceiling at depth and its
  verify was bimodal (441–1,754 ms); charged now as a per-token term next to
  the drafters' weights on the reservation line (n_ctx admitted 155,488 →
  127,536 on that card), verify 157–298 ms. Decision input: DFlash decodes at
  18.8 t/s at 76k against plain 15.3 and 6.0 at 8.9k; MTP never beats plain on
  this artifact (7.3 at 8.9k, 4.9 at 76k with every draft accepted) — the §8
  depth-gated drafter decision now has its numbers.
- `--moe-cpu-tier` refuses `--prefix-cache-mib > 0` at load (loud, in the
  refusal ladder) unless the plugin reports a static residency partition
  (patch 0018, `MOE_CPU_TIER_STATIC_PARTITION`). The M9 equivalence gates on
  the offloaded path (24 GB card, `marfrit-openvino +p3`): the coder at `--offload-ratio 20
  --paged-kv u8:i4` passes every equivalence and concurrency check; the 35B
  at `--offload-ratio 50 --moe-cpu-tier` passes concurrency and every
  equivalence check but one, deterministically (3 of 3): a continuation
  restored from the prefix cache forks from the cold run on one token about
  140 characters in. Diagnosis (DESIGN §7.0.2ae): the host tier's expert LRU
  residency is process-global and selects device-f16 versus host-f32
  arithmetic, which are not bit-equal, so greedy output depends on the
  process's request history -- a violation of §3.4 as written. This
  refusal removes only the cross-restore axis; §3.4 stays violated with the
  tier on until the plugin's served host/device split is actually the
  static, history-independent partition patch 0018 defines -- which is now
  checkable at load instead of assumed, the combination fails loud. Five
  red-first tests in `tests/test_config.cpp`: one parse-level test
  confirming `--moe-cpu-tier`/`--prefix-cache-mib` are accepted together at
  parse time (the refusal moved to load time, where the static-partition
  fact is actually knowable), plus `tier_prefix_cache_decision`'s own four
  corners (tier off; no cache; tier and cache without a static partition;
  tier and cache with one).
  Patch 0018 now exists (13 files; F1, a bit-equal host kernel, was
  retired by review as impractical, see DESIGN §7.0.2ae's update for the
  mechanism reason). Five load-time bugs surfaced and were fixed before the
  allow branch could be trusted, none a numerics problem: the device-pool
  sizing probe and the prefill per-expert fallback path both assumed a slot
  could always be evicted or acquired, which the static partition's 100%-pinned
  pool makes false; the refusal gate itself queried
  `MOE_CPU_TIER_STATIC_PARTITION` on the wrong object (`core_`, before
  compile, which always throws for this key) instead of the compiled model
  (after compile, where the plugin actually answers it); `ARCINT_FIT_SLOT_BYTES`
  (an experiment-only override of the device-pool sizing) could bypass that
  refusal entirely, fail-open on the exact gate this section exists to
  guarantee -- the refusal is hoisted out of the sizing branch, and a static
  partition that priced its device pool at zero bytes now refuses instead of
  undercharging the budget; and the property
  itself, found in review after the first passing gate run, never checked
  whether the tier was even on, so it reported the F2 rule "in effect" for
  every load regardless -- full detail in DESIGN §7.0.2ae's update and the
  patch's own header. With all five fixed, `tests/equivalence/run.sh`
  was run for real against `--moe-cpu-tier --prefix-cache-mib 4096
  --kv-block-size 32` on the 24 GB card: **the continuation-restore check
  passes.** The allow branch is verified on real hardware, not asserted.
  The 0.3.0 release gate then found a sixth, on the 16 GiB card: under the
  static partition the device slot pool was charged at its full analytic
  size (7.50 GiB) and the 35B tier-ON cell refused to load, where the
  driver keeps that pool host-mapped and the LRU probe reads 0.11 GiB of
  VRAM for it. The plateau probe now runs under the static partition too
  (nothing evicts once the prefill fallback is fixed), the analytic figure
  is only the fallback when the probe throws and is logged beside the
  probe's reading as a cross-check, and the zero-byte refusal applies to
  the fallback alone (DESIGN §7.0.2ai; the reservation line reads
  `source: probe-static`).
  One unrelated check in the same run flaked (`speculative decoding is
  deterministic across runs`, an n-gram drafter with no MoE routing
  involved) -- passed in an earlier clean run of the same suite, failed in
  this one; re-run at the 0.3.0 release gate as six fresh processes on the
  tier configuration, six identical outputs -- one failure in about nine
  runs on the record, not reproduced, kept as a rare event rather than
  a mechanism (DESIGN §7.0.2ai).

- Activations charged at the wrong chunk could refuse an explicit --n-ctx
  that auto-fit itself would adopt for the identical request. MEASURED
  (unpatched plugin, coder, u8:i4): --n-ctx omitted adopts 101,824 at belt
  chunk 64; the SAME 101,824 given explicitly was refused. Two rounds of
  fix, the first retracted: a "re-probe activations at the smaller served
  chunk" attempt could not work -- this file's own record is that the
  plugin's intermediate pool grows to the largest shape it has ever seen
  and never shrinks, so a probe taken after a bigger one returns the
  STALE, bigger reading regardless of what chunk is asked for next, and
  the card, on that binary, still refused the identical request a second
  time. The actual fix determines the SERVED CHUNK before the one real
  activation probe ever runs, so it is only ever taken at the chunk that
  will actually be served: an explicit --n-ctx's served chunk is a PURE
  function of the requested depth (the belt reads only depth and
  geometry, never activations or budget), computed with no GPU call at
  all -- via the new `fit_context_packed_values_at_depth` (fit.h), an
  exact, no-search evaluation at a known depth.

  RETRACTED (round-10 review, a REAL defect this repository's own record
  keeps rather than silently editing away, per DESIGN §7.0.1): an earlier
  version of this same fix claimed auto-fit could use the identical
  `fit_context_packed_values_at_depth` call, evaluated at `wanted` (the
  artifact's own train maximum) -- "BOTH paths call the SAME new
  primitive... with no search and no activation estimate." False:
  `wanted` is an upper bound to search FROM, not auto-fit's own served
  depth, and evaluating the belt there gives the smallest, most
  conservative chunk possible. Measured on the card's own constants:
  `wanted` = 262,144 evaluates to chunk 32, while the depth auto-fit
  actually adopts (103,040, well short of the train maximum once weights,
  activations and margin are accounted for) only needs chunk 64 -- an
  explicit request for that SAME 103,040, evaluated in full at its own
  depth, priced chunk 64 and admitted it, while auto-fit -- pricing chunk
  32 the whole time -- served a different, more expensive reservation for
  the identical depth. The corrected design: `fit_context_packed_values_
  at_depth` at `wanted` remains step one, the conservative ceiling the
  one real activation probe must not explore past; auto-fit's own served
  chunk then comes from running `fit_context_packed_values` (the belt's
  own chunk-driven fixed-point SEARCH, unchanged, seeded from the
  operator's own requested/default chunk) to find the depth D* it
  actually adopts, confirmed by evaluating `fit_context_packed_values_at_
  depth` AT D* -- the same primitive the explicit path uses. When the
  search's served chunk is bigger than what the ceiling-bounded probe
  measured activations at, the engine re-probes activations UPWARD at the
  bigger chunk and re-runs the search (valid, unlike the round-7 defect
  below: the plugin's pool only ever grows to the largest shape it has
  seen, so a probe at a BIGGER chunk than before is a real measurement,
  not a stale downward re-read) -- bounded to terminate in a handful of
  rounds, since the served chunk only grows and is capped above by the
  operator's own requested chunk. New tests drive the real search and the
  real at_depth call directly (not two calls to the same function, and
  not a locally-modelled slack) and assert the served chunk is 64, not
  32, at the card's own weights/total/margin constants WITH a specific
  engineered activation figure of 1,200 MiB (this repository's own
  invented number, not a card reading -- the "64" result depends on
  which activation level is chosen, not on the card constants alone; a
  second activation level, 1,800 MiB, in the same test settles at chunk
  128 instead) (`tests/test_fit.cpp`).

  (An intermediate design that DID estimate activations analytically, to
  drive a chunk-ceiling SEARCH for auto-fit, was tried and retracted in
  an earlier round: it failed open when the estimate left no budget at
  all, and even fixed, the belt's own "return the floor chunk even if it
  does not truly fit" behaviour let the search wander to chunks and
  depths several times too deep when checked against the card's own
  constants -- see fit_context_packed_values_at_depth's own retraction
  comment in fit.h for the numbers.)

  A THIRD card refusal, after this fix, surfaced a separate, smaller gap:
  the fit-level admissibility check (`depth <= max_ctx`) is necessary but
  not sufficient -- Phase E's real allocation can still overshoot the
  analytic prediction by a small amount (measured: a 10 MiB, 0.07%
  shortfall for an explicit request equal to what auto-fit itself adopted
  after ITS OWN Phase E trim gave it that margin for free). One KV page of
  slack is now subtracted from `max_ctx` before EITHER path's
  admissibility check, so the auto-fit depth this produces is admissible
  again if resubmitted as an explicit request for the same depth -- proved
  with a fixture that runs exactly that round trip (`tests/test_fit.cpp`).
  Round-10 review, finding 5: `fit.admissible` itself was still computed
  from the PRE-slack max_ctx, so a fit landing exactly at the 4,096-token
  floor could report admissible while the slack-adjusted depth it goes on
  to adopt (4,064) is actually below that floor; `fit.admissible` is now
  recomputed against the same slack-adjusted figure every other check in
  the load path reads.
  Also fixed: the load-time detail log's "per token" figure read a FitTerm
  member that `fit_context_packed_values_at_depth` always leaves 0 (an
  exact-at-one-depth evaluation has no per-token slope to report), so it
  printed "per token 0.0 KiB" on every explicit-n_ctx 4-bit-values load; it
  now computes and prints the per-token rate at the served chunk directly,
  labelled INFORMATIONAL (round-10 review, finding 7) rather than "per
  token" -- it does not, in general, reconstruct the printed MiB figure by
  multiplying against the served depth (the charge is priced at the
  budget ceiling, the rate at whichever chunk was actually served, and the
  bounded arm has no per-token slope of its own charge at all). The same
  detail line's "for n_ctx" field used to print the raw, unclamped budget
  ceiling (`max_ctx`) rather than what the load actually goes on to serve
  -- a 24 GB-card trace showed "n_ctx 929456" on a load whose adopted
  depth was orders of magnitude smaller (bounded-path review) -- now
  `min(wanted, max_ctx)`. Also (round-10 review, finding 4): Phase B's
  own expert-slot-pool plateau probe (`--offload-ratio > 0` only) ran at
  a fixed 128-token floor regardless of the packed-values belt's own
  ceiling, so it could itself already exceed the served chunk the same
  way the activation climb's floor probe was fixed for in an earlier
  round; both probes now share one floor, bounded by the belt's ceiling.
  None of this round's fixes are independently re-measured on a card (no
  ssh); the underlying arithmetic is pinned with engineered fixtures in
  `tests/test_fit.cpp` (`fit_context` itself is unchanged throughout; the
  defect and every correction live in backend_ov.cpp's GPU-measurement
  orchestration and fit.h's new exact-at-depth primitive).
- The packed-4-bit-values belt's own `fits()` check compared the RAW,
  unmargined proxy buffer size against its 512 MiB budget, while the
  reservation actually charges 1.5x that plus the exp_sums/max_logits
  pair -- a bounded-plugin run (chunk 2048, N = 32) showed the belt
  reporting "fits exactly at 512 MiB" while the actual charge was 776 MiB,
  50%+ over budget. A first fix priced the SAME margined formula the
  reservation charges inside `fits()` too.

  RETRACTED in the same release (a REAL defect this repository's own
  record keeps rather than silently editing away, per DESIGN §7.0.1): the
  512 MiB budget constant was calibrated against the RAW proxy (chunk 64
  measured PASSING at n_ctx ~119k, chunk 128 measured FAULTING there),
  not against the margined formula the fix above substituted in --
  margining `fits()` moved the belt off that calibration and made it
  actively WRONG in the direction that matters: `at_depth(101,824)` (an
  explicit request at that depth) now computed chunk 32, while the card
  itself measured and SERVED chunk 64 at that exact depth. `fits()` is
  restored to the RAW proxy the 512 MiB budget was actually calibrated
  against; the 1.5x margin (and the exp_sums/max_logits pair) stay
  exactly where they always were -- in the CHARGED term, not the belt's
  own chunk-choice predicate. The 50%+-over-budget measurement that
  prompted the first fix was real; fixing it needs a separately
  re-measured budget constant for the margined case, which this round
  does not have, not folding margin into a predicate calibrated without
  it.

  Also added, and NOT retracted: a hard, `kMaxMeasuredPackedValuesChunk`
  = 128-token ceiling applied AFTER the budget-based shrink, independent
  of whichever budget predicate is active -- chunk 2048 (the operator's
  own `--prefill-chunk` default) has never been validated on any plugin
  or card for this scratch path at all, so the budget math alone (raw or
  margined) is not sufficient to stop the belt from picking an
  unvalidated chunk when the budget happens to allow one that large. In
  practice, WHEN the belt is active: an explicit `--prefill-chunk` above
  128 under 4-bit paged VALUES is reduced at least to 128 (the largest
  chunk this repository's own record has a passing card measurement
  for), even at a shallow served depth where the RAW budget check alone
  would have left it unchanged. This is NOT unconditional --
  `ARCINT_PREFILL_CHUNK_CAP=off` disables the belt (and this cap with
  it) entirely; an earlier version of this entry said "is reduced to
  128" without that qualifier, which reads as if the cap always applies
  -- corrected here rather than silently, per this file's own
  convention. The load-time log, at the point the chunk is actually
  decided (see the retraction below), names which of three limits
  actually bit -- "budget" (the belt's own 512 MiB proxy shrank it to
  something that fits), "bound" (the budget-driven halving ladder ran
  all the way down to the KV block floor and STILL does not fit -- the
  floor is served anyway, not a refusal), or "measured cap" (the
  128-token ceiling fired after the other two left something bigger) --
  instead of a single "prefill chunk X -> Y" line that left an operator
  guessing which of the three actually moved the number.

  RETRACTED history (three rounds, kept on the record rather than
  silently corrected, per DESIGN §7.0.1): (1) the measurement switch
  (`ARCINT_PREFILL_CHUNK_CAP=off`) was, for a time, a NO-OP on the
  auto-fit path -- the served-chunk ceiling that bounds the one real
  activation probe applied the belt UNCONDITIONALLY regardless of the
  switch, and the served-chunk seed separately re-applied the 128-token
  cap unconditionally too, so a load run with the switch set logged "the
  belt is disabled for this load" and then served chunk 128 anyway;
  fixed by gating both on the switch. (2) The reduction log above used
  to sit at the Phase E belt call site (after --n-ctx clamping and the
  auto-fit trim/replay) -- but by the time that site runs, the served
  chunk is already the fixed point the search or the explicit
  evaluation settled on, and that site's own belt call can only ever
  reproduce the SAME value (the belt never raises its output past its
  capped input, and every path to the final served depth only ever
  lowers it from the depth the term was priced at), so the log there was
  UNREACHABLE; moved to where the chunk is actually decided. (3) The
  explicit --n-ctx path had the SAME "switch is a no-op" bug a third
  time: the at-depth evaluation that path uses had no way to disable the
  belt at all, so the switch was ignored there even after (1) fixed the
  auto-fit path -- fixed by giving `fit_context_packed_values_at_depth`
  the same belt-disable parameter the auto-fit search already had.
  Separately (not a retraction, a related correctness fix): the search's
  own 8-round exhaustion fallback used to re-seed its final evaluation
  from the operator's full requested chunk, which could converge to a
  chunk bigger than any chunk activations were ever actually probed at
  (an under-reservation risk); it now re-seeds from the last chunk
  actually probed, bounding the result by construction rather than by a
  post-hoc clamp. (4) A FOURTH round on this same switch, found only
  once the first three were fixed and the switch could finally reach a
  real card: `ARCINT_PREFILL_CHUNK_CAP=off --n-ctx 101824
  --prefill-chunk 128` was still REFUSED -- "prefill scratch charged
  1200.2 MiB at chunk 128 ... admits 32256" -- the switch correctly
  bypassed the belt and the measured cap, but `fit_context_packed_
  values`/`_at_depth` still charged a real, depth-scaled term at whatever
  chunk that left, and the charge alone was enough to refuse the load
  before the plugin's own kernel ever ran a prefill at that chunk. A
  switch whose purpose is reproducing the plugin's OWN fault line cannot
  do that if this repository's own budget math refuses the load first.
  `belt_enabled=false` (both fit.h primitives) is now a FULL bypass: no
  belt, no cap, AND no scratch term (charged 0) -- `chunk` still pins at
  the requested one (so the load still serves what the operator asked
  for, unclamped), but nothing is subtracted from the budget for it, so
  whatever admits or refuses past this point is Phase E's own real,
  on-card allocation.

  Also fixed, same round: the "prefill scratch charged ... for n_ctx N"
  detail log printed `min(wanted, max_ctx)` for its depth field, which
  reads fine when a request is admitted but collapses to a misleading
  "n_ctx 0" in the refuse case -- the SAME card trace above showed
  "for n_ctx 0" on a load refusing a 101,824-token request, which reads
  as "serving an empty context," not "refusing this request." Prints
  the REQUESTED depth (`wanted`) and what the reservation ADMITS
  (`max_ctx`) separately now: "for requested n_ctx 101824 (admits 0)"
  says plainly that the request is being refused.
- `--prefill-chunk` under 4-bit paged VALUES: an engine-side belt
  (`exec/fit.h`'s `prefill_chunk_cap_for_packed_values`) now lowers the
  served chunk from the SERVED pool depth (after --n-ctx clamping,
  --prefix-cache-reserve and the auto-fit replay/trim all run) whenever the
  requested paged-KV value precision is 4-bit -- the class of load the
  "Known defects" `--paged-kv u8:i4` entry below describes. Empirical, not
  a derived mechanism: a proxy formula (chunk x query heads x head_dim x
  4 bytes x ceil(depth/256), a 512 MiB budget) is chosen so that the
  budget yields the chunk measured to pass at the deepest fault (64 at
  119,074 tokens, where 128 faults; 128 passes at 71,689 and 512 at
  35,227, so the proxy is a yardstick, not a threshold); query heads come from the artifact's own
  `num_attention_heads` (GQA-correct -- an earlier version of this fix read
  `num_key_value_heads` first, which undercounts the plugin's own
  query-head-sized buffer 8x on this family and never actually fired the
  cap). Never raises the chunk, never touches u8/f16, floors to
  `--kv-block-size`. Measured on the card (16 GiB-class, coder, u8:i4, the
  171,312-token auto-fit): the belt lowers the chunk 128 -> 32 and the
  119,074-token prompt that faulted at chunk 128 prefills in 705 s
  (169 t/s) and decodes; the root cause in the plugin stays open, so the
  "Known defects" entry below stays as a disclosure of the fault line. Known
  residual: the activation reservation is probed at the PRE-cap chunk (the
  auto-fit climb runs before this belt does), so when the belt fires the
  reservation over-charges activations for a chunk larger than what is
  actually served -- conservative, never unsafe; `/status` reports
  `activation_bytes` (pre-cap) and `prefill_chunk` (post-cap) side by side
  rather than reconciling them. Measured cost (16 GiB-class card, coder,
  u8:i4, n_ctx 131,072, 8,417-token prompt): 495 t/s prefill at chunk 128,
  437 at 64 (-12%), 440 at 32 -- chunk 128 only fits the 512 MiB proxy
  budget up to n_ctx 65,536 (the proxy scales with pool depth, not prompt
  length), so every deeper u8:i4 pool pays this price even on short
  prompts.
  `ARCINT_PREFILL_CHUNK_CAP=off` keeps the requested chunk for
  measuring the fault line (logged loudly; measurement only).
- The reservation itself now charges the packed-4-bit-values prefill
  scratch buffer the belt above only caps -- consistent with (16 GiB card,
  coder, u8:i4, host-side VRAM allocator sampled every 2 s) the same
  mixed-stage attention buffer the belt targets (the sampler measured
  aggregate free VRAM against a proxy formula, not a direct trace of that
  one buffer): it does not exist at past 0, where the activation probe
  runs, so the pre-fix reservation never charged it, and a 171,312-token
  auto-fit pool ran free VRAM to 0 MiB during a 119,074-token prefill
  (`xe: VM worker error: -12`, `exec queue reset detected`,
  `CL_OUT_OF_RESOURCES`) while a 131,072-token pool passed the same prompt
  with 492 MiB to spare. `exec/fit.h`'s `packed_values_prefill_scratch_
  bytes` prices the buffer at the SERVED chunk and depth, x1.5 for the
  measured overlap bound -- the same VRAM sampler shows the buffer held for
  ~0.9x of the whole 119,074-token prefill (round up to 1.0x); at the
  resize itself free VRAM traced 60 -> 562 -> 56 MiB, a RELEASE then a
  REALLOCATE (the old-size buffer dropped, then the new, larger one
  committed), not two buffers held at once, so the resize's own peak stays
  at or below that same ~1.0x rather than adding to it; 1.5x is margin
  ABOVE that observed <=1.0x peak. An earlier version of this term charged
  an unmeasured 2x (a full second copy) before the sampler data was read,
  and is retracted to 1.5x here -- and `fit_context_packed_values` folds it
  into the auto-fit climb as a per-token term (12 KiB/token at chunk 128
  for the coder's 16 query-head/256-head_dim shape, more than the
  8.8 KiB/token u8:i4 KV itself; 6 KiB/token at chunk 64, the belt's own
  choice at this depth) plus a one-partition fixed margin -- charged only
  when the requested paged-KV value precision is 4-bit, at whatever chunk
  the belt (`prefill_chunk_cap_for_packed_values`) would pick for each
  candidate depth tried, so the term and the belt never disagree about
  which chunk is being priced -- clamped to the chunk the term was
  actually priced at at the belt's OWN call site after Phase E (round-2
  review, F1: every path to the served depth only ever lowers it, and the
  belt is non-increasing in depth, so a trim crossing one of the belt's own
  step boundaries could otherwise hand back a chunk larger than the one
  priced -- measured shape: max_ctx 131,104 prices chunk 32, Phase E trims
  one page to 131,072, and the belt asked fresh from the unclamped
  requested chunk would pick 64, a ~383 MiB shortfall against the charged
  term). `ARCINT_PREFILL_CHUNK_CAP=off` prices the uncapped requested chunk
  instead, matching the belt's own disablement for that switch. Logged at
  load ("4-bit values: prefill scratch charged ... at chunk ... for
  n_ctx ... (per token ... + KV ...)") and folded into the one-line
  reservation summary ("+ prefill scratch N GiB (4-bit values, chunk C)").
  Deliberately EXCLUDED from the allocation-time audit's `predicted_total`
  (round-2 review, F4): that figure is what should already be resident the
  instant the KV pool is allocated, and the scratch buffer is not -- it
  grows later, once the first real prefill runs past this point in the
  load -- so including it there made the "deferred commit" log fire on
  every single 4-bit-values load, unconditionally, calling a buffer that
  had not been allocated yet a deferred commit of something that should
  already be there. Phase E's own acceptance ceiling (round-3 review,
  finding 2) is now `total - margin - scratch term`, the scratch term
  re-derived every pass at that pass's own served depth -- so a 4-bit-
  values load can now log "reservation overshoot ... correcting" and trim
  n_ctx, or an explicit --n-ctx can be refused, in a case where the
  PREVIOUS binary (ceiling = `total - margin` alone, not holding the term
  back at all) served silently and left the scratch buffer's own later
  allocation to find whatever was left over. The deferred-commit
  comparison (`observed < predicted_total`, just above) still excludes the
  term -- that check is unchanged and asks a different question ("is it
  resident yet", not "will there be room").

  MEASURED (2026-09-03, 16 GiB card, coder, u8:i4, auto-fit -- this
  milestone's own binary, BEFORE the Phase E ceiling narrowed for the
  scratch term above): the fit lands at n_ctx 101,984 with the belt at
  chunk 64, `"prefill scratch charged 599.1 MiB at chunk 64 for n_ctx
  101984 (per token 6.0 KiB + KV 8.8 KiB)"` -- BELOW the same card's own u8
  auto-fit of 133,456 (M8, §7.0.2 table). u8:i4 no longer widens the
  auto-fit context over plain u8 for this shape once the scratch buffer is
  fully charged; it still wins on KV bytes/token in isolation, but
  auto-fit is what an operator without an explicit --n-ctx actually gets.
  (An earlier estimate in this entry, before the term's chunk-clamp fix
  above landed and before this card run, said 127,680 tokens at chunk 32 --
  wrong on both counts: 127,680 is not even a fixed point of the belt
  (128 -> 72,320 -> belt 64 -> 6 KiB/token -> ~101,728 -> belt 64 again),
  and the measured figure supersedes it.) Verified at that depth with the
  host's VRAM allocator sampled every two seconds: a 97,727-token prompt
  prefills (443 s, 220 t/s) with a free-VRAM floor of 818 MiB, where the
  uncharged 171,312 pool reached 0 MiB and faulted -- MEASURED BEFORE THE
  CEILING NARROWED; the ceiling fix above can only pull the adopted n_ctx
  down further (or refuse where it used to adopt), never up, so 101,984
  and everything verified against it here are an upper bound, not the
  current number. Re-measured below.
  Re-measured with the narrowed ceiling (same card, same prompt): the overshoot correction fires once at load and the served depth is n_ctx 101,824 (10 pages fewer); the 97,727-token prompt prefills in 442 s (221 t/s) with a free-VRAM floor of 814 MiB, no driver fault.
- The DFlash2 drafter past 2,048 tokens: plugin patch 0014 lets an Assign
  adopt a same-type, same-rank output layout instead of asserting (the
  served head now drafts at 17k-token prompts and through 3,000-token
  decodes); the export's state trim takes a runtime slice start and the
  export tool gained `--compress int4` with the recipe verified
  byte-identical against the served head; the engine's drafter disable is
  per lane and re-armed on the next request, with a feed cap one row below
  the window for plugins without 0014.

### Dependencies
- `marfrit-openvino +p3`: three new plugin patches (0014–0016) on the same
  upstream commit; the runtime reports `...-marfrit-p3`. Patch 0014 is the
  DFlash2 Assign-layout fix above; 0015 is the paged-attention bounded
  partials and f16 host-sizing fix behind `--paged-attention-max-partitions`,
  plus the argument rebind fix (the implementation records the identity of
  every intermediate its kernel arguments were bound to and forces a
  rebind when any changes, closing a use-after-free that appears only
  once the bound above makes the buffer's size plateau); 0016 sizes the
  paged-attention intermediate buffers from the current call instead of
  the previous one, a stale-count hardening on top of 0015's corrected
  buffers. Patches 0001 and 0002 remain deliberately unapplied.
- `marfrit-openvino +p4`: two more plugin patches (0017–0018) on the same
  upstream commit; the runtime reports `...-marfrit-p4`. 0017 is the host
  tier's readback decomposition (counters, `usm_host` destinations, one
  wait); 0018 is the static expert-residency partition that closes §3.4
  with the tier on, plus its own two load-time fixes (the refusal gate read
  the partition property on the wrong object; the property's default never
  checked whether the tier was on). Built and verified (the GPU plugin
  carries `MOE_CPU_TIER_STATIC_PARTITION` and 0017's counters), not yet
  installed anywhere. The arcint package's own dependency on it is now a
  floor on the patch level capped at the next nightly (`>= +p4-1`,
  `<< 2026.4.0~dev20260822`) instead of an exact pin -- the exact pin made
  apt remove arcint when the runtime was upgraded to +p3 on 2026-09-04;
  the ABI is the nightly, not the patch level.

### Known defects in 0.2.13 (found by the long-context window, 2026-09-03), and their status at 0.3.0
- **Closed in 0.3.0** (`DESIGN.md` §7.0.2ag): the zero acceptance was an
  f16 position overflow at 65,504 tokens in the drafters' rotary
  subgraphs, now kept at f32; DFlash beats plain at 77k tokens (18.8 vs
  15.3 t/s, 40.6% accepted, about 4.4 tokens per cycle). As recorded at
  0.2.13: `--dflash` at depth: on the same card and model the DFlash2 drafter
  reaches 1.69 / 1.43 / 1.00 tokens per cycle at 8.9k / 37.7k / 76k tokens
  and decodes below plain at each (19.8 vs 22.3, 11.0 vs 19.9, 5.3 vs 16.3
  t/s); the zero acceptance at 76k is not yet explained. Serve deep
  contexts without a drafter.
- **Still open at 0.3.0.** `--paged-kv u8:i4` prefill price (the M8 item owed since 0.2.13): +7% /
  +25% / +72% of prefill time at 8.9k / 37.7k / 71.7k tokens on the coder,
  decode at parity; by code reading it is the opt attention path u8:i4 is
  forced onto, not yet measured as such.
- **Mechanism found and fixed in 0.3.0; the serving verdict stands**
  (`DESIGN.md` §7.0.2ag): the same rotary overflow zeroed MTP's acceptance,
  and the MTP layer's unpaged KV state was never charged against the
  reservation and overcommitted the card at depth (the spiking verify cost
  below); both fixed -- acceptance 90.8% at 77k -- but MTP's cycle wall is
  about 390 ms against a break-even near 130 ms, so MTP still never beats
  plain decoding at any measured depth on this artifact. Serve deep
  contexts with `--mtp off`; DFlash wins there instead. As recorded at
  0.2.13: `--mtp on` at depth: on the 24 GB card the dense 27B agent's MTP verify
  accepts 79% of drafts at 37.7k tokens (12.6 t/s) but 0% at 76k and 143k
  tokens, where decode falls to 1.0 and 0.3 t/s against plain decoding's
  16.3 at 76k, and its prefill runs 13% slower than plain there and at
  half plain's rate at 143k; the cause
  is not yet measured (by code reading the reconstructed MTP layer keeps an
  unpaged state and a dense mask over the whole context). Timed at 76k
  (64 greedy tokens, one process per arm): the verify forward of the main
  graph takes 763 ms per step against 97 ms for a plain decode step, and
  the per-node profile at that depth over-counts the step about 35x and is
  flat across one, two and four tokens, so it cannot see this;
  `ARCINT_PROFILE_MWALL` (new) times the forward per token count at depth
  instead: at 76k a 1-token forward takes 104 ms and 2, 4 or 8 tokens all
  take about 209 ms (at depth 1: 80 vs 86-88 ms), so every verify forward
  costs two plain steps at depth -- the drafter tax that puts DFlash at
  half plain with 0% acceptance -- and the MTP-serving forward's 763 ms
  against the plain graph's 211 ms for the same two tokens is not yet
  explained. Serve deep contexts with `--mtp off` until it is.
- **Still open at 0.3.0** (the chunk belt keeps the card serving; the
  plugin-side cause is unresolved). `--paged-kv u8:i4`: a 141,902-token prefill on the coder (16 GiB card,
  auto-fit 171,312) failed with a GPU out-of-resources error and every
  later request in that process failed with it; prompts up to 8,909
  tokens succeed at every depth setting tried. The failing depth lies
  between those two numbers; bracketed one process per depth: 35,227 and
  71,689 tokens prefill and decode, and the same 119,074-token prompt that
  u8 prefills on this card fails at u8:i4, so the fault is specific to the
  u8:i4 prefill path. An earlier
  version of this entry said "every prompt over about 2,048 tokens", which
  was an artifact of running the depths deepest-first in one process and
  is retracted. The fault moves with the prefill chunk (one process per
  cell, the same 131,072-token pool): 128 faults and 64 passes at
  119,074 tokens, 256 faults and 128 passes at about 72k, and 512 passes
  at 35,227 -- so the chunk belt in "Fixed" above keeps the card serving,
  while the plugin-side cause (a mixed-stage intermediate buffer sized by
  query heads is the reading; a larger one passes where a smaller faults,
  so it is not a threshold) stays open.
- **Closed in 0.3.0**: plugin patch 0014's Assign-layout fix plus a capped,
  recoverable drafter; every M11 depth number above 2,048 tokens on the
  record was taken after it. As recorded at 0.2.13: `--dflash`: the exported draft head carries a state variable fixed at
  2,048 rows; the first draft after a prompt longer than that fails and the
  drafter disables itself for the process (decode continues without
  drafts). Every DFlash number on the record was taken with prompts under
  2,048 tokens.
- `--paged-kv u8:i4`, a deep-prompt crash on the 24 GB card: CLOSED as a
  diagnosed driver/runtime interaction, not a plugin defect (full
  mechanism, evidence and the upstream match: `DESIGN.md` §7.0.2ad).
  RETRACTED (§7.0.1): every earlier note here framed this as
  depth-triggered ("past 98k tokens", "384 partitions") -- wrong. The
  trigger is one fixed 98,147-token prompt; the crash depth within its
  prefill is random (traced at about 3.6k, 12k and 40k tokens on three
  separate crashes), and the actual trigger is VRAM headroom together
  with concurrent host or other-card load, not depth. Mechanism: every
  crash is a GPU page-fault storm at the OpenCL runtime's own
  direct-submission semaphore buffer (one fixed GPU virtual address,
  identified in the runtime's own allocation log), evicted as an
  ordinary user BO under VRAM pressure and never revalidated before its
  next wait; the plugin's paged-attention kernels are exonerated (0
  stale bindings over 5,867 traced dispatches, on a fixed prompt whose
  crash depth still varies). Every crash on the 24 GB card on this
  record was produced under the `ARCINT_PREFILL_CHUNK_CAP=off`
  diagnostic bypass; with `ARCINT_PREFILL_CHUNK_CAP` at its default
  (the only default in this cell -- the bound was set explicitly,
  `--paged-attention-max-partitions 32`; the stock default, bound 0,
  with the term active is unmeasured at this cell), the fit's scratch
  term active on the 24 GB card, u8:i4, `--n-ctx 131072`, passed 2 of 2
  runs at the same cell. `NEOReadDebugKeys=1 EnableDirectSubmission=0`
  is documented as a fallback if the bound is ever violated (3/3 on the
  patched build, 2/2 untouched, 5/5 on the 16 GiB card at +1.4% wall)
  -- but its control also passes on a quiet host, so that evidence is
  mechanism-derived, not a rate result. Matches an open upstream
  `drm/xe` tracker item (#8390) reporting the same runtime heap region
  on this card's generation, plus a second candidate mechanism for the
  SAME fault, not yet separated (a stable-branch ring-ordering fix
  present in `linux-7.1.y`) -- backported onto the dev host's kernel on
  2026-09-04 as an out-of-tree module, and one 98k-token crash-configuration
  run has passed since with no fault lines: a single sample, not a rate
  result. `--paged-kv u8:i4`
  beyond about 98k tokens under the bypass stays unsafe on
  fault-reporting cards; at bound 32 with the 165,680-token pool the
  16 GiB card passed 5 of 5 runs on a quiet host and 4 of 7 earlier
  that evening while the host was also building plugin variants (host
  load not recorded).

- Drafting II measured (M11, `DESIGN.md` §7.0.2z): four host-side levers on
  the DFlash2 chain, all free of training. Viterbi over the selector's
  lattice accepts fewer drafts than the greedy commit on every probe;
  blocks of 12 and 16 gain a few percent of tokens per verify cycle and
  lose 6 to 21% of throughput; the ngram drafter falls below plain decoding
  on the dense 27B. The offline oracle puts a floor of +0.74 accepted
  drafts per cycle under any re-ranker restricted to the same candidates.
- New flags: `--dflash-block N`, `--dflash-select greedy|viterbi` (greedy
  stays the default and byte-for-byte the previous selector),
  `--dflash-lambda X`, `--dflash-topk K`; the `ARCINT_DFLASH_DUMP` cycle
  dump and `tools/dflash_oracle.py`.

## 0.2.13 — 2026-09-03

Requires `marfrit-openvino 2026.4.0~dev20260821+p2` (patches 0003–0013).

### Added
- Measured reservation (M7): the fit pass adopts the maximum admissible
  `--n-ctx` when the flag is omitted and prints the ledger it used; an
  explicit `--n-ctx` is verify-only and never lowered. On the 24 GB card
  the dense 27B agent at u8 with an 8 GiB prefix cache admits 155,568
  tokens; a unit hand-set above that is refused by design.
- `--paged-kv KEY[:VALUE]` (M8): asymmetric KV, u8 keys with i4 values, at
  8.8 KiB per token against u8's 11.3. Auto-fit context on the coder
  (16 GiB card) 133,456 → 171,312, on the dense agent (24 GB card) 155,376
  → 199,424; acceptance task 10/10 on the coder at u8:i4. Still owed:
  the u8:i4 prefill price and prefix byte-exactness.
- `--offload-ratio` device-tier expert slot pool with asynchronous uploads
  (M9, plugin patches 0004–0007): the 35B on the 16 GiB card from 0.4 t/s
  (ratio 25, unpatched) to 9.1 (ratio 50, 8 GiB pool, 16-token probe) and
  10.4 (64-token probe).
- `--moe-cpu-tier` and `--moe-cpu-tier-threads` (M14, plugin patches
  0011–0012): experts that would evict a device slot are computed on the
  host instead. 35B on the 16 GiB card: 15.0 / 15.5 t/s against 10.4 / 10.6
  at ratio 50 with an 8 GiB pool, 14.1 / 14.8 against 7.4 / 7.5 at ratio
  75 with 5 GiB; greedy text byte-identical over 64 tokens; 10/10.
- `--prefix-cache-reserve PCT`: under auto-fit, hold that share of the
  affordable KV pages spare for cached prefixes (default 0, the previous
  behaviour: all pages live). The dense agent at 25% adopts 116,528 with
  2,428 pages spare.
- `--pin-dispatch` (M12, measured null on a quiet host, opt-in) and the
  exporter's `--moe-lowering tiled` form.
- `--vision`: reserved and refused (M13). The vision IRs a VLM export ships
  are reported at load and never read (coder: 6 files, 428.3 MiB on disk).
- Per-expert routing histogram in the plugin (patch 0013, env
  `MOE_OTD_ROUTING_HIST=<path>`), the input for any expert placement or
  bit-width policy.
- `llm.txt` carries the complete `--help`.

### Fixed
- An explicit `--n-ctx` below the admissible maximum was refused whenever a
  prefix cache was configured: the cache's reserve pages were sized from
  the whole budget and the overshoot was blamed on the request. The
  reserve is trimmed first now, the request never; the refusal is itemized
  in pages.
- The auto-fit correction could not converge when the pool held spare
  pages: a sub-page overshoot moved live pages into spare and the pool
  total never changed. It trims the pool total with a 4/16/64/256-page
  floor and refuses loudly, with the attempt history, above an allocation
  granule of 84 pages.
- Two help-text defects (a literal `%%`, a paragraph under the wrong flag).

### Dependencies
- `marfrit-openvino +p2`: ten new plugin patches (0004–0013) on the same
  upstream commit; the runtime reports `...-marfrit-p2`. Patches 0001 and
  0002 remain deliberately unapplied.
- Unit files ship `--n-ctx` as a multiple of 4096 below the admissible
  number the fit pass prints: coder 131072 (u8), agent 262144 (the 35B's
  trained maximum, verified), the dense 27B with MTP 131072.

## 0.2.12 — 2026-09-01
- DFlash2 block-diffusion drafter: `--dflash DIR` serves the public
  Qwen3.8-27B draft head, seven drafts per verify pass; 44.8 t/s on the
  24 GB card against 24.0 plain and 33.0 with the MTP head;
  `--dflash-device` parks the draft on the other card with byte-identical
  output. `tools/export_dflash.py` and the pairing-probe instruments.

## 0.2.11 — 2026-09-01
- Operator serving defaults: `--temp`, `--top-p`, `--top-k`,
  `--repetition-penalty`, `--presence-penalty`, `--chat-template-kwarg`;
  precedence request > flags > artifact > family card.
- `usage.completion_tokens_details` reports accepted and rejected
  prediction tokens per response.

## 0.2.10 — 2026-09-01
- Review fixes on the paged path (index-tensor map pruning, embeddings
  byte check, MTP argmax guard, a 16-token page tripwire);
  `ARCINT_PA_HOST_INPUTS` experiment. Requires `marfrit-openvino +p1`
  (patch 0003: the MoE subbuffer churn at token_num > 1). The -3 package
  corrected the self-reported version.

## 0.2.9 — 2026-08-30
- `/props` publishes `chat_template_caps`; `reasoning_effort` accepted as
  the template's on/off switch.

## 0.2.8 — 2026-08-30
- `reasoning_content` split from `content` for templates that open the
  think block in the prompt.

## 0.2.7 — 2026-08-30
- Tool-call arguments reach the template as the type its capability flag
  asks for (the 500 on tool-using turns).

## 0.2.6 — 2026-08-30
- `--gate-pad N` (shared-expert gate widened for a JIT GEMM: −13% prefill
  wall, −5..6% decode, off by default); profiler tables name their capture.

## 0.2.5 — 2026-08-30
- The logits slice fix: +27% prefill, six device-to-host copies per
  prefill gone, 2.09 GiB of activation reservation returned.

## 0.2.4 — 2026-08-29
- The public repository becomes the upstream (no sanitised export);
  u8-vs-f16 KV corrected at depth (f16 7.8% faster at 53.5k tokens).

## 0.2.3 — 2026-08-29
- `--paged-kv u8|f16`; u8 default with its prefill price on the record;
  two retractions kept in `DESIGN.md`.

## 0.2.2 — 2026-08-29
- `--served-model-name`; `/props` carries the context length; the unit
  template installs from CMake.

## 0.2.1 — 2026-08-29
- `/v1/models` carries `n_ctx`, `n_ctx_train`, quant, lanes; the shipped
  unit starts on a package-only host. The -2 package was a rebuild of a
  stale archive.

## 0.2.0 — 2026-08-29
- First packaged release: amd64, trixie, strict dependency on
  `marfrit-openvino` at the pinned nightly.

- **Adaptive expert cache, first build (patch 0076): gate FAILED, not adopted.**
  B60 `d48q8`, 20,085 tokens: base static census128 prefill 64.1 / decode 6.0
  t/s with the needle answered; the adaptive arm 42.9 / 0.9 t/s with no answer,
  hit rate 22.9 % against 32.2 %, 70,916 evictions and 658,244 tensor loads
  (422 s of disk IO against 43). The fetched share uploads from the pageable
  reader and the swaps evict on the same pool, thrashing. Not in the packaging
  series.
