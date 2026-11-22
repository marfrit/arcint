# fast-path-design-question — a fixed decode and prefill path for the agent (1.9 or 2.0)

State: an open question for the operator, written 2026-11-22. Nothing here is
built or decided. Every number carries its evidence class (`code`, `paper`,
`measured-here`); a number marked `estimate` is arithmetic on such numbers,
and a missing number is marked as missing.

## 1. The question

Should the agent model (Qwen3.8-27B, `qwen35`: 64 layers, 48 gated-delta-net
and 16 attention, an MTP layer; DESIGN §3.1 table, `code`) get its own fixed,
model-specific decode and prefill path, with few kernel launches a layer, built
around libllama instead of through ggml's generic graph? If so, where do its
weights come from: (a) the GGUF, repacked at start into the fast path's
layouts, or (b) a pre-optimised arcint file, ideally a standard container or
IR rather than a private blob?

The question is about the agent only. Flash-Next's expert cache is out of its
scope (the agent is dense), but an option that cannot later take the expert
cache is worth less.

## 2. The baseline any option is measured against

- **Decode, served.** The agent on its unit flags (Q4_K_M, q8_0:q4_0 KV, MTP
  5), the 1.8.0 release gate's 12-answer arms on the B60 at a 165 W cap:
  46.0-48.3 t/s, draft acceptance 49.3 % (`measured-here`, CHANGELOG 1.8.0).
- **Decode without drafts.** llama-bench tg128 19.72-19.74 t/s, pp512 1024 t/s,
  the same card and cap (`measured-here`, CHANGELOG 1.8.0).
- **The bandwidth bound.** 17.11 GB of weights (`paper`, the model source's
  file size; `kv-streaming-design.md`) over the B60's ~456 GB/s is 37.5 ms a
  weight pass, so at most ~26.7 t/s without drafts; tg128 reaches ~74 % of
  that (`estimate`, DESIGN-at-tag §7.0.0b's method: parameter arithmetic, not
  measured traffic). On the B70 (608 GB/s spec) the bound is ~35.5 t/s
  (`estimate`). The dense 27B decodes +33 % and prefills +52.5 % at 4k on the
  B70 against the B60 (`measured-here`, `kernel-autotune-ga.md`, "The B70").
- **Where the non-matmul time is.** The last full decode trace of the dense
  27B: 2,148 launches a token, 8.3 of 54.5 ms of device time outside the
  matmuls and attention, a launch floor of 0.6-0.9 us on the B60, in-order
  gaps 0.57 ms a token; "the dense model is device-bound" (`measured-here`,
  `llama-engine-kernel-gap.md`, fifth review). That trace is from 2026-10-03.
  Since then, about 100 patches (among them 0049 decode launches, 0050/0051
  GDN, 0064-0066) have changed it, and no newer per-token count for the agent
  is on record. That is the first missing number (§6, E1).
- **Prefill at depth.** 708.7 t/s at 54,895 tokens and 498.4 at 138,028
  (`measured-here`, DESIGN §7.1, 1.1.0).

## 3. The outside engines named in the request

- **TensorFold, Inkling runner** (Apache-2.0; source read at commit
  `e47dc7ae8`, `code`). The runner is in `zig/src/families/inkling2/xpu_main.zig`
  (1,527 lines) and `zig/kernels/xpu/inkling2/ink2.cl` (2,247 lines). It is
  OpenCL C compiled offline by `ocloc` for `bmg` and run through Level Zero.
  It reads the llama.cpp GGUF and repacks Q8_0 and NVFP4 blocks on the host
  at start into rows plus scales (`repackQ8`, `repackNvfp4`). The first
  version ran ~15 kernels a block visit. v2 runs ~8: norms in the GEMV
  prologues, the attention prologue inside attention, the post-convs and
  residuals in the GEMV epilogues, and the top-8 pick in the router's last
  work-group (commit `9365b3b47`). Its scope: prompts in 64-row chunks, an
  f16 KV ring, one request at a time from a fresh state, no speculative
  decoding, and the model's shape compiled in as constants. The runner's 18
  commits are all dated 2026-11-21. Its commits give no speed figure, and we
  have not measured it. arcint's Inkling for comparison: tg128 36.6 t/s at
  depth 0 on the B60 (`measured-here`, CHANGELOG 1.8.0).
- **TensorFold, Qwen3.8-27B on XPU** (same checkout, `code`; not in the
  request, but it is the agent's model). `zig/src/xpu/` (~7,600 lines) and
  `zig/kernels/xpu/qwen27/` (~2,700 lines). Weights come from safetensors
  checkpoints (MLX affine 4/64 or GPTQ 4/128) and are repacked by a GPU kernel
  at load (`load.zig`). It adds tensor parallelism over 1/2/4 cards, a
  DFlash2 drafter and per-slot states. We found no Arc speed figure in its
  docs at this commit. This is the closest reference for options A and B,
  and it has to be read in full before any build (`CLAUDE.md`, RTFM rule 3).
- **intel-arc-inference-server** (AGPL-3.0: ideas only, no code; `paper`,
  its README as fetched 2026-11-22, source not read). It describes itself as
  written from scratch for one or two B70s, with hand kernels per model and
  Level Zero. Its weights are AutoRound GPTQ W4A16 g64 exports. KV is bf16 by
  default, with an int8 option. It has an MTP head, a DFlash option, a prefix
  cache in pinned host RAM, and up to 4 sequences a card. For the 27B on one
  B70 it reports 138 t/s with MTP on code, 164 with DFlash, and prefill 1,906
  t/s at 4k and 1,072 at 128k. It does not say how the weights reach the card
  or how many launches a layer takes.

What that gap does and does not say: 138 t/s on code against a ~35.5 t/s
weight-pass bound means about 3.9 tokens a weight pass at least (`estimate`).
Most of the difference to arcint's 46-48 t/s (another card, another text,
another quant) can therefore come from drafting (acceptance on code, verify
cost, tree width) as much as from launches. Which one it is cannot be told
from a README. E4 measures it.

## 4. The options

Every option is gated the same way: the answer-level bar (`CLAUDE.md`; DESIGN
§3.4, §5), meaning KL against the CPU reference within 0.03 nats of the
generic path's on the same card and window, top-1 down by at most 1 point,
Prüfstand ≥ 9/10, the needle at 55k and 138k, and the equivalence suite
(checkpoint resume, MTP on/off, two lanes). Repacked or converted weights are
copied data, so their integrity check stays exact (DESIGN §3.4 rule 2).

The features any path must keep for the agent (DESIGN §3.3-§3.5, §3.10):
- the MTP verify of 1 + 5 rows, with GDN snapshots per draft row
  (`n_rs_seq`, 0050) or the replay records (`LLAMA_GDN_REPLAY`, 0086/0087);
- context checkpoints of the recurrent state in host memory, and their
  restore;
- named lanes with a KV cell window each (0026, 0029), and the step combiner
  that verifies both lanes in one decode (0028);
- q8_0:q4_0 KV on the Intel attention kernels (0015) at 262,144 tokens;
- the DFlash2 drafter (opt-in) and two cards by layers (not in production).

### A. Repack at start, a fast path inside arcint

An arcint-owned executor for `qwen35`: hand kernels with fused prologues and
epilogues, weights read from the GGUF and repacked at load. Tokenizer,
template, sampler and HTTP stay as they are.

- **Buys:** fewer launches and fewer round trips through memory between ops.
  The ceiling is the non-GEMM share plus the gaps (8.3 + 0.57 of 54.5 ms in
  the October trace, about 16 %; `estimate`, needs E1 on today's build).
  Weight layouts are chosen for the kernel, not for GGUF's block format: on
  the OpenVINO engine, repacking the same Q4_K_M GGUF gave 937 / 16.3 t/s
  against 309 / 13.4 for the mixed form (B60, 1k; `measured-here`,
  DESIGN-at-tag §2). The GGUF stays the only file on disk, so "the GGUF as
  published" (DESIGN §1) holds.
- **Costs:** a second executor that has to implement every feature in the
  list above again, or give it up. Its memory (KV, recurrent state,
  snapshots) would be its own rather than libllama's, so checkpoints, lanes
  and KV windows need new code. Maintenance per model (TensorFold's runner
  compiles the shape in) and per card (tiles per device id, as 0132 does for
  the B70). Load time grows by the repack: not measured for 17 GB, see E5.
  Host RAM during the repack: not measured. Disk: none extra.
- **Risks:** the generic path and the fast path drift apart, and the suites
  have to compare both. That is the OpenVINO GenAI lesson (§5, row 7).
  Repack conventions can be wrong without failing loudly (§5, row 5). A
  dense-only executor does not carry over to Flash-Next.
- **Decided by:** E1 (is the launch-and-glue share large enough), E3 (a
  one-layer prototype against the generic layer), E5 (repack time).

### B. A safetensors container with an arcint layout spec, from an offline tool

The same executor as A, but its weights are written once by an offline tool
into safetensors, with the layout (block order, scale placement, tile shape,
the source GGUF's sha) in the header's `__metadata__`. safetensors stores only
plain dtypes, so packed blocks would be U8 tensors whose meaning is in the
spec (`paper`, the safetensors format). A GGUF holding private tensor layouts
would be readable as GGUF and wrong to every other GGUF reader.

- **Buys:** load time only. The bytes on the card are the same as A's, so
  decode and prefill are identical to A's. A published spec lets others read
  the file.
- **Costs:** everything in A, plus a converter, a format spec with a version,
  and an artifact per model, quant and layout version. That is ~17 GB more on
  disk per variant unless the GGUF is dropped. Moving a layout means
  re-running the converter for every file.
- **Risks:** it brings back the export step that §6 of DESIGN names as one
  reason the libllama engine won ("No export step"). It also brings back an
  artifact registry, which the allowlist was, retired with OpenVINO (DESIGN
  §3.1). Keys that depend on file layout (§5, row 6), and the provenance
  question (which export, which calibration). Changing "the GGUF as
  published" is the operator's call (§7).
- **Decided by:** E5. If repack at start costs seconds against a load that
  already takes longer, B buys nothing measurable.

### C. A compiler or IR route (MLIR, IREE, or similar)

The model is described once in an IR, and a compiler generates and fuses the
kernels per card.

- **Buys:** fusion without writing each fused kernel by hand. A new card
  generation is a retarget rather than new tiles, if the backend exists.
- **Costs:** a toolchain dependency at the centre of the engine. Compile
  time at load or ahead of time, and a cache for the compiled artifacts. The
  int4/K-quant GEMV and DPAS paths that the series already has would have to
  come out of the compiler at the same speed. Whether IREE's current backends
  reach Arc's XMX units (through Vulkan cooperative matrix or a Level Zero
  driver), and how well, is not surveyed here. Triton's Intel backend is a
  further candidate, also not surveyed. No number exists for any of them on
  these cards.
- **Risks:** this is the shape of the OpenVINO era (§5, rows 1-4 and 8): a
  graph compiler with its own fusion rules, compile and host-staging costs,
  hand kernels that become fusion barriers, and a pinned upstream carrying a
  patch series.
- **Decided by:** E7, a smoke test of the toolchain on one GDN block and one
  Q4_K-class GEMV on the B60 and B70: generated DPAS code at a stated
  fraction of the series' kernel, the compile time for 64 layers, and what
  the toolchain needs at runtime. It should not be built without that.

### D. Keep improving the generic llama.cpp path by fusions (the 1.8.x route)

More patches of the kind already carried: launches cut (0049, 0065), gating
into the GDN kernel (0051), the fused top-k router (0064), Inkling's depth mix
and SITU as one op (0148, 0150). Each is one PR-shaped patch with its red case
and its KL (DESIGN §1.1).

- **Buys:** every feature in the list stays; every model on the same ops
  gains (0065 + 0066 gave the agent +2.3 to +2.4 % decode,
  `fusion-coder-night.md`, `measured-here`); the pin move procedure exists
  (`contrib/llama.cpp/README.md`, "Moving the pin").
- **Costs:** one patch per fusion through ggml's fusion matcher. The series
  carries 118 patch files today, and each rebase onto a new pin ports them
  all.
- **Risks:** the ceiling is ggml's op granularity. A prologue or epilogue
  fusion that crosses ops, as TensorFold's v2 does, needs a fused op or a
  fusion pattern for each pairing. Reassociated sums can pass KL and still
  flip a greedy task or cut draft acceptance (0064's A/B; the "fusions:
  bit-identical under MTP" rule).
- **Decided by:** E1. If the non-GEMM share left after D's next fusions is
  small, A and B have nothing to win.

### E. Fused block ops inside libllama's graph (between A and D)

A model-specific graph builder for `qwen35` that emits a few large custom
ggml ops per layer, each a hand kernel with fused prologue and epilogue (in
the style of TensorFold's v2), and is scheduled by ggml. The ops read
libllama's own KV, recurrent cache and snapshot tensors, so MTP verify,
checkpoints, lanes and KV quantisation keep working. Weights stay the GGUF's,
with a repacked copy only where a kernel needs one (as A, at load).

- **Buys:** most of A's launch reduction without a second executor.
- **Costs:** patches against libllama's model builder and new ggml ops, all
  carried in the series. Per-card tuning as in D.
- **Risks:** ggml's scheduler still places the ops, and a custom op it cannot
  place becomes a CPU split (the SIGMOID split 0149 removed cost 48 blocking
  round trips a token on Inkling, `measured-here`, CHANGELOG 1.8.0).
- **Decided by:** E1 and E3, as for A.

## 5. Why OpenVINO was retired in 0.8.0, and what not to repeat

The record: DESIGN §6 (current tree), CHANGELOG 0.8.0 and 0.5.5-0.6.0,
`docs/history.md`, charter A6 in `docs/milestone-1.0.0.md`, `AGENTS.md` ("Why
this file exists"), and at the tag `openvino-history` its `DESIGN.md`, its
`kernels/README.md` and the plugin patch README
(`contrib/packaging/marfrit-openvino/patches/README.md`). The engine was not
retired for slow kernels: its dense prefill led at 4k (1,141 against 896 t/s,
CHANGELOG 0.5.6) and its coder ran 1,171 launches a token against libllama's
2,034 (`llama-engine-kernel-gap.md`). It lost on what lies around the kernels.

| # | reason, as recorded | where | options at risk |
|---|---|---|---|
| 1 | Measured speed where it counted: the agent's MTP decode about 2x (47 against 24.6 t/s), Flash-Next 43.4 against 6.5 t/s at full depth with the expert cache | DESIGN §6; CHANGELOG 0.5.5, 0.6.0 | A, B, C if MTP and the expert cache are not first-class from the start |
| 2 | A per-model export step: IR exporters, a template IR for GGUF weights, a serving-shape IR for Flash-Next; libllama serves "the GGUF as published" | DESIGN §6 ("No export step"), §1 | B (by design), C |
| 3 | A plugin patch series 0003-0077 (74 patch files) on one pinned OpenVINO nightly (`71640275`, 2026-08-21), the package floored within that nightly; the record shows no pin move and one upstream PR (#37878) from the series | CHANGELOG header, 0.2.x entry; patches README at the tag ("A patch that does not apply cleanly to that commit is a bug in this directory, not a reason to move the pin") | C (a compiler at a pin), D if the series is never rebased |
| 4 | Compiler costs at load: one Flash-Next compile 40.1 s; ~170 s of load-time probe forwards; constants staged in host memory at compile (the first full-depth Flash-Next compile refused with `CL_OUT_OF_HOST_MEMORY`); constant dedup per compile, so two compiles of one model doubled its residency; a blob cache whose import left the MoE weight provider uninitialised (openvino#37607) | DESIGN-at-tag §3.1, §3.2, §5.2, §7.0.2aq, §7.0.2cy | C; A and B for load time and host RAM during the repack |
| 5 | Fill conventions only an outside reference shows: GGUF RMSNorm gammas stored as `(1 + w)`, `ssm_a` as `-exp(A_log)`, the GDN gate sigmoid, the key-to-value head pairing, BF16 read as raw bytes (a defect until 2026-09-28) | DESIGN-at-tag §3.1, serving-shape IR | A and B (every repack or converter), C (the IR import) |
| 6 | The static partition keyed on the `.bin` offset of a layer's `weight_0` constant, so any export that moved the file layout moved every resident set | DESIGN-at-tag §3.9 | B (layout-dependent keys in a private file) |
| 7 | OpenVINO GenAI's continuous-batching path diverged from its stateful path under greedy (-2/10 on the code task, openvino.genai#4367), and its equality test was skipped upstream; arcint rewrote the pipeline layer | DESIGN-at-tag §6 | A, B, C: two executors for one model must be kept equal by the suites |
| 8 | A hand kernel that the graph compiler cannot see through is a fusion barrier: arcint's permute was 8.6x faster per node (1.59 against 13.6 us), yet decode fell 50.7 -> 44.4 t/s, because RoPE and 180 transposes fell out of the optimiser's fusions | `kernels/README.md` at the tag; commit `4736ba7e` | C (custom kernels inside a compiler's graph); E (a custom op ggml cannot place) |
| 9 | Expert weights as whole-tensor graph `Parameter`s outside the MoE fusion: every expert computed for every token, 7.06x the device residency per layer and 623x the warm forward on the B60 (0.5.1); the right mechanism was already in the campaign record and the reference's source | `AGENTS.md`, "Why this file exists" | C (weights as IR arguments instead of constants); any option whose author has not read the references first |
| 10 | The engine's own plumbing: a turnstile to order executions because the plugin pooled intermediates per compiled model; a compiled-in artifact allowlist; 38 engine-only switches | DESIGN-at-tag §4.1, §3.1; charter A7 | A, B (an executor owns its buffers and its switches) |
| 11 | A retracted premise that sent the project to OpenVINO first: "SYCL aborts under xe", copied without its condition and never tested on a current runtime | DESIGN §2 (retraction, 2026-11-05) | any option chosen on a recorded negative nobody re-measured |

What not to repeat, in short: a second runtime on a pin that never moves; an
export step for every model; a compiler between our kernels and the card; a
weight layout whose meaning lives only in our converter; features (MTP, state,
cache) added after the fast kernels rather than designed in; and a decision
taken on a recorded negative nobody re-measured.

## 6. The measurements that decide, in order

- **E1. Today's agent step, decomposed.** unitrace on the B60 and the B70, the
  unit's flags (MTP 5, q8_0:q4_0), verify steps at 4k and 55k, on one fixed
  code text and one prose text. Per verify step: device time in GEMV/GEMM,
  attention, GDN, everything else; launch count; host gaps; CPU splits
  (`GGML_SCHED_DEBUG`). The sum of "everything else" and the gaps is the most
  A, B or E can win. Missing today.
- **E2. The weight-pass bound per step.** Measured read bandwidth on each card
  (not the spec) against the step's weight bytes. Shows how far the GEMVs are
  from the card.
- **E3. A one-layer prototype.** One GDN layer and one attention layer as
  fused kernels (E's form) for 1 and 6 rows, against the same layer in the
  generic graph on the same inputs: time, launches, and the output against
  the generic layer and the CPU reference. Repacked weights checked
  byte-exact against the GGUF's dequantisation.
- **E4. The outside number, on our side.** The agent on the B70 on a
  code-heavy prompt, with acceptance and tokens per verify step, set beside
  intel-arc-inference-server's 138 t/s. If tokens per step explain most of
  the gap, the lever is drafting (DFlash2, tree width, `research-mtp-width-policy.md`),
  not a fast path.
- **E5. Repack time and host RAM.** Reading and repacking the 17 GB GGUF into
  one candidate layout at start (host and on-GPU, as TensorFold's 27B does),
  against today's load time (also not on record).
- **E6. The gate for any build.** The answer-level bar, the needle at 55k and
  138k, Prüfstand, the equivalence and concurrency suites, and
  `tests/acceptance/ab.py` against the last release.
- **E7. For C only.** The toolchain smoke described under C.

## 7. Open points for the operator (not decided here)

- B changes "the GGUF as published, with no export step" (DESIGN §1, §6).
  That is the operator's call, priced by E5.
- A and B give the agent a second executor, so the suites have to compare
  two paths for one model (§5, row 7). The operator decides whether the
  generic path stays the reference.
- intel-arc-inference-server is AGPL-3.0: its README may be cited, its code
  not used. TensorFold is Apache-2.0: its code may be followed with
  attribution in the patch README.

Provisional reading, pending E1-E5: D continues as is. E is the first
prototype if E1 shows a glue-and-gap share worth a release. A only if E3
shows E cannot reach the fused form inside ggml. B only after A exists and E5
shows a load-time cost worth a format. C only with E7 in hand, because it is
the route that repeats the most of §5.
