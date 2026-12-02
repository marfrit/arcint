# inkling2-conv-chain — Inkling 2 Mini's short convolutions in as few launches as the arithmetic allows, bit for bit

**Open.** Items C, C2 (default since 0288), C3 and C4 (b) are on `development` and card-proven; (b') was built and
measured, a negative, and is not landed; C5 is designed.

## Charter

Every layer of Inkling 2 Mini runs four short convolutions (a 4-tap causal conv over a 3-column history), so a graph
holds 192 of them. In the graph as ported, each is a chain of small kernels: a CONCAT that copies the input behind the
history, the `SSM_CONV`, the residual ADD, a SCALE, at 88 sites the layer's stream ADD, at 16 sites a 14-launch tap
chain, and the rollback store for the speculative verify. This campaign removes those launches and their passes over
memory one item at a time, each bit-exact against the chain it replaces, each behind its own switch until a card row
decides its default.

This is row 3 of [inkling2-fusion-plan](inkling2-fusion-plan.md) ("conv without the copy"), which read the reference
engine and counted the launches. This document starts where that one stops: the chain on the served graph, the items
built, their measurements and what is open.

## Reference to follow

| reference | mechanism | arcint's item | class |
|---|---|---|---|
| TensorFold's Inkling 2 runner (`ink2.cl`, `xpu_main.zig` at `e47dc7ae8`; read in the fusion plan §2, §5 row 3) | the conv read by its consumer: the residual add and the conv scale in the GEMV's epilogue (`ink2_gemv_conv2s`, `ink2_down_nvfp4d`), the K/V conv in the attention prologue; no CONCAT, the 3-column window a double buffer by position parity | C, C2 (residual, scale and stream in the conv's store); C3 (the taps in one op); C4 (no CONCAT on the conv's path) | `code` |
| Strata (`5f0ae5b5`) `src/kernels/cuda/verify_kernels.cu:81-96`, `:243-260`; `src/core/verify.cpp:2938-2961` | the conv history is not written during a verify step; one launch commits every GDN layer's history after the accept | C5's form E (recorded follow-on) | `code` |
| ninfer (`64d10fbf`) `src/ops/linear_attention/gated_delta_net/input_conv/execute.cpp:39-147`; `replay/fold.cu` | the conv kernel itself writes the snapshot slots (or records that one fold launch commits) | C5's form D (recorded follow-on) | `code` |
| llama.cpp, the pin (`delta-net-base.cpp:469-517`, `mamba-base.cpp:207-221`) | one CONCAT and K window copies a conv layer, into rollback planes | the store as ported (`build_conv_state_store`), and C5's planes | `code` |

TensorFold's speed is its own claim and was not measured here; its output was not compared against ours (the fusion
plan §0).

## Gate

- **Exactness, per item.** The fused form is the chain's arithmetic, operation for operation, so its result is the
  chain's bit for bit by construction. Shown three ways: the offline ISA on both Arc Pro targets (the store's
  instruction sequence, no spill, no retry, the untouched programs' instructions unchanged); a `test-backend-ops`
  twin that runs the fused form and the chain over the same leaves in one graph and compares the halves bit for bit,
  on the Arc Pro B60 and the Arc Pro B70; and the greedy ids of a served model identical with the switch off and on.
  The answer-level bar of `CLAUDE.md` (KL against the CPU base no more than 0.03 nats worse, top-1 down at most
  1 point) is the tripwire, expected exactly unchanged.
- **Red first.** Each item's tests are their own patch, red against stubs; each refusal term, each switch reading and
  each kernel guard has a mutation that reds its own rows; each kernel has `-D` red builds (a flipped last bit, the
  lags reversed, the wrong head's taps) that the card twins must fail by the predicted count.
- **Speed, per phase.** The device time of the replaced nodes in the Fusionator trace (6 traced requests an arm) for
  a 1,024-row prompt chunk and a 4-row verify step, against the design's prediction; then served untraced pairs. A
  served figure inside the run-to-run spread carries no claim.
- **Default.** A switch becomes the default only on its own KL row against the CPU base on one card in one window.

## Current state

All figures `measured-here` on the Arc Pro B60 uncapped (the default limit, 200 W), Inkling 2 Mini IQ4_NL in its production
configuration (K q8_0 / V q4_0, ubatch 1,024, DSpark width 3), unless a row says otherwise. Twins also ran on the
Arc Pro B70 uncapped (the default limit, 275 W). A "chunk" is a 1,024-row prompt chunk; a "verify step" is a 4-row DSpark verify.

### The chain, as ported

48 layers x 4 sites = 192 convolutions a graph (`code`, `src/models/inkling2.cpp` `convolve()`; the site census
`measured-here` in the served trace, identical in prefill, verify and decode graphs):

| sites | where | after the `SSM_CONV` (unset, 1.8.4) | launches a site |
|---|---|---|---|
| 80 | K and V of the sliding-window layers | RESHAPE (view), ADD (residual), SCALE `1/sqrt(5)`, then the norm | conv, ADD, SCALE: 3 |
| 8 | attention post of the block-start layers | RESHAPE, ADD, SCALE (the SCALE has two readers) | 3 |
| 88 | attention post of the other layers (40), FFN post (48) | RESHAPE, ADD, SCALE, ADD (the layer's stream) | 4 |
| 16 | K and V of the eight full-attention layers (dynamic taps) | per lag 0..3 a window copy, a product with the head's tap, an add; then the residual ADD and SCALE `1/3` | 1 + 14 |

Every site first builds its input as a CONCAT of the gathered 3-column history and the transposed input, and writes
its rollback store (a 3-kernel slot-order chain and a SET_ROWS into the recurrent cache).

Device time of the chain (`measured-here`, traces of the unset arm):

| part | chunk | verify step | launches a graph |
|---|---|---|---|
| the 176 plain sites (conv 14.4 + ADD 7.1 + SCALE 1.2 + stream ADD 4.2 ms) | 27.0 ms | 0.683 ms | 176 conv + 440 |
| the 16 dynamic-tap sites, the nodes C3 replaces | 6.27 ms | 0.41 ms | 224 |
| the 192 CONCATs | 9.2 ms | 0.47 ms | 192 |
| the rollback stores (slot-order chains 0.55, SET_ROWS 0.52 ms at verify) | — | 1.07 ms | 768 |

At a verify step the CONCATs and the stores together are 1.54 ms and 960 launches, 3.5 % of the step's 43.96 ms
device time and 27.5 % of its 3,488 launches. The chain never reads the KV cache (`code`), so its milliseconds are the
same at any depth; only its share falls as attention grows.

### The items

| item | patches | what it does | switch, default | launches a graph | state |
|---|---|---|---|---|---|
| C | 0260-0262 | `{SSM_CONV, [RESHAPE], ADD}` as one launch: the same-shape f32 residual added in the conv kernel's store, in a second build of `ssm_conv.cl` (`-DSSM_CONV_ADD`); the plain build's text and ISA unchanged | `GGML_OPENCL_FUSE_CONV_ADD`: `1`/`on`/`true`/`yes` = C alone | -176 | card-proven; in the default since 0288 |
| C2, the tail | 0282, 0283 | C's store also carries the SCALE (`x * scale + bias`, one `mad`) and, at 88 sites, the stream's ADD; a refused stage falls back one form | the mode word `tail` | -264 more | card-proven |
| the default | 0288 | unset reads `tail`; `1` stays C alone; the off words turn both off | unset = `tail` | — | on `development` |
| the catalogue | 0289-0292 | the Fusionator trace's header names each of the node loop's 21 fusions with its state in the run (`on`, `off`, `downgraded` with the `DOWNGRADE` key), so a fusion that did not fire is visible; 0292 adds the tail's two entries and reads the switch as its mode | with `GGML_OPENCL_FUSIONATOR_TRACE` only | 0 | card-proven (written as 0284-0286, applied as 0289-0291; 0284-0287 unused) |
| C3 | 0293, 0294 | each dynamic-tap site one `GGML_OP_DYN_CONV`, emitted by the model where the layer's backend declares it, its own program `dyn_conv.cl`; the residual is the conv input's newest column, so nothing else is read | `GGML_OPENCL_DYN_CONV=1`, opt-in | -224 | card-proven |
| C4 (b) | 0295, 0296 | every one of the 192 sites one `GGML_OP_DYN_CONV` in a direct layout: the input and the history read where they lie, the taps where present, the stream an op input at the 88 post sites (the layer's ADD skipped); the CONCAT kept only as the store's source, cut to the history and each sequence's last `n_rs_seq + 3` tokens; program `conv_direct.cl` (three kernels from one body) | `GGML_OPENCL_DYN_CONV=direct`, opt-in | 0 | card-proven |
| (b') | 0297, 0298 | at `T >= n_rs_seq + 3` the shared store reads a strided view of the input, no small CONCAT | rides `direct` | -192 | measured negative, not landed (below); tests and implementation stay on their own branch |
| C5 | 0299, 0300 | at `T < n_rs_seq + 3` (verify, decode) one `GGML_OP_CONV_STATE_STORE` a layer copies the whole state row's rollback windows as 32-bit words, replacing every site's CONCAT, slot-order chain and SET_ROWS | `GGML_OPENCL_CONV_STORE`, opt-in (`1` a layer, `site` a site) | at verify 960 -> 48 with `direct`, 960 -> 240 without | designed |

Each patch pair is a red-first test commit, then an implementation commit, each reviewed. `ssm_conv.cl` and
`dyn_conv.cl` keep their bytes through C4; C5 changes no card-proven kernel and no shared store function (`code`,
its design).

### Measured against predicted

Device time of the affected nodes (Fusionator trace, 6 traced requests an arm, the mean with its range where the
CHANGELOG gives one):

| item | phase | design | analyzer | measured | measured / design |
|---|---|---|---|---|---|
| C, against unset | chunk | -4.31 ms | -7.47 ms | -6.60 ms | 1.53 |
| C, against unset | verify step | -0.167 ms | -0.568 ms | -0.155 ms | 0.93 |
| C2, against C | chunk | -3.6 ms | -6.04 ms (unset trace) / -1.43 ms (C trace) | -4.36 ms: 20.39 [20.34, 20.43] -> 16.03 [16.01, 16.04] | 1.22 |
| C2, against C | verify step | -0.23 ms | -0.81 / -0.49 ms | -0.246 ms: 0.528 -> 0.282 | 1.07 |
| C + C2, against unset | chunk | -7.89 ms | -13.52 ms | -10.96 ms | 1.39 |
| C + C2, against unset | verify step | -0.39 ms | -1.38 ms | -0.401 ms | 1.03 |
| C2 | launches a graph | -264 | -264 / -168 | -264 on every one of 327 matched graphs (and C: -176) | 1.00 |
| C3, against off | chunk | -5.4 ms | — | -5.37 ms: 6.274 [6.263, 6.290] -> 0.907 [0.906, 0.908] | 0.99 |
| C3, against off | verify step / 1-row step | -0.41 / -0.40 ms | — | -0.410 / -0.400 ms | 1.00 |
| C4 (b), against `1` | chunk | -8.75 ms plus an unpriced conv-read term (0 to 6.3 ms, `inferred`) | — | -15.8 ms, inside the whole graph's 20 ms spread | not resolved |
| C4 (b), against the build before | whole graph, chunk / verify step / 1-row step | — | — | -21.4 ms (691.1 -> 669.7) / -0.415 / -0.365 ms, each outside the spread | — |
| (b'), against C4 (b) | the store's own device time, chunk | -0.46 ms | — | **+0.53 ms**: 1.781 [1.748, 1.810] -> 2.307 [2.284, 2.319] | wrong sign |
| (b'), against C4 (b) | launches, 1,024-row chunk | -192 | — | -192 (CONCAT, ARANGE, SCALE, cast, SET_ROWS each -192; CPY +768) | 1.00 |
| (b'), against C4 (b) | whole chunk / verify step / served prompt pass | — | — | +0.57 ms / inside the spread / -2.07 ms a pair, inside the spread | no claim |

Served, untraced, 6 alternating pairs: the 1,024-token prompt pass C2 815.7 -> 808.9 ms (-6.8 ms), C3 809.4 -> 802.0 ms
(-7.45 ms), C4 810.9 -> 791.7 ms (-19.3 ms), each outside the spread; the verify step -0.36, -0.47 and -0.30 ms, each
inside the spread (no claim).

**Calibration lessons** (`measured-here` for the numbers; the cache reading is `inferred`, no counter shows it):

1. **The removed side is exact.** The kernels the design counts as removed are what the trace loses: for the tail
   5.448 ms designed against 5.469 measured; C3 -5.4 against -5.37.
2. **The added reads are largely cache-resident.** The design billed the residual (2.78 ms) and the stream
   (1.86 ms) a chunk at the DRAM rate. The fused conv kernel grew by 0.48 ms for the residual and 1.10 ms for the
   stream and the scale: 17 % and 59 % of that charge. The operand is read right after its producer wrote it, and the
   conv kernel is not bandwidth-bound (it runs at about 40 % of the probe's bandwidth). So the design under-predicted
   prefill by 1.2-1.5x and was right on the verify step, where the bytes are negligible. C5's design prices its added
   copies by a line fitted through the same step's own CONCATs instead (checked against the measured SET_ROWS:
   513.9 against 519.25 us, -1.0 %).
3. **The analyzer's launch term does not show in device time.** The Fusionator analyzer prices a chain as its removed
   device time plus 2.2 us a removed launch and charges no added bytes. On the unfused trace it read 0.81x the
   measured chunk and 3.4x the measured verify step: its 440 launches x 2.21 us are 70 % of its verify prediction,
   while the removed device time alone (0.407 ms) is within 1.5 % of the measured 0.401 ms. End to end, the served
   verify pairs show at most about 0.4 us a removed launch.
4. **An already-fused lead hides its extension.** Run on the trace with C on, the analyzer stopped its chain at C's
   declared fusion, found a SCALE->ADD pair and a SCALE->norm prologue instead, and predicted 168 launches and
   1.43 ms for the tail (264 and 4.36 ms measured). Before the catalogue (0289-0292) it also ranked C itself as new
   work, because a fusion that did not fire left no mark in the trace.

### Exactness

- **Construction** (`code`; the offline compile `measured-here` for `bmg-g21` and `bmg-g31`). Each fused step is the
  chain kernel's own single f32 operation, in the chain's order. Every value entering an add or the scale's `mad`
  first passes an XOR with a kernel argument the host sets to 0, so the backend's relaxed-math build options can
  neither contract a product into an add, nor distribute the scale over the add, nor fold the stream into the `mad`
  (the precedent: the compiler regrouped `(x * scale) * post` in 0049's norm + scale). Scale and bias are run-time
  arguments: a literal 0 bias lets the compiler emit a `mul`, which differs from the `mad` in the sign of an
  underflowed zero. C3's head index comes from an integer `mul_hi`, not a division. C4's conv sum starts from a
  run-time zero, because a literal zero lets the compiler drop the add that turns a -0 dot into +0. The stores read:
  C2 `xor add xor mad xor add`; C4 plain `mul mad mad mad add xor add xor mad`, with the stream `... xor add`.
- **Twins bit-equal on both Arc Pro cards** (`measured-here`, the B60 uncapped (200 W), the B70 uncapped (275 W)): C2's 17 cases
  with the switch unset, `1` and `tail` (so item C's form too), including a case whose SCALE has a second reader and a
  nonzero scale bias; C3's 9; C4's 24 and the 11 production-site cases. Every red build red by its rule; each
  `-DBREAK` build refused with its `not-built` line and the chain served.
- **Greedy ids identical** (3 prompts of 128 greedy ids, the first repeated in the process): unset, `1` and `tail`
  (and `1` equal to the build before C2); C3 off and on; C4 before, unset and `direct`.
- **KL** against the CPU base: item C on and off the same at 2k and 32k. The default (0288), unset against `0`:
  0.008307 nats / 96.676 % top-1 at 2k, 0.015284 / 96.686 % at 32k, `0` exactly the same numbers and `tail` equal
  to `1` on every chunk. C3 and C4 have no KL row yet; their defaults would each take one with the task battery.
- **Rollback.** C4's store source writes the same state bytes as the full CONCAT (36 of 36 CPU cells byte for byte);
  the rollback cells pass on an OpenCL layer.

### (b'), the strided store: measured, not landed

All figures `measured-here` on the Arc Pro B60 uncapped (the default limit, 200 W on the Arc Pro B60), Inkling 2 Mini
IQ4_NL in the production configuration, against the build with C4 (b) and `GGML_OPENCL_DYN_CONV=direct`; 6 traced
requests an arm.

- **Correctness held** (`measured-here`). The rollback cells passed 2,336 of 2,336 under unset and under `direct`; the
  three red builds failed 2,336, 2,336 and 304 cells, the CPU's counts; no kernel fault. The card graph under `direct`
  drops the 16 store CONCATs (690, 683 and 683 nodes). The greedy ids were identical across the three arms (the 0296
  build under `direct`, the (b') build under `direct` and unset) on every round. KL against the CPU base was identical
  to the last printed digit: 2k 0.008307 nats / 96.676 % top-1, 32k 0.015284 / 96.686 %.
- **Launches fell as designed, device time rose** (`measured-here`). A 1,024-row chunk launches 192 fewer kernels
  (CONCAT, ARANGE, SCALE, cast and SET_ROWS each -192; CPY +768). But the store's own device time went up from
  1.781 [1.748, 1.810] ms to 2.307 [2.284, 2.319] ms a chunk, +0.53 ms, where the design predicted -0.46 ms. The whole
  chunk (+0.57 ms) and the verify step (-0.003 ms) stayed inside the spread; the served prompt pass moved -2.07 ms a
  pair, inside the spread. No speed claim either way.
- **Cause** (`inferred`: the trace shows the store's time rising and the code shows the fusion's condition, but no run
  isolates the cause). Four strided copies a site cost more than the one CONCAT and SET_ROWS they replace, and the
  backend's copy-run fusion (`ggml_opencl_can_fuse_cpy_run`, patch `0000-06-graph-launches-and-transfers`, in the
  applied tree `ggml/src/ggml-opencl/ggml-opencl.cpp`) returns 0 unless the source and destination have
  `nb[0] == sizeof(float)` (`code`), so it cannot merge the strided ones.
- **C5 is independent of (b')** (`code`, C5's design): C5 uses its own op on the verify path and does not call the
  strided store.

### Decisions

- The conv tail is the default (`GGML_OPENCL_FUSE_CONV_ADD` unset reads `tail`, patch 0288): operator, 2026-12-01,
  on the tail's card rows. Its start-up cost, one cold driver cache and one start an arm: Qwen3.8-27B on the B60
  25.00 s against 29.56 s for `0` in the program phase, memory after load equal; Qwen3.8-Flash-Next on the B70
  uncapped (275 W) 19.85 s against 19.65 s, 42 MiB less memory after load (`measured-here`).
- C4 takes form (b), every site on C3's op in the direct layout, with C and C2 as the fallback whenever the op is not
  in the graph: operator, 2026-12-01.
- (b'), the strided store, is its own commit after (b): operator, 2026-12-01. It is measured and not landed (the
  store's device time +0.53 ms a chunk against -0.46 ms designed; the tests and implementation stay on their own
  branch): operator, 2026-12-02.
- C4's card rows are the twins and the ISA on both cards and the served A/B on the B60: operator, 2026-12-01.
- C5 is form C now; form D (the store inside the direct conv kernel) after `direct` becomes the default; form E (the
  deferred commit) a follow-on: operator, 2026-12-02.
- The analyzer's calibration is paused: operator, 2026-12-01.

### C5, designed

Form C (`inferred` from the trace's node times, `measured-here` for those): one store a layer at
`T < n_rs_seq + 3`, a word-copy kernel (`kernels/conv_store.cl`, no float operation, so -0 and NaN payloads pass bit
for bit). Predicted at a 4-row verify step **-1.24 to -1.41 ms** (2.8-3.2 % of 43.96 ms) with `direct`, -0.77 to
-0.94 ms without; at a 1-row step -1.26 to -1.31 ms (5.2-5.5 % of 23.98 ms); prefill unchanged. (b') was measured and not landed; C5 covers the verify and decode side (`code`). The mode word `site` (one store a
site, -1.02 ms predicted) measures what the grouping buys. Forms D and E, priced: D at most 0.26 ms more than C at a
verify step; E at most 0.09 ms, and it rewrites the recurrent memory's rollback and state save (`inferred`). The
store's dst lives in the cache buffer, so a node the OpenCL backend refused cannot fall to the CPU as C3's and C4's
can: the rule is complete and the capability is declared only when the program built (`code`, the design). Its gate
is the Gate above, with the default decided on its own served A/B.

### Two lessons from the card windows

1. **A short GPU tool process that exits with the runtime's direct submission live can fault the B60.** In C3's card
   window a `test-llama-archs` cell (about 0.33 s of life, rc 0, with C3's switch unset, so C3's code was
   unreachable and no graph was computed, `code`) was followed 12-14 ms after its last output by a page fault: the
   walk failed at the root entry (level 4) of a VM the driver had already closed (`-ENOENT`), with an engine reset;
   the faulting address lay in the runtime's command-buffer heap, where earlier teardown faults had landed
   (`measured-here`). The mechanism on record (`prefill-slot-loan-design.md` §19-20, `measured-here` 2026-10-29): a
   process that exits microseconds after its last GPU work faulted 3 of 3 with direct submission on and 0 of 3 with
   `NEOReadDebugKeys=1 EnableDirectSubmission=0`. Short card tools (the cells, the twins) now run with direct
   submission off; served rows keep it on, because that is the serving path. For this binary the mechanism is
   `inferred` from the record and the fault's class: the fault hit 1 of 2 arms, so no deterministic red/green
   exists. See also [direct-submission-fault](direct-submission-fault.md).
2. **A bit-exact check must not be fed through an inexact producer.** C4's production-site twin cases produced the
   conv's input with a Q8_0 MUL_MAT over uniform random inputs. Every case failed on the B60 with an error count of
   exactly 1 while the two halves were bit-equal: the count adds one when the NMSE against the CPU exceeds 1e-7, and
   the CPU's Q8_0 path quantizes its activations, so the MUL_MAT alone put the output 1.3-1.5e-5 from the card's
   (`measured-here`: a CPU probe over three activation routes, three seeds; on the card the last-bit red build gave
   exactly the element count plus one). On the CPU both backends are the CPU, so that term could never fail there. The
   fix keeps the MUL_MAT and draws its inputs on an exactly representable grid (`n * 2^-7`, `|n| <= 127`, each
   32-block's maximum exactly `127 * 2^-7`): every int8, f16 and f32 route then computes the same products, the probe
   reads NMSE 0, and the CPU red builds still fail their rows. The re-run passed every case on both cards. The rule for
   later twins: a cross-backend bound measures every producer in the graph, so the inputs of a bit-exact case are
   leaves or exactly representable.

### Open

- **A served Inkling 2 Mini row on the B70**: an operator question; until it is answered the twins and the ISA run on
  both cards and the served A/B on the B60.
- **The analyzer's calibration** (paused, operator 2026-12-01): whether an extension of a declared fusion is charged
  for its added reads, and the launch term at a verify step.
- **C5**: 0299 and 0300, then its card rows; **D** after `direct` is the default; **E** a follow-on.
- **The defaults of C3 and C4**: each takes its own KL row and the task battery on one card, one window.
- **The conv in its consumer's epilogue** (TensorFold's form, the fusion plan's row 3): not designed here.

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0260`-`0262`, `0282`, `0283`, `0288`, `0289`-`0292`, `0293`-`0296`,
  each with its section in `contrib/llama.cpp/README.md`; the CHANGELOG's "toward 1.8.5" entries; the switch rows in
  `docs/switches.md` (`GGML_OPENCL_FUSE_CONV_ADD`, `GGML_OPENCL_DYN_CONV`, `GGML_OPENCL_FUSIONATOR_TRACE`).
- In the applied tree: `ggml/src/ggml-opencl/ggml-opencl-conv-add.h` (C and C2's pure rule),
  `ggml/src/ggml-opencl/kernels/ssm_conv.cl` (plain, C and tail builds), `kernels/dyn_conv.cl` (C3),
  `kernels/conv_direct.cl` (C4), `ggml/src/ggml-opencl/ggml-opencl-fusions.h` (the catalogue),
  `src/models/inkling2.cpp` (`convolve()`, the stream skip in `build_layer`), `src/llama-graph.cpp`
  (`build_conv_state_store`, `llm_graph_conv_store_src`).
- Tests: `tests/test-opencl-conv-add.cpp`, `test-opencl-conv-tail.cpp`, `test-dyn-conv.cpp`, `test-conv-direct.cpp`,
  `test-opencl-fusions.cpp`; the twins `SSM_CONV_ADD_TWIN`, `SSM_CONV_TAIL_TWIN`, `DYN_CONV_TWIN`, `CONV_DIRECT_TWIN`
  in `test-backend-ops`; `test-llama-archs --dyn-conv-cell`, `--conv-store-cell`, `--rs-rollback`; arcint's
  `tests/python/test_conv_add_default_text.py`, `test_dyn_conv_cell.py`, `test_conv_direct_cell.py`,
  `test_ftrace_sites.py`.
- The start of the line: [inkling2-fusion-plan](inkling2-fusion-plan.md); the model's campaign:
  [inkling2-mini-b60](inkling2-mini-b60.md).
