# inkling2-dspark — Inkling 2 Mini's own block drafter on the Arc Pro B60, lossless, with its Markov chain on the card

**Open.** Built and on `development` since 1.8.4 (patches 0214-0218, 0240-0243b, 0245, 0246, opt-in behind
`--llama-dflash-gguf`); decode +27.8 % at depth 0 and +21.7 % at 32k against DSpark off on the Arc Pro B60 uncapped
(Inkling 2 Mini IQ4_NL, width 3, K = 512), the prompt pass -5.1 % at 32k. Owed: the KL gate, width 5 against 7,
0243b's equality and speed, the 9-15-row injection product, the prompt pass.

## Charter

Inkling 2 Mini ships with its own speculative drafter, DSpark (the publisher's `mtp.safetensors`): three
transformer layers that read four taps of the target's residual stream as injected context K/V, draft a block
of 8 rows (the anchor and 7 mask rows) in one forward, and chain the rows left to right through a rank-256
recurrent Markov head that corrects each row's logits. The target verifies 1 + N rows and rolls its recurrent
state back to the kept end.

This campaign serves that drafter on the llama engine: the drafter graph and the target's taps ported from
llama.cpp, arcint's own driver under the speculative loop that MTP and DFlash2 already run, the rollback of
Inkling's conv windows, and the Markov chain moved onto the card (an OpenCL ARGMAX, then the shortlist of each
row's best base logits, then the drafted ids returned from the graph). Its claim is speed at an unchanged
output distribution: every emitted token is a draw from the target's distribution given the emitted text.

The survey that opened the line is [research-exl3-dspark-inkling](research-exl3-dspark-inkling.md) §4-§5; the
model's campaign is [inkling2-mini-b60](inkling2-mini-b60.md). The earlier drafter on the same flag,
[dflash2-agent](dflash2-agent.md), is closed and is not this lever: a DFlash2 drafter keeps its own driver.

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| The vLLM-XPU Inkling port at `6b71b909`, `inkling_xpu/dspark.py:130-164` (`store`) | after every target forward the four taps are mixed, normed and projected into each drafter layer's context K/V on the device; a fused `draft_mix_norm` up to 8 rows (`:134-135`); a position-keyed ring `f_ring` of the Markov context (`:159-163`) | the taps go to the host and back as an embedding batch (0214, 0216; the driver); the f_rnn ring keyed by position, 9 rows (`block + 1`) | `code` |
| the same, `:222-271` (`_block`), `:276` | the whole trained block `[anchor, mask x 7]` at every width, the chain over its first `steps` rows (`hidden = norm(x[1 : steps + 1])`); the anchor's context row `f_ring[(start - 1) % ring]` | 0218 (`llama_set_dspark_chain`): the same block and chain length; the anchor reads the ring's row of `pos0 - 1` | `code` |
| the same, `:282-320` | `INKLING2_DSPARK_SHORTLIST=K` (`:41`, off by default): the chain over each row's `topk(K)` base logits with the fold rows gathered by index; greedy pick `argmax` (first maximum) on the full chain, `amin` of the tied ids on the shortlist (`:316-320`) | 0241 (`ggml_top_k_ordered`, the gathered fold), default K = 512 for a DSpark drafter; ties go to the HIGHEST id on both paths (ggml's ARGMAX rule) | `code` |
| the same, `scripts/serve-vllm-exl3.sh:106-110`; `scripts/serve-coding-agent.sh:20-22` | width default 7 (`INKLING2_DRAFT_MAX`), greedy drafts and `standard` verification by default; the coding profile serves width 3, K = 256, probabilistic drafts (top-20) and `block` verification | `--llama-dflash N` default 7; greedy drafts only; the sample-and-compare verify walk | `code` |
| the same, `benchmarks/2026-11-21/agent-tuning/README.md:80` | fixed-width DSpark accepted 1,847 of 3,678 offered tokens (50.2 %) on three short code prompts, on the Arc Pro B70 | width 3 with K = 256 accepts 48.6 % on our card (below) | `paper` |
| llama.cpp PR #32218 "Inkling 2 DSpark support" (head `9f57b445`, MIT) | the drafter graph with the `rnn_hidden` Markov head and its `f_rnn` input, the target taps per layer visit, the driver's context-row store, the converter | ported into the pin's layout as 0214 (taps), 0215 (graph), 0216 (driver); greedy drafting only (the PR's in-graph draw at temperature is not ported) | `code` |
| llama.cpp mainline `690b87d8`, `src/models/dspark.cpp:237-300`; the pin `3e4dfa8`, `src/models/dflash.cpp:369-460`, `common/speculative.cpp:1012-1091` | the Markov chain over the whole vocabulary in-graph, `ggml_argmax` of each step's column conditioning the next (`TODO: the in-graph chain is greedy`); the pin's head is first-order only | the full chain (`--llama-dflash-shortlist 0`) is this graph with 0215's rnn head; 0243b returns its ids | `code` |
| llama.cpp mainline OpenCL ARGMAX (#30897, `ggml-opencl.cpp:12381-12385`, `kernels/argmax.cl`) | F32 to I32, 32 lanes a row, the LAST maximum on a tie, contiguous rows only; the pin has no OpenCL ARGMAX (`supports_op` returns false) | 0240: the same tie rule, one work-group a row, any row stride (a view) | `code` |
| Strata (`5f0ae5b5`) DeepSeek-V4.1 DSpark drafter, `src/dsv41/ds4_model.cu:10830-10960` (`draft_`) | the Markov bias over the whole vocabulary every step, its head as Q8_0 blocks (`:2319-2326`, half the bytes a step); the greedy pick written on the device into `d_ints` (`:10956`), no host scan of the logits; the taps through pinned host memory (`:1186`) | the device pick: 0240 + 0243b; the host taps: as arcint; the vocabulary-wide step: replaced by the shortlist | `code` |
| Strata, `ds4_model.cu:11243-11290` (`verify`) | a draft kept with probability `min(1, p(d)/q(d))`, `q` a point at the drafter's argmax, a rejected row drawn from `max(0, p - q)` | the same rule through arcint's verify walk (below) | `code` |
| Strata, `ds4_model.cu:10994-11000` (`can_draft_multi`); `:2838-2849` | several conversations' blocks in one drafter pass; `--dspark auto` does not load the drafter where its verify rounds cannot pay | named lanes draft in one decode (the multi-lane limit below); no auto gate | `code` |
| Strata `docs/release-notes-0.2.4.md:42` | DSpark on DeepSeek-V4.1: four R9700 31 -> 55-69 t/s; +2-13 % on an RTX 3060 PC; off on CPU-bound PCs | — | `paper` |
| FreeToken (`ba31db2`), `python/freetoken/models/deepseek_v41/__init__.py:7`, `weight.py:12` | DSpark is not served; the `mtp.*` stage is dropped | nothing to follow | `code` |

The reference's speed is its own claim and was not measured here. Its acceptance on our target was: vLLM on the
Arc Pro B60 gave 4.52 / 5.24 / 5.02 tokens a verify step at draft max 5 on the 4,096-token fixture
(`measured-here`, the patch README's 0214 section).

## Gate

Pre-registered in the patch README (0214, 0218, 0241, 0243) before the runs it governs.

- **Lossless by construction** (`code` and unit cases). The drafts are greedy. The verify walk
  (`src/exec/verify_walk.h`) draws every verified row with the request's own sampler (temperature, top-k, top-p,
  min-p, penalties, the tool grammar, the same random stream) and goes on to row `i + 1` only while the draw equals
  draft `i`. Row `i` holds the target's logits for exactly the emitted prefix, so each emitted token is a draw from
  the target's distribution given the emitted text: the standard speculative rejection rule with a one-hot proposal
  `q = delta(d)`. `dspark_cycle_sampled_is_the_plain_loop_token_for_token` (`tests/test_dspark.cpp`): with the same
  seed the output is the plain loop's token for token, 30 seeds x widths 5 and 7 x a right and a wrong drafter.
- **The answer-level bar** (`CLAUDE.md`), because the construction does not cover rounding: the verified rows are
  computed in a 2-8-row batch, not a one-row decode, so other kernel paths run (0226's small pair, the FA port at T
  rows, the expert products at T rows). Mean KL of the verified rows against the CPU base no more than 0.03 nats
  worse than DSpark off on the same card in the same window, top-1 agreement down at most 1 point, at T = 1 and at
  each served verify width; the capital, the needle and the task battery right.
- **Speed, per phase.** Decode against DSpark off, paired, more than 2 SE at depth 0, 32,768 and 77,000 (0241's
  gate, with the width-3 accept inside the spread of the earlier rounds, 49.4-55.7 %); the prompt pass within the
  run-to-run spread.
- **Width.** 5 replaces 7 as the default only if 5's slowest run is faster than 7's fastest (0218).
- **The shortlist's accept price** (0243, printed by `tools/dspark_probe_read.py`): GREEN iff |predicted -
  measured| <= max(2 points, 2 SE_d), the loss inside the top-K <= 0.5 points and the membership tripwire 0.
- **The CPU check** (0214, as re-written 2026-11-25): (i) the rollback is exact, the logits of a verify pattern
  equal those of the same batches without rollback within the floor of two batch partitions; (ii) the rollback off
  must leave them by more than 100x the floor; (iii) on the full fixture: 4.0-5.3 tokens a verify step, the task
  answered right, the first divergence from plain greedy named with its margin, KL of the verified logits within
  the floor; (iv) the same on the card.

## Current state

Speed rows `measured-here` on the Arc Pro B60 **capped at 165 W**, Inkling 2 Mini IQ4_NL, K q8_0 / V q4_0, width 3,
the converter's F32 `markov_w1`, the unit's sampler, 768-token code continuations, unless a row says otherwise. The
release evidence of 1.8.4 is **uncapped** (the B60 at its default 200 W) and is not compared with a 165 W number.
Width 3 is the width the rows here and in [inkling2-conv-chain](inkling2-conv-chain.md) were measured at (the
CHANGELOG's 1.8.4 entry and that document's Current state).

### What is built

| patch | what | state |
|---|---|---|
| 0214 | the target taps: `t_layer_inp[v]`, the residual stream at the input of layer visit `v` (visits in execution order, 48 for Inkling 2 Mini), and the final norm output; the drafter's `target_layers` `[5, 23, 41, 48]`; with the folded depth mix the tap is the op's own output, not the view the lm head reads | CPU, card |
| 0215 | the drafter graph: per-layer context mix and K/V injection, `swa_block_uniform` mask, the recurrent Markov head (`joint_proj` gives gate, candidate and Markov vector; logits `softcap(lm_head(h) + W2 m + b2)`), the padded lm head cut to the vocabulary | CPU, card |
| 0216 | the pin's driver: `f_rnn` of the last `block + 1` positions a sequence, no draft when the anchor's row was not injected | CPU |
| 0217 | Inkling's recurrent rollback (`n_rs_seq > 0`) aborted on every short ubatch (a view bound computed before its strides); the view widened after creation with the true byte bound asserted | CPU unit `inkling-rs-rollback`; card in every served verify |
| 0218 + the driver | `llama_set_dspark_chain`: the trained block at every width, the chain over the first N rows; `src/exec/llama_dspark.cpp`, the rules in `src/exec/dspark_ring.h`; `--llama-dflash N` (1-7, default 7), `--llama-dflash-kv`, `/props` `dflash.kind`; a drafter state lost at a checkpoint is warned and counted (`dflash lane failures`) | card |
| 0240, 0242 | `GGML_OP_ARGMAX` on OpenCL, ggml's CPU tie rule (the last maximum); the host pick moved to the same rule; the loaders also on the compute path, under a mutex | card |
| 0241 | `--llama-dflash-shortlist K` (0-1024): the chain over each row's K best base logits via `ggml_top_k_ordered` (new op variant, CPU and OpenCL), the graph returns the drafted ids; default 512 for a DSpark drafter, 0 the full chain | card |
| 0243 | `--llama-dflash-shortlist-probe FILE`: the full chain's pick at every shortlist step, a measurement aid, never a timing run | card (untimed) |
| 0243b | the full chain returns ids too: an in-graph ARGMAX instead of 8 rows of the vocabulary (about 6.4 MB a lane a propose) copied to the host and scanned | CPU test; card (reached) |
| 0245 | the ordered top-k launch no longer builds the argsort program it never binds | recipe |
| 0246 | the shortlist gathers each step's fold and bias rows (one GET_ROWS each) instead of strided copies of one gather; arithmetic unchanged | CPU test; card (counts) |

Memory (`code`, the patch README): the F32 `markov_w1` is 204,859,392 B in VRAM; the drafter's global layer at
262,144 cells is 1,024 MiB at f16, 544 MiB at q8_0, about 400 MiB at q8_0:q4_0 (`--llama-dflash-kv`). With compute
runtime 26.35 the driver holds about 341 MiB more than with 26.27: Inkling 2 Mini with DSpark on a 24 GiB card
starts at `--n-ctx 260608`, and the spill guard refuses 262,144 and names the size (1.8.4 known limit).

### Decode against DSpark off

Paired: the same continuation in the same round. SE is the standard error of the paired difference, in t/s.

| arm | depth 0 | 32,768 | 77,000 |
|---|---|---|---|
| K = 256, 10 pairs a depth | 42.03 -> 49.12 (+16.9 %, SE 1.31) | 31.30 -> 38.02 (+21.4 %, SE 1.48) | 27.74 -> 31.51 (+13.6 %, SE 0.77) |
| K = 512, 10 pairs a depth | (52.68 t/s in the K sweep) | +27.9 % (SE 1.36) | +15.8 % (SE 0.92) |
| K = 512, uncapped, the 1.8.4 release candidate, 6 pairs a depth | 42.12 -> 53.84 (+27.8 %, SE 1.43) | 31.28 -> 38.08 (+21.7 %, SE 0.99) | not measured |

Every row clears the 2-SE gate. The answers 15 of 15 right in the release arms (the capital and the needle), the
capital right in every other arm.

**The prompt pass is slower with DSpark on:** -5.1 % at 32k (SE 0.32), uncapped, the release candidate; -3.4 %
against 1.8.3, which had no drafter (the candidate with DSpark off: +1.8 %, SE 0.29). That is outside the spread, so the per-phase rule is not met on prefill. The
mechanism on record is the taps' host round trip (4 x 2,304 floats, 36 KiB a token, out of the target and back as
an embedding batch) and the drafter's injection forward during the prompt (`inferred`: no profile of the prompt
pass separates the two).

### The propose, and what moved it

| step | measurement (width 7, depth 0 unless noted) | class |
|---|---|---|
| before 0240 | 16 splits a block graph, 8 on the CPU: each Markov ARGMAX and the BF16 `markov_w1` row a CPU island, 7 a propose at 0.50-0.54 ms (one island in isolation: 0.48 ms overhead, a 14.7 us round trip, the 781 KiB column read in 382 us) | `measured-here` |
| 0240 + the F32 `markov_w1` | the block graph has 1 CPU split left, the anchor's GET_ROWS of the target's host-resident `token_embd`, before any device work | `measured-here` |
| before 0241 | the full chain is 37.67 of the 42.08 ms device propose: 14 vocabulary-wide ADDs at 1.75 ms (one work-group a row, V mod 4 = 2), 7 cumulative CONCATs at 9.61 ms, 7 `markov_w2` GEMVs of 205 MB at 3.37 ms (at bandwidth) | `measured-here` |
| 0241, width 3 | propose 27.65 -> 6.75 ms a verify, verify 42.59 / 42.43 ms; 49.23 against 37.15 t/s (+32.5 %), width 3 with K = 256 against width 3 without the shortlist | `measured-here` |
| what stays vocabulary-wide | the head on the block's rows (1.16 ms), its pad cut (0.02 ms), the ordered top-k over the 8 rows | `measured-here` |

### Acceptance

| arm | accept a verify | class |
|---|---|---|
| width 7, no shortlist (three rounds of five continuations) | 32.6-37.5 % | `measured-here` |
| width 3, no shortlist (the same rounds) | 49.4-55.7 % | `measured-here` |
| width 3, K = 128 / 256 / 512 (two rounds of five, depth 0) | 48.7 / 49.6 / 51.6 %; 48.55 / 51.26 / 52.68 t/s; propose 6.73 / 6.75 / 6.79 ms a verify | `measured-here` |
| the reference, fixed width, its shortlist, the Arc Pro B70 | 50.2 % | `paper` |

**The shortlist's price** at depth 0, width 3, K = 256 against no shortlist on the same continuations: 48.58 %
against 55.67 %, -7.09 points (SE_d 3.90; pooled over the offered drafts -6.96). The probe (two untimed runs, 1,594
and 1,441 lines, 0.4 % unpaired, no unknown draw) predicts 4.91 points from the 12.4 % of offered positions whose
full-chain pick lies outside the top 256, with no divergence inside it and the tripwire 0: GREEN by the
pre-registered rule, inside a band of 7.80 points set by the measured side's spread (`measured-here`). The
prediction sits under every measured view (7.09 paired, 6.96 pooled, 9.08 between the two probe runs); the rest
of the gap is open, most likely the probe's estimate of the accepts after a counterfactual hit, which it takes from
the run without the shortlist (`inferred`).

### 0243b and 0246 on the card

`measured-here`, the Arc Pro B60, one lane of 262,144, width 3, greedy, six short prompts at 512 completion tokens:

| arm | accepted / rejected, prompts 1-6 |
|---|---|
| shortlist 512 (before 0246, after 0246 with the flag given, after 0246 with the flag absent: equal in every field) | 36/12, 99/45, 108/84, 117/126, 32/22, 134/142 |
| the full chain's ids (0243b; and after 0246 with `--llama-dflash-shortlist 0`, exactly equal) | 37/8, 100/41, 114/60, 117/126, 32/22, 133/146 |

The ids path was reached (its load line, no fallback warning in 12 requests); its accept 47.7-82.2 % a prompt
against the shortlist's 48.1-75.0 %. The answers, reasoning text, finish reasons and token counts are the same
bytes in both arms, which is not a proof: under greedy decoding the verify emits the target's tokens whatever the
drafter proposes. The full chain's propose cost 0.27-1.78 s a request against the shortlist's 0.11-0.62 s at 512
tokens, which is 0241's reason, not a measurement of 0243b. Nothing was timed against the logits path.

### The CPU check

`measured-here`, the recipe host's CPU, a variant of the IQ4_NL target whose lm head is Q4_K (the card file has
Q8_0), the pin's `llama-speculative-simple`, draft max 5, greedy:

| run | tokens a verify step | rule |
|---|---|---|
| the full 4,096-token fixture, 256 tokens | 4.544 (202 of 283 drafts) | 4.0-5.3: met; the generated `binary_search` right on 2,000 random sorted lists |
| the short prompt (602 ids, 64 tokens), green | 3.941 | — |
| R1, the taps one visit late | 2.913 | under 2.0: **not met** |
| R1b, the four features reversed | 1.806 | below 2.0: met |
| R1c, three visits late | 1.757 | below 2.0: met |
| R1d, the features zeroed | 1.102 | at or near 1.0: met |

Acceptance depends on the features, their order and the tap depth, graded. The tap's tensor and indexing equal the
reference runner's (`code`, both sides); a numeric comparison needs features dumped from the reference stack.

The rollback (0217): before the fix 158 of 256 (`n_rs_seq`, batch) cells abort; after it 2,336 of 2,336 cells pass,
1,824 with a rollback, worst NMSE 2.65e-08 against a context without snapshot planes; the slots written in ascending
order fail all 2,336 (`measured-here`, CPU, tiny random `inkling2` and `inkling2_loop`). On the short prompt the
rollback sits under the floor of two batch partitions (max logit difference 8.58e-06 against 1.29e-05), the restore
switched off 13.51 (criteria (i) and (ii) met).

A byte-equal greedy text was the first criterion and is retired: the DSpark text left plain greedy at token 39 by a
0.043-logit margin, and every row decoded by or after a one-token batch sits 0.3-3.4 logits from batched decodes on
this CPU path, with or without a drafter (`measured-here`). So any batched verify, the MTP verify included, is not
reproducible against a run without speculation at temperature 0; a sampled text is not affected (`inferred`).

### The injection product at 9-15 rows

The one DOWNGRADE key on the DSpark arm of the release evidence: `MUL_MAT bf16 k=2304 cols=5-15 generic`, about
2.34 ms once a prompt, not on the propose path (1.8.4, `measured-here`). The product is the drafter's context
K/V projection (`attn_k_ctx` / `attn_v_ctx`, 2,304 -> 1,024, bfloat16 as converted) over an injected chunk of 9-15
rows (`inferred` from 0215 and the driver: the block is 8 rows and a verify's injection fewer, so only a prompt
piece reaches 9-15). A BF16 tensor is held as f16 on the device (`code`, 0109), and the f16
paths have kernels for 1, 2-8 and 16+ columns (`code`, 0110's dispatch comment); `5-15` is 0100's bucket label for the generic GEMM.

### Decisions

- The rollback fix is 0217's narrow one; the port of ggml #31584 (views bounded by the bytes their strides reach) is
  a later change that removes it: operator.
- Byte-equality with plain greedy is retired; criteria (i)-(iv) replace it: operator, 2026-11-25.
- R1's "under 2.0" stays on record as not met; no threshold is restated after the run: operator, 2026-11-25.
- A DSpark drafter runs the shortlist at K = 512 when the flag is absent (1.8.4, 2026-11-29; the reference's coding
  profile serves 256); `0` is the explicit full chain, a DFlash2 drafter stays off.
- The code default width is the reference's 7 until the width leg's rule says otherwise (0218).

## Open

- **The KL gate**, the answer-level bar at T = 1 and at the served verify widths, against the CPU base, DSpark off
  as the baseline arm. The base arm is captured CPU-only with device proof since `tools/kld_capture.py`'s change
  (CHANGELOG, toward 1.8.5); its run against the real reference binary on a card host is itself owed.
- **Width 5 against 7** at the three depths, by 0218's rule. The rows on record are at width 3 (and the accept
  rows at 7); 7 is the code's default.
- **0243b**: accepted / rejected counts equal to the logits path's on a card run, and its speed against the logits
  path.
- **The 9-15-row injection product** (a 1.8.5 item): an f16 kernel for 9-15 columns, or the driver cutting such a
  chunk into 8 + rest; each priced against the 2.34 ms once a prompt (`inferred`, no card leg).
- **Device-resident taps** (the reference's `store()`, `dspark.py:130-164`: the taps mixed and projected on the
  device): the reference's mechanism, not built here; an operator question. Priced by the prompt pass's -5.1 % at
  32k and the 36 KiB a token the taps cross the bus twice for (`inferred`: no profile separates the round trip
  from the drafter's injection forward).
- **Several lanes without `--lane-ctx`**: a draft decode split into ubatches returns the last ubatch's ids only,
  so a lane can draft nothing that step, without a line; the answers stay right. Strata drafts several
  conversations' blocks in one pass (`ds4_model.cu:10994`).
- **The shortlist's unexplained accept gap**: 7.09 measured against 4.91 predicted points (inside the gate's band).
- **A drafter the shortlist does not serve**: the fallback to the full chain is unit-tested (reds 14 and 15) and has
  never run; no drafter with a confidence head, reduced vocabulary or scaled `markov_w2` exists here.
- **Probabilistic drafts with block verification** (the reference's coding profile, `serve-coding-agent.sh:22`;
  #32218's in-graph draw with a verifier that reads the draft distribution `q`): the reference's mechanism, not
  built here; an operator question. Lossless either way; its price is acceptance at the served temperature, not
  measured (no reading from the code).
- **Adaptive width** (`dspark.py:322-327`, a 0.75 confidence cut over probabilistic proposals): the reference's
  mechanism, not built here; an operator question. Not priced (acceptance, no reading from the code).
- **The 8-bit global drafter K/V** (`INKLING2_DRAFT_FP8_GLOBAL`): the reference's mechanism, not built here; an
  operator question. At 262,144 cells one byte an element is 512 MiB against `--llama-dflash-kv q8_0`'s 544 MiB and
  f16's 1,024 MiB (`inferred` from the layer's shape).
- **The drafter forward as a replayed graph** (`INKLING2_DSPARK_GRAPH`): the reference's mechanism, not built here;
  an operator question. Its ceiling is the host side of the propose, at most the 6.75 ms a verify that the whole
  propose takes at width 3 with K = 256 (`inferred`).
- **The CPU check (iii)**: the first divergence's token index and margin, and the KL item at the fixture's depth
  (the run's verified logits are 1.4e-03 mean KL from a batched reference at the first row, so the short prompt's
  floor is not the floor there); the same runs on the card file; the CPU equivalence of arcint's driver with the
  pin's on the fixture.
- **Memory at the unit's context**: the drafter's weights, its global layer and compute buffer, measured.
- **The Arc Pro B70**, and any target but Inkling 2 Mini: not measured.

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0214`-`0218`, `0240`-`0243`, `0243b`, `0245`, `0246`, each
  with its section in `contrib/llama.cpp/README.md` ("0218 and the arcint DSpark driver" carries the lossless
  argument and the deviation table; "DSpark CPU check (0214-0217)" the CPU record); the CHANGELOG's 1.8.4 entry;
  the switch rows in `docs/switches.md` (`GGML_OPENCL_ARGMAX`, `GGML_OPENCL_ARGMAX_RED`,
  `GGML_OPENCL_ARGMAX_FAIL` / `GGML_OPENCL_TOPK_ORDERED_FAIL`, `LLAMA_DSPARK_PROBE_RED`, `DSPARK_SHORTLIST_RED`,
  `DSPARK_PROBE_READ_RED`).
- In the applied tree: `src/models/inkling2.cpp`, `inkling2-loop.cpp` (the taps), `src/models/dflash.cpp`
  (`build_dspark_markov_head`, the `use_short` and `use_ids` branches), `src/llama-dspark-ids.h`,
  `src/llama-dspark-probe.h`, `src/llama-graph.cpp` (`build_conv_state_store`, `llm_graph_view_in_source`),
  `common/speculative.cpp` (0216), `ggml/src/ggml-opencl/kernels/argmax.cl`, `top_k_ordered.cl`.
- arcint on `development`: `src/exec/llama_dspark.cpp`, `src/exec/dspark_ring.h` (`kDsparkShortlistDefault`, the
  pick, the ring, the probe line), `src/exec/verify_walk.h`; `tools/inkling2_dspark_to_gguf.py` (the converter,
  `--markov-w1 f32` by default), `tools/dspark_probe_read.py`.
- Tests: `tests/test_dspark.cpp` (the `ARCINT_DSPARK_RED` builds), `tests/python/test_dspark_probe_read.py`; in the
  llama tree `test-dspark-shortlist` (CPU, `gpu` on the card), `test-opencl-argmax-sched` (`direct`, `refuse`),
  `test-backend-ops -o ARGMAX` and `-o TOP_K`, `test-llama-archs --rs-rollback` (ctest `inkling-rs-rollback`).
- The survey: [research-exl3-dspark-inkling](research-exl3-dspark-inkling.md); the model:
  [inkling2-mini-b60](inkling2-mini-b60.md).
