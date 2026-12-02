# inkling2-mini-b60 — serve Inkling 2 Mini on the 24 GB card, at the speed its design allows

**Open.** Served on the Arc Pro B60 since 1.8.0. Since 0263, 0268 and 0269 (`development`, toward 1.8.5), a start that
sets nothing runs the served configuration's four graph switches and the window-sized sliding-window cache; since
0274/0275 the four switches read one text rule. 1.8.4's release evidence, the Arc Pro B60 uncapped: decode 42.12 t/s at
depth 0 and 31.28 at 32k with DSpark off, 53.84 and 38.08 with it; prefill 1,105.4 t/s at 32k. Open: a served row on
the Arc Pro B70 (an operator question), the defaults' card rows for the other models, the weight format, and the
reference mechanisms under Open.

## Charter

Serve Thinking Machines' Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, Apache-2.0, revision `b85c3cfa`) on the
Arc Pro B60 through arcint's libllama engine, with:

1. the loop mechanism as the model defines it (core layers 6-17 run three times; every pass keeps its own KV and
   short-convolution state; passes 2 and 3 mix the previous pass's messages through rank-64 gates);
2. flash attention that carries the model's learned relative-position bias and per-head sinks inside the kernel
   (decode and prefill), not a dense per-head bias tensor;
3. the optimisations the references use (fused small ops, experts cached once across loop passes, the bundled DSpark
   drafter), not the naive graph;
4. a weight format chosen on measurement (Gate, "Weights").

This document is the model's umbrella: the served configuration, the release evidence, and one row for each lever
that has no document of its own. A lever with its own document is a pointer row here.

## The model (`paper`: config.json, the model card, the merged llama.cpp PRs)

26.4B parameters, 3.4B active; 128 routed experts, top 8, no shared expert; 24 physical layers, hidden 2304; 24 query
heads, 8 KV heads, head dim 128. Five sliding-window layers (window 1,024) and one global layer per block of six
(global: 5, 11, 17, 23). No RoPE: a learned relative-position bias table (`d_rel` 16, extent 1,024) added to the
attention scores; global layers also scale q by `1 + 0.1 log(max(1, (pos+1)/8192))`. Per-head sinks from a
projection, a sigmoid output gate, a QK L2 clip, V RMS-norm without gamma. Causal short convolutions (kernel 4) on K,
V, the attention output and the FFN output, carried as recurrent state per layer visit. Loop: core layers [6, 18), 3
passes, fixed; 48 layer visits per token; KV is not shared between passes (8 global KV streams). Vocabulary 201,024;
context 1,048,576. The q log-scaling on the global layers is exactly 1 below position 8,191, so a red case on it
needs a longer context than the port's CPU gate ran (`code`). A bundled 3-layer drafter ("DSpark", `mtp.safetensors`, blocks of 8). Released weights: experts
NVFP4, the rest MXFP8 (19.5 GB); ggml-org's GGUF conversion: BF16 52.2 GB, Q8_0 27.8 GB, IQ4_NL 17.6 GB. arcint serves
the IQ4_NL file.

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| llama.cpp mainline `690b87d8`: `5c008e00` (#32217), `dd099a6b` (#32294), `4ddf2b94` (#32381, the chat parser), `d998c676` (#32430), `8af68d48` (#32429, the mask), `a1f42226` (#32657), `29b52d39` (#32694, `src/models/inkling2.cpp`, `inkling2-loop.cpp`, `build_inp_mem_hybrid_iswa_rel`), `690b87d8` (#32704) | the model graph, its memory and hparams; every ggml op it uses exists at our pin `3e4dfa8` | the port, 0133-0139 and 0145 | `code` |
| llama.cpp #32740 (open; CUDA, ROCm, Vulkan; declined on OpenCL and CPU) | the bias as a table `[n_head, n_bins, n_tokens]` indexed by `[n_kv, n_tokens]` bins inside the FA kernel, `mask + bias` rounded to f16 once | 0140-0144, 0146; [inkling2-fa-bias-design](inkling2-fa-bias-design.md); the PR's op slots: Open | `code` |
| trellis-serve `fa::Kern` (the record and the reference kernel: `contrib/refkernels/trellis-fa/README.md`, on `development`) | prompt attention as one sub-group a (head, 8-row) tile over 32-key blocks, K/V read in place by 2D block reads, the bias read as a run of 16 bins, the sink as the initial softmax state | the FA port, 0193-0199q2, 0223-0226b, 0232, 0234, 0268 | `code` |
| trellis-serve `xpu/exl3xpu/inkling2/fused.py:41` (`_mix_kernel`; call sites `sgl_model.py:612-658`) | the depth mix as one launch a mix call, a token a program, fp32, an output RMSNorm folded in | `GGML_OP_DEPTH_MIX`, 0204-0207 | `code` |
| the vLLM-XPU Inkling port `6b71b90`, `inkling_xpu/csrc/loop_control.sycl` (`check_rows`, `control_many`); its base trellis-serve `8f8e2fc`, `sgl_model.py` `_control` | the loop controller fused at 1-8 rows, q, k and v in one launch set, the layer's RMSNorm folded into the last launch, int8 weights with f16 scales; prompt rows on a torch chain | `GGML_OP_LOOP_CONTROL`, 0221 (more than 8 rows) and 0226 (1-8 rows, the reference's geometry, the model's F32 weights) | `code` |
| trellis-serve `xpu/exl3xpu/inkling2/dense.py:68` | the dense projections as oneDNN's bf16 GEMM | not built here (Open) | `code` |
| the GodGMN `inkling-rdna3` branch (`docs/inkling-rdna3.md`) | L2 clip, loop controller, depth mix, short conv and concat + state store fused: ~7,650 -> ~3,000 kernels a token, decode 31.9 -> 64.0 t/s on an RX 7900 XTX; the bias computed in the kernel from the static per-layer weight (16 MACs a row and key, no per-token table) | the clips 0158, the controller 0221/0226, the mix 0204-0207, the conv line ([inkling2-conv-chain](inkling2-conv-chain.md)); the in-kernel bias is not built (Open) | `paper` |
| TensorFold's Inkling 2 runner (read in [inkling2-fusion-plan](inkling2-fusion-plan.md)) | ~533 launches a token; the conv read by its consumer | [inkling2-conv-chain](inkling2-conv-chain.md) | `code` |
| vLLM #69028 | stacked controller GEMMs, the FP32 merge fused with RMSNorm | the controller as one op (0221/0226) | `paper` |
| llama.cpp #32744 | the MoE cache held the loop layers' experts three times (19.2 against 28.4 t/s) | experts held once per physical layer; the loop's cache slots alias them (0138) | `paper` |
| llama.cpp #32218; the vLLM-XPU port's `dspark.py` | the bundled drafter | [inkling2-dspark](inkling2-dspark.md) | `code` |

The references' speeds are their own claims and were not measured here.

## Gate

- **Port fidelity (CPU):** the ported libllama on our pin, CPU backend, against mainline `690b87d8` CPU on the same
  GGUF and prompts: mean KL <= 1e-4 nats, argmax agreement >= 99.9 % (it is the same code; a larger gap is a port
  defect).
- **Answers on the card** (the answer-level bar, `CLAUDE.md`): the card arm against the CPU base, next to the
  baseline arm on the same card and window: mean KL at most 0.03 nats worse, argmax agreement at most 1 point lower;
  the capital; the needle; the acceptance task. The first baseline arm was mainline llama.cpp's Vulkan backend on the
  same Arc Pro B60 and GGUF; a lever's baseline is the arm without it. On that arm a capital check through mainline's
  server spent 600 tokens reasoning at the template's default effort (0.9) without an answer: unchecked, not wrong
  (`measured-here`, the B60 at 165 W).
- **Speed, per phase:** decode and prefill at the depths a row names, against the baseline arm on the same card and
  power limit; a served figure inside the run-to-run spread carries no claim. The published RDNA3 / Ampere numbers
  are context, not the gate.
- **A default:** a switch becomes the unset value only on its own KL row (on against off, the others on) against the
  CPU base on one card in one window, and an agent-level check on the configuration that serves it.
- **Weights:** native NVFP4 experts (the released bytes) against a requantized GGUF, by the answer-level bar and
  decode speed; an iwolucion search only if the budget demands a smaller file.
- **KL bases:** a CPU base is made CPU-only with the three graph switches at `0` (`tools/kld_capture.py` forces
  `GGML_OPENCL_DEPTH_MIX=0 GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0`, refuses any other value with exit 3,
  refuses a reference binary that lists a non-CPU device, and records `base_env` / `base_devices`), so a base stays
  comparable with the earlier rows. Rows within the KL bar across batch sizes have a floor that is the model's (DESIGN
  §3.4 rule 6: on CPU, n = 1 against n = 6 moved Inkling's logits by 4.0e-4 / 2.3e-3 nats, `measured-here`).

## Current state

**Power.** Through 1.8.3 the cards were measured capped: the Arc Pro B60 at 165 W, the Arc Pro B70 at 220 W. From
1.8.4 on they are measured uncapped, at their default limits: the B60 200 W, the B70 275 W (CHANGELOG 1.8.4). Each row
names which; a number of one kind is not compared with one of the other. Model: Inkling 2 Mini IQ4_NL (ggml-org) in
every row.

**The served configuration** (named "the unit's line" in the CHANGELOG): K q8_0 / V q4_0 (the operator's 8:4 target,
2026-11-26), 262,144 cells, the window-sized sliding-window cache, ubatch 1,024, `--tool-grammar`, the depth mix, the
FA port with its key split, the loop controller at `f32`, the int8 expert tile at 64 pairs
(`GGML_OPENCL_KQ_MM_ID_I8_XT=64`), `GGML_OPENCL_Q8_2D=2` (the operator, 2026-11-29); DSpark width 3, shortlist 512
where a row says DSpark. Each switch's row is in `docs/switches.md`.

### The code defaults (0263, 0268, 0269; arcint's `--llama-swa-window`)

With nothing set, Inkling 2 Mini runs what the served configuration sets. Only the unset case changed; `0` or `off`
turns a switch off, and `--no-llama-swa-window` keeps the library's full-size cache (`code`).

| what | unset since 0269 | unset in 1.8.4 | reader |
|---|---|---|---|
| `GGML_OPENCL_DEPTH_MIX` | on, the output norm folded | off | the model, the graph inputs, the backend |
| `GGML_OPENCL_LOOP_CONTROL` | `f32`: from 1 row, 1-8 rows on the small pair | off | the model, the backend |
| `GGML_OPENCL_FA_PORT` | on | off | the model, the graph inputs, the backend |
| `GGML_OPENCL_FA_PORT_SPLIT` | on | off | the backend |
| `--llama-swa-window` | on for `inkling2` / `inkling2_loop` only (`swa_window_model_default`, `src/core/swa_window.h`) | off | arcint's load |
| `GGML_OPENCL_FUSE_CONV_ADD` | `tail` (0288; [inkling2-conv-chain](inkling2-conv-chain.md)) | off | the backend |
| `GGML_OPENCL_Q8_2D`, `_KQ_MM_ID_I8`, `_I8_XT`, `_KQ_MM_ID_I8_2D`, `_DYN_CONV`, `_KQ_ID_GROUP`, DSpark | off (opt-in) | off | — |

Every reader goes through one pure function a switch (0263's tests, 0268's sites), so no two readers can disagree on a
default (`code`). The load line says who decided: `(the Inkling default; --no-llama-swa-window turns it off)` or
`(set by --llama-swa-window)`. Dory's `--llama-dory-kv last_loop` is refused only with the flag itself, never by a
default (`swa_window_dory_refused`). No other model's graph code reads one of the four switches (`code`).

Each default's row (`measured-here`, 2026-11-29, the Arc Pro B60 uncapped (200 W), the served configuration; each
switch on against off with the others on). KL against the CPU base, on minus off, mean KL / top-1:

| switch | 2,048 tokens (6 chunks) | 32,768 tokens (1 chunk) | prefill at 32k, on / off | a verify step, depth 0 / 32k |
|---|---|---|---|---|
| loop controller | +0.00005 nats / -0.23 pt | +0.00014 / +0.01 | 1,048 / 1,009 t/s (+3.9 %) | -13 % / -10 % |
| depth mix | -0.00053 / +0.24 | +0.00019 / -0.01 | 1,048 / 861 (+21.7 %) | -23 % / -18 % |
| FA port with its split | -0.00028 / -0.15 | -0.00008 / -0.10 | 1,048 / 850 (+23.4 %) | level (it acts on prompt batches) |
| window cache | 0.00000 / 0.00 | -0.00017 / +0.06 | 1,048 / 956 (+9.6 %, both at 36,864 cells) | -36 % at 32k |

The served configuration itself: 0.0083 nats / 96.68 % at 2k, 0.0153 / 96.69 % at 32k; with nothing set the 2k row
reproduces it exactly (0.008307 nats). Speed rows: two alternating served pairs an arm, DSpark width 3, greedy.
Without the window cache a 262,144-cell start does not fit the 24 GB card. Served, one sampled request an arm, unset
against every switch off: 54.2 against 81.3 ms a verify step, warm prefill 902 against 693 t/s (the off arm at 36,864
cells with the full-size cache, the unset arm at 262,144).

- **What did not improve:** with the loop controller on, greedy decode at depth 0 read 45.5 against 49.9 t/s
  (-8.7 %). The step is faster; on that greedy text the drafter accepted 41 % with it on against 60 % off, so a step
  yielded fewer tokens. At 32k the same pair reads 41.1 against 38.1 t/s (+7.8 %) (`measured-here`). Where the
  drafter's acceptance moves with the text, a pair is read per verify step, not by t/s.
- **The window cache's price:** a prefix cut below the window resumes from a checkpoint or prefills again. In two
  agent-loop runs on the served configuration the re-prefilled share was 0.91 % and 1.53 %, at most 22.8 s over
  about 96 minutes (`measured-here`).
- **The agent check:** those two agent-loop runs ran with exactly these switches and the window cache, so the defaults
  serve no configuration that was not checked.
- **The KL bases:** a CPU base made with a bare environment now carries the fused depth mix (the CPU serves the op)
  and the port's graph inputs; hence `kld_capture.py`'s forced block (Gate).

### One text rule for the four switches (0274, 0275)

`ggml_inkling_switch_value` (`ggml/src/ggml.c`) reads `GGML_OPENCL_DEPTH_MIX`, `GGML_OPENCL_LOOP_CONTROL`,
`GGML_OPENCL_FA_PORT` and `GGML_OPENCL_FA_PORT_SPLIT` at all twelve reader sites: `1`, `on`, `true`, `yes` are on;
`0`, `off`, `false`, `no` are off; a switch's own mode word keeps its meaning (`nofold`; `f32`, `bf16`, `f32-t2`,
`f32-prompt`, `f32-onewg`, `all-layers`); letter case never matters, nothing is trimmed. Any other text, the empty one
included, is the unset case after one WARN a switch a process: `ggml: <NAME>=<text> is not a value of this switch
(<values>): the unset value is used (<default>)` (`code`). `GGML_OPENCL_FA_PORT_SPLIT_FORCE` keeps its own integer
reader. Against 1.8.4's texts:

| switch | reads differently |
|---|---|
| loop control | an unknown text runs `f32` after one line (was: two lines, the arm off); `on` / `true` / `yes` run `f32`; `false` / `no` / `OFF` are off; mode words in any case |
| depth mix | `false` / `no` / `OFF` are off (were on); `NOFOLD` is `nofold`; an unknown text is on with the line (was on without) |
| FA port, key split | `on` / `true` / `yes` are on (were off, `atoi`); `x` or the empty text is on after the line (was off); `2`, `-1`, ` 1` on with the line |

Evidence: the parse cell 523 of 523, the site cell 17 of 17, the source cell 10 of 10, each red arm red on its rows
(`measured-here`, the recipe host, no card). On the card (`measured-here`, the Arc Pro B60 uncapped (200 W), four fresh
served processes: every switch `on`; `OFF`; mode words and non-values mixed; every switch `bogus`): the TAKEN lines
of the backend's five reader sites and the model's follow each word, one WARN a switch for a non-value, the answers
right; unset, the 2k KL is the configuration's line (0.008307 nats, 96.676 %).

### Release evidence, 1.8.0 to 1.8.4

All `measured-here`, the Arc Pro B60.

| release | power | configuration | result |
|---|---|---|---|
| 1.8.0 | 165 W | llama-bench, flash attention on, the window-sized SWA cache (llama-bench's) | pp512 429.1 / 397.4 / 337.5 and tg128 36.6 / 33.7 / 29.9 t/s at depth 0 / 4,096 / 32,768; mainline Vulkan on the same card 33.3 / 32.3 / 30.1 and 8.3 / 10.1 / 10.2. KL against the CPU base 0.0019 at 2k; at 32k 0.005965 / 98.065 % at q8_0 KV (f16 0.005306) after 0152; the acceptance task 10/10 at effort low and medium; the needle at 64,000 tokens |
| 1.8.1 | 165 W | served once: 262,144 cells, `--llama-swa-window`, q8_0 KV, ub 1,024, the int8 expert tile, its wide band and the tiled transpose on | prefill 764.3 t/s without the depth mix and the port, 908.0 with the mix, 874.5 with the port, 1,067.5 with both; decode 35.3-35.4 in every arm; the answer right; checkpoints refused at q8_0 (the follow-up re-read its prompt) |
| 1.8.2 | 165 W | the served flags | 21 of 21 word turns and 4 of 4 tool turns reused the prefix cache, against 1 of 4 on 1.8.1 (the tokenizer's `ignore_merges`, 0210; tool call ids unique across turns) |
| 1.8.3 | 165 W | 8:4 with every 1.8.3 switch (`GGML_OPENCL_Q8_2D=1`, `_KQ_MM_ID_I8_XT=64`, `_LOOP_CONTROL=f32`, `_FA_PORT_SPLIT=1`, `--tool-grammar`) against the 1.8.2 served configuration at 8:8 | 3 rotated rounds, every round above every round of 8:8: prefill +17.9 % at 4k (1,304 / 1,106 t/s), +20.0 % at 32k (1,096 / 913); decode +9.4 % at depth 0 (42.96 / 39.27), +9.1 % at 32k (31.38 / 28.76). The capital and the needles at 44k and 131k right; the acceptance battery 9 of 10 runs at 10/10 against 8:8's 7 of 10 (sampled). KL 0.0084 against 0.0026 at 2k, 0.0151 against 0.0059 at 32k, top-1 -1.4 to -1.7 pt: the known price of 8:4 |
| 1.8.3 | 165 W | the same, one agent-level run (a coding agent at thinking medium; the task: 35 JIT trace aborts in one benchmark script, to be fixed with a regression test and the CI script) | PASS: one commit after ~120 min, 190 turns, 189 tool calls; 0 thinking loops, 0 duplicate calls, 0 call leaks; the grammar armed on 190 turns, 0 rejects; no card fault |
| 1.8.4 | uncapped (200 W) | the release candidate against the installed 1.8.3, the served flags with `GGML_OPENCL_Q8_2D=2`, 6 pairs a depth | DSpark off: decode 42.12 / 42.06 t/s at depth 0 (SE 0.005), 31.28 / 31.29 at 32k; prefill at 32k 1,105.4 / 1,086.2 (+1.8 %, SE 0.29). DSpark on against off: decode +27.8 % at depth 0 (53.84, SE 1.43), +21.7 % at 32k (38.08, SE 0.99); prefill at 32k -5.1 %. Answers 15 of 15; one known DOWNGRADE key (`MUL_MAT bf16 k=2304 cols=5-15 generic`, the drafter's injection product); 77k not measured |
| 1.8.4 | uncapped (200 W) | a fresh Debian trixie container, the candidate's .deb, the served flags and DSpark | the spill guard refused 262,144 cells (24,500 of 24,480 MiB, compute runtime 26.35); at `--n-ctx 260608` it loads, the capital right, a tool call with a TAB in its string argument correct |

The 1.8.4 KL rows of the controller and of `GGML_OPENCL_Q8_2D=2` are in the lever table below. On the Arc Pro B70:
1.8.0 llama-bench at 220 W pp512 671.9 / 640.6 / 561.4, tg128 45.3 / 41.6 / 39.0 t/s at depth 0 / 4k / 32k, the same
KL and the acceptance task 10/10 at effort low; the needle at 64,000 and 120,000 tokens at 131,072 cells
(`measured-here`). Decode gains 23-30 % on a card with +33 % dense decode bandwidth: Inkling's decode is bound by its
launches a token more than by bytes (`inferred`). No served configuration row exists on the B70 (Open).

### The levers

One row for each lever without a document of its own; a pointer row where one exists. Card rows `measured-here` on the
Arc Pro B60 at 165 W unless the row says otherwise.

| lever | patches | switch, default | measured | open |
|---|---|---|---|---|
| small CONCAT / REPEAT kernels | 0147 | on | tg128 23.40 -> 28.48 t/s (+21.7 %) at depth 0, 22.60 -> 26.75 at 4k | — |
| the depth-mix states as one stack | 0148 | on | CONCAT 548 -> 288 and REPEAT 120 -> 0 nodes a decode graph; tg128 29.09 -> 29.50 | the partial-offload fault (Known limits) |
| strided f32 SIGMOID | 0149 | on | the expert activation's gate (a view) was a CPU split a MoE visit, 48 a token; pp512 185.0 -> 417.9, tg128 29.50 -> 34.86 t/s | — |
| SITU as one GLU op | 0150 | on | -384 kernels a token, tg128 +4.9 % | — |
| decode kernels: Q8_0 MUL_MAT_ID on the int8 dot, split-K for few-row matvecs, the three norm clips as one op | 0156-0158 | on | decode 36.59 -> 38.93 t/s (+6.4 %) at depth 0, 33.72 -> 35.69 (+5.8 %) at 4k; KL inside the bar on every production model, at micro-batch 1 too | — |
| the sigmoid MoE router as one launch | 0159 | on (`GGML_OPENCL_FUSE_TOPK_MOE=0` off) | KL 0.001950 (0.001988 at micro-batch 1) against 0158's 0.001999 / 0.002078; decode at 4k +0.6 to +1.2 % | — |
| Q8_0 expert prompt tile; its 512-column band; 64 pairs; 2D-block int8 GEMM | 0167-0169, 0190-0192, 0222, 0264-0267 | the tile on; the rest opt-in | [int8-dpas-prompt-experts](int8-dpas-prompt-experts.md) | there |
| the depth mix's F32 products on a batched tiny-K kernel and a batched split-K GEMV | 0170-0172, 0175-0180 | on (`GGML_OPENCL_F32_SMALLK=0`, `_F32_SMALL_M=0` off) | pp4096 at ub 512 522.5 -> 628.2 t/s (+20.2 %); KL 0.001979 against 0.001952; the 27B and Flash-Next identical logits | — |
| transposing copies as a tiled transpose | 0187 | opt-in (`GGML_OPENCL_CPY_TRANSPOSE=1`) | pp4096 +6.8 / +6.9 / +6.4 % at ub 512 / 1,024 / 2,048 (I8 + WIDE on); KL 0 against off; eligible copies in Inkling only | decode (eligible at T = 1, not measured) |
| FA port: prompt attention after `fa::Kern`, a q8_0 K / q4_0 V read in place, the key split | 0193-0199q2, 0223-0226b, 0232, 0234, 0268 | on since 0269 | 1.8.1, q8_0 KV, ub 1,024: pp4096 817.2 -> 945.8 t/s (+15.7 %); paired against the off arm 0.002083 nats where one-ulp noise moves 0.002069. 0223 split: +2.0 % at 40,960. 0225 at 8:4: KL against port-off -0.0004 nats / -0.13 pt at 2k, +0.00003 / -0.25 at 32k. Default row above | 0226b's card rows; 0212's test-backend-ops runs; the `GGML_OPENCL_FA_PORT_*` debug hooks in production code |
| the depth mix as one op | 0204-0207, 0211 | on with the fold since 0269 (`nofold`) | 1.8.1, q8_0 KV, ub 1,024: pp4096 816.4 -> 979.2 t/s; with the port 1,171.4 (f16 KV 1,215.7); 99.1 ms a pp4096 pass against the chain's 765 and the reference's 399; the task battery 8 of 8 on and off. The card's red band: per-row NMSE 1.649, 36 of 36 rows (1.8.4). Default row above | the patch README's open list: the launch does not re-call the refusal rule; the knob-off dispatch still counts the nodes; two wrong comments in 0205; the reference readings without their tree and commit; `GGML_OPENCL_DEPTH_MIX_OPTS` in the production dispatch |
| checkpoint restore at q8_0 / q4_0 (view writes), split writes | 0209, 0230, 0231 | on | [kv-checkpoint-restore](kv-checkpoint-restore.md) | there |
| the tokenizer's `ignore_merges` (mainline `d2bceda3d`) | 0210 | on | 337 vocabulary words were split (` welches` -> ` `, `welch`, `es`), about one in 18k-24k tokens; served, two of two turns with ` welches` missed the cache on 1.8.1; CPU red / green on three words (`measured-here`) | a sampled split the tokenizer would not produce: the stored output ids, [turn-prefix-reuse](turn-prefix-reuse.md); its card row is owed |
| the bias's GQA decode variant falls back to the split kernel | 0212 | on | [inkling2-fa-bias-design](inkling2-fa-bias-design.md) | there |
| dense Q8_0 prompt products on the 2D-block GEMM | 0220 | opt-in; `=2` (int8) is the served setting | 1.8.3: the 4,096-token pass 1,176.5 -> 1,230.1 t/s (`=1`, +4.6 %), 1,255.3 (`=2`, +6.7 %). 1.8.4, uncapped (200 W), `=2` against `=1`: -0.000134 nats / -0.05 pt at 2k, +0.000171 / +0.15 at 32k | the int8 arm stays opt-in in the code (operator) |
| the loop controller as one op | 0221, 0224, 0226 | `f32` since 0269 | 0221 (> 8 rows, q8_0:q8_0): the 4,096-token pass 1,121 -> 1,170 t/s (+4.4 %), 1,152 launches fewer a chunk. 0226 (1-8 rows, q8_0:q8_0): a control 6.1 us against the chain's 25.8; plain decode +9.3 % at depth 0 (39.24 -> 42.90), +6.6 % at 32k; served decode +8.9 %. At 8:4, uncapped (200 W), `f32` minus off: +0.000049 nats / -0.08 pt (1,024-row batches) and -0.000021 / +0.05 (8-row) at 2k; +0.000197 / -0.03 and +0.000011 / +0.11 at 32k. Default row above, with its greedy-acceptance note | the reference's folded norm and launch set (Open) |
| the call grammar under `--tool-grammar` | — | opt-in, set in the served configuration | [clean-turns](clean-turns.md) | there |
| DSpark | 0214-0218, 0240-0243b, 0245, 0246 | opt-in (`--llama-dflash-gguf`) | [inkling2-dspark](inkling2-dspark.md) | there |
| the short convolutions | 0260-0262, 0282, 0283, 0288, 0293-0296 | `tail` since 0288; C3 and C4 opt-in | [inkling2-conv-chain](inkling2-conv-chain.md) | there |
| the verify's routed experts once per row group | 0251-0256 | opt-in | [grouped-expert-verify](grouped-expert-verify.md) | there |
| the device trace and its fusion catalogue | 0276-0279, 0289-0292 | opt-in | [fusionator-trace](fusionator-trace.md) | there |
| the window-sized SWA cache with checkpoint resume | 0153; `src/core/swa_window.h` | on for Inkling since the defaults entry | KV at 131,072 cells, f16, 24,576 -> 4,336 MiB (CPU); a full Inkling window checkpoint 163.7 MiB at f16; 1.8.1, q8_0 KV, 49,152 cells: VRAM 21,334 -> 17,382 MiB, decode after a 15,790-token prompt 20.6 -> 30.5 t/s, needles at 120k and 250k at 262,144 cells | a default for any other model (Dory and Gemma have no card row with the flag) |
| the spill guard and the admission tiers | 0160, 0173 | on | [admission-tiers](admission-tiers.md); Inkling is "optimized for" | there |

Measured and not taken (`measured-here`, CPU, 2026-11-22): a loop self-draft (one pass: same top 70.4 %, two
passes 76.3 %, no gain at a draft cost of 0.5-0.75 forward a token); expert reuse across passes (consecutive passes
share 58 % of the experts; the model is resident, nothing to prefetch). The output head (Q8_0, 0.49 GB a token)
requantized from BF16: Q6_K mean KL 0.000115, same top 99.19 %, -23 % bytes; Q4_K 0.00116 / 98.37 %, -47 % (CPU,
against the Q8_0 head's logits): inside the bar, worth ~0.25-0.5 ms a token (`inferred`); it goes with the weight
format. The effort curve (1.8.0, 8 points x 5 tasks x 2 runs, `measured-here`): only long tasks scale with
`reasoning_effort`, and 0.0 does not minimise reasoning; its table is not in the repository.

### The port and first light (2026-11-22)

All `measured-here`; the Arc Pro B60 at 165 W.

- **Port fidelity, CPU:** against mainline's CPU build on the IQ4_NL GGUF (English and code, 3 chunks of 2,048): mean
  KL < 5e-7 nats, max 0.000055, same top 99.967 %, PPL 3.485480 against 3.485478; the red case (2 loop passes instead
  of 3) 0.499 nats, same top 76.3 %. ggml SCALE on row-strided views took mainline's loop (red first: the pin failed
  the view cases at NMSE 0.65-1.32).
- **The bias through the indexed FA op** (0146): CPU, both arms (indexed, and the dense fold with the op declined)
  KL 0 against mainline; red (the table read dropped) 4.01 nats on the indexed arm only. On the card KL 0.00199, same
  top 98.53 %; llama-bench pp512 183.9 / 177.5 / 164.1 and tg128 24.0 / 22.6 / 20.8 t/s at depth 0 / 4k / 32k, +54 %
  prompt and +13 % decode at 32k over the dense fold. The acceptance task, sampled (temperature 1.0, effort low),
  interleaved: the dense fold 50/60 (one 0: the function declared `local` where the task asks for a global), the
  indexed op 60/60; a greedy run flipped to the same `local` slip, which both builds show. The FA suite 3,171 / 3,171 on the card; the 9-64-row
  single-batch shape is declined on purpose (`reason=row-blocks`).
- **The host gap:** a decode token was 6,730 kernels, 25.9 ms of device time in 33.9 ms of wall time after 0148;
  unitrace (~3.6 us host a launch, 49 blocking reads) and `GGML_SCHED_DEBUG=2` named a CPU split per MoE visit, which
  0149 removed (CPU splits 49 -> 1 a graph). The same check on the other production models' decode graphs (flash
  attention on, q8_0:q4_0 KV) found one CPU split each, the token embedding; Flash-Next with its experts on the CPU on
  purpose has only those and the embedding there. arcint's MTP draft graphs were not in this check.
- **Chat:** an Inkling dialect in arcint; minja renders the shipped template, the golden render equal to mainline's
  byte for byte (`code`).

### Known limits

- **Every layer on the card.** A partial offload faulted at `-ngl 12`: the depth-mix state store (0148) is a graph
  leaf that CPU layers write through views (code reading; the fault `measured-here` on a development tree).
- **Compute runtime 26.35** holds about 341 MiB more device memory than 26.27: with DSpark on a 24 GiB card use
  `--n-ctx 260608` or runtime 26.27; the spill guard refuses and names the size (`measured-here`).
- **The defaults' reach is shown on Inkling only.** Not shown on a card: the other served models' graphs node for node
  with nothing set, a served start's load line, a Dory start, and the op suite with the knobs unset (0269's list; the
  unit tests and a source cell stand for them, `code`).
- The debug arms `GGML_OPENCL_FA_PORT_PROBE`, `_FA_PORT_RED`, `_CPY_TRANSPOSE_RED`, `_DEPTH_MIX_OPTS` and
  `_FA_BIAS_GQA_FAIL` give wrong answers or forced failures by design; none is for serving.
- llama.cpp's own tools split a model over every visible card; `-sm row` fails on OpenCL and `-sm tensor` is not
  implemented upstream for `inkling2_loop`. arcint loads on one card.

### Decisions

- The Arc Pro B60 first: operator, 2026-11-22.
- The prompt rows of the loop controller fused, beyond the reference's 1-8 rows, f32 by default and bf16 an opt-in
  variant: operator, 2026-11-25.
- K q8_0 / V q4_0 is the served target: operator, 2026-11-26.
- No int8 requantised path for Q6_K / Q5_K weights, not as a default and not as an opt-in
  (`docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md`, on `development`); lossy copies of weights are out, so
  0226 reads the model's F32 controller weights where the reference reads int8: operator, 2026-11-26.
- `GGML_OPENCL_Q8_2D=2` in the served configuration, the switch opt-in in the code, after its agent check: operator,
  2026-11-29.
- The conv tail is the default: operator, 2026-12-01 ([inkling2-conv-chain](inkling2-conv-chain.md)).

## Open

- **A served Inkling 2 Mini row on the Arc Pro B70**: an operator question, undecided. What exists: 1.8.0's
  llama-bench and needle rows at 220 W (above), the conv line's twins and ISA on the B70 at 275 W, and GitHub issue
  #8's B70 row for `GGML_OPENCL_LOOP_CONTROL=f32` (the reporter's, at the card's default limit: decode +22 % at depth
  0, 37.07 -> 45.25 t/s, +18 % at 4,096, +23 % at 32k; `paper`, not measured here). No served configuration, DSpark or
  default row runs on it.
- **The defaults' card rows** for the other models (Known limits).
- **The KL base on a card host:** `kld_capture.py`'s forced block and device proof against the real reference binary
  (its unit tests run with a stand-in, 48 cases).
- **The weight format:** native NVFP4 experts against the requantized GGUF, and the output head's Q6_K / Q4_K, by the
  Gate's weights row; not measured.
- **The depth mix's open list** and the FA port's (the lever table).
- **The loop controller's reference launch set**: q, k and v in one launch set, and the layer's RMSNorm folded into
  the last launch (`loop_control.sycl` at `6b71b90`, `control_many`, `control_output`). The reference's mechanisms,
  not built here; an operator question. The folded norm is priced at one launch a control, 2.3 us in the one-row
  profile, about 0.22 ms of a 26.1 ms one-row decode graph at 96 controls (`inferred`).
- **#32740's op slots** (`src[6]`, `src[7]`, `op_params[5]` for the table and the bin index): the reference's
  mechanism, not built here; an operator question. Those slots carry arcint's paged attention (`code`), so taking them
  means moving the paged attention's sources; its price is that move, not a speed (`inferred`).
- **The dense projections on oneDNN's bf16 GEMM** (trellis-serve `dense.py:68`): the reference's mechanism, not built
  here; an operator question. oneDNN's tile is not checked out, so it is not priced; 0220's section names reading it as
  the next step if the int8 arm stopped near 50-60 TOPS, and the dense Q8_0 2D int8 kernel runs 77.4 TOPS at a
  1,024-token chunk on the B60 at 200 W (`measured-here`, the CHANGELOG's 2D-block expert entry).
- **The bias computed in the kernel** from the static per-layer weight (GodGMN's form, 16 MACs a row and key, no
  per-token table of 98.4 KB): the reference's mechanism, not built here; an operator question. Not priced (no reading
  from the code).
- **The conv in its consumer's epilogue** (TensorFold): [inkling2-conv-chain](inkling2-conv-chain.md)'s Open.
- DSpark's open items: [inkling2-dspark](inkling2-dspark.md).

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0133`-`0139`, `0145` (the port), `0140`-`0144`, `0146`, `0152`
  (the bias in the FA op), and the lever rows' numbers; each with its section in `contrib/llama.cpp/README.md`; the
  CHANGELOG's 1.8.0-1.8.4 entries and "toward 1.8.5"; `docs/switches.md` (one row a switch); README "Inkling 2 Mini".
- In the applied tree: `src/models/inkling2.cpp`, `inkling2-loop.cpp`; `ggml/src/ggml.c` (`ggml_inkling_switch_value`,
  `ggml_inkling_switch_env`, the per-switch functions); `ggml/src/ggml-opencl/fa_port_gate.h`.
- arcint: `src/core/swa_window.h` (`swa_window_model_default`, `swa_window_effective`, `swa_window_dory_refused`),
  `src/config.cpp` (`--llama-swa-window`, `--no-llama-swa-window`), the chat dialect and the call grammar in
  `src/core/`; `tools/kld_capture.py`.
- Tests: `tests/test-inkling-defaults.cpp`, `tests/test-inkling-switch-parse.cpp`, `test-llama-archs --switch-cell`
  in the applied tree; arcint's `tests/test_swa_window_default.cpp`, `tests/python/test_inkling_defaults_sites.py`,
  `test_inkling_switch_sites_run.py`, `test_swa_window_default_sites.py`, `tools/test_kld_capture.py`.
- The line documents: [inkling2-conv-chain](inkling2-conv-chain.md), [inkling2-dspark](inkling2-dspark.md),
  [grouped-expert-verify](grouped-expert-verify.md), [fusionator-trace](fusionator-trace.md),
  [inkling2-fusion-plan](inkling2-fusion-plan.md), [inkling2-fa-bias-design](inkling2-fa-bias-design.md),
  [int8-dpas-prompt-experts](int8-dpas-prompt-experts.md), [kv-checkpoint-restore](kv-checkpoint-restore.md),
  [clean-turns](clean-turns.md), [admission-tiers](admission-tiers.md); the survey
  [research-exl3-dspark-inkling](research-exl3-dspark-inkling.md).
