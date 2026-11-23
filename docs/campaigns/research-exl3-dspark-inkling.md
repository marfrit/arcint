# research-exl3-dspark-inkling — the EXL3 + DSpark Inkling 2 Mini stack on one B60 (discussion 7)

A study for `inkling2-mini-b60.md`. No product code, no build, no card run, no weights downloaded: the
repositories below were read as source, and of the drafter only its safetensors header (tensor names,
shapes and dtypes) was read. Every claim carries its class: `code` (read in the named source, with file
and line or commit), `paper` (their post, a README, a model card, a pull-request comment), `measured-here`
(arcint's own record). Arithmetic that combines them is marked **estimate** with its inputs named.

## 0. Sources

| source | pinned at | what was read | class |
|---|---|---|---|
| github.com/marfrit/arcint discussion 7 ("Inkling 2 Mini on one Arc Pro B60: EXL3 + DSpark"), body and first reply | 2026-11-23 | the numbers, the launch settings, the fixture. The post says a language model wrote it from the poster's benchmark logs | `paper` |
| `Danmoreng/intel-b70-inkling2-mini-vllm` (the "Intel vLLM XPU port") | `6b71b909` | `LICENSE`, `NOTICE.md`, `licenses/`, `inkling_xpu/*.py`, `inkling_xpu/csrc/*.sycl`, `patches/*.patch`, `scripts/serve-vllm-exl3.sh`, `README.md`, `benchmarks/2026-11-21/` | `code` / `paper` |
| `sybil-solutions/trellis-serve` | `8f8e2fcc` | `LICENSE`, `NOTICE`, `xpu/csrc/inkling2_ops.sycl`, `xpu/csrc/exl3_moe.sycl`, `xpu/csrc/exl3_esimd.h`, `xpu/exl3xpu/inkling2/sgl_model.py`, the vendored exllamav3 `LICENSE` | `code` |
| `grant-ai/Inkling-2-Mini-EXL3-4bpw` (Hugging Face) | `c266f76b` | `README.md` (model card), `config.json`, `checkpoint.json`, the file list, the `mtp.safetensors` header | `paper` / `code` |
| `thinkingmachines/Inkling-2-Mini` (Hugging Face) | main, `7a67ae23` | the model card's license line, the file list, the `mtp.safetensors` LFS sha256 | `paper` |
| ggml-org/llama.cpp #32016 (merged `32bdc3a8`, 2026-11-14), #32218 ("Inkling 2 DSpark support", open, head `e4b1cb53`), branch `xsn/inkling2_dspark`, `dspark.cpp` and `docs/speculative.md` at master `969d7333` | 2026-11-23 | the DSpark draft graph, the Inkling converter, the speculative loop, the PR thread's measurements | `code` / `paper` |
| arXiv 2607.05147 ("DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation") | v1, 2026-07-06 | the abstract | `paper` |
| arcint: `inkling2-fusion-plan.md`, `inkling2-mini-b60.md`, `dflash2-agent.md`, the 1.8.0 `CHANGELOG.md`/`README.md`, the 0153/0156-0158 sections of `contrib/llama.cpp/README.md` (branch `development`), `flash-next-llama-engine.md` | qfndev `056e601f` | our side of every row | `measured-here` / `code` |

## 1. Licenses

| component | file read | license, holder | what arcint may take |
|---|---|---|---|
| Intel vLLM XPU port | `LICENSE` at `6b71b909`: MIT, "Copyright (c) 2026 The project contributors". `inkling_xpu/csrc/loop_control.sycl:1`, `dense_w8a8.sycl:1`, `reasoning_budget.sycl:1` carry `SPDX-License-Identifier: MIT`; `attention_prep.sycl` and `grouped_qkv.sycl` carry no header and fall under the repository `LICENSE`. `NOTICE.md`: the trellis patches carry upstream MIT code (`licenses/trellis-serve.txt`, 0xSero), the llama.cpp patches target Unsloth's release (MIT, `licenses/llama.cpp.txt`), the `patches/vllm-*.patch` modify vLLM (Apache-2.0, `licenses/vllm.txt`) | MIT (own code); Apache-2.0 for the vLLM hunks | **code, with notice**: any SYCL kernel or Python file of the port may be ported with the MIT copyright line and permission notice kept beside it (in the patch header). A kernel taken from one of the `patches/trellis-*.patch` hunks carries the trellis-serve notice too. The `patches/vllm-*.patch` hunks are derivatives of Apache-2.0 vLLM code: arcint has no use for them (C++ engine, no vLLM); if one were taken, Apache-2.0 §4 applies (license copy, change notice). In practice every row below is a re-implementation in OpenCL C, so **ideas** is what transfers; the license would also allow code. (`code`) |
| trellis-serve | `LICENSE` at `8f8e2fcc`: MIT, "Copyright (c) 2026 0xSero". `NOTICE`: the EXL3 format, codebook constants and decode rules derive from ExLlamaV3 (MIT, "Copyright (c) 2025 Turboderp", vendored `cuda/csrc/third_party/exllamav3/LICENSE`); the Marlin skeleton under `cuda/csrc` is Apache-2.0 (vLLM / Neural Magic, `cuda/csrc/third_party/marlin/LICENSE`); QTIP is credited for the trellis idea | MIT (+ MIT exllamav3 for the format, Apache-2.0 only in `cuda/`) | **code, with notice**: the XPU kernels (`xpu/csrc/*.sycl`, `exl3_esimd.h`) under 0xSero's MIT notice; anything that implements EXL3 decoding (`exl3_esimd.h`, `exl3_moe.sycl`) also under Turboderp's MIT notice, since the format and decode rules come from exllamav3. Nothing under `cuda/` is relevant (CUDA, and the Marlin part is Apache-2.0). (`code`) |
| grant-ai checkpoint and the DSpark drafter | No `LICENSE` file in either Hugging Face repository (file lists at `c266f76b` and at main). The grant-ai card's front matter says `license: apache-2.0`, its text "Apache-2.0, inherited from the base model"; the Thinking Machines card says `license: apache-2.0` and links a Model Acceptable Use Policy. The drafter `mtp.safetensors` is **the base model's own file, unchanged**: LFS sha256 `7c3b6513…a1d2`, 635,801,416 bytes, identical in both repositories | Apache-2.0 (from the card metadata) + the base model's acceptable-use policy | Weights, not code. arcint ships no weights; a user fetches the drafter from Thinking Machines' repository. If arcint ever published a converted drafter GGUF: Apache-2.0 §4 (the license text, a statement of the conversion, the AUP link). The architecture is an **idea** and free to implement. (`paper` for the licence lines, `code` for the hash identity) |
| upstream llama.cpp DSpark (#32016, #32218, `xsn/inkling2_dspark`) | the repository's MIT `LICENSE` (the same as arcint's pin) | MIT, the ggml authors | **code**: the natural source of the drafter graph and converter, ported into `contrib/llama.cpp` as the Inkling graph was (0133-0139); the tree's existing llama.cpp notice covers it. (`code`) |

## 2. The numbers, and what they imply about their decode cycle

| their run (one B60, single request) | prefill t/s | decode t/s | class |
|---|---:|---:|---|
| DSpark 5, binary-search fixture, 4,096 fresh in / 256 out | 1,111.4 | 82.40 | `paper` |
| DSpark 5, rolling-variance fixture | 1,109.7 | 60.57 | `paper` |
| ordinary decode, earlier build configuration, same binary-search prompt | 1,240.7 | 48.27 | `paper` |
| 102,400 fresh tokens, DSpark 3, first request | 786.5 | 36.0 | `paper` |
| arcint 1.8.0, IQ4_NL, llama-bench pp512 / tg128 at depth 4,096 | 397.4 | 33.7 | `measured-here` |
| arcint 1.8.1 integration, tg128 at depth 4,096 | — | 35.7 | `measured-here` |

The timers differ: theirs times the whole 4,096-token prompt and 255 decode intervals of a greedy request
through vLLM's counters, ours 512 tokens added at depth 4,096 and 128 generated (`paper`, the post's own
"how to read" note). Two numbers can still be read out of the post:

- **Tokens per verify step.** The post gives 205 of 255 proposals accepted (binary search) and 188 of 345
  (rolling variance) at five proposals a step, i.e. 51 and 69 steps. Tokens per step = (accepted + steps) /
  steps = **5.02** and **3.72** (estimate from `paper`).
- **Cost of one step against one plain token.** 5.02 / 82.40 = 60.9 ms and 3.72 / 60.57 = 61.5 ms a step,
  against 1 / 48.27 = 20.7 ms a plain token: a draft plus a 6-row verify costs **R ≈ 2.95** plain tokens on
  their stack (estimate from `paper`; the plain row is an earlier build). The same ratio from their
  llama.cpp-SYCL recipe on a B70 (`benchmarks/2026-11-21/prefill-tuned-dspark-4k.jsonl`, second request: 91
  of 105 accepted at n-max 3, 33.3 against 26.5 t/s ordinary): 3.60 tokens a step, **R ≈ 2.85** (estimate
  from `paper`). A CUDA run in the #32218 thread (n-max 3, 51.1 % acceptance, 71.6 -> 90.9 t/s): 2.53 tokens a
  step, **R ≈ 2.0** (estimate from `paper`).

DSpark's gain is L / R (L tokens a step, R the step's cost in plain tokens). Their measured gain is 1.25-1.71x
on the B60 (greedy fixtures), 1.42x on a sampled (temperature 1) 5K code review and 1.28x at 77K-155K on a B70
(the port's `README.md`, `paper`), 1.26x in llama.cpp-SYCL on a B70 and 1.27x in llama.cpp-CUDA (`paper`).

Their plain decode, 20.7 ms a token, is against our 28.0 ms (35.7 t/s): 7.3 ms. Our ~26 ms of device time a
token splits into ~14.5 ms of weight GEMVs and ~11 ms in ~5,300 small launches (`measured-here`, the fusion
plan §4). 0158 removed 1,104 graph nodes a token and moved decode at 4k from 34.13 to 35.69 t/s (`measured-here`):
**about 1.16 us of wall time per node removed**. That figure converts the launch counts below into
milliseconds (estimate).

## 3. Transfer table

"Plan row N" is a row of `inkling2-fusion-plan.md` §5. Gains are for decode at depth 4,096 on the B60 at
165 W, 28.0 ms a token, unless stated.

| piece | what it does (their code) | what arcint has today | expected gain, and what it rests on | cost | license use |
|---|---|---|---|---|---|
| **DSpark drafter** | A 3-layer block drafter: anchor + 7 mask rows attend non-causally over context K/V injected from 4 target taps; the target's LM head gives base logits; a rank-256 GRU-like Markov head chains the block left to right and corrects each row's logits; greedy or sampled proposals, verified as one block (`code`: `inkling_xpu/dspark.py:195-328` @`6b71b909`; §4 below) | No Inkling drafting. MTP heads (`0000-10-mtp-and-speculation`, 0105), DFlash2 (upstream `dflash.cpp` at the pin, opt-in `--llama-dflash-gguf`, `dflash2-agent.md`), the wide verify 0124 and the GDN replay 0127/0128 exist for other models. DSpark itself is not at our pin: `dspark.cpp` (in `src/models`) arrived with #32016 after `3e4dfa8` (`code`). A loop self-draft for Inkling was measured and dropped (`measured-here`, `inkling2-mini-b60.md`) | **+25 % to +65 %** at 4k (estimate): L = 3.6-5.0 tokens a step on greedy code fixtures (`paper`, §2) and R = 2.0-3.0 on three other stacks (§2) span 1.2-2.5x; the gains measured elsewhere, 1.26-1.71x greedy and 1.28-1.42x sampled (`paper`), put the likely band lower. Our verify may be cheaper than theirs relative to a plain token, because ~11 ms of our token is per-graph launch overhead that does not grow with rows; the experts grow (4.8 ms a token at one row, `measured-here`; up to 5.1x the distinct experts at 6 rows under independent routing, estimate). The draft: ~1.1 GB read a block at Q8_0 (layers 0.26 GB, the shared Q8_0 head 0.49 GB, the Markov fold 54 MB x 7 steps) = ~3-4 ms (estimate). The number that decides it is our T(n) curve (§5, 1) | L: backport #32016's DSpark loop and #32218's Inkling head and converter (690 lines in 16 files on top of the 2,267-line refactor, `code`), the 4 target taps in our Inkling graph, the Markov chain's ops on OpenCL (`top_k`, `cumsum`, `argsort`, `step`), rollback of the conv state for rejected rows, arcint's own drafter loop; VRAM ~0.4-0.6 GB draft weights + 4 KiB/token f16 for the drafter's one global layer (estimate) | weights: Apache-2.0 (user downloads); graph: code from MIT llama.cpp; vLLM version: idea or MIT code |
| **fused router** | `route_small`: decode/verify (<= 8 rows) in **2 launches**: one 32-lane subgroup per (row, expert) for the f32 router dot + sigmoid; one 128-lane group per row picks the top 8 by `sigmoid + bias` in 8 max-reductions (ties to the lower expert id), renormalises the unbiased sigmoid weights and scales by `route_scale` (`code`: `inkling_xpu/csrc/loop_control.sycl:74-123`, called at `patches/trellis-inkling-external-runner.patch:303`). Prompt chunks: `route_projection`, router logits on XMX with the f32 input split into two fp16 halves (`loop_control.sycl:205-238`) | Plan row 2 (~240 launches a token: router `MUL_MAT`, `SIGMOID`, `ARGSORT`, `GET_ROWS`, `SUM_ROWS`, `DIV`); **0159** (a fused sigmoid router, in progress) is that row | ~240 launches x 1.16 us = **~0.3 ms, ~+1 %** (estimate, `measured-here` inputs). Their tie rule and the bias-only-for-ordering rule are what 0159 must reproduce; their renormalisation sum order is fixed per row | S-M; 0159 is under way | idea (or MIT code) |
| **prep fusion** | `inkling_prep.forward`: **one launch** a visit does the q per-channel scale, the q L2 clip and the global layers' log position scale, the rel clip, the output gate's sigmoid, the sink copy, the 4-tap K and V convolutions read from a **position-indexed history ring** (the new column written at `p % ring`, an old one used only if `ring_positions` still holds it), the K clip, the V RMS norm, and the bf16 write into the local (SWA) ring (`code`: `inkling_xpu/csrc/attention_prep.sycl:56-100`) | 0158 (done): the three clips as one op each (`measured-here`: +4.6 %). Plan row 3 (conv without the copy, ~770-970 launches over 4 sites), the V norm and the gate sigmoid are still separate: after 0158 roughly 15 launches a visit around q/k/v | The K/V conv sites + V norm + gate: ~15 a visit x 48 = ~720 launches = **~0.8 ms, ~+3 %**; the two post-convolutions (plan row 3's other sites) another ~0.4 ms (estimate). The position-indexed ring is also what makes a rejected draft row free (no rollback): a DSpark prerequisite, not only a speed row | M: the plan's row 3 kernel plus a rotating conv window; the state save/load comparison is part of it | idea (or MIT code) |
| **QKV fusion** | `inkling_qkv.dense`: the q\|rel\|gate\|sink stack (`qrgs`) and the k and v projections, **three different inputs** (the message visits), in **one launch**; group-32 int8 weights, the activation quantised to two int8 components (`hi`, then `(v-hi)*128`) for near-f32 accuracy, XMX `dpas` (`code`: `inkling_xpu/csrc/grouped_qkv.sycl:12-84`, `grouped_dense.py:7-42`) | Plan row 7 (one Q8_0 row stack, ~192-240 launches); our q/k/v/gate matvecs are already Q8_0 (`measured-here`, `mul_mv_q8_0_f32_flat` in the profile) and rel/sink f32 | ~5 launches a visit x 48 = **~0.3 ms, ~+1 %** (estimate). Their kernel shows how one launch takes three inputs (`which` chosen by output tile, `grouped_qkv.sycl:42`). Their int8 activations and int8 rel/sink rows change the rounding: answer-level bar | M (a repacked stack needs the exact-copy check) | idea |
| **loop controllers** (in the same control library) | `control_many`: the Q, K and V controllers of a message visit in **4 launches** (norms of current and message, int8 down 4608->64, gain/forget up with the `(1-tanh f)*cur + tanh g*msg` combine, final RMS norm) (`code`: `loop_control.sycl:124-203`, `external-runner.patch:401,421`) | Plan row 5 (~1,000 launches a token: 12 a controller site, 4 sites, 24 message visits) | **~1.2 ms, ~+4 %** (estimate). Their int8 controller weights are a precision change; the batching is not | M (a new op, a stacked weight tensor) | idea |
| **native depth mix** | `depth_mix`: per block-stack read, the row norms and query dots in an ESIMD pass, the <= 16-wide softmax in one subgroup, the weighted sum (+ optional norm) — **3 launches** for all queries of the mix (`code`: `loop_control.sycl:275-351`, called at `external-runner.patch:344`) | 0148 (the stack, one row a block, read by views) is in; plan row 6 (one launch over it, ~300 launches) is open | **~0.35 ms, ~+1 %** (estimate) | S-M (0148 already built the layout) | idea (or MIT code) |
| **XMX attention, paged global and local ring** (the discussion calls it prefill; in the code it serves decode and verify) | `PagedXmx<M, Local, Draft>`: 1-8 query rows x 3 GQA heads per KV head, 16-key tiles, E4M3 keys widened to fp16 by a 7-bit shift and a x256 (`from_e4m3`), scores by `dpas`, sink in the first split's softmax, the relative bias from a per-query table (`rel @ proj`), split partials merged by `merge_attention` (`code`: `patches/trellis-vllm-block-table.patch:230-430,510-580`; `split_attention.py:53-90`; used for decode at `vllm_model.py:136-141` and for the local layers at `external-runner.patch:226-227`). Prompt chunks use the ESIMD `attention_prefill_esimd` / `prefill_attn` instead (`vllm_model.py:166`) | 0140-0146/0152: the indexed-bias FA for decode (split and GQA 4-8 rows) and prompt (`flash_attn_dpas`); 0124 wide verify | **~0 at 4k**: FA was 0.48 ms of a 33 ms token in the profile (`measured-here`). Matters at depth and in a DSpark verify (4-8 rows): measure before porting (§5, 5) | M-L | idea |
| **FP8 E4M3 KV** | vLLM pages in E4M3 for the global layers (`vllm_model.py:36-37,71`, `--kv-cache-dtype fp8_e4m3` in the post); the local rings stay bf16 (`attention_prep.sycl:33`); the drafter's KV fp16 unless `INKLING2_DRAFT_FP8_GLOBAL` (`dspark.py:51,89-92`) | q8_0 or f16 KV; q8_0 finds the needle at 64,000 and 120,000 tokens, KL 0.005965 at 32k (`measured-here`, 1.8.0 `CHANGELOG.md`). No E4M3 type at our pin (`code`: no `F8_E4M3` in `ggml.h` at `3e4dfa8`); mainline has `GGML_TYPE_F8_E4M3` and offers it as a KV type (`code`: `ggml.h:262`, `common/arg.cpp:285` at `690b87d8`) | **~0**: 8 against 8.5 bits a value, -6 % of KV bytes; at 4k the attention is <2 % of the token (`measured-here`), at 100k the 8 global streams read ~1.7 GB of q8_0 K/V a token, so -6 % is ~0.25 ms (estimate). E4M3's 3 mantissa bits against q8_0's int8 + scale: not measured on this model by them (the post: no logit comparison, `paper`) or by us | L (a ggml type in the FA kernels) | idea |
| **native decode graph** | the whole batch-one forward recorded as a `torch.xpu.XPUGraph` for 1 and n+1 rows, keyed by split count, block-table shape and cache pointers, replayed after copying ids, positions, lengths, slots and the block table; an optional parity check against eager (`code`: `vllm_model.py:61,199-246`); the drafter's block likewise (`dspark.py:195-220`) | None: OpenCL in-order queue. The installed NEO exposes no `cl_khr_command_buffer`; 26.35 exposes the extension without `clCommandNDRangeKernelKHR`; LEO is partial and off by default (`measured-here`, `flash-next-llama-engine.md`) | Ceiling **~+25-30 %**: ~6,000 launches a token x the 1.16 us a node costs us (estimate, `measured-here` inputs); a 2,000-kernel chain costs 2.64 us a kernel on OpenCL against 1.07 us replayed through a SYCL graph (`measured-here`). Realised only as far as the host, not the device, is the bound (§5, 6). Every fusion row shrinks it | L, and blocked on the driver (or a SYCL route) | idea |
| **ring prefix cache** | one sequence; SWA K/V and conv history in rings of `1024+64` and `64` positions indexed by position; a prefix hit is admitted only within 32 positions of the live frontier or of a snapshot taken after the last prompt chunk > 8 rows; the global layers' pages use vLLM's ordinary prefix cache (`code`: `ring_prefix.py:4-45`, `vllm_model.py:248-298`, `external-runner.patch:9-10` @`6b71b909`; `RING = 1024 + 64` at `xpu/exl3xpu/inkling2/sgl_model.py:33` @`8f8e2fcc`) | 0153 + `--llama-swa-window` (branch `development`): window-sized SWA cache with checkpoint resume (`code`; CPU probe KL 0 to 0.0015, `measured-here`). The served 1.8.0 keeps full-size SWA caches: 20.5 t/s at 15,790 tokens (q8_0) against llama-bench's 30.4 with window-sized caches at 16,384 (`measured-here`, `README.md`) | **up to ~+48 % served decode at 16k** (estimate from the `measured-here` pair, two tools; card figure for 0153 owed). Already built as 0153; what transfers beyond it is the position-indexed write that makes speculative rollback free | done (0153); the rollback-by-position idea goes with DSpark | idea |
| **EXL3 itself** | trellis-coded experts at 4.0 bpw: 16x16 tiles of K-bit words, a value decoded from a 16-bit window, the MCG codebook, Hadamard rotations in and out (`suh`, `svh`) per expert; the MoE in 4 launches a layer (align, gate-up + activation, down, fixed-order combine) (`code`: `xpu/csrc/exl3_esimd.h:1-14`, `exl3_moe.sycl:1-25` @`8f8e2fcc`; Inkling's codebook and capped activation in `patches/trellis-inkling-exl3-mcg-situ.patch:8-20`). Mean KL 0.0236, top-1 96.29 % against the official checkpoint on their corpus (`paper`, the grant-ai card); 15.64 GiB with the drafter against IQ4_NL's 16.42 GiB (`paper`) | IQ4_NL experts (4.5 bpw), `mul_mv_id_iq4_nl_q8_1`, 4.8 ms a token at ~330 GB/s (`measured-here`); our KL 0.006 is against the CPU on the same file, not against the official weights: not comparable | **<= ~+2 %**: -11 % expert bytes on 4.8 ms, and decode is launch-bound (`measured-here`, the B70 note in `inkling2-mini-b60.md`); trellis decoding costs ALU per weight (estimate) | L (a ggml type, OpenCL kernels, a quantiser or a loader for their tensors, the weight-format gate) | code with both MIT notices; not worth it |
| prefill path (not in the brief, for completeness) | 2,048-token chunks; EXL3 experts by `dpas` over 32-row blocks above 256 rows (`INKLING2_EXL3_PREFILL_MIN`), dense projections by an INT8 XMX GEMM with a per-row activation scale (`inkling_xpu/csrc/dense_w8a8.sycl:9-60`), ESIMD prompt attention with the bias, router logits on XMX (`code`) | pp512 397.4 at depth 4,096 (`measured-here`) | unknown: their 1,110 t/s is a different timer (§2); our prefill breakdown on Inkling is not in the record (§5, 8) | — | idea |

## 4. The DSpark drafter

**What it is** (`code`, the `mtp.safetensors` header and `config.json` `mtp_config` at `c266f76b`). 54 tensors,
635,795,744 bytes, all BF16: three transformer layers (hidden 2304, 24 query / 8 KV heads of 128, SwiGLU FFN
9216, RoPE base 1e6; layers 0 and 2 sliding-window 1,024, layer 1 global), each with a second K/V projection
pair for the context (`k_proj_ctx`, `v_proj_ctx`, `k_norm_ctx`) and a `dflare_norm`; a `fuse_weight` [4,4];
a `mask_embed` [2304]; a final `norm`; the `markov_head` (`markov_w1` [201024, 256], `rnn_proj` [768, 5120] +
bias, `hidden_out` [2304, 256] + bias, `dflare_norm`). `block_size` 8, `markov_rank` 256,
`markov_head_type` `rnn_hidden`, `target_layer_ids` [5, 23, 41, 48]. No LM head: it borrows the target's.
That is 0.59 GiB, the post's figure (`paper`).

**How it drafts** (`code`, `inkling_xpu/dspark.py` at `6b71b909`):

1. *Context injection after every target forward* (`store`, `:130-164`). The target exposes four features per
   committed token: the inputs of layer visits 5, 23 and 41 and the final-norm output (`patches/trellis-inkling-external-runner.patch:354-437`,
   `draft.taps`). Each draft layer i mixes them with `softmax(fuse_weight)[i]` and its `dflare_norm`, projects
   the mix with its context K/V pair, applies the context K norm and RoPE at the token's position, and writes the
   rows into its own cache (ring for the local layers, full length for the global one). The fourth mix row feeds a
   ring `f_ring` of normalised features for the Markov head. A fused kernel does the mix and the four norms in one
   launch (`draft_mix_norm`, `loop_control.sycl:400-437`).
2. *One block forward* (`_block`, `:222-271`). Input rows = the anchor's embedding (the last committed token) +
   7 copies of `mask_embed`, at positions `start .. start+7`. Each layer: RMS norm, QKV, q/k norms, RoPE, attention
   of the 8 rows over the injected context plus the block itself (non-causal inside the block), O, residual,
   SwiGLU, residual. Rows 1..steps through `norm` and the target's Q8_0 LM head give the base logits.
3. *The Markov chain* (`:276-321`). A rank-256 recurrent state: per step the previous token's `markov_w1` row,
   the state and a precomputed context term (`rnn_proj` over `[hidden_i, f_rnn]`) give gate, candidate and latent
   (sigmoid, tanh, tanh); the correction `fold @ tanh(latent) + bias`, where `fold = unembed @ hidden_out` is
   folded once at load (`:102-109`), is added to the base logits; the 30.0 soft cap; argmax (or a sample with
   vLLM's position-keyed draft RNG, `DraftSampling`, `:331-372`). The chosen token conditions the next step, so
   the block is semi-autoregressive: one parallel backbone pass, a cheap sequential head.
4. *Verification* is vLLM's block verify (greedy or rejection sampling), `num_speculative_tokens` 1-7
   (`:375-428`); the port's adaptive mode drops proposals after the first whose confidence is below 0.75
   (`:322-327`, `patches/vllm-inkling-adaptive-draft.patch`).

**How it is trained.** Not documented by Thinking Machines: the base card says nothing about the drafter
(`paper`, searched), the grant-ai card calls it "the model's own `mtp.safetensors` drafter (3-layer head,
8-token draft blocks, 4 feature taps)" (`paper`). The method is DSpark (arXiv 2607.05147, `paper`): a parallel
(DFlash-style block-diffusion) backbone conditioned on the frozen target's features, plus a lightweight sequential
module for intra-block dependencies, and confidence-scheduled verification. The Inkling drafter ships without the
confidence head (`has_confidence_head false` in the #32218 converter, `code`). Retraining is not needed: it is
trained for this target and ships with it.

**Could it run in llama.cpp's speculative path?** Yes, and that is the reference to follow (`code` and `paper`):

- Mainline has `draft-dspark` (#32016, merged 2026-11-14): a DSpark draft is a `dflash` architecture GGUF with a
  Markov head; the draft is dual-mode by batch type (an embedding batch of target features is injected as K/V, a
  token batch runs the noise block), its LM head and embeddings borrowed from the target (`dspark.cpp:78-94,
  179-336` at `969d7333`; `docs/speculative.md:109-145`).
- The Inkling head is #32218 (open, converted to draft and being rewritten on 2026-11-22; a cleaner version on
  branch `xsn/inkling2_dspark`, 3 commits). It adds: the `rnn_hidden` Markov head with the `f_rnn` context
  input and the per-step draw in-graph (the `dspark.cpp` hunk of #32218), the target taps —
  `t_layer_inp` per layer **visit** in the loop graph and the final-norm output as tap 48
  (`inkling2-loop.cpp` and `inkling2.cpp` hunks) — and `common/speculative.cpp`'s context-row store.
- The GGUF (`conversion/inkling2.py`, `Inkling2DSparkModel`, `--dspark`): arch `DFLASH`; per-layer
  `DFLASH_ATTN_K_CTX`/`V_CTX`/`K_CTX_NORM`/`CTX_NORM`; `fuse_weight` stored softmaxed as one `DFLASH_CTX_MIX` per
  layer plus `DSPARK_MARKOV_CTX_MIX`; `mask_embed` replicated to the 7 mask slots; `markov_w1` trimmed to the
  200,058 tokenizer rows; `markov_w2 = unembed @ hidden_out` (+ bias) folded in fp64 at conversion; metadata
  `dflash.block_size` 8, `target_layers` [5, 23, 41, 48], `sliding_window` 1,025 with the pattern
  [true, false, true], `has_markov_context true`, `sample_from_anchor false`, `final_logit_softcapping` 30.
  The converter needs the target's `unembed` and `embed_norm` from the same directory. GGUFs converted before
  the 2026-11-22 rewrite are rejected (`markov_w1` 201,024 against 200,058 rows, PR thread, `paper`).
- Measured through it (`paper`): CUDA, n-max 3, +27 % at 51.1 % acceptance, draft VRAM +546 MiB at 32k (the
  draft KV is allocated at the full context: ~1.0 GiB at 128k); Apple M3, 1.05-1.64x; SYCL on a B70 (the port's
  llama.cpp recipe with an Unsloth Q8_0 drafter), 26.5 -> 33.3 t/s at 4k.

**What it needs in arcint** (estimate of the work, `code` for the facts):

1. Backport #32016's DSpark loop and graph onto the pin (the pin has `dflash.cpp` and DFlash2, `code`), then the
   Inkling parts of #32218 / `xsn/inkling2_dspark` (wait for the merge or take the branch head and record it).
2. The four taps in our port's Inkling graph (`inkling2.cpp` and `inkling2-loop.cpp` of 0133-0139): store the
   layer-visit inputs 5, 23, 41 and the final-norm output for the batch's rows.
3. arcint's drafter loop (the one that drives DFlash2 with `--llama-dflash-gguf`) gains the DSpark head's context
   rows (`f_rnn` of the last committed token) and the block of 8 (n-max 3-7).
4. Rollback of Inkling's per-visit conv state for rejected rows. The port avoids it by indexing the conv history by
   position (`attention_prep.sycl:85-94`; the rings have slack for a whole block, `dspark.py:131-132`); how
   mainline's hybrid memory handles it under `draft-dspark` was not read here.
5. OpenCL coverage of the head's ops at our pin (`top_k`, `argsort`, `cumsum`, `step`, `get_rows` on the
   Markov weights) and of a 4-8 row verify through the indexed-bias FA (the bias dispatcher takes the GQA decode variant for 4-8
   rows, `code`, the 1.8.0 `CHANGELOG.md` known issue).
6. Memory on the B60: Q8_0 drafter ~0.4 GB (layers 0.26 GB, `markov_w1` and `markov_w2` 54 MB each, estimate),
   its global layer's KV at 4 KiB a token in f16 (estimate); the SWA draft layers at window size if 0153's flag
   reaches the draft context.

**Cost per block on our card** (estimate, the bytes above at ~330-400 GB/s): ~3-4 ms of reads + ~200-300
launches. The port's shortlist option (`INKLING2_DSPARK_SHORTLIST`, `dspark.py:282-297`) restricts the Markov
correction to the base logits' top-k and removes the per-step vocabulary read; the post's run had it off and
kept the fold in f32 (+98 MiB, `paper`).

## 5. What to measure next

Each entry decides a row. All on the B60 at 165 W, IQ4_NL, flash attention on, the 1.8.1 integration tree,
q8_0 KV unless stated; card work per `docs/sop-card-window.md`.

1. **The verify cost curve T(n).** `llama-bench -p 1,2,4,6,8 -n 0 -d 4096` (and `-d 32768`), five repetitions:
   the forward of n rows at depth is a verify. R(n) = T(n+1) / T(1) plus the draft decides DSpark's row; with
   `GGML_OPENCL` downgrade lines on, it also names any 2-8-row shape that leaves the fast kernels (dense Q8_0
   matvecs at ne11 > 1, `MUL_MAT_ID` at 2-8 tokens).
2. **Acceptance on our target, on the CPU.** The drafter converted with the #32218 branch's converter, run
   against the IQ4_NL target on the CPU build: tokens per step at n-max 3, 5, 7, greedy and at the card's
   temperature, on the acceptance task and on the post's binary-search fixture (its token-id sha256 is in the
   post). L does not need a card.
3. **The draft graph on the card.** The converted drafter's graph through `test-export-graph-ops` and
   `GGML_SCHED_DEBUG=2`: CPU splits (the Markov head's ops), launches a block, and its device time.
4. **A launch census of our decode graph** by kernel name and count after 0156-0158 and 0159, the same unitrace
   diff that produced the fusion plan's §4, against TensorFold's 8 / 14 a visit and the port's kernels named in
   §3. Its "before" closes the plan's ~400-launch residual.
5. **The decode share at 4k and 32k**: FA against GEMVs against the small-op glue, from the same profile. If FA
   stays < 3 % of the token at 32k and in an 8-row verify, the XMX-attention and FP8 rows close as not worth it.
6. **Wall against device-busy a token** (unitrace): the host's share bounds the decode-graph row. And a check of
   the installed NEO for `cl_khr_command_buffer` with `clCommandNDRangeKernelKHR` resolving, which unblocks it.
7. **Served decode at 16k with `--llama-swa-window`** against the full-size SWA cache, q8_0 KV (0153 on the
   card): closes the ring row with a served number instead of the bench/served pair.
8. **The prefill breakdown at pp512, depth 4,096**: experts GEMM, dense GEMMs, FA, glue. Without it, their
   1,110 t/s against our 397 says nothing about where a prefill lever would be.
9. **The post's fixture through arcint's server**: the binary-search token ids, 4,096 fresh, 256 generated,
   greedy, the server's own timers. The post asks for exactly this, and it is the only like-for-like row.
10. **IQ4_NL against the official weights**: mean KL and top-1 of the IQ4_NL GGUF against the BF16 GGUF on the
    CPU, to set beside EXL3's 0.0236 / 96.29 % (their corpus, `paper`). Only then is the EXL3 row comparable.

## 6. Ranking

By expected gain on decode, with the evidence each rests on:

1. **The DSpark drafter**: +25 % to +65 % at 4k (estimate from `paper` acceptance and step-cost ratios on three
   stacks, §2; our step cost unmeasured). The largest lever, and the reference implementation is MIT code in
   llama.cpp itself.
2. **Window-sized SWA rings with position-indexed state**: up to ~+48 % *served* decode at 16k (estimate from the
   `measured-here` bench/served pair); built as 0153 and measured on the card (B60, q8_0 KV, after a 15,790-token prompt: 20.6 -> 30.5 t/s, `measured-here`, 2026-11-23); its position-indexed write is the
   rollback a drafter needs.
3. **Decode-graph replay**: ceiling ~+25-30 % (estimate from `measured-here` launch costs); blocked on the driver.

The fusion rows available now (controllers ~+4 %, prep/conv ~+3 %, depth mix, router/0159 and the QKV stack ~+1 %
each) add to ~+10-12 % together (estimate from 0158's `measured-here` 1.16 us a node). EXL3, FP8 KV and the XMX
attention kernels do not move decode at 4k.
