# The libllama engine (since 0.5.5)

arcint's engine: `--engine llama --gguf FILE` runs the GGUF
through libllama with ggml's OpenCL backend on the Arc card
(`src/exec/backend_llama.cpp`). arcint keeps the HTTP server, the chat
template rendering (the GGUF's own template), the sampler, stop handling and
the lanes; llama.cpp keeps the weights, tokenizer, attention KV and the gated
delta-net state, one sequence per lane.

Build: `-DARCINT_LLAMA=ON -DARCINT_LLAMA_DIR=<llama.cpp tree>`, the tree at
commit `74e7f44` (ggml-org/llama.cpp, 2026-12-03; `3e4dfa8` until 1.8.4) with
`contrib/llama.cpp/patches` applied (`contrib/llama.cpp/README.md`; configure
warns when they are missing). It builds as a static subproject with
`GGML_OPENCL=ON`, Adreno kernels off, kernels embedded. `--device GPU.N` is
the N-th GPU in OpenCL's enumeration, or a substring of the device name
(`B60`, `A770`). Two cards, `--device GPU.0,GPU.1`, run a layer split
(`--llama-layer-split K`, below).

## Kernels

ggml's OpenCL kernels are tuned for Adreno, and on Intel they decided both
models' speed: the K-quant matrix products were the whole cost; K-quant
`MUL_MAT_ID` was unsupported, so the coder's experts ran on the CPU; and a
stock `supports_op` rule for Adreno (decline K-quant `MUL_MAT` at 512 or more
columns unless the Adreno GEMM applies) made llama.cpp place the coder's 60
small K-quant tensors of the gated delta-net layers on the CPU, a GPU-CPU-GPU
round trip in every layer of every token. Patch 0001 adds Intel kernels for
Q4_K/Q5_K/Q6_K -- an integer-dot matrix-vector product for 1 to 4 columns
with a two-term int8 activation, and an fp16 DPAS GEMM on the XMX units with
the weights dequantized per work-group tile, for `MUL_MAT` and `MUL_MAT_ID`
-- and exempts the shapes these take from that rule
(`contrib/llama.cpp/README.md`).

Patches 0002-0008 add the IQ types (Flash-Next), the gated delta-net,
the decode's small kernels, the few-row F32 projections, a MoE GEMM in the
shape of arcint's OpenVINO plugin patch 0064 (at the tag `openvino-history`), decode attention that does not
slow with context, and prompt attention on the XMX units
(`contrib/llama.cpp/README.md`, one section per patch).

`measured-here`, 2026-10-03, llama-bench, one sequence (A770 GT clock pinned
at 2000 MHz):

| model, card | prefill 512: stock / 0001 / 0001-0007 / 0001-0008 | decode: stock / 0001 / 0001-0007 |
|---|---|---|
| Qwen3.8-27B Q4_K_M, B60 | 71.1 / 417.9 / 521 / 633 t/s | 10.3 / 18.0 / 19.75 t/s |
| Qwen3.6-35B-A3B coder Q4_K_M, A770 | 111.2 / 605.0 / 1,292 / 1,608 t/s | 7.7 / 37.7 / 47.8 t/s |

0008 takes only prompts (more than 8 query rows); decode is 0001-0007's.
The 0001-0008 column and the figures below are from 0008 before its review
(the reviewed kernel is 5-7 % faster at test-backend-ops). Prefill at
depth (0001-0008): dense 540 t/s at 512 tokens after 4,096, 590
at 4,096 tokens, 363 at 512 after 16,384; coder 1,032 at 512 after 4,096,
1,322 at 4,096 tokens, 889 at 4,096 after 4,096.

Dense prefill on the B60 after the 2D-block GEMMs (`measured-here`,
2026-10-03, llama-bench): 590 t/s at 4,096 tokens and 633 at 512 with
0001-0008. Then 0011 702 / 758, 0012 816 / 892, and 0013 931 / 1,030.
0013 decodes the weights two to an instruction (inline vISA) and runs Q4_K
on int8 DPAS (`contrib/llama.cpp/README.md`); its int8 activations cost
+0.0005 nats of KL. The coder's prefill on the A770 is unchanged by
0011-0013 (B60-only kernels).

0014 sets tiles found by a genetic search scored at the endpoint
(`docs/campaigns/kernel-autotune-ga.md` (on the `qfndev` branch), `measured-here`, llama-bench):
- coder, A770: 1,613 -> 1,740 t/s at 512 tokens, 1,345 -> 1,431 at 4,096,
  KL unchanged;
- dense, B60: 930 -> 935 at 4,096 (the same build pair, interleaved).

Decode with context (0001-0007; 0001-0006 in brackets): coder 47.3 (13.6)
t/s at 4,096 tokens and 43.5 (4.2) at 16,384; dense 19.39 (12.8) and 17.95
(6.4).

The coder's step from 20.9 to 37.7 t/s decode in 0001 was the placement
fix alone: the same kernels, the 60 small tensors of its gated delta-net
layers on the card.

For scale, the retired OpenVINO engine (`docs/history.md`): coder 1,379 prefill (4k) / 43.9
decode, dense 1,141 / 24.6 (MTP on), 24.0 plain. What is left
(`measured-here`, profiles with `GGML_OPENCL_PROFILING`; the ranked levers
are in `docs/campaigns/llama-engine-kernel-gap.md` (on the `qfndev` branch)):

- dense decode, B60: the K-quant matvecs, 22.7 of 26.4 ms device time a
  token at ~400 GB/s; the OpenVINO export's int4 is ~18 % fewer bytes than
  Q4_K_M;
- dense prefill: the K-quant GEMMs (Q4_K 464, Q6_K 128 ms of 983 per 512
  tokens, profiled before 0008; prefill attention was 188 ms of it, and
  0008's kernel is 18x faster at test-backend-ops). After 0013 the int8
  Q4_K kernel waits on load latency (~44 % of the int8 rate), and Q6_K has
  no int8 form yet (`docs/campaigns/llama-engine-kernel-gap.md` (on the `qfndev` branch), lever 7);
- coder prefill: the MoE gate/up GEMM (117 ms of 389, before 0008;
  prefill attention was 97 ms);
- decode, both: ~1,100 kernel launches a token; NEO exposes no
  `cl_khr_command_buffer`, so fusion is the lever.

## Answers

Served (`--engine llama`, one lane, n_ctx 32,768, arcint's sampler,
`measured-here`, final build): the acceptance task at temperature 0 scores
10/10 on both models. Sampled at the card temperature 0.7, six runs per arm:
coder 6/6 at 10/10; dense 9, 0, 10, 10, 0, 10 against 10, 10, 8, 10, 9, 10
with ggml's float kernels; twenty runs per arm, 11 of 20 at 10/10 against
10 of 20 (mean 7.0 against 7.4, a standard error of ~1.3 on the difference:
the arms do not separate). The two zeros of the six are slips of the sampled answer --
a `local function` declared below its first use, and an answer that rewrote
itself into a second code block (the scorer reads the first) -- and six
runs do not separate the arms (one-sided Fisher p ~ 0.25 for 0-2 point
answers, 4 of 12 over the two candidate builds against 0 of 6). At
temperature 0 the dense answer depends on the last bits of the forward:
builds whose KL agrees to four places scored 10/10 and 0/10, the 0/10 ones
an answer that rewrote itself or left its code fence open.

KL against the same GGUF on the CPU backend (16 chunks of 512 tokens, English
and C++), baseline arm ggml's float kernels on the same card:

| | baseline | patched |
|---|---|---|
| dense, prefill (batched) | 0.003560 nats, top-1 97.84 % | 0.003560, 97.82 % |
| coder, prefill (batched) | 0.00728, 95.93 % | 0.00696, 96.10 % |
| dense, decode (1 token per ubatch) | 0.003560, 97.84 % | 0.003561, 97.82 % |
| coder, decode (1 token per ubatch) | 0.00759, 95.74 % | 0.00714, 96.05 % |

The single-term q8_1 activation of the first matvec moved the dense decode
by 0.0026 nats and 0.93 points of top-1 agreement; the two-term activation
replaced it at no measured decode cost on either card.

## Flash-Next

Qwen3.8-Flash-Next (`qwen4exp`) serves on the B70 since 1.8.x (on the B60 before, and the record below is mostly the B60's) from ISTA-DASLab's GGUFs
(`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`): IQ3_S by default since 2026-10-20,
IQ3_XXS from 2026-10-15 to then and kept as the rollback, IQ2_XS before that and as the
faster option ("Flash-Next quant options" below). The record below is mostly IQ2_XS's. It serves
its experts through an expert cache (the hot ones in VRAM, the others in host RAM, read over the link or, with `LLAMA_EXPERT_CACHE_CPU_MISSES=1`, computed on the CPU) and its MTP layer drafting:

    arcint --engine llama --gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
        --device GPU.0 --n-ctx 32768 --llama-cpu-moe 48 \
        --llama-expert-cache 14500 --llama-expert-profile expert-profile.bin \
        --llama-mtp 2 --llama-mtp-gguf mtp-flash-next-q8e4n.gguf

- `expert-profile.bin` is Strata's decode profile (`data/expert-profile.bin`
  in github.com/Niko1221/Strata, MIT; it fills the slots in rank order).
- `mtp-flash-next-q8e4n.gguf` (the head Q6_K, as measured below) was built
  by `tools/flash_next_mtp_gguf.sh` from the checkpoint's 31 `mtp.*` tensors
  (the GGUFs carry no MTP layer). Since 2026-10-15 the tool writes
  `mtp-flash-next-q8e4n-hq4k.gguf`, the head Q4_K: +1.5 % decode on 0.7.11,
  156 MiB less VRAM (`measured-here`, the campaign document).

Measured on the B60 (`measured-here`, 2026-10-07, the 20,045-token needle,
then the 500-token long answer, greedy, thinking off): prefill 421-431 t/s,
decode 33.0-34.8 t/s with 72-74 % of the drafts accepted; the capital, the
needle and the long answer right. Strata's own engine (its SYCL port, 37.2-37.8
t/s decode, 620 t/s prefill on this card) is the reference
(`docs/campaigns/strata-sycl-b60.md` (on the `qfndev` branch)). Its quality, measured since
(2026-10-09, KL against unsloth's Q8_0 on the CPU, 16 x 512): IQ2_XS 0.2944 nats
and top-1 87.2 % on the CPU, 0.2941 / 87.1 % served on the B60, against
UD-Q3_K_XL's 0.1002 / 93.3 %. The 2-bit quant misses the answer-level bar;
the engine adds nothing to it. The IQ3_XXS of the same series (0.2211 / 89.7 %)
misses it too. 10 of its layers carry IQ2_XS gate/up experts, which the
expert cache took only with `contrib/llama.cpp` 0030: before it, those layers
ran on the CPU. With it every layer is cached and the KL as served is 0.2180,
within the error bars of the CPU's (0.2211). From the ZFS pool the answer still decodes at 4-5 t/s
(3.7 before): about 1 GB of storage reads an answer
(`docs/campaigns/strata-sycl-b60.md` (on the `qfndev` branch); an earlier 28 t/s was a warm page
cache from a repeated prompt, retracted).

**The expert cache** (`--llama-expert-cache MIB --llama-expert-profile FILE`
with `--llama-cpu-moe 48`; `contrib/llama.cpp` 0021 and 0022). The hot
experts sit in slots in VRAM, filled from the profile and swapped as decode's
usage moves; the rest sit in a bank in USM host memory (pinned: the host needs
its size free beside the page cache). A decode step runs one branch: the
matvec reads a missed expert from the bank by pointer over the link, as
Strata's kernels read its pinned mirror; prefill gathers the routed bank
experts into a card-side mirror first. Its constants take
`LLAMA_EXPERT_CACHE_{ADAPT_EVERY,MAX_SWAPS,MIN_GAIN,MIN_USAGE,DECAY}`.

What 0022 adds for it (`contrib/llama.cpp/README.md`): the low-bit IQ and
Q2_0 kernels in planes, F16/BF16 products on XMX, and the QSA indexer's ops
on the card (TOP_K, F32<->I32 casts, F16 FILL/REPEAT/SET_ROWS) -- without
them the scheduler ran four CPU islands per attention layer, each draining
the queue (decode 32.0 -> 33.0-34.2, prefill 381 -> 422).

**Prefill since 0.7.3** (`contrib/llama.cpp` 0032, 0033): with
`GGML_OPENCL_BANK_STREAM=1` prefill copies each bank tensor whole on a copy
queue into a ring of VRAM slots (`GGML_OPENCL_BANK_STREAM_RING`, default 4,
~750 MiB at Flash-Next's sizes) ahead of its GEMM, and the B60's
MUL_MAT_ID tile is 4,4,2,4. Measured (`measured-here`, 2026-10-11, B60):
the needle prefills at 640-645 t/s with 9,500 MiB of slots and 131,072
context (408 before), decode equal (27-29 t/s in that configuration),
nothing evicted, VRAM peak 24.2-24.3 of 24.48 GB. 0034 and 0035 make the IQ
kernels' byte arithmetic and the IQ4 codebook cheaper (Flash-Next decode
~5 % at 13,000 MiB; the coder on the A770 +2 %).

**Decode since 0.7.5.** Two waits before every verify are gone
(`measured-here`, 2026-10-13, B60, 131,072 context, q8_0 KV, 11,300 MiB of
slots, MTP 2, the bank stream; three 300-token answers):
- The n-gram table (27 GiB, read row by row on the host) is read lazily
  with `--llama-cpu-moe`: `MADV_RANDOM`, each graph's rows prefetched
  together. llama.cpp's AUTO lazy mode is OFF on OpenCL devices, and each
  row had been a synchronous page fault: 2.0-7.7 ms a verify, now 0.3-0.6.
  The load is ~40 s shorter.
- The expert cache's swaps run on their own queue (`contrib/llama.cpp`
  0042, after Strata's adapt stream), issued right behind each graph: the
  verify's input copies no longer wait for them (2.6-6.0 -> 0.94 ms).
  `LLAMA_EXPERT_CACHE_SPARES` (default 4 a layer, ~263 MB of pinned host
  memory at Flash-Next's sizes) sets the spare bank entries a swap's victim
  goes to; `LLAMA_EXPERT_CACHE_NB=0` brings back the exchange on the
  compute queue.

Decode 30.5-35.7 -> 33.1-37.0 t/s against the 0.7.4 package (two A/Bs
chained, their shared arms agreeing), prefill 661-663 -> 672-674 t/s, the
answers and the drafts' acceptance identical.

**Short prompts since 0.7.6** (`contrib/llama.cpp` 0043, `measured-here`,
B60, the configuration above): an expert cache's MUL_MAT_ID takes the GEMM
from 64 tokens (`GGML_OPENCL_KQ_MM_ID_CACHE_MIN_TOK`); below that the bank
stream copied every bank tensor whole for a few tokens. A 24-token prompt
prefills in 0.64 s instead of 1.87; 64 tokens and up unchanged; KL +0.0004
nats.

**Prompts below 256 tokens since 0.7.7** (`contrib/llama.cpp` 0044,
`measured-here`, B60, the configuration above): the bank stream runs from
256 tokens a ubatch (`GGML_OPENCL_BANK_STREAM_MIN_TOK`); below that a MoE
GEMM gathers its routed bank experts. 77 tokens 1.84 -> 1.11 s, 173 tokens
1.83 -> 1.54; 269 and up unchanged; the same tokens.

**Since 0.7.12** (`measured-here`, the units' flags): llama.cpp `3e4dfa8`
(upstream master of 2026-10-15) with the 56 patches ported; the dense agent
and the coder decode and prefill as on `bed0a85`, Flash-Next +1.3 %
(`contrib/llama.cpp/README.md`, "Moving the pin"). The package's ggml-cpu is
built with `-march=native` (every package since 0.5.5 was SSE-only, which
cost Flash-Next with the CPU misses 7.7 % on one answer, 45.6 against 49.4
t/s). Flash-Next's draft head is
`mtp-flash-next-q8e4n-hq4k.gguf` (its LM head Q4_K: +1.5 %, 156 MiB less
VRAM).

**Flash-Next since 0.7.11** (`contrib/llama.cpp` 0056, `measured-here`, B60,
the Flash-Next unit's flags): with `LLAMA_EXPERT_CACHE_CPU_MISSES=1` up to 16
missed (token, expert) pairs of a decode layer are computed on the CPU from
the bank in host memory, with Strata's multi-token AVX2 rows, while the card
computes the hits and reads the other misses over the link. Decode 36.3 ->
41.8 t/s on the mean of six answers (+15.2 %; the code answer, whose cache
hits least, +32 %), KL +0.0028 nats, Paris and the needle right. It keeps 8
CPU threads busy while Flash-Next decodes; the coder decoding at the same
time on the A770 loses ~1 %.

**Flash-Next since 0.7.10** (`contrib/llama.cpp` 0053-0055, `measured-here`,
B60, the Flash-Next unit's flags): the low-bit expert kernels' weight decode
(IQ2_S / IQ3_S signs, Q2_0's fields) by multiplies, the same values: decode
+0.9 % (0053), the prompt GEMM's copy +0.2 % prefill (0054). Infernix's LFRU
expert-cache policy (0055, an opt-in, dropped from the series in 0.8.1):
+1.6 % decode over Strata's adapt rule on the gate set (Strata's request
and two answers), but -2.1 % on six other prompts (code, German, history,
a script, a story, cryptography: 32.6 against 33.3 t/s), the same texts.
Against the 0.7.9 package the series with the policy
decodes +2.7 %.

**Decode since 0.7.9** (`contrib/llama.cpp` 0049-0052, `measured-here`):
fused decode launches (0049), the delta net's rollback snapshots written
into the recurrent cache (0050: the dense agent +5.1-5.3 %) and its gating
in the kernel (0051), all with the same text. `--llama-reserve-cells N`
(0052) reserves the compute buffers for N cache cells instead of the whole
context and cuts deeper prompt chunks to fit: Flash-Next at 131,072 tokens
with N = 20,480 and 13,400 MiB of expert slots decodes 38.4 / 43.0 t/s
against 34.8 / 38.0 (3 drafts with the stop at 0.5, Strata's long
request), the 20k prefill unchanged, a 72k prompt 128.7 ->
173.0 s.

**Inputs since 0.7.8** (`contrib/llama.cpp` 0047, `measured-here`, B60, the configuration
above): a
graph's inputs are staged in a USM host ring and the scheduler waits once a
split: a verify's input copies 926-949 -> 582-593 us, decode +1.1-1.4 %; on
the coder (A770, behind the chipset link) ~2.0 -> 0.13-0.25 ms a graph,
decode +14-15 %. 0046 writes an adapt step's expert tables in one call
(+0.1-0.6 %).

The UD-Q3_K_XL file (52 GiB of experts) serves the same way at 235 t/s
prefill and 12-13 t/s decode without MTP (2026-10-06).

**Two cards** (`--device GPU.0,GPU.1 --llama-layer-split K`;
`contrib/llama.cpp` 0023 and 0024, `docs/campaigns/layer-split-two-cards.md` (on the `qfndev` branch)).
llama.cpp's layer split runs layers [0, K) on the
first card and [K, n_layer) with the output head on the second; each card
keeps the KV and recurrent state of its own layers. The cards are named as
above, each by its own OpenCL platform (`GGML_OPENCL_DEVICES`); two cards
need K, there is no automatic split. arcint reads n_layer from the GGUF
(`<arch>.block_count`, MTP layers included) and sets `tensor_split` to
{K - 0.5, n_layer + 1 - (K - 0.5)}, which places the boundary at K exactly
(`src/exec/llama_layer_split.h`); K runs from 1 to the last layer that runs: the
GGUF's MTP layers count only when this GGUF's MTP block is loaded
(`--llama-mtp` without `--llama-mtp-gguf`).

- `--llama-expert-cache A,B`: one expert cache per card, over its own layers,
  in `--device` order (MiB; 0 keeps none on that card): its own slots, its
  own bank in USM host memory of that card's context, its own tables, swaps
  on its own queue and its own counters, ranked from its layers' share of
  the profile. Each card's budget leaves room for what a request allocates
  late (the campaign's eviction note).
- The MTP model of `--llama-mtp-gguf` runs on `--llama-mtp-card N`
  (default 0, the first card). It reads only the last layer's rows, through
  host memory, so any card can run it. On the B60 + A770 it proposes in
  about half the time on the B60. The draft head of `--llama-mtp-vocab`
  sits on the second card, next to the output head.
- The load log has an `expert cache:` line per card, and after each request
  a line per card next to the summed one.

### Flash-Next quant options

The operator settled the serving shape on 2026-10-15 (charter A2) and made
IQ3_XXS the default the same day, for its accuracy, then IQ3_S on 2026-10-20
("IQ3_S is the new Qwen Flash-Next model"; the record is in
`docs/campaigns/flash-next-llama-engine.md`, on the `qfndev` branch); the KL shortfall
against unsloth's Q8_0 is accepted. The other quants stay available on demand, on the
same endpoint and served name, one at a time (`measured-here` unless
marked):

| GGUF | KL / top-1 vs unsloth's Q8_0 on the CPU (16 x 512) | host bank at the unit's slots | state |
|---|---|---|---|
| ISTA-DASLab GSQ-RCO IQ2_XS (shard 1 39.2 GB) | 0.294 / 87.1 % | 20.32 GiB at 13,400 MiB | on demand, the faster option (the Flash-Next unit with this `--gguf` and 13,400 MiB of slots): 665.6 t/s at the 20k needle, 42.3 t/s (0.8.0's served check) |
| ISTA-DASLab GSQ-RCO IQ3_S | 0.127 / 92.1 % (served) | 36.06 GiB at 11,600 MiB | the default (`arcint-flashnext`) since 2026-10-20, 11,600 MiB of slots (the card-side weights 0.37 GiB larger than IQ3_XXS's): 33.3 t/s decode on the six answers (IQ3_XXS 38.1 on the same package, 1.2.1), 535.5 t/s at the 20k needle (622), VRAM peak 23,478 MiB without eviction |
| ISTA-DASLab GSQ-RCO IQ3_XXS (shard 1 47.0 GB) | 0.218 / 89.7 % (served) | 28.72 GiB at 12,000 MiB | the rollback, the default from 2026-10-15 to 2026-10-20, 12,000 MiB of slots with the CPU misses: 595.1 t/s at the 20k needle and 35.1 t/s in 0.8.0's served check; 597.9 t/s at the 20k needle, 33.9 / 37.5 / 37.3 / 33.5 / 30.6 / 30.9 t/s on six answers (20.7 / 26.2 / 28.9 / 18.7 / 21.2 / 18.5 without), KL 0.2910 against 0.2866 without (8 x 512), peak 23,306 MiB (13,400 MiB from ZFS thrashed: 6.4-11.7 t/s at peak 24,440) |
| unsloth UD-Q3_K_XL (3 shards, 90 GB) | 0.100 / 93.3 %, inside the bar | ~39 GiB | 235 t/s prefill, 12-13 t/s decode without MTP (2026-10-06, before the bank stream and the CPU misses); needs the planned 96 GB host |

The IQ3_XXS file mixes its expert types by layer: gate/up IQ2_S in 10
layers, IQ2_XS in 10, IQ2_XXS in 9, IQ3_S in 13, IQ3_XXS in 6; down IQ4_NL
in 18, Q2_0 in 30 (`code`, gguf-py).

Every option needs its file on the NVMe, not the ZFS pool (an IQ3_XXS answer
from ZFS decodes at 4-5 t/s, bound by storage reads), its host bank free
beside the page cache (the bank is pinned), and a slot budget measured at the
20k needle against the card's peak (`--llama-expert-cache`, §"The expert
cache"). An option runs from the Flash-Next unit with its own `--gguf` and
`--llama-expert-cache`, on the same port and served name.

## MTP (`--llama-mtp N`)

The GGUF's own MTP head drafts up to N tokens; the target verifies them in
one decode, and arcint's sampler walks the verified rows in order, keeping
the draft while it agrees -- every emitted token is the target's own pick
at its row. The text is not byte for byte the plain loop's: the target's
numbers depend on how many rows a verify carries (`measured-here`, the B60,
2026-10-16: plain and MTP 5 give different texts, the acceptance task 8/10
and 10/10 at 212,992 tokens); the answer-level bar is the gate. The drafter
is the single-head case of llama.cpp's `draft-mtp`
(`common/speculative.cpp` at the pin) rebuilt on libllama in
`src/exec/llama_spec.cpp`: llama.cpp's common library compiles another
cpp-httplib (0.58) than arcint's (0.18) into the binary, and the server
then failed to bind. A rejected draft rolls back on the device through the
target's per-token recurrent snapshots (`n_rs_seq` = N). The logits rows
are bounded to 1 + N per lane: unbounded, llama.cpp reserved them for a
whole ubatch, vocabulary-wide, in both contexts, and the coder with its MTP
layer hung the A770 (two engine resets).

**Under sampling the target's distribution is kept exactly** (`code`, audited
for the draft-depth cutoff below, 2026-11-02): the walk samples each verified
row with the sampler's own state as of that token (`src/exec/verify_walk.h:36`,
its history fed by `observe(tok)` at `:49`), and accepts a draft only when
that drawn token equals it (`:72`); the call site is
`src/exec/backend_llama.cpp:2166-2170`. An accepted draft is therefore only a
token the target's draw already produced, and a mismatch stops the walk, so a
round draws once per emitted token and never advances the sampler's random
stream over an unemitted row. That is the plain loop's rule with our own
sampler -- not llama.cpp's rejection sampling, and no importance weighting is
owed: the emitted sequence is distributed as the plain loop's, `code`.

### The draft-depth cutoff (`--llama-mtp-depth-max N`)

Past N tokens of a slot's context (prompt plus generated) the slot stops
drafting: a round is a one-row decode, no draft step, no extra verify rows
(`src/exec/spec_depth.h`, the round's width; the reference is the fork's
`--spec-draft-depth-max`, `code`, `arc-b580/tools/server/server-context.cpp:447,3654-3657`).
The depth is read every round (`src/exec/backend_llama.cpp:2104`, `pos0 + 1`),
so a later, shorter request on the same slot drafts again; the MTP context is
still fed, which is what keeps its carried row and pending rows current.
`0` is off and byte-identical to before. `/props` reports `mtp.depth_max`.
At greedy the pick is the same token either way (`code`: the target argmax at
that position; the verify's batched numerics alone differ, above); under
sampling the text may differ by design -- the facts stay the bar (operator,
2026-11-02). Device-free cells: `tests/test_mtp_depth.cpp`, red cases in
`docs/campaigns/research-concept-mining/arc-b580/audit.md` item 6.

Served (`measured-here`, 2026-10-03, the acceptance task through arcint):

| model, card, drafts | decode, plain -> MTP | accepted | acceptance task |
|---|---|---|---|
| dense 27B, B60, 3 | 18.0-19.5 -> 30.8-35.7 t/s | 69-88 % | 10/10 at temperature 0; 13 of 20 sampled at 10/10 (plain arms 10, 11, 15 of 20) |
| coder, A770, 2 | 47.5 -> 67.1-68.9 t/s | 86-91 % | 10/10 at temperature 0; 9 of 9 sampled |

The verify walk (`src/exec/verify_walk.h`) is a pure function with its own
tests (`tests/test_verify_walk.cpp`: full and partial acceptance, a stop
token, the token budget, cancellation, and seeded sampled walks that draw
exactly what the plain loop draws; dropping its `observe()` fails them). A
review found no blocker; its fixes are in: the lane cleared when a request
fails mid-step, the drafter's carried row reset after a trimmed prefix, the
context budget of the plain loop (one token more at the limit before),
`/props` reporting MTP.

The greedy text with MTP matched the plain path's for the first 2,585
characters of the dense answer, then diverged at one line (the verify's
batched numerics; plain builds differ from each other the same way).

The coder with its MTP layer fits the A770 up to a 16,384-token context
(prefill 1,070 t/s); at 24,576 prefill drops to 585 t/s and at 32,768 to 67
with decode at 22 t/s: VRAM paged over the link. The dense model serves
122,880 tokens on the B60 with f16 KV (`--n-ctx 122880`, 2026-10-04,
`measured-here`). 24.4 of 25.7 GB of VRAM are in use. A 30,065-token prompt
prefills at 528 t/s at both 122,880 and 32,768, and a 120,945-token prompt
in 579 s.

## DFlash2 (`--llama-dflash-gguf FILE`, `--llama-dflash N`)

Built 2026-10-16, opt-in, measured below
(`docs/campaigns/dflash2-agent.md`, on the `qfndev` branch). A DFlash2
drafter drafts a block in place of the MTP head: one drafter pass proposes up to N tokens (default 7,
at most its trained block less one), conditioned on the target's hidden
states, and the target verifies them in one decode through the same verify
walk and recurrent rollback as MTP. The drafter is llama.cpp's
`draft-dflash` at the pin rebuilt on libllama in `src/exec/llama_dflash.cpp`
(`code`, the source map with file:line is in the campaign):

- **The drafter**: a five-layer model of llama.cpp's `dflash` architecture
  (`src/models/dflash.cpp`) with a sliding window of 2,048 positions,
  loaded as a second model on the card. It borrows the target's embeddings
  and LM head through `ctx_other`. The GGUF comes from llama.cpp's converter
  at the pin (`convert_hf_to_gguf.py <DFlash2 dir> --target-model-dir <the
  model's HF dir>`); phase 0 quantized it to Q4_K_M with the two selector
  codebooks kept F16 (1.33 GB).
- **What it reads**: the inputs of the target layers the GGUF names (for
  Qwen3.8-27B-DFlash2: 6, 20, 34, 48, 62, the checkpoint's ids + 1). After
  every target decode, prompt chunk or verify, those rows go into the
  drafter as an embedding batch at their positions, where it writes them
  as K/V. They are read where the target produced them: the target keeps
  the layer inputs in a device buffer and the injection batch names their
  rows there (`llama_batch_ext_add_embd_row`), so no row of them crosses
  the host; host copies are the fallback for a tap list that is not
  ascending (the buffer holds the layers in ascending id order) or a
  drafter whose backends cannot read the buffer. At prefill only the last
  2,560 prompt rows go in, and the window before each checkpoint the
  prefill takes (beyond the reference: the operator's decision,
  2026-10-16; the drafter attends 2,048 positions); a decode whose rows
  all lie outside that plan has the target extract no layer inputs at all.
- **A draft**: one drafter decode of the last token and N mask tokens per
  lane; the DFlash2 selector packs each position's top-16 candidates and
  their transition scores, and the walk (`src/exec/dflash_walk.h`, a pure
  function with its own tests) picks greedily, each position from the
  previous pick's transition row. `--llama-dflash-min-p P` stops at a pick
  with less than P of its 16-way softmax. The block's K/V then leave the
  drafter; after the verify both contexts are cut at the accepted end.
- **Checkpoints**: a context checkpoint carries the drafter's window K/V,
  as llama.cpp's server's do, and a restore loads it back
  (`src/exec/spec_state.h`).
- **Refused**: with `--llama-mtp` and its options (one drafter a context),
  under `--llama-layer-split`, and for a GGUF that is not a DFlash2 drafter
  of this model (architecture, width, vocabulary size, target layers, a
  mask token).
- **Lanes**: one drafter decode drafts every lane's block.
- **The draft ubatch** (`--llama-dflash-ubatch N`, default 64): llama.cpp
  reserves the drafter's compute buffer for a token ubatch of N rows, each
  with the LM head's 248,320 f32 logits (485 MiB at 512, 61 at 64);
  llama.cpp's own knob is `--spec-draft-n-ubatch`. Injections are cut into
  chunks of N.
- **Logged**: the decode line carries the verifies and the tokens a verify;
  `/props` a `dflash` block; at `-vv` a line a verify (accepted a/n).

Phase 0 measured the reference's own `llama-server` at the pin on the B60
(`measured-here`, 2026-10-16, the agent at 32,768 tokens, q8_0:q4_0,
greedy): DFlash2 with the Q4_K drafter at 7 drafts decoded 84.3-85.5 t/s on
a code answer, 46.5-46.6 on prose and 37.0-38.3 at a 4k context, against
MTP 5's 55.3-55.4, 33.3-33.4 and 31.1-33.0, with the same answer bytes.
In arcint (`measured-here`, 2026-10-16, the B60, the agent's Q4_K_M at
212,992 tokens, the Q4_K drafter, draft ubatch 64, against MTP 5 in the same
build): +27 % on a code answer, -5 % prose, -8 % at 4k, -2 % at 55k, -33 %
at 130k, -36 % at 200k; the reference's own server loses past ~60k too
(+30 % at 4k, +15 % at 58k, -26 % at 135k, its drafts accepted 37 -> 16 %),
so the loss past ~60k is the reference's too. Below it the reference gains
(+30 % at 4k, +15 % at 58k) and the port does not (-8 %, -2 %): that gap is
open, not attributed. Every draft passes the target's verify (red builds:
drafts kept without the target's verdict change every answer, a drafter
that drafts nothing gives plain's bytes). At 212,992 tokens its acceptance
task scored 0/10, twice the same bytes, where MTP 5 and MTP 7 scored 10/10
and plain decoding 8/10 in the same build (at 32,768 tokens DFlash2 scored
10/10). The target's greedy text depends on how many rows each verify
carries (red build 5, `measured-here`), but MTP 7's verifies carry 8 rows
too, so the row count alone does not explain the 0/10; where the verifies
fall in the text differs between the drafters. Not attributed further
(open). Opt-in: the agent unit keeps MTP 5 at 245,760 tokens (operator,
2026-10-16); the legs and the red cases are `tests/dflash/legs.sh` and
`tests/dflash/build-red.sh`.

## DSpark (`--llama-dflash-gguf FILE` with Inkling 2 Mini's drafter)

Opt-in; without the flag nothing changes. A drafter GGUF whose metadata says `dflash.has_markov_context` goes to
arcint's DSpark driver (`src/exec/llama_dspark.cpp`; every other `dflash` GGUF is DFlash2's, above). It is Inkling 2
Mini's own speculative drafter, converted from the publisher's checkpoint by `tools/inkling2_dspark_to_gguf.py`
(`markov_w1` as F32 by default, `--markov-w1`), and the series' patches 0214-0218, 0240-0243b, 0245 and 0246 carry
it; the patch
README's sections give the design, the lossless argument and every deviation from the vLLM-XPU reference.

- **What it reads**: four taps of the target (the inputs of three layer visits and the final norm's output) after
  every decode, prompt chunk or verify, written into the drafter's K/V; the Markov head's context row goes into a ring
  keyed by position. The taps are read where the target produced them: the target keeps the layer inputs in a device
  buffer and the injection batch names their rows there (`llama_batch_ext_add_embd_row`), so no tap crosses the host;
  host copies are the fallback for a tap list that is not ascending or a drafter whose backends cannot read the buffer.
- **A draft**: one drafter decode of the trained 8-row block at the anchor's position; the Markov chain over the first
  `--llama-dflash N` rows (1-7, default 7) gives N greedy drafts; the target verifies 1 + N rows and rolls back
  through its recurrent snapshots.
- **`--llama-dflash-shortlist K`** (0-1024; 0 off; absent: 512 for a DSpark drafter, applied at the load): the chain
  over each row's K best base logits only, the drafted ids out of the graph instead of the logits. Measured on the
  Arc Pro B60 against DSpark off, paired: K = 256 +16.9 / +21.4 / +13.6 % at d0 / 32k / 77k (each more than 2 SE,
  0241's gate); K = 512 +27.9 % at 32k and +15.8 % at 77k (the K512 card leg, Arc Pro B60 at 165 W, width 3:
  ten pairs a depth, each more than 2 SE), and at d0 52.68 against K = 256's
  51.26 t/s (the K sweep). The reference's coding profile serves 256, and arcint defaults to 512 on that
  measurement. A drafter the shortlist does not serve (a confidence head, d2t, a `markov_w2` LoRA, no rnn head, a
  bias width that is not the vocabulary): with the flag absent it falls back to the full chain after one draft step,
  with one log line; a given K > 0 drafts nothing there and the warning names `--llama-dflash-shortlist 0`. A DFlash2
  drafter has no Markov chain: it stays off unless the flag is given, and a given nonzero K is refused. With
  `--llama-dflash-shortlist 0` the full chain's drafts are ids from an in-graph ARGMAX too (0243b).
- **Several lanes**: the ids path needs the draft decode in one ubatch. Lanes without `--lane-ctx` share a draft
  context that can split it; the ids then come back for the last ubatch's lanes only and the others draft nothing
  that step, without a line (a known limit; one lane and named lanes are not affected; the answers stay right).
- **`--llama-dflash-kv K[:V]`**: the drafter context's K/V (f16 as trained, q8_0, q8_0:q4_0).
- **`--llama-dflash-shortlist-probe FILE`** (a measurement aid, off by default): a JSON line a verified draft with
  the full chain's pick at each position; `tools/dspark_probe_read.py` reads the shortlist's accept price from it. It
  adds the full chain's cost back to every propose.
- **Refused**: a target that is not Inkling 2, `--llama-dflash-min-p` (the drafter has no confidence head), with
  `--llama-mtp`, and the shortlist flags with a DFlash2 drafter.
- **Logged**: the load line names the driver, the width and the shortlist; `/props` `dflash.kind` is `dspark`.

On the Arc Pro B60 capped at 165 W (`measured-here`; Inkling 2 Mini IQ4_NL at q8_0:q4_0 K/V, width 3, F32
`markov_w1`, K = 256, 768-token code continuations, paired against DSpark off): +16.9 % decode t/s at depth 0,
+21.4 % at 32,768 and +13.6 % at 77,000, each more than 2 SE; the shortlist's accept 48.6 % against 55.7 % for width
3 without it, as its probe predicts within the run's spread. The figures and the K sweep are in the CHANGELOG
("1.8.4"), whose release evidence is uncapped: decode +27.8 % at depth 0 and +21.7 % at 32k, prefill at 32k -5.1 %, a different set from the 165 W rows here. The figures are also in the patch README's 0241 section. Owed: the KL gate against the CPU base, width 5 against 7.

## Quantized KV (`--llama-kv K[:V]`)

`q8_0` and `q8_0:q4_0` run on the Intel attention kernels of
`contrib/llama.cpp` 0015. 0015 also has a 4:4 kernel; arcint refuses 4:4
because it drops the dense 27B's top-1 agreement by 1.2 points, past the
answer-level bar. Any other pair has no kernel and would dequantize
all of K and V to f32 on every call, so arcint refuses it. A quantized V
makes llama.cpp force flash attention on (no automatic fallback). A layer
whose head size the OpenCL backend does not take then runs its attention
on the CPU. Measured on the head-size-256 Qwens only (the dense 27B and the
coder). The MTP draft context takes the same types.

The prices, KL and speed are in the 0015 section of
`contrib/llama.cpp/README.md`. On the dense 27B:
- 8:8 costs 4 % of prefill at 4k, 8 % at 16k depth;
- it costs 4-5 % of decode;
- its KL is within the noise of f16's.

**Dense 27B, B60, 245,760 tokens** (since 2026-10-12; 196,608 on 2026-10-11,
`docs/campaigns/agent-context.md` (on the `qfndev` branch), `measured-here`, arcint 0.7.3, MTP 5):
`--n-ctx 196608 --llama-kv q8_0:q4_0`. The needle at 40 % of a 195,451-token
prompt is answered (prefill 1,059 s, 184.6 t/s; decode at that depth 12.0
t/s); the acceptance task 10/10 greedy (one run); KL 0.005950 / 97.30 %
against q8_0's 0.004099 / 97.75 %; 4k and 128k prompts as fast as with q8_0
(on the deployed unit at 196,608: 4k 836.9 / 36.6 t/s, 128k 256.8 / 17.7,
against q8_0's 786.8 / 37.8 and 256.1 / 16.6); VRAM peak 22,773 MiB of the card's 24,480, nothing evicted. 212,992 tokens
also run (peak 23,247 MiB). At 229,376 (the deployed size): the needle at 40 % of a
223,628-token prompt right (prefill 164.9 t/s, decode there 13.3 t/s), the task 10/10,
peak 23,721 MiB. At 245,760 (deployed): the needle in a 236,938-token prompt right
(prefill 157.2 t/s, decode there 11.5 t/s), the task 10/10, peak 24,195 MiB (238 MiB margin).
Since 0.7.7 (`contrib/llama.cpp` 0045, `measured-here`, the deployed flags: q8_0:q4_0, MTP 5) the
prompt attention splits a call's keys across work-groups when a wave would run
part empty: prefill 54,895 tokens 668.0 -> 690.6 t/s, 138,028 461.6 -> 490.1,
228,120 342.9 -> 370.1; the needles right, the task 10/10, KL 0.005652 against
0.005950, peak 24,291 MiB.

**Dense 27B, B60, with MTP** (5 drafts, the 40,960-id head) and
`--llama-kv q8_0`:
- serves `--n-ctx 131072` (peak VRAM 23.06 of 25.7 GB). With f16 KV, MTP
  at 131,072 overcommitted the card: a copy-engine reset;
- a 128,133-token prompt prefills in 772 s (166 t/s), and decodes at
  7.5 t/s at that depth (38 % draft acceptance, a repetitive prompt);
- re-measured 2026-10-08 (`measured-here`; the qfndev build after 0025, one
  lane, `--n-ctx 131072`, the agent's flags; the repository's source as
  context with a cold prefix per run; 400 tokens greedy; one run per cell):

  | prompt | prefill | decode, MTP 5 | drafts accepted | decode, no MTP |
  |---:|---:|---:|---:|---:|
  | 4,109 | 824-910 t/s | 36.6 t/s | 37 % | 18.4 t/s |
  | 28,833 | 589-638 t/s | 32.3 t/s | 43 % | 15.1 t/s |
  | 129,981 | 252-272 t/s | 19.3 t/s | 47 % | 9.7 t/s |

  The prefill range is the MTP arm against the plain one. At 129,981 tokens
  both arms answer a question about the context's first file correctly.
  Peak VRAM is 21.4 GiB with MTP and 19.8 without, with GTT at 24 MiB (no
  eviction). MTP doubles decode at every depth. Since the 7.5 t/s above,
  0016 changed the verify attention; the prompt differs too, so the gain is
  not attributed to 0016 alone;
- the acceptance task scores 10/10 at temperature 0, decode 47.1 t/s.
  The 52.6 t/s in the table above is the same prompt and drafts with f16 KV
  at the default 32,768 context. The difference, 10 %, is more than
  llama-bench's 4-5 % for 8:8. The cause is not separated: the KV type
  against the context size (the verify rows run through the quantized
  split decode).

**The deployed agent (0.5.6, 2026-10-04, `measured-here`).** The unit as
shipped (`--llama-kv q8_0`, 131,072 tokens, MTP 5) scores 8/10 at
temperature 0, four runs out of four. The two lost cases are CRLF and LF
row handling. The probe with the same flags had scored 10/10 once.

Greedy runs at `--n-ctx 65536` on the same binary and prompt, two each:

| KV | MTP 5 | plain |
|---|---|---|
| q8_0 | 10, 10 | 2, 2 |
| f16 | 10, 10 | 10, 10 |

A greedy score is one trajectory. It repeats within a configuration and
flips between configurations (KV type, MTP's verify batches, context
size). It cannot separate the KV types. The sampled task can, 30 runs
each, MTP 5, `--n-ctx 65536`:

| KV | mean | runs at 10/10 |
|---|---|---|
| q8_0 | 7.4 | 15 of 30 |
| f16 | 8.13 | 19 of 30 |

- The gap of 0.73 is under one standard error (0.87, per-run spread
  ±3.4).
- The second batch of 20 alone is reversed: q8_0 8.3, f16 8.0.
- The earlier f16 arm at 32,768 had a mean of 7.4.

With KL equal (0.003966 against 0.004034), 8:8 holds the answer-level bar,
and the agent stays on this configuration. The deployed unit's own sampled
runs: mean 7.2 over 10.

**DFlash on this engine.** The pinned llama.cpp carries DFlash and DFlash2
drafting (`code`): `common/speculative.cpp` (type `draft-dflash`, DFlash2
when the draft GGUF has a selector top-k), `src/models/dflash.cpp`, and the
converter in `convert_hf_to_gguf.py`. DFlash2 ran on the retired OpenVINO
engine (`--dflash`, 44.8 t/s against MTP's 33.0 there). On this engine it is
built and opt-in, measured as not paying for the agent's long contexts
(DFlash2 above, DESIGN §8.5).

**Verify attention at depth (0.5.7, `contrib/llama.cpp` 0016).** On the
B60, MTP verify calls (4-8 rows) take a kernel that reads K/V once per KV
head for all its query heads and rows. With the agent's flags at 62,597
tokens of depth, decode went from 11.0 to 15.6 t/s (`measured-here`); the
campaign is `docs/campaigns/gqa-small-t-decode.md` (on the `qfndev` branch).

**Mistral Small 3.2 24B / Cydonia 24B (0.5.8), creative writing on the
B60.** The engine admits the `llama` architecture at that geometry only.
`contrib/llama.cpp` 0017 builds the XMX attention kernels at head size 128.
The README section of 0017 and the CHANGELOG have the numbers. The model has
no MTP head, so decode is plain: 25.2 t/s short, 18.2 at 16k and 8.4 at 89k
depth (`measured-here`). All 40 layers keep KV (85 KiB a
token at q8_0), which puts the ceiling at 98,304 tokens on the B60. Since 0.5.9 the writer
serves bartowski's imatrix Q4_K_M: KL against the model's Q8_0 is 0.016918
with q8_0 KV, against the static quant's 0.020316, top-1 equal
(`measured-here`; the 0017 section of `contrib/llama.cpp/README.md`).

**Coder, A770: smaller GGUFs for its context** (`measured-here`,
2026-10-04). Its Q4_K_M weights (16.06 GB) leave ~16k tokens with MTP. Two
mixes were made from the F16 GGUF with the model's imatrix. Expert gate/up
went to IQ3_XXS and expert down to IQ4_XS; the rest, the MTP layer
included, stayed as Q4_K_M has them. In mix2, layers 0-5 and 34-39 keep
gate/up at IQ4_XS.

KL is against Q8_0 logits on the CPU. A Q4_K_M reference would favour
Q4_K_M itself.

| GGUF | size | KL | top-1 |
|---|---|---|---|
| Q4_K_M (baseline arm) | 16.06 GB | 0.0212 | 93.43 % |
| IQ3_XXS mix | 9.92 GB | 0.0488 | 90.22 % |
| mix2 | 12.69 GB | 0.0402 | 90.86 % |

Both mixes serve `--n-ctx 98304` with MTP (4 drafts) and
`--llama-kv q8_0:q4_0` (14.2 GB of VRAM for the IQ3_XXS mix):
- a 95,323-token prompt prefills at 177-178 t/s;
- decode is 20.7-22.1 t/s at that depth and ~55 t/s shallow;
- the acceptance task scores 10/10 at temperature 0 and 3 of 3 sampled.

Both pass the KL bar and miss the top-1 bar, by 3.2 and 2.6 points against
1. Neither is adopted.

**The coder on this engine at 98,304 tokens (2026-10-05, `measured-here`).**
The per-layer expert types were then searched instead of chosen. An
evolutionary search took one gene per layer for expert gate/up and one for
expert down: 80 genes over IQ3_XXS, IQ4_XS, IQ4_NL, Q4_K and Q5_K, built
with the imatrix from the F16 GGUF. Fitness was top-1 agreement with the
Q8_0 logits first, KL second, within the byte budget that fits 98,304 tokens
with MTP. The winner, genome `c5f495ac`, is 14.60 GB. `shq8` is the same
genome with every layer's shared expert (`ffn_{gate,up,down}_shexp`) at
Q8_0 instead of Q4_K/Q6_K. Layer 36's expert gate/up go from IQ4_XS to
IQ3_XXS to pay for it, so the size stays the same.

Judged on the A770 through its own kernels (KL is 64 x 512 against the Q8_0
logits, a larger slice than the table above). Served with `--n-ctx 98304
--llama-mtp 4 --llama-kv q8_0:q4_0`:

| GGUF | KL | top-1 | VRAM peak, 94,926-token prompt | prefill there | decode there / shallow | acceptance task, T=0 / 10 sampled at 0.7 |
|---|---|---|---|---|---|---|
| Q4_K_M (baseline arm) | 0.02374 | 95.53 % | does not fit | | | 10/10 |
| c5f495ac | 0.02305 | 95.33 % | 16.67 of 17.08 GB | 292.5 t/s | 21.5 / 58.6 t/s | 9/10 / all 10/10 |
| c5f495ac shq8 | 0.02367 | 95.43 % | 16.67 of 17.08 GB | 285.1 t/s | 19.5 / 57.5 t/s | 10/10 / all 10/10 |

Both pass the answer-level bar against Q4_K_M (top-1 -0.20 and -0.10
points, KL lower). The operator moved the coder service to this engine with
`c5f495ac` on 2026-10-05, and to `shq8` the same evening. The OpenVINO
service was its way back until that engine was retired (0.8.0).

**Confound in that table's answer-level column (`code`, 2026-10-20).** It was
recorded in b642716, the same commit that introduced `--llama-checkpoints`
with default 32, and it predates 83814b3 (2026-10-16, the drafter's state
through the checkpoints). So every row ran with context checkpoints ON, and
with the checkpoint code as it stood before that change. On 2026-10-20 the
same unit with `--llama-checkpoints 0` scores 10/10 at T=0 where the
checkpoints-ON configuration scores 9/10 (`measured-here`,
`docs/proposal-coder-checkpoints-0.md`) — the same 9-versus-10 flip that row
attributes to the quant. Read the column as *quant and checkpoint
configuration together*; it does not isolate the quant, and it is not
re-measurable from these rows. The KL and top-1 columns are unaffected: they
come from logits, not from served answers.

llama.cpp's own loop (`llama-speculative-simple`, raw prompt) for
reference: coder 68.1 t/s with 2 drafts, dense 31.9 with 3; four drafts
fall to 46.0 and 10.7 (a 5-row verify leaves the 4-column K-quant matvec).

Since then (2026-10-03, `docs/campaigns/mtp-cycle-wall.md` (on the `qfndev` branch) has the
references and every number):

- `contrib/llama.cpp` 0009 multiplies K-quants by 2 to 16 tokens on XMX,
  reading each weight once. An 8-row dense step went from 6.0x to 1.21x a
  1-row step.
- The drafter takes draft 0 from the catch-up batch, as Strata's does. That
  needed 0010, a masked-nextn row fix in the MTP graph.
- `--llama-mtp-vocab FILE` drafts from a subset of the vocabulary: the
  draft steps read those rows of the head instead of all 248k.
- `--llama-mtp-gguf FILE` takes the MTP layer from a separate MTP-only GGUF
  (the pin's `convert_hf_to_gguf.py --mtp`: the MTP block, the embedding and
  the LM head), loaded as a second model on the card, as llama.cpp's
  draft-mtp loads one. Flash-Next's GGUFs carry no MTP layer; its head comes
  from the checkpoint's 31 `mtp.*` tensors. With `--llama-mtp-vocab` a
  hyper-connection model's draft head first mixes the four streams the MTP
  layer returns (the file's `nextn.hc_head_*` weights, as the model's graph
  does); on Flash-Next Strata's 106,299-token subset drafted 6 points fewer
  accepted tokens than the full head and decoded slower (30.6 -> 29.7 t/s).
  A qwen35moe head file may omit `output.weight` (llama.cpp 0105;
  `tools/coder_mtp_gguf.py strip-output`): the loader then makes no copy of
  the embedding as the LM head (398 MiB on the coder's card), and the draft
  head reads its vocabulary rows from the served file. That needs
  `--llama-mtp-vocab`: without it the MTP context asks for logits and has no
  head, so the engine refuses at start. A head file with `output.weight`
  loads as before. Card proof and VRAM difference:
  `docs/campaigns/mtp-head-fit.md`.
- `--llama-mtp-min-p P` stops drafting at a token the MTP head gives less
  than P and leaves it out of the verify (Strata's `--spec-min-p`); off by
  default. On Flash-Next IQ2_XS 3 drafts with 0.5 matched 2 without it
  (30.3 t/s), 4 drafts lost (24.3).
- The MTP context runs ubatches of at most 512 rows: its compute buffer
  follows the ubatch (Flash-Next: 774 -> 197 MiB on the card).

Served, the same prompt at temperature 0, 10/10 in every run
(`measured-here`):

| model, card | drafts | decode |
|---|---|---|
| dense 27B, B60 | 5, 40,960-id head | 52.6 t/s |
| coder, A770 | 4, 40,960-id head | 79.3 t/s |

The dense model's 20-run sampled arm with that configuration scored 11 of
20 at 10/10 (mean 7.4). The plain arm of the same binary scored 12 of 20
(mean 6.9), and the record's earlier plain arms 10, 11 and 15.

## Context checkpoints (`--llama-checkpoints N`, `--llama-checkpoint-step T`)

A count above 0 on a model that is neither hybrid nor recurrent, and whose SWA cache is not window-sized (`--llama-swa-window`), is refused at start: a full-size attention cache trims, so there is nothing to snapshot. The default of 32 is not a request.

The Qwen 3.x models are hybrid: their GatedDeltaNet layers carry a recurrent
state that llama.cpp cannot cut back to an earlier token (it refuses the
partial `seq_rm`). A lane always reused a follow-up that only appends to what
it holds (thinking off, 24,387 of 24,418 tokens, `measured-here`). A request
that shares less re-prefilled from 0. That is a thinking turn, whose reply
the template re-renders without its think block, or an edited message.

The lane now keeps checkpoints of that state. This is llama.cpp server's
mechanism (`tools/server/server-context.cpp` at the pin, `code`):
- **where**: at the start of a batch that begins the last user message, a
  user message more than T (8192) tokens past the newest checkpoint, or
  4 + n_ubatch and 4 tokens before the prompt's end. The batches break
  there;
- **what**: the `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` state (the recurrent
  part, and the sliding window when `--llama-swa-window` sizes the SWA cache),
  in host memory, with the MTP drafter's carried row (llama.cpp stashes the
  draft state with each, `common_speculative_get_state`);
- **how many**: at most N (32) a lane. When full, llama.cpp's eviction
  applies: first those within T of an earlier one that an earlier request
  made, then the oldest;
- **restore**: the newest at or below the shared prefix. The attention KV
  is then trimmed there;
- **which models**: hybrid and recurrent ones, and an attention-only model
  whose SWA cache is window-sized (`--llama-swa-window`): its partial state is
  the window, not the whole KV. At the library's full-size SWA default a
  trim is exact and a partial state would be the whole KV, so no checkpoint is
  taken (Cydonia: none, its follow-up reused 5,346 of 5,353 tokens by trimming).

**The window-sized SWA cache (`--llama-swa-window`).** The library's default
sizes the sliding-window layers to the whole context (`swa_full`, DESIGN §3.4).
The flag sets `swa_full = false`: the SWA layers hold `n_swa + n_ubatch` cells
(padded to 256), the rest of the KV as before. llama.cpp's `seq_rm` on such a
cache always returns true and drops the cells from the cut on, so a prefix cut
below the retained window would leave a hole under the next query's window.
arcint reads the attention cache's own oldest retained position
(`llama_memory_attn_seq_pos_min`, patch 0153) before the cut and resumes from
the newest checkpoint when that history starts above the window; with no
checkpoint it clears and re-prefills. The rule is `src/core/swa_window.h`; the
probe is `tools/swa_ckpt_probe.cpp`.

Measured (`measured-here`, CPU, 2026-11-22, f16): the KV at 131,072 cells is
Inkling 24,576 -> 4,336 MiB, Dory `per_loop` 49,152 -> 12,720, Gemma 4 E4B
7,168 -> 2,088; a full-window checkpoint is 163.7 / 288.0 / 20.0 MiB. The
prefill-only arms and the checkpoint resume on the probe are in DESIGN §7.1.
`--llama-dory-kv last_loop` with the flag is refused at load: that mode's
prefill is chunk-boundary dependent (the probe's same-prompt floor is 0.026827
nats mean KL), so a resume cannot be held to the same logits; `per_loop` takes it.

User messages are found by the text that opens one, derived from the GGUF's
template by rendering it twice (ChatML: the start-of-turn marker followed by `user`, trimmed as llama.cpp trims it). llama.cpp's
autoparser finds the same delimiter; arcint renders with minja, so it derives
the delimiter itself.

Two deviations from the reference:
- llama.cpp supersedes a checkpoint at the same token count, while arcint
  keeps the existing one. The tokens below it are unchanged, so is its
  state, and keeping it saves a 150 MiB copy.
- llama.cpp's checkpoint reuse criterion (`pos_min_thold`, a `pos_min`/`pos_max`
  pair it marks as wrong for SWA models, `[TAG_CHECKPOINTS_FIX_POS_MIN]`) is
  not copied: arcint tests the SWA cache's retained position against the next
  query's window directly (patch 0153, `src/core/swa_window.h`).

Measured (`measured-here`, 2026-10-05). Each run is a 24.3k-token
conversation at temperature 0 with thinking on: t1 asks a question, t2
follows up on t1's reply, t3 edits t1's question. Arcint 0.5.11 + this
change, one sample a cell:

| model, card, lane | t2 prefill, cold -> warm | t3 prefill, cold -> warm | resumed at | t1 prefill, cost of taking them |
|---|---|---|---|---|
| dense 27B, B60, MTP 5, q8_0 KV | 38.75 -> 0.61 s | 38.73 -> 0.48 s | 24,341 (prompt end - 4), 24,321 (last user message) | 39.05 -> 39.89 s |
| dense 27B, B60, plain | 38.7 -> 3.4 s wall | 39.3 -> 4.6 s wall | the same | 80.8 -> 81.4 s wall |
| coder (iwolucion c5f495ac), A770, MTP 4, q8_0:q4_0, 98,304 ctx | 34.06 -> 0.54 s | 34.06 -> 0.48 s | 24,299 (prompt end - 4), 24,279 | 34.25 -> 35.04 s |

A checkpoint is 149.6 MiB on the dense 27B and 62.8 MiB on the coder. That
conversation kept 4-6 of them: 0.6-0.9 GiB of host memory a lane on the dense
27B. At the 32-checkpoint limit that is 4.7 GiB (dense 27B) and 2.0 GiB
(coder).

The answers were right in every arm. On the coder, the cold arm's t2 spent
its 700-token budget thinking and gave no answer, where the warm arm
answered. Warm against a full re-prefill with the
same batch breaks, the thinking and answer text were identical (193/193 and
209/209 characters). Against the cold arm, t3 differs from the first
character: the batch layout moves the numerics (`CMake` against `cmake`).
Both mutants were run first, and both fail:
- **The state not loaded**: llama.cpp refuses the cut, and the lane
  re-prefills from 0 (39.8 s; answers right). The memory catches it.
- **An older checkpoint's state under a newer one's count**: 20 and 492
  tokens of state missing. The answers still came out right, but the
  thinking left the reference at character 49 of 193 and 100 of 369. This
  test sees a wrong state; the answers alone would not.

**The acceptance task with and without them** (`measured-here`, 0.5.12,
the coder shq8 on the A770, the production flags). This is a single-turn
prompt, so the only difference between the arms is where the prefill
batches break:

| arm | T=0 | 30 runs at 0.7 | mean |
|---|---|---|---|
| checkpoints on (the unit) | 9 | 27 at 10/10, 2 at 9, 1 at 5 | 9.77 |
| `--llama-checkpoints 0` | 10 | 27 at 10/10, 3 at 9 | 9.90 |

The same count of perfect runs; the arms differ by the one 5/10 run. The
T=0 cell is one case flipping with the batch layout.

## Two lanes (`--served-model-name A,B --lane-ctx CA,CB`) — known-broken, refused at the start

> **Do not read this section as a recommendation.** Named lanes turn on
> llama.cpp's unified KV pool, and on this series that pool produces **wrong
> output**: the *same* garbage for every prompt (measured on the CPU backend).
> The defect is patch 0119's slot collision and is older than this series, so
> every build back to before 1.9.3 shows it. `--lane-ctx` is therefore
> **refused at the start** — a start with it exits with the reason, it is not a
> supported configuration. The known-issue entry is `CHANGELOG.md` (1.9.4) and
> `README.md` ("Known limits"); one lane (`--n-ctx`) or equal lanes
> (`--parallel N`) are unaffected. Everything from here to the next heading is
> the record of what was **measured before the defect was found** — the
> throughput and KL rows below are those runs' numbers, not a description of
> what a start of this build serves.

One process and one copy of the weights serve lanes of different context:
`--served-model-name qwen3.8-agent,qwen3.8-subagent --lane-ctx 131072,32768`
pairs each name with its context, by index; the lane count is the number of
names (`--parallel`, if given, must agree; `--n-ctx` is refused alongside).
A context is a multiple of 256, at most the model's trained context, at most
4 lanes. One name without `--lane-ctx` is the server as before.

- **Routing**: the request's `model` picks the lane (DESIGN §4.2, amended
  2026-10-07). An empty name, or the GGUF's canonical id, goes to the first
  lane; any other name gets a 404 (`model_not_found`). The name is resolved
  before the prompt is counted, so the §3.8 400 quotes that lane's context.
  Each lane has its own slot pool: a busy lane waits `--queue-timeout` or
  answers 503 for itself, and never takes another lane. `/v1/models` lists
  one entry per name at its `n_ctx`; `/props` answers to every name with
  `enforces_model_field: true`; `/health` and the 503 carry each lane's
  free count.
- **The pool**: the lanes share one KV pool of the sum of their contexts
  (llama.cpp's `kv_unified`, as its server's `--kv-unified`; `code`:
  `llama-context.cpp:293-294`, `llama-kv-cache.cpp:84`), so a lane's caps
  are what keep it in its share: a prompt, the generation and an MTP verify
  stay below the lane's context. The MTP draft context takes the same
  layout, else a sequence's stream there would be the pool divided by the
  lanes, under the agent lane's context. Recurrent state and checkpoints
  stay per lane. Equal lanes (`--parallel N` alone) keep a stream each.
- **A window per lane** (`contrib/llama.cpp` 0026): in one stream, `n_kv`
  followed the highest used cell of the pool (`llama-kv-cache.cpp:1260-1270`),
  so a lane's attention ran over the other lane's cells too, masked. With
  the agent lane 29k deep the subagent read `n = 33,741` for its 4,508
  cells and decoded 30.3 t/s against 38.4 (`measured-here`). arcint now sets
  a cell window per lane (`llama_memory_seq_windows`) on the target and the
  MTP draft context: lane i finds its cells in its own range and attends
  over that range only. The subagent's 300-token answer decodes 32.0-32.1
  t/s whether the agent lane holds 20k, 64k or 118k tokens; KL equals one
  lane's (`docs/campaigns/lanes-agent-subagent.md` (on the `qfndev` branch)). Flash-Next's indexed
  memory refuses windows and keeps the whole-pool views, with a warning at
  load. The expert cache's counters are the model's: with more than one lane
  its per-request line is labelled process-wide.
- **Both lanes busy** (since 0.7.2, with `--llama-mtp`): a step combiner
  takes each lane's step. The first lane to arrive leads, waits up to 20 ms
  for the other lanes still decoding, then drafts for all of them in one MTP
  draft loop and verifies all of them in one target `llama_decode`, as
  llama.cpp's server batches its slots. Accept and rollback stay per lane;
  a failed shared decode is retried lane by lane. A lane that misses the
  wait (its client stalls the stream) is not waited for again until it
  posts. Such a step mixes
  sequences in one ubatch: `contrib/llama.cpp` 0029 gives each sequence's
  rows attention over its own window, and 0028 runs the 9-64 query rows of
  a shared verify in blocks of 8 on 0016's kernel. Measured (`measured-here`,
  the dense agent, MTP 5, B60): 21.6 + 21.7 t/s with both lanes busy against
  15.9 + 15.8 taking turns (+37 %); a lane alone 31.7-31.8 t/s as before;
  the mixed path's KL equals one sequence's (0.004099); the capital, the
  needle and the acceptance task as on one lane
  (`docs/campaigns/lanes-agent-subagent.md` (on the `qfndev` branch)). Without MTP the lanes still
  take turns, one lane per `llama_decode`.

## Access control and metrics (`--api-key`, `--metrics`, TLS)

Three additive serving options, all off by default.

`--metrics` registers `GET /metrics` (Prometheus text format) and records the
counters behind it: requests by route and status, prompt/completion/cache-hit
tokens, prefill and decode seconds, speculated and accepted drafts, the
sampling decisions taken over a logits row with the rows pulled to the host
for them and the ones the card's argmax answered without a copy, queue
depth and slots busy/total per lane, and the model-loaded gauge. The values
are the ones arcint already logs; nothing new is measured in the step loop.
Without the flag the route does not exist. A request may set
`arcint: {timings: true}` (Chat Completions and Responses) for the
per-response timing object in llama-server's names — `prompt_n`/`prompt_ms`,
`predicted_n`/`predicted_ms`, `cache_n`, `draft_n`, `draft_accepted`; an
absent flag keeps the response byte-identical.

`--api-key KEY` (or `--api-key-file PATH`, read once at boot with exactly one
trailing newline stripped) makes every route but `/health` require
`Authorization: Bearer <key>`; the presented key is hashed and the sha256
digests are compared in constant time. The check runs in cpp-httplib's
pre-routing handler, before the request body is read, so an unknown path is a
401 too (no route probing) and an unauthenticated POST is refused unread. A
refused request is a 401 with the OpenAI error envelope, code
`invalid_api_key`, and a `WWW-Authenticate: Bearer` header; the CORS preflight
(an OPTIONS with `Access-Control-Request-Method`) is answered without the
key, and the key is never logged and never appears on `/props`. `/props` and
`/metrics` are behind the key too, so a proxy or unit manager that reads
`/props` has to send the key once one is configured.

A key file that yields an empty key (empty, or a single newline), a key with a
control character (below 0x20, or DEL), or one that starts or ends with a space
is a boot error, not a silently unauthenticated server; a key with a percent
sign starts with a warning (cpp-httplib URL-decodes header values, so a `%xx`
escape can never be presented verbatim), and a group- or world-readable key
file warns and names its mode. The server keeps only the key's sha256 digest
in its long-lived state. `--api-key` is visible to local users in `ps`/
`/proc/<pid>/cmdline` and is meant for tests; deployments use
`--api-key-file`. `/health` stays open for GET and HEAD probes only and reveals
the served model id, an intended trade-off.

Because the 401 is written without draining an unread request body, a client
that has already pushed more bytes than the socket buffer holds may see the
connection reset instead of the 401. That is standard behaviour for a server
that refuses before reading (nginx's `lingering_close` addresses the same
class); a client that sent only headers, or awaited `Expect: 100-continue`,
reads the 401 normally.

`--tls-cert`/`--tls-key` serve HTTPS through httplib's OpenSSL server, but
only in a build configured with `-DARCINT_TLS=ON`; the default build refuses
the flags and does not find or link OpenSSL, so the package's Depends stay
free of libssl. TLS is an extra arm, not the recipe's default. In an ON build
a certificate or key OpenSSL cannot load is a boot error naming the flags
(httplib frees its SSL_CTX, and the reason comes from OpenSSL's error queue),
not a late "could not bind". The device-free gate builds with the option OFF,
so the bad-certificate refusal and the HTTPS handshake are checked on the ON
arm (an OpenSSL-enabled configure; the recipe's extra arm), not by the stub
gate.

## Open on this engine

Conversation state kept across a restart (P6; in process it is the context
checkpoints above) and GPU prefill from the pinned bank (P5) are open.

Open observation: on the B60, xe logged GPU page faults with compute-engine
resets in windows where `test-backend-ops` ran (2026-10-03); a run of every
`MUL_MAT`/`MUL_MAT_ID` case set reproduced none, and every result in those
windows was correct. Not attributed.
