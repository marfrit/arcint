# Benchmarks

Every number on this page names its evidence class: **`measured-here`** (run on this
project's cards, recorded in `CHANGELOG.md`, `docs/campaigns/movetosycl.md` or
`docs/release-*.md`) or **`public`** (a dated public citation, URL given).

## 1. `arcint` SYCL AOT on Arc Pro B60 / B70 (`measured-here`)

497-patch series, `bmg-g21` (B60) / `bmg-g31` (B70) AOT, Fusionator tracing off, untraced
served benchmark, `0` downgrades, `0` CPU placements, `0` `xe` kernel faults.

| Model & card | Configuration | pp693 t/s | pp4k t/s | pp32k t/s | tg_d0 t/s | tg32k t/s |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B (B70)** | `332k` ctx, `q8_0` KV, `ub=2048` | **2,485.1** | **3,630.1** | **3,040.6** | **92.4** | **76.7** |
| **Qwen4-35B-A3B (B60)** | `16k` ctx, `q8_0:q4_0` KV, `ub=2048` | **1,663.0** | **2,457.7** | — | **69.2** | — |
| **Inkling 2 Mini + DSpark (B70)** | `262k` SWA, `q8_0:q4_0` KV, `ub=1024` | **1,819.5** | **2,065.6** | **1,625.0** | **51.1** | **54.3** |
| **Inkling 2 Mini + DSpark (B60)** | `262k` SWA, `q8_0:q4_0` KV, `ub=1024` | **1,232.4** | **1,373.2** | **1,072.7** | **39.4** | **40.2** |

**Qwen4-35B-A3B + DFlash2 (`dflash2-ref-q4km`, `K=3`, `T=0`) on B70, live production
window (`measured-here`):** **`119.9 t/s`** — `+29.8 %` over the `92.4 t/s` plain base —
`3.00 tok/verify`, `68.8 %` accept, `rows pulled 1/43`, `80` default-ON `dflash2_conv`
fires, `0` mismatches across `221+171+267` checked feature rows, `0` downgrades, `0` `xe`
faults; spill guard `29,424 / 32,656 MiB` (`90.1 %`, `3.2 GiB` headroom, `291 MiB`
draft/head) at full `332,032` context, boot `2.6 s`.

**SYCL vs OpenCL on the same card (`measured-here`):** on B70 Qwen4-35B-A3B, SYCL reaches
`~2.2–2.4×` the OpenCL prefill rate (`~1,540–1,630` / `~1,255 t/s` at `4k` / `32k`) and
`+26.7 %` decode (`92.4` vs `72.9 t/s` without MTP); on B60 Inkling 2 Mini + DSpark it
beats OpenCL 1.9.8 across all 5 benchmark cells (up to `+20.0 %` on `tg32k`).

## 2. Stock `llama.cpp` SYCL on the same cards (`public`)

The upstream numbers a user gets from stock `llama.cpp` on Battlemage, on the same models
and quants, as reported upstream:

| Model | Card | Backend / config | pp512 t/s | tg128 t/s | Source (date) |
|---|---|---|---:|---:|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` | Arc Pro B70 | SYCL, `-ot per_layer_token_embd=CPU`, `-fa 1` | — | `64.5` | [ggml-org/llama.cpp#33940](https://github.com/ggml-org/llama.cpp/issues/33940) (2026-12-06) |
| Qwen4-35B-A3B `Q4_K_M` (ggml-org) | Arc Pro B70 | SYCL, same flags | — | `4.78` | same issue — the BF16 `ple_conv1d` per-slice oneDNN fallback |
| Qwen4-35B-A3B `Q4_K_M` | Arc Pro B70 | SYCL, `GGML_SYCL_ENABLE_DNN=0` | — | `10.40` | same issue |
| Qwen3.6-35B-A3B `GSQ-hybrid` Q2_0 | Arc Pro B60 | SYCL, compute runtime 26.35 | `764` | `66.61` | [ggml-org/llama.cpp#33717](https://github.com/ggml-org/llama.cpp/pull/33717) (2026-12-04) |
| Qwen3.6-35B-A3B `GSQ-hybrid` Q2_0 | Arc Pro B60 | SYCL, runtime 26.44 | `804` | `85.33` | same PR |
| Qwen4-35B-A3B `UD-Q4_K_M` | Arc B390 iGPU (Panther Lake) | SYCL, `GGML_SYCL_XMX_PTL=0` / `1` | `349.7` | `23.76` / `23.72` | same PR |
| Qwen4-35B-A3B `UD-Q4_K_XL` | Arc Pro B70 | Vulkan, `-lzm on` | — | `82.3` | [ggml-org/llama.cpp#35859](https://github.com/ggml-org/llama.cpp/pull/35859) (2026-12-25) |
| Qwen4-35B-A3B `Q4_K_M` | Arc Pro B70 | Vulkan FA, `-lzm on`, `d=0` / `d=32768` | `1614.08` / `1065.91` | `72.58` / `61.47` | [ggml-org/llama.cpp#35083](https://github.com/ggml-org/llama.cpp/pull/35083) (2026-12-18) |
| Qwen4-35B-A3B `Q4_K_M` | Arc Pro B70 | Vulkan FA (branch), `d=0` / `d=32768` | `2070.66` / `1400.88` | `72.73` / `62.02` | same PR |
| Inkling-2-Mini `Q4_K` | Arc Pro B70 | Vulkan FA, `d=0` / `d=8192` | `1094.99` / `934.98` | `45.46` / `42.45` | same PR |
| Qwen4-35B-A3B `BF16` | Intel Data Center GPU Max 1550 (128 GB) | SYCL, `-ngl 99` | `786.64` | `4.59` | [ggml-org/llama.cpp#36101](https://github.com/ggml-org/llama.cpp/issues/36101) (2026-12-28) — PLE/engram tables left host-resident |
| Qwen4-35B-A3B `IQ3_S` | same card | SYCL | — | `42.45` | same issue |
| Qwen4-35B-A3B `Q4_K_M` | same card | SYCL | — | `46.40` | same issue |

The same issue's Q2_0 `MUL_MAT_ID` PR measured Qwen4-35B-A3B with expert matrices
requantized to Q2_0 at `60.57 tg300` on a single Arc Pro B60 under compute runtime 26.35
(`75.99` with `GGML_SYCL_Q2_0_FAST=1`) and `76.70` under 26.44 — a requantized speed-test
file whose text is not usable, so the number is a kernel speed test, not a served model.

## 3. Other engines on the same models (`public`)

No public Qwen4-35B-A3B benchmark was found for vLLM/IPEX-LLM/OpenVINO/Ollama with
per-request latency; the closest public numbers, all labelled with the model they actually
measured:

| Engine | Model | Hardware | Result | Source (date) |
|---|---|---|---|---|
| vLLM XPU (TP=4) | `Qwen/Qwen4-35B-A3B-FP8`, BF16 KV | 4× Arc Pro B60 | `5,115 tok/s` total, mean TTFT `13,869.6 ms` at `16:8192:1` | [vllm#77278](https://github.com/vllm-project/vllm/pull/77278) (2026-12-23) |
| vLLM XPU (TP=4) | same, NVFP4 KV | 4× Arc Pro B60 | `4,242 tok/s`, TTFT `16,677 ms` at `16:8192:1` | same PR |
| vLLM XPU (TP=4) | same, BF16 KV | 4× Arc Pro B70 | `4,460 tok/s`, TTFT `16,483 ms` at `16:8192:1` | same PR |
| vLLM XPU (TP=4) | `Qwen4-35B-A3B-FP8`, BF16 KV | 4× Arc Pro B60 | `62.0 tok/s` at `1024/256 c=1` | same PR |
| OpenVINO GPU (OCL) | `Qwen3.6-35B-A3B` INT4 g64, batch 1 | Xe3 iGPU (Lunar Lake) | `25.6 → 27.6 tok/s` (PR delta) | [openvinotoolkit/openvino#41146](https://github.com/openvinotoolkit/openvino/pull/41146) (2026-12-15) |

**Reading the vLLM rows:** those are `vllm bench serve` batch-throughput figures (16
concurrent 8192-token prompts, TP=4 across four cards), not single-request `tg128`. A
single-card `arcint` `119.9 t/s` decode is a different quantity from a 4-card aggregate;
they are not comparable, and the table says so rather than picking the flattering pair.
vLLM XPU's single-card `1024/256 c=1` cell on Qwen4-35B-A3B-FP8 is `62.0 tok/s` on one
card's share of a TP=4 run.

## 4. `arcint` OpenCL series (`measured-here`)

**Llama 2 7B Q4_0, Arc Pro B60, f16 KV, MTP off** (`tools/llama_scoreboard.py`, the
llama-bench protocol: 512 random tokens prefill, 128 greedy tokens decode):

| Engine | Flash attention | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| **arcint OpenCL series (`llama-bench`)** | on | **4413.44 ± 7.98** | **81.86 ± 0.14** |
| **arcint OpenCL (served)** | on | **3986.35 ± 3.09** | **80.72 ± 0.01** |
| stock SYCL fp16 | on / off | 933.23 / 1891.17 | 84.32 / 79.98 |
| stock SYCL fp32 | on / off | 668.42 / 572.10 | 84.30 / 80.22 |
| stock Vulkan (Mesa 25.0.7) | on / off | 726.81 / 729.87 | 68.06 / 65.25 |

Arc A770 16 GB, same file and protocol:

| Engine | Flash attention | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| **arcint OpenCL series (`llama-bench`)** | on | **2816.12 ± 2.12** | **70.60 ± 0.03** |
| **arcint OpenCL (served)** | on | **2611.39 ± 1.09** | **70.45 ± 0.03** |
| stock SYCL fp16 | on / off | 1457.24 / 1876.79 | 73.66 / 68.72 |
| stock Vulkan | on / off | 1123.84 / 1089.27 | 46.90 / 46.11 |

**OpenCL runner-ups (`measured-here`):**

- **Qwen3.8-Flash-Next (B70, 262k ctx, IQ3_S + expert cache):** decode
  `53.8 / 34.9 / 24.6 / 15.9 t/s` at `4k / 65k / 131k / 261k` tokens; needle found at 104k.
- **Qwen3.6-35B-A3B Q4_K_M (B60, f16 KV, MTP off):** `2331.9 / 84.9 t/s`
  (`pp512 / tg128`) vs stock SYCL `1334.1 / 83.4 t/s`.
- **Qwen3.8-27B Q4_K_M (B60, f16 KV, MTP off):** `843.7 / 19.9 t/s` vs stock SYCL
  `613.9 / 20.8 t/s` (served with MTP 5: ~`48 t/s` decode, `707 / 500 t/s` prefill at
  `55k / 138k`).
- **Dory 2.0-4B (B60, 0 downgrades, 14.7 % VRAM):** `Q4_K_M` `k=4` `31.7 t/s` (`k=2` 49.0,
  `k=1` 59.5), `Q6_K` 28.0, `Q8_0` 25.3, `BF16` 18.3; `--llama-dory-loop-draft 3` on
  `Q8_0 k=4` reaches 28.2–28.8 t/s on code/math (+11–14 %, 87.6–89.6 % accept, 3/3 exact
  greedy parity).
- **Neutrino-2 FV51 + EAGLE-3 v2 (B60, 4,627 MiB VRAM):** default `M=1` decode `19.1 t/s`
  (+22 % over `0623`); opt-in lean INT8 DPAS `29.4 t/s` decode, `49.5 t/s` EAGLE-3 v2
  (`d=4`, `vw=1`), `985.5 pp t/s` 8.7K prefill; opt-in auto-sized MoE INT8 cache
  `34.7–34.8 t/s` decode (3.9× over `0620`), `69.7 t/s` EAGLE-3 v2 (79.5 % accept,
  4.03 tok/verify), `1,108–1,250 pp t/s` 8.4K–8.7K prefill.

## 5. Container overhead (`measured-here`)

Native Debian trixie builds against the container image (`docs/docker.md`):

| | Native `.deb` (Debian trixie) | Container image (Fedora 43) |
|---|---|---|
| CPU ISA | `-march=native` (`GGML_NATIVE=ON`) | portable `x86-64-v3` (AVX2/FMA/F16C, no AVX-512) |
| Compute runtime | Intel release `.deb`s (`26.27.39122.11`, IGC `2.38.2`) | Fedora `intel-compute-runtime` (`26.18.38308.4`, IGC `2.34.4`) |
| Relative speed (B70 Inkling) | baseline | ~0.5–2 % slower decode, ~1–1.5 % slower prefill |

## 6. Card and software baseline

- Arc Pro B70 32 GB (`bmg-g31`, 32,656 MiB `xe` VRAM limit), Arc Pro B60 24 GB
  (`bmg-g21`, 24,480 MiB), Linux `xe` driver.
- Intel compute runtime `26.27.39122.11` (IGC `2.38.2`) for the native builds;
  oneAPI Base Toolkit 2026.1.1 for the SYCL AOT builds.
- Spill guard margin `422 MiB`; host `MemAvailable` floor `2 GiB` under
  `--llama-allow-spill`.

See [`docs/models.md`](models.md) for which model runs on which backend today and
[`docs/campaigns/movetosycl.md`](campaigns/movetosycl.md) for the measured migration gates.
