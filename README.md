<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/arcint-dark.svg">
    <img src="docs/logo/arcint-light.svg" alt="arcint logo: an arc over a small neural network" width="440">
  </picture>
</p>

# arcint

An OpenAI-compatible inference server for **Intel Arc Pro B70 (32 GB)** and **B60 (24 GB)**
(Battlemage / Xe2) under the Linux `xe` driver. GGUF models run through `libllama`
(llama.cpp pinned at `74e7f44` with a 509-patch series in
[contrib/llama.cpp/patches](contrib/llama.cpp/patches)) on **ggml's SYCL backend** — ESIMD
Xe2 INT8 DPAS GEMMs, quantized-KV DPAS flash attention, fused GatedDeltaNet / Inkling-2
kernels, Fusionator-guided laminar graph fusions, oneDNN + oneMKL — AOT-compiled for
`bmg-g21` / `bmg-g31`. The OpenCL backend stays in-tree for the runner-up models still
moving over.

## 1. How-To

**Device-free stub build + unit tests** (any Linux, no card):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure -L unit
./build/arcint --stub --port 8090 -v
```

**SYCL AOT serving build** — Intel oneAPI Base Toolkit (`icx`/`icpx`, oneDNN, oneMKL,
`ocloc`), static binary (`-DBUILD_SHARED_LIBS=OFF`), AOT target `bmg-g21` (B60) or
`bmg-g31` (B70):

```bash
source /opt/intel/oneapi/setvars.sh
contrib/llama.cpp/apply-series.sh <llama.cpp>
cmake -S . -B build-sycl -G Ninja \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
      -DARCINT_LLAMA=ON -DARCINT_BACKEND=sycl -DARCINT_LLAMA_DIR=<llama.cpp> \
      -DARCINT_SYCL_AOT_TARGETS=bmg-g31 \
      -DARCINT_GIT_SHA=$(git rev-parse --short=12 HEAD)
cmake --build build-sycl -j4 --target arcint
```

Serving units pin the card with `ONEAPI_DEVICE_SELECTOR=level_zero:<idx>`,
`ZE_AFFINITY_MASK=<idx>`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`,
`SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`.

**Serve Qwen4-35B-A3B + DFlash2 on B70** (`119.9 t/s` decode, `332k` ctx):

```bash
arcint --engine llama --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --device B70 \
    --served-model-name qwen4-35b-a3b --host 0.0.0.0 --port 8092 \
    --n-ctx 332032 --prefill-ubatch 2048 --llama-kv q8_0 --queue-timeout 30 \
    --llama-dflash-gguf dflash2-ref-q4km.gguf --llama-dflash 3
```

**Serve Inkling 2 Mini + DFlash2 on B60** (`65.4 t/s` decode, `262k` SWA ctx):

```bash
arcint --engine llama --gguf Inkling-2-Mini-IQ4_NL.gguf --device B60 \
    --served-model-name inkling2-mini --host 0.0.0.0 --port 8090 \
    --n-ctx 262144 --llama-kv q8_0:q4_0 --llama-swa-window --prefill-ubatch 1024 \
    --llama-dflash-gguf Inkling-2-Mini-DFlash2-Q4_K_M.gguf --llama-dflash 7
```

Production unit templates live in [contrib/systemd](contrib/systemd). Build recipes for the
OpenCL fallback backend, packaging and containers are in
[DEVELOPMENT.md](DEVELOPMENT.md) and [docs/docker.md](docs/docker.md).

## 2. Qwen4-35B-A3B vs. Competition

`arcint` SYCL AOT, Fusionator tracing off, `0` downgrades, `0` CPU placements, `0` `xe`
kernel faults (`measured-here`). Public rows are dated citations; the model, quant, hardware
and prompt/generation lengths each row actually measured are named.

| Engine / card | Model, quant | prefill t/s | decode t/s | Context | Evidence |
|---|---|---:|---:|---|---|
| **arcint SYCL, Arc Pro B70** | Qwen4-35B-A3B UD-Q4_K_M, `q8_0` KV | **3,630.1** (pp4k) | **92.4** (tg_d0) | `332k` | `measured-here` |
| **arcint SYCL + DFlash2 K=3, B70** | same | — | **119.9** | `332k` | `measured-here` |
| **arcint SYCL, Arc Pro B60** | Qwen4-35B-A3B UD-Q4_K_M, `q8_0:q4_0` KV | **2,457.7** (pp4k) | **69.2** (tg_d0) | `16k` | `measured-here` |
| stock `llama.cpp` SYCL, B70 | Qwen4-35B-A3B UD-Q4_K_XL, `-ot …=CPU`, `-fa 1` | — | `64.5` (tg128) | — | [#33940](https://github.com/ggml-org/llama.cpp/issues/33940), 2026-12-06 |
| stock `llama.cpp` SYCL, B60 | Qwen4-35B-A3B, experts requantized to Q2_0 (speed test) | — | `60.57` (tg300) | — | [#33717](https://github.com/ggml-org/llama.cpp/pull/33717), 2026-12-04 |
| stock `llama.cpp` Vulkan, B70 | Qwen4-35B-A3B Q4_K_M, `-lzm on` | `1614.08` (pp512) | `72.58` (tg128) | `d=0` | [#35083](https://github.com/ggml-org/llama.cpp/pull/35083), 2026-12-18 |
| vLLM XPU, 4× Arc Pro B60 | `Qwen4-35B-A3B-FP8`, BF16 KV, `16:8192:1` | — | `5,115 tok/s` (4-card aggregate) | — | [vllm#77278](https://github.com/vllm-project/vllm/pull/77278), 2026-12-23 |
| vLLM XPU, 4× Arc Pro B60 | same, `1024/256 c=1` | — | `62.0 tok/s` (single card's share of TP=4) | — | same PR |

The `arcint` cells are `pp4k` / `tg_d0` (a 4,096-token prompt and a fresh-context decode);
the `llama-bench` rows are `pp512` / `tg128`; the vLLM rows are `vllm bench serve` batch
throughput across four cards, not single-request decode. Full matrices — B60/B70 SYCL vs
OpenCL cells, stock SYCL/Vulkan rows on every model, the OpenCL runner-up numbers, container
overhead and the card baseline — are in **[docs/benchmarks.md](docs/benchmarks.md)**.

## 3. Correctness Regime

- **`T=0` greedy parity:** every speculative and fusion arm is compared byte-for-byte at
  `T=0` against the baseline arm (e.g. `4/4` short pairs byte-identical, `sha256` named).
- **`WALK_CHECK` / `FEAT_DEV_CHECK`:** on-device reductions and feature reads are compared
  against the host rule at tolerance 0 — `0` mismatches required.
- **Device-free CPU twin tests:** every kernel has a CPU reference twin (`test-backend-ops`,
  `test-dflash2-conv`, `test-sycl-mmid-iq3s`, `test-sycl-fusions`) with `max_err = 0` where
  the arm is bit-exact.
- **VRAM spill guard:** device memory (weights + KV + compute + expert cache + drafter +
  other clients + 422 MiB margin) is summed against the `xe` driver's VRAM limit (24,480 MiB
  B60 / 32,656 MiB B70) at load; an over-budget start is refused with the largest fitting
  `--n-ctx`. `--llama-allow-spill <GiB>` permits bounded host spill while keeping a 2 GiB
  host `MemAvailable` floor.
- **`xe2-isa-lint --max-spill 0`:** the compiled zebin is audited for zero register spills
  on both AOT targets (`bmg-g21`, `bmg-g31`); a laminar fusion additionally requires zero
  SLM and zero barriers.
- **`0` `xe` kernel faults** on every card window; `0` unaccepted `DOWNGRADE` keys at load.
- **Answer-level bar:** mean KL against the reference at most `0.03` nats worse than the
  baseline arm, argmax agreement at most one point lower, right facts and needle.
- **Binary settlement:** a lever ships default-OFF unless a card A/B proves it; after one
  regime-matched A/B it is settled default-ON or deleted — no parked switches. Every lever
  measurement logs its execution count (`fires > 0`); `fires == 0` invalidates the
  measurement.
- **Mandatory speculative-decoding SOP** per served model: DFlash2 first, then native
  MTP/drafter (Inkling DSpark, Qwen MTP), plain last — each with `T=0` parity, `0`
  downgrades, `0` check mismatches and a spill-guard fit at production `--n-ctx`.
- **No silent truncation:** prompts exceeding context return HTTP 400
  (`context_length_exceeded`) with exact counts.

## 4. Top-Tier Supported Models

| Model | Card | Backend | Configuration |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`, UD-Q4_K_M) | B70 + host RAM | **SYCL** | `332k` ctx, `q8_0` KV, `ub=2048`, DFlash2 `K=3` |
| **Inkling 2 Mini** (IQ4_NL) | B60 / B70 | **SYCL** | `262,144` ctx, `q8_0:q4_0` KV, `--llama-swa-window`, DFlash2 `K=7` (`65.4 t/s` B60) |
| **Qwen3.8-Flash-Next** (IQ3_S) | B70 + host RAM | **SYCL** | `262,144` ctx, expert cache + `bank_stream_ring` + CPU misses, MTP 3 (`45.1 t/s` B70) |
| **Neutrino-2 FV51** (FV51) | B60 / B70 | **SYCL** | `32,768` ctx, `q8_0:q4_0` KV, EAGLE-3 v2 NF4 (`30.1` plain / `45.8 t/s` EAGLE-3 B70) |

The full runner-up and companion-service inventory — Qwen3.8-27B, Muse Glimmer 1.5,
Dory 2.0, Neutrino-2 FV51, Qwen3.6-27B-A3B, Cydonia 24B, GPT-OSS 20B, Gemma 4, Granite,
images, vision, TTS, STT, embeddings, and the per-model limits — is in
**[docs/models.md](docs/models.md)**.

## 5. Settings & Setup (`llm.txt`)

**[llm.txt](llm.txt)** — the machine-readable summary: admission tiers, HTTP surface, every
CLI flag, the DFlash2 / DSpark / MTP speculative-decoding SOP, the laminar environment
switches (`ARCINT_DFLASH_*`, `GGML_SYCL_*`), the spill guard, repository layout and build
recipes. Every switch, its class and its evidence: **[docs/switches.md](docs/switches.md)**.

## 6. For Developers: Fusionator (`docs/fusionator.md`)

**[docs/fusionator.md](docs/fusionator.md)** — the trace-to-fusion workflow: how
`GGML_SYCL_FUSIONATOR_TRACE` works, the trace-to-fusion loop (`fusionator` + `unitrace` +
`xe2-isa-lint`), the 27-entry SYCL fusion catalogue invariant (`GGML_SYCL_FUSION_COUNT`,
`compute_one` order, `test_ftrace_sycl_sites`), and the checklist for landing and settling a
new laminar fusion.

Further reading: [DESIGN.md](DESIGN.md) (architecture & gates),
[docs/campaigns/movetosycl.md](docs/campaigns/movetosycl.md) (SYCL migration log & measured
gates), [docs/llama-engine.md](docs/llama-engine.md) (engine mechanisms),
[docs/concepts.md](docs/concepts.md) (kernel catalogue), [CHANGELOG.md](CHANGELOG.md).
