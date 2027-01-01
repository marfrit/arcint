<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/arcint-dark.svg">
    <img src="docs/logo/arcint-light.svg" alt="arcint logo: an arc over a small neural network" width="440">
  </picture>
</p>

# arcint

An OpenAI-compatible inference server for **Intel Arc Pro B70 (32 GB)** and **B60 (24 GB)** (Battlemage / Xe2) under the `xe` kernel driver.

arcint runs GGUF models through `libllama` (llama.cpp pinned at `74e7f44`) with a maintained Intel kernel patch series ([contrib/llama.cpp/patches](contrib/llama.cpp/patches)). **arcint is moving its primary Battlemage backend to SYCL** (oneAPI / Level Zero, ESIMD Xe2 INT8 DPAS GEMMs, quantized-KV DPAS flash attention, fused GatedDeltaNet / Inkling-2 kernels, Fusionator-guided laminar graph fusions, oneDNN + oneMKL, AOT-compiled for `bmg-g21` / `bmg-g31`), while keeping the OpenCL backend in-tree for runner-up models still transitioning (host-RAM expert-cached Flash-Next, Dory 2.0, Neutrino-2 FV51, and companion OpenCL builds). Around `libllama`, arcint owns the HTTP surface, chat templates and dialects, tool calls and reasoning splits, sampling, loop guard, speculative decoding (MTP, DFlash2, DSpark, EAGLE-3 v2), and context checkpoints.

Companion services built against the same patched `ggml` tree:
- **Images (`arcint-imggen`):** [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server` — Z-Image Turbo, Qwen-Image, FLUX.2 klein (generation & editing), and ESRGAN 4x upscaling ([contrib/sdcpp](contrib/sdcpp), [docs/imggen.md](docs/imggen.md), [docs/imggen-service.md](docs/imggen-service.md)).
- **Vision & Speech:** multimodal `image_url` input (`--mmproj`) and German TTS with server-enrolled voices (`--tts`, Qwen3-TTS) in `arcint` via `libmtmd`; German/multilingual STT via [whisper.cpp](https://github.com/ggml-org/whisper.cpp) in `arcint-stt` ([contrib/whisper](contrib/whisper), [docs/speech-service.md](docs/speech-service.md)).
- **Embeddings:** `POST /v1/embeddings` and `POST /embeddings` via `--embedding`, `--pooling`, and `--embd-normalize` ([docs/embedding-service.md](docs/embedding-service.md)).

Further reading: [DESIGN.md](DESIGN.md) (architecture & gates), [docs/campaigns/movetosycl.md](docs/campaigns/movetosycl.md) (SYCL migration log & measured gates), [llm.txt](llm.txt) (machine summary), [docs/llama-engine.md](docs/llama-engine.md) (engine mechanisms), [docs/concepts.md](docs/concepts.md) (kernel/engine catalogue), [docs/switches.md](docs/switches.md) (environment switches), [docs/neutrino2-howto.md](docs/neutrino2-howto.md) (Neutrino-2 FV51 conversion & serving recipe), [CHANGELOG.md](CHANGELOG.md). For the overarching glass-box stack mission (`arcint` / `feyntalk` / `harcint` + `interruptus`), see `harcint/MISSION.md`.

## Models & Admission Tiers

arcint admits models in three tiers (`src/core/admission.cpp`):

- **`optimized for`:** Qwen3.8-27B (`qwen35` / `qwen35_loop`), Qwen3.8-Flash-Next (`qwen4exp`, 125B-A6B / 512 experts with host-RAM expert cache), Inkling 2 Mini (`inkling2_loop`, 26.4B-A3.4B).
- **`verified`:** Qwen3.6-27B-A3B (`qwen35moe`), Dory 1.0-4B (`dory`), Llama 2 7B (`llama`), Qwen2.5-VL-7B (`qwen2vl`), Qwen3-TTS-1.7B (`qwen3tts`, with `--tts`).
- **`runs`:** any other architecture `libllama` loads that passes the spill guard — including Qwen4-35B-A3B (`qwen4exp`), Muse Glimmer 1.5 (`muse-glimmer`, `to=self` reasoning + ATEM XML tool calls), Dory 2.0 (`dory2`, self-speculative loop decoding + rect-GDN), Neutrino-2 (`FV51` + EAGLE-3 v2 NF4 draft head), GPT-OSS 20B (`gpt-oss`, Harmony dialect), Mistral Small 3.2 / Cydonia 24B, Gemma 4 E4B, and Granite 4.2 8B. `runs` models log a downgrade count at start, disable token mode / `--tool-grammar`, and return 400 on chat routes if the file has no chat template.

**SYCL migration status & supported runner-ups:**
- **SYCL primary (promoted & verified on B60 / B70):** **Qwen4-35B-A3B** (UD-Q4_K_M, `0` downgrades, `0` CPU placements, `332k` ctx on B70) and **Inkling 2 Mini** (IQ4_NL + SWA + `q8_0:q4_0` KV + DSpark, beats OpenCL across all 5 B60 cells).
- **Supported runner-ups (next for SYCL / served on OpenCL today):** **Qwen3.8-Flash-Next** (next SYCL milestone — host-RAM expert cache), **Qwen3.8-27B** (dense GDN/MTP 5), **Muse Glimmer 1.5 30B** (SYCL `dflash_walk` landed; SWA + DFlash2), **Dory 2.0** (looped rect-GDN + `rs_replay`), **Neutrino-2** (FV51 + EAGLE-3 v2), plus **Qwen3.6-27B-A3B**, **Cydonia 24B / Mistral Small 3.2**, **GPT-OSS 20B**, **Gemma 4 E4B**, and **Granite 4.2 8B**.

| Service | Model | Card | Backend | Typical configuration |
|---|---|---|---|---|
| Qwen4 MoE | Qwen4-35B-A3B (`qwen4exp`) | B70 + host RAM | **SYCL** (primary) | 332k ctx, `q8_0` KV, `ub=2048`, shared `Q8_0` n-gram table |
| Inkling | Inkling 2 Mini (IQ4_NL) | B60 / B70 | **SYCL** (primary) | 262,144 ctx, `q8_0:q4_0` KV, `--llama-swa-window`, DSpark |
| Flash-Next | Qwen3.8-Flash-Next (IQ3_S) | B70 + host RAM | OpenCL (SYCL next) | 262,144 ctx, `q8_0` KV, expert cache + CPU misses, MTP 3 |
| Agent | Qwen3.8-27B (Q4_K_M) | B60 | OpenCL (SYCL runner-up) | 245,760 ctx, `q8_0:q4_0` KV, MTP 5 |
| Muse Glimmer | Muse Glimmer 1.5 30B | B60 / B70 | OpenCL (SYCL runner-up) | 128k (B60) to 1M (B70) ctx, `q8_0` KV, `--llama-swa-window`, DFlash2 |
| Dory 2.0 | Dory 2.0-4B (`dory2`) | B60 (on demand) | OpenCL (SYCL runner-up) | Self-speculative loop decoding (`rs_replay` GDP rollback) |
| Neutrino-2 | Neutrino-2 FV51 + EAGLE-3 v2 | B60 (on demand) | OpenCL (SYCL runner-up) | Compressed Inkling-2-Mini + NF4 draft head ([docs/neutrino2-howto.md](docs/neutrino2-howto.md)) |
| Writer | Cydonia 24B v4.3 (Q4_K_M) | B60 (on demand) | OpenCL | 98,304 ctx, `q8_0` KV |
| Images | Z-Image Turbo / Qwen-Image / FLUX.2 klein + ESRGAN 4x | B60 (on demand) | OpenCL | `arcint-sd-server`, 1024x1024 |
| Vision / TTS / STT | Qwen2.5-VL-7B / Qwen3-TTS-1.7B / Whisper large-v3-turbo | B60 (on demand) | OpenCL | `--mmproj`, `--tts`, `arcint-whisper` |

## Measured Speed (Arc Pro B60 / B70)

Native Debian trixie builds, Intel compute runtime `26.27.39122.11` (IGC `2.38.2`), `xe` driver. Container images (Fedora 43 runtime `26.18`, `x86-64-v3`) decode 0.5–2% slower ([docs/docker.md](docs/docker.md)).

**SYCL AOT (`movetosycl`, `493` patches, `bmg-g21` / `bmg-g31`, untraced served benchmarks):**

| Model & Card | Configuration | pp693 t/s | pp4k t/s | pp32k t/s | tg_d0 t/s | tg32k t/s |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B (B70)** | `332k` ctx, `q8_0` KV, `ub=2048` | **2,485.1** | **3,630.1** | **3,040.6** | **92.4** | **76.7** |
| **Qwen4-35B-A3B (B60)** | `16k` ctx, `q8_0:q4_0` KV, `ub=2048` | **1,663.0** | **2,457.7** | — | **69.2** | — |
| **Inkling 2 Mini + DSpark (B70)** | `262k` SWA, `q8_0:q4_0` KV, `ub=1024` | **1,819.5** | **2,065.6** | **1,625.0** | **51.1** | **54.3** |
| **Inkling 2 Mini + DSpark (B60)** | `262k` SWA, `q8_0:q4_0` KV, `ub=1024` | **1,232.4** | **1,373.2** | **1,072.7** | **39.4** | **40.2** |

- On **B70 Qwen4-35B-A3B**, SYCL reaches `~2.2–2.4×` the OpenCL prefill rate (`~1,540–1,630` / `~1,255 t/s` at `4k` / `32k`) and `+26.7%` decode (`92.4` vs `72.9 t/s` without MTP), with `0` downgrades and `0` CPU placements.
- On **B60 Inkling 2 Mini + DSpark**, SYCL beats OpenCL 1.9.8 across all 5 benchmark cells (up to `+20.0%` on `tg32k`).

**OpenCL reference (`measured-here` — Llama 2 7B Q4_0, `tools/llama_scoreboard.py`, B60, f16 KV, MTP off):**

| Engine | Flash attention | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| **arcint OpenCL series (`llama-bench`)** | on | **4413.44 ± 7.98** | **81.86 ± 0.14** |
| **arcint OpenCL (served)** | on | **3986.35 ± 3.09** | **80.72 ± 0.01** |
| stock SYCL fp16 | on / off | 933.23 / 1891.17 | 84.32 / 79.98 |
| stock Vulkan (Mesa 25.0.7) | on / off | 726.81 / 729.87 | 68.06 / 65.25 |

**OpenCL runner-ups (`measured-here`):**
- **Qwen3.8-Flash-Next (B70, 262k ctx, IQ3_S + expert cache):** decode `53.8 / 34.9 / 24.6 / 15.9 t/s` at `4k / 65k / 131k / 261k` tokens; needle found at 104k.
- **Qwen3.6-35B-A3B Q4_K_M (B60, f16 KV, MTP off):** `2331.9 / 84.9 t/s` (`pp512 / tg128`) vs stock SYCL `1334.1 / 83.4 t/s`.
- **Qwen3.8-27B Q4_K_M (B60, f16 KV, MTP off):** `843.7 / 19.9 t/s` vs stock SYCL `613.9 / 20.8 t/s` (served with MTP 5: ~`48 t/s` decode, `707 / 500 t/s` prefill at `55k / 138k`).

## Building

Requires C++20 and CMake >= 3.20; no network at build time (`third_party/` bundles `cpp-httplib`, `nlohmann/json`, and `minja`).

**Device-free stub build + unit tests:**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure -L unit
./build/arcint --stub --port 8090 -v
```

**SYCL AOT serving build (primary Battlemage backend)** — llama.cpp at commit `74e7f44` with `contrib/llama.cpp/patches` applied, Intel oneAPI Base Toolkit (`icx`/`icpx`, oneDNN, oneMKL, `ocloc`):

```bash
source /opt/intel/oneapi/setvars.sh
contrib/llama.cpp/apply-series.sh <llama.cpp>
cmake -S . -B build-sycl -G Ninja \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
      -DCMAKE_BUILD_TYPE=Release \
      -DARCINT_LLAMA=ON -DARCINT_BACKEND=sycl -DARCINT_LLAMA_DIR=<llama.cpp> \
      -DARCINT_SYCL_AOT_TARGETS=bmg-g21 \
      -DARCINT_GIT_SHA=$(git rev-parse --short=12 HEAD)
cmake --build build-sycl -j4 --target arcint
```

Use `-DARCINT_SYCL_AOT_TARGETS=bmg-g31` for Arc Pro B70 (or omit for JIT). Runtime serving units pin the card with `ONEAPI_DEVICE_SELECTOR=level_zero:<idx>`, `ZE_AFFINITY_MASK=<idx>`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, and `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1`.

**OpenCL serving build (fallback / runner-up models)** — OpenCL headers + ICD loader:

```bash
contrib/llama.cpp/apply-series.sh <llama.cpp>
cmake -S . -B build-ll -DARCINT_LLAMA=ON -DARCINT_BACKEND=opencl \
      -DARCINT_LLAMA_DIR=<llama.cpp> -DCMAKE_BUILD_TYPE=Release \
      -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF \
      -DARCINT_GIT_SHA=$(git rev-parse --short=12 HEAD)
cmake --build build-ll -j"$(nproc)"
```

- Pass `-DARCINT_TLS=ON` to link OpenSSL and enable `--tls-cert`/`--tls-key` (omitted by default).
- Pass `-DARCINT_WERROR=ON` for warning-clean builds; see [DEVELOPMENT.md](DEVELOPMENT.md) for the test ladder.
- **GPU runtime (Debian trixie):** install Intel's release `.deb` packages from [intel/compute-runtime](https://github.com/intel/compute-runtime/releases) (with matching IGC, gmmlib, and Level Zero loader) plus `ocl-icd` under the `xe` driver.
- **Packaging & containers:** Debian recipes live in [contrib/packaging](contrib/packaging) (`arcint`, `arcint-imggen`, `arcint-stt`); container image docs in [docs/docker.md](docs/docker.md).

## Running

```bash
arcint --engine llama --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --device B70 \
    --host 0.0.0.0 --port 8092 --served-model-name qwen4-35b-a3b \
    --n-ctx 332032 --prefill-ubatch 2048 --llama-kv q8_0 --queue-timeout 30
```

Production unit templates live in [contrib/systemd](contrib/systemd). Key behaviors and flags:

- **Device selection (`--device`):** accepts `GPU.N`, a device-name substring (`B60`, `B70`), or `CPU`. On multi-GPU hosts, arcint loads on one card (never auto-splits unless `--llama-layer-split` is given) and refuses an ambiguous start without `--device` or `ZE_AFFINITY_MASK`.
- **Spill guard:** at load, arcint sums device memory (weights + KV + compute + expert cache + drafter + other clients + 422 MiB margin) against the `xe` driver's VRAM limit (24,480 MiB B60 / 32,656 MiB B70) and refuses starts that exceed it, reporting the largest fitting `--n-ctx`. `--llama-allow-spill <GiB>` permits bounded host spill while preserving a 2 GiB host `MemAvailable` floor.
- **No silent truncation:** prompts exceeding context return HTTP 400 (`context_length_exceeded`) with exact counts.
- **Sliding-window KV (`--llama-swa-window`):** sizes sliding-window layers to `n_swa + n_ubatch` instead of full context (default on for Inkling 2 Mini, opt-in for other SWA models such as Muse Glimmer 1.5; `--no-llama-swa-window` disables). Context checkpoints carry SWA state for prefix reuse.
- **Speculative decoding:** built-in MTP head (`--llama-mtp N`), DFlash2 (`--llama-dflash-gguf FILE --llama-dflash N`), or Inkling DSpark (`--llama-dflash-gguf FILE --llama-dflash-shortlist K`). See [docs/llama-engine.md](docs/llama-engine.md).
- **Loop guard (`--loop-guard off|detect|nudge|slap|door|ladder|ladder-nodoor`, off by default):** monitors reasoning lines (200-line window, 0.8 near-duplicate threshold via char 3-gram Jaccard) and escalates `detect -> door (mask multi-newline + EOG tokens) -> nudge -> slap (force think closer) -> abort (finish_reason: loop)`. Overridable per request via `loop_guard`.
- **Templates & reasoning:** `--chat-template-file PATH` overrides the GGUF template (no silent fallback). `--chat-template-kwarg KEY=VALUE` (repeatable) sets unit defaults (`enable_thinking`, `preserve_thinking`, `reasoning_effort`, `force_nonempty_content`, or arbitrary template kwargs). Out-of-set `reasoning_effort` maps to the nearest supported level with a warning.
- **Tool calls:** `--tool-grammar` (or request `tool_grammar`) enforces GBNF tool schemas on supported tiers; `--tool-call-cut item|text` (default `item`) controls cut call blocks.
- **Strict request fields:** unsupported fields that would silently alter output (`min_tokens`, `cache_salt`, `prompt_logprobs`, `logit_bias`, `grammar`, `json_schema`, `best_of != 1`, `use_beam_search`, `bad_words`, `allowed_token_ids`, `truncate_prompt_tokens != -1`, `n_predict: 0`, `include_stop_str_in_output: true`, `skip_special_tokens: false`, `chat_format`) return HTTP 400. Unsupported diagnostic/sampler extras (`response_format != text`, `logprobs`, `mirostat`, `dry_multiplier`, etc.) warn once per process. See `kRequestFieldRefusals` in `src/core/chat.cpp`.
- **Auth, observability & utility routes:** `--api-key-file PATH` requires `Authorization: Bearer` on all routes except `GET/HEAD /health` and CORS preflights (stores only SHA-256). Every response carries `X-Request-Id` (`rid=<id>` in logs). `--metrics` enables Prometheus `GET /metrics`; `--slots` enables content-free `GET /slots`; `POST /tokenize` and `POST /detokenize` match llama-server. Responses continuations (`previous_response_id`) splice stored token IDs directly to preserve prefix cache.

## Known Limits

- **Named lanes (`--lane-ctx`) are refused at start:** llama.cpp unified KV suffers from a slot-collision defect (patch `0119`); use single-lane `--n-ctx` or equal `--parallel N` instead.
- **Inkling 2 Mini requires full GPU offload:** partial `-ngl` faults on the depth-mix state store.
- **Intel compute runtime 26.35:** holds ~341 MiB more VRAM than `26.27`; for Inkling 2 Mini + DSpark on a 24 GiB B60, use `--n-ctx 260608` or runtime `26.27`.
- **Inkling 2 DSpark NVFP4 drafters:** the Unsloth `dspark-Inkling-2-Mini-Q8_0` drafter stores Markov/joint weights in NVFP4; convert with `tools/inkling2_dspark_to_gguf.py` (F32 Markov weights) for fast lookup.
- **Raw llama.cpp tools (`llama-bench`, `llama-server`):** split layers across all visible cards by default; pin one card with `ONEAPI_DEVICE_SELECTOR=level_zero:0` / `ZE_AFFINITY_MASK=0` (SYCL) or `GGML_OPENCL_DEVICE=0` (OpenCL). `-sm row` is unsupported on OpenCL.
- **ABI size:** `GGML_MAX_SRC=20` / `GGML_MAX_OP_PARAMS=80` grows `ggml_tensor` by 64 bytes; rebuild any external tools/RPC binaries against the patched tree.
- **Qwen4exp metadata:** requires `attention.recurrent_layers` and `full_attention_interval` in GGUF metadata.
- **Debug environment switches:** `GGML_OPENCL_FA_PORT_PROBE`, `GGML_OPENCL_FA_PORT_RED`, `GGML_OPENCL_CPY_TRANSPOSE_RED`, `GGML_OPENCL_DEPTH_MIX_OPTS`, and `GGML_OPENCL_FA_BIAS_GQA_FAIL` are test/fault-injection switches — never set on serving units.

## Scope & Alternatives

- **In scope:** Intel Arc Pro B70/B60 on Linux (`xe` driver), single-card or `--llama-layer-split` two-card serving, OpenAI-compatible JSON/SSE APIs, companion `arcint-imggen` and `arcint-stt` packages.
- **Out of scope:** web UI/dashboard, training/quantization tooling, Windows.
- **Why not stock llama.cpp SYCL / OpenCL / Vulkan / vLLM?** Upstream llama.cpp OpenCL targets Adreno (~10x slower on Arc), and stock llama.cpp SYCL lacks Xe2 INT8 DPAS routed MoE, quantized-KV DPAS flash attention, fused GDN/Inkling-2 kernels, and laminar graph fusions. arcint's maintained SYCL series now leads both stock SYCL and arcint's own OpenCL series on Battlemage (up to ~2.4x prefill and +26.7% decode on B70 Qwen4-35B-A3B, and sweeping B60 Inkling 2 Mini 5/5), while OpenCL stays in-tree until the remaining runner-ups (starting with host-RAM expert-cached Flash-Next) finish moving over. Vulkan trails both on B60 (11–13x slower on Inkling prefill). Intel's `llm-scaler-vllm` targets vLLM/EXL3 workflows rather than GGUF + host-RAM expert caching.
