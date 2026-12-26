<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/arcint-dark.svg">
    <img src="docs/logo/arcint-light.svg" alt="arcint logo: an arc over a small neural network" width="440">
  </picture>
</p>

# arcint

An OpenAI-compatible inference server for **Intel Arc Pro B70 (32 GB)** and **B60 (24 GB)** (Battlemage / Xe2) under the `xe` kernel driver.

arcint runs GGUF models through `libllama` (llama.cpp pinned at `74e7f44`) on ggml's OpenCL backend with a maintained Intel kernel patch series ([contrib/llama.cpp/patches](contrib/llama.cpp/patches)): K-quant, i-quant, NVFP4, and MXFP4 XMX DPAS GEMMs, GatedDeltaNet, decode/prompt flash attention, quantized KV, and a host-RAM expert cache for MoEs larger than VRAM. Around it, arcint owns the HTTP surface, chat templates and dialects, tool calls and reasoning splits, sampling, loop guard, speculative decoding (MTP, DFlash2, DSpark), and context checkpoints.

Companion services built against the same patched `ggml` tree:
- **Images (`arcint-imggen`):** [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server` — Z-Image Turbo, Qwen-Image, FLUX.2 klein (generation & editing), and ESRGAN 4x upscaling ([contrib/sdcpp](contrib/sdcpp), [docs/imggen.md](docs/imggen.md), [docs/imggen-service.md](docs/imggen-service.md)).
- **Vision & Speech:** multimodal `image_url` input (`--mmproj`) and German TTS with server-enrolled voices (`--tts`, Qwen3-TTS) in `arcint` via `libmtmd`; German/multilingual STT via [whisper.cpp](https://github.com/ggml-org/whisper.cpp) in `arcint-stt` ([contrib/whisper](contrib/whisper), [docs/speech-service.md](docs/speech-service.md)).
- **Embeddings:** `POST /v1/embeddings` and `POST /embeddings` via `--embedding`, `--pooling`, and `--embd-normalize` ([docs/embedding-service.md](docs/embedding-service.md)).

Further reading: [DESIGN.md](DESIGN.md) (architecture & gates), [llm.txt](llm.txt) (machine summary), [docs/llama-engine.md](docs/llama-engine.md) (engine mechanisms), [docs/concepts.md](docs/concepts.md) (kernel/engine catalogue), [docs/switches.md](docs/switches.md) (environment switches), [docs/neutrino2-howto.md](docs/neutrino2-howto.md) (Neutrino-2 FV51 conversion & serving recipe), [CHANGELOG.md](CHANGELOG.md). For the overarching glass-box stack mission (`arcint` / `feyntalk` / `harcint` + `interruptus`), see `harcint/MISSION.md`.

## Models & Admission Tiers

arcint admits models in three tiers (`src/core/admission.cpp`):

- **`optimized for`:** Qwen3.8-27B (`qwen35` / `qwen35_loop`), Qwen3.8-Flash-Next (`qwen4exp`, 125B-A6B / 512 experts with host-RAM expert cache), Inkling 2 Mini (`inkling2_loop`, 26.4B-A3.4B).
- **`verified`:** Qwen3.6-27B-A3B (`qwen35moe`), Dory 1.0-4B (`dory`), Llama 2 7B (`llama`), Qwen2.5-VL-7B (`qwen2vl`), Qwen3-TTS-1.7B (`qwen3tts`, with `--tts`).
- **`runs`:** any other architecture `libllama` loads that passes the spill guard — including Qwen4-35B-A3B (`qwen4exp`), Muse Glimmer 1.5 (`muse-glimmer`, `to=self` reasoning + ATEM XML tool calls), GPT-OSS 20B (`gpt-oss`, Harmony dialect), Mistral Small 3.2 / Cydonia 24B, Gemma 4 E4B, and Granite 4.2 8B. `runs` models log a downgrade count at start, disable token mode / `--tool-grammar`, and return 400 on chat routes if the file has no chat template.

| Service | Model | Card | Typical configuration |
|---|---|---|---|
| Flash-Next | Qwen3.8-Flash-Next (IQ3_S) | B70 + host RAM | 262,144 ctx, `q8_0` KV, expert cache + CPU misses, MTP 3 |
| Qwen4 MoE | Qwen4-35B-A3B (`qwen4exp`) | B70 + host RAM | 332k–524k ctx, `q8_0` KV, shared `Q8_0` n-gram table |
| Agent | Qwen3.8-27B (Q4_K_M) | B60 | 245,760 ctx, `q8_0:q4_0` KV, MTP 5 |
| Inkling | Inkling 2 Mini (IQ4_NL) | B60 / B70 | 262,144 ctx, `q8_0` KV, `--llama-swa-window`, opt-in DSpark |
| Muse Glimmer | Muse Glimmer 1.5 30B | B60 / B70 | 128k (B60) to 1M (B70) ctx, `q8_0` KV, `--llama-swa-window`, DFlash2 |
| Writer | Cydonia 24B v4.3 (Q4_K_M) | B60 (on demand) | 98,304 ctx, `q8_0` KV |
| Images | Z-Image Turbo / Qwen-Image / FLUX.2 klein + ESRGAN 4x | B60 (on demand) | `arcint-sd-server`, 1024x1024 |
| Vision / TTS / STT | Qwen2.5-VL-7B / Qwen3-TTS-1.7B / Whisper large-v3-turbo | B60 (on demand) | `--mmproj`, `--tts`, `arcint-whisper` |

## Measured Speed (Arc Pro B60 / B70)

Native Debian trixie builds, Intel compute runtime `26.27.39122.11` (IGC `2.38.2`), `xe` driver. Container images (Fedora 43 runtime `26.18`, `x86-64-v3`) decode 0.5–2% slower ([docs/docker.md](docs/docker.md)).

**Llama 2 7B Q4_0 (`tools/llama_scoreboard.py`, B60, f16 KV, MTP off):**

| Engine | Flash attention | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| **arcint OpenCL series (`llama-bench`)** | on | **4413.44 ± 7.98** | **81.86 ± 0.14** |
| **arcint (served)** | on | **3986.35 ± 3.09** | **80.72 ± 0.01** |
| stock SYCL fp16 | on / off | 933.23 / 1891.17 | 84.32 / 79.98 |
| stock Vulkan (Mesa 25.0.7) | on / off | 726.81 / 729.87 | 68.06 / 65.25 |

**Served models (`measured-here`):**
- **Qwen3.8-Flash-Next (B70, 262k ctx, IQ3_S + expert cache):** decode `53.8 / 34.9 / 24.6 / 15.9 t/s` at `4k / 65k / 131k / 261k` tokens; needle found at 104k.
- **Qwen3.6-35B-A3B Q4_K_M (B60, f16 KV, MTP off):** `2331.9 / 84.9 t/s` (`pp512 / tg128`) vs stock SYCL `1334.1 / 83.4 t/s`.
- **Qwen3.8-27B Q4_K_M (B60, f16 KV, MTP off):** `843.7 / 19.9 t/s` vs stock SYCL `613.9 / 20.8 t/s` (served with MTP 5: ~`48 t/s` decode, `707 / 500 t/s` prefill at `55k / 138k`).
- **Inkling 2 Mini IQ4_NL (B60 / B70, `q8_0` KV):** `llama-bench` `pp512` `429 / 397 / 338` (B60) and `672 / 641 / 561 t/s` (B70) at depth `0 / 4k / 32k`; `tg128` `36.6 / 33.7 / 29.9` (B60) and `45.3 / 41.6 / 39.0 t/s` (B70) — 11–13x prefill and 3–4x decode over stock Vulkan. Default-on OpenCL paths (`FA_PORT`, `DEPTH_MIX`, `--llama-swa-window`) push B60 `pp4096` to `1,171 t/s` and fit 262k cells on one B60; opt-in DSpark adds +22–28% decode.

## Building

Requires C++20 and CMake >= 3.20; no network at build time (`third_party/` bundles `cpp-httplib`, `nlohmann/json`, and `minja`).

**Device-free stub build + unit tests:**

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure -L unit
./build/arcint --stub --port 8090 -v
```

**Serving build** (llama.cpp at commit `74e7f44` with `contrib/llama.cpp/patches` applied, OpenCL headers + ICD loader):

```bash
contrib/llama.cpp/apply-series.sh <llama.cpp>
cmake -S . -B build-ll -DARCINT_LLAMA=ON -DARCINT_LLAMA_DIR=<llama.cpp> \
      -DCMAKE_BUILD_TYPE=Release -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF \
      -DARCINT_GIT_SHA=$(git rev-parse --short=12 HEAD)
cmake --build build-ll -j"$(nproc)"
```

- Pass `-DARCINT_TLS=ON` to link OpenSSL and enable `--tls-cert`/`--tls-key` (omitted by default).
- Pass `-DARCINT_WERROR=ON` for warning-clean builds; see [DEVELOPMENT.md](DEVELOPMENT.md) for the test ladder.
- **GPU runtime (Debian trixie):** install Intel's release `.deb` packages from [intel/compute-runtime](https://github.com/intel/compute-runtime/releases) (with matching IGC and gmmlib) plus `ocl-icd` under the `xe` driver.
- **Packaging & containers:** Debian recipes live in [contrib/packaging](contrib/packaging) (`arcint`, `arcint-imggen`, `arcint-stt`); container image docs in [docs/docker.md](docs/docker.md).

## Running

```bash
arcint --engine llama --gguf Qwen3.8-27B-Q4_K_M.gguf --device B60 \
    --host 0.0.0.0 --port 8087 --served-model-name qwen3.8-agent \
    --n-ctx 245760 --llama-kv q8_0:q4_0 --llama-mtp 5 --queue-timeout 30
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
- **Inkling 2 DSpark NVFP4 drafters:** the Unsloth `dspark-Inkling-2-Mini-Q8_0` drafter stores Markov/joint weights in NVFP4; convert with `tools/inkling2_dspark_to_gguf.py` (F32 Markov weights) for fast OpenCL lookup.
- **Raw llama.cpp tools (`llama-bench`, `llama-server`):** split layers across all visible cards by default; pin one card with `GGML_OPENCL_DEVICE=0`. `-sm row` is unsupported on OpenCL.
- **ABI size:** `GGML_MAX_SRC=20` / `GGML_MAX_OP_PARAMS=80` grows `ggml_tensor` by 64 bytes; rebuild any external tools/RPC binaries against the patched tree.
- **Qwen4exp metadata:** requires `attention.recurrent_layers` and `full_attention_interval` in GGUF metadata.
- **Debug environment switches:** `GGML_OPENCL_FA_PORT_PROBE`, `GGML_OPENCL_FA_PORT_RED`, `GGML_OPENCL_CPY_TRANSPOSE_RED`, `GGML_OPENCL_DEPTH_MIX_OPTS`, and `GGML_OPENCL_FA_BIAS_GQA_FAIL` are test/fault-injection switches — never set on serving units.

## Scope & Alternatives

- **In scope:** Intel Arc Pro B70/B60 on Linux (`xe` driver), single-card or `--llama-layer-split` two-card serving, OpenAI-compatible JSON/SSE APIs, companion `arcint-imggen` and `arcint-stt` packages.
- **Out of scope:** web UI/dashboard, training/quantization tooling, Windows.
- **Why not stock llama.cpp OpenCL / SYCL / Vulkan / vLLM?** Upstream llama.cpp OpenCL targets Adreno (~10x slower on Arc). SYCL works on Battlemage and slightly edges out decode on dense Llama 2 / 27B (~3–4%), while arcint's OpenCL series leads prefill by 30–130% and carries MoE expert-cache and hybrid-model kernels. Vulkan trails both on B60 (11–13x slower on Inkling prefill). Intel's `llm-scaler-vllm` targets vLLM/EXL3 workflows rather than GGUF + host-RAM expert caching.
