# Models & Services

Which model runs on which backend, at what configuration, and which companion services
build against the same patched `ggml` tree. Measured numbers live in
[`docs/benchmarks.md`](benchmarks.md).

## Admission tiers (`src/core/admission.cpp`)

- **`optimized for`:** Qwen3.8-27B (`qwen35` / `qwen35_loop`), Qwen3.8-Flash-Next
  (`qwen4exp`, 125B-A6B / 512 experts with a host-RAM expert cache), Inkling 2 Mini
  (`inkling2_loop`, 26.4B-A3.4B).
- **`verified`:** Qwen3.6-27B-A3B (`qwen35moe`), Dory 1.0-4B (`dory`), Llama 2 7B
  (`llama`), Qwen2.5-VL-7B (`qwen2vl`), Qwen3-TTS-1.7B (`qwen3tts`, with `--tts`).
- **`runs`:** any other architecture `libllama` loads that passes the spill guard — including
  Qwen4-35B-A3B (`qwen4exp`), Muse Glimmer 1.5 (`muse-glimmer`, `to=self` reasoning + ATEM
  XML tool calls), Dory 2.0 (`dory2`, self-speculative loop decoding + rect-GDN), Neutrino-2
  (`FV51` + EAGLE-3 v2 NF4 draft head), GPT-OSS 20B (`gpt-oss`, Harmony dialect), Mistral
  Small 3.2 / Cydonia 24B, Gemma 4 E4B, Granite 4.2 8B. A `runs` model logs a downgrade
  count at start, disables token mode / `--tool-grammar`, and returns 400 on chat routes if
  the file has no chat template.

## Primary SYCL models (promoted and verified on B60 / B70)

| Model | Card | Configuration | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`, UD-Q4_K_M) | B70 + host RAM | `332k` ctx, `q8_0` KV, `ub=2048`, shared `Q8_0` n-gram table | `0` downgrades, `0` CPU placements; DFlash2 `dflash2-ref-q4km` `K=3` is the production unit |
| **Inkling 2 Mini** (`inkling2_loop`, IQ4_NL) | B60 / B70 | `262,144` ctx, `q8_0:q4_0` KV, `--llama-swa-window`, DSpark | beats OpenCL across all 5 B60 cells; requires full GPU offload |

## SYCL in progress

**Qwen3.8-Flash-Next** (`125B-A6B`, 512 experts, top-10, IQ3_S) is the next SYCL milestone:
host-RAM MoE expert-cache USM registry + async DMA hooks (Wave A), and the Xe2 ESIMD INT8
DPAS routed `IQ3_S` GEMM for `MUL_MAT_ID` (`0782`, Wave B — `32/32` `test-backend-ops
MUL_MAT_ID type_a=iq3_s` PASS on B70, `3.98×` at `n=16` and `2.50×` at `n=512` on the exact
Flash-Next routed shapes). It is served on OpenCL today: `262,144` ctx, `q8_0` KV, expert
cache + CPU misses, MTP 3.

## Runner-up and companion models (served on OpenCL today)

| Service | Model | Card | Configuration |
|---|---|---|---|
| Agent | Qwen3.8-27B (Q4_K_M) | B60 | `245,760` ctx, `q8_0:q4_0` KV, MTP 5 |
| Muse Glimmer | Muse Glimmer 1.5 30B | B60 / B70 | `128k` (B60) to `1M` (B70) ctx, `q8_0` KV, `--llama-swa-window`, DFlash2 |
| Dory 2.0 | Dory 2.0-4B (`dory2`) | B60 (on demand) | self-speculative loop decoding (`rs_replay` GDP rollback) |
| Neutrino-2 | Neutrino-2 FV51 + EAGLE-3 v2 | B60 (on demand) | compressed Inkling-2-Mini + NF4 draft head ([`docs/neutrino2-howto.md`](neutrino2-howto.md)) |
| Writer | Cydonia 24B v4.3 (Q4_K_M) | B60 (on demand) | `98,304` ctx, `q8_0` KV |
| GPT-OSS | GPT-OSS 20B | B60 | Harmony dialect, `GGML_OPENCL_FA_DPAS_64` |
| Small / dense | Mistral Small 3.2, Gemma 4 E4B, Granite 4.2 8B | B60 | `runs` tier |
| Images | Z-Image Turbo / Qwen-Image / FLUX.2 klein + ESRGAN 4x | B60 (on demand) | `arcint-sd-server`, 1024x1024 ([`docs/imggen.md`](imggen.md), [`docs/imggen-service.md`](imggen-service.md)) |
| Vision / TTS / STT | Qwen2.5-VL-7B / Qwen3-TTS-1.7B / Whisper large-v3-turbo | B60 (on demand) | `--mmproj`, `--tts`, `arcint-whisper` ([`docs/speech-service.md`](speech-service.md)) |
| Embeddings | any embedding GGUF | B60 | `POST /v1/embeddings`, `--embedding` ([`docs/embedding-service.md`](embedding-service.md)) |

## Known limits per model

- **Named lanes (`--lane-ctx`) are refused at start:** llama.cpp unified KV suffers a
  slot-collision defect (patch `0119`); use single-lane `--n-ctx` or equal `--parallel N`.
- **Inkling 2 Mini requires full GPU offload:** partial `-ngl` faults on the depth-mix state
  store.
- **Intel compute runtime 26.35:** holds ~341 MiB more VRAM than `26.27`; for Inkling 2 Mini
  + DSpark on a 24 GiB B60, use `--n-ctx 260608` or runtime `26.27`.
- **Inkling 2 DSpark NVFP4 drafters:** the Unsloth `dspark-Inkling-2-Mini-Q8_0` drafter
  stores Markov/joint weights in NVFP4; convert with `tools/inkling2_dspark_to_gguf.py`
  (F32 Markov weights) for fast lookup.
- **Qwen4exp metadata:** requires `attention.recurrent_layers` and
  `full_attention_interval` in GGUF metadata.
- **Raw `llama.cpp` tools (`llama-bench`, `llama-server`):** split layers across all visible
  cards by default; pin one card with `ONEAPI_DEVICE_SELECTOR=level_zero:0` /
  `ZE_AFFINITY_MASK=0` (SYCL) or `GGML_OPENCL_DEVICE=0` (OpenCL). `-sm row` is unsupported on
  OpenCL.
- **ABI size:** `GGML_MAX_SRC=20` / `GGML_MAX_OP_PARAMS=80` grows `ggml_tensor` by 64 bytes;
  rebuild any external tools/RPC binaries against the patched tree.

## Out of scope

Web UI/dashboard, training and quantization tooling, Windows.
