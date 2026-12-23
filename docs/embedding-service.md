# Embeddings Service — Routes, Pooling, and Norm

`arcint` serves `POST /v1/embeddings` (OpenAI format) and `POST /embeddings` (llama.cpp format) when started with `--embedding` (without it, both return 501).

## Starting a Unit

```bash
# GPU unit
arcint --gguf model.gguf --embedding --pooling last --embd-normalize 2

# CPU-only unit (no OpenCL init; refuses GPU-only flags like --llama-mtp / --llama-expert-cache)
arcint --gguf model.gguf --device CPU --embedding --pooling last --n-ctx 8192
```

| Flag | Meaning |
|---|---|
| `--embedding` / `--embeddings` | Enable embedding routes (requires single lane: refuses `--lane-ctx` and `--parallel > 1`) |
| `--pooling none\|mean\|cls\|last` | Context pooling mode (default: GGUF metadata). `/v1/embeddings` refuses `none`. |
| `--embd-normalize N` | Default normalization for pooled vectors: `-1` none, `0` max-abs int16, `1` L1, `2` L2 (default), `>2` Lp. Overridable per request via `embd_normalize`. |

`--pooling` and `--embd-normalize` require `--embedding`.

**Pooled units are vector-only:** `llama_set_embeddings` is configured once at load. With `mean`, `cls`, or `last` pooling, llama.cpp omits the LM head, so `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/audio/speech` return 400. With `--pooling none`, both language routes and `/embeddings` (per-token vectors) remain available.

## Routes & Input Shapes

- **`POST /v1/embeddings`**: returns `{"object": "list", "model": "<served>", "data": [{"object": "embedding", "index": 0, "embedding": [...]}], "usage": {"prompt_tokens": N, "total_tokens": N}}`.
- **`POST /embeddings`**: returns llama.cpp's bare `[{"index", "embedding"}]` array (requests sending `content` instead of `input` also use this format).
- **Accepted `input` shapes:** string; array of strings/ID-lists/mixed-lists/content-objects; single array of token IDs; or object with `content` text parts. Non-text multimodal parts, empty inputs, and out-of-range/int64-overflow token IDs return 400.
- **`encoding_format`:** `float` (default) or `base64` (bit-identical little-endian float32 bytes).

## Micro-Batching, Statelessness & Verification

- Under `--embedding`, `n_ubatch = n_batch` (default `2048`, raised via `--prefill-chunk`).
- For `mean`/`cls` pooling or non-causal encoders (`<arch>.attention.causal = false`), inputs exceeding the micro-batch return **400** (never silently pooling only the last chunk). Causal `last`/`none` models chunk cleanly up to `--n-ctx`.
- Every embedding request clears its lane's KV/prefix/checkpoint state on entry and exit (`src/exec/lane_guard.h`).
- `GET /props` publishes `embedding.{enabled,normalize}`, `n_embd`, and `pooling`; `--stub --embedding` hashes token IDs deterministically for device-free testing.
- Verified on CPU (`Qwen3-Embedding-0.6B` Q8_0, `last` pooling, norm 2): 20/20 inputs at cosine `1.00000000` against `llama-server -np 1 --no-kv-unified` (`tests/test_embeddings_oai.cpp`, `tests/test_lane_guard.cpp`).

## Deliberate Deviations from `llama-server`

1. Type errors on `encoding_format` / `embd_normalize` return 400 (not 500).
2. Response `model` reports the actual served name, never an unverified echo of the request field.
3. Inputs exceeding micro-batch on `mean`/`cls`/non-causal models return 400 rather than silently returning the last chunk's pool.
4. `dimensions` returns 400 unless equal to `n_embd` (Matryoshka truncation is not silently ignored).
5. `--lane-ctx` and `--parallel > 1` are refused at startup. `POST /v1/rerank` is not served.
