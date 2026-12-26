# Neutrino-2 Conversion & Serving How-To

[FermionResearch/Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) is a 26.4B-parameter looped MoE model (based on Thinking Machines Lab's Inkling 2 Mini) compressed to **4.8 GB** using Fermion Research's FV51 trellis + normal-float (`NF3`/`NF4`/`NF5`) quantization. Upstream distributes it in custom packed containers (`FV51MAC1` / `FERMV510`) rather than GGUF, alongside an optional 131 MiB EAGLE-3 v2 draft head ([FermionResearch/Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft), `FEAG3M01`).

`arcint` includes pure-Python lossless repacking tools that convert the `FV51MAC1` base model and `FEAG3M01` draft head into native GGUF files **without dequantizing or re-quantizing** — preserving the ~4.6 GiB footprint and exact numerical weights.

> **Compatibility note:** The resulting GGUF files use `arcint`'s native FV51 tensor types (`NF4_FV51=44`, `NF5_FV51=45`, `NF3_FV51=46`), custom ops (`FV51_ROT`, `FV51_EMBED`, `FV51_TRELLIS_MM`, `FV51_TRELLIS_MM_ID`), and `eagle3_v2` draft architecture (patches `0616`, `0617`, `0620`, `0621`). They must be served with `arcint` (or a `llama.cpp` built with `contrib/llama.cpp/patches` applied); stock upstream `llama.cpp` cannot load them.

---

## Prerequisites

- **Conversion host (CPU only, no GPU required):**
  - Python 3.10+ with `numpy` (`pip install numpy`) — no PyTorch and no `gguf` Python package are needed.
  - Hugging Face CLI (`pip install huggingface_hub`) to download only the required files.
  - ~10 GB free disk space (4.6 GiB source weights + 4.6 GiB output GGUF; the source weights can be removed after conversion).
- **Serving host:**
  - `arcint` built with `-DARCINT_LLAMA=ON` against `llama.cpp` (`74e7f44`) with all patches in `contrib/llama.cpp/patches` applied (see [README.md](../README.md#building)).
  - Intel Arc Pro B60 (24 GB) or B70 (32 GB) with Intel compute runtime + `xe` driver (CPU serving also works).

---

## 1. Download the Source Weights

You only need the Apple-Silicon (`*-mac.weights`) containers plus the tokenizer and chat template. Skipping the `*-server.weights` files saves ~4.6 GB of download.

*(Check the upstream `LICENSE.md` — Neutrino-2 and Neutrino-2-Draft are released under the Fermion Community License 1.1.)*

### Base model (`FermionResearch/Neutrino-2`)

```bash
mkdir -p ./hf/Neutrino-2 ./gguf

huggingface-cli download FermionResearch/Neutrino-2 \
    neutrino-2-mac.weights \
    tokenizer.json \
    chat_template.jinja \
    config.json \
    LICENSE.md \
    NOTICE \
    --local-dir ./hf/Neutrino-2
```

### Optional: EAGLE-3 v2 draft head (`FermionResearch/Neutrino-2-Draft`)

Download `neutrino-2-draft-mac-v4.weights` (the current v4 head; `neutrino-2-draft-mac.weights` is the older v3 head):

```bash
mkdir -p ./hf/Neutrino-2-Draft

huggingface-cli download FermionResearch/Neutrino-2-Draft \
    neutrino-2-draft-mac-v4.weights \
    config.json \
    LICENSE.md \
    NOTICE \
    --local-dir ./hf/Neutrino-2-Draft
```

---

## 2. Optional: Verify the Downloaded Containers

Before converting, you can validate the container headers, rotation matrices, codebook sizes, and tensor structure using the pure-NumPy reference checker:

```bash
python3 tools/neutrino2_ref.py --weights ./hf/Neutrino-2/neutrino-2-mac.weights --self-test
python3 tools/neutrino2_ref.py --weights ./hf/Neutrino-2-Draft/neutrino-2-draft-mac-v4.weights --self-test
```

Both commands should exit `0` with `PASS` lines.

---

## 3. Convert the Base Model (`FV51MAC1` -> GGUF)

```bash
python3 tools/convert_neutrino2_to_gguf.py \
    --model-dir ./hf/Neutrino-2 \
    --out ./gguf/Neutrino-2-FV51.gguf
```

What this does:
- Reads `neutrino-2-mac.weights`, `tokenizer.json`, and `chat_template.jinja` from `--model-dir`.
- Untiles the `TG=32` Metal-tiled `NF4`/`NF5`/`NF3` weights into contiguous `block_nf4_fv51` / `block_nf5_fv51` / `block_nf3_fv51` blocks and untiles the MoE trellis payloads into server-order rows per expert.
- Writes a ~**4.6 GiB** (`~4.9 GB`) GGUF with `general.architecture = inkling2_loop` and `inkling2_loop.fv51 = true` in ~30–60 seconds on CPU.

---

## 4. Optional: Convert the EAGLE-3 v2 Draft Head (`FEAG3M01` -> GGUF)

```bash
python3 tools/convert_neutrino2_draft_to_gguf.py \
    ./hf/Neutrino-2-Draft/neutrino-2-draft-mac-v4.weights \
    -o ./gguf/Neutrino-2-Draft-v4-NF4.gguf \
    --target-gguf ./gguf/Neutrino-2-FV51.gguf
```

Notes:
- `--target-gguf` copies tokenizer metadata directly from the converted base GGUF (alternatively pass `--tokenizer-dir ./hf/Neutrino-2` to read `tokenizer.json` + `chat_template.jinja` directly).
- By default the converter keeps the `d2t` 32,826-token shortlist table from `FEAG3M01`; pass `--full-vocab` only if you want full 200,058-token draft projection.
- Output size is ~**142 MiB** (`general.architecture = eagle3_v2`, `NF4_FV51` weights).

---

## 5. Serve with `arcint`

### Recommended baseline (Arc Pro B60 / B70)

```bash
GGML_OPENCL_FA_PORT=1 \
GGML_OPENCL_FA_PORT_SPLIT=1 \
GGML_OPENCL_DEPTH_MIX=1 \
GGML_OPENCL_CPY_TRANSPOSE=1 \
GGML_OPENCL_LOOP_CONTROL=f32 \
arcint \
    --engine llama \
    --gguf ./gguf/Neutrino-2-FV51.gguf \
    --served-model-name neutrino2 \
    --device B60 \
    --host 127.0.0.1 \
    --port 8093 \
    --n-ctx 32768 \
    --llama-kv q8_0:q4_0 \
    --llama-swa-window \
    --prefill-ubatch 1024
```

- Replace `--device B60` with `B70` (or `GPU.0` / `GPU.1` / `CPU`) for your host.
- First startup compiles the FV51 OpenCL programs (`fv51_rot_embed.cl`, `fv51_trellis.cl`, `mul_mm_fv51.cl`) and caches them in the Intel OpenCL shader cache; subsequent starts load in ~20–30 s.
- On Arc Pro B60, the model occupies **4,627 MiB** of VRAM for weights with **0 OpenCL downgrades**, **0 CPU placements**, and **1/1 graph splits** (~12.0 tok/s decode baseline).
- A ready-to-adapt systemd user unit template is in [contrib/systemd/arcint-neutrino2.service](../contrib/systemd/arcint-neutrino2.service).

### Smoke-test the running server

```bash
curl -sf http://127.0.0.1:8093/health
curl -sf http://127.0.0.1:8093/props | python3 -m json.tool

curl -sf http://127.0.0.1:8093/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "neutrino2",
    "messages": [{"role": "user", "content": "Explain tail-biting trellis quantization in two sentences."}],
    "max_tokens": 256,
    "reasoning_effort": "low"
  }'
```

### Enabling the EAGLE-3 v2 draft head (experimental on OpenCL)

To attach the converted draft head, append:

```bash
    --llama-dflash-gguf ./gguf/Neutrino-2-Draft-v4-NF4.gguf \
    --llama-dflash 4
```

**Current OpenCL performance note:** On Arc Pro B60, EAGLE-3 v2 NF4 drafting itself is fast (`~5.8 ms/draft`, 6% of wall time) with **62–71% acceptance (`~3.34 tok/verify`)** and zero downgrades, but the current `fv51_trellis.cl` kernel decompresses trellis weights per token without multi-token `M`-tiling. As a result, verifying 5 tokens currently costs `~4.1x` a single-token decode (`~9.1 t/s` net vs `12.0 t/s` baseline), and very long prefills (8K–32K+) are still trellis-bound. Keep the draft head off in production until multi-token weight-reusing `fv51_trellis_mm_id` lands.

---

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `expected FV51MAC1 magic` / `FileNotFoundError: neutrino-2-mac.weights` | You downloaded `neutrino-2-server.weights` (`FERMV510`) instead of `neutrino-2-mac.weights` (`FV51MAC1`). Re-run Step 1 to fetch `neutrino-2-mac.weights`. |
| `unknown tensor type 44` / `45` / `46` when loading GGUF | You are running stock upstream `llama.cpp` or an older `arcint` build without patches `0616`–`0621`. Rebuild `arcint` from `development` / `2.0.0+` after running `contrib/llama.cpp/apply-series.sh`. |
| `expected FEAG3M01 magic` in draft converter | Use `neutrino-2-draft-mac-v4.weights` (or `neutrino-2-draft-mac.weights`), not `neutrino-2-draft-server.weights` (`FERMSPC1`). |
| Multi-GPU host refuses start | Pass `--device B60` / `--device B70` / `--device GPU.0` explicitly (or set `ZE_AFFINITY_MASK`). |

---

## Further Reading

- [docs/neutrino2-fv51-spec.md](neutrino2-fv51-spec.md) — full binary specification of `FV51MAC1`, `FERMV510`, `FEAG3M01`, `FERMSPC1`, R51 rotations, and tail-biting trellis decoding.
- [docs/llama-engine.md](llama-engine.md) — OpenCL kernel series, KV quantization, SWA windows, and speculative decoding.
- [contrib/systemd/arcint-neutrino2.service](../contrib/systemd/arcint-neutrino2.service) — systemd user unit template.
