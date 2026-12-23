# Image Generation on Intel Arc (`arcint-imggen`)

`arcint-imggen` packages `stable-diffusion.cpp`'s `sd-server` and `sd-cli` (as `arcint-sd-server` / `arcint-sd-cli`), compiled against `arcint`'s patched `llama.cpp`/`ggml` OpenCL backend (`contrib/sdcpp/README.md`).

Because `sd.cpp` builds `ggml` with `GGML_MAX_NAME=160` while `arcint` uses `64`, image generation runs as a separate binary and process, sharing the B60 card on demand via `systemd` `Conflicts=`.

## Supported Models (Arc Pro B60, 24 GB)

| Model | DiT / Encoder / VAE | Default | Notes |
|---|---|---|---|
| **Z-Image Turbo** (6B DiT) | Q8_0 DiT + Qwen3-4B-Instruct-2507 Q8_0 + FLUX `ae.safetensors` | 1024², 8 steps | ~2.14 s/step, 6.12 s VAE (~23.4 s total); 42.6 dB vs CPU reference |
| **Qwen-Image** (20B MMDiT) | Q4_K_M DiT + Qwen2.5-VL-7B Q4_K_M + Wan VAE | 1024², 20 steps | Lettering / German text; uses OpenCL 3D conv (`0000-05`) |
| **FLUX.2 klein 4B** | Q8_0 DiT + Qwen3-4B Q8_0 + klein VAE | 1024², 4 steps | Generation & `/v1/images/edits` |
| **RealESRGAN 4x** | `RealESRGAN_x4plus.safetensors` | 4x upscale | `POST /sdcpp/v1/upscale` (uses OpenCL leaky ReLU, `0000-05`); 512² -> 2048² in 27.9 s |

## Key OpenCL Settings

- **Direct VAE conv:** units pin `--conv-direct auto,vae=on` (`6.33 s` vs `15.41 s` im2col on 1024² VAE, saving ~3.8 GiB peak VRAM).
- **Fused RoPE & Q8_0 XMX:** `contrib/sdcpp/upstream-rope-apply.patch` enables fused OpenCL `ggml_rope_apply`; Q8_0 weights run on Intel XMX DPAS (`0000-02`).
- **Build & packaging:** `contrib/sdcpp/build-sdcpp.sh` and `contrib/packaging/arcint-imggen/build-deb.sh`.
- **Service units & HTTP contract:** [docs/imggen-service.md](imggen-service.md).
