# Image Service — Units, Ports, and Request Contract

Image models run as mutually exclusive on-demand `systemd` user units on the Arc Pro B60 (`Conflicts=` with language and other image units), all powered by `/usr/bin/arcint-sd-server` (`arcint-imggen` package).

## Units

| Unit | Port | Model | Routes |
|---|---:|---|---|
| `arcint-imggen.service` | 8085 | Z-Image Turbo Q8_0 + Qwen3-4B Q8_0 + `ae.safetensors` | `/v1/images/generations` |
| `arcint-imggen-qwen.service` | 8081 | Qwen-Image Q4_K_M + Qwen2.5-VL-7B Q4_K_M + Wan VAE | `/v1/images/generations`, `/sdcpp/v1/upscale` |
| `arcint-imggen-flux.service` | 8082 | FLUX.2 klein 4B Q8_0 + Qwen3-4B Q8_0 + klein VAE | `/v1/images/generations`, `/v1/images/edits`, `/sdcpp/v1/upscale` |

`sd-server` discovers upscalers by scanning `--hires-upscalers-dir`, so units point it at a directory containing only `RealESRGAN_x4plus.safetensors`. Unit files live in `contrib/systemd/arcint-imggen{,-qwen,-flux}.service`.

## HTTP Contract

- **`POST /v1/images/generations`**: JSON `{model?, prompt, n?, size? ("WxH"), response_format: "b64_json", ...}` -> `{"created": ..., "data": [{"b64_json": ...}]}`.
- **`POST /v1/images/edits`** (`arcint-imggen-flux`): `multipart/form-data` with `prompt`, `image[]` (or `image`), optional `mask`, `n`, `size`, `output_format`. Note: `sd-server` passes the first image as both init image (`strength`, default `0.75`) and reference image.
- **Per-request extra args**: append `<sd_cpp_extra_args>{"seed": N, "steps": ..., "cfg_scale": ..., "strength": ...}</sd_cpp_extra_args>` to `prompt`.
- **`POST /sdcpp/v1/upscale`**: JSON `{image: "<base64>", upscaler?: "RealESRGAN_x4plus", repeats?: 1-4, tile_size?, output_format?, output_compression?}` (max output 8192x8192) -> `{upscaler, scale, repeats, width, height, images: [{b64_json}]}`.
- **`GET /health`**: `{"status":"ok"}` once listening (weights load lazily on first request unless `--eager-load` is set).
- **`GET /props`**: loaded model/encoder/VAE paths, backend/device, flash-attention/direct-conv modes, defaults, and build string.
- **`GET /v1/models`**: reports `sd-cpp-local` (mapped to family name by the proxy/front).
- Concurrency: one request at a time per unit; upscales queue behind active generations.
