# `stable-diffusion.cpp` on `arcint`'s `ggml`

Recipe and patches for building `stable-diffusion.cpp` (`sd-server` / `sd-cli`, packaged as `arcint-imggen`) in upstream-ggml mode against `arcint`'s patched `llama.cpp` tree (`74e7f44`), so DiTs and text encoders run on the same Intel OpenCL XMX kernels.

## Build

```bash
contrib/sdcpp/build-sdcpp.sh <sdcpp-src> <llama-tree> <build-dir> [--server]
```

- `<sdcpp-src>`: `stable-diffusion.cpp` at commit `f0aac52` (git checkouts are exported cleanly via `git archive`; tarballs are patched in place).
- `<llama-tree>`: `llama.cpp` at `74e7f44` with `contrib/llama.cpp/patches` applied.
- `--server`: also builds `sd-server` (`SD_VULKAN=OFF`, OpenCL only). Post-build checks verify Intel XMX/DPAS/RoPE/Q8_0 kernel symbols, `GGML_MAX_NAME=160`, and the `/props` build string.

`sd.cpp` compiles `ggml` with `GGML_MAX_NAME=160` (different `ggml_tensor` layout from `arcint`'s 64), so `arcint-sd-server` is always a separate binary and process.

## Patches

- **`upstream-rope-apply.patch`** (`src/model/common/rope.hpp`): enables fused `ggml_rope_apply` in `SD_USE_UPSTREAM_GGML` mode (backed by `0000-07-gdn-and-fusions.patch`'s OpenCL kernel when `supports_op` accepts it).
- **`server-health-props.patch`** (`examples/server/`): adds `GET /health` (`{"status":"ok"}`) and `GET /props` (loaded models, backend/device, flash-attn/direct-conv modes, defaults, and build string). OpenAI `/v1/models` and `/v1/images/*` routes are unchanged.

## Why Units Pin `--conv-direct auto,vae=on`

Upstream `--conv-direct auto` disables direct conv on OpenCL, falling back to `im2col + mul_mat`. On the B60, OpenCL direct `kernel_conv_2d` decodes a 1024² VAE in **6.33 s vs 15.41 s** (13.4 vs 17.2 GiB VRAM peak, identical output). The units therefore pin `--conv-direct auto,vae=on`.
