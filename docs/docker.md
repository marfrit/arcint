# Container Image

`docker/Dockerfile.arcint` builds a single pull-and-run container image (`arcint`) on Fedora
43 with Intel's userspace OpenCL stack (`ocl-icd`, `intel-compute-runtime`) and `arcint`
built against `llama.cpp` at the pinned commit (`74e7f44`) with `contrib/llama.cpp/patches`
applied. The host provides the Linux `xe` kernel driver and `/dev/dri`; models are mounted
read-only at runtime.

The image builds the **OpenCL** backend (`-DARCINT_BACKEND=opencl`, the default) — the
fallback / runner-up path. The primary SYCL backend needs the oneAPI Base Toolkit and
`ocloc` AOT compilation on the build host; build it natively (`DEVELOPMENT.md`,
`llm.txt`).

## Building

```bash
docker build -t arcint:local -f docker/Dockerfile.arcint .
```

Or dispatch `.github/workflows/build-toolbox.yml` to build and publish to GHCR under the
repository owner's namespace (note: first-time GHCR packages default to private). The
Dockerfile verifies that its `LLAMA_COMMIT` and `LLAMA_TARBALL_SHA256` match
`contrib/packaging/arcint/build-deb.sh`.

## Running

```bash
docker run --rm -it \
  --device /dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined \
  -v "$MODELS:/models:ro" \
  -v arcint-cl-cache:/var/cache/arcint-opencl \
  -e GGML_OPENCL_KERNEL_CACHE_DIR=/var/cache/arcint-opencl \
  -p 8080:8080 \
  arcint:local \
  --engine llama --gguf /models/<model>.gguf \
  --device GPU.0 --host 0.0.0.0 --port 8080
```

See `docker/docker-compose.example.yaml` for compose profiles.

- **Persistent kernel cache:** mount `GGML_OPENCL_KERNEL_CACHE_DIR` on a volume; a cold
  OpenCL cache compiles all kernels (~90 s on a B70 vs ~14 s warm).
- **Single-card selection:** pass a specific render node or `--device B60|B70|GPU.N` /
  `ZE_AFFINITY_MASK`. On multi-GPU hosts without `--device`, `arcint` refuses to start. Raw
  `llama-bench`/`llama-server` in the image split across visible GPUs unless
  `GGML_OPENCL_DEVICE=0` is set.
- **Spill guard:** reads card VRAM from the `xe` driver via `/dev/dri` and refuses
  over-budget starts unless `--llama-allow-spill <GiB>` is given (keeping >= 2 GiB host
  `MemAvailable`).
- **Host-RAM MoEs (Flash-Next):** ensure the host's TTM limit
  (`/sys/module/ttm/parameters/pages_limit`) accommodates the pinned USM expert bank and
  mount GGUFs on fast local storage.

### Example: Inkling 2 Mini on a 24 GB Card

```bash
--engine llama --gguf /models/Inkling-2-Mini-IQ4_NL.gguf --served-model-name inkling2-mini \
  --device GPU.0 --n-ctx 262144 --llama-kv q8_0 --llama-swa-window --prefill-ubatch 1024
```

Optional extra prefill switches: `-e GGML_OPENCL_KQ_MM_ID_I8=1 -e GGML_OPENCL_KQ_MM_ID_I8_WIDE=1 -e GGML_OPENCL_CPY_TRANSPOSE=1` (`FA_PORT`, `FA_PORT_SPLIT`, `DEPTH_MIX`, and `--llama-swa-window` default on for Inkling 2 Mini).

## Native `.deb` vs Container

| | Native `.deb` (Debian trixie) | Container image (Fedora 43) |
|---|---|---|
| CPU ISA | `-march=native` (`GGML_NATIVE=ON`) | Portable `x86-64-v3` (AVX2/FMA/F16C, no AVX-512; asserted via `objdump`) |
| Compute runtime | Intel release `.deb`s (`26.27.39122.11`, IGC `2.38.2`) | Fedora `intel-compute-runtime` (`26.18.38308.4`, IGC `2.34.4`) |
| Relative speed (B70 Inkling, `measured-here`) | Baseline | ~0.5–2% slower decode, ~1–1.5% slower prefill |

## CI Coverage

CI runs the device-free unit suite (`ctest -L unit`), tarball/patch/symbol/ISA assertions,
and an in-container `--stub` + `/props` smoke check. GPU acceptance cells require a card
host (`tests/acceptance/`).
