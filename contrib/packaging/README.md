# Debian Packaging Recipes

Recipes used to build `.deb` packages for `arcint` and its companion services from pinned, SHA-256-verified source tarballs and `contrib/llama.cpp/patches`.

## Packages

| Directory | Outputs | Notes |
|---|---|---|
| `arcint/` | `arcint` | Builds `arcint` against `llama.cpp` at `LLAMA_COMMIT` (`74e7f44`) + `contrib/llama.cpp/patches`; gates unit tests, `ldd`, kernel symbols, and native AVX2 `ggml-cpu` |
| `arcint-imggen/` | `arcint-sd-server`, `arcint-sd-cli` | Builds `stable-diffusion.cpp` (`f0aac52`) against the same patched `ggml` via `contrib/sdcpp/build-sdcpp.sh`; OpenCL-only (`SD_VULKAN=OFF`) |
| `arcint-stt/` | `arcint-whisper` | Builds `whisper.cpp` against the same patched `ggml` via `contrib/whisper/build-whisper.sh` |

Each release updates `arcint/build-deb.sh` (`PKGVER`, `PKGREL`, tarball SHA-256, and `LLAMA_COMMIT`/`LLAMA_TARBALL_SHA256` when the pin moves) alongside `arcint/debian/changelog`. `arcint-imggen` and `arcint-stt` bump independently when their builds change.

## Notes

- **Native `ggml-cpu`:** `build-deb.sh` passes `-DGGML_NATIVE=ON` explicitly (since `SOURCE_DATE_EPOCH` would otherwise force SSE-only `ggml-cpu`) and verifies AVX2 `%ymm` instructions in `ggml_vec_dot_q4_K_q8_K`. Built `.deb`s require at least the build host's CPU ISA.
- **Intel GPU runtime:** Debian trixie ships no Intel compute runtime; install Intel's `intel-compute-runtime`, IGC, and `gmmlib` `.deb`s beside `ocl-icd` on the target host.
