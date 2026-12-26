# `kq_tune` — Parameter Search for OpenCL K-Quant Kernels

Autotuning drivers for `arcint`'s OpenCL K-quant GEMM/MoE tile parameters on Intel Arc cards. Each driver writes and resumes from a single JSON results file, clearing inherited `GGML_OPENCL_KQ_*` variables and rejecting runs where the host ignored requested settings or targeted the wrong device.

## Environment

- `ARCINT_TUNE_LLAMA_BIN`: path to the patched `llama.cpp` `build/bin` (`test-backend-ops`, `llama-bench`).
- `ARCINT_TUNE_MODEL`: GGUF scored by end-to-end drivers (place on fast/cached storage).
- `ARCINT_TUNE_PLATFORM`: ggml-opencl platform index (default `0`).

## Drivers & Analysis

| Script | Scope | Fitness |
|---|---|---|
| `kqtune.py exhaustive\|ga <type\|all> out.json` | 2D GEMM knobs (`TM`, `WG`, `AT`, `KSYNC`, int8) | Weighted `test-backend-ops` us/run |
| `kqga_e2e.py ga\|random\|eval out.json` | Per-type (`Q4_K`, `Q5_K`, `Q6_K`) 2D GEMM knobs | `llama-bench` `pp512` (dense 27B) |
| `fagqa.py` | GQA decode attention knobs | `test-backend-ops` / decode timing |
| `kqga_a770.py` | Legacy Xe-HPG MoE/plain tile driver | `llama-bench` `pp512` |
| `ga_analysis.py`, `e2e_analysis.py` | Post-run ranking and convergence analysis | — |

GA drivers support `--seed`, `--budget`, `--pop`, and `--noseed` (default seeds the shipping baseline), use tournament-3 selection with role-block crossover, and re-measure a reference genome every 8 evaluations to normalize thermal/clock drift. Validate any winning genome interleaved against the baseline and under the KL gate before changing defaults.
