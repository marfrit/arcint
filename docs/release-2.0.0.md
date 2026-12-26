# arcint 2.0.0 — release notes

Released **2026-12-26** (`v2.0.0`, merged `development -> main`, `qfndev` retired into annotated tag `qfndev-history` at `d71c7ba1`). Patch series: **437 patches** (`12` folded base + `425` incremental `0097`–`0622`) on pinned `llama.cpp` `74e7f44`.

All numbers below were measured on Intel Arc Pro B60 (24 GB, Xe2, `xe` driver, Intel compute runtime `26.27`) during the 2026-12-26 card window (`1f4c1bd8`).

## What 2.0.0 ships

Three new served architectures on Intel Arc Xe2, opt-in drafter speedups, OpenCL kernel improvements, and a cleaner two-branch repository model (`main` + `development`).

### New served architectures

- **Dory 2.0 4B (`dory2`, patches `0614`, `0615`, `0619`, `0622`):**
  - Rectangular GatedDeltaNet (`S_K=64`, `S_V=32`, `m=3` Householder) in ggml core, CPU, and Intel Xe2 OpenCL, plus `SIN`/`COS` unary ops (`test-backend-ops -b GPUOpenCL -o GATED_DELTA_NET,SIN,COS`: **147/147 pass**).
  - Dynamic loop count (`--llama-dory-loops 1..4`) and `per_loop`/`last_loop` recurrent KV (`--llama-dory-kv`).
  - `ChatDialect::Dory2`: ChatML + think-block/`medium_effort` reasoning + Qwen3-Coder XML & `[TOOL_CALLS]name[ARGS]{...}` tool calling & lazy grammar.
  - Opt-in self-speculative loop decoding (`--llama-dory-loop-draft`, default `0`) with GDP `rs_replay` rollback (`0622`).
  - Hybrid `attention.head_count_kv` GGUF metadata fallback so layer-0 GDP models admit cleanly with `/props.dory` populated.
- **Neutrino-2 FV51 + EAGLE-3 v2 NF4 (`inkling2_loop` + `fv51`, patches `0616`, `0617`, `0620`, `0621`):**
  - Native `NF4_FV51`/`NF5_FV51`/`NF3_FV51` block types and `FV51_ROT`/`FV51_EMBED`/`FV51_TRELLIS_MM`/`FV51_TRELLIS_MM_ID` CPU + OpenCL Xe2 ops.
  - Pure Python + NumPy lossless converters (`tools/convert_neutrino2_to_gguf.py`, `tools/convert_neutrino2_draft_to_gguf.py`), binary spec (`docs/neutrino2-fv51-spec.md`), and step-by-step recipe (`docs/neutrino2-howto.md`).
  - EAGLE-3 v2 NF4 draft head (`eagle3_v2`, `--llama-dflash-gguf`).
- **Nanbeige 4.3 3B (`nanbeige`, patch `0618`):**
  - Looped-transformer architecture port, KV sizing, and serving.
  - `third_party/minja` postfix call-chaining fix (`visible_text(x).startswith(...)`) so the shipped embedded chat template renders thinking blocks out of the box.

### Drafter, OpenCL & ops upgrades

- **Fused 16-lane DFlash2 grouped causal conv (`0613`, `GGML_OPENCL_DFLASH2_CONV=1`, opt-in):** `test-dflash2-conv` **8/8 bit-exact (`max_err=0`, `diff_bits=0`)** on B60.
- **Lossless 4-gram `--llama-copy-lookup` overlay (opt-in):** overlays prompt n-gram matches on top of an inner drafter (DSpark/DFlash2/MTP) with exact greedy parity.
- **Q8_0 2D GEMM (`0220`/`0570`):** `max_rows` raised from 8,192 to 32,768 (for 6656×19968 dense FFNs); `m` named on DOWNGRADE lines.
- **arcwell NVMe→VRAM P2P expert fill (`0605`).**
- **Device-side speculation primitives (opt-in, default off):** `ARCINT_VERIFY_WALK_DEV` (`0606`) and `ARCINT_MASK_DEV` (`0612`).
- **`--check-levers` / `ARCINT_CHECK_LEVERS=1`:** read-only startup report of all tracked levers and their provenance.
- **Branch model:** `qfndev` retired into annotated tag `qfndev-history` (`d71c7ba1`); see `docs/qfndev-retirement.md`.

## B60 Card-Window Verification (`2026-12-26`)

| Suite / Feature | Measured Result on Arc Pro B60 | Downgrades / CPU |
|---|---|---:|
| OpenCL `GATED_DELTA_NET,SIN,COS` | `test-backend-ops`: **147/147 pass** | 0 |
| `GGML_OPENCL_DFLASH2_CONV=1` | `test-dflash2-conv`: **8/8 bit-exact (`max_err=0`)** | 0 |
| Inkling 2 Mini + DSpark `--llama-copy-lookup 6` | Refactor/copy: **76.2 → 87.0 t/s (+14.2%)**, `4.88 tok/verify`, propose `0.29 s → 0.02 s`; Non-copy prose: **42.2 → 44.3 t/s (+5.0%)**, `2.11 tok/verify`; exact greedy parity on both | 0 / 0 |
| Dory 2.0 4B (`Q4_K_M`/`Q6_K`/`Q8_0`/`BF16`) | `Q4_K_M` `k=4` **31.7 t/s** (`k=2` **49.0**, `k=1` **59.5**, 14.7% VRAM); `Q6_K` **28.0 t/s**; `Q8_0` **25.3 t/s**; `BF16` **18.3 t/s**; think-block reasoning + `get_weather` tool call (`58.4 t/s`) | 0 / 0 |
| Dory 2.0 `--llama-dory-loop-draft 3` | `Q8_0 k=4`: **25.3 → 28.2–28.8 t/s (+11–14% code/math, 1.08× overall, 87.6–89.6% accept, 3.49–3.69 tok/verify)**, 3/3 exact greedy parity. `Q4_K_M k=4`: `+2–7%` on code/math/chat (`32.3–33.8 t/s`), `0.98×` overall due to graph realloc per loop switch. | 0 / 0 |
| Neutrino-2 FV51 + EAGLE-3 v2 NF4 | `4,627 MiB` VRAM, **1/1 graph splits**, **12.0 t/s** baseline. EAGLE-3 v2 NF4: propose **5.8 ms/draft** (6% of wall time), **61.8–71.1% accept (`3.34 tok/verify`)**, net `9.1 t/s` because `fv51_trellis.cl` currently decodes per-token without SLM/multi-token `M`-tiling (tracked for 2.0.1). | 0 / 0 |
| Nanbeige 4.3 3B (`Q4_K_M`/`Q8_0`/`BF16`) | `Q4_K_M` **61.5 t/s**, `Q8_0` **49.0 t/s**, `BF16` **26.9 t/s**; real embedded template renders thinking blocks cleanly | 0 / 0 |

Host / CI gates verified on `1f4c1bd8`: `arcint-test` (`ARCINT_LLAMA=ON`) **1556/1556 pass**, `apply-series.sh` **437/437 clean**, `patch_attribution_lint.py` **0 findings**, Python patch & lever-default gates **86/86 pass**.

## Upgrade Notes

- Runtime dependency unchanged since `0.8.0`: `llama.cpp` at `74e7f44` with `contrib/llama.cpp/patches` (437 patches) applied, plus OpenCL ICD loader and Intel compute runtime.
- `qfndev` is retired; any tooling referencing `origin/qfndev` must read tag `qfndev-history` instead (`docs/qfndev-retirement.md`).
- Systemd user unit templates for Dory 2.0 and Neutrino-2 live in `contrib/systemd/arcint-dory2.service` and `contrib/systemd/arcint-neutrino2.service`.
