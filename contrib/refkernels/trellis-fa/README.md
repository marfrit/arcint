# `trellis-fa` — Prefill Attention Reference & Port Verification Harness

Standalone measurement arm and offline verification suite for Inkling 2 Mini's prefill flash-attention kernel (`GGML_OPENCL_FA_PORT`), vendoring `trellis-serve`'s ESIMD `fa::Kern<128>` kernel (`sybil-solutions/trellis-serve@8f8e2fcc`, `xpu/csrc/inkling2_ops.sycl`, MIT — see `THIRD_PARTY.md`) as a correctness and timing oracle alongside offline checks for arcint's OpenCL C port.

Nothing in this directory is linked into `arcint`.

## Files

| File | Purpose |
|---|---|
| `fa_kern.sycl` | Vendored `trellis-serve` ESIMD kernel + `fa_ref::launch` wrapper (MIT) |
| `build-spirv.sh` | Compiles `fa_kern.sycl` via `icpx` -> `sycl-post-link -split-esimd -lower-esimd` -> `llvm-spirv` into `out/fa_kern.precise.spv` (`-fp-model=precise -O2`) and `out/fa_kern.ref.spv` (`-O3 -ffast-math`), then verifies ABI & `VectorComputeFunctionINTEL` decorations |
| `abi-dump.py` | Reads kernel name and argument ABI directly from compiled SPIR-V |
| `fa_ref_host.cpp` | Standalone OpenCL 3.0 host (`clCreateProgramWithIL` / `clCreateProgramWithBinary`) running both SPIR-V arms against a CPU oracle (max abs error, per-row KL, timing, `--dry`) |
| `fa_port_gate.h`, `port_gate_test.cpp`, `port_split_test.cpp` | Pure dispatch-gate and key-split rule tests against exported Inkling graph fixtures in `fixtures/` |
| `port_kernel_model.py`, `port_seam_model.py`, `port_arithmetic_check.py`, `v4scale.c` | Device-free Python/C numerical models of the OpenCL port's key-block loop, split-seam reduction, bias/sink arithmetic, and `q4_0` V scaling |
| `port_abi_check.py`, `isa_phases.py` | Kernel-arg ABI checker and IGC `.asm` phase instruction counter |
| `binding-notes.md`, `opencl-plan.md` | Binding requirements from `GGML_OP_FLASH_ATTN_EXT` and OpenCL C port structure |

## Building & Running

**Compile SPIR-V reference modules** (requires `icpx` / oneAPI on `PATH` or `$ONEAPI_ROOT`; no GPU needed):

```bash
bash build-spirv.sh out
```

`build-spirv.sh` uses the three-step `icpx -fsycl-device-only` -> `sycl-post-link -split-esimd -lower-esimd` -> `llvm-spirv -spirv-allow-unknown-intrinsics=llvm.genx.` pipeline (single-step `-fsycl-device-obj=spirv` skips ESIMD lowering and produces no kernel entry point).

**Build & run the OpenCL host:**

```bash
g++ -std=c++17 -O2 -o fa_ref_host fa_ref_host.cpp -lOpenCL
./fa_ref_host --dry   # offline ABI/shape check; omit --dry on an Intel GPU host
```

**Device-free port checks:**

```bash
python3 port_kernel_model.py
python3 port_seam_model.py
g++ -std=c++17 -O2 -o port_gate_test port_gate_test.cpp && ./port_gate_test
```

## Key Port Switches (`docs/switches.md`)

- `GGML_OPENCL_FA_PORT` (default on for Inkling 2 Mini): runs prompt attention in one OpenCL C kernel reading `f16` or `q8_0` K/V in place (`pp4096` on B60 `q8_0` KV: `817 -> 946 t/s`, and `1,171 t/s` with `GGML_OPENCL_DEPTH_MIX`).
- `GGML_OPENCL_FA_PORT_SPLIT` (default on for Inkling 2 Mini): splits long KV dimensions across work-groups at depth.
- `GGML_OPENCL_FA_PORT_PROBE`, `GGML_OPENCL_FA_PORT_RED`: debug/fault-injection switches only — never set in production.
