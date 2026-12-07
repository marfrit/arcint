# trellis-serve's prefill attention kernel, as a reference arm

Stage 1b of the FA port: run **trellis-serve's own ESIMD prefill-attention
kernel**, verbatim, on our card through our OpenCL path, to measure it and to
serve as the correctness oracle for the port. Nothing here hooks into arcint's
engine; this directory is a measurement arm and a yardstick.

Two modules are built from the one source, and the host runs both:

| module | build flags | arm |
|---|---|---|
| `out/fa_kern.precise.spv` | `-fp-model=precise -O2` | correctness: no reassociation, IEEE division |
| `out/fa_kern.ref.spv` | trellis-serve's own: `-O3 -ffast-math -std=c++17 -fsycl-device-code-split=per_kernel` | timing: what the reference actually ships |

Both are checked against the same CPU oracle. The timing module gets a stated
tolerance (§tolerance), so a fast-math difference is seen rather than assumed
away, and both modules' timings are reported.

Both are built along the **driver's own pipeline** for a spir64 ESIMD image —
device bitcode, `sycl-post-link -split-esimd -lower-esimd`, `llvm-spirv
-spirv-allow-unknown-intrinsics=llvm.genx.` — because the one-step
`-fsycl-device-obj=spirv` form stops before post-link and the card rejected it:
it built, then listed **no kernel** (§post-link). The precise module's output is
**byte-identical** (sha256) to the device image `icpx` itself dumps for the same
build.

## Source and licence

| | |
|---|---|
| repository | https://github.com/sybil-solutions/trellis-serve |
| commit | `8f8e2fccf0c82c9715b774812f30d9d52f78a5fb` |
| file | `xpu/csrc/inkling2_ops.sycl` |
| block | lines **509-654**, `namespace fa` (the ESIMD kernel `fa::Kern<128>`) |
| launch site | lines 655-671, `inkling2::prefill_attn` |
| caller | `xpu/exl3xpu/inkling2/attn_triton.py:658-670` (`attention_prefill_esimd`), reached from `xpu/exl3xpu/inkling2/sgl_model.py:415,427`; the brief's `vllm_model.py:166` is the same call in the vLLM-era tree |
| licence | MIT, Copyright (c) 2026 0xSero — the notice is in `fa_kern.sycl`'s header and in `THIRD_PARTY.md` |

`fa_kern.sycl` holds the block **byte-for-byte**; the only additions are the
include set the block needs (the reference's own `xpu/csrc/inkling2_ops.sycl:12-16`)
and the wrapper afterwards. The check, run 2026-11-24:

    sed -n '45,190p' fa_kern.sycl > a.txt
    sed -n '509,654p' <ref>/xpu/csrc/inkling2_ops.sycl > b.txt
    diff a.txt b.txt      # identical

`fa_ref::launch` is the reference's launch (lines 655-671) with the torch tensor
calls replaced by the pointers those tensors' `data_ptr()` returned; the
initializer order, `qtiles`/`qgroups`/`n`/`wg` arithmetic and
`scale_log2 = LOG2E / sqrt(D)` are the reference's, unchanged.

## What each file is

| file | what |
|---|---|
| `fa_kern.sycl` | the vendored kernel (verbatim) + `fa_ref::launch` + MIT header |
| `build-spirv.sh` | `bash build-spirv.sh <outdir>`: icpx → device bitcode → `sycl-post-link --split-esimd` → `llvm-spirv`, for both arms; then the kernel name, the argument ABI, the extensions and the VectorCompute-decoration gate |
| `abi-dump.py` | the ABI/kernel-name reader `build-spirv.sh` calls; it reads the compiled SPIR-V, not this repository's claims |
| `fa_ref_host.cpp` | standalone OpenCL 3.0 host: `clCreateProgramWithIL` (or `…WithBinary` for an AOT fallback), build, the shapes, CPU oracle, max abs error / per-row KL per module, timing per module, `--dry` |
| `binding-notes.md` | (no code) what our side must feed this kernel from a `GGML_OP_FLASH_ATTN_EXT` call, with the cost of each item |
| `opencl-plan.md` | (no code) 1a's plan: `fa::Kern`'s tile structure in OpenCL C, each ESIMD construct against the builtin ours already uses, what has no equivalent, and the binding plan |
| `fa_port_gate.h` | a copy of the port's pure gate (the llama tree's `ggml/src/ggml-opencl/fa_port_gate.h`, patch 0198), so the test beside it builds from this directory |
| `port_gate_test.cpp` | the gate's CPU unit test, fed the model's graph export lines; red with `-DFA_PORT_GATE_RED` |
| `port_split_test.cpp` | the key split's rule (patch 0223, §split) on the same export lines widened to depth; red with `-DFA_PORT_SPLIT_RED_NO_FLOOR`; by hand, not a ctest |
| `port_seam_model.py` | a numpy model of the six split cases: what a lost seam block (`RED=13`) does to the answer, against the cases' bounds |
| `v4scale.c` | 0225's scale in P for a q4_0 V, one expression on the host: the first form (`fmin(128 d, 65504)`) against `clamp(128 d)` and the fix (`clamp(8 d)`, 8 off at the end); exit 0 when the first form gives non-finite outputs and the fix none |
| `fixtures/` | the model's graph exports the gate test reads: `inkling-ub*.txt` (f16 KV) and `inkling-q8kv-ub*.txt` (q8_0 KV, §q8) |
| `port_abi_check.py` | the kernel's parameter list against the launch's `clSetKernelArg` sequence, no device |
| `isa_phases.py` | the key-block loop of a kernel's IGC `.asm` dump cut into phases, with instruction counts a phase (`--pre-dpas 8 --loop-dpas 40` for the q8_0 build) |
| `port_kernel_model.py` | the kernel's key-block loop a lane at a time against a direct softmax, with three reds, no device |
| `port_arithmetic_check.py` | the first session's check of the bias run read (still the kernel's) and of a sink epilogue the kernel no longer has (the model above covers the sink) |
| `out/` | build products; git-ignored |

## Build

    bash build-spirv.sh out

`icpx` is found on `PATH`, then `$ONEAPI_ROOT`, then `/opt/intel/oneapi`
(`source /opt/intel/oneapi/setvars.sh` first if it is not on `PATH`). It needs
nothing else: **no GPU, no Level Zero, no torch**. It writes
`out/fa_kern.precise.spv` and `out/fa_kern.ref.spv`, plus `abi.txt`,
`abi.ref.txt`, the kernel-name files, the disassemblies, the per-module
post-link trees `out/postlink-<label>/` (device bitcode, split table, the ESIMD
image's `.sym`) and `commands.txt` (the exact command lines it ran, with the
VectorCompute-decoration check). The host program is separate and links only
OpenCL:

    g++ -std=c++17 -O2 -o fa_ref_host fa_ref_host.cpp -lOpenCL

## The pipeline, and what each flag is for

The reference's own build of this source (`code`), for the flags the timing arm
uses — `xpu/scripts/build_inkling2.sh:7-8`:

    icpx -fsycl -fsycl-targets=spir64 -O3 -ffast-math -fPIC -std=c++17 -shared \
      -fsycl-device-code-split=per_kernel -D_GLIBCXX_USE_CXX11_ABI=1 ${INKLING2_FLAGS:-} \
      ... -x c++ csrc/inkling2_ops.sycl -x none -o exl3xpu/_inkling2.so

so the device-relevant part is `-O3 -ffast-math -fsycl-device-code-split=per_kernel`
(`-std=c++17`) — `-fPIC`, `-shared`, the ABI define and the link line are not.
It sets no `-fp-model`, i.e. the timing arm is in icpx's fast FP model, spelled
`-ffast-math` as the reference spells it.

`build-spirv.sh` runs three steps per module, and each is here with its reason:

| step | command | why |
|---|---|---|
| device bitcode | `icpx -fsycl -fsycl-device-only -fsycl-targets=spir64 <arm flags> -c -x c++ fa_kern.sycl -o dev.bc` | `-fsycl` for the SYCL/ESIMD source, `-fsycl-device-only` for a device image with no host object and no loader, `-fsycl-targets=spir64` for generic SPIR-V (the reference's target, and what `clCreateProgramWithIL` consumes), `-x c++` because `.sycl` is not a source extension icpx knows (without it: `'linker' input unused`), `-c` for no link. Arm flags: precise `-fp-model=precise -O2`; reference `-O3 -ffast-math -std=c++17 -fsycl-device-code-split=per_kernel` |
| ESIMD device image | `sycl-post-link -O2 -device-globals --device-lib-dir=<oneAPI lib> -properties -spec-const=native -split=auto -emit-only-kernels-as-entry-points -emit-param-info -symbols -emit-exported-symbols -emit-imported-symbols -split-esimd -lower-esimd -o table.txt dev.bc` | the driver's own option set (`icpx -###` on the link step, 2026.1.1). `-split-esimd` separates the ESIMD entry points; `-lower-esimd` lowers ESIMD to the VC IR (`llvm.genx.*`) and is where the **`VectorComputeFunctionINTEL` decorations** the VC backend keys on are attached; `-emit-param-info` carries the kernel-param ABI, `-properties` writes the `.prop` with `isEsimdImage=1`; `-emit-imported-symbols` keeps the VC imports |
| SPIR-V module | `llvm-spirv -o out.spv -spirv-max-version=1.5 -spirv-debug-info-version=nonsemantic-shader-200 -spirv-allow-unknown-intrinsics=llvm.genx. -spirv-allow-unknown-intrinsics=llvm.genx. -spirv-ext=<the driver's list> table_esimd_0.bc` | same link step: `-spirv-allow-unknown-intrinsics=llvm.genx.` turns each lowered VC intrinsic into an `Import` declaration (the whole module in `Import`s: 70 `llvm.genx.` names) instead of the hard error `InvalidFunctionCall: Unexpected llvm intrinsic: llvm.genx.rdregionf.v16f16.v128f16.i16` (measured without it); `-spirv-max-version=1.5` and the explicit `-spirv-ext=-all,+…` list (which includes `SPV_INTEL_vector_compute`, `SPV_INTEL_joint_matrix`, `SPV_INTEL_media_block_io`) are the driver's |

Flags and their reasons that are still worth naming:

| flag | why |
|---|---|
| `-fp-model=precise` (precise module only) | icpx defaults to the fast FP model (reciprocal approximations, reassociation; Strata's SYCL build records it, `src/sycl/CMakeLists.txt:94-97`). An oracle must not reassociate the softmax arithmetic |
| `-O2` (precise module only) | a release-grade build without the fast-math model |
| **not** `-fno-sycl-esimd-force-stateless-mem` | it is not the default (oneAPI UsersManual, `-f[no-]sycl-esimd-force-stateless-mem`), the reference does not force it, and the kernel takes raw pointers, no accessors |
| **not** `-cl-fast-relaxed-math -cl-finite-math-only -cl-mad-enable` | llama.cpp's OpenCL build options (`ggml-opencl.cpp:1998-2000`); they are build options, not icpx flags, and they stay out of the oracle arm |
| **not** `-fsycl-device-obj=spirv` | measured dead end, §post-link: it emits the device code before post-link |

### The one-step form, and the pipeline that replaces it {#post-link}

`-fsycl-device-obj=spirv` (or the bitcode + `llvm-spirv` pair) produced, at the
first attempt, these modules:

| module | bytes | sha256 |
|---|---|---|
| precise (one-step) | 98,364 | `3700abe92a6bfe5445d5ebe847038f7b26dfe2f35d5d03c28e73c8d49d125688` |
| reference-flags (one-step) | 98,704 | `358115286ebf24db6a959aba43ae5aca13992b8935a558324f30b7ad06c46bfb` |

and their disassembly carries **no `VectorComputeFunctionINTEL` decoration at
all** — only the `VectorAnyINTEL` capability, the ESIMD intrinsics as
`__esimd_*` imported functions, execution modes `ContractionOff` and
`SubgroupSize 1`, one entry point `_ZTSN2fa4KernILi128EEE`, and the 17 flat
arguments below.

**Card result, measured on a B60 (driver 26.27.39122.11, 2026-11-24):**
`clCreateProgramWithIL` + `clBuildProgram` with
`-vc-codegen -cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required`
**built**, with only `warning: Linking two modules of different target triples:
''`, but `CL_PROGRAM_KERNEL_NAMES` was **empty** and `clCreateKernel("_ZTSN2fa4KernILi128EEE")`
returned **`CL_INVALID_KERNEL_NAME` (-46)**. No enqueue happened, no fault; the
host program, the bounds check and the oracle were right (checksum 494.011836).

**Cause, now measured rather than inferred.** The one-step form stops before
`sycl-post-link`. The driver's own link step (`icpx -###`, 2026.1.1) runs
`sycl-post-link … -split-esimd -lower-esimd` and then `llvm-spirv
-spirv-allow-unknown-intrinsics=llvm.genx. …`. Running those two steps on the
same source reproduces the image `icpx` itself embeds, **byte for byte**:

    icpx's own dump:  <icpx temp dir>/host_main-….spv 28,320 B  sha256 fd8af4a93e08f59941f3e5e2cb334803382b8f1977b6f0e179549b985c2360ab
    build-spirv.sh:   out/fa_kern.precise.spv          28,320 B  sha256 fd8af4a93e08f59941f3e5e2cb334803382b8f1977b6f0e179549b985c2360ab

(the dump is `icpx -fsycl -fsycl-targets=spir64 -fp-model=precise -O2
-fsycl-dump-device-code=<dir> … -o prog`, deprecated in favour of
`-save-offload-code=<dir>`, measured here.) What the module now contains:

- `Capability VectorComputeINTEL` **and** `VectorAnyINTEL`, plus
  `Addresses, Linkage, Kernel, Vector16, Float16Buffer, Int64, Int16,
  GenericPointer, Int8, SubgroupDispatch, MemoryAccessAliasingINTEL`;
  extensions `SPV_INTEL_vector_compute`, `SPV_INTEL_memory_access_aliasing`,
  `SPV_KHR_expect_assume`, `SPV_KHR_linkonce_odr`;
- **36 `VectorComputeFunctionINTEL` decorations** on the entry point and every
  ESIMD helper function;
- 70 `llvm.genx.*` names as `Import` declarations (`Decorate … LinkageAttributes
  "llvm.genx.rdregionf.v16f16.v128f16.i16" Import` and siblings) — the VC IR,
  linked by IGC at compile time;
- execution modes `ContractionOff`, `SubgroupSize 1`, and two INTEL modes
  `5618 0` and `6417 0` (values as printed; the mode names are INTEL extension
  enumerants and llvm-spirv's text form prints them numerically);
- entry point `_ZTSN2fa4KernILi128EEE`, the same 17 flat arguments
  (unchanged ABI: `q k v o table sink` pointers 8 B with distinct pointee types
  now, then the 10 ints and the float, 92 B, no implicit argument);
- and its `.prop` says `isEsimdImage=1`, the same property the SYCL runtime
  reads to add `-vc-codegen` itself (0xSero/exl3xpu issue #1 §2).

`build-spirv.sh` gates on that decoration and capability, so a module without
them is never shipped:

    build-spirv: <label>: the module is not a VC image (VectorComputeFunctionINTEL <n>, VectorComputeINTEL capability <n>).

The gate's first run passed for both arms (§verified).

### The kernel-name question {#kernel-name}

Card result, measured (B60, driver 26.27.39122.11, 2026-11-24), second attempt
with the post-link modules, both sha256 matching `build-spirv.sh`'s output:

```
build log: warning: Linking two modules of different target triples: '' is 'spir64'
           whereas 'Deserialized LLVM Module' is 'genx64-unknown-unknown'
CL_PROGRAM_KERNEL_NAMES: _ZTSN2fa4KernILi128EEE
clCreateKernel("_ZTSN2fa4KernILi128EEE") in precise -> CL_INVALID_KERNEL_NAME (-46)
```

So the module is listed but not creatable. Two things can look identical from
`clCreateKernel` alone — a byte-level name mismatch (trailing NUL, `;`,
whitespace) and a kernel the driver lists but will not create — and
`fa_ref_host` now separates them in one run:

- `CL_PROGRAM_KERNEL_NAMES` is dumped **byte-exactly**: its size, a hex dump, and
  each `;`-separated token with its own length and hex; the name handed to
  `clCreateKernel` is dumped the same way (length + hex), so a trailing NUL or a
  space is visible instead of being trimmed by stdio;
- if `clCreateKernel` fails, `clCreateKernelsInProgram` is called for the count
  and then for the list, and **each** created kernel prints its own
  `CL_KERNEL_FUNCTION_NAME` (length + hex), `CL_KERNEL_NUM_ARGS` and
  `CL_KERNEL_ATTRIBUTES`; the one whose name matches is then used;
- if `clCreateKernelsInProgram` creates nothing, the host says so and names the
  AOT route as the next step. `CL_KERNEL_FUNCTION_NAME` of the kernel that was
  created is dumped too.

**What the code and the docs say (`code`, plus `inferred` for the mechanism).**
If the names match byte for byte, the difference is not the module — it is
byte-identical to `icpx`'s own device image (§post-link) — it is the *creation
path*:

- NEO's OpenCL program takes its kernel list from the **compiled binary's**
  `programInfo.kernelInfos`, not from the SPIR-V entry points: `Program` builds
  from `decodedSingleDeviceBinary.programInfo.kernelInfos`
  (compute-runtime `opencl/source/program/program.cpp:207-212`), and a kernel
  whose `heapInfo.kernelHeapSize` is 0 is filtered out of the ISA setup
  (`program.cpp:355-362`, `DEBUG_BREAK_IF(validKernelInfos.size() !=
  kernelInfoArray.size())`). The names OpenCL reports come from the module's
  entry points, so a VC-codegen'd ESIMD entry can be listed and still have no
  OpenCL kernel-heap entry to create: `CL_INVALID_KERNEL_NAME` with the name
  listed. That is `inferred` from those two code paths, not stepped through.
- The SYCL runtime does not take the OpenCL path on an Intel GPU: it goes
  through Unified Runtime's Level Zero adapter, which creates kernels with
  `zeKernelCreate` (`oneapi-src/unified-runtime`,
  `source/adapters/level_zero/kernel.cpp:574-607`), on the same module with
  `-vc-codegen` added from the image property `isEsimdImage`
  (`intel/llvm`, `sycl/source/detail/program_manager/program_manager.cpp:321-327`);
  the ESIMD extension's own README states the runtime "automatically
  recognizes ESIMD kernels and dispatches their execution", "including OpenCL
  and Level Zero backends". So the image is built for a VC kernel object, and
  our loader asks the OpenCL path for one.
- The runtime's option string differs from ours: it adds `-vc-codegen` from the
  property, GRF options from `sycl-grf-size` (`-doubleGRF` for an ESIMD image,
  `-ze-opt-large-register-file` for SPMD, `program_manager.cpp:274-288`),
  `-disable-finalizer-msg` when the warning level is 0 (323-329), and for an
  ESIMD image it deliberately passes **no** `-O` level: "Passing these options
  to vector compiler causes build failure in backend" (`345-346`). Our options
  `-cl-fp32-correctly-rounded-divide-sqrt` and
  `-ze-opt-greater-than-4GB-buffer-required` are additions of ours. This is
  where a difference could also live, and the `--dry` run's build log would show
  it if IGC complains.

**Two routes forward, and the next card command for each** (no card work is
queued for this arm now; these are for the operator):

1. **Diagnosis, OpenCL, IL** — one case, no shapes:
   `./fa_ref_host --spv out/fa_kern.precise.spv --abi out/abi.txt --dry`
   It prints the byte dumps and the `clCreateKernelsInProgram` enumeration, then
   either creates the kernel (and the case could be measured) or reports that
   nothing is creatable. This is the run that answers the question with bytes.
2. **AOT binary, OpenCL** (§AOT-fallback, ocloc on the card host):
   ```
   ocloc compile -device bmg-g21 \
         -input out/fa_kern.precise.spv -output out/fa_kern.bmg_g21.bin \
         -options "-vc-codegen -cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required"
   ./fa_ref_host --spv out/fa_kern.bmg_g21.bin --abi out/abi.txt --dry
   ./fa_ref_host --spv out/fa_kern.bmg_g21.bin --abi out/abi.txt --reps 20
   ```
   `clCreateProgramWithBinary` is the path where NEO's kernel list does come
   from the binary's own metadata, which is why it may succeed where the IL path
   fails (`inferred`, not measured — no ocloc on this host).
3. **Level Zero** is the runtime's path and would need `libze_loader` and
   `zeModuleCreate`/`zeKernelCreate` in the host; **not** available on this
   recipe host (no Level Zero package among the 23, §Toolchain), and it is not
   what this arm's brief asked for. Named, not built.

### Flags older oneAPI docs name, and what 2026.1.1 does with them

Measured here, both accepted-but-not-what-they-say:

- `-fsycl-explicit-simd` (the pre-2023 way to enable ESIMD) —
  `warning: option '-fsycl-explicit-simd' is deprecated and will be removed in
  a future release`, then `the flag '-fsycl-explicit-simd' has been deprecated
  and will be ignored`. ESIMD is on by default in 2026.1; the flag compiles
  nothing differently (rc=0).
- `-fno-sycl-use-bitcode` (the recipe in intel/llvm discussion #5608) —
  `warning: option '-fno-sycl-use-bitcode' is deprecated and will be removed in
  a future release, use '-fsycl-device-obj=spirv' instead`. It still produced a
  valid 98,768-byte module here — the same pre-post-link shape §post-link
  rejects.
- `-fno-sycl-esimd-force-stateless-mem` is accepted (rc=0) and is not needed:
  the kernel takes raw pointers, no accessors, so it is stateless already.

An older recipe, kept only as a measured dead end: device bitcode + `llvm-spirv
--spirv-ext=+all` produced a 99,240 B module carrying `SPV_KHR_untyped_pointers`
(pointers untyped, ABI unchanged: 8 B, still a `cl_mem` at `clSetKernelArg`) —
i.e. the same pre-post-link shape, without `VectorComputeFunctionINTEL`. Also
measured: `llvm-spirv` without any `--spirv-ext` dies on this kernel with
`LLVM ERROR: Invalid vector size for fixup: 1` (pass
`SPIRVLowerBitCastToNonStandardTypePass`), because the pre-lowering input uses
`SPV_INTEL_vector_compute`. Neither is what `build-spirv.sh` does.

## Tools used, and what they printed

- `llvm-spirv` and `sycl-post-link` — **ship with oneAPI**, but not in the
  compiler's public bin dir. In 2026.1 both are in
  `/opt/intel/oneapi/compiler/2026.1/bin/compiler/` (one level below `icpx`'s
  `bin/`). `build-spirv.sh` finds them there.
- `spirv-dis` / `spirv-val` — **not shipped by oneAPI 2026.1** (searched the
  whole install; no `SPIRV-Tools` binary). `build-spirv.sh` uses `spirv-dis` when
  the host has SPIRV-Tools and `llvm-spirv --to-text` otherwise; the latter is
  what ran, and its own assembly form (no `Op` prefix, a word-count column) is
  what `abi-dump.py` reads — it accepts both forms.
- Round-trip check of a module: `llvm-spirv -r` back to bitcode succeeds
  (44,656 B of bitcode for the one-step module), the only structural validation
  available without `spirv-val`.
- `llvm-spirv` **without** `-spirv-allow-unknown-intrinsics=llvm.genx.` refuses
  the post-link VC IR: `InvalidFunctionCall: Unexpected llvm intrinsic:
  llvm.genx.rdregionf.v16f16.v128f16.i16` (measured 2026-11-24). With the flag
  every VC intrinsic becomes an `Import` declaration and the module translates.

`build-spirv.sh out` printed (2026-11-24, this host), both modules:

    precise:  28,320 bytes, sha256 fd8af4a93e08f59941f3e5e2cb334803382b8f1977b6f0e179549b985c2360ab
    ref:      28,672 bytes, sha256 31865371a934e259e96de165e1decf7925bd4862a2ca2716828d8830ea416eba

    entry point         "_ZTSN2fa4KernILi128EEE"
    execution model     Kernel (6)
    interface variables 1: "__spirv_BuiltInGlobalInvocationId"

    capabilities (both): Addresses, Linkage, Kernel, Vector16, Float16Buffer,
                  Int64, Int16, GenericPointer, Int8, SubgroupDispatch,
                  VectorComputeINTEL, VectorAnyINTEL, MemoryAccessAliasingINTEL
    extensions (both):  SPV_INTEL_memory_access_aliasing, SPV_INTEL_vector_compute,
                  SPV_KHR_expect_assume, SPV_KHR_linkonce_odr
    execution modes: ContractionOff, SubgroupSize = 1, 5618 0, 6417 0
    decorations:      36 × VectorComputeFunctionINTEL (entry point + every ESIMD helper)
    imports:          70 × llvm.genx.* (LinkageAttributes … Import)

For comparison, the **one-step modules the card rejected** (§post-link), kept
as the evidence for the pipeline change:

    precise:  98,364 bytes, sha256 3700abe92a6bfe5445d5ebe847038f7b26dfe2f35d5d03c28e73c8d49d125688
    ref:      98,704 bytes, sha256 358115286ebf24db6a959aba43ae5aca13992b8935a558324f30b7ad06c46bfb

and neither declared `VectorComputeFunctionINTEL`, `VectorComputeINTEL`, or any
`llvm.genx.*` name; it also declared neither `FPFastMathModeINTEL` nor
`SPV_INTEL_fp_fast_math_mode`, and the post-link modules do not either.

The **kernel name** is `_ZTSN2fa4KernILi128EEE` — DPC++'s mangled *type* name for
the unnamed SYCL kernel `fa::Kern<128>` — read from the device image's `.sym`
(post-link) and from the entry point (SPIR-V); both modules agree.
`out/kernel-names.txt` holds the same string (and `kernel-names.ref.txt` for the
other module); `fa_ref_host` reads it from `out/abi.txt` and lists the live
`CL_PROGRAM_KERNEL_NAMES` on the card to confirm the two agree. The two modules'
ABI dumps are identical (entry point and all 17 argument types), compared by
`build-spirv.sh`.

### The argument ABI, in order

17 arguments, one per functor field (the `sycl::nd_item<1> it` parameter is not
an argument; it is the builtin). Read out of the module's
`OpFunctionParameter`s — not asserted by hand:

| # | type | bytes | `fa::Kern<128>` field |
|---|---|---|---|
| 0 | ptr (`CrossWorkgroup`) | 8 | `q` `const fp16*` |
| 1 | ptr | 8 | `k` `const fp16*` |
| 2 | ptr | 8 | `v` `const fp16*` |
| 3 | ptr | 8 | `o` `float*` |
| 4 | ptr | 8 | `table` `const uint16_t*` |
| 5 | ptr | 8 | `sink` `const float*` |
| 6 | int (i32) | 4 | `Lq` |
| 7 | int | 4 | `Lk` |
| 8 | int | 4 | `Hq` |
| 9 | int | 4 | `Hk` |
| 10 | int | 4 | `G` (= `Hq / Hk`; the reference passes it, it is not derived in the kernel) |
| 11 | int | 4 | `qpos0` |
| 12 | int | 4 | `kpos0` |
| 13 | int | 4 | `window` |
| 14 | int | 4 | `E` (the table's bin count; 0 with no table) |
| 15 | int | 4 | `QTW` |
| 16 | float (f32) | 4 | `scale_log2` (= `LOG2E / sqrt(D)`) |

Total: 6×8 + 10×4 + 4 = **92 B**, flat — no argument struct, no padding.
**Implicit arguments: none** beyond `__spirv_BuiltInGlobalInvocationId`; the
module declares no local-size, global-offset, printf or work-group-count
builtin. The six pointers are `CrossWorkgroup`, so the host passes `cl_mem`
objects, not `cl_mem` + offset.

## Build options the OpenCL host uses, and where each comes from

`fa_ref_host` builds an IL program with

    -vc-codegen -cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required

| option | source |
|---|---|
| `-vc-codegen` | **required for an ESIMD image**. The SYCL runtime adds it itself for images tagged `isEsimdImage` (intel/llvm `program_manager.cpp`, `appendCompileOptionsFromImage`), and 0xSero/exl3xpu issue #1 states it: "JIT works because the SYCL runtime adds -vc-codegen for images marked isEsimdImage". Without it IGC has no ESIMD codegen path for this module |
| `-cl-fp32-correctly-rounded-divide-sqrt` | the kernel divides `1.0f / l`; Intel's fp32 divide is 2.5 ulp unless told otherwise. Strata measured a quantiser going byte-non-exact without it (`src/sycl/CMakeLists.txt:69-72`). Both arms get it: the comparison then isolates the compile flags, not the driver's rounding choice |
| `-ze-opt-greater-than-4GB-buffer-required` | keeps pointer arguments on 64-bit addresses; without it IGC turns pointers into 32-bit surface offsets and misreads beyond 4 GiB (Strata's measured defect, `src/sycl/CMakeLists.txt:79-85`). This case's buffers are all under 4 GiB, a served binding is not |

The options are the **same for both modules**; a precompiled binary (the AOT
fallback) gets none — the implementation rejects build options for binaries.

Not used, deliberately: `-cl-fast-relaxed-math`, `-cl-finite-math-only`,
`-cl-mad-enable` (llama.cpp's `ggml-opencl.cpp:1998-2000`), and
`-cl-intel-256-GRF-per-thread` (llama.cpp adds it per DPAS kernel,
`ggml-opencl.cpp:2741`). The last is a *performance* knob that changes register
allocation, not numerics; if the card's IGC wants it for this kernel, add it by
hand for the timing arm and keep the oracle arm without it.

## Tolerance for the reference-flags module {#tolerance}

The timing module is compiled with `-ffast-math`, so its arithmetic is allowed
to differ from the oracle's. It is still compared, and the stated bar is:

| measure | tolerance | why |
|---|---|---|
| max abs error | ≤ **5e-3** | `-ffast-math` permits reciprocal approximation (2.5 ulp on the `1.0f/l` divide), reassociation and flush-to-zero. The kernel's output magnitudes are order 0.1-1, and fp16 inputs already carry ~1e-3 relative quantization, so 5e-3 is above the compile-flag effect and below a real defect |
| mean row KL | ≤ **5e-4** nats | same reasoning on the row's distribution |
| NaN count | **0** | fast-math must not turn a finite output into a NaN |

Both are `inferred` here — no card was available — and can be overridden with
`--ref-tol-abs` / `--ref-tol-kl`. Exceeding them is printed as `EXCEEDED` and a
warning, never converted into a pass: then the timing module's numbers are a
separate arm, not a comparison.

## Toolchain

What the recipe host has installed for this directory, and nothing else that
this work needs:

- **Intel oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724)**, from Intel's
  apt repository, as these packages and versions:

      intel-oneapi-compiler-dpcpp-cpp-2026.1                 2026.1.1-325
      intel-oneapi-compiler-dpcpp-cpp-runtime-2026.1         2026.1.1-325
      intel-oneapi-compiler-shared-2026.1                    2026.1.1-325
      intel-oneapi-compiler-shared-runtime-2026.1            2026.1.1-325
      intel-oneapi-openmp-2026.1                             2026.1.1-325
      intel-oneapi-tbb-2023.1                                2023.1.0-151
      intel-oneapi-umf-1.1                                  1.1.0-340
      intel-oneapi-tcm-1.5                                  1.5.0-489
      intel-oneapi-dev-utilities-2026.0                      2026.0.1-16
      intel-oneapi-libdpstd-devel-2022.13                    2022.13.0-107
      intel-oneapi-dpcpp-debugger-2026.1                     2026.1.0-70
      intel-oneapi-common / intel-oneapi-licensing / intel-oneapi-vars   2026.0.0-235

- **23 packages, about 1.4 GB.** **No OpenCL / IGC / Level Zero package is among
  them**: the SPIR-V is produced, but nothing here can build or run a device
  image. `ocloc`, the OpenCL ICD loader and the compute runtime are absent, so
  the AOT fallback (§AOT-fallback) is a card-host step, not this one's.
- **The recipe does not call icpx.** arcint's build and its package do not
  depend on it: this directory is a reference arm, and `build-spirv.sh` is run by
  the operator when a measurement is wanted. `icpx` is only needed for that.
- **The SPIR-V is built from this source and not checked in.** `out/` is
  git-ignored; the modules are reproducible from `fa_kern.sycl` with the command
  above (the two sha256 in §tools are what this toolchain produced).

## AOT fallback for the reference arm {#AOT-fallback}

If the card's driver refuses the SPIR-V module, the reference arm may be built
ahead of time **on the card host, from the checked-in source**, and loaded with
`clCreateProgramWithBinary`. This is a fallback for the reference arm only: it
is never the default, and **the binary is never committed** — it is a
card-and-driver-specific artefact, `out/` is git-ignored and so is `*.bin` /
`*.zebin`.

**Device name for an Arc Pro B60: Battlemage BMG-G21.** Two spellings, both from
documentation:

- DPC++ AOT target list (oneAPI DPC++ UsersManual, "Ahead of Time
  Compilation", the `intel_gpu_*` values): `intel_gpu_bmg_g21, intel_gpu_20_1_4
  - Battlemage G21 Intel graphics architecture` (`intel_gpu_bmg_g31` is G31,
  the B70's part).
- ocloc/`-Xsycl-target-backend` spelling: `bmg-g21` — the form Strata passes for
  the B70, `src/sycl/CMakeLists.txt:66-68` (`-device bmg-g31`), and the form
  0xSero/exl3xpu issue #1 describes ocloc being called with
  (`ocloc -spirv_input -device bmg-g31`). **Do not use `-device bmg`**: the same
  issue records that `bmg` resolves to product config 20.1.0 (B580-class) and
  that NEO requires an exact product-config match, so a `bmg` binary would not
  load on the target card.

**A measured correction first.** The command that suggests itself — `icpx
-fsycl -fsycl-device-only -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen
"-device bmg-g21 …" -c` — does **not** produce a native binary on this host. It
produced **LLVM IR bitcode**: 48,392 B, sha256
`5575fc9e593dbae5830fd3b3685a34f49409a852654b58c058de531bcefe450e`, `file`
reports `LLVM IR bitcode`, and an invalid device string (`-device bmg-g99`) was
accepted with rc=0 and no diagnostic — so the device is not resolved at that
step. `-fsycl-device-only` stops before the step that would hand the module to
the AOT compiler. Do not use that command.

The AOT step the reference describes is **ocloc consuming the SPIR-V image**
(issue #1 §2: "icpx sends every image to ocloc with the same options
(`llvm-foreach … ocloc -spirv_input -device bmg-g31, no -options`)"), and for an
ESIMD image `-vc-codegen` must be in its options: the same issue's root cause is
that without it "IGC's VLD path splits each SPIR-V module into SPMD and ESIMD
parts" and rejects a module whose helper lacks the VC decoration; passing
`-vc-codegen` "does the same and is correct" (issue #1 lines 86-98).

`ocloc` **is installed on the card host** (`/usr/bin/ocloc`, ocloc-26.27.1 from
the compute runtime 26.27, `libocloc.so` present), so the route is executable
there. Check it with:

    command -v ocloc && ocloc --version        # expect ocloc-26.27.1 or newer
    ldconfig -p | grep -F libocloc             # the IGC/ocloc library it needs

The command, on the card host, from the checked-in source (nothing committed;
`out/` and `*.bin` are ignored, and the file is named in the report):

    ocloc compile -device bmg-g21 \
          -input out/fa_kern.precise.spv -output out/fa_kern.bmg_g21.bin \
          -options "-vc-codegen -cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required"

`compile` with `-device -input -output -options` is the documented ocloc CLI
(`paper`: Intel's "Graphics Offline Compiler for OpenCL Code"); ocloc's internal
call form, as the driver makes it, is the same with a bare `-spirv_input` flag
instead of the `compile` subcommand (`code`: issue #1 §2). `-device bmg-g21` is
the B60's BMG-G21 spelling (`-device bmg-g31` for a B70; do **not** use
`-device bmg`, which resolves to the B580-class config). `-vc-codegen` first in
the `-options` string is the ESIMD requirement; the other two are the same
driver options the IL route uses (§build-options), so the two artefacts differ
only in delivery.

`fa_ref_host` loads anything whose path does **not** end in `.spv` with
`clCreateProgramWithBinary`, passes no build options (the implementation rejects
them for binaries) and reports `CL_PROGRAM_BINARY_TYPE`:

    ./fa_ref_host --spv out/fa_kern.bmg_g21.bin --abi out/abi.txt --shape all

Both routes are the same kernel and the same ABI dump, so comparison and timing
stay comparable; what changes is which artefact the driver saw.

## Shapes

`--shape` selects the comparison shapes, all with Hq 24, Hk 8, D 128, window
1,024, E 1,024, sinks, a bf16 table, and contiguous positions with `kpos0 = 0`,
`qpos0 = Lk - Lq` (each chunk's queries at the end of its keys). The default is
the stage-1b case; `--shape all` runs the other two as well:

| shape | Lq | Lk | qpos0 | launch: global / work-group |
|---|---|---|---|---|
| `q512xkv1536` (default) | 512 | 1,536 | 1,024 | 1,536 / 3 |
| `q2048xkv3072` | 2,048 | 3,072 | 1,024 | 6,144 / 3 |
| `q2048xkv2048` | 2,048 | 2,048 | 0 | 6,144 / 3 |

The global size is the reference's own `qgroups·qtw·Hq`, the work-group is
`G·qtw` (`G = Hq/Hk = 3`, `qtw = 1`), so the three shapes are one launch each
with the same geometry per head. For each shape, and for each module:

- the host-side **bounds check**, before any enqueue;
- the **oracle comparison** — max abs error, max row relative L2, mean row KL;
- the **median, min and max** of `--reps` (default 20) timed launches, device
  time from `clGetEventProfilingInfo`, plus TFLOP/s over the pairs the shape
  actually multiplies.

The oracle prints its own wall time. Measured here with plain `g++ -O2` on one
core (2026-11-24), which is why it is affordable to run it before the card:

| shape | oracle wall time | MAC pairs it does (2 flops each) |
|---|---|---|
| `q2048xkv3072` | 6,584 ms | 2048·24·1024·128 = 6.44e9 |
| `q2048xkv2048` | 4,855 ms | 2048·24·1024·128 = 6.44e9 |
| `q512xkv1536` | 1,798 ms | 512·24·1024·128 = 1.61e9 |

(The window, not Lk, sets the work: a row has at most 1,024 valid keys in every
shape, so `q2048xkv3072` and `q2048xkv2048` do the same 6.44e9 MAC pairs — the
earlier version decoded f16 per element per row and took 94.5 s / 70.8 s /
30.3 s; decoding once up front cut that ~14× with the identical checksums,
494.011836 / 2834.350616 / −117.452736.)

Do **not** build the host with `-march=native`: it enables FMA, which shifts the
oracle's dot-product rounding — measured here as checksum 494.021848 against
494.011836 for the same fixture. The oracle must be host-independent.

## What is verified here, and what needs the card host

Verified on this host (no GPU, no Level Zero device), 2026-11-24:

1. the block is byte-identical to the reference (`diff`, above);
2. icpx 2026.1.1 compiles it by the **post-link pipeline** for both arms, and
   the Gate passes for both (§post-link): 36 `VectorComputeFunctionINTEL`
   decorations and `VectorComputeINTEL` in each module, `.prop`
   `isEsimdImage=1`, the device-image kernel `_ZTSN2fa4KernILi128EEE`;
3. the precise module is **byte-identical to the device image `icpx` itself
   embeds** for the same build: 28,320 B, sha256
   `fd8af4a93e08f59941f3e5e2cb334803382b8f1977b6f0e179549b985c2360ab` on both
   sides. The ref arm: 28,672 B, sha256
   `31865371a934e259e96de165e1decf7925bd4862a2ca2716828d8830ea416eba`;
4. the ABI dump for both modules: 17 flat arguments, same order and types,
   identical between the arms, no implicit arguments, kernel name
   `_ZTSN2fa4KernILi128EEE`;
5. the card result that motivated the pipeline change (§post-link): the
   one-step module builds with `-vc-codegen`, but exposes no kernel (empty
   `CL_PROGRAM_KERNEL_NAMES`, `CL_INVALID_KERNEL_NAME` on its entry point);
6. `llvm-spirv -r` round-trips a module;
7. `fa_ref_host` builds with g++ and `-lOpenCL` alone;
8. `fa_ref_host --dry --shape all` runs to the platform query: each shape's
   case, launch geometry, **bounds table** (every maximal byte index inside its
   allocation), fixture, oracle + its time, and the ABI check; then it stops at
   `clGetPlatformIDs` with `-1001` (no vendor ICD here) — the documented `--dry`
   limit on this host. The per-shape, per-module `[dry]` launch lines are printed
   after the platform step, so they are seen on a host with a device;
9. the **oracle is cross-checked against an independent implementation**: with
   `--dry --dump out.bin --dump-fixture fx`, the C++ oracle's output and the
   exact fixture bytes went to a numpy implementation of the same formula
   written from `attn_triton.py:142-162`. Max |difference| **1.5e-5** on the
   512×24×128 output, checksums 494.012091 (numpy) against 494.011836 (C++).
   That is f32 summation order, not a formula difference. The fixture's q row
   norms read 19.996-20.004 (the model's L2-clip to 20).

Left for the card host — **the first card command is the one below**, and it
needs the operator:

    g++ -std=c++17 -O2 -o fa_ref_host fa_ref_host.cpp -lOpenCL
    ./fa_ref_host --spv out/fa_kern.precise.spv --ref-spv out/fa_kern.ref.spv \
                  --abi out/abi.txt --shape all --dry    # builds + kernel names, no enqueue
    ./fa_ref_host --spv out/fa_kern.precise.spv --ref-spv out/fa_kern.ref.spv \
                  --abi out/abi.txt --shape all --reps 20

What that will settle, and what it may fail on:

- **whether the OpenCL build exposes the kernel from the post-link module.** The
  module is now the exact artefact the SYCL runtime loads (byte-identical to
  `icpx`'s own device image, `.prop isEsimdImage=1`, 36 VC decorations), so the
  `-vc-codegen` build option is the same path the runtime takes. `inferred`
  until the card's `[dry]` step prints a non-empty `CL_PROGRAM_KERNEL_NAMES` and
  `clCreateKernel(_ZTSN2fa4KernILi128EEE)` succeeds; if a driver refuses it,
  §AOT-fallback consumes the same module.
- whether IGC's ESIMD codegen accepts the kernel on a B60 (Xe2, DPAS fp16
  8×8×16 — supported; the reference targets Xe3/B390 with the same DPAS shape).
- the numbers: per shape and per module, max abs error and mean row KL against
  the oracle, the reference-flags tolerance verdict, and median/min/max of 20
  launches.
- The `.spv` files are portable: the same sha256 can be built and run on the card
  host, so a card-host rebuild is optional (rebuild if the icpx version there
  differs and you want the recorded sha to match the toolchain).

## Reading the comparison output

- `max abs error`: elementwise over all `Lq·Hq·D` outputs, against the f32
  oracle. The kernel writes f32, so this is the kernel's own error.
- `mean row KL`: **the row's 128 output components, each normalised to a
  simplex**, KL(oracle row ‖ kernel row) averaged over `Lq·Hq` rows. **This is
  not a quality number**: it normalises a raw output row into a simplex, it says
  nothing about the model's answer, and it is not comparable across shapes (49-68
  nats at the 2048 shapes is that artefact, not a distance). Quality is the
  campaign's answer-level KL on real logits; here the comparison is max abs error
  and row relative L2. The kernel
  writes `o` only and no attention weights, so a KL over keys is not observable
  from its output; this is the row's shape and it is labelled that way in the
  output. The operator-level KL gate for the port is a different measurement on
  real logits (campaign `inkling2-mini-b60`).
- `timing`: median, min and max of `--reps` launches, from
  `clGetEventProfilingInfo` (`CL_PROFILING_COMMAND_START`/`END` on the launch's
  own event), plus TFLOP/s over the pairs the shape actually multiplies — the
  reference's own bench arithmetic (`xpu/tests/t_inkling2_prefill_esimd.py:26`).
  `spread` is `max − min`.

## Bounds, per buffer, per shape

The maximal index each buffer can be touched at, from the kernel's own index
expressions (`fa_kern.sycl` lines 60-190), checked before any enqueue. The
tables are printed per shape; the formulas:

| buffer | maximal byte index | allocation |
|---|---|---|
| q | 2·Lq·Hq·D − 1 | 2·Lq·Hq·D |
| k | 2·Lk·Hk·D − 1 | 2·Lk·Hk·D |
| v | 2·Lk·Hk·D − 1 | 2·Lk·Hk·D |
| o | 4·Lq·Hq·D − 1 | 4·Lq·Hq·D |
| table | 2·Lq·Hq·E − 1 | 2·Lq·Hq·E |
| sink | 4·Lq·Hq − 1 | 4·Lq·Hq |

For the default shape: q/k/v 3,145,727 of 3,145,728; o 6,291,455 of 6,291,456;
table 25,165,823 of 25,165,824; sink 49,151 of 49,152. For `q2048xkv3072`: q
12,582,911 of 12,582,912; k/v 6,291,455 of 6,291,456; o 25,165,823 of
25,165,824; table 100,663,295 of 100,663,296; sink 196,607 of 196,608.

The k/v bound is the one worth explaining: the kernel's 2D loads
(`lsc_load_2d`, `fa_kern.sycl` lines 96-100 and 145-149) take a surface
descriptor `surfW = D*2-1`, `surfH = Lk-1`, `pitch = Hk*D*2-1` — byte width,
row count and row pitch minus one, the LSC 2D-block convention — so a load from
row `r` of kv head `kvh` spans `r·Hk·D·2 + kvh·D·2 … + D·2`. The key-block loop
(`kb0 < hi`, `hi ≤ Lk`, step `KB`) never names a row ≥ Lk, so the last byte
reachable is `Lk·Hk·D·2 − 1`, exactly the allocation. The `x` argument
(`c·8` / `c·16` uint32 lanes) stays inside the row because `c < NC = D/16`.
If a later shape breaks this bound, the check fails *before* the driver sees it.

## Third-party record

`THIRD_PARTY.md` carries the row: trellis-serve, commit `8f8e2fcc`, MIT,
Copyright (c) 2026 0xSero, the files in this directory. No file here is derived
from another project.

# 1a: the port arm (code), its targets, and the card recipe

The port of `fa::Kern`'s structure into our OpenCL kernels — plan, review and
changes: `opencl-plan.md` (revised for all 14 findings of the second-model
review). The code is four patches on our llama pin, `contrib/llama.cpp/patches/`:

| patch | what |
|---|---|
| `0193-flash-attn-port-op-sources` | `GGML_MAX_SRC` 20 and `GGML_MAX_OP_PARAMS` 80; `GGML_FA_SRC_KPOS/QPOS/CFLAG/RFLAG/SINK_Q` and `GGML_FA_PARAM_WINDOW`, with setters and static asserts |
| `0194-flash-attn-port-sink-positions` | the model's graph: the sink **unfolded** (no `ggml_sub`, the table is bias only, the pad bin is `extent` and zero), the table stays bin-fastest `[n_bins, n_head, rows]`, `attn_rel_bias`'s columns are **not** reversed; the kv-cache walk emits `kpos`, `qpos` and one linearity flag a 16-key and a 8-row group; the CPU's indexed-bias getter reads both table layouts |
| `0198-opencl-flash-attn-port-kernel` | `flash_attn_port.cl` and the OpenCL dispatch under `GGML_OPENCL_FA_PORT=1`: one sub-group a (head, 8-row) tile, 32-key blocks, DPAS S/PV, the f32 bias run + shuffle, positions and compares, the sink as the initial (m, l), the general path (mask), a bounds check of every buffer under `GGML_OPENCL_BOUNDS=1`, and a `DOWNGRADE … port=declined reason=` line for every shape or layout the port does not cover |
| `0199-flash-attn-port-tests` | `test-backend-ops` cases at the three perf shapes and Inkling's real ones (SWA 1024, global 1025, wrapped ring 1024 and 1088, the pad bin), positions/flags and the mask/bins derived from them, and the red procedure |

`GGML_OPENCL_FA_PORT` unset (or `0`) = the dispatch exactly as it was.

## The bar is the oracle (the oracle window, measured-here)

The reference arm ran (the oracle window, B60 at 165 W, `measured-here`, local only - no
binary in the repo or the product): `fa::Kern` compiled ahead of time by ocloc
26.27.1 from `out/fa_kern.{ref,precise}.spv` (`-spirv_input -device bmg-g21`,
`"-vc-codegen -cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required"`,
with and without `-doubleGRF`), loaded by `fa_ref_host` with
`clCreateProgramWithBinary`; device time from `clGetEventProfilingInfo`, median of
20 launches:

| shape | fa::Kern SYCL / L0 (the reference measurement) | oracle 128 GRF (default; 2,112 B scratch) | oracle 256 GRF (`-doubleGRF`; no scratch) | today's kernel |
|---|---|---|---|---|
| q2048 × kv3072 | 2,473-3,500 | 2,271 | **1,909** | 12,583 |
| q2048 × kv2048 | 1,828 | 1,795 | **1,457** | 9,938 |
| q512 × kv1536 | 856 | 863 | **533** | 2,293 |

Max abs error against the CPU oracle 4.3e-4, row relative L2 ≤ 3.4e-4, 0 NaN; the
ref and the precise binaries time the same. So 256 GRF is 16-38 % faster despite
half the threads a core, and **the port's bar is the 256 oracle: 1,909 / 1,457 /
533 us**. `-doubleGRF` is thus the default by measurement, not by the spill alone.

Two corrections that run forced, both in `fa_ref_host`'s README below: its "mean
row KL" normalises a raw 128-component output row to a simplex and is **not a
quality number** (49-68 nats at the 2048 shapes says nothing about quality; the
comparison's numbers are max abs error and row relative L2, and quality is the
campaign's answer-level KL). And `--abi` needed no file: `out/abi.txt` is a
SPIR-V dump the parser reads as zero arguments - the parser now says which of the
two files it got and how to regenerate it.

## The targets, written before any card run

`measured-here` (the operator, B60, 2026-11-24; the reference kernel in its own
SYCL stack; ours through our OpenCL path; one call a shape, Hq 24, Hk 8, D 128,
window 1,024, E 1,025, sinks, the table):

| shape | theirs, with the table | theirs, table removed | ours, before the port |
|---|---|---|---|
| q512 × kv1536 | **856 µs** | 537 µs | 2,293 µs |
| q2048 × kv2048 | **1,828 µs** | 1,201 µs | 9,938 µs |
| q2048 × kv3072 | **2,500-3,500 µs** | 1,630 µs | 12,583 µs |

The bias lookup's own cost, theirs 843 / 627 / 319 µs against ours 8,894 / 6,844
/ 1,275 µs. The port must reach the "theirs, with the table" column at these
shapes; the "table removed" column is the floor its base loop has to approach.
No card run has been made for this code; these are the bars it is measured
against, not results.

## The card recipe

**Superseded for the port's cases by §commands2 below** (the knobs, the cases and
the filters changed in the second session); the standing arm and the served legs
here still hold.

**The standard arm (the operator, 2026-11-24 11:31).** Every Inkling *prefill*
number here is measured and predicted with the unit at the 1.8.1 deploy:

    GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_WIDE=1   # the expert tile
    ub 1024                                                     # main batch; 512 and 2048 as extra columns
    --llama-swa-window                                          # 262k context, the SWA ring

The wide tile is a prefill path; decode is unaffected (the arm is still named
beside a decode number). Reference, `measured-here`, an earlier window, B60: pp4096 with
WIDE=1 at ub 512 / 1024 / 2048 = **722.2 / 765.7 / 723.4 t/s**. The port's bars
are the µs of §targets below; a served t/s comparison runs on this arm, not on an
unset or wide-off build, and the port must not change decode.

1. Build the pin + the series in a tree of its own (the four patches are inside
   the series):

       <arcint>/contrib/llama.cpp/apply-series.sh <llama-tree>
       cmake -S <llama-tree> -B <build> -DGGML_OPENCL=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
       cmake --build <build> -j

2. The offline check, no call into the driver (oclc is on the card host):

       bash contrib/refkernels/trellis-fa/ocloc-check.sh <llama-tree>

   It compiles `flash_attn_port.cl` for `bmg-g21` (= the B60's BMG-G21) with
   `-vc-codegen` and `-cl-intel-256-GRF-per-thread` (the backend's default, §GRF),
   reads the disassembly and fails on any spill line; `OCLOC_GRF=128` checks the
   128 arm, which must fail on scratch. `ocloc compile` with
   `-device -input -output -options` is its documented CLI (`paper`); the
   `ocloc disasm -input -dump` form and the "spill" wording in the ISA are not
   verified here (no ocloc on the recipe host), so the first card run may need to
   adjust the check's two greps - the compile and the 0-spill verdict are the
   point, not the reader. A 256-GRF arm
   (`-cl-intel-256-GRF-per-thread`) is only a measured follow-up.

3. The cases, on the card, with the port on:

       GGML_OPENCL_FA_PORT=1 GGML_OPENCL_BOUNDS=1 <build>/bin/test-backend-ops -o FLASH_ATTN_EXT -b GPUOpenCL
       GGML_OPENCL_FA_PORT=1 GGML_OPENCL_BOUNDS=1 <build>/bin/test-backend-ops -o FLASH_ATTN_EXT -b GPUOpenCL -p flash_attn  # one case at a time

   Red first, as the tests carry it: `GGML_OPENCL_FA_PORT_RED=2` (the sink term
   dropped) must FAIL on the q512 case, and `GGML_OPENCL_FA_PORT_RED=1` (every
   K/V read shifted one key row up) must fail on the answers - the hardware 2D
   block read clamps at the surface height, so a shifted row is an answer
   difference, not a fault. Then unset and green.

4. The two timing arms, one call a shape, on the standard arm:

       GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_WIDE=1 GGML_OPENCL_FA_PORT=1 \
         <build>/bin/llama-bench -m <Inkling GGUF> -p 4096 -ub 1024
       # and -ub 512 / -ub 2048 for the extra columns; the same three with GGML_OPENCL_FA_PORT unset
       # are today's arm, and GGML_OPENCL_FA_PORT_QTW=1 / =4 are the two geometry arms
       # (production runs 4, SGL:39)

   The reference on this arm is pp4096 722.2 / 765.7 / 723.4 t/s at ub 512 / 1024 /
   2048 (an earlier window, B60, WIDE=1); decode (tg128) is named on the same arm and must not
   move. The dense-prefill bounds (`GGML_OPENCL_FA_PORT_HINT=1`) are a speed lever
   only for a graph that guarantees a contiguous dense kv run; the default walks
   the whole kv axis and is safe on a wrapped ring.

5. The correctness oracle stays 1b's: `fa_ref_host` (this directory) measures the
   same shapes against the same CPU oracle; its per-module comparison and the
   port's `test-backend-ops` cases are the two references for this kernel.

## What the code is believed to do, and what is owed

The port's call ABI is checked without a device: `port_abi_check.py` parses the
kernel's 42-parameter list out of `flash_attn_port.cl` and the launch's 42
`clSetKernelArg` expressions out of `ggml-opencl.cpp`, and compares each position
against the expression that parameter must receive (a head stride, a row pitch,
an offset, a scalar). It caught a real defect before any card run: a duplicated
V head-stride argument had shifted the whole tail of the argument list. Run
against the patched series tree, 42 positions, 0 failures.

The port's two arithmetic tricks are also checked without a device:
`port_arithmetic_check.py` (this directory) runs 25,000 checks with 0 failures —
(1) the bias run read (one sub-group block read at `(d0-15)` plus the lane
shuffle) against a direct per-bin read, for linear groups and at both clamped
ends including the pad bin; (2) the sink accounting (a per-lane partial sum
reduced once, the sink term added once) against the reference's `exp(sink - m)`
in the denominator. Both checks carry a red variant that must be caught (no
shuffle; the sink in every lane), and the script fails if either red is not
caught. The `.spv`/SPIR-V tools are untouched by it.

The test cases' plumbing runs on the CPU alone (`test-backend-ops -b CPU -o
FLASH_ATTN_EXT`): every `FLASH_ATTN_EXT` case including the seven `port=1` ones
(the three perf shapes, SWA 1024, the wrapped ring, and global 1025 and 1088, the
pad bin) constructs, initializes and executes, CPU against CPU. That run found a real
defect first: `ggml_flash_attn_ext_add_indexed_bias` asserted upstream's
`[n_head, n_bins, rows]` only and aborted on the port's `[n_bins, n_head, rows]`;
the setter now accepts both, with `rows` at dim 2 in either order. It does not
compare the port against anything - the device is the other half.

### The sink folded or unfolded: the knob decides {#sink}

With `GGML_OPENCL_FA_PORT` unset the Inkling graph is exactly today's: the sink
logit is folded into every table bin (the model's `exp(s-t)/(1+sum exp(s-t))`
identity), the op gets a zero per-head sink, and the table is bin-fastest. With
the knob on the graph unfolds it: the table is bias only (the pad bin is then
zero), the per-token logit rides at `src[18]`, and the port uses it as the
initial `(m, l)`. The CPU reads `src[18]` when present, so a call the port declines
still gets the per-token sink in the CPU fallback. The env is read once per
process (a `getenv` in the model's graph builder, static-initialised).

### The layout rule: the strides the kernel indexes {#layout}

The card's first port run (the first card window, B60, `measured-here`) declined every call:
`DOWNGRADE src=opencl op=FLASH_ATTN port=declined reason=layout`. The gate had
asked for `ggml_is_contiguous(q/k/v)`; the model's FLASH_ATTN_EXT inputs are
**permuted views**. From the graph export (`inkling-ub512.txt`, lines 222 / 223;
`code`): q `[128, Lq, 24]` nb `[4, 12288, 512]` (row stride nb1, head stride nb2),
K/V `[128, n_kv, 8]` nb `[2, 2048, 256]`. For K/V that is the reference's own
`[Lk, Hk, D]` memory order, and the kernel's 2D block reads take it as it is
(pitch nb1, base `kvh·nb2`). For Q it is f32 where the kernel's DPAS wants f16:
the 256-GRF build converts a tile's rows in registers, the 128-GRF build runs a
prepass (§structure).

The rule is one pure function, `ggml/src/ggml-opencl/fa_port_gate.h` (no `cl_`
call, no backend state; a copy is beside this file):

| term | rule | what reads it |
|---|---|---|
| q | f32, nb0 = 4, nb1 / nb2 / view offset multiples of 4 | 16 (or 8) contiguous floats at `head·nb2 + row·nb1` |
| k / v | f16, nb0 = 2, nb1 % 16 = 0, 64 ≤ nb1 < 2^24, nb1 ≥ D·2, nb2 % 64 = 0, view offset % 64 = 0, buffer alignment % 64 = 0 | the 2D block reads, surface `(D·2-1, n_kv-1, nb1-1)` at `base + kvh·nb2` (the same terms `flash_attn_dpas2.cl`'s reads have) |
| mask | f16 `[≥ n_kv, ≥ rows, 1, 1]`, nb0 = 2, nb1 ≥ n_kv·2 | `row·nb1/2 + key` (the general path) |
| table | f32 `[n_bins ≥ 17, n_head, ≥ rows]`, nb = 4, n_bins·4, n_head·n_bins·4 | `(row·n_head + head)·n_bins + bin`, a run of 16 bins |
| sink | f32 `[n_head, ≥ rows]`, nb = 4, n_head·4 | `row·n_head + head` |
| dst | f32 `[D, n_head, rows]`, nb = 4, D·4, n_head·D·4 | `head·nb1 + row·nb2 + 4·col` |
| rows | ≥ 9, one stream, head 128, no softcap, no ALiBi, not paged, Intel | the scope |

Both the model's permuted views and a contiguous q/k/v pass it; a row pitch of
300 bytes, a head stride of 200, a 32-byte view offset, a `[head, bin, row]`
table, a per-head sink, two streams, a q8_0 K do not.

**The unit test, on the export's own lines** (`port_gate_test.cpp`, CPU, no
OpenCL). It reads the three export files, takes each FLASH_ATTN_EXT line's
q / k / v / mask **ne and nb** from the line (lines 220-223), the bias table from
the MUL_MAT that produces `[1025, 24, rows]` (line 91 / 92) with the strides it has
as a source of the SUB that consumes it (line 11 / 12), the per-query sink from the
MUL_MAT that produces `[24, rows]` (line 79 / 80), and synthesizes only what 0193 /
0194 add and no export of today's graph can hold (indices' shape, positions,
group classes, the op's output). Expected: lines 222 / 223 (the prompt batch: the
SWA ring `q·ub × kv·(ub+1024)` and the global cache `q·ub × kv4096`) ACCEPT; lines
220 / 221 (the decode step) refuse `decode`; every accepted line, bent one property
at a time (18 bends), refuses with that property's reason.

Red first, then green (`measured-here`, the recipe host):

    g++ -DFA_PORT_GATE_RED ...   (0198's contiguity rule)
        rc 1, "FAIL: 6 failure(s)": lines 222 and 223 of each of the three files, "refuse layout"
    g++ ...                      (the stride rules)
        rc 0, "PASS: 0 failure(s)": 6 lines ACCEPT, 6 decode lines refuse "decode",
        108 bends refused each with its reason, 6 contiguous variants ACCEPT

An earlier version of this section said the table came from "the MUL_MAT line
216" and that the test was red-proven. Line 216 is the PAD of `attn_rel_bias`;
the test that existed looked for op 6, which is SUB, had not been compiled, and
had not been run. Retracted.

### The offline gate, run on the committed kernel {#gate}

`ocl-gate.sh` (the recipe host's offline gate) (ocloc 26.27.1 with IGC 2.38.2, `bmg-g21`, the backend's
options, `IGC_ShaderDumpEnable` read of each kernel's `.zeinfo`) on
`flash_attn_port.cl`, one argument a variant (base, `GB_PAD_KEYS_OFF=1`,
`GB_SKIP_SINK`):

    OCL_EXTRA="-cl-intel-256-GRF-per-thread":  ocloc 3/3 variants  (PASS)
      kernel_flash_attn_port: grf 256 simd 16 slm - scratch 0 stack_calls -   (each variant)
    no OCL_EXTRA (the 128 arm):                ocloc 0/3 variants  (FAIL)
      kernel_flash_attn_port: grf 128 simd 16 slm - scratch 8192 stack_calls -  <-- FAIL (each variant)

The 256 arm is the default for that reason (§GRF). The 128 arm is the measured
alternative and the gate says it spills, so it is not shippable and not the
default.

### GRF: 256 is the default, measured {#GRF}

(The first session's kernel; the current kernel's gate lines are in §gate2.)

The offline gate (`ocloc` 26.27.1 with IGC 2.38.2, `bmg-g21`, the backend's
options; `ocl-gate.sh` (the recipe host's offline gate)) on this kernel, three variants (base,
`GB_PAD_KEYS_OFF=1`, `GB_SKIP_SINK`):

    flash_attn_port: grf 128 simd 16 scratch 8192  -> 0/3 variants (FAIL: spill)
    flash_attn_port: grf 256 simd 16 scratch 0     -> 3/3 variants (PASS, no calls, no retry)

And the reference's own kernel, compiled from its exact SPIR-V by the same IGC
(`ocloc compile -spirv_input -device bmg-g21 fa_kern.precise.spv`):

    fa::Kern: grf_count 128, simd_size 1, scratch 2112 B (IGC's default; it spills)
    fa::Kern, -doubleGRF: grf_count 256, no scratch entry (0)

So the reference's measured 2,500-3,500 / 1,828 / 856 us came from a **spilling**
build, and the 8-row tile with its O accumulator and DPAS operands does not fit
128 GRF. The port defaults to 256 (`-cl-intel-256-GRF-per-thread`); the cost is
thread occupancy, 256 halves the threads a core (640 against 1,280 on the B60,
`exl3_ops.sycl:176`, `CL:5341`). `GGML_OPENCL_FA_PORT_GRF=128` builds the
measured alternative, which the gate reports as spilling.

Also verified, no card: the CPU-only `test-backend-ops -b CPU -o FLASH_ATTN_EXT`
run after the sink/CPU edits passes (1/1 backends, “OK”, the seven `port=1` cases
included), and a fresh tree of the pin plus the 145-patch series with the four
current patches applied configures and builds `test-backend-ops` and `llama-cli`.

`code` here: the four patches were checked against a fresh tree of the pin plus
the 145-patch series — `git apply --check` clean for all four, and that tree
builds `ggml-opencl`, `llama-cli` and `test-backend-ops`; the `.cl` passes the
frontend with the four Intel builtins stubbed, since
this frontend has no `intel_sub_group_f16_f16_matrix_mad_k16` or
`__builtin_IB_subgroup_block_read_*` — the dedicated kernels fail the same way,
see §tools): the patches apply cleanly to a fresh pin + series. **Owed, and the
first card step:** a device build and a run — no enqueue has happened for this
kernel, so its numbers, its spills and its answers are all unmeasured. The
linearity flags, the GENERAL path on a ring seam, and the `kv_lo` hint are the
three places a first card run is most likely to correct.

One correction made after the first commit, before any card run: the kernel's
surfaces. Q is `[D, Lq, Hq]` and K/V `[D, Lk, Hk]` with D fastest, so a head's
slice is a base offset (`head * nb[2]`, `kvh * nb[2]`) and a row pitch is
`nb[1]` — the first form used `nb[2]` as the Q row pitch and started every head
at offset 0, which would read head 0's rows and the wrong pitch. The shim now
passes `q_nb1/q_nb2`, `k_nb1/k_nb2`, `v_nb1/v_nb2`, `o_nb1/o_nb2` and the kernel
takes the head slice from `nb[2]`; the sink is attached as the raw
`[n_head, n_tokens]` tensor (head fastest, which is the layout the kernel reads),
without the permute/copy the first form built.

## Prediction before the first card run (inference)

(Kept as written. The implementer's prediction for the restructured kernel, per
register mode, is §prediction2.)

Written 2026-11-24, before the first card run, separately from the port. Inferred from the plan: the port
follows fa::Kern's structure, so its base loop should sit near the reference's no-table times, plus our table read.
The 256-GRF build halves the threads a core against a 128-GRF build. fa::Kern's own measured numbers came from its
default build, which spills at 128 GRF.

| shape | predicted, port | fa::Kern | fa::Kern without the table | today's kernel |
|---|---|---|---|---|
| q2048 x kv3072 | ~1,700-2,600 us | 2,473-3,500 | 1,630 | 12,583 |
| q2048 x kv2048 | ~1,300-2,000 us | 1,828 | 1,201 | 9,938 |
| q512 x kv1536 | ~600-1,000 us | 856 | 537 | 2,293 |

The first window stops at the single case if it is slower than today's kernel.

# 1a, second session: the gate, the graph, the structure {#second}

## What the handed-over state was, claim by claim

Checked against the code, the export and the reference before anything was built
on it (`code` unless marked):

| handover claim | verdict |
|---|---|
| the first card window's `reason=layout` comes from `ggml_is_contiguous(q/k/v)` against permuted views | **true** (export lines 222 / 223) |
| "Those are exactly the strides the kernel indexes" | **true for K/V** (the reference's `[Lk, Hk, D]` order, pitch nb1, base `kvh·nb2`); **not for Q**: the op's Q is f32, the kernel read f16, which the handover names as its second mismatch |
| the gate is now a pure function, still carrying the red rule | **true** |
| `gate_v2.py` holds the stride rules | **partly**: its Q terms (`% 32`) guard a `vload8` that needs no alignment; it has no rule for the view offset or the buffer alignment (the 2D block read's 64-byte base); not applied here, the header was written directly |
| `port_gate_test.cpp` takes the table "from the MUL_MAT line 216" | **false**: line 216 is PAD; the MUL_MAT is line 91 / 92; the test matched op 6, which is SUB (lines 11 / 12) |
| the README's "It is red-proven" | **false**: the test had never been compiled |
| "n_q <= 8 keeps 0143's split kernels" (the gate's `decode` refusal) | **false**: with the knob on, a declined call returned `false` from `supports_op`, so every decode step went to the CPU, on an unfolded graph |
| 0194: the port's sources are attached after `build_attn` | **a defect the handover did not know**: `build_attn_mha` asks the layer's backend `supports_op` *before* that, so the gate saw no positions, refused `no-positions`, and the graph fell to the dense gather, which cannot read the port's `[n_bins, n_head, rows]` table (`ggml_reshape_4d` asserts). With the knob on the model could not build a prompt graph at all, and the port could never have been taken |
| 0194: `kq_b = ggml_get_rows(table, rel_pos)` built unconditionally | **the same abort** by itself: on the unfolded table the reshape's element count does not match |
| 0198: one linearity flag a block (`cfl[t0/16]`) | **a defect**: the block's second 16-key group took the first group's flag |
| 0198: the `kv_lo` hint | **a defect**: not rounded to the 32-key block, so the group flags were read for the wrong groups; and no causal upper bound at all |
| 0198: `intel_sub_group_block_read(… + base + lane)` | worked only because the pointer of lane 0 is the one used; now a uniform pointer |
| 0198: the softmax | **a defect**: `m` was the sink logit for the whole walk and never updated, so `p = exp2(s - m)` overflows f16 for a score 16 (base 2) above the sink; fa::Kern updates `m` a block |
| 0198: `qps[q0 + r]` for a tile past `n_q` | read up to 7 ints past the buffer (the host's bounds check cannot see a kernel's index) |
| 0198: no TAKEN line | **true**, added |
| 0199: "the mask and bins are built from the positions" | **false for the bins and worse for the mask**: the port's branch sat behind the generic `"bi"` branch (the port cases got pseudo-random bins) and, for every non-port case, replaced `init_tensor_kq_mask` by a uniform fill - today's FLASH_ATTN_EXT cases would have lost their masks |
| 0199: the cases' layout | contiguous q and a kv view: the layout the first card window declined, not the model's |
| 0199: "RED=2 must FAIL on the q512 case" | **would not have failed**: a sink in [-1, 1] beside ~1,000 keys moves the answer by about 1e-6 NMSE against a 5e-4 tolerance (`inference`); the sink is now in [3, 6] |
| 0199: the pad bin "is read, and not added" | the test's table had a random pad bin, the kernel adds nothing past the extent: the far-key cases would have failed; the port's table now has a zero pad bin, as the model's has |
| the oracle table (the oracle window) | taken as recorded (`measured-here`, local only, reference-arm evidence): it is fa::Kern's own SPIR-V built by ocloc and run by `fa_ref_host`; nothing of it ships. `fa_ref_host`'s "mean row KL" is **not a quality number** (it normalises a raw output row to a simplex), and `out/abi.txt` is a SPIR-V dump that `read_abi` does not parse |

## What changed {#structure}

**The graph (0194).** The port's graph is a prompt batch's graph only:
`GGML_OPENCL_FA_PORT=1`, flash attention on, more than 8 rows, one stream. A
decode or verify step keeps today's graph, today's kernels, bit for bit. The
port's sources (per-query sinks, positions, classes, window) ride to
`build_attn_mha` in `llm_graph_context::fa_port_next` and are on the op before the
backend is asked; an op that carries them and is declined stays an indexed-bias op
for the CPU (which reads the port's table and `src[18]`), it is never bent into
the dense gather. Key-group classes replace the flag: 1 = consecutive positions,
all cells of the first row's sequence, none empty; 2 = every cell empty; 0 = the
rest. A row group is 1 when its rows are consecutive positions of that sequence.

**The dispatch (0198).** The port branch is taken for an op that carries
`src[18]`; any other indexed-bias op takes 0143 / 0144's dispatch as before, and an
op with `src[18]` and the knob unset is declined (`reason=knob-off`) and not
handed to a kernel that would read its table another way. A refusal after
`supports_op` accepted is an abort, not a silent return with the output unwritten.
Once a process: `TAKEN src=opencl op=FLASH_ATTN port=fa_kern grf=… qhoist=… qf32=…
skip=… qtw=…`.

**The kernel, against fa::Kern** (`inkling2_ops.sycl:509-654`), three structural
reasons it would have landed well above the oracle, and one of correctness:

1. *The keys a tile visits.* fa::Kern walks `[lo, hi)` a tile: the window's
   lower bound and the causal upper bound, about 33 of the 96 blocks at
   q2048 × kv3072. The port walked every block of the kv axis. Positions here
   are arrays (a ring has a seam, a cache is presented beyond its fill), so the
   bound is a test a block: skipped when both of its groups are empty, past
   `n_kv`, or linear under linear rows with every key in the future of the tile's
   last row or behind the window of its first. A skip is two flag reads and two
   position reads. The export's global line (q512 × kv4096 with the cache part
   filled) is the case this decides: without the class 2 skip a first batch
   would walk 128 blocks for 16 used. `GGML_OPENCL_FA_PORT_SKIP=0` is the A/B.
2. *Q in registers.* fa::Kern holds a tile's Q (`Qc`, 32 registers); the port
   re-read 8 × 16 × 8 halves a key block, 8 loads beside the block's 32. The
   256-GRF build holds it (`PORT_QHOIST`).
3. *No prepass.* The oracle is handed f16 Q; our op hands f32. A separate
   conversion launch moves 37.8 MB at q2048 before the kernel starts. The
   256-GRF build reads the f32 rows itself, 64 sub-group block reads a tile, and
   converts in registers (`PORT_QF32`); `GGML_OPENCL_FA_PORT_QF32=0` keeps the
   prepass (the port's own `kernel_flash_attn_port_q16`, built with the kernel -
   no dependence on `flash_attn_dpas2.cl` having been built).
4. *The online softmax* as fa::Kern has it: a block's row maxima (8 sub-group
   reductions), `alpha`, `l` and `O` rescaled, `p ≤ 1` to f16. The sink's term
   is 1 in lane 0 from the start and is rescaled with the rest.

What stays as it was: one sub-group a (head, 8-row) tile, 32-key blocks, the
DPAS pair, the K/V 2D reads, the bias run (one block read + a shuffle) and the
clamped read, the general path through the mask.

`port_kernel_model.py` transcribes the kernel's block loop a lane at a time
(classes, skip, compares, mask path, bias run, online softmax with f16 `p`) and
compares it with a direct masked softmax on the op test's own position layouts
(ring seam in either group, empty tail, window, a short last tile, a group past
`n_kv`): 13 cases, NMSE ≤ 1e-7, and three bent kernels (the window skip decided
from the tile's last row, a mixed group taken as linear, the sink in every lane)
each caught (`measured-here`, the recipe host). It is a model of the control flow,
not the kernel: the device run is still the proof.

## Knobs (all read once a process; unset = the default named)

| knob | default | what |
|---|---|---|
| `GGML_OPENCL_FA_PORT` | off | the arm; unset = today's dispatch and today's graph exactly |
| `GGML_OPENCL_FA_PORT_GRF` | 256 | `128` or `256`: the register mode of the port's program |
| `GGML_OPENCL_FA_PORT_QHOIST` | 1 at 256, 0 at 128 | Q held in registers a tile |
| `GGML_OPENCL_FA_PORT_QF32` | = QHOIST | Q read from the op's f32 rows, no prepass |
| `GGML_OPENCL_FA_PORT_SKIP` | 1 | `0` walks every key block |
| `GGML_OPENCL_FA_PORT_UNIFORM` | 1 | `0` leaves the tile ids lane-varying (round 1's form) |
| `GGML_OPENCL_FA_PORT_PROBE` | - | `nobias`: a timing probe with wrong answers, no table read |
| `GGML_OPENCL_FA_PORT_QTW` | 1 | adjacent query tiles a work-group (the reference's server runs 4) |
| `GGML_OPENCL_FA_PORT_RED` | - | `1` K/V one key row up, `2` the sink's term dropped: both must FAIL |
| `GGML_OPENCL_BOUNDS` | off | every buffer of the launch against its allocation, abort past it |

## The offline gate on this kernel {#gate2}

`ocl-gate.sh` (ocloc 26.27.1, IGC, `bmg-g21`, the backend's options, each kernel's
`.zeinfo`), `measured-here` on the recipe host, no device:

    256 GRF (-cl-intel-256-GRF-per-thread), five variants - QHOIST+QF32 (the default),
    QHOIST with the prepass, GB_NO_SKIP, GB_PAD_KEYS_OFF=1, GB_SKIP_SINK:
      ocloc 5/5 variants
      kernel_flash_attn_port:     grf 256 simd 16 scratch 0 stack_calls -   (each variant)
      kernel_flash_attn_port_q16: grf 256 simd 32 scratch 0 stack_calls -
    128 GRF (no option; QHOIST=0, QF32=0):
      ocloc 0/1 variants
      kernel_flash_attn_port:     grf 128 simd 16 scratch 8192 stack_calls -   <-- FAIL (spill)
      kernel_flash_attn_port_q16: grf 128 simd 32 scratch 0

So Q in registers and the f32 read fit 256 GRF without a spill, and the 128 build
spills as the first session's did. It builds and is selectable for the timing;
the gate does not pass it.

Also without a device (`measured-here`, the recipe host): the applied tree builds
`test-backend-ops` and `llama-cli` with the OpenCL backend and embedded kernels;
`GGML_OPENCL_FA_PORT=1 test-backend-ops -b CPU -o FLASH_ATTN_EXT -p "port=1"` runs
the ten port cases, 10/10 (CPU against CPU: the cases construct with the export's
layout, the layout asserts hold, the graph executes - it compares the port with
nothing); `port_abi_check.py` 42 positions, 0 failures.

## Prediction before the card run (inference) {#prediction2}

**Refuted by the card by 1.5-1.8x: see §round2, which also says why.** Kept as written.

Written before any card run of this code. The oracle's time is proportional to
the key blocks its tiles visit (`code`: 33.25 blocks a tile inside a 1,024
window; `measured-here`, the oracle window: 533 / 1,457 / 1,909 us over 51k / 153k / 204k
block visits = 10.4 / 9.5 / 9.4 ns a visit). The port now visits the same blocks
with the same loads and DPAS; what it has on top is a header a skipped block
(63 of 96 at kv3072), two position gathers a block, eight reductions, and the
per-row bias logic as SIMD-16 code where fa::Kern has hand-laid vectors.

| shape (window 1,024 unless said) | oracle 256 | **port 256 GRF, us a call** | oracle 128 | **port 128 GRF, us a call** | today's kernel |
|---|---|---|---|---|---|
| q512 × kv1536 | 533 | **560-720** (620) | 863 | **1,100-1,550** | 2,293 |
| q2048 × kv2048 | 1,457 | **1,530-1,970** (1,700) | 1,795 | **2,300-3,200** | 9,938 |
| q2048 × kv3072 | 1,909 | **2,050-2,600** (2,250) | 2,271 | **2,950-4,100** | 12,583 |
| q512 × kv4096, 1,536 filled, global | - | **650-900** | - | **1,300-1,900** | - |

The 128 column is a spilling build (the gate: 8 KiB a thread against the
oracle's 2.1 KiB), with Q re-read a block and the prepass launch; it is expected
to lose to 256 by more than the oracle's own 128 does.

ms a pass (24 attention layers, 20 SWA and 4 global, `code`: binding-notes.md;
pp4096, the global layers at their mean depth), port at 256 GRF: **ub 512 about
18 ms (16-23), ub 1024 about 31 ms (27-38), ub 2048 about 63 ms (55-75)**;
today's kernel is 46 ms for the 20 SWA calls alone at ub 512 (20 × 2,293 us).

If the single case lands above 900 us at 256 GRF, the gap is in the per-row
score pass (validity, bias, the scalarised 8 × 2 loop), and that loop is the
candidate for the inline-vISA rule; the ISA dump decides.

## The card commands, in order {#commands2}

**Superseded by §commands3** (the twins replace the `port=0` rows; more knobs).

`T` is `<build>/bin/test-backend-ops`, the build a fresh pin + `apply-series.sh`
(write-tree in the commit message), kernels embedded. `P1` is the single case's
filter, `"kv=1536,nb=512,.*port=1"`.

    # 1. the single case under the bounds check; expect 1 case run, OK, the TAKEN line, no DOWNGRADE port=
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_BOUNDS=1 T -b <OpenCL device> -o FLASH_ATTN_EXT -p "$P1"
    # 2. the suite: 0 FAIL, and the ten port=1 cases must have RUN (0 cases ran = red)
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_BOUNDS=1 T -b <OpenCL device> -o FLASH_ATTN_EXT
    #    and once with the knob unset: today's cases as before, the port=1 cases "not supported" (reason=knob-off)
    T -b <OpenCL device> -o FLASH_ATTN_EXT
    # 3. the two reds: each must FAIL
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_RED=1 T -b <OpenCL device> -o FLASH_ATTN_EXT -p "port=1"
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_RED=2 T -b <OpenCL device> -o FLASH_ATTN_EXT -p "port=1"
    # 4. op perf, the single shape: the port, then today's kernel on the same shape (port=0)
    GGML_OPENCL_FA_PORT=1 T perf -b <OpenCL device> -o FLASH_ATTN_EXT -p "kv=1536,nb=512,.*n_bins=1025.*port=1"
    T perf -b <OpenCL device> -o FLASH_ATTN_EXT -p "kv=1536,nb=512,.*n_bins=1025.*port=0"
    #    stop here if the port is slower than today's kernel
    # 5. the other shapes, both register modes
    for g in 256 128; do GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_GRF=$g T perf -b <OpenCL device> -o FLASH_ATTN_EXT -p "n_bins=1025.*port=1"; done
    T perf -b <OpenCL device> -o FLASH_ATTN_EXT -p "n_bins=1025.*port=0"
    # 6. the A/Bs worth one run each at 256: the prepass, the skip, four tiles a work-group
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_QF32=0 T perf ... -p "n_bins=1025.*port=1"
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_SKIP=0 T perf ... -p "n_bins=1025.*port=1"
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_QTW=4  T perf ... -p "n_bins=1025.*port=1"

The perf mode's time is the op's graph (the launch and, at 128 GRF or with
QF32=0, the prepass); the oracle's is device time of one launch.

# 1a, round 2: the card's verdict, the review, and where the time is {#round2}

## The card (measured-here, B60, the applied series of the first second-session commit)

The single case under the bounds check: TAKEN, OK. The suite: every port case
that ran OK, 0 FAIL over all FLASH_ATTN_EXT cases. Knob off: the port cases not
supported. RED=1 failed every case; **RED=2 failed only 3 of 7**: the sink in
[3, 6] left the window case at NMSE about 4.8e-4 against the 5e-4 tolerance, so
that red was too weak. Provisional op perf (the host was loaded, the rows are not
valid as numbers), us at 256 / 128 GRF: q512 × kv1536 923 / 1,039; q2048 ×
kv2048 2,660 / 2,612; q2048 × kv3072 3,659 / 3,360, against the oracle's 533 /
1,457 / 1,909 at 256. **The prediction of §prediction2 was wrong by 1.5-1.8×**,
and 256 GRF gave the port nothing where it gives the oracle 16-38 %.

## What the review asked for, and what was done

- RED=2: the sink logit is now in [6, 8] (about a seventh of a row's weight).
- A non-causal or non-standard-window graph: the port's graph is built only with
  `cparams.causal_attn` and `LLAMA_SWA_TYPE_STANDARD` (0194), and the setter's
  comment in `ggml.h` states that attaching positions asserts that mask.
- The mask value is scaled by LOG2E like the bias (it was added unscaled; 0 in
  every graph we build).
- A too-large `QTW` is clamped to the device's work-group with a DOWNGRADE line;
  an unaligned placed K/V offset is refused in `supports_op` (the launch's abort
  stays as the last line of defence, for a tensor placed after that question).
- The gate test has the 8 / 9 row boundary and dst / position / row-class bends:
  red rc 1 (6 × `refuse layout`), green rc 0, 18 ACCEPT, 150 refusals.
- The port's tensor fill is one deterministic function of the logical index.
  It first left the harness's sentinel tensors unfilled (a NaN in a leaf on the
  CPU run of three small cases); they are filled again.

## Like for like: the twins

The perf list's `port=0` rows of the first commit were window 0 with other data.
They are replaced by **twins** (`port=2`): the same q / k / v, positions, mask and
bins as the port case, the table as today's kernels read it (`[n_head, n_bins,
rows]`, bias − sink in every bin, a zero sink - the model's own knob-off form),
in the model's layout and in a contiguous one with a kv view. `GGML_TEST_FA_PORT_TWINS=1
test-backend-ops -b CPU -o FLASH_ATTN_EXT` builds a port case and both twins for
six shapes and compares (`measured-here`, the recipe host): **the mask bytes are
identical in all 12 pairs, the outputs agree to NMSE 8e-7 … 1.5e-6** (the CPU
kernel rounds scores through f16, and the twin's bins are bias − sink).

## Why 256 GRF helps fa::Kern and not the port: the ISA, block by block {#isa}

`isa_phases.py` cuts each kernel's key-block loop by its own landmarks (first K
block load, 16th DPAS, first V block load, 32nd DPAS). Static counts from IGC's
dump, bmg-g21 (`measured-here`, no device); ours from the offline gate's dump,
the oracle's from `ocloc -spirv_input` on `out/fa_kern.precise.spv`, with and
without `-doubleGRF`. Both arms of a branch are counted, so our score pass is an
upper bound (it holds the general path and the linear path; a block takes one).

| kernel, one 32-key block | insts | DPAS | 2D loads | other loads | stores | sync | math | mov | mul | cmp / sel | branches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fa::Kern, 256 GRF | 1,359 | 32 | 32 | 20 | 0 | 57 | 9 | 564 | 99 | 248 | 42 |
| fa::Kern, 128 GRF | 2,088 | 32 | 32 | **192** | **94** | 122 | 9 | 889 | 97 | 276 | 42 |
| port, 256 GRF, round 1 (ids lane-varying) | 2,032 | 32 | 32 | 72 | 0 | 142 | 24 | 364 | 163 | 518 | 249 |
| port, 256 GRF, now (ids uniform) | 1,790 | 32 | 33 | 73 | 0 | 75 | 24 | 390 | 134 | 525 | 145 |
| port, 256 GRF, no-bias probe | 1,179 | 32 | 33 | 23 | 0 | 59 | 24 | 307 | 122 | 326 | 115 |

By phase (fa::Kern 256 / port now): S = Q Kᵀ 165 / 74; score pass 578 / 1,224
static, of which the linear path a block takes is about half; softmax + P V
416 / 315.

Three findings.

1. **fa::Kern's 128-GRF build spills inside the block loop: 172 fill loads and 94
   spill stores a block**, on top of its 48 real loads. 256 GRF removes them all.
   That is its 16-38 %. The port's 128 build spills too (scratch 2,048 B now,
   8,192 B before), but its 256 build had no such traffic to lose.
2. **The port's tile ids were lane-varying values.** `get_global_id(2)` and
   `get_local_id(1)` come from the lane payload, so every index, every `if` on a
   group class and the key loop itself were SIMD-16 control flow (169 join / 70
   goto) and every "scalar" load a 16-lane gather of one address. A
   `sub_group_broadcast` of lane 0 makes them uniform (`PORT_UNIFORM`, default
   on; `GGML_OPENCL_FA_PORT_UNIFORM=0` is the A/B): 32 join / 32 goto remain, the
   per-row table and mask bases leave the loop. A real defect, worth a few
   percent by the counts - not the factor.
3. **The counts do not explain the factor at all**: the port executes about as
   many instructions and as many sends a block as fa::Kern at 256. What differs
   is the bytes behind one phase, **the bias read**. Our table is f32 `[rows, 24,
   1,025]`: 4.1 kB a (row, head), each read once a call - 50 MB at q512, 201 MB at
   q2048 × kv3072. fa::Kern's is bf16, half of that. The operator's own
   measurement prices the reference's table at 319 / 627 / 843 us (with the
   table minus without), i.e. about 80-120 GB/s; twice the bytes at that rate is
   +320 / +630 / +840 us on the oracle's 533 / 1,457 / 1,909, and the card showed
   +390 / +1,200 / +1,750 (`inference` from two `measured-here` sets, the second
   one not valid as numbers). The walk is bound by the table's bytes, which no
   register mode changes.

So the named phase is the bias read, and it is not a loop the inline-vISA rule
could tighten: it is memory traffic. `GGML_OPENCL_FA_PORT_PROBE=nobias` builds the
kernel without any table read (wrong answers, named in the TAKEN line); its time
against the full kernel's is the table's cost a call, measured instead of
inferred.

## The decision this puts to the operator (not taken here)

The table is a rank-16 product: `table = pad(attn_rel_bias)[16 × 1,025] · R[16 ×
24 × rows]`. The reference materialises it (in bf16) and reads it; so do we (in
f32, written by a MUL_MAT that is itself 201 MB of traffic a layer call). The
kernel does not need it: a group's 16 biases for 8 rows are one more DPAS - the
a operand the tile's `R` (8 rows × 16), the b operand a transposed 2D block read
of 16 consecutive rows of the bin-reversed bias matrix (33 kB in all, cache
resident; the read's clamp gives the zero pad bin for far keys). That removes the
table's bytes from the attention *and* the MUL_MAT that writes them. It is a
deviation from the reference's mechanism, so it is asked, not done: the price of
keeping the table is what the no-bias probe measures; the price of the factored
form is f16 bias factors (the answer-level bar judges it), a CPU path for the op
that computes the same 16-term dot, and a general-path fallback (a gather a term)
for the one or two non-linear groups a tile meets. A half-width table instead
(f16) only pays if the MUL_MAT writes it directly; a cast would move more bytes
than it saves.

## Prediction for the next window (inference)

us a call at 256 GRF, the uniform ids in, the table unchanged: **q512 × kv1536
780-920, q2048 × kv2048 2,250-2,650, q2048 × kv3072 3,100-3,650** (a few percent
under the provisional rows; 128 GRF within 10 % of 256). With the no-bias probe:
**480-620 / 1,300-1,700 / 1,700-2,250**, i.e. at the oracle's level with its
table. If the probe lands there, finding 3 holds and the factored bias is the
lever; if the probe stays near the full kernel, the bytes are not the cause and
the score pass's ISA is the next thing to read.

## The card commands, in order {#commands3}

`T` = `<build>/bin/test-backend-ops`, `D` the OpenCL device; the build is a fresh
pin + `apply-series.sh` (the write-tree is in the commit message).

    # 1. the single case under the bounds check: 1 case, OK, the TAKEN line
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_BOUNDS=1 T -b D -o FLASH_ATTN_EXT -p "kv=1536,nb=512,.*port=1"
    # 2. the suite, knob on: 0 FAIL, the ten port=1 cases and the four port=2 twins RUN
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_BOUNDS=1 T -b D -o FLASH_ATTN_EXT
    #    knob off: the port=1 cases not supported (reason=knob-off), the port=2 twins run on today's kernels
    T -b D -o FLASH_ATTN_EXT
    # 3. the reds: each must FAIL every port=1 case
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_RED=1 T -b D -o FLASH_ATTN_EXT -p "port=1"
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_RED=2 T -b D -o FLASH_ATTN_EXT -p "port=1"
    # 4. perf on a quiet host, both register modes, then today's kernels on the twins
    for g in 256 128; do GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_GRF=$g T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=1"; done
    T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=2"
    # 5. the probe that prices the table (wrong answers by design; perf only)
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_PROBE=nobias T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=1"
    # 6. one run each: the varying ids, four tiles a work-group
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_UNIFORM=0 T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=1"
    GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_QTW=4     T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=1"

The offline gate on this kernel (`measured-here`, no device): 256 GRF `ocloc 7/7
variants` (default, prepass, no-skip, the two reds, varying ids, the no-bias
probe), each `grf 256 simd 16 scratch 0`; 128 GRF `ocloc 0/1`, `scratch 2048`.
CPU: `-p "port=[12]"` 14/14; `port_abi_check.py` 42 / 42.

# 1a, round 3: the bias without a table - a design, no code {#round3}

Design on paper. Nothing in this section is built; every number that is not
marked `measured-here` is `inference`. The operator approved the direction
(2026-11-24): leave the reference's mechanism where ours can be smarter.

## What the card said (the third card window, measured-here, B60, clean host, the round-2 commit)

Suite 7/7; RED=1 and RED=2 fail 7/7. us a call, window 1,024:

| shape | port 256 GRF | port 128 GRF | today's kernel (the `port=2` twin) | oracle 256 | port, no-bias probe |
|---|---|---|---|---|---|
| q512 × kv1536 | 746 | 876 | 2,263 | 533 | **392** |
| q2048 × kv2048 | 2,092 | 2,113 | 9,577 | 1,457 | **1,100** |
| q2048 × kv3072 | 2,926 | 2,654 | 12,645 | 1,909 | **1,630** |

The base loop is under the oracle with its table (392 / 1,100 / 1,630 against
533 / 1,457 / 1,909), and the bias read costs 354 / 992 / 1,296 us: the whole gap,
as round 2's finding 3 said. Round 2's prediction for the full kernel (780-920 /
2,250-2,650 / 3,100-3,650) was 5-10 % high; its probe prediction (480-620 /
1,300-1,700 / 1,700-2,250) was 15-25 % high.

## 1. The bias as one more DPAS a key group (arm A, "factored")

**The table is a rank-16 product** (`code`, `src/models/inkling2.cpp`, and the
export's lines 91 / 92 and 216): `table = ggml_mul_mat(ggml_pad(attn_rel_bias),
Rcur)`, with `attn_rel_bias` f32 `[16, 1024]` (a weight; line 216 is its PAD to
`[16, 1025]`, nb `[4, 64, …]`) and `Rcur` f32 `[16, 24, rows]` (nb `[4, 64, 1536]`).
So

    bias(row, head, bin) = sum over i < 16 of  B[i, bin] * R[i, head, row],   B[., 1024] = 0

and a 16-key group's biases for a tile's 8 rows are an 8 × 16 by 16 × 16 product:
exactly the shape of the kernel's DPAS (`M` 8 rows, `K` 16, `N` 16 lanes = keys).

**The a operand, `R` of the tile.** 8 rows × 16 halves, lane = factor `i`,
component = row: the same form as a Q chunk. Read once a tile, hoisted like Q:
one sub-group block read of 16 floats a row at `Rcur + (row·24 + head)·64 B`
(8 reads a tile, 512 B), converted to f16 in registers. 4 registers.

**The b operand, `B` for the group's 16 keys.** A transposed 2D block read, as
`KREAD`: 16 surface rows × 16 halves, lane = key. A linear group's keys have
distances `d0, d0-1, …, d0-15` (ascending key = descending bin), so the surface is
**the bias matrix bin-reversed**: f16, 32 B a row, row `y` holds bin `1024 - y`,
and the group reads rows `y0 = 1024 - d0` onwards. The surface carries 16 zero
rows in front and 16 rows behind (1,057 rows, 33.8 kB a layer), and the kernel
clamps `y0` to `[-16, 1025]`: a group wholly at or past the extent lands in zero
rows, one straddling it gets zeros for its far keys and bins for its near ones, a
group reaching into the future reads rows whose lanes the compare already hides.
No reliance on the hardware's edge clamp, and **no branch**: the three-way
`d0` test of today's score pass goes away.

**Where the surface comes from.** The graph hands the kernel the *weight*
`attn_rel_bias` itself; the backend builds the reversed f16 surface once a
weight (a cache keyed by the weight tensor, built by a 16 k-element kernel on
first use, bounds-checked like every other buffer). 24 layers × 33.8 kB = 0.8 MB.

**The DPAS.** One a group, two a 32-key block, on top of the 32 there are (+6 %),
and two more 2D loads against sixteen table block reads and their shuffles
removed. Its result must enter the score as `LOG2E · bias` beside
`scale_log2 · (q·k)`. Two forms; the first is the design, the second the fallback:

- *into S's accumulator*: `R` is pre-scaled once a tile by `1 / scale` (`√128`
  = 11.3), so `acc = R'·B + Σ q·k` and `score = scale_log2 · acc`. No extra
  accumulator, no extra multiply.
- *a separate accumulator*: 8 registers a group, live until the score pass, one
  `mad` a (row, group). Used if the pre-scale's rounding fails the bar below.

**The general path** (a group that is not class 1, or rows that are not linear:
a ring seam, a part-filled group): distances are not a run, so the bias is the
16-term dot a key, `Σ_i R[r][i] · B[bin(lane)][i]`: 16 gathers of a half a row,
128 a group. One or two groups a tile take it; priced at about the cost of one
ordinary block a tile (a few percent), counted on the card with the wrap cases.

**Registers, 256 / 128 GRF.** Added: `R` 4, the `B` read 8 (transient, as a K
read). Removed: the table run's temporaries and the shuffle. At 256 the kernel
has room (the gate decides: scratch must stay 0). At 128 it spills today (2,048
B) and will still; 128 stays selectable and unshipped. What changes the 128 / 256
picture is not registers: with the table's bytes gone the walk is no longer
memory-bound on a per-(row, head) stream, so the two modes should separate the
way the oracle's do, in favour of 256.

## 2. The sink

Today's graph (knob off) folds the sink logit `t(row, head)` into the table:
every bin, **the pad bin included**, holds `b - t`, and the op's sink is zero.
A row's attention is then

    p_j = exp(s_j + b_j - t) / (1 + Σ_k exp(s_k + b_k - t))        (b = 0 past the extent)

Multiply numerator and denominator by `exp(t)`:

    p_j = exp(s_j + b_j) / (exp(t) + Σ_k exp(s_k + b_k))

which is a softmax over the keys with the bias only, plus one extra term
`exp(t)` in the denominator. The kernel has exactly that since round 1: `m`
starts at `LOG2E · t`, `l` starts at 1 in lane 0, and every key's score is
`scale·q·k + b`. The pad bin needs no value: a far key's bias is 0 in the
unfolded form, which is what `b - t` with `b = 0` is in the folded one. So the
factored arm changes nothing about the sink: `t` stays `src[18]` (`sinks_tok`,
f32 `[24, rows]`, the MUL_MAT that produces it stays in the graph), and the
factors carry the bias alone. The sink cannot ride as a seventeenth factor (the
DPAS's `K` is 16 and all 16 are used). The card's RED=2 (the sink's term dropped)
stays the red for it.

## 3. Exactness against the table path

Not bit-exact, and it cannot be: the table path multiplies f32 by f32 in the
MUL_MAT; a DPAS multiplies f16 by f16 (exact in f32: 11 × 11 bits) and sums in
f32. The operands are what is rounded:

- `B` to f16 once: relative 2⁻¹¹ a factor value;
- `R` (or `R / scale`) to f16 once a tile: relative 2⁻¹¹;
- so `|Δbias| ≤ 2⁻¹⁰ · Σ_i |R_i| · |B_i|` for a (row, head, key), plus f32
  summation rounding (≤ 16 ulp of the largest term; with the shared accumulator,
  of the score). For a bias of a few nats made of terms of like size that is at
  most about 1e-2 nats and typically (errors uncorrelated) about 1e-3.
- **The pad bin and everything past the extent is exact**: the surface's zero
  rows give `Σ R_i · 0 = 0`, the table path's value. The 1,025-bin edge is the
  group straddling `d = 1023 | 1024`: lanes at `d ≤ 1023` read their bin's row,
  lanes at `d ≥ 1024` read a zero row, by the row index alone.
- For comparison, both paths already round `p` to f16 before `P·V` (a logit
  error of about 5e-4), and the table path on the conformant arm below rounds the
  *bias* to bf16 or f16.

**KL expectation.** A per-key logit perturbation of standard deviation σ moves a
row's attention by KL ≈ σ²/2: 5e-7 nats at σ = 1e-3. Carried through 24 layers
to the output this is far inside the bar (≤ 0.03 nats worse than the baseline
arm's mean KL, argmax agreement down ≤ 1 point); the expectation is a mean KL
difference below the card's own floor (0.136 nats per forward on the B60), i.e.
not resolvable. The bar is judged on the card, on the same window, against
today's arm.

## 4. The producer

With the knob off the graph is today's, byte for byte. With it on (a prompt
batch: flash attention, causal, standard window, more than 8 rows, one stream):

| node | today (knob off) | port, round 2 | **arm A** |
|---|---|---|---|
| `ggml_pad(attn_rel_bias)` | yes | yes | **no** |
| `table = ggml_mul_mat(…, Rcur)`, `[1025, 24, rows]` f32: 50 MB written at 512 rows, 201 MB at 2,048 | yes | yes | **no** |
| `ggml_sub(table, sink)` | yes | no | no |
| `ggml_cont(ggml_permute(table))` (a second copy of the table) | yes | no | no |
| `Rcur`, `sinks_tok`, the positions and classes | yes | yes | yes |

That is the rest of what the profile calls P1 (about 320 ms a
pass, `measured-here`, theirs): the table is not written at all. The op carries,
instead of `src[12]` (the table): `R` = `Rcur` as it is (f32 `[16, 24, rows]`,
nb `[4, 64, 1536]`, no copy) and `B` = the weight `attn_rel_bias` (f32
`[16, 1024]`); two new source slots and a flag in `op_params`, with the static
asserts 0193 already has for its own. `src[13]` (the bins) stays for the CPU.
The CPU's kernel computes the same 16-term dot from the same two sources (bin
from `src[13]`, 0 at the pad bin), so a declined call and the op's CPU reference
are the same attention; it is slow (16 multiplies a visible key) and it is the
fallback, not a serving path. The gate gets two rules more (`R`: f32, `ne0` 16,
nb0 4, a row's 16 floats contiguous; `B`: f32 `[16, ≥ 16]`, a weight), fed the
export's lines 91 / 92 (`Rcur` as the MUL_MAT's second source) and 216 (the
weight as the PAD's source), red first as before.

## 5. The conformant arm beside it (arm B, "table16")

The reference's mechanism at the reference's width: a materialised table of
half-width values `[rows][head][bins]`, read a run of 16 a (row, group).

- **Producer.** The graph is arm A's: the same `R` and `B`, no table MUL_MAT. The
  port writes the table itself, once a call, into a scratch: one kernel, `table16
  [row][head][bin] = Σ_i B[i, bin] · R[i, head, row]`, f32 arithmetic, stored at
  half width. 25 MB at 512 rows, 100 MB at 2,048 (against 50 / 201 MB f32 written
  by today's MUL_MAT). So both arms run on the same graph and the same cases, and
  the knob picks: `GGML_OPENCL_FA_PORT_BIAS=factored|table16` (and `table32` = the
  round-2 form, kept one release as the A/B).
- **Width.** bf16 is the reference's literal format (8 significand bits:
  `|Δb| ≤ 2⁻⁹·|b|`, about 8e-3 nats at |b| = 4); f16 is the same bytes with 11
  bits (`2⁻¹²·|b|`, 1e-3 nats). The design builds f16 and keeps bf16 as a
  define, so "conformant in format" and "conformant in mechanism" can both be
  timed; they read the same number of bytes.
- **Kernel.** Round 2's run read with a 16-half block (32 B) and the shuffle;
  the three-way `d0` test stays.
- **Exactness.** The sum is the MUL_MAT's (f32), then one rounding of the
  result: a bound on the bias itself, not on its terms. The pad bin is exactly
  0. Against the table32 path the only difference is that rounding.

## 6. Tests

| | arm A (factored) | arm B (table16) |
|---|---|---|
| gate (pure, CPU, export lines) | lines 222 / 223 with `R` from line 91 / 92 and `B` from line 216 ACCEPT; bends: `R` with `ne0` 8, a strided `R`, `B` of another type; red: the rule set of round 2, which has no factor sources, must refuse | the same sources; nothing more |
| red on the card (must FAIL) | `RED=3`: the `B` read one surface row off (every bias a bin off); and the no-bias probe as a *test* run must FAIL | `RED=3`: the run read one bin off |
| port cases (CPU reference = the factored CPU kernel) | the ten of round 2, plus: distances straddling the extent inside one group (`d0` = 1,024 … 1,039), a group wholly past it, a seam group and a mixed group (the general path's dot), `R` values at ±1e3 (the pre-scale) | the same cases |
| twin identity on the CPU | factored case against its table twin (the table built in f32 from the same factors): mask bytes identical, NMSE at the CPU's f16 floor (≤ 1e-5), **pad-bin rows compared exactly** | the same |
| bounds (`GGML_OPENCL_BOUNDS=1`) | `R`, the reversed surface with its 32 pad rows, every `y0` after the clamp | the table16 scratch |
| offline gate | 256 GRF N/N with scratch 0; the general path present | as round 2 |
| the model | KL against today's arm on the same card and window at ub 512 and ub 1024 (the bar of §3); **ub 1: the graph is today's, the logits must be bit-identical to the knob-off run** (a tripwire that the port touches no decode step); the needle; the acceptance task | the same |
| speed | op perf at both register modes, the twins, and pp t/s at ub 512 / 1024 / 2048 on the standing arm | the same |

**Prediction (inference), us a call at 256 GRF, window 1,024.** Arm A is the
no-bias probe plus two DPAS and two 2D loads on a block's 32 + 32 (+6 %) plus the
general path's group; arm B is the probe plus half the measured bias read, and
its producer launch is priced separately because it replaces a MUL_MAT that the
op timing never held.

| shape | probe (`measured-here`) | **arm A** | **arm B, the op** | arm B's table launch | oracle 256 |
|---|---|---|---|---|---|
| q512 × kv1536 | 392 | **410-460** | 560-640 | +150-300 | 533 |
| q2048 × kv2048 | 1,100 | **1,150-1,290** | 1,580-1,760 | +600-1,200 | 1,457 |
| q2048 × kv3072 | 1,630 | **1,700-1,900** | 2,250-2,500 | +600-1,200 | 1,909 |

128 GRF: arm A 10-25 % above its 256 column (the spill, Q re-read). ms a pass
(20 window layers and 4 global, pp4096), arm A at 256: **about 12 at ub 512,
21 at ub 1024, 48 at ub 2048**, and beside that the graph loses the table's
MUL_MAT (and, against the knob-off graph, the sub and the copy).

If arm A lands above 1.25 × the probe, the general path or the pre-scale's
separate accumulator is the first suspect, and the ISA of the score pass (now a
few dozen instructions a group) the first thing to read.

# 1a, round 4: the review of the design, and arm A revised on paper {#round4}

## The round-3 design against its review

An independent review read §round3 against the kernel. Claim by claim:

| round-3 claim | verdict |
|---|---|
| "a 16-key group's biases for 8 rows are one DPAS" | **wrong for 7 of the 8 rows.** The bin of (row r, key j) is `d0 + r - j` (the kernel's own `d0 = qpr[r] - gk0[gb]`), and a DPAS gives all 8 rows the same B column a lane. One DPAS serves one row |
| "into S's accumulator, R pre-scaled" | **impossible** once fixed: the product's lanes are bins, not keys |
| +2 DPAS, +2 loads a block; 410-460 / 1,150-1,290 / 1,700-1,900 us | **too low**; see the revised price below |
| the bound `2⁻¹⁰·Σ|R_i B_i|` for f16 factors | stands (worst case); but **the result-rounded bounds were a factor 2 low**: f16 is `2⁻¹¹·|b|`, bf16 `2⁻⁸·|b|` (half an ulp of an 11-bit and an 8-bit significand) |
| "ub 1: the logits must be bit-identical to the knob-off run" | **not a usable bar on this card**: the B60 is not bit-stable a forward. The bar is graph-export identity (the knob-on export at ub 1 equals the knob-off one line for line) plus KL against the CPU base |
| "a cache keyed by the weight tensor" | **rejected**: a pointer key outlives its buffer. The surface belongs in the weight's backend extra, freed with the buffer, guarded across contexts |
| "1,057 rows, 33.8 kB a layer" | **only for an extent of 1,024**: `attn_rel_bias` is `[16, n_swa]` on window layers and `[16, n_relative_extent]` on global ones; the size is `ne[1]` |
| the general path's gather | **needs its own bin clamp** (an empty cell's position is -1) and a bounds case |
| two new source slots, `GGML_MAX_SRC` 22 | **not needed**: r takes the table's slot 12 (there is no table), b the spare slot 19; `GGML_MAX_SRC` stays 20 |
| the sink identity, the scale, knob-off identity | passed |

## Arm A revised (paper only; nothing of arm A is built)

**The linear path.** For a tile (8 consecutive rows, first position `q0p`) and a
block whose 32 keys are one run from position `k0`, the bins needed are
`d00 - 31 … d00 + 7` with `d00 = q0p - k0`: 39 consecutive bins. So:

1. `G = R·B` for 48 bins: three DPAS, each `a` = the tile's `R` (8 rows × 16
   factors, held in 4 registers), `b` = a transposed 2D read of 16 surface rows
   (lane = bin), into three accumulators of 8 rows × 16 bins (24 registers,
   transient). The surface is the bias matrix **bin-reversed**, f16, 32 B a
   bin, with 48 zero rows on the far side of bin `E - 1` (the pad bin and
   everything past the extent are then zero by the row index) and 48 rows on
   the near side of bin 0 (negative bins = future keys, hidden by the compare); the
   first row read is clamped into that range, so no read depends on the
   hardware's edge clamp. Size `(E + 96)·32 B`, E from `attn_rel_bias->ne[1]`.
2. For a (row r, group gb): lane j's bias is `G_r[31 + r - 16·gb - j]`, a run of
   16 bins that crosses two accumulators: one two-register lane shift
   (`intel_sub_group_shuffle_down(G_r[c], G_r[c+1], delta)`, delta uniform), 16 a block.
3. `score = scale_log2·(q·k) + LOG2E·bias`: one multiply-add a (row, group), 16 a
   block, in the score pass that exists (which loses its three-way `d0` test and
   its table reads).

When a block's two groups are linear but not one run (a seam exactly between
them), each group is its own 23-bin span: two DPAS a group. The general path
(a mixed group, non-linear rows): the 16-term dot a key, 16 gathers a row, with
the bin clamped to `[0, E]` first (an empty cell's -1 must not index the surface)
and a bounds case that drives it.

**Price a block** (against the no-bias kernel's 32 DPAS, 32 2D loads): +3 DPAS,
+3 2D loads, 16 two-register lane shifts, 16 multiply-adds, 24 more registers
live through the score pass. The reviewer's estimate with that work priced:
**450-510 / 1,270-1,430 / 1,880-2,120 us**, i.e. at or just under the oracle
(533 / 1,457 / 1,909), not far under it as round 3 said. Because an estimate is
what failed last time, the design asks for a **probe** before any arm A code:
the no-bias kernel plus this work on stand-in data (three transposed 2D reads of
16 rows from a cache-resident surface, three DPAS, and a lane shift and a
multiply-add a (row, group), their sum entering the score times a run-time
zero). Its answers are the no-bias kernel's (wrong by design); its time is arm
A's price before arm A exists. `intel_sub_group_shuffle2` does not exist in this
compiler (the offline gate refused it); the two-register shift is
`intel_sub_group_shuffle_down`, which shifts but does not reverse, so the surface
is stored **bin-reversed** after all (a DPAS's lanes are then descending bins,
which is ascending keys) and step 2 is one shift a (row, group).

**Exactness** (A = `Σ_i |R_i·B_i|`, b the bias, nats):

| pair | worst case | typical |
|---|---|---|
| arm A (f16 factors) against the f32 table | `2⁻¹⁰·A` | about 5e-4 |
| a bf16 table against the f32 table | `2⁻⁸·|b|` = 1.6e-2 at |b| = 4 | about 4e-3 |
| a f16 table against the f32 table | `2⁻¹¹·|b|` = 2e-3 at |b| = 4 | about 5e-4 |
| arm A against a bf16 table | about 2e-2 | about 4e-3 |

Whether arm A's bound is small depends on `A / |b|` on the real model
(cancellation among the 16 terms makes A large against b). A CPU statistic over the factor path settles it on the real model before arm A
is built.

**Lifetime of the surface.** Built on first use into the weight tensor's backend
extra (one more plane beside the weight's own data), released when the weight's
buffer is released, created under the backend's lock so two contexts of one
model build it once. No table keyed by a pointer. A weight whose buffer is not
this backend's (or is rewritten: a LoRA merge) has no surface and the op is
declined, with a DOWNGRADE line. Tests: the cases must prove **device execution**
(a gate that needs a weight would decline a test's plain tensor to the CPU and
read green: the cases mark the matrix as a weight and the run counts executed
cases and the TAKEN line); red: overwrite B after first use with the
invalidation disabled - it must FAIL.

**ub 1.** The port's graph needs more than 8 rows, so ub 1 is today's graph. The
bar: the graph export at ub 1 with the knob on is identical to the knob-off
export, and KL against the CPU base is inside the card's own band.

**Sources.** r in the table's slot 12, b in the spare slot 19, a flag value of its
own; `GGML_MAX_SRC` stays 20.

**Arm B** (the half-width table written by the port from the same factors) is
the review's "sound, build first"; it follows on the rebased branch, as a change
of its own.


# 1a on the development base: what ran on the card, and the review's should-fixes {#dev}

The branch is rebased onto `development` (patch 0187, the transposing copy, is in
the series beside the port's 0193 / 0194 / 0198 / 0199); the four patches are
regenerated against that series.

## What ran on the card (measured-here, the card host, B60 at its 165 W cap)

**The op** (the round-2 kernel, a clean host; us a call, window 1,024):

| shape | port 256 GRF | port 128 GRF | today's kernel (the twin) | oracle 256 | no-bias probe |
|---|---|---|---|---|---|
| q512 × kv1536 | 746 | 876 | 2,263 | 533 | 392 |
| q2048 × kv2048 | 2,092 | 2,113 | 9,577 | 1,457 | 1,100 |
| q2048 × kv3072 | 2,926 | 2,654 | 12,645 | 1,909 | 1,630 |

Suite: every port case OK; RED=1 and RED=2 fail every case.

**The model** (Inkling 2 Mini, pp4096, three interleaved rounds, t/s, the port
off / on):

| ub | off | on | |
|---|---|---|---|
| 512 | 720.4 | 906.7 | +25.9 % |
| 1024 | 763.6 | 974.0 | +27.6 % |
| 2048 | 718.0 | 981.2 | +36.7 % |

Answer level, ub 1024 against the CPU base: mean KL 0.001917 (off) → 0.001965
(on), top p 98.40 → 98.47: inside the bar (≤ 0.03 nats worse, top p down ≤ 1
point). A ub 1 run is identical with the knob on and off, which is **no evidence
for the port**: its graph needs more than 8 rows, so at ub 1 the port serves
nothing. The evidence is ub 1024 and the op suite. The TAKEN line was printed.
Those runs were on the branch before this rebase; the runs on this tree are in
§card-final below.

## The should-fixes of the round-2 review

1. **An unaligned K/V base could still abort at launch.** `supports_op` looked at
   the placed offset only when the tensor was already placed, and the launch
   aborted otherwise. Now the refusal is the gate's alone, a pure function of the
   op: the K/V strides, the view offset (`% 64`) and the backend's buffer
   alignment (`% 64`). A placed offset is the buffer's (a multiple of that
   alignment, by the allocator) plus the view's, so the launch asserts it and
   refuses nothing. The same for the work-group: the gate bounds `16 · G` (one
   sub-group a head of a kv head's group) by the device's work-group, and
   `supports_op` asks the built kernel's own limit; the launch asserts. Gate
   test: a V view offset of 32, a K view offset of 4,112, a K view 512 rows in
   (accepted), a 32-lane work-group, 24 heads on one kv head.
2. **The linear path assumed the pad bin is zero.** A group wholly at or past
   the extent read nothing and added 0. It now adds the row's pad bin, read once
   a tile (8 scalar loads), so the kernel is right for any table; the model's
   unfolded table has 0 there. `GGML_OPENCL_FA_PORT_RED=4` builds the old
   assumption and must FAIL the new case: 2,200 keys, no window, a pad bin of
   2.5 (`pad_bias=2.5`), with its twin for today's kernels.
3. **The record** is this section.

## Without a device, on this tree (measured-here, the recipe host)

- The gate test on the graph export's lines 220-223 of the three files: red (the
  contiguity rule) rc 1, 6 × `refuse layout`; green rc 0, 24 ACCEPT, 174 refusals,
  the five new bends among them.
- The offline gate, bmg-g21: 256 GRF `ocloc 8/8 variants` (default, prepass,
  no-skip, RED 1 / 2 / 4, the no-bias probe, varying ids), each `grf 256 simd 16
  scratch 0`. **128 GRF: `ocloc 0/1`, `scratch 4096`** - it builds and is
  selectable for timing, it does not pass the gate, and the pad read made it
  worse (2,048 B before). It was slower than or equal to 256 on the card and is
  not the default; a spill-free 128 build would need the 8-row tile's output
  accumulator (64 registers) cut, which is another kernel.
- `GGML_TEST_FA_PORT_TWINS=1` on the CPU: 14 pairs, the mask bytes identical,
  NMSE ≤ 4.4e-6 (the pad case the largest).
- `test-backend-ops -b CPU -o FLASH_ATTN_EXT -p "port=[12]"`: 16/16.
- `port_abi_check.py`: 42 / 42.

## The card commands for this tree

`T` = `<build>/bin/test-backend-ops`, `D` the OpenCL device, `P` =
`GGML_OPENCL_FA_PORT=1`.

    P GGML_OPENCL_BOUNDS=1 T -b D -o FLASH_ATTN_EXT -p "kv=1536,nb=512,.*port=1"     # 1 case, OK, the TAKEN line
    P GGML_OPENCL_BOUNDS=1 T -b D -o FLASH_ATTN_EXT                                  # 0 FAIL; the eleven port=1 cases RUN
    T -b D -o FLASH_ATTN_EXT                                                          # knob off: port=1 not supported, the twins run
    for r in 1 2; do P GGML_OPENCL_FA_PORT_RED=$r T -b D -o FLASH_ATTN_EXT -p "port=1"; done   # each FAILs every case
    P GGML_OPENCL_FA_PORT_RED=4 T -b D -o FLASH_ATTN_EXT -p "pad_bias=2.5.*|port=1.*pad_bias=2.5"   # must FAIL the pad case
    for g in 256 128; do P GGML_OPENCL_FA_PORT_GRF=$g T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=1"; done
    T perf -b D -o FLASH_ATTN_EXT -p "n_bins=1025.*port=2"

Expected against the round-2 kernel: the same times within the run-to-run
spread (the pad read is 8 loads a tile), the same answers.

## The card's abort on the short cases, and one decision for both sides {#route}

The card (measured-here, the card host, B60) aborted the suite at the eighth
port case, 1,088 keys × 64 rows: `port=declined reason=decode`, then "a call
supports_op accepted is refused at launch". The same abort ended the earlier
suite runs, so the cases after it (1,040 × 20, 160 × 12, the pad pair, the twins)
had never run on a card.

**Cause** (`code`, `ggml-opencl.cpp`, `ggml_cl_flash_attn`): the dispatch splits a
9 to 64-row call into blocks of 8 and re-enters itself with stack copies of the
op (the row blocks of the verify path), and that branch sat ahead of the port's.
A short port call therefore reached the port as 8-row blocks that still carried
its sources; the launch ran the gate a second time on a block and got `decode`
for an op `supports_op` had accepted whole. (A block would also have been wrong
to serve: its table, sink and positions were not cut with it.)

**Fix.** One function, `ggml_cl_port_decide` (the pure gate on the op, then the
kernel and its work-group), is all `supports_op` asks and all the launch
asserts. The dispatch takes a call that carries the port's sources first, before
any other branch, and hands the whole op to `ggml_cl_flash_attn_port`. The split's
predicate is a pure function in `fa_port_gate.h`, shared with the test.

**The test, red first** (`measured-here`, the recipe host, no device):
`GGML_TEST_FA_PORT_DECISIONS=1 test-backend-ops -b CPU -o FLASH_ATTN_EXT` puts
every port eval case's op through the `supports_op` decision and the launch-time
decision (the same gate, on the op as the launch is handed it).
With `GGML_TEST_FA_PORT_ROUTE_RED=1` (the dispatch order before the fix): rc 1,
four cases FAIL - 1,088 × 64, 1,040 × 20, 160 × 12 and the pad case 2,200 × 24,
each `supports_op ACCEPT | launch refuse decode`. Without it: rc 0, all eleven
agree. The gate test on the export's lines shows the same on the model's layout
at 64 rows. It also asserts the case counts a window must see:

| class | cases | knob on | knob unset |
|---|---|---|---|
| `port=1` | 11 | RUN 11, not supported 0 | RUN 0, not supported 11 |
| of them `pad_bias=2.5` | 1 | RUN 1 | not supported 1 |
| `port=2`, `pad_bias=0` (twins, today's kernels) | 4 | RUN 4 | RUN 4 |
| `port=2`, `pad_bias=2.5` (the pad's twin) | 1 | not supported 1 | not supported 1 |

The twins run on today's indexed-bias dispatch. The pad's twin (2,200 keys × 24
rows) does not: that dispatch declines an indexed bias on 9 to 64 rows
(`reason=row-blocks`), and the card (`measured-here`, the card host) reports it
not supported: 4 twins run. An earlier form of this table said 5; it was wrong.
On the CPU the pad's twin is still shown to be the pad case's attention. Also on this tree: the
gate test red rc 1 / green rc 0 (30 ACCEPT, 180 refusals), the offline gate at
256 GRF `ocloc 8/8 variants` with scratch 0, the twins on the CPU 14 pairs OK,
`-p "port=[12]"` 16/16. Not run: any of it on a device.

## The card on the rebased tree, and the narrow review's three lows {#card-final}

**What ran** (measured-here, the card host, B60 at its 165 W cap, the tree with
the port taken first and patch 0187 on both arms):

- The op suite completes with the knob on (3,190 of 3,190) and off (3,179 of
  3,179). The port's eleven cases run with the knob and are "not supported"
  without it; the pad case runs; the four `pad_bias=0` twins run. RED=1 fails
  11 of 11, RED=2 11 of 11, RED=4 the pad case.
- Knob unset against the development build, on three models: pp inside the
  run-to-run spread, KL 0, top p 100 %: the knob-off dispatch is today's.
- Op times as the round-2 kernel's: the pad read costs nothing measurable.
- The model, pp4096, t/s, the port off / on:

  | ub | off | on | |
  |---|---|---|---|
  | 512 | 769.2 | 909.8 | +18.3 % |
  | 1024 | 816.0 | 973.9 | +19.4 % |
  | 2048 | 763.9 | 980.8 | +28.4 % |
  | 4096 | 749.5 | 975.7 | +30.2 % |

  (The off arm is faster than in the first model run above because 0187 is in
  it; the on arm is the same.)
- Answer level, ub 1024 against the CPU base: mean KL 0.001917 (off) → 0.001965
  (on), top p 98.40 → 98.47 %: inside the bar. ub 1 does not exercise the port.

The changes below came after that run and are host-side only (a log line, a
wider refusal, a cached query); the kernel file is the one that ran.

**The three lows of the narrow review.**

1. *The launch abort printed only the reason.* It now logs the type, `ne`, `nb`
   and view offset of q, k, v, mask, dst, the table, the sinks and the positions
   before it aborts.
2. *`fa_port_op_paged` looked at three of the paged form's seven source slots.*
   It now refuses an op that names any of them (the page table, its plan and tag,
   the ring K/V, the host K/V; `reason=paged`): the port reads K/V in place from
   `src[1]` / `src[2]` and nothing else. Red first (`measured-here`, the recipe
   host): the gate test built with `-DFA_PORT_GATE_RED_PAGED` (the three-slot
   form) fails on slots 6, 7, 9 and 10 of each prompt line; green refuses all
   seven.
3. *`ggml_cl_port_decide` builds the kernel lazily and asked the work-group a
   call.* Not moved to device init: this backend builds its kernels on first use
   throughout, and an init-time build would compile the port for every process
   that sets the knob whether or not a port call ever arrives. Instead the
   reason it is harmless is made true by construction and written at the
   function: the kernel is built at most once a device (a failure is remembered
   like a success), from one source with options read once a process, and its
   work-group limit is asked at that build and kept in the context. Every call
   after the first, at `supports_op` or at the launch, reads two fields, so a
   device's first answer is its answer for the process.

## The final review's points {#final}

- **Which layers get the port's graph.** With the knob set and a GPU backend
  that knows the indexed bias but not the port's sources, the model would have
  handed it the port's table (`[n_bins, n_head, rows]`, the bias only) to read
  as its own. The model now builds the port's graph only for a layer whose
  backend **declares** that it reads the port's sources: it answers the name
  `ggml_backend_flash_attn_port_sources` through its registry's
  `get_proc_address` (`fa_port_gate.h`, `fa_port_layer_attaches`). No backend
  is named. `supports_op` alone cannot be that test: an unaware backend's "yes"
  is the hazard. Absent means refused: another GPU backend, a remote one, an
  older build, and a layer on the CPU all get today's graph and one
  `DOWNGRADE src=llama op=FLASH_ATTN port=off reason=layer-backend` line, so a
  CPU-only run with the knob set is the run without it (§guard-tests). The
  CPU's kernel still reads the port's table and `src[18]`: it serves an op the
  OpenCL gate declines on a layer that is the port's.
  Red first (`measured-here`, the recipe host): `GGML_TEST_FA_PORT_GUARD=1
  test-backend-ops -b CPU -o FLASH_ATTN_EXT` with mock registries;
  with `GGML_TEST_FA_PORT_GUARD_RED=1` (the form before the guard) the unaware
  GPU backend gets the sources ATTACHED and the test fails; green: not attached
  for it and for a layer with no device, attached for a declaring backend.
- **The knob-off graph has no tensor of the port's.** The eight position and
  class inputs are created only with the knob set; unset, the graph is today's
  node for node.
- **The launch** runs the decision before it reads any tensor of the op.
- **The gate test's inputs** are in the repository:
  `fixtures/inkling-ub{512,1024,2048}.txt`, the graph exports (test-export-graph-ops
  on the CPU, context 4,096, flash attention on) the test reads by line number.
- **The struct growth**: `GGML_MAX_SRC` 14 → 20 and `GGML_MAX_OP_PARAMS` 64 →
  80 add 64 bytes to every tensor, with the knob or without; it is in the
  CHANGELOG entry and in `contrib/llama.cpp/README.md`.
- **The reference** is listed in `THIRD_PARTY.md` (it was claimed above and
  missing at this branch's base).

## The layer guard, tested {#guard-tests}

Absent means refused, for every layer: the port's graph is built only where the
layer's backend declares the port's sources. The first form of the guard exempted
a layer without a device; that exemption is gone (a CPU layer's device is a
device whose registry declares nothing, so it never had the port's graph under
the guard anyway, and now no case is argued instead of tested).

1. **Default absent = refused, on the real graph builder.**
   `guard_check.sh <bin dir> <model> <text> <out dir>` runs the model's own graph
   builder (llama-perplexity, Inkling 2 Mini, batches of 64 rows: the port's
   shape) three times on the CPU - a backend that does not declare the port's
   sources, as an RPC, SYCL, Vulkan or CUDA layer or an older OpenCL build would
   not: the knob unset, the knob set, and the knob set with
   `GGML_OPENCL_FA_PORT_RED=5` (the form before the guard). `GGML_OPENCL_FA_PORT_TRACE=1`
   logs each layer's decision. Result (`measured-here`, the recipe
   host, the full Inkling 2 Mini GGUF, not a tiny model: none exists for this
   architecture): with the knob, **0 of 48 prompt-batch layers** carry the
   port's sources and the DOWNGRADE line is printed; with the red, **48 of 48**
   do. The guard is what keeps them off. (The DOWNGRADE line is printed on the
   first few graph builds, not once: a context's first builds run with the log
   off, and a once-only line was lost there - found by this check.)
   The mock-registry test (`GGML_TEST_FA_PORT_GUARD=1`) is the same rule on stand-in
   devices: red rc 1 (the undeclaring backend ATTACHED), green rc 0.
2. **The CPU run with the knob is the run without it.** In the same check the
   knob-set run's logits are compared with the knob-unset run's by
   llama-perplexity's own KL statistics. The saved logits are
   quantised, so a run against itself does not read as KL 0; the check therefore
   runs the knob-unset model twice (`ctrl`) and requires the knob-set run's whole
   statistics block to be `ctrl`'s line for line. Result: 40 lines identical
   (mean KL 0.000002 ± 0.000001 in both). For contrast the red run, where the CPU
   serves the port's graph, reads mean KL 0.007141 ± 0.001134, top p 98.82 %
   against base: inside the answer bar, and not the same run - which is why the
   CPU's layers get today's graph rather than an argued exemption.
3. **The mixed case** (some layers on OpenCL, the rest on the CPU). Each layer
   decides for itself (`model.dev_layer(il)`), and a layer that is not the port's
   references none of the port's tensors: its op has no positions, classes or
   per-query sink, and its table is today's folded one. The position and class
   inputs are shared among the port's layers only (one set a KV cache). This host
   has no OpenCL device, so the mixed graph is **not run here**; the same script
   with a layer count runs it on a card host and prints the per-layer table:

       guard_check.sh <bin dir> <model> <text> <out dir> 12

   It passes when no layer on the CPU carries the port's sources; the layers on
   the card must show `sources=attached`.

## A refused op keeps today's graph; the scheduler's table {#refused}

The delta review found the remaining hole: an op with the port's sources that the
layer's backend refuses (8 rows or fewer, a K/V type or layout the gate does not
cover) was moved by the scheduler to the CPU **with the sources on it** - the
same attention, not today's bits, and on the CPU.

**The fix, on the model's side.** `build_attn_mha` attaches the port's sources and
then asks the layer's backend - the one that declared them - its own
`supports_op` for exactly this op, which is the port's one decision function
(`ggml_cl_port_decide`: the pure gate on the op's shapes and strides, then the
device's two cached facts). A refusal takes the sources off again and gives the
op today's table (`ggml_flash_attn_ext_drop_port_sources`; the model hands the
folded table along for that), after which the op is today's op in every respect,
dense fallback included. So an op with the port's sources exists only on the
backend that accepted it. One `DOWNGRADE src=llama op=FLASH_ATTN port=off
reason=op-refused` line a refused layer, the first few times.

**Tests** (`measured-here`, the recipe host, no device):

- `GGML_TEST_FA_PORT_REFUSED=1 test-backend-ops -b CPU -o FLASH_ATTN_EXT`: three
  accepted shapes (512, 12 and 9 rows) keep the sources; three refused ones (8
  rows, 1 row, a q8_0 K/V cache) end as today's op - no position, class or sink
  source, no window, today's table. Red (`GGML_TEST_FA_PORT_REFUSED_RED=1`, the
  graph builder before the drop): rc 1, the three refused shapes still carry the
  sources. Green: rc 0.
- `guard_check.sh` now reads **the scheduler's own node list**
  (`GGML_SCHED_DEBUG=2`): one row a FLASH_ATTN node with the backend it ran on
  and whether it carries the port's sources, for a prompt batch and for a decode
  step, and exits non-zero if any node that ran on the CPU carries them. On this
  host (every layer on the CPU, the full GGUF): 48 nodes in the prompt batch and
  48 in the decode step, all on the CPU, none with the sources; with the red
  (`GGML_OPENCL_FA_PORT_RED=5`) 48 nodes run on the CPU with them and the rule
  breaks; the knob-set run's statistics are the control's line for line (34
  lines). PASS.
- **Not run here**: the path where a declaring backend refuses an op in a real
  graph needs a card. `guard_sweep.sh` is that confirmation: 71 batch shapes
  (tails of 1 to 512 rows at ub 512, tails at ub 1024 and 2048, each alone and
  after earlier context, and micro-batches of 2 to 8), per case the number of
  FLASH_ATTN nodes the scheduler ran on the CPU with the port's sources, which
  must be 0 everywhere:

      guard_sweep.sh <bin dir> <model> <text of 8,200 tokens or more> <out dir> 99

  and `guard_check.sh <bin dir> <model> <text> <out dir> 12` for layers split
  between the card and the CPU.

## The builder's step as one function, and its unit {#settle}

What `build_attn_mha` does with an op it has just given the port's sources is one
function, `fa_port_settle` (`fa_port_gate.h`): the op keeps them only if the
scheduler has a backend for the layer's device (otherwise the op would run on the
CPU fallback) **and** that backend's `supports_op` accepts this op; else
`ggml_flash_attn_ext_drop_port_sources` makes it today's op (no port source,
window 0, today's table). The refusal line's counter stops at its cap.

`GGML_TEST_FA_PORT_SETTLE=1 test-backend-ops -b CPU -o FLASH_ATTN_EXT` calls that
function with a mock backend that declares the port's sources and answers
`supports_op` with the port's gate (`measured-here`, the recipe host): 512 and 9
rows on the layer's backend keep the sources (window 64 kept); 8 rows and a q8_0
K/V cache lose them; 512 rows with no scheduler backend for the layer lose them;
each dropped op has window 0. Red (`GGML_TEST_FA_PORT_SETTLE_RED=1`, the builder
before the step): rc 1, the three dropped rows still carry the sources. Green:
rc 0. The refused-shapes unit checks the window too.

**The sweep, run before it goes to a card.** Its first form never ran: the case
name reached llama-perplexity as an argument, and it set `-b` without `-ub`. Both
are fixed, a case that does not run stops the sweep at once, and the last line
counts the cases that ran. A dry run on the recipe host (`measured-here`, the full
GGUF, every layer on the CPU, under the host's model lock; the lines of two
runs of 5 cases each, the second of which ended `guard sweep: PASS: 5 of 5 ran,
0 hits`):

    ub512-tail1-alone:           n_ubatch 1,    n_ctx=1,    batch_size=1,    rows seen 1        | 720 FLASH_ATTN nodes, 0 hits
    ub512-tail2-alone:           n_ubatch 2,    n_ctx=2,    batch_size=2,    rows seen 1 2      | 768, 0 hits
    ub512-tail9-alone:           n_ubatch 9,    n_ctx=9,    batch_size=9,    rows seen 1 9      | 768, 0 hits
    ub512-tail65-alone:          n_ubatch 65,   n_ctx=65,   batch_size=65,   rows seen 1 65     | 768, 0 hits
    ub512-tail65-after-context:  n_ubatch 512,  n_ctx=577,  batch_size=512,  rows seen 1 65 512 | 816, 0 hits
    ub1024-tail9-after-context:  n_ubatch 1024, n_ctx=1033, batch_size=1024, rows seen 1 9 1024 | 816, 0 hits
    drafter-ub2:                 n_ubatch 2,    n_ctx=32,   batch_size=2,    rows seen 1 2      | 864, 0 hits

and its red, the same cases with `GGML_OPENCL_FA_PORT_RED=5` (the model without
its guard): `ub512-tail9-alone` 240 hits, `ub512-tail65-after-context` 288 hits,
exit 1. An "alone" case runs with `-b <tail>`: with the full ub llama-perplexity
packs `n_batch / n_ctx` sequences into a batch, and the 9-token case became a
batch of 504 rows (seen in the first dry run). A context of 1 or 2 tokens runs
too, so no case is expected not to run.

# The port on a q8_0 K/V cache: design and CPU tests (the card's results are in §q8-card) {#q8}

Patches `0199q1` (kernel, gate, dispatch) and `0199q2` (tests). The same knob,
`GGML_OPENCL_FA_PORT=1`; unset, the dispatch is today's. This section is the state
before the card run and is kept as written, its prediction included; §q8-card has
what the card said, and where this section was wrong. **Nothing of this had
run on a device.** Every number below is `code` (read off the source or the
compiled ISA), `measured-here` on the recipe host (no device: the CPU backend,
ocloc), or `inference`, and says which.

## What was handed over

Nothing: no work in progress and no state note existed for this item. The base
is `development` with the port as §card-final describes it. Its three claims
this work rests on were checked against the code and a fresh export
(`measured-here`): the gate refuses a q8_0 cache (`kv-type`, before any layout
rule); the export's prompt lines are 222 / 223; the model's f16 K/V views are
`[128, n_kv, 8]`, nb `[2, 2048, 256]`. All three hold. The f16 fixtures were
exported with f16 KV, so they say nothing about q8_0 strides.

## Why (the numbers, `measured-here`, the card host, B60 at 165 W)

The Inkling units serve q8_0 KV. There the knob changes nothing: pp4096 ub 1024
is 816.3 t/s off and 816.6 on, 7 refusals logged. At f16 KV the port gives 974,
and f16 KV does not fit the units' 262,144 context (the load-time spill guard:
8,516 MiB of context against 4,526 at q8_0). So +19 % is the ceiling of this
item, measured at f16.

## What exists for a q8_0 cache (`code`)

- **This backend today** (`flash_attn_dpas.cl`, `load8`): a prompt's K / V tiles
  are staged in local memory as f16; for q8_0 the staging load is
  `f16(float(int8) * d)`, a block's 34 bytes = an f16 scale `d` and 32 codes. A
  second form (`flash_attn_kv_to_f16`) converts 16,384 keys at a time into an
  f16 buffer and carries the softmax between blocks.
- **The reference** (trellis-serve, the vendored tree's source): `fa::Kern` is f16 only
  (`prefill_attn` checks `kHalf` for q, k and v). Its Inkling binding
  (`attention_prefill_esimd`) hands the kernel `k.to(float16).contiguous()`: a
  staged f16 copy of the call's K and V, every call. Its dense-model path over an
  fp8 cache (`fp8kv_prefill.py`) stages too, 32,768 keys a block, and merges the
  blocks' outputs by their log-sum-exp. Neither reads a quantized cache in the
  kernel.

## The decision: dequantize in the kernel, stage nothing

**A deviation from the reference, which stages.** The reason is bytes, and the
operator decides whether it holds:

| | bytes a call | at the SWA ring (2,048 keys) | at a global layer, 262,144 keys |
|---|---|---|---|
| staged f16 copy (the reference) | 2 × n_kv × 8 × 256 B written, then read | 8.4 MB | 1,074 MB |
| in the kernel (this patch) | 0 | 0 | 0 |

The staged copy of one global layer at the units' context is a quarter of the
3,990 MiB the spill guard already refuses for f16 KV, allocated beside a cache
that fills the card; staging it in key blocks needs the softmax carried between
launches, which the port does not have. In the kernel the K/V bytes a tile reads
also drop from 256 to 136 a (key, head). What the staged form would have for it:
the kernel stays the measured f16 one, at the price of two conversion launches a
call (`inference`: 0.1 to 0.3 ms at 2,048 keys, i.e. about 965 t/s at pp4096
ub 1024 where this patch predicts 953). It is the fallback if the card refuses
this kernel, and it is not built.

## The read path (`code`: `flash_attn_port.cl`, `-DPORT_KV8=1`)

A (key, kv head) is 136 bytes = 34 dwords = four blocks of `[d: f16][32 × int8]`.
The model's row is 8 heads × 136 = 1,088 bytes, so a head starts at `kvh × 136`:
a multiple of 4, not of 64.

- **The surface.** The base is the head's first byte rounded down to 64, the
  remainder (0..60) goes into the x coordinate. Width `kx + 136`, the pitch the
  row's (1,088), the height `n_kv`.
- **K: five transposed dword reads a 16-key group** (lane = key; dwords 0, 8, 16,
  24 and 26 of the head: the last overlaps so that none leaves the head's bytes)
  against eight for f16. Scales: the low short of dwords 0 and 17, the high short
  of dwords 8 and 25. Blocks 1 and 3 have their codes on dwords; blocks 0 and 2
  start 2 bytes off, so their codes 0, 1, 30, 31 are the halves of two dwords,
  spliced into one (3 instructions a block).
- **V: transformed byte reads on the 4-byte grid** (lane = byte column, 32 key
  rows = both key groups; the f16 build needs two short reads for the same 16
  dims). The extension defines the 8-bit read only at a first coordinate that is a
  multiple of 4, and the codes of blocks 0 and 2 start at bytes 2 and 70. So an
  odd block is read at its codes 0 and 16 (bytes 36, 52, 104, 120), an even block
  at its code 2 and 18 (bytes 4, 20, 72, 88): the second read ends in the next
  block's scale, and those two lanes take the block's codes 0 and 1 from a third
  read at the block's first byte (lanes 2, 3, by a lane shuffle). Ten reads a
  32-key block. A lane is then not dim `16 c + lane`; the output store has the
  map (`KV8_ODIM`). The scales come by one 16-bit gather a (key group, block).
  The review of the first form found this: it read at `34 b + 2`, 2 mod 4 for half
  of the V reads, which is undefined by the extension's text.
- **The extension's stated limits** (`cl_intel_subgroup_2d_block_io`, "behavior is
  undefined unless"): the base on 64 bytes (kept: rounded down); the first
  coordinate a multiple of 4 for 8-bit data (kept, above; K's reads are dwords);
  a width of 64 to 2^24 bytes and a multiple of 4 (kept: 136 to 196); a height of
  1 to 2^24 rows (kept: `n_kv`, which the gate bounds below 2^24); a pitch not
  below the width and a multiple of 16 (the gate). All are kept. One thing the
  extension leaves undefined is used: a 32-row read whose last rows lie past the
  surface's height (`n_kv` not a multiple of 32, e.g. the 1,040-key case). spec:
  undefined; B60 `measured-here`: the rows read as zeros, and the kernel gives
  those keys no weight whatever they read (the case passes at nmse 2e-6).
- **Codes to f16 without a conversion.** `convert_half16(char16)` on these
  layouts compiled to 73 to 91 moves a 16-code operand (`measured-here`, the
  first form's ISA). Instead: a code's byte with its top bit flipped is
  `code + 128`, and `0x6400 | x` is the f16 of `1024 + x`, so
  `(w & 0x00FF00FF) ^ 0x64806480` turns a dword's bytes 0 and 2 into two f16 of
  value `1152 + code`, and the same after `>> 8` its bytes 1 and 3: five dword
  operations for 16 codes. The 1152 is taken out by starting the accumulator at
  `-1152 × sum` of the other operand, the sum by the DPAS itself on sixteen 1.0h.
  The halves come out as (bytes 0, 2 of each dword), then (bytes 1, 3): the other
  operand takes that order - Q once a tile (read by index instead of by block
  read), P by 16 lane shuffles a block.
- **The DPAS inputs and exactness.** f16 × f16 into f32, as before; an int8 DPAS
  is not used (it would need Q in int8, which is what the CPU reference does and
  costs it 2e-6 NMSE; and P in 8 bits, which loses the softmax's tail).
  - S: `sum_b d_b(key) × (sum q × (1152 + code) - 1152 × sum q)`. The codes are
    exact, the products are exact in f32 (11 × 11 bits), the scale multiplies the
    f32 sum once a block. K is never rounded to f16; the staged form rounds
    `d × code`. The cancellation costs about 4 of f32's 24 bits.
  - O: `d(key, block)` stands under the sum over keys, so it cannot follow the
    DPAS. It goes into the operand that has the key in its lane:
    `pe = f16(f16(p) × d × 128)`, a block's own P; V's codes stay exact. Two
    roundings a term (p, then p × d), as today's (p, and `d × code`). 128 keeps
    `p × d` in f16's range for every |v| an f16 cache can hold (`d < 512`; the
    scale is clamped at 65,504 beyond) and comes off in the final division. Small
    scales: `p × d × 128` is subnormal below 6.1e-5, absolute resolution 6e-8 as
    f16 p has today.
- **Registers.** 256 GRF, scratch 0 (§gate below). The build is one form:
  `PORT_QHOIST`, `PORT_QF32`, `PORT_UNIFORM`; with lane-varying ids it spills
  2,048 B, so the q8_0 build ignores `GGML_OPENCL_FA_PORT_UNIFORM=0` (and `_GRF`,
  `_QHOIST`, `_QF32`) and says so once.
- **What only a device can show.** The lane and byte order of
  `__builtin_IB_subgroup_block_read_flat_transform_u8_k32` (assumed: lane =
  column, the 32 bytes the rows in order, x in bytes - by analogy with the short
  form the f16 build uses), and that a surface whose base is rounded down with x
  up to 60 dwords-aligned bytes in reads what the f16 form reads at x = 0.

Static instructions a 32-key block, bmg-g21 (`measured-here`, `isa_phases.py
--pre-dpas 8 --loop-dpas 40` on the offline gate's dump; both arms of a branch
counted):

| build | loop | S = Q Kᵀ | score pass | softmax + P V | DPAS | 2D loads | other loads |
|---|---|---|---|---|---|---|---|
| f16 (unchanged by this patch) | 1,788 | 74 | 1,222 | 292 | 32 | 33 | 78 |
| q8_0, first form (`convert_half16`, V scaled in f16) | 4,658 | 1,270 | 1,223 | 1,965 | 32 | 27 | 81 |
| q8_0, codes by B16, V scaled in f16 | 3,375 | 387 | 1,216 | 1,572 | 32 | 26 | 84 |
| q8_0, scale in P, V read at the codes' own byte (off the 4-byte grid) | 2,637 | 398 | 1,219 | 820 | 40 | 18 | 93 |
| **q8_0, this patch** (V on the grid, the splice) | **2,755** | 420 | 1,232 | 903 | 40 | 20 | 93 |
| q8_0, no-bias probe | 2,137 | | | | 40 | 20 | 36 |

**Inline vISA: not used.** The rule asks for a measured gap on a named loop and
the C number first. The two loops with potential are named by the table: the
code expansion in S (420 against 74) and in P V. A packed 32-wide byte-to-word
move would replace B16 and its bias (an estimate of 250 instructions a block
saved of 2,755, `inference`), behind a knob with this C path as the fallback.
(After the card run: the gap is there, 31 ms a 1,024-token ubatch against the f16
port, and this is item P21; §q8-card.) As written before the run: it
waits for the C path's card number: by the prediction below the whole q8_0
path is within 2 % of the f16 port at the model level, so the gap may not be
there to close.

## The gate (`code`: `fa_port_gate.h`; one function for `supports_op` and the launch)

K and V both f16 (the rules as before) or both q8_0; any other pair is
`kv-type`. For q8_0: `nb[0] == 34`; the row pitch a multiple of 16, at least 196
(60 + 136: the surface row) and below 2^24; the head stride and the view offset
multiples of 4; the buffer alignment a multiple of 64. `fa_port_kv_q8(op)` picks
the build. The launch asserts the placed offsets and logs K's and V's type, `ne`,
`nb` and offset before it aborts. A q8_0 tensor written with `set_tensor` is
stored as planes by this backend; the launch rebuilds its blocks a call, as
today's dispatch does (`DOWNGRADE … port=kv-rebuilt reason=q8_0-planes`, once).
The model's cache is written by the graph and is blocks already; the op suite's
K/V are planes, so its q8_0 timings carry the rebuild on both arms.

Lines the device prints, once a process:

    TAKEN src=opencl op=FLASH_ATTN port=fa_kern kv=q8_0 grf=256 qhoist=1 qf32=1 skip=1 uniform=1 qtw=1
    TAKEN src=opencl op=FLASH_ATTN port=fa_kern grf=256 …        (the f16 build's, unchanged)

Refusals: `DOWNGRADE src=opencl op=FLASH_ATTN port=declined reason=<why>`, with
`not-built-q8` / `compile-q8` for the q8_0 build (`not-built-q4v` / `compile-q4v` for 0225's q4_0 V build, whose
rebuilt V reads `kv-rebuilt reason=q4_0-planes`).

## Without a device (`measured-here`, the recipe host)

- **The export with a q8_0 cache.** `test-export-graph-ops` on the model, CPU,
  context 4,096, `-ctk q8_0 -ctv q8_0`, ub 512 / 1,024 / 2,048:
  `fixtures/inkling-q8kv-ub*.txt`. Lines 222 / 223: K and V type 8, `[128, n_kv,
  8]`, nb `[34, 1088, 136]`. Real export lines, not derived strides. The file loaded is the
  recipe host's `Inkling-2-Mini-IQ4_NL-out-q6k.gguf` (the IQ4_NL model with `output.weight` in
  Q6_K; the card's file has that tensor in Q8_0). The output head's type shows in two lines
  of an export only, 117 / 118 (the head's MUL_MAT, a type-14 source). No line used here
  depends on it: the gate unit reads the four FLASH_ATTN_EXT lines 220..223 and, for the
  table and the sink, the MUL_MAT / SUB lines whose outputs are `[n_bins, 24, rows]` and
  `[24, rows]` - attention tensors, all f32, f16 or the cache's q8_0. (The same
  command with f16 KV reproduces the f16 fixtures' shapes; this tree writes 20
  op parameters a line where they have 16.) Each export peaked at 28.8 GB
  resident, so it ran under the model slot lock.
- **The gate unit** on the six fixtures: green rc 0, 66 ACCEPT, 318 refusals
  (the q8_0 lines accepted at `supports_op` and at the launch, build `q8_0`; 19
  bends a line: mixed pairs, q4_0, a view offset of 2, a head stride of 138, a
  pitch of 1,080 or 192, ..., and the accepted ones: a view 4 bytes, one head, 512
  rows in). Red: `-DFA_PORT_GATE_RED_KV8_TYPE` (the rule before) rc 1, `kv-type`
  on every q8_0 line; `-DFA_PORT_GATE_RED_KV8_STRIDE` (the f16 build's 64-byte
  head stride asked of q8_0, a wrong rule) rc 1, `layout-k` on 222 / 223.
- **The read path, modelled** (`GGML_TEST_FA_PORT_KV8=1 test-backend-ops -b
  CPU`): the kernel's q8_0 statements transcribed and run on the bytes of the
  port's q8_0 cases, built from the export's strides. Every modelled read is
  checked against its surface, the tensor's bytes and the extension's limits above. Four cases, 105 tiles, 151,625 2D reads:

  | | model vs exact | CPU op vs exact | model vs CPU op |
  |---|---|---|---|
  | green | 8.2e-8 .. 9.3e-8 | 1.9e-6 .. 2.0e-6 | 2.0e-6 .. 2.1e-6 |
  | red 1: K's scale twice | 0.10 .. 0.12 | | |
  | red 2: V's scale from the next block | 0.48 .. 0.51 | | |
  | red 3: the two splices left out | 0.012 .. 0.013 | | |
  | red 4: Q in dim order | 0.18 .. 0.20 | | |
  | red 5: V read at the codes' own byte (the first form) | 8.7e-8, and 7,680 of 34,560 reads off the 4-byte rule: FAIL on the rule | | |

  "exact" is a double-precision attention on ggml's own dequantized K/V and the
  f32 Q; the bar is 1e-6, and model vs CPU must be below 1e-5. Reads outside a
  surface or a buffer: 0; reads off the extension's rules: 0. It is not the
  kernel: the DPAS and the block reads are what the kernel assumes of them.
- `test-backend-ops -b CPU -o FLASH_ATTN_EXT -p "port=[12]"`: 23 of 23 (7 with a
  q8_0 cache). The q8_0 port cases run at a bound of 1e-5 (the f16 cases keep
  5e-4), and every port case and twin prints `[FA_PORT] nmse = <v> (bound <b>)`,
  pass or fail: 23 such cases, 5 at 1e-05. (On the CPU both sides are the CPU, so
  the q8_0 values print 0.)
- `GGML_TEST_FA_PORT_TWINS=1`: 20 pairs, the q8_0 ones among them (port against
  twin, both layouts): masks identical, NMSE at most 4.4e-6 (q8_0: 8.3e-7).
- `GGML_TEST_FA_PORT_DECISIONS=1`: 16 port cases (11 f16, 5 q8_0), `supports_op`
  and the launch agree on each. `_REFUSED`, `_SETTLE`: a q8_0 cache keeps the
  port's sources, a q4_0 cache and 8 rows lose them.
- `port_abi_check.py`: 42 / 42 (one argument list for both builds).
- The recipe: 50 of 50 unit tests, the package builds. The applied tree (a fresh pin +
  `apply-series.sh`, 153 patches): write-tree `59732cfe995e736755dba41342f56e2cf681b56f` since the
  harness fix of §window1 (`e4d76c34…` before it; the kernel and the backend are the same bytes).
- The f16 build is untouched: its ISA is the same text before and after the patch.

## The offline gate on this kernel {#gate-q8}

ocloc 26.27.1, bmg-g21, `-cl-intel-256-GRF-per-thread` (`measured-here`):
**`ocloc 9/9 variants`**, each `grf 256 simd 16 scratch 0`, no stack call, no
retry dump: the f16 build; the q8_0 build; its no-skip arm; RED 1, 2, 4, 6, 7;
the no-bias probe. The q8_0 build with `PORT_UNIFORM=0` spilled 2,048 B in the
first form and the host never builds it.

## Prediction, written before any card run (`inference`)

**After the card run: the op figures below are a MISS.** They put the q8_0 port at
1.27 × the f16 port with a ceiling of 1.43 ×; the card measured about 1.6 to 1.8 ×
(1,388 / 3,946 / 5,176 us with the test's rebuild, about 1,190-1,240 / 3,680-3,750 /
4,780-4,880 without), outside the stated range. The model figure (953 predicted,
945.8 measured) came in by an offsetting error, not because the op model was
right. §q8-card has the account. The text below is as it was written.

The op, us a call, window 1,024, B60 at 165 W. The f16 port's time splits into
the table's bytes and the rest by the no-bias probe (§dev: 392 / 1,100 / 1,630 of
746 / 2,092 / 2,926). The q8_0 build changes only the rest: 1.81 × its static
instructions (2,137 against 1,179 without the table), half the K/V bytes, 20
block reads and 8 scale gathers against 33 block reads. Point: the rest × 1.5; range: × 1.0 to × 1.81.

| shape | f16 port (measured) | q8_0 port, point | range | today's kernels (the f16 twin, measured) |
|---|---|---|---|---|
| q512 × kv1536 | 736 | 930 | 740 .. 1,050 | 2,263 |
| q2048 × kv2048 | 2,078 | 2,630 | 2,080 .. 2,970 | 9,577 |
| q2048 × kv3072 | 2,906 | 3,720 | 2,910 .. 4,230 | 12,645 |

The op suite's q8_0 calls add the rebuild of the planes to both arms (not in
the table; it is why q8_0 is compared with q8_0 there).

The model, pp4096 ub 1,024 at q8_0 KV ("a pass" here is one 1,024-token ubatch, four
of them a prompt): today 816 t/s = 1,255 ms a pass. The f16
port saves 203 ms a pass (974 t/s). The q8_0 build keeps 79 to 100 % of that
(its op is at most 1.43 × the f16 port's, which is 22 to 33 % of today's):
**953 t/s, range 935 .. 974; 1,074 ms a pass, range 1,095 .. 1,052.** At the
units' own flags (262,144 context, `--llama-swa-window`) no f16 number exists to
scale from; the same +15 to +19 % is expected at pp4096 and not claimed.

The op-level bound, stated beforehand: every q8_0 port case's NMSE against the
CPU reference is expected at 2e-6 (the CPU's own distance from exact, above) and
must be below 1e-5 - which is the bound those cases run at, so the suite enforces
it, and each prints its value. The reds must exceed it by the factors in the
table above. Kept as it is: `fmin(128 d, 65504)` clamps without a word for a
scale above 511.75, a |v| no f16 cache could hold either. At the answer level: mean KL at
most 0.03 nats worse than the port-off arm on the same card and window, top p
down at most 1 point.

## Known gaps in the tests (the delta review's lows; none changes the kernel that goes to the card)

1. **The kernel's grid check is not derived from what it guards.** The `#error` beside
   `V8X` tests hand-written constants (`34 * 0 + 4`, ...), not `V8X(0) .. V8X(7)`, and the
   CPU model transcribes `V8X` by hand. An edit of `V8X` alone that leaves the 4-byte grid
   would pass every test here. The fix is three lines (`#if V8X(0) % 4 || ... || V8X(7) % 4`)
   and is not applied: it would change the applied tree after its review (write-tree
   `e4d76c34…`), for a check that holds today. It belongs in the next change of this file.
2. **`[FA_PORT] nmse = …` is a line a compared node, not a case,** and it is not printed
   when the comparison returns early on a NaN or an inf (those print their own line and
   fail the case). A reader of the log takes every such line before a case's own line as
   that case's.
3. **The extension's limits are checked for the q8_0 build's reads only.** The f16
   build's reads are not modelled; a separate audit of the extension's text found them
   inside every limit.

## The first card window stopped in the test harness, not in the kernel {#window1}

`measured-here`, the card host, B60: step 1 (one q8_0 port case) aborted before any
launch with `CL_INVALID_MEM_OBJECT` at `clCreateSubBuffer` in this backend's
`set_tensor`, its Q8_0 branch. No device fault. The cause (`code`): the port's test
fill wrote the q8_0 K / V base twice - the harness's uniform init of every unnamed
tensor, then `fill_view` through the view. The OpenCL backend repacks a q8_0 tensor
into planes at `set_tensor` and replaces the tensor's extra; a second `set_tensor`
reads that extra as the plain one, takes the codes' sub-buffer for the tensor's
buffer and asks for a sub-buffer of it. An f16 base takes a second write, which is
why the f16 cases ran. `GGML_OPENCL_BOUNDS` allocates nothing and is not involved;
the model's cache is written by the graph and never reaches `set_tensor`. Earlier
suite logs of this card show 680 dense q8_0 `FLASH_ATTN_EXT` cases OK: one write each.

The fix is in `0199q2` only (kernel and backend byte-identical): `init_port_tensor`
leaves a quantized base to `fill_view`, which asserts that it writes the base from
offset 0 over its full byte size; `initialize_tensors` asserts that no skipped base
is left unfilled. **No CPU test can show this red**: the CPU backend takes a second
write. The red / green is the card's step 1 - it aborted on the applied tree
`e4d76c34…` and passed on `59732cfe…` (`measured-here`, the card host: the suite
ran through, §q8-card). A second `set_tensor` of a q8_0 tensor is
a limit of this backend that the patch does not change.

## The card commands, in order {#commands-q8}

`T` = `<build>/bin/test-backend-ops`, `D` the OpenCL device, `P` =
`GGML_OPENCL_FA_PORT=1`, `Q` = `-p "type_K=q8_0.*port=1"`. Build from
`apply-series.sh` on the pin (write-tree in the commit message).

    # 0. the counts this tree promises, from the tree itself (no hand count)
    P T support -b D -o FLASH_ATTN_EXT | grep -c "type_K=q8_0.*port=1"          # the q8_0 port cases listed
    P T support -b D -o FLASH_ATTN_EXT | grep "type_K=q8_0.*port=[12]"           # each: SUPPORTED with the knob
    T support -b D -o FLASH_ATTN_EXT | grep "type_K=q8_0.*port=[12]"             # knob off: port=1 NOT SUPPORTED; the twins as today
    # 1. one case, the TAKEN line (test-backend-ops prints backend lines; assert the log is not muted first)
    P GGML_OPENCL_BOUNDS=1 T -b D -o FLASH_ATTN_EXT -p "kv=1536,nb=512,.*type_K=q8_0.*port=1" 2>&1 | grep -c "TAKEN src=opencl op=FLASH_ATTN port=fa_kern kv=q8_0"
    # 2. the suite: 0 FAIL, and the q8_0 port cases RUN (count them against step 0)
    P GGML_OPENCL_BOUNDS=1 T -b D -o FLASH_ATTN_EXT
    T -b D -o FLASH_ATTN_EXT                                                     # knob off: as development
    # 3. the reds: each must FAIL every q8_0 port case
    for r in 1 2 6 7; do P GGML_OPENCL_FA_PORT_RED=$r T -b D -o FLASH_ATTN_EXT Q; done
    # 4. the op: the q8_0 port against today's q8_0 kernels (same data), then the f16 port
    P T perf -b D -o FLASH_ATTN_EXT -p "type_K=q8_0.*n_bins=1025.*port=1"
    T perf -b D -o FLASH_ATTN_EXT -p "type_K=q8_0.*n_bins=1025.*port=2"
    P T perf -b D -o FLASH_ATTN_EXT -p "type_K=f16.*n_bins=1025.*port=1"
    P GGML_OPENCL_FA_PORT_PROBE=nobias T perf -b D -o FLASH_ATTN_EXT -p "type_K=q8_0.*n_bins=1025.*port=1"   # WRONG answers: the table's share
    # 5. the model at q8_0 KV, three interleaved rounds, knob off / on (llama-bench mutes backend lines without -v)
    GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_WIDE=1 GGML_OPENCL_CPY_TRANSPOSE=1 [P] \
        llama-bench -m <Inkling 2 Mini> -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096 -n 0 -ub 1024 -b 2048 -r 3 -v
    # with P: exactly one "TAKEN … kv=q8_0" line, and no "port=declined" line for a prompt batch
    # 6. the answer level, ub 1024, q8_0 KV, against the CPU base (llama-perplexity needs -lv 4 for the lines)
    #    the port-off arm and the port-on arm on the same card and window; a ub 1 run does not exercise the port
    # 7. the units' flags: 262,144 context, --llama-swa-window, --prefill-ubatch 1024, q8_0 KV, the three env above, P

In step 2 every port case prints `[FA_PORT] nmse = <v> (bound <b>)`: the q8_0
port cases with bound 1e-05, expected near 2e-06.

Pass: step 2 with 0 FAIL and every q8_0 port case run; step 3 all red; step 6
inside the answer-level bar. Step 4 and 5 are read against the prediction.

# The q8_0 read path on the card, and what follows from it {#q8-card}

Units: "a ubatch" below is one 1,024-token ubatch of a pp4096 run (four of them
a prompt). §q8's prediction wrote "ms a pass" for the same thing: 1,255 ms there
is 1,024 tokens at 816 t/s, not a 4,096-token prompt.

## The card (`measured-here`, the card host, B60 at its 165 W cap, the applied tree `59732cfe…`)

- The suite runs through (the harness fix of §window1 is green). The five q8_0
  port cases: worst nmse 1.93e-6 .. 2.17e-6 against the bound 1e-5; the f16 rows
  unchanged. The reds fail all five q8_0 cases: RED=1 at 1.5, RED=2 at 0.02 .. 0.4,
  RED=6 at 0.12, RED=7 at 0.5.
- Inkling 2 Mini pp4096 ub 1,024 at q8_0 KV, three interleaved rounds,
  `GGML_OPENCL_KQ_MM_ID_I8`, `_WIDE` and `GGML_OPENCL_CPY_TRANSPOSE` on both arms:
  off 817.22 / 816.97 / 817.22, on 945.81 / 945.76 / 945.74 t/s: **817.2 -> 945.8
  (+15.7 %)**; 1,253.1 and 1,082.7 ms a ubatch. Predicted 953 (935 .. 974): inside
  the range, under the point. `TAKEN … kv=q8_0` printed in the on arm.
- The answer level, KL at q8_0 KV against the CPU base of the same file (`-c 2048
  -b 512`, 6 chunks): off mean 0.002464 nats, top p 98.240 %; on 0.002545, 98.273 %.
  0.00008 nats worse, top p not down: inside the bar (0.03 nats, 1 point).
- Not run: the units' own flags (262,144 context, `--llama-swa-window`).
- The op, us a call (the suite's q8_0 calls also rebuild the planes, both arms):

  | shape | q8_0 port | q8_0 port, no-bias probe | today's q8_0 kernels | f16 port | predicted q8_0 port (range) |
  |---|---|---|---|---|---|
  | q512 × kv1536 | 1,388 | 938 | 2,587 | 735 | 930 (740 .. 1,050) |
  | q2048 × kv2048 | 3,946 | 2,742 | 10,541 | 2,072 | 2,630 (2,080 .. 2,970) |
  | q2048 × kv3072 | 5,176 | 3,667 | 14,046 | 2,898 | 3,720 (2,910 .. 4,230) |

**The op prediction missed, outside its own range.** Even with an estimated
rebuild of 150 .. 400 us taken off (`inference`: a two-term fit of "q8_0 minus
f16" on the f16 port's time and on n_kv; it fits poorly, the middle shape is 260
to 340 us off), the q8_0 port is 1.6 to 1.8 × the f16 port where 1.27 × was
predicted. The model figure came in because today's q8_0 kernels are slower
than the f16 twin the prediction was scaled from (10,541 against 9,577), which
offset the miss. The error in the model of §q8: it scaled only the part of the
op the no-bias probe leaves and took the table's part as fixed. A key block
executes one arm of the score pass, so the executed loop is about 1,180
instructions for f16 and about 2,150 for q8_0, 1.8 × on the whole loop - which is
what the card shows.

## The answer level, paired: the read path moves the answer no more than one-ulp noise {#q8-paired}

`measured-here`, the card host, B60 at 165 W, the combined MIX + P18 tree (applied
`a52a4c2a…`; the port's files are the bytes of `59732cfe…`), q8_0 KV, `-c 2048 -b 512`,
6 chunks (6,144 scored tokens), every arm's TAKEN lines asserted.

Against the CPU base every arm carries the card's own distance from the CPU (0.0025
nats) and the arms differ by less than its standard error: off 0.002464 ± 0.000073,
the port 0.002545 ± 0.000088. So the off arm's logits were saved on the card and every
arm compared with THEM, over the same tokens - how far an arm moves today's q8_0
output, directly - beside a control that moves every depth-mix result of the chain by
one ulp at random (four seeds), and a second off run:

| arm | KL(off on the card, arm), mean ± SE | KL(CPU base, arm) |
|---|---|---|
| off again | 0.000000 (the card is deterministic run to run) | 0.002464 ± 0.000073 |
| **the port on q8_0 (P18)** | **0.002083 ± 0.000089** | 0.002545 ± 0.000088 |
| the depth mix (MIX) | 0.002041 ± 0.000060 | 0.002470 ± 0.000085 |
| both | 0.002125 ± 0.000077 | 0.002571 ± 0.000087 |
| one-ulp noise, seeds 1 .. 4 | 0.002031 / 0.002051 / 0.002032 / 0.002161 (mean 0.002069, sd 0.000062) | 0.002441 / 0.002416 / 0.002462 / 0.002563 |

The port minus the noise mean is +0.000014 nats, 0.2 of the seeds' standard deviation:
**inside the noise.** Against the CPU base its 0.002545 lies inside the four seeds'
range as well. One figure stands out and is a tail, not the floor: the largest
KL of a single token is 0.409 for the port against 0.134 / 0.166 / 0.316 / 0.199 for
the four seeds (the depth mix 0.159, both 0.282) - one token of 6,144, with the mean
inside the noise at 0.2 sd and top p equal. The question was written into the script before the run (is the port
above the noise by more than twice its spread?) and the answer is no. What this shows:
about 0.002 nats is what any change of rounding costs this model on this card, and
the read path's own differences from today's q8_0 kernels (K's scale applied to an f32
sum, V's scale folded into the f16 P operand) are of that size and no larger. What it
does not show: anything at the units' own flags, or on another prompt set.

## Where the extra instructions are (`measured-here`, ocloc 26.27.1, bmg-g21, static, a key row)

| kind | S = Q Kᵀ | softmax + P V | both |
|---|---|---|---|
| integer logic (B16's code expansion, the splices) | +6.6 | +6.2 | +12.7 |
| mov (operand packing, the spliced lanes) | +2.7 | +5.6 | +8.2 |
| mul / mad (the scales, the accumulators' start) | +1.8 | +3.5 | +5.3 |
| add | +0.3 | +1.5 | +1.8 |
| lane shuffles | 0 | +1.0 | +1.0 |
| DPAS | 0 | +0.25 | +0.25 |
| 2D reads and gathers | -0.2 | +0.1 | -0.1 |
| total (f16 55.9 a key row -> q8_0 85.8) | +10.8 | +19.1 | +29.9 |

The score pass is the same code (+0.3). Reads and DPAS are not it. Two thirds of
the extra is the P V phase's operand build, one third K's.

## What the card leaves unexplained

1. **The table's part is larger in the q8_0 build**: full minus no-bias is 449 /
   1,204 / 1,509 us against the f16 build's 344 / 978 / 1,276, for the same
   statements.
2. **The rest is 2.0 to 2.3 × the f16 build's** (938 / 2,742 / 3,667 less the
   estimated rebuild, against 392 / 1,100 / 1,630), where the executed
   instructions say 1.8 ×.

Neither is explained from the ISA. The rebuild estimate itself is the weakest
input: if the rebuild is twice the estimate, item 2 disappears.

## The op case that would settle it (a design; not built, no card)

Perf cases only (test-backend-ops, the model's layout, 24 heads on 8, 1,025 bins),
each in four arms: K/V f16 and q8_0, each full and with
`GGML_OPENCL_FA_PORT_PROBE=nobias`. `GB_NO_SKIP` is not needed.

| series | shapes | what varies | what it gives |
|---|---|---|---|
| A, the rebuild | 16 rows × kv 1,536 / 2,048 / 3,072 / 8,192, window 1,024 | n_kv at two tiles | q8_0 minus f16 is the rebuild plus nothing else of size: its us a key. Replaces the estimate above. |
| B, a tile's fixed cost | 2,048 rows × kv 64, window 32 | tiles, at two key blocks a tile | q8_0 minus f16 a tile: Q read by index and the eight sums against eight block reads |
| C, a key block's cost | 512 rows, no window, kv 1,024 / 2,048 / 4,096, every key live | key blocks a tile | the slope a key block, four arms: the in-loop ratio (1.8 by the ISA) and the table's share a block, each build |

Reading the results:
- A's slope near 0.1 us a key and C's slope ratio near 1.8: item 2 was the
  rebuild; the kernel is as the ISA says, and the asm arm's estimate stands.
- C's slope ratio above 2 with the rebuild confirmed small: the loop is slower a
  instruction than the f16 loop. Then look at the dump's `sync` lines (25 against
  20 in the score pass, 41 against 28 in P V) and at the gathers before any asm.
- C's table share a block larger for q8_0: the table read is slowed by what
  surrounds it in the loop (item 1 is in the loop). The same share with a larger
  intercept: item 1 is a tile's setup (the pad bins, the row bases), series B's.
- B's difference a tile large (above 2 us): the Q read by index is worth a
  block-read form (a tile's Q read in dim order and permuted in registers).

## Open lows of the tests (the final review's; the test code is not changed, the tree is the card-proven one)

- In `0199q2`'s fill, the assert that the buffer covers the base's bytes cannot
  fire: the buffer is created with that size. The assert that can is the one at the
  end of `initialize_tensors` (no skipped base left unfilled).
- A second view on one quantized base is not caught: the second `fill_view` would
  be the second `set_tensor` this backend cannot take. No case builds one.
- `fmin(128 d, 65504)` bounds a scale from above only. A negative scale is not a
  q8_0 block ggml writes, and is not guarded.

## The three levers, priced from the card's figures

A ubatch at q8_0 KV: 1,253.1 ms off, 1,082.7 ms with the in-kernel read; the f16
port at f16 KV: 1,051.4 ms. The off arms are equal (816.0 and 817.2 t/s), so
**31.3 ms a ubatch is what the in-kernel dequantization costs against the f16
port** (`measured-here`, two arms at two cache types).

The model's layers (`code`: the ordered graph dump): 48, of which 40 windowed and
8 global (every sixth: 5, 11, .. 47). Keys a call at a 4k prompt: 2,048 windowed
(window + ubatch); 1,024 to 4,096 global (the live prefix, `inference`), mean
2,560. At 64k: 2,048 and about 65,536. With a global call weighted twice a
windowed one (`inference`), 22 of the 31.3 ms are the windowed layers', 9 the
global ones'.

| lever | what | a ubatch | pp4096 ub 1,024 | class |
|---|---|---|---|---|
| in the kernel (this patch) | | 1,082.7 ms | 945.8 t/s | `measured-here` |
| the hybrid | a staged f16 copy for the 40 windowed layers (4.5 MB of q8_0 in, 8.4 MB of f16 out a call; 0.15 .. 0.30 ms a call = 6 .. 12 ms a ubatch), the kernel's read for the 8 global ones | 1,066 .. 1,072 ms | 955 .. 960 (957); 961 .. 964 if only the ubatch's new keys are converted into a kept f16 ring, 336 MB for the 40 layers; 965.7 if the copy were free | `inference` |
| inline vISA on the code expansion (item P21) | about 425 integer instructions a 32-key block (B16 in S and in P V) against an estimated 130 .. 190 for a packed 32-wide byte-to-word form: about 12 % of the executed loop | about 9 ms less, 1,074 ms | about 954 | `inference` |
| the f16 port at f16 KV (does not fit the units' context) | | 1,051.4 ms | 973.9 | `measured-here` |

A 4,096-token prompt is four ubatches: the asm arm's 9 ms is 36 ms a prompt. At
64k the global layers are about nine tenths of the attention's time, so the
hybrid gains nothing there and the kernel's read is what counts; the asm arm
applies at every depth. Neither is built. The asm arm qualifies under the
standing rule (a measured gap, an ISA dump, one named loop: B16); it addresses
the code expansion only, not the two unexplained items above.

## The key split of the global calls (patch 0223 / 0223b) {#split}

`GGML_OPENCL_FA_PORT_SPLIT=1` (with `GGML_OPENCL_FA_PORT=1`; unset or 0: off). 0045's rule
(llama.cpp CUDA's `parallel_blocks`) on the port's wave, for the global calls only.
Card rows (`measured-here`, the B60 at 165 W): the CHANGELOG's 1.8.3 entry for 0223 / 0223b / 0223c (+2.0 % at depth 40,960,
the split against the unsplit output 1.6e-9 to 5.9e-8 per case, KL 0.003425 nats / 98.57 % same top, the capital and the 44k
needle right). Still owed: what is listed under "Owed, not in these rows" below.

**Why** (`measured-here`, the B60, the unit's settings, a 1,024-token chunk at depth 40,960):
the 8 global port calls take 455.7 ms of a 1,290-ms ubatch, 57 ms each; the 40 SWA calls
take 85 ms. At ub 1,024 a call is 1,024 work-groups, which is 5.12 waves of 200 on the B60,
so the last wave is 12 % full.

**The rule** (`code`, `fa_port_gate.h`: `fa_port_splits`, `fa_port_split_wave`,
`fa_port_split_blocks`, one pure function for the launch and the tests):
- **The wave** is n_cu / 8 cores × floor(32 / (G · qtw)) work-groups at 256 GRF (64 at 128 GRF).
  That is 200 on the B60 and 320 on the B70. `GGML_OPENCL_FA_PORT_WAVE` overrides it.
- **p** is the fewest splits ≤ min(16, blocks / 128) whose waves are at least 95 % full, else
  the fullest. A call with a window never splits.
- **What follows from the floor:** every split walks at least 128 blocks of 32 keys, so nothing
  below 8,192 keys splits.
- **The knobs:** `_SPLIT_MAX=N` caps p, and `_SPLIT_FORCE=N` sets p for every port call, windowed
  ones too (tests only).

**The kernel** (`code`, `flash_attn_port.cl`). The split is a build of its own (`-DPORT_SPLIT=1`,
lazily, with the unsplit build's options), so the unsplit program does not change.
- **The grid's z** is ((kvh · p + s) · ngroups + grp) · qtw + qti. Split s walks its contiguous
  blocks.
- **The initial state:** split 0 starts from the sink and the others from (M_INIT, 0).
- **The end:** a split writes its state instead of the output. That is O as the sub-group holds it,
  the rows' m, and their reduced l: 4,160 B a (split, head, 8-row tile), in the backend scratch
  `fa_port_split`. At ub 1,024 and p = 3 the scratch is 38,338,560 B. It is said once when it
  grows, because the load-time spill guard does not see it.
- **The merge** (`kernel_flash_attn_port_merge`): M = max m_s, w_s = exp2(m_s − M),
  O = Σ w_s O_s, l = Σ w_s l_s, out = O / l (× 1/128 for q8_0). An empty split weighs 0.
- **The reds**, the split build's own (`GGML_OPENCL_FA_PORT_RED`):
  - 10 adds the states without their maxima;
  - 11 drops split 1's state;
  - 12 starts every split from the sink.

**The logs:**
- The TAKEN line gains `split=off` or `split=on max= force= wave=`.
- A line of its own at the first split call: `TAKEN … kv=<type> split=p n_q n_kv nwg wave blocks`.
- `GGML_OPENCL_FA_PORT_TRACE=1` logs one `FA_PORT call … split=p` line a port call.
- `get_proc_address("ggml_backend_opencl_fa_port_split_stats")` gives the launches, the split
  launches, and the last call's p, wave and work-groups.

**Deviations from the reference mechanism.** 0045 and CUDA split every call.
- **No windowed call splits.** The ring's visited keys lie in one part of the ring and the seam
  moves, so a block partition of its cells is not balanced. Their tail is 6-13 ms a ubatch
  (`inference`).
- **The 128-block floor.** A split repeats a tile's setup, and the merge costs a launch. At 4k
  depth the fill gain is about what those take (`inference`).

Both are scoping choices, not invariants, and are open to the operator.

**Without a device** (`measured-here`, the recipe host, one core):
- **The rule:** `port_split_test.cpp` on the six exports (f16 and q8_0 at ub 512 / 1,024 / 2,048,
  n_kv widened to 4,096 / 40,960 / 261,120, plus 32 and 128 rows):
  - green: rc 0, the design's table row for row, the ring p = 1 at every depth, the waves and the
    knobs;
  - red, `-DFA_PORT_SPLIT_RED_NO_FLOOR`: rc 1, 22 failures, among them the 4k global calls
    (p 3, want 1).
- **The decisions:** `GGML_TEST_FA_PORT_DECISIONS=1` rc 0. That covers the six split cases (B60
  p 3 / 3 / 3, B70 p 3 / 3 / 4) and the counts table, which gains "split f16 3, q8_0 3". Its route
  red still has rc 1.
- **The other checks:** `_GUARD`, `_REFUSED` and `_SETTLE` have rc 0.
- **Both changed C++ files** compile with no warning in a changed line.

**The offline gate** (`measured-here`, ocloc 26.27.1, the backend's options, 256 GRF):
- **The unsplit builds** of the base and of this tree, f16 and q8_0, on bmg-g21 and bmg-g31:
  identical SPIR-V and an identical ISA hash. f16 is `6ff11e66…`, q8_0 `ebf037e7…`.
- **The split builds:** the attention and merge kernels at grf 256, scratch 0, no retry dump and no
  call, on both devices (g21 12 of 12 with the six reds, g31 6 of 6).
- **The reds are in the artefact:**
  - the merge is 2,882 lines green, 2,821 with RED=10 and 2,833 with RED=11 (f16);
  - the attention kernel is 6,115 lines green and 6,042 with RED=12.

**The review's fixes** (a follow-up commit; not on a card, the CPU checks below):
- **The floor is a knob:** `GGML_OPENCL_FA_PORT_SPLIT_MINBLK=N`, with 0 / unset meaning 128 and 1
  meaning none (0045's and CUDA's form), so that a window can price it.
- **A fourth red:** `RED=13` skips the first block of every split ≥ 1, a lost seam block.
- **The split cases' bound was 1e-5, f16 as well,** stated before their card run. A lost seam block
  moves the f16 answer by NMSE 1.76e-4 .. 3.55e-4 only (`inference`, a numpy model of the cases' own
  fill: `GGML_TEST_FA_PORT_SEAM=1` is the same check on the CPU backend). That is under the old 5e-4,
  and 17.6x .. 35.5x the 1e-5 bound. The q8_0 port cases ran at 1.9e-6 .. 2.2e-6 on the card. **Since 0223c** the f16
  split cases are bounded at 1e-4: the card's first run showed the unsplit f16 port's own error against the CPU at
  3.88e-5 (`measured-here`), so 1e-5 sat below that floor, and the operator set 1e-4 on that basis, independent of the
  split result. Against 1e-4 the f16 seam red stands at 1.76x .. 3.55x; the q8_0 cells keep 17x or more of their
  1e-5. The red of record for the split is the split-vs-unsplit comparison (bound 1e-5, RED=13 at 17x or more), a window procedure (`GGML_TEST_FA_PORT_DUMP` plus an external compare), not a verdict the binary prints; the f16 CPU-referenced bound detects only a whole lost seam block (1.76x).
- **A perf row now fails** (`FAILED [launch record]`) when its launch did not do what the case
  requires.
- **Two perf cells** price the floor: kv 4,096 × nb 1,024 (the 4k call it keeps unsplit) and kv 8,192
  × nb 32 (the short turn it limits: p 2 with the floor, p 6 on the B60 without it).
- **Not a ctest:** `port_split_test.cpp` runs by hand (the two g++ lines at its head); the recipe does
  not run it.
- **The apply check, stacked:** with 0220 (q8_0 2D GEMM) and 0221 (the loop controller) the series
  applies, 162 patches. That was checked by apply only; that stacked tree was not built.
- **A text change with the knob off:** the existing TAKEN line gains ` split=off` at its end. A script
  that anchors that line's end must be checked.

**The windowed calls never split: priced, the operator's to confirm.** The 40 SWA calls take 85 ms a
ubatch (`measured-here`). Their fill gain is at most 6-11 % of that, 5-9 ms, and forty merges at
0.15-0.25 ms cost 6-10 ms (`inference`). The net is about −5 to +3 ms a ubatch. The choice scopes
out part of the reference mechanism and needs the operator's nod.

**The card rows (written, not run; B60, the Inkling unit's settings: q8_0 K/V, ub = b = 1,024, flash
attention, all layers on the card, the five prompt switches; ZE_AFFINITY_MASK=0).** EXPECT lines come
first in each row. Every process is checked to name the B60 alone. The llama tools run at `-v`
(llama-bench) or `-lv 4` (perplexity, batched-bench); without them the backend's lines are muted, and
a missing line would read as absent.

**The per-process assertions**, for every process of rows 1, 3 and 4:
- **on** (`GGML_OPENCL_FA_PORT_SPLIT=1`):
  - the port's TAKEN line with ` split=on max=0 force=0 minblk=0 wave=200`;
  - a split TAKEN line (`kv=q8_0 split=3 … nwg=1024 wave=200`);
  - zero `port=split-declined` and zero `port=split-not-built` lines;
  - with `GGML_OPENCL_FA_PORT_TRACE=1`, set in both arms: every `FA_PORT call` with window 0 and
    n_kv ≥ 12,288 at nwg 1,024 is `split=3`, and every call with window 1,024 is `split=1`.
- **off** (knob unset): the TAKEN line ends in ` split=off`, no split TAKEN line, no trace line above
  `split=1`.

The rows:

0. **The dry run.**
   - EXPECT one split case, (a) q8_0, OK at `split=3` under `GGML_OPENCL_BOUNDS=1`.
   - EXPECT a llama-bench `-v` run and a served start with the knob on, each printing the port's TAKEN
     line with ` split=on … wave=200`. That shows the lines are not muted.
1. **The served pass, wall time, split off against on** (llama-bench `-d D -p 1024 -n 0 -r 3 -v`,
   fresh processes, three interleaved rounds an arm, host load sampled at every process).
   - EXPECT d 40,960: the slowest on run beats the fastest off run, about +2.0 .. +3.9 % (25-48 ms of
     1,290). The largest "the split scratch grows to … bytes" line reads 38338560 (36.6 MiB, which the
     load-time guard does not see). Each chunk logs its 8 global calls at split=3, a positive multiple of
     8 per process.
   - EXPECT d 4,096: equal within the run-to-run spread, and no trace line above `split=1`.
   - If the gain rule fails, rows 2 and 3 still run (they say why), and the window stops before
     row 4.
2. **The wave and the floor, priced** (`test-backend-ops perf -o FLASH_ATTN_EXT`).
   - **R2, the wave:** case (a), f16 and q8_0, with `_SPLIT_FORCE=1`, `2`, `3`, `4`. EXPECT, with the
     wave at 200: p 3 fastest and p 2 between. If the wave is 260 or more, p 1 is as fast as p 3 and
     the gain is the merge's cost. The rule's p must be within 2 % of the fastest forced p.
   - **R3, the floor:** the cells kv 4,096 × nb 1,024 at `_SPLIT_FORCE=1 / 2 / 3`, and kv 8,192 × nb 32
     at `_SPLIT_FORCE=1`, at the knob's own p 2, and at `_SPLIT_MINBLK=1` (p 6). EXPECT 4k: within
     ±3 % (the floor's reason). EXPECT the short turn: p 6 at least 1.5x faster than p 1. The two
     prices go to the operator.
3. **The op cases and the reds** (`test-backend-ops -o FLASH_ATTN_EXT`, a fresh process a cell).
   - EXPECT `GGML_OPENCL_FA_PORT=1 GGML_OPENCL_FA_PORT_SPLIT=1`: the 6 split cases pass at
     `[FA_PORT] split=3` (a, b, c on the B60), NMSE ≤ 1e-4 for f16 (since 0223c; the card measured 4.3e-5) and ≤ 1e-5
     for q8_0 (near 2e-6). The 16 older port cases pass at
     `split=1`.
   - EXPECT with the knob unset: the 6 split cases pass at `split=1`.
   - EXPECT `_SPLIT_FORCE=2` and `=3`: all 22 port cases pass at `split=2` / `3`.
   - EXPECT `GGML_OPENCL_FA_PORT_WAVE=8` with the split on: the 6 split cases FAIL with "SPLIT CASE DID
     NOT SPLIT" (the check's own red). Since 0226b the 6 needle cases (`needle=1`) are split cases too and FAIL as
     well, with "NEEDLE OFF THE SEAM" (the launch did not split); filtering `split_case=1$` keeps the 6 of 0223.
   - EXPECT `RED=10`, `11`, `12` and `13`, each with the split on: the 6 split cases FAIL, at NMSE about
     0.1-1, 0.05-0.3, 1e-2 .. 5e-2 and 1.76e-4 .. 3e-2 (the seam red at 1.76x the f16 bound of 1e-4 or more since
     0223c, 17x or more of the q8_0 bound; the red of record is the split-vs-unsplit comparison, 17x or more of 1e-5).
   - EXPECT the same four reds with `_SPLIT_FORCE=3`: the 16 older cases FAIL (13 at least where a
     forced seam lies on used keys).
   - EXPECT the perf rows (a)-(c) on against off: no `FAILED [launch record]`.
4. **KL** (`llama-perplexity -m $G -c 16384 -b 1024 -ub 1024 -fa on -ctk q8_0 -ctv q8_0 -ngl 99
   --chunks 4 -lv 4`, the five switches, TRACE in every arm).
   - The arms: off (saves the base logits), off again, split, and RED=10 with the split on (1 chunk).
   - EXPECT the second off inside the card's own band: KL at most 0.001 and top p at least 99.5 %.
     0.000000 / 100 % on the B60 so far.
   - EXPECT TRACE in the split arm: per chunk, ubatches 7-10 split 2 and 11-15 split 3, which is 72
     split calls a chunk and 288 in all. The off arms have 0 split calls.
   - EXPECT split paired against off: mean KL at most 0.004 and top p at least 98 %.
   - EXPECT the answer-level bar, read against a CPU base of the same text (the paired off arm's floor is
     100 % and cannot serve as one): split at most off's + 0.03 nats, top p at most 1 point below off's.
     The base is about 45-70 min on 6 CPU threads, outside a window; without it this line is not read.
   - EXPECT RED=10: mean KL at least 0.05.
5. **The answers** at the unit's flags, split on and off.
   - EXPECT the capital right.
   - EXPECT the 44k needle right.
   - EXPECT the acceptance score with the split at least the score without it − 1.

**Owed, not in these rows:**
- the design's 32-row turn at 200k depth (the latency row);
- the B70 block (op perf and the wave of 320);
- the 261k chunk A/B (about 25 min).

# The table-free bias: do f16 factors hold the model's bias? {#bias-factor-stat}

Before the bias is computed in the kernel from its two factors, `bias-factor-stat/` measures what rounding the
factors to f16 does to the bias on the real model (`measured-here`, the recipe host, the CPU backend only, the
KL bases' fixed environment): one 1,024-token batch of the 2k KL base's text, every layer's `Rcur` against its
`attn_rel_bias`, the f16-factor sum against the f64 sum, in nats. The full-attention layers are scaled to the
last position of a 262,144-token context (`inference`: the error is taken as linear in tau). Only positions
0..1023 were measured; deeper positions enter through that scaling, not through a measurement.

    cmake -S contrib/refkernels/trellis-fa/bias-factor-stat -B <build> -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=<llama tree with the series applied>
    cmake --build <build> --target bias_factor_stat
    <build>/bias_factor_stat --selftest
    GGML_OPENCL_DEPTH_MIX=0 GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0 <build>/bias_factor_stat -m <gguf> -f <text> -t 6

The run (Inkling 2 Mini IQ4_NL):

    env: GGML_OPENCL_DEPTH_MIX=0 GGML_OPENCL_LOOP_CONTROL=0 GGML_OPENCL_FA_PORT=0
    devices: 1 registered, all CPU (CPU); model: n_gpu_layers 0, no offload device, op_offload 0, offload_kqv 0
    model: Inkling-2-Mini-IQ4_NL.gguf 17627940768 bytes | arch inkling2_loop | layers 48 (swa 40, glb 8) | n_head 24 | extent 1024 window 1024 clip 8 alpha 0.1 floor 8192
    text: ink1-gate.txt 132679 bytes | 44203 tokens | rows 1024 = tokens [0, 1024), positions 0..1023
    columns: nats; glb rows scaled to position 262143; f16 = the candidate, res = main + residual, bf16 and drop15 = mutants, f64 = the control
    layer  0 p  0 swa E 1024 scale 1.0000 | maxR 7.98441 maxB 1.13281 maxA 13.7985 | f16 max 3.256e-03 p999 1.981e-03 rms 5.491e-04 | res max 2.482e-06 rms 2.657e-07 | bf16 max 2.448e-02 rms 4.570e-03 | drop15 max 3.520e+00 rms 1.353e-01 | f64 max 0.000e+00
    layer  1 p  1 swa E 1024 scale 1.0000 | maxR 7.93275 maxB 1.82812 maxA 15.1247 | f16 max 3.827e-03 p999 1.596e-03 rms 3.763e-04 | res max 2.184e-06 rms 1.469e-07 | bf16 max 3.200e-02 rms 3.000e-03 | drop15 max 4.593e+00 rms 4.431e-01 | f64 max 0.000e+00
    layer  2 p  2 swa E 1024 scale 1.0000 | maxR 7.96263 maxB 1.32031 maxA 13.6034 | f16 max 3.147e-03 p999 1.596e-03 rms 3.406e-04 | res max 2.809e-06 rms 1.378e-07 | bf16 max 2.932e-02 rms 2.718e-03 | drop15 max 5.347e+00 rms 1.799e-01 | f64 max 0.000e+00
    layer  3 p  3 swa E 1024 scale 1.0000 | maxR 7.97171 maxB 1.23438 maxA 14.685 | f16 max 3.566e-03 p999 2.054e-03 rms 4.895e-04 | res max 2.917e-06 rms 2.124e-07 | bf16 max 2.867e-02 rms 3.930e-03 | drop15 max 4.216e+00 rms 8.260e-01 | f64 max 0.000e+00
    layer  4 p  4 swa E 1024 scale 1.0000 | maxR 7.97395 maxB 1.25781 maxA 13.3276 | f16 max 3.449e-03 p999 1.778e-03 rms 4.946e-04 | res max 2.747e-06 rms 2.250e-07 | bf16 max 2.908e-02 rms 3.950e-03 | drop15 max 3.558e+00 rms 5.482e-01 | f64 max 0.000e+00
    layer  5 p  5 glb E 1024 scale 1.3466 | maxR 10.7428 maxB 1.73438 maxA 20.4257 | f16 max 5.101e-03 p999 1.286e-03 rms 2.474e-04 | res max 2.579e-06 rms 9.144e-08 | bf16 max 4.165e-02 rms 1.963e-03 | drop15 max 1.732e+01 rms 2.477e-01 | f64 max 0.000e+00
    layer  6 p  6 swa E 1024 scale 1.0000 | maxR 7.74851 maxB 1.53125 maxA 15.1622 | f16 max 4.403e-03 p999 2.371e-03 rms 5.532e-04 | res max 3.280e-06 rms 2.710e-07 | bf16 max 3.352e-02 rms 4.415e-03 | drop15 max 5.400e+00 rms 5.790e-01 | f64 max 0.000e+00
    layer  7 p  7 swa E 1024 scale 1.0000 | maxR 7.94718 maxB 1.40625 maxA 14.5383 | f16 max 3.541e-03 p999 1.911e-03 rms 4.276e-04 | res max 3.026e-06 rms 1.811e-07 | bf16 max 2.921e-02 rms 3.414e-03 | drop15 max 6.700e+00 rms 4.654e-01 | f64 max 0.000e+00
    layer  8 p  8 swa E 1024 scale 1.0000 | maxR 7.93653 maxB 1.57812 maxA 15.4818 | f16 max 4.165e-03 p999 1.911e-03 rms 3.681e-04 | res max 2.867e-06 rms 1.658e-07 | bf16 max 3.314e-02 rms 2.959e-03 | drop15 max 3.995e+00 rms 2.498e-01 | f64 max 0.000e+00
    layer  9 p  9 swa E 1024 scale 1.0000 | maxR 7.96177 maxB 1.70312 maxA 14.7957 | f16 max 3.797e-03 p999 1.540e-03 rms 3.025e-04 | res max 2.597e-06 rms 1.184e-07 | bf16 max 3.016e-02 rms 2.420e-03 | drop15 max 7.407e+00 rms 4.957e-01 | f64 max 0.000e+00
    layer 10 p 10 swa E 1024 scale 1.0000 | maxR 7.94667 maxB 1.25 maxA 14.0749 | f16 max 3.058e-03 p999 1.596e-03 rms 3.655e-04 | res max 2.313e-06 rms 1.400e-07 | bf16 max 2.516e-02 rms 2.899e-03 | drop15 max 2.949e+00 rms 7.482e-01 | f64 max 0.000e+00
    layer 11 p 11 glb E 1024 scale 1.3466 | maxR 10.7573 maxB 1.3125 maxA 19.937 | f16 max 3.795e-03 p999 9.647e-04 rms 1.637e-04 | res max 2.550e-06 rms 5.517e-08 | bf16 max 3.376e-02 rms 1.310e-03 | drop15 max 3.049e+00 rms 2.860e-01 | f64 max 0.000e+00
    layer 12 p 12 swa E 1024 scale 1.0000 | maxR 7.86108 maxB 1.75 maxA 13.4694 | f16 max 3.933e-03 p999 2.129e-03 rms 4.815e-04 | res max 3.320e-06 rms 2.363e-07 | bf16 max 3.104e-02 rms 3.895e-03 | drop15 max 1.024e+01 rms 1.073e-01 | f64 max 0.000e+00
    layer 13 p 13 swa E 1024 scale 1.0000 | maxR 7.81368 maxB 1.69531 maxA 13.0293 | f16 max 3.204e-03 p999 1.981e-03 rms 4.540e-04 | res max 3.467e-06 rms 2.280e-07 | bf16 max 2.676e-02 rms 3.604e-03 | drop15 max 2.972e+00 rms 8.071e-02 | f64 max 0.000e+00
    layer 14 p 14 swa E 1024 scale 1.0000 | maxR 7.87899 maxB 1.48438 maxA 12.2167 | f16 max 3.281e-03 p999 1.911e-03 rms 3.852e-04 | res max 2.911e-06 rms 1.754e-07 | bf16 max 2.794e-02 rms 3.070e-03 | drop15 max 1.858e+00 rms 9.387e-02 | f64 max 0.000e+00
    layer 15 p 15 swa E 1024 scale 1.0000 | maxR 7.89583 maxB 1.28125 maxA 14.1488 | f16 max 3.434e-03 p999 1.981e-03 rms 4.091e-04 | res max 3.410e-06 rms 2.195e-07 | bf16 max 2.681e-02 rms 3.311e-03 | drop15 max 1.574e+00 rms 1.539e-01 | f64 max 0.000e+00
    layer 16 p 16 swa E 1024 scale 1.0000 | maxR 7.8774 maxB 1.52344 maxA 12.9822 | f16 max 3.736e-03 p999 1.843e-03 rms 4.552e-04 | res max 3.073e-06 rms 2.104e-07 | bf16 max 2.732e-02 rms 3.610e-03 | drop15 max 4.065e+00 rms 6.312e-01 | f64 max 0.000e+00
    layer 17 p 17 glb E 1024 scale 1.3466 | maxR 10.5872 maxB 1.46094 maxA 20.4404 | f16 max 5.022e-03 p999 1.155e-03 rms 2.118e-04 | res max 2.825e-06 rms 6.597e-08 | bf16 max 4.314e-02 rms 1.694e-03 | drop15 max 5.627e+00 rms 2.810e-01 | f64 max 0.000e+00
    layer 18 p 18 swa E 1024 scale 1.0000 | maxR 7.89349 maxB 1.47656 maxA 9.32955 | f16 max 2.126e-03 p999 1.433e-03 rms 3.273e-04 | res max 1.775e-06 rms 1.681e-07 | bf16 max 1.613e-02 rms 2.595e-03 | drop15 max 1.716e+00 rms 2.874e-01 | f64 max 0.000e+00
    layer 19 p 19 swa E 1024 scale 1.0000 | maxR 7.87186 maxB 1.24219 maxA 10.3206 | f16 max 2.942e-03 p999 1.981e-03 rms 4.585e-04 | res max 2.700e-06 rms 2.198e-07 | bf16 max 2.131e-02 rms 3.690e-03 | drop15 max 2.816e+00 rms 6.017e-02 | f64 max 0.000e+00
    layer 20 p 20 swa E 1024 scale 1.0000 | maxR 7.87534 maxB 1.19531 maxA 11.5738 | f16 max 2.502e-03 p999 1.241e-03 rms 2.991e-04 | res max 1.948e-06 rms 1.431e-07 | bf16 max 1.708e-02 rms 2.383e-03 | drop15 max 1.231e+00 rms 2.585e-01 | f64 max 0.000e+00
    layer 21 p 21 swa E 1024 scale 1.0000 | maxR 7.89738 maxB 1.25781 maxA 11.6696 | f16 max 2.272e-03 p999 1.334e-03 rms 2.287e-04 | res max 1.775e-06 rms 1.069e-07 | bf16 max 1.726e-02 rms 1.815e-03 | drop15 max 4.177e+00 rms 7.486e-02 | f64 max 0.000e+00
    layer 22 p 22 swa E 1024 scale 1.0000 | maxR 7.8206 maxB 1.21875 maxA 13.2344 | f16 max 2.726e-03 p999 1.286e-03 rms 2.553e-04 | res max 1.579e-06 rms 9.009e-08 | bf16 max 2.285e-02 rms 2.067e-03 | drop15 max 2.379e+00 rms 1.556e-01 | f64 max 0.000e+00
    layer 23 p 23 glb E 1024 scale 1.3466 | maxR 10.6132 maxB 1.32812 maxA 20.5612 | f16 max 4.343e-03 p999 1.596e-03 rms 2.951e-04 | res max 2.502e-06 rms 8.514e-08 | bf16 max 4.000e-02 rms 2.345e-03 | drop15 max 3.003e+00 rms 4.144e-01 | f64 max 0.000e+00
    layer 24 p  6 swa E 1024 scale 1.0000 | maxR 7.87357 maxB 1.53125 maxA 14.2131 | f16 max 3.758e-03 p999 2.288e-03 rms 5.326e-04 | res max 3.381e-06 rms 2.620e-07 | bf16 max 2.896e-02 rms 4.287e-03 | drop15 max 5.128e+00 rms 5.524e-01 | f64 max 0.000e+00
    layer 25 p  7 swa E 1024 scale 1.0000 | maxR 7.93749 maxB 1.40625 maxA 14.4592 | f16 max 3.401e-03 p999 1.911e-03 rms 4.190e-04 | res max 2.512e-06 rms 1.749e-07 | bf16 max 3.139e-02 rms 3.353e-03 | drop15 max 6.701e+00 rms 4.900e-01 | f64 max 0.000e+00
    layer 26 p  8 swa E 1024 scale 1.0000 | maxR 7.96033 maxB 1.57812 maxA 14.533 | f16 max 4.040e-03 p999 1.778e-03 rms 3.501e-04 | res max 2.857e-06 rms 1.578e-07 | bf16 max 2.822e-02 rms 2.784e-03 | drop15 max 3.991e+00 rms 2.047e-01 | f64 max 0.000e+00
    layer 27 p  9 swa E 1024 scale 1.0000 | maxR 7.95917 maxB 1.70312 maxA 15.2663 | f16 max 3.347e-03 p999 1.433e-03 rms 2.857e-04 | res max 2.229e-06 rms 1.055e-07 | bf16 max 2.977e-02 rms 2.270e-03 | drop15 max 6.561e+00 rms 4.780e-01 | f64 max 0.000e+00
    layer 28 p 10 swa E 1024 scale 1.0000 | maxR 7.95407 maxB 1.25 maxA 14.0667 | f16 max 2.783e-03 p999 1.596e-03 rms 3.550e-04 | res max 2.355e-06 rms 1.363e-07 | bf16 max 2.221e-02 rms 2.832e-03 | drop15 max 2.952e+00 rms 7.667e-01 | f64 max 0.000e+00
    layer 29 p 11 glb E 1024 scale 1.3466 | maxR 10.7448 maxB 1.3125 maxA 18.7247 | f16 max 3.011e-03 p999 9.306e-04 rms 1.483e-04 | res max 2.492e-06 rms 5.069e-08 | bf16 max 2.822e-02 rms 1.198e-03 | drop15 max 3.703e+00 rms 2.638e-01 | f64 max 0.000e+00
    layer 30 p 12 swa E 1024 scale 1.0000 | maxR 7.93433 maxB 1.75 maxA 12.5864 | f16 max 4.006e-03 p999 2.129e-03 rms 4.668e-04 | res max 3.375e-06 rms 2.312e-07 | bf16 max 2.966e-02 rms 3.724e-03 | drop15 max 1.068e+01 rms 9.598e-02 | f64 max 0.000e+00
    layer 31 p 13 swa E 1024 scale 1.0000 | maxR 7.88785 maxB 1.69531 maxA 12.9077 | f16 max 3.083e-03 p999 2.129e-03 rms 4.474e-04 | res max 3.290e-06 rms 2.133e-07 | bf16 max 2.556e-02 rms 3.549e-03 | drop15 max 2.685e+00 rms 7.301e-02 | f64 max 0.000e+00
    layer 32 p 14 swa E 1024 scale 1.0000 | maxR 7.85519 maxB 1.48438 maxA 12.1258 | f16 max 3.259e-03 p999 1.911e-03 rms 3.873e-04 | res max 2.744e-06 rms 1.738e-07 | bf16 max 2.607e-02 rms 3.134e-03 | drop15 max 1.833e+00 rms 8.584e-02 | f64 max 0.000e+00
    layer 33 p 15 swa E 1024 scale 1.0000 | maxR 7.90093 maxB 1.28125 maxA 14.409 | f16 max 3.616e-03 p999 2.054e-03 rms 4.202e-04 | res max 3.737e-06 rms 2.207e-07 | bf16 max 2.693e-02 rms 3.352e-03 | drop15 max 1.563e+00 rms 1.475e-01 | f64 max 0.000e+00
    layer 34 p 16 swa E 1024 scale 1.0000 | maxR 7.85433 maxB 1.52344 maxA 12.8588 | f16 max 3.629e-03 p999 1.911e-03 rms 4.508e-04 | res max 3.073e-06 rms 2.088e-07 | bf16 max 2.692e-02 rms 3.615e-03 | drop15 max 4.236e+00 rms 6.777e-01 | f64 max 0.000e+00
    layer 35 p 17 glb E 1024 scale 1.3466 | maxR 10.6338 maxB 1.46094 maxA 20.0661 | f16 max 4.590e-03 p999 1.114e-03 rms 1.940e-04 | res max 2.278e-06 rms 6.147e-08 | bf16 max 4.244e-02 rms 1.552e-03 | drop15 max 5.637e+00 rms 2.669e-01 | f64 max 0.000e+00
    layer 36 p  6 swa E 1024 scale 1.0000 | maxR 7.87988 maxB 1.53125 maxA 14.0853 | f16 max 3.556e-03 p999 2.288e-03 rms 5.331e-04 | res max 2.957e-06 rms 2.571e-07 | bf16 max 2.819e-02 rms 4.308e-03 | drop15 max 4.994e+00 rms 5.697e-01 | f64 max 0.000e+00
    layer 37 p  7 swa E 1024 scale 1.0000 | maxR 7.91711 maxB 1.40625 maxA 14.6912 | f16 max 3.950e-03 p999 1.911e-03 rms 4.122e-04 | res max 2.838e-06 rms 1.698e-07 | bf16 max 3.104e-02 rms 3.291e-03 | drop15 max 6.690e+00 rms 4.907e-01 | f64 max 0.000e+00
    layer 38 p  8 swa E 1024 scale 1.0000 | maxR 7.9313 maxB 1.57812 maxA 14.4384 | f16 max 3.731e-03 p999 1.715e-03 rms 3.417e-04 | res max 2.877e-06 rms 1.576e-07 | bf16 max 2.770e-02 rms 2.736e-03 | drop15 max 4.075e+00 rms 1.947e-01 | f64 max 0.000e+00
    layer 39 p  9 swa E 1024 scale 1.0000 | maxR 7.96562 maxB 1.70312 maxA 14.9802 | f16 max 3.641e-03 p999 1.382e-03 rms 2.782e-04 | res max 3.462e-06 rms 1.040e-07 | bf16 max 2.992e-02 rms 2.226e-03 | drop15 max 6.341e+00 rms 4.364e-01 | f64 max 0.000e+00
    layer 40 p 10 swa E 1024 scale 1.0000 | maxR 7.9565 maxB 1.25 maxA 14.2923 | f16 max 2.725e-03 p999 1.540e-03 rms 3.516e-04 | res max 2.112e-06 rms 1.363e-07 | bf16 max 2.788e-02 rms 2.826e-03 | drop15 max 2.953e+00 rms 7.728e-01 | f64 max 0.000e+00
    layer 41 p 11 glb E 1024 scale 1.3466 | maxR 10.7462 maxB 1.3125 maxA 17.3197 | f16 max 3.655e-03 p999 8.977e-04 rms 1.413e-04 | res max 1.977e-06 rms 4.841e-08 | bf16 max 2.672e-02 rms 1.124e-03 | drop15 max 3.843e+00 rms 2.457e-01 | f64 max 0.000e+00
    layer 42 p 12 swa E 1024 scale 1.0000 | maxR 7.95346 maxB 1.75 maxA 12.2035 | f16 max 3.814e-03 p999 2.129e-03 rms 4.744e-04 | res max 3.438e-06 rms 2.347e-07 | bf16 max 3.294e-02 rms 3.788e-03 | drop15 max 9.262e+00 rms 8.066e-02 | f64 max 0.000e+00
    layer 43 p 13 swa E 1024 scale 1.0000 | maxR 7.91057 maxB 1.69531 maxA 13.301 | f16 max 3.125e-03 p999 2.054e-03 rms 4.555e-04 | res max 3.135e-06 rms 2.209e-07 | bf16 max 2.528e-02 rms 3.657e-03 | drop15 max 2.691e+00 rms 7.696e-02 | f64 max 0.000e+00
    layer 44 p 14 swa E 1024 scale 1.0000 | maxR 7.88663 maxB 1.48438 maxA 12.1272 | f16 max 3.082e-03 p999 1.911e-03 rms 3.950e-04 | res max 2.405e-06 rms 1.792e-07 | bf16 max 2.582e-02 rms 3.135e-03 | drop15 max 1.885e+00 rms 8.511e-02 | f64 max 0.000e+00
    layer 45 p 15 swa E 1024 scale 1.0000 | maxR 7.89237 maxB 1.28125 maxA 14.131 | f16 max 3.407e-03 p999 2.129e-03 rms 4.300e-04 | res max 3.469e-06 rms 2.335e-07 | bf16 max 2.984e-02 rms 3.452e-03 | drop15 max 1.493e+00 rms 1.469e-01 | f64 max 0.000e+00
    layer 46 p 16 swa E 1024 scale 1.0000 | maxR 7.86989 maxB 1.52344 maxA 12.2934 | f16 max 3.062e-03 p999 1.843e-03 rms 4.538e-04 | res max 2.812e-06 rms 2.136e-07 | bf16 max 2.526e-02 rms 3.607e-03 | drop15 max 4.272e+00 rms 6.881e-01 | f64 max 0.000e+00
    layer 47 p 17 glb E 1024 scale 1.3466 | maxR 10.6957 maxB 1.46094 maxA 18.7879 | f16 max 4.314e-03 p999 1.037e-03 rms 1.833e-04 | res max 2.170e-06 rms 5.552e-08 | bf16 max 3.798e-02 rms 1.467e-03 | drop15 max 6.292e+00 rms 2.575e-01 | f64 max 0.000e+00
    thresholds: rms <= 1.0e-03, p999 <= 4.0e-03, max <= 1.6e-02
    control f64: max 0.000e+00 over 48 layers: OK
    mutant drop15: FAIL as it must (48 of 48 layers over a threshold)
    mutant bf16: FAIL (48 of 48 layers over a threshold)
    VERDICT f16: PASS (48 layers) -> PORT_BIAS_RES=0

The self-test builds three synthetic layers and must report each of its four checks; built with `-DBFS_RED=1`
(no rounding), `2` (no threshold) or `3` (no position scale) it reports itself broken.
Not shown here: the order in which the card's matrix unit adds the sixteen products, and the kernel itself.
