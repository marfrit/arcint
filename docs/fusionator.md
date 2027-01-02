# Fusionator — Developer Guide

Fusionator is `arcint`'s trace-to-fusion toolchain: a `ggml` trace writer (`0276`–`0279`,
`0289`–`0292`), a per-backend trace exporter (`0278` OpenCL, `0730`/`0731` SYCL), the
`fusionator` analyzer, and the fusion catalogue each backend declares into the trace
header. It answers one question — *where does a graph's time go, node by node, and which
fusions fired* — and it is the instrument the laminar-fusion work is landed against.

Everything below is `code` unless a measurement is named.

## 1. The knobs

| knob | backend | default | what it does |
|---|---|---|---|
| `GGML_OPENCL_FUSIONATOR_TRACE` | OpenCL | off | path: write a `fusionator-trace` file |
| `GGML_SYCL_FUSIONATOR_TRACE` | SYCL | off | the same, under SYCL names |
| `…_STEPS` | both | `2` | graphs recorded per phase |
| `…_SKIP` | both | `0` | warm-up graphs skipped before recording |
| `…_FLAGS` | both | — | label written into the header `run` object |
| `GGML_SYCL_FTRACE_DRAIN` | SYCL | off | force calibrated per-node drain-and-clock mode instead of hardware markers |
| `GGML_OPENCL_FTRACE_TIMELINE` | OpenCL | unset | `<file>`: one graph's device timeline (span, busy, idle gaps, launches by kernel) |

The neutral writer (`ggml/src/ggml-ftrace.cpp`) reads both name sets: the **OpenCL name wins
knob by knob** when both are set, and a knob whose OpenCL text is unset falls back to the
SYCL text — so a process runs one backend's trace. Unset: nothing is read, measured,
allocated, set or written, and the queue keeps the properties it had.

Full semantics, the per-switch measurement record, and the switch rows:
[`docs/switches.md`](switches.md) (`GGML_SYCL_FUSIONATOR_TRACE`, `GGML_SYCL_FTRACE_DRAIN`,
`GGML_OPENCL_FUSIONATOR_TRACE`).

## 2. What a trace is

A `fusionator-trace` JSON-lines file (`0276`–`0277`, schema `fusionator-trace`, header
version `1.0`; **`1.1`** once a fusion catalogue is declared):

- **one header** with the producer, the device row (`bandwidth_gbs`, `launch_cost_us`, each
  with the method that measured it), the run's facts (model, `n_ctx`, `n_ubatch`, KV types,
  flags, `warm`, `steps`, `skip`, `depth_tokens`), and — in 1.1 — `fusion_catalogue`;
- **one record per executed graph node**: the node's name, outputs, inputs by tensor id,
  split, kernel name, and `device_us`. A node whose device stamps could not be read is
  written with `device_us: null` and `device_us_absent` (`view`, `fused-member`,
  `not-measured`) and one WARN — never left out;
- the graph's node count, rows and position on its first node;
- launches no node owns in `ggml.unattributed_launches` / `ggml.unattributed_device_us` on
  the graph's first node.

## 3. The SYCL exporter (`0730`, hardened by `0731`)

`0701` wired `ggml-ftrace` into `ggml-sycl`'s graph loop and tagged the `MUL_MAT`,
`FLASH_ATTN_EXT` and fused dispatch paths with `g_sycl_ftrace_kernel` — but it bracketed
every node with `st->wait()` before and after, so `device_us` was host wall clock including
the drain, and the header carried nominal figures.

`0730` replaced that:

- queues are created with `sycl::property::queue::enable_profiling()` **only while the knob
  is on** (`dpct/helper.hpp`, both `create_queue_impl` overloads);
- the node loop brackets itself with one-work-item device kernel **markers**: one at graph
  begin, one after each node's burst, one at graph end. A node's `device_us` is the device
  time between the previous marker's end and this marker's start; the markers' own runs are
  accounted separately and the residual lands in `ggml.unattributed_device_us`;
- a runtime ordering self-check (`marker_start >= work_end`) runs at init, and a single
  `st->wait()` at graph end harvests the events;
- `GGML_SYCL_GRAPH` capture is **bypassed while tracing**: a captured command graph replays
  without the node loop, so the bracket would record only the capture pass;
- `GGML_SYCL_FTRACE_DRAIN=1` (or a queue without profiling/ordering) selects calibrated
  per-node drain-and-clock mode: the per-node fence floor `t_floor` (median of tiny/NOP ops
  in the graph, falling back to an init NOP drain probe) is subtracted and
  `sum(cal_ns)` is reconciled against the untraced wall clock.

The exporter writes its calibration into the header `run` object (`sycl_ftrace_mode`,
`sycl_ftrace_marker_ordered`, `sycl_ftrace_marker_floor_ns`,
`sycl_ftrace_marker_self_ns`, `sycl_ftrace_drain_floor_ns`,
`sycl_ftrace_untraced_wall_ns`) and logs one `ftrace-reconcile` INFO line per traced graph
separating GPU compute from launch bubbles or removed drain floor.

**Known limit, stated in the trace:** `ggml-sycl` submits through direct queue calls with no
central launch wrapper, so `launches` is 1 per measured node and `kernels_json` is never
filled; a two-kernel dispatch (q8_1 quantize plus GEMM) is timed as one window named by its
dominant kernel.

**A traced run is not a speed figure.** Per-node submission cost is paid only under the
knob; the knob's own WARN says so.

Measured on Arc Pro B60 (`8086:e211`), driver `1.15.39122+11` (`measured-here`):
`marker_ordered=true`, `marker_floor=2.50 us`, `marker_self=0.31 us`,
`drain_floor=7.90–7.95 us`; prefill `hw-marker` 908.82 ms/step (2.04 ms markers) vs
`drain-calibrated` 917.63 ms/step (0.97 % agreement); `dspark-verify` `hw-marker`
71.72–72.16 ms vs `drain-calibrated` 74.17–74.93 ms (`ratio` 1.016–1.026 against the
untraced wall 73.01 ms); both traces valid (`OK 34,317 records, 3 phases, 6 steps,
3 warnings`).

The OpenCL exporter (`0278`) is the twin: per-launch `cl_event` device time, the probe row,
and the same writer.

## 4. The workflow

```bash
# 1. record a trace of the served graph (pick one backend's knob set)
GGML_SYCL_FUSIONATOR_TRACE=/tmp/trace.jsonl GGML_SYCL_FUSIONATOR_STEPS=4 \
GGML_SYCL_FUSIONATOR_SKIP=1 arcint --engine llama --gguf <model>.gguf --device B70 …

# 2. validate the file
fusionator validate /tmp/trace.jsonl

# 3. analyze against the reviewed ggml op map
fusionator analyze --opmap contrib/fusionator/ggml-opmap.json --out out/ /tmp/trace.jsonl

# 4. optional: emit kernels from a kornels.json
fusionator codegen --backend sycl --out out/ <kornels.json>
```

`fusionator` (installed binary, not in this repository) has three subcommands:
`validate [--max-errors N] [--allow-truncated-tail] [--quiet] <trace>`,
`analyze --opmap <file> --out <dir> <trace>`,
`codegen [--backend opencl|sycl] [--id <id>] --out <dir> <kornels.json>`.

**The op map** is `contrib/fusionator/ggml-opmap.json` (schema `fusionator-opmap` 1.0): every
name `ggml_op_desc` can print in the applied series is a key, each with a class
(`pointwise`, `layout`, `reduction`, `contraction`, `attention`, `gather`, `opaque`) and,
where it applies, `order_free` and `arity`. `tests/python/test_fusionator_opmap.py` holds the
file against the applied tree's `ggml.c`.

**The second instrument is the hardware timeline.** `unitrace` (`2.4.1` was used on the
recorded card windows) gives the device-side kernel list, GRF and SLM use, and per-kernel
time; `xe2-isa-lint --max-spill 0` audits the compiled zebin for spills on both AOT targets
(`bmg-g21`, `bmg-g31`); a standalone device-ASan compile
(`icpx -fsycl -Xarch_device -fsanitize=address`) checks the kernel under the sanitizer.
Pairing a Fusionator op trace with a `unitrace` timeline is how the top obstacles in a step
are ranked: the trace names the node, `unitrace` names the kernel and its cost.

## 5. The fusion catalogue invariant

Every fusion a backend can fire is declared into the trace header with
`ggml_ftrace_add_fusion()` **before the first recorded graph** (`0289`–`0292`), so the
analyzer can resolve a trace group to a name, a chain and a state. The header then says
`1.1` and lists them in call order.

The SYCL catalogue lives in `ggml/src/ggml-sycl/ggml-sycl-fusions.h`:

- `#define GGML_SYCL_FUSION_COUNT 27`;
- `ggml_sycl_fusion_descs[GGML_SYCL_FUSION_COUNT]` — one entry per fusion, **in the node
  loop's `compute_one` order**: the loop's 22 `fused_name_out` names, then
  `ssm_conv_window`, then the four dense GEMM arms (`dense_i8_dpas`, `dense_esimd`,
  `gemm_dnnl`, `gemm_mkl`);
- `ggml_sycl_fusion_state(id, facts)` — the state rule (`0286`): the fusion's own switch
  first (`off`), then a build or a device this process lacks (`downgraded`, the `DOWNGRADE`
  key grammar), else `on`. The `switch` field is the switch's text, e.g.
  `GGML_SYCL_ENABLE_FUSION (default on; 0 turns it off)`;
- `GGML_SYCL_ENABLE_FUSION` is the master switch of the matchers.

Four cells hold the invariant (all device-free text checks, run against an applied llama
tree):

| cell | holds |
|---|---|
| `tests/python/test_ftrace_sycl_sites.py` | table has 27 entries and `GGML_SYCL_FUSION_COUNT 27`; every `*fused_name_out = "…"` the node loop emits has a table row; the declaration runs inside the graph bracket before the header; the queue profiling property is gated on the knob; the graph capture is bypassed while tracing |
| `tests/python/test_ftrace_fusions_sites.py` | the pure header's table is the loop's, name for name, in the loop's order; the declaration reads the gate fields, not a copy |
| `tests/python/test_ftrace_fusions_run.py` | the catalogue's path through the writer: header JSON key order, each refused call's exact WARN |
| `tests/test-sycl-fusions.cpp` (llama tree) | the state rule per id, device-free |

`test_every_loop_fusion_is_declared` is the cell that catches the defect class that slipped
past two reviews: `0768` emitted `*fused_name_out = "mm_f32_k16_sub_bias"` while the table
declared no row, so the trace carried a group the analyzer could not resolve. The fix
(`0778`) folded the row into the table and added the cell; `0779` grew the table to 27.

## 6. Checklist — landing and settling a new laminar fusion

A laminar fusion is a sub-group, zero-SLM, zero-barrier fusion of a node chain (see
`0779`'s `rms_norm_mul_sigmoid_mul` and `row_sum_norm_scale` for two worked examples, and
`0778`'s `silu_dmmv_q8_0` / `dmmv_q8_0_scale` / `dot_sigmoid_mul_add`).

1. **Find the chain in a trace.** Record a Fusionator trace of the served graph; rank the
   nodes by excess `actual - ideal` against the probed `bandwidth_gbs`; name the physical
   obstacle. Do not tune a side-lever while a bigger obstacle sits above it.
2. **Write the matcher and the kernel** in `ggml-sycl.cpp` behind the master switch
   (`GGML_SYCL_ENABLE_FUSION`), stamping `g_sycl_ftrace_kernel` and `*fused_name_out`.
3. **Declare it in the catalogue** — a row in `ggml_sycl_fusion_descs` at the exact
   `compute_one` position, `GGML_SYCL_FUSION_COUNT` bumped, the state `switch`/`case`
   renumbered, `tests/test-sycl-fusions.cpp`'s `k_expect`/`S1` extended, and the
   `test_ftrace_sycl_sites.py` count pin bumped. Skipping this is the `0768` defect.
4. **Prove the fire rate.** A lever measured on a workload where it cannot fire is not
   measured: the trace must show `fires > 0` at the served shapes (prefill and decode),
   and a `fires == 0` leg is discarded, never counted as "no speedup".
5. **Gate correctness.** CPU-twin parity of the fused kernel against the unfused chain
   (`max_err = 0` where the fusion is bit-exact, e.g. through runtime-`opaque`
   `bit_cast` XOR rounding barriers), `test-backend-ops` on the affected op, and the
   answer-level bar: mean KL at most 0.03 nats worse than the baseline arm, argmax
   agreement at most one point lower, right facts and needle.
6. **Audit the ISA.** `xe2-isa-lint --max-spill 0` clean on both AOT targets; zero SLM,
   zero barriers, zero non-constant-indexed local arrays for a laminar fusion.
7. **Price it on the card.** Interleaved A/B of the served configuration with the trace off
   (a traced run is not a speed figure). Log the delta in launches/token and in t/s.
8. **Settle it binary.** Default-ON if the card A/B proves it; otherwise delete it — no
   parked default-off switches. A new switch needs its row in
   [`docs/switches.md`](switches.md) with the evidence class and the proof record, and the
   lever policy of [`docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`](decisions/2026-12-18-audited-levers-off-unless-proven.md)
   holds every lever to its shipped default.

## 7. Where the record lives

- `contrib/llama.cpp/patches/0276`–`0279`, `0289`–`0292` — writer, OpenCL adapter, catalogue.
- `contrib/llama.cpp/patches/0701`, `0730`, `0731` — SYCL hooks, exporter, calibration.
- `contrib/llama.cpp/patches/0766`, `0768`, `0776`, `0778`, `0779` — catalogue rows and the
  fusions they declare.
- `contrib/fusionator/ggml-opmap.json` — the reviewed op map.
- `tests/python/test_ftrace_*.py`, `tests/python/test_fusionator_opmap.py` — the cells.
- `tools/ftrace_launch_compare.py` — launch-count comparison of a trace against a shim's
  counter file.
- `docs/campaigns/movetosycl.md` §45–§49 — the SYCL fusion waves, the catalogue gap and the
  live B70 `unitrace` dissection, with their measured rows.
- [`docs/switches.md`](switches.md) — every knob, its class and its evidence.
