# fusionator-trace — what the device ran, node by node, and which fusions the run could make, so a fusion candidate is priced from a trace

**Open.** The trace (0276-0279) and its fusion catalogue (0289-0292) are on `development` and card-proven on the
Arc Pro B60; the analyzer's calibration is paused (operator, 2026-12-01); per-kernel device time needs schema 1.2.

## Charter

A fusion removes launches and round trips through device memory, and what it buys depends on which nodes it removes,
how long each of them ran on the device, and how many launches a graph loses. Before this line none of that was on
one record: the pin's profiling build names each launch's kernel and tensor, but not the graph's edges, the phase or
the fused groups, and it is a build of its own; and a fusion that did not fire left no mark anywhere. This campaign gives the OpenCL backend an opt-in trace: one record per executed graph node with its
kernel, its device time from the launch's own event, its inputs by tensor id, its phase and step and its fused group,
plus a header with the run's facts, a device probe and, since 0289-0292, the catalogue of the fusions the node loop
can make with the state of each in the run.

The trace is producer-neutral: a separate tool, the trace's analyzer, reads it and ranks chains of launches that
could be one launch. The analyzer is not part of this repository. This campaign owns the producer side (the patches),
the use of the traces to price and check fusion candidates, and the open questions that the measurements put to the
analyzer.

## Reference to follow

| reference | mechanism | arcint's item | class |
|---|---|---|---|
| llama.cpp, the pin (`3e4dfa8`): `ggml/src/ggml-opencl/ggml-opencl.cpp:384-430` (`ProfilingInfo`), `:1060-1186` (`flush_profiling_batch`, `write_profiling_info`, `enqueue_ndrange_kernel`), the build option `GGML_OPENCL_PROFILING` (`ggml/CMakeLists.txt:267`) | one event per kernel launch on a profiling queue; the kernel's time is `END - START` of its event; the op's name and the kernel's name; a CSV and a Chrome trace at the end | 0278: the same event and `END - START` per launch, summed per graph node, behind a run-time knob instead of a build option; 0277 adds the graph's edges, the phase, the step and the fused groups | `code` |
| the same file `:7070` (`GGML_OPENCL_DISABLE_FUSION`) and `ggml/src/ggml-impl.h:711` (`ggml_can_fuse`), with the node loop's own fusion gates | which fusions the node loop may take, and the one switch that turns them all off | 0291/0292: each catalogue entry's state is read from the same fields, switch texts and built kernels the loop's gates read | `code` |

The pin's profiling option says it increases overhead (its CMake text); its overhead was not measured here.

## Gate

- **Off is nothing.** With the knob unset no trace line, no file, no probe, no queue property, and the launch count of
  every kernel name equal to the build without the trace; the answers right; the strings another switch's tests pin
  byte-identical.
- **Complete.** With the knob set, every launch an independent launch counter (an `LD_PRELOAD` library around the
  enqueue) sees is named in the trace, and none is left unattributed.
- **Valid.** Every trace validates with the trace's reader; a 1.1 header (with a catalogue) also with the 1.0 reader,
  which must accept it with its version warning.
- **The catalogue says the run.** Every switch setting the catalogue can describe (default, each word, a program made
  not to build, `GGML_OPENCL_DISABLE_FUSION=1`) lists exactly the states and `DOWNGRADE` keys the backend took, each
  row with a red twin that fails on the same check.
- **Red first.** The tests are their own patches (0276, 0289), red against stubs; each rule has a red arm that fails
  its own rows.
- **The trace is an instrument, not a speed.** Device time from a trace compares arms on one card and one build; a
  speed claim comes from untraced served pairs under the per-phase gate of `CLAUDE.md`.
- **The analyzer's calibration** has no bar on the record: it is paused (Open).

## Current state

All figures `measured-here` on the Arc Pro B60 capped at 200 W, a served Inkling 2 Mini IQ4_NL request in its
production configuration (K q8_0 / V q4_0, ubatch 1,024, DSpark width 3), unless a row says otherwise. The trace has
not run on the Arc Pro B70.

### The record (fusionator-trace 1.0, patches 0276-0279)

JSON lines (`code`, `ggml/src/ggml-ftrace.cpp` in the applied tree):

| line | what it carries |
|---|---|
| header (once, at the first recorded graph) | `schema`, `version`; `producer` (ggml's version and commit, the backend, the adapter); `device`: its name, driver, `bandwidth_gbs` and `launch_cost_us`, each a `value` with the `method` that measured it; `run`: the model, `n_ctx`, `n_ubatch`, the KV types, the flags, `warm`, `steps`, `skip`, `depth_tokens`; from 1.1 `fusion_catalogue` |
| node (one per executed node, in the order the graph runs them) | `phase`, `step`, `id`; `op`, `dtype`, `ne`, `nb`; `inputs` by the producing node's id (a leaf by its name and kind); `view`/`view_of`, `inplace`/`inplace_of`; `kernel` (the node's first launch), `device_us`, `launches`; `fused` (`group`, `name`, `lead`); `ggml.kernels` (launch counts by name, when a node launched more than one kernel); `ggml.skipped` with its reason |
| the first node of each graph, in addition | `ggml.split`, `ggml.graph_nodes`, `ggml.omitted_empty`, the ubatch's `ggml.rows` and `ggml.pos0`, and the launches no node owns (`ggml.unattributed_launches`, `ggml.unattributed_device_us`) |

- **Device time** (`code`, 0278) is the sum over a node's launches of each event's `END - START`. The gap between two
  launches is in no record, so a launch's host-side cost never shows in `device_us`. A fused group's launches land on
  its lead; its members are written with `device_us: null` and the reason `fused-member`. A node whose stamps could not
  be read is written `not-measured`, never left out, with one WARN a process per cause.
- **Phase and step** (`code`, 0277/0279): the producer names the phase (`prefill`, `decode`, `mtp`, `dspark-verify`,
  `other`), and a record's `step` is the graph index within that phase; only a phase the producer did not name falls
  back to the ubatch's rows. A graph of the same ubatch as the one before it is a split of its step.
  `GGML_OPENCL_FUSIONATOR_STEPS` (default 2) and `GGML_OPENCL_FUSIONATOR_SKIP` (default 0) choose which graphs of
  each phase are recorded.
- **Depth.** The writer keeps one record's worth per node and nothing that would let a reader rebuild an earlier
  graph; the CHANGELOG names this `format=v1-only`, `depth=schema`.
- **The probe** (`code`, 0278): once, at the traced context's creation, a read kernel over 1024 MiB of random bytes
  with a read-back check, and 10,000 minimal launches end to end; each the median of nine, its method text written
  into the header. Its buffers (1 GiB on the device, 1 GiB of host memory) are released after it. A queue that cannot
  be profiled makes the probe refuse, and no trace is written.
- **Coverage** (`code`): every `clEnqueueNDRangeKernel` of the backend and its two flash-attention files (3,425 sites)
  is hooked, and so are the copy and fill commands, which carry their command's name and no kernel. A second device
  is refused with one WARN and is not traced.

On the card (`measured-here`):

- Knob unset: no trace line, no file, the same launch count for every kernel name as the build without the trace,
  the answers right.
- Knob set: every launch the independent counter saw is named in the trace, 58 kernel names, none differs,
  0 unattributed (64 prompt tokens, 16 generated, the drafter off). The probe read 445.1 GB/s (98 % of the card's
  456 GB/s) and 2.28 us a launch; the traces of the conv-chain arms read 2.18 to 2.21 us. Two phase traces (a
  3,600-token prompt, 32 generated, the drafter on and off) validate with 32,147 and 31,201 records.
- Two counts of kernel names exist and are not to be mixed: by every launch (what the launch counter counts: 58 in
  the completeness run, the trace the same 58) and by each node's first launch (50 in that run; 60 over the two
  phase traces together, which by every launch name 68, 8 of them only as a later launch of a multi-launch node).
- Not shown: the `mtp` phase (Inkling 2 Mini has no MTP head).

### Cost

- **Off** (`code`): one atomic read on a relaxed flag per writer call and one static read per enqueue site; no
  event is created, no queue property requested, no probe run, no file opened, and the run's facts are not asked for.
- **On** (`code`): the queue is created with profiling; every launch keeps its event; the end of each traced graph
  waits for that graph's own events, a host wait an untraced request does not pay (the backend's `graph_compute` has
  no completion point of its own: its launches are asynchronous); one write and flush per record; the probe once.
  The process says so at start: `timings under this knob are not speed figures`.
- **Not measured:** how much slower a traced request is than an untraced one. The line never reads a speed from a
  trace; served figures come from untraced pairs.

### The fusion catalogue (fusionator-trace 1.1, patches 0289-0292)

Written as 0284-0286 and applied after the conv tail's default (0288) as 0289-0291; 0284-0287 stay unused, and the
comments inside the three patches still say 0284-0286 (`code`). 0292 adds the conv tail's two entries.

The header's `fusion_catalogue` lists the node loop's fusions in loop order, each with `name`, `chains` (the op
sequences its groups carry; a run of one op as `{"op": ..., "repeat": true}`), `state`, and `reason` and `switch`
where they are not empty (`code`, 0290/0291). The state is read once a process, at the first traced graph, from the
facts the loop's gates read (`code`, the pure rule in `ggml-opencl-fusions.h`):

1. `GGML_OPENCL_DISABLE_FUSION` set: every fusion `off`;
2. else the fusion's own switch says off: `off`, with the switch's reason;
3. else the process lacks what the fusion needs (a kernel not built, a device family the kernel was not written for,
   a build without the kernels): `downgraded`, its reason a `DOWNGRADE` key, the backend's own key where it already
   logs one for that condition; no new log line is printed;
4. else `on`.

A match that an `on` fusion refuses at one place is no state of the run: that site shows in the trace as the unfused
chain, or, for the conv tail, as the next shorter form's group after its `DOWNGRADE` line. The gating fold of 0051 is
no entry: its nodes are skipped, never a fused group (`code`).

The 21 entries (`code`, 0291/0292) and their state on an Intel build with no switch set (`measured-here` on the B60):

| entry | chains | switch | state |
|---|---|---|---|
| `ngpt` | RMS_NORM, SCALE, SUB, MUL, ADD, RMS_NORM, SCALE | `GGML_OPENCL_FUSE_NGPT` | on |
| `scale_act` | SCALE, SILU; SCALE, SIGMOID[, SCALE] | `GGML_OPENCL_FUSE_SCALE_ACT` | on |
| `cpy_run` | a run of CPY | `GGML_OPENCL_FUSE_CPY_RUN` | on |
| `topk_moe` | SOFT_MAX, ARGSORT, GET_ROWS, SUM_ROWS, CLAMP, DIV | `GGML_OPENCL_FUSE_TOPK_MOE` | on |
| `topk_moe_sigmoid` | SIGMOID[, ADD], ARGSORT, GET_ROWS, SUM_ROWS, CLAMP or SCALE, DIV (four chains) | `GGML_OPENCL_FUSE_TOPK_MOE` | on |
| `norm_mul_add` | NORM, MUL, ADD | `GGML_OPENCL_DISABLE_FUSION` only | on |
| `group_norm_mul_add` | GROUP_NORM, MUL, ADD | `GGML_OPENCL_DISABLE_FUSION` only | on |
| `moe_bias_glu` | MUL_MAT_ID, ADD_ID, MUL_MAT_ID, ADD_ID, SWIGLU_OAI | `GGML_OPENCL_FUSE_MOE_BIAS_GLU` | on |
| `moe_bias_combine` | ADD_ID, MUL, a run of ADD | `GGML_OPENCL_FUSE_MOE_BIAS_COMBINE`, `GGML_OPENCL_FUSE_MOE_COMBINE` | on |
| `moe_combine` | MUL, a run of ADD | `GGML_OPENCL_FUSE_MOE_COMBINE` | on |
| `rms_norm_mul_add` | RMS_NORM, MUL, ADD | `GGML_OPENCL_FUSE_RMS_ADD` | on |
| `rms_norm_mul_rope` | RMS_NORM, MUL, ROPE | `GGML_OPENCL_FUSE_QK_NORM_ROPE` (opt-in) | off |
| `rms_norm_mul` | RMS_NORM, MUL | `GGML_OPENCL_DISABLE_FUSION` only | on |
| `gdn_cpy` | GATED_DELTA_NET, CPY | `GGML_OPENCL_FUSE_0050` bit 1 | on |
| `sigmoid_mul` | SIGMOID, MUL | `GGML_OPENCL_FUSE_0049` bit 4 | on |
| `ssm_conv_add` | SSM_CONV, ADD | `GGML_OPENCL_FUSE_CONV_ADD` | on |
| `ssm_conv_add_scale` | SSM_CONV, ADD, SCALE | `GGML_OPENCL_FUSE_CONV_ADD` | on |
| `ssm_conv_add_scale_add` | SSM_CONV, ADD, SCALE, ADD | `GGML_OPENCL_FUSE_CONV_ADD` | on |
| `ssm_conv_silu` | SSM_CONV, SILU | `GGML_OPENCL_FUSE_0049` bit 2 | on |
| `rms_norm_scale` | RMS_NORM, SCALE | `GGML_OPENCL_FUSE_0049` bit 1 | on |
| `mul_mat_glu` | MUL_MAT, MUL_MAT, a GLU (seven variants) | `GGML_OPENCL_FUSE_MM_GLU` (Adreno builds only) | downgraded: `path=fallback reason=not-built what=mul_mat_glu` |

**The tail's two entries** (0292, `code`). Each is an entry of its own, because an entry is one fused group's name.
`GGML_OPENCL_FUSE_CONV_ADD` is read as its mode, and the tail's kernels as a fact beside item C's:

| switch | `ssm_conv_add` | `ssm_conv_add_scale`, `ssm_conv_add_scale_add` |
|---|---|---|
| unset or `tail` (the default since 0288) | on | on |
| `1`, `on`, `true`, `yes` | on | off: `GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active` |
| `0`, `off`, `false`, `no` | off: `switched off by GGML_OPENCL_FUSE_CONV_ADD=0` | off |
| item C's program not built | downgraded: `op=SSM_CONV_ADD path=chain reason=not-built` | downgraded, the same key (the dispatch reaches the tail only through item C's gate) |
| the tail's program alone not built | on | downgraded: `op=SSM_CONV_ADD_SCALE path=conv-add reason=not-built` |

**The header's version.** A header with a catalogue says `"1.1"`; without one it is the 1.0 header byte for byte,
so a structure-only trace stays 1.0 (`code`). A declaration the header cannot carry is refused with one WARN and
changes nothing: no name, the header already written, the name already declared, no chains, an unknown state, a
downgrade without a reason (`code`, 0290). With the knob unset nothing is declared and nothing prints.

**Tests and card rows.** On the recipe host, no card (`measured-here`): the state rule 285 of 285 checks (57 of them
red under the 19-entry rule), the source cells 6 of 6, the package's 76 tests; the red arms 15-19 and 21-23 each red
on the rows they name. On the B60 (`measured-here`): the knob unset prints no trace line and keeps every kernel
name's launch count; the default lists the 21 as above, with 176 groups each of the tail's two entries; `1` lists the
tail's two off with item C's reason and no tail group; `0` the three off; a conv + add program and a tail program made
not to build each list their entries downgraded with exactly the key the backend printed;
`GGML_OPENCL_DISABLE_FUSION=1` lists every entry off with no fused group; each trace validates with the 1.0 and the
1.1 reader. The analyzer, run on the default trace, finds the catalogue matched (every entry consistent with the
groups the trace shows, no undeclared group) and ranks no tail chain as new work.

**Why the catalogue.** The analyzer's first reading of an Inkling 2 Mini trace ranked the series' own opt-in
conv + add fusion (0262, off in that run) as new work: its first five prefill rows and first two verify rows were that
chain, about 21 ms modelled a prefill step (`measured-here`). A fusion that did not fire left no mark in the trace,
so nothing told the analyzer it existed.

### How the traces priced fusion candidates

A trace gives a candidate four things: the device time of each node it would remove, by phase and step; the graph's
edges (whether an intermediate has a single consumer, and what the fused kernel would still have to read); the fused
groups and the catalogue (what is already fused, and what could be switched on); and the card's bandwidth and launch
cost from the probe. Two pricings were made from them (`code` for the method, `measured-here` for the inputs):

- **The design's arithmetic**, written into each item's design before the card: the removed nodes' device time,
  minus the bytes the fused kernel must still read at the probe's bandwidth; launches counted from the graph, apart
  from the time.
- **The analyzer's**: a chain's *at stake* figure is the removed nodes' device time plus the removed launches times
  the probe's launch cost, an upper bound; its *modelled saving* is the launch term plus the removed round trips' bytes
  at the probe's bandwidth, capped at the at-stake figure. It ranks by modelled saving within a phase. It holds no
  constant for any card: both terms come from the trace's header.

Each built item was then measured the same way: the device time of the replaced nodes in the trace, 6 traced requests
an arm, the mean with its range; the launches a graph compared graph by graph (on the conv tail, 327 matched graphs);
and served, untraced, alternating pairs for the speed claim. On Inkling 2 Mini's conv chain this priced item C, the
conv tail, the dynamic-tap op C3 and the direct layout C4 (b), and C5's verify-step store was designed from the same
step's node times (its added copies priced by a line fitted through the step's own CONCATs). The predictions against
the measurements are the table in
[inkling2-conv-chain, "Measured against predicted"](inkling2-conv-chain.md#measured-against-predicted), and the four
calibration lessons follow it there: the removed side is exact; the added reads are largely cache-resident; the
analyzer's launch term does not show in device time; an already-fused lead hides its extension.

### Decisions

- The ggml adapter (the writer, the hooks, the phase setter) lives in arcint's patch series, and the analyzer is a
  separate tool that knows a producer only through the trace: operator, 2026-11-29.
- The adapter names the phase of each graph, rather than leaving it to be inferred from a batch's rows: operator,
  2026-11-29.
- The bandwidth and launch-cost probe ships with the adapter and is measured by the backend that records the
  commands: operator, 2026-11-29.
- The analyzer may extend a declared fused lead: a chain led by a declared fusion's kernel that is on in the run, and
  whose following single-consumer nodes could join it, is ranked as `extends <fusion>`, a status of its own, apart
  from new work and from a declared fusion that is off or downgraded: operator, 2026-12-01.
- The analyzer's calibration is paused: operator, 2026-12-01.

### Open

- **The analyzer's calibration** (paused, operator 2026-12-01). Two terms stand against the measurements: what an
  extended or epilogue kernel still reads is not charged, and the launch term is charged in full on a verify step,
  where the served pairs show at most about 0.4 us a removed launch (`measured-here`, the conv-chain lessons 2 and 3).
  No bar is on the record, and none is set while it is paused.
- **`extends <fusion>`** (decided 2026-12-01). An analyzer build that carries the rule, run on the trace with item C
  on, finds the conv tail as three extensions of `ssm_conv_add`: 264 launches a graph removed, the count measured;
  modelled 6.04 ms a 1,024-row chunk against 4.36 ms measured (0.72), and 0.61 ms a verify step against 0.246 ms
  (`measured-here`, the B60 at 200 W, Inkling 2 Mini as above). The shape is now the one that was built; the figures
  carry the two terms of the calibration above. An extension is classed for the answer-level gate, not as bit-exact,
  because the fused kernel's own rounding is not visible in a trace (`code`, the analyzer's rule).
- **Per-kernel device time (schema 1.2).** A node's `kernel` is its first launch, `ggml.kernels` counts launches by
  name, and `device_us` is the node's whole (`code`, 0277/0278). So for a multi-launch node the trace cannot say which
  kernel took the time, and a report that prints the node's kernel can name a cheap preparation kernel for an
  expensive node (`kernel_mul_mm_fewq_prep`, `kernel_moe_route_tiles` are the two cases on record). The proposal is a
  node field `launch_detail: [{"kernel", "launches", "device_us"}]`, written from the events the backend already keeps
  per launch, in a schema 1.2 (`inferred`: not designed in detail, not written).
- **The analyzer's stage-1 bar** (operator, 2026-11-29): traces of two models, Inkling 2 Mini and Qwen3.8-27B, across
  all four phases; (a) the declared fusions it finds match the switches one for one, (b) with known fusions switched
  off it rediscovers them, (c) at least one of its new proposals built by hand and measured against its model. (a) is
  met on the Inkling 2 Mini default trace (above); (b), (c), the 27B traces and the `mtp` phase are not on the record.
- **The B70**: no trace has run on it; the probe's figures and the completeness row would be its own.

## Where it lives

- Patches on `development`: `contrib/llama.cpp/patches/0276`-`0279` (the trace) and `0289`-`0292` (the catalogue),
  each with its section in `contrib/llama.cpp/README.md`; the CHANGELOG's "toward 1.8.5" entries "The Fusionator
  trace, opt-in" and "The trace's fusion catalogue"; the switch rows in `docs/switches.md`
  (`GGML_OPENCL_FUSIONATOR_TRACE`, `GGML_FTRACE_FORCE_MEASURE`).
- In the applied tree: `ggml/include/ggml-ftrace.h` (the contract), `ggml/src/ggml-ftrace.cpp` (the writer),
  `ggml/src/ggml-opencl/ggml-opencl.cpp` (the hooks, the probe, the catalogue's declaration),
  `ggml/src/ggml-opencl/ggml-opencl-fusions.h` (the 21 entries and the state rule), `src/llama-context.cpp` (the run's
  facts and the ubatch).
- In arcint: `src/exec/ftrace_phase.h` (the phase a scope's graphs are computed in); `contrib/fusionator/ggml-opmap.json`
  (the reviewed op map: every op name the applied tree can print, with its class, for the analyzer);
  `tools/ftrace_launch_compare.py`.
- Tests: in the applied tree `tests/test-ggml-ftrace.cpp` (`ftrace-rules`) and `tests/test-opencl-fusions.cpp`
  (`ftrace-fusions-rules`); in arcint `tests/ftrace/cl_launch_count.c` (the independent launch counter),
  `tests/python/test_ftrace_writer_run.py`, `test_ftrace_export_run.py`, `test_ftrace_sites.py`,
  `test_ftrace_launch_compare.py`, `test_ftrace_fusions_run.py`, `test_ftrace_fusions_sites.py`,
  `test_ftrace_fusions_validate.py`, `test_fusionator_opmap.py`.
- Its first user: [inkling2-conv-chain](inkling2-conv-chain.md), whose items were priced and measured on the trace.
