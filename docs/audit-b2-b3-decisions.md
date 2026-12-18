# The four switch defaults of audit B2 and B3: what the record decides

Scope: four switches that shipped a value their own record did not carry. `GGML_OPENCL_FUSE_QK_NORM_ROPE` was
turned on against the card verdict that priced it, `GGML_OPENCL_CONCAT_SMALL_MAX` was raised 64-fold with no
measurement of the prefill path it exists for, and `GGML_OPENCL_GDN_RS_INTEL` and `GGML_OPENCL_MV_Q8_ROWSPLIT_MC`
change the arithmetic of the served path and shipped on without an exactness row.

Rule applied, and it is the rule of the other lever decisions extended to these four: **off by default, on only
if proven** - a lever ships on when a card measurement shows it faster with the answers intact (identical greedy
tokens on the served prompts, mean KL no more than 0.03 nats worse than the baseline arm). A switch whose
recorded verdict says one thing and whose shipped value says another goes back to the verdict. Where the evidence
does not decide, the safe value ships and this note says what would have to be measured to move it.

The measurement source for two of the four is **the lever-evidence card window of 2026-12-18**: one B70, one
pinned binary built from this series, the production unit shape (drafter on, `n-ctx` 524288, `q8_0:q8_0`), and
one lever changed per arm - three production arms (`prod1`, `prod2`, `prod3`) bracketing arms `fq0-1`/`fq0-2`
(`FUSE_QK_NORM_ROPE=0`) and `cc16k-1`/`cc16k-2`/`cc64k` (`CONCAT_SMALL_MAX=16384` / `65536`). Decode rows are the
steady window of a 256-token greedy request (`coder` = a code prompt, `agent` = an explanation prompt, 2048-token
prompt each), reported as tokens a second; a row's spread is the production arms' own spread in the same window.
The other two switches were not in that window at all - their arms were not part of it, which is one reason their
defaults move to off here.

## `GGML_OPENCL_FUSE_QK_NORM_ROPE` - back to off

**What it is.** The q/k RMS norm and its interleaved M-RoPE in one kernel instead of a norm, a store, a reload
and a rope launch (series 0074). The default lives in two places in the same patch (`0568`): the parse table's row
`{ "GGML_OPENCL_FUSE_QK_NORM_ROPE", 1 }` and the context member's comment initializer, which the backend
overwrites at init from the table. The fusion catalogue repeats it as text.

**The measurement, restated.** The window's four rows, arm against the production median:

| row | arm | tokens/s | against production | production spread |
|---|---|---:|---:|---:|
| `fqknr-delta-coder-fq0-1` | off | 8.4369 | -1.70 % | 2.56 % |
| `fqknr-delta-coder-fq0-2` | off | 8.4575 | -1.46 % | 2.56 % |
| `fqknr-delta-agent-fq0-1` | off | 12.7216 | -2.85 % | 2.78 % |
| `fqknr-delta-agent-fq0-2` | off | 12.7006 | -3.01 % | 2.78 % |

Greedy tokens were identical in both arms on both prompt sets, so the fusion is exact on this path. All four
deltas sit inside the production spread: the window does not establish a gain for the fused path, and it does not
establish a loss either - it measured `off` as slightly slower, while the earlier card window that priced the
lever measured the fused arm as slightly slower (a small loss on the coder prompt, equal on the agent prompt),
which is the verdict the switch shipped against. Two windows that disagree inside their own spread are not
evidence for either side, and absence of a proven gain is not a reason to ship a fusion on.

**Decision: off.** `GGML_OPENCL_FUSE_QK_NORM_ROPE=1` remains the opt-in, and the shipped default is 0.

**Shipped default now.** Patch `0568`: the parse table row is `{ "GGML_OPENCL_FUSE_QK_NORM_ROPE", 0 }`, the
member reads `bool fuse_qk_norm_rope = false;`, the comment at the kernel says the switch is off because the wall
was priced and showed no decode gain, and the fusion catalogue keeps `(default off; 1 turns it on)` with its
`opt-in: … =1 turns it on` reason.

**Parse site and value for the pin table.**
`ggml/src/ggml-opencl/ggml-opencl.cpp`, `ggml_cl_lever_default()`:
`{ "GGML_OPENCL_FUSE_QK_NORM_ROPE", 0 }`; the backend takes it as
`backend_ctx->fuse_qk_norm_rope = ggml_cl_lever_default("GGML_OPENCL_FUSE_QK_NORM_ROPE") != 0;`.
Pin value **0**.

**What would reverse it.** A served A/B in one window, production form, where the fused arm beats the off arm by
more than the production spread on **both** prompt sets (coder and agent), with identical greedy tokens on both
and mean KL on the decode path no more than 0.03 nats worse, plus the fusion's own check mode green
(`GGML_OPENCL_FUSE_QK_NORM_ROPE_CHECK=1`, a `r5a_check … GREEN` line at every checked site, none RED). The check
mode alone is not a gain row, and a gain inside the spread is not a gain.

## `GGML_OPENCL_CONCAT_SMALL_MAX` - back to 16384

**What it is.** The element limit up to which a 4-byte CONCAT runs the "one work item per element" kernel instead
of the generic one (series `0580`). Before that patch the limit was `16384`; the patch raised the fallback to
`1048576` - 64-fold - arguing from a single verify-sized copy, with no measurement of the prefill work the knob
was said to be for.

**The measurement, restated.** The window did not get a prefill wall at all: its prefill rows are NOTRUN because
the instance's `prompt_ms` was not captured in that run. What the window does carry is the decode side:

| arm | coder tokens/s | against production | agent tokens/s | against production |
|---|---:|---:|---:|---:|
| production (`1048576`) | 8.5829 (median of 8.6819 / 8.4623 / 8.5829) | - | 13.0946 (median of 13.0946 / 12.7392 / 13.1026) | - |
| `cc16k-1` / `cc16k-2` (`16384`) | 8.9157 / 8.9117 | **+3.9 %** | 13.4183 / 13.3706 | **+2.5 %** |
| `cc64k` (`65536`) | 8.4967 | -1.0 % | 12.7473 | -2.7 % |

Greedy text was identical to the production arm in both `16384` arms. The knob is non-monotonic on this path:
`16384` is the fastest of the three values, `65536` is slower than production. Reads degrade below the element
counts the generic kernel handles well, and the small-copy kernel is the better one only when the copy fits its
shape - the direction the shipped comment already described ("latency bound at a few kilobytes"). Since the prefill
side - the reason the limit was raised - is unmeasured, the 1 MiB value has no basis at all, and the value with a
measured basis is the one this switch had before the raise.

**Decision: 16384.** A start that wants the wide limit sets `GGML_OPENCL_CONCAT_SMALL_MAX` itself.

**Shipped default now.** Patch `0580`: the fallback is `(size_t) 16384`, the comment above the lambda and the
patch's own summary say `default 16384` and that a larger limit stays opt-in.

**Parse site and value for the pin table.**
`ggml/src/ggml-opencl/ggml-opencl.cpp`, `ggml_cl_concat()`:
`const size_t v = e != nullptr ? (size_t) atoll(e) : (size_t) 16384;` inside the `concat_small_max` lambda; the
start reports the value it runs with once (`TAKEN … op=CONCAT … max-elements=`). Pin value **16384**.

**What would reverse it.** A prefill wall row per arm in one window (the same 4096- and 16384-token prompts, a
128-token batch for the small shape), where `1048576` beats `16384` by more than the production spread at both
depths with identical greedy tokens, plus a kernel row showing the CONCAT device time moved in the direction the
wall moved. Decode-side rows do not decide this switch; they do not exercise the copies it selects.

## `GGML_OPENCL_GDN_RS_INTEL` - off

**What it is.** The gated delta net of a speculative verify round (one step, up to 8 tokens, gathered mode) on
the generation kernel with the replay prologue, instead of the generation form with its replay arguments
(series `0580`). It changes the arithmetic of every verify round: the kernel's sums are the generation kernel's
(the plain decode step's), not the reference kernel's own.

**The measurement.** There is none in this record. The card window that shipped with these defaults did not
measure this switch, and no byte-exactness or KL row for it exists - the record that introduced it says as much
for the GDN side ("for GDN not at all", and the KL rows "none separable from another by this KL"). A
numerics-changing default with no exactness row does not ship on.

**Decision: off.** A verify round runs the generation form with its replay arguments until a served-path row
exists.

**Shipped default now.** Patch `0580`: the kernel is built only when the switch is given and non-zero
(`getenv(…) != nullptr && atoi(getenv(…)) != 0`, previously `== nullptr || … != 0`), and the comment and the
patch's summary say `default off, =1 enables` with the reason.

**Parse site and value for the pin table.**
`ggml/src/ggml-opencl/ggml-opencl.cpp`, `load_cl_kernels()`:
`if (getenv("GGML_OPENCL_GDN_RS_INTEL") != nullptr && atoi(getenv("GGML_OPENCL_GDN_RS_INTEL")) != 0) { … }` builds
`kernel_gdn_intel_rs`; the dispatch takes it only when it was built (`kernel_gdn_intel_rs != nullptr`). Unset
therefore means off. Pin value **0**.

**What would reverse it.** Two rows on the served path, not one: a site-level byte comparison against the
reference kernel (a check line with `differ=0` at every site of a verify-shaped batch, reachable with the
`TAKEN … path=rs-intel` fire line the switch already prints), **and** a served parity/KL row (identical greedy
tokens on the fixed prompts, mean KL no more than 0.03 nats worse than the same start with the switch off), plus a
speed gain outside the production spread in the verify shape. Kernel identity alone is not enough here, because
the kernel's sums are by construction the generation kernel's, not the reference kernel's.

## `GGML_OPENCL_MV_Q8_ROWSPLIT_MC` - off

**What it is.** A multi-column form of the one-column q8_0 product that splits K inside a work-group: a
work-group owns the same 4 rows, its sub-groups one K slice each, and the slice sums of a column meet in local
memory and are added in slice order (series `0581`). The operations and their order are the rowsplit kernel's per
(row, column) - so it reproduces that kernel, while the reference path for this shape is another kernel.

**The measurement.** The record has the identity at the kernel: with `GGML_OPENCL_MV_Q8_FLAT_MC_CHECK=1` the
compare's reference is the rowsplit kernel a column. What it does not have is a row on the served path - no KL,
no greedy-token row - and no speed row; the record's own summary of the earlier verifies says no lever was
separable from another by that KL. A numerics-changing default with kernel-level evidence only does not ship on.

**Decision: off.** The one-column path keeps its own kernel until the served-path row exists.

**Shipped default now.** Patch `0581`: `int mv_q8_rowsplit_mc = 0;`, the comment above it and the patch's summary
say `default off, =1 enables` with the reason.

**Parse site and value for the pin table.**
`ggml/src/ggml-opencl/ggml-opencl.cpp`, the backend context and `load_cl_kernels()`:
`int mv_q8_rowsplit_mc = 0;` and the override
`if (const char * e = getenv("GGML_OPENCL_MV_Q8_ROWSPLIT_MC")) { backend_ctx->mv_q8_rowsplit_mc = atoi(e); }`; the
dispatch takes the rowsplit kernel only when the value is non-zero and the kernel was built. Pin value **0**.

**What would reverse it.** The kernel-level check green (`differ=0` per site, the rowsplit kernel a column as
reference) **and** a served-path row: identical greedy tokens on the fixed prompts and mean KL no more than
0.03 nats worse than the same start with the switch off, plus a speed gain outside the production spread in the
shape the switch engages (a one-column product that would split at two slices or more).

## What this note does not claim, and what it leaves to the card

Nothing here is a new measurement: the two measured decisions restate rows of an existing window, and the two
unmeasured ones ship the safe value on purpose. No exactness evidence is produced by this change - the series
only stops shipping on values whose evidence is missing.

The switches stay reachable on any start (`GGML_OPENCL_<NAME>=…`), so proving one of them later is a flag and a
window, not a patch: the window that ships carries fire rows for the flat-mc, rowsplit, fewq, concat and gdn
paths, which is where the rows above would come from. A flip then edits this series' default together with the
row that justifies it, in one change.

Lint: the shipped values are also pinned in the switch-default cell of the lever test; that cell is its own
change. The four values to pin are the ones in the "parse site" sections above: `0` (FUSE_QK_NORM_ROPE),
`16384` (CONCAT_SMALL_MAX), `0` (GDN_RS_INTEL), `0` (MV_Q8_ROWSPLIT_MC).