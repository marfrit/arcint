# The q8_0 verify-column levers: three records, one default

Three statements about `GGML_OPENCL_MV_Q8_MC` are on record, and each is true in
the slice that wrote it: the release note quotes a number, the measurement file
states a regression, and the shipped tree makes the switch unreachable. What no
record says is the sentence that joins them — **the lever cannot fire in the
shipped configuration, and if it fired it would be a regression.** This file
sets the three side by side, with the evidence class of each, and records the
decision that follows: the switch keeps its behaviour, and the documentation
says where it stands ([`switches.md`](switches.md), the two `MV_Q8_*` rows).
No code, no default and no patch text is changed by this record.

## The lever

`0574`-`0577` add `kernel_mul_mv_q8_0_f32_flat_mc` to the Q8_0 few-column path
(`code`: the patch texts). One work-group takes four output rows and loops the
2..12 activation columns of a verify batch, so a weight block is read once a
launch instead of once a column; the per-column sums are the flat kernel's
(`0574`'s kernel comment), and `GGML_OPENCL_MV_Q8_MC_CHECK=1` re-runs the flat
kernel a column and compares the bits. `0576` moved the selection block into
the Q8_0 section and left the predicate as it was: on when
`GGML_OPENCL_MV_Q8_MC` is set and reads non-zero.

## Slice 1 — the release text

`CHANGELOG.md` (1.9.5):

> The verify-column Q8_0 flat product (0574-0577, opt-in via
> `GGML_OPENCL_MV_Q8_MC=1`; +56 % decode ms/tok on the B70, default-off).

What the text has: the patch range, the switch, the number, the default. What
it does not have: the word *slower*, or the recommendation that no unit may set
the switch. A reader of that file takes a `+N %` for a gain; where an entry
prices something instead, it says so in words — the paged-KV entry's "the format
cost +55 %", the 0.3.0 entry's "`+7%` / `+25%` / `+72%` of prefill time". This
entry carries no such word. `docs/switches.md` had no row for the switch at all,
so the release text was the only operator-facing statement about it (`code`: the
file and the row set).

Recorded defect: direction. The number is correctly sourced (slice 2), the text
does not say which way it points.

## Slice 2 — the measurement record

The lever's own result file, MTP=2 decode, Qwen4-35B-A3B on the Arc Pro B70,
medians with min-max:

| arm | 4k ms/tok | 16k ms/tok |
|---|---|---|
| `MC=0` | 8.87 (8.54-9.12) | 8.61 (8.59-8.64) |
| `MC=1` | 13.39 (13.37-13.40) | 13.55 (13.55-13.56) |

with `check_bad=0` on 13 of 13 multi-column cases (the mc kernel byte-identical
to the flat reference), greedy parity 7/7, and the plain decode arm (MTP=0)
unchanged (8.76/8.88 against 8.77/8.86: the lever does not fire without
speculation). Verdict in the same file:

> The mc kernel is 56% slower than the flat kernel at MTP=2 decode (13.4 vs 8.6
> ms/tok).

and, one paragraph below it, the instruction that no serving unit may set
`MC=1`.

The arithmetic, checkable from the table: 13.39 / 8.87 = **+51 %** at 4k,
13.55 / 8.61 = **+57 %** at 16k, and the verdict's own rounded pair, 13.4
against 8.6, = **+56 %**. So the release text's single number is a blend of two
per-context regressions of different size (`measured-here`: arithmetic on the
file's own rows).

The mechanism is the one the lane predicted and then lost: the weights are read
once instead of once a column (the file predicts 2 ms a verify at three columns;
its 2-4 ms range belongs to the column-specialised variant below),
and the twelve-column accumulator arrays (`float4 sf[12]`, `float4 tot[12]`)
overflow the B70's 128-GRF budget, so the register spill eats the saving — the
result file says so itself and marks the spill `inferred` (no IGC dump was
collected).

Provenance: the table is on record; the per-run rows are not — the two windows'
result directories live with the card windows, and the file cites their labels
without a path. The figure's status is *needs the raw, not wrong*; the shipped
consequence does check out (`0576`: the switch is off unless the variable is set
and non-zero).

## Slice 3 — the shipped tree

Two facts of the applied series decide reachability (`code`, read in the series'
own text):

1. `0580` sets the struct default `int mv_q8_flat_mc = 8, ...` (its comment:
   `<0..8> (default 8; =0 disables)`), and enters the flat-mc dispatch whenever
   `mv_q8_flat_mc > 0`. `GGML_OPENCL_MV_Q8_FLAT_MC=0` is the only thing that
   turns it off.
2. The flat-mc dispatch sits in the Q8_0 branch of `ggml_cl_mul_mat_inner`, on
   shape alone (2..16 f32 columns, Intel — it does not test which kernel the
   Q8_0 choice made), and it ends the function with `return;` on success. The
   `q8_mc` selection block starts 186 lines later in the same function (its gate
   condition 204), and it is entered only once a kernel of the flat family has
   been chosen (`kernel == kernel_mul_mv_q8_0_f32_flat || ..._flat_br`).

So with the shipped default environment a 2..16-column Q8_0 product on Intel is
handled by flat-mc and `ggml_cl_mul_mat_inner` returns; `GGML_OPENCL_MV_Q8_MC=1`
alone never reaches the kernel it names. It needs
`GGML_OPENCL_MV_Q8_FLAT_MC=0` as well, and no document said so.

It has no second door either: the kernel itself is Intel-only. `0574` wraps
`kernel_mul_mv_q8_0_f32_flat_mc` in `#ifdef INTEL_GPU`, a macro the flat
kernel's source defines only under `cl_intel_required_subgroup_size`; the load
names the absent kernel, gets an error and stores a null handle, and the gate
requires a non-null handle. On any other device `MV_Q8_MC` therefore cannot fire
in any configuration, and the switch has exactly one live combination left:
Intel, `MV_Q8_MC` set, `MV_Q8_FLAT_MC=0` (`code`: the patch's kernel guard and
its load site, the gate in the applied tree).

One more choice sits before the flat-mc block: the int8 few-column product
(`ggml_cl_mul_mm_fewq`) is offered earlier in the same path, and with
`GGML_OPENCL_FEWQ_EXACT=0` it serves Q8_0 at 2..16 columns, so the product never
arrives here. Under the shipped `EXACT=1` default (`0582` declines Q8_0 at 2..16
columns) it does (`code`: the call site above the block, the decline in
`0582`).

## What the three records do and do not disagree about

They do not contradict each other on any fact. They report three different
missing statements:

| slice | its claim | status | what is missing |
|---|---|---|---|
| release text | "+56 % decode, opt-in, default-off" | the number is right, the direction is not stated | the word *slower*, and the "no unit may set it" recommendation |
| measurement file | "13.39 against 8.87, do not enable" | right, provenance *needs the raw* | the rows next to the statement |
| shipped tree | "unreachable under the default" | right, `code` | any document that says so |

The reconciliation is one sentence, and it is the one this file exists for: the
lever is off, would be a 1.51x (4k) to 1.57x (16k) regression if it fired, and
cannot fire at all while `MV_Q8_FLAT_MC` has its default — so the release note
quotes a non-configuration, and the switch as documented describes a path no
default start takes.

## Decision: document the state, do not make the switch reachable

Two ways out, and this record chooses the first:

**(a) the documentation says where the lever stands** — one row a switch in
`switches.md`, this file, nothing else. **Chosen.**

**(b) `MV_Q8_MC=1` makes the lever fire** — the dispatch in the hot path has to
choose between the flat-mc block and the q8_mc block, which is a code change in
the multiply path plus a card row to prove that the change leaves the default
configuration's numerics and wall where they are. This record changes
documentation only, and the reasons are not only procedural:

1. The lever's own verdict is *do not enable*. Making a measured 1.51x/1.57x
   regression selectable spends a hot-path change and a card window on a
   configuration that must not be served.
2. The shape that would justify the work is a different kernel: the result file
   names a column-specialised form (compile-time `ncols` of 3 or 4) as the path
   that would fit in registers. Reachability of this one does not lead there.
3. `MV_Q8_FLAT_MC=8` is the configuration the acceptance arm measured and that
   the release ships on purpose. A switch that can override it is a second
   served configuration, i.e. a new gate row (KL, parity, wall), not a bug fix.
4. (a) costs a row and a page and is reversible; (b) would have to be re-priced
   at every later change of the flat-mc default.

What would reopen it, stated so the decision is not taken as permanent: a
column-specialised kernel measured faster than the flat kernel; or the flat-mc
default set to `0` (then the lever is reachable again — the row in
`switches.md` names that dependency, so the row has to change with the default;
nothing automated ties the two, no test reads it); or a served
configuration that wants the lever on. Each of those is its own measurement
first.

## What the pre-release review record no longer holds

The series' review of the `EXACT`/`FLAT_MC` coupling found that a default flip
of one switch silently switched a second, separately-switched kernel path on,
and the amended series decoupled them: "`FLAT_MC` is 0 unless
`GGML_OPENCL_MV_Q8_FLAT_MC` is given", with a four-step device-free proof that
the default environment never enters the flat kernel.

That finding is **void in the shipped series**, twice over:

1. `0580` sets the struct default to **8**. Step 1 of the proof ("`mv_q8_flat_mc`
   keeps its struct value, `0`") is false; steps 2 and 3 follow it — the source
   string is filled and the dispatch is taken for every 2..16-column product on
   Intel, in the default environment, with no `getenv` needed.
2. `0582` re-installs the coupling assignment itself, inside the `FEWQ_EXACT`
   parse block:
   `if (backend_ctx->fewq_exact == 1 && getenv("GGML_OPENCL_MV_Q8_FLAT_MC") == nullptr) backend_ctx->mv_q8_flat_mc = 8;`
   With the struct default already 8 this is redundant, but it makes the
   decoupling sentence false in the source text again, and a reader of the parse
   block sees the coupling the review removed.

What *survives* is the property the review was protecting, carried by a
different kernel instead of by a smaller default: the flat-mc kernel's
per-output-element operations and order are the flat kernel's (its own comment),
and its check mode compares it against the flat kernel a column — on the rows on
record, 0 of 2,560 elements differ (k=2048, 512 rows, 5 columns) and 0 of 2,080
(k=8192, 260 rows, 8 columns) (`measured-here`). A default start therefore still
computes the f32-activation flat product for Q8_0 at 2..16 columns, byte for
byte; it runs it as one launch per up-to-eight columns rather than one a column.

**For a reader of the pre-release review record**, three sentences must not be
carried over:

- "the shipped default is `EXACT=1` + `flat-mc=0`" — the shipped default is
  `flat-mc=8`;
- "the default env never reaches the flat kernel" — it does, on every Intel
  device, for every 2..16-column Q8_0 product;
- "the start log reads `TAKEN ... path=fewq-exact value=1 flat-mc=0`" — a
  default start prints `TAKEN ... path=flat-mc cols-a-launch=8 ...` and no
  `fewq-exact` line at all, because that line is printed inside the
  `if (getenv("GGML_OPENCL_FEWQ_EXACT"))` block.

The evidence consequence the review itself named still stands and is now the
default's: the acceptance window that carried the `EXACT` decision measured a
tree on which `EXACT=1` implied `flat-mc=8`, i.e. the coupled configuration —
which is, by the shipped default, the configuration again.

One text defect of its own, recorded here so it is not lost: `0582`'s comment
above its struct field says `GGML_OPENCL_FEWQ_EXACT=<1|2> (unset or 0: off)`,
while the struct default it introduces is `1`. The default is the code's.

## After the audit ruling of 2026-12-20

The default this record was written against has moved: `GGML_OPENCL_MV_Q8_FLAT_MC` ships **0** (operator audit
ruling, 2026-12-20, `docs/decisions/2026-12-19-head-defaults.md`), because the path changes the numerics of the
products it takes and was slower alone than the flat kernel a column. Two consequences for the text above, which
stands as the record of its date:

- The "unreachable under the default" property still holds, for a different reason: with `FEWQ_EXACT=0` the int8
  few-column product serves Q8_0 at 2..16 columns first, and with `MV_Q8_FLAT_MC=0` the flat-mc dispatch does not
  take the product. `MV_Q8_MC` still needs a start that declines the int8 product (`FEWQ_EXACT=1` or `2`) together
  with `MV_Q8_FLAT_MC=0`.
- The one coupling that survives is `0582`'s: a `FEWQ_EXACT=1` start still sets `mv_q8_flat_mc` to 8 when the
  variable is unset. It is in the shipped source, its comment says so, and the switch's own row names it.

The row in [`switches.md`](switches.md) changed with the default, as this record said it would.

## Where it lives

- `GGML_OPENCL_MV_Q8_MC`, `_CHECK`: `0574`-`0577`; `GGML_OPENCL_MV_Q8_FLAT_MC`,
  `_GRF`, `_CHECK`: `0580`; the `FEWQ_EXACT`/`FEWQ_SCOPE` parse: `0582`.
- Rows: [`switches.md`](switches.md), Tuning, the two `MV_Q8_*` entries.
- The lever's own measurement record: the q8_mc result file of its card windows
  (table and verdict as quoted above, the per-run rows with the windows).