# Record: the levers under audit ship off, a measured threshold stays frozen, and a proof is what turns one on

**Decision.** On 2026-12-18 the operator fixed the rule for the levers the current release looks at:
**off by default, on only if proven** - a lever may ship default-on only when it is measured to be
faster with its correctness intact. A lever that acts on the decode path proves itself there:
**token parity** on the served prompts and **mean KL no more than 0.03 nats worse** than the baseline
arm. A lever that acts on the prefill path only proves itself there: **byte-exact CHECK rows on the
shipped tree (0 differing)**, a **mean KL no more than 0.03 nats against the all-off baseline arm**
with **argmax agreement at most one point below 1.0**, and a **byte-identical greedy answer set** -
a prompt-side fusion leaves the decode graph untouched, so no decode KL figure of it exists to be
compared, and demanding one would keep such a lever off forever rather than until it is proven (the
amendment of 2026-12-20, extended on 2026-12-21 by the measurement that proved the three prefill
levers). Neither shape may carry a KL figure worse than 0.03 nats: the bar holds wherever a KL
figure is stated. The rule applies to the seventeen levers (eighteen switches: the F32MM tile lever
is two switches) named below, whose decision is "off, and turning one on needs a recorded proof".
Two groups of that list are no longer held by it: the nine G1 decode levers left it on their set
proof of 2026-12-19 (see the section under the table), and the three prefill levers of 1.9.6 are on -
their proofs are sections of this record and they ship by the operator's measurement-gated ruling of
2026-12-21. One further switch of the audited set is not an on/off at all:
`GGML_OPENCL_CONCAT_SMALL_MAX` is the measured threshold **16384 elements**, and its decision is that
number, with any change needing a decision of its own. Every other default-on switch of the series
is outside this decision and keeps the value it ships.

**Why a record.** The build's device-free cell (`tests/python/test_lever_defaults.py`) holds the
shipped default of every lever against the rule, and reads **this file** to decide whether a lever's
proof exists. A pin that ships a lever on without a section here that states the measurement is a
finding, as is a section whose record does not exist in the tree. So this file is not commentary: it
is the place a proof goes, and the build fails when a lever is turned on without one.

## The scope: seventeen levers, eighteen off-switches and one threshold

| lever | switches | reads |
|---|---|---|
| top-k radix select by sub-group scans | `GGML_OPENCL_TOPK_NIB` | the shared lever table |
| the wide pick list | `GGML_OPENCL_PICK_WIDE` | the shared lever table |
| the padded q8_0 row store | `GGML_OPENCL_IDX_PAD_SG` | the shared lever table |
| the gate/up row-lane split | `GGML_OPENCL_KQ_GU_SPLIT` | the shared lever table |
| the down row-lane split | `GGML_OPENCL_KQ_RED_SPLIT` | the shared lever table |
| the row-lane tail's values | `GGML_OPENCL_KQ_RED_TAIL1` | the shared lever table |
| the router product's barrier | `GGML_OPENCL_ROUTER_RED1` | the shared lever table |
| the router tail in registers | `GGML_OPENCL_ROUTER_TAIL1` | the shared lever table |
| the shared-expert gate's barrier | `GGML_OPENCL_SHEXP_GATE_RED1` | the shared lever table |
| the conversion fusion | `GGML_OPENCL_CVT_FUSE` | its own lazy read |
| the F32 tile for the router pair | `GGML_OPENCL_F32MM_BM`, `GGML_OPENCL_F32MM_GATE1` | a load-time build and the dispatch |
| the row block of the hc combine | `GGML_OPENCL_HC_NORM_ROW` | the row launch |
| the q/k norm + IMRoPE fusion | `GGML_OPENCL_FUSE_QK_NORM_ROPE` | the shared lever table |
| the rs_replay form of the GDN | `GGML_OPENCL_GDN_RS_INTEL` | its own build's guard |
| the rowsplit few-column product | `GGML_OPENCL_MV_Q8_ROWSPLIT_MC` | a context default with an override |
| the flat few-column product | `GGML_OPENCL_MV_Q8_FLAT_MC` | a context default with an override |

### The nine G1 decode levers left this set on their set proof

The nine rows of the table whose read is "the shared lever table" - `GGML_OPENCL_TOPK_NIB`,
`GGML_OPENCL_PICK_WIDE`, `GGML_OPENCL_IDX_PAD_SG`, `GGML_OPENCL_KQ_GU_SPLIT`,
`GGML_OPENCL_KQ_RED_SPLIT`, `GGML_OPENCL_KQ_RED_TAIL1`, `GGML_OPENCL_ROUTER_RED1`,
`GGML_OPENCL_ROUTER_TAIL1`, `GGML_OPENCL_SHEXP_GATE_RED1` - are **not held to this rule**: the
operator's decision of 2026-12-19 ships them on as a set, in the modes the audit ruling of 2026-12-20
pinned to the proof arm (`docs/decisions/2026-12-19-head-defaults.md`). They are listed above because
they were in this set when it was written; what pins them now is the frozen half of the device-free
cell, at those modes, with `=0` as each one's kill switch.

The set proof: the nine enabled together against the all-off arm read the same answers - a 750-token
greedy answer set **byte-identical**, answer sha256 `fd739186…`, at `-b 1` a mean KL of
**+0.0000 nats** with the argmax identical, and **+3.44 %** decode against that arm. That is a
measurement of the set, not of a lever, which is why it moved the nine out of this rule as one group
and not one switch at a time.

The eighteenth switch of the audited set is a number, not a switch:

| switch | what the decision is | reads |
|---|---|---|
| `GGML_OPENCL_CONCAT_SMALL_MAX` | **16384 elements**, the measured threshold of the small-copy CONCAT; a change needs a recorded decision | its own lazy read at the copy site |

The measurements and the reasoning for those four are in `docs/audit-b2-b3-decisions.md`; this
record names them so the pin can resolve a proof for them like for the others. The flat few-column
product joined the set on 2026-12-20 (operator audit ruling): its default is **0**, so the path that
changes the numerics of the products it takes sits behind its own switch until a served speed row
prices it. A `GGML_OPENCL_FEWQ_EXACT=1` start sets it to 8 on its own; that switch is a decision of
its own (`docs/decisions/2026-12-19-head-defaults.md`) and is not this default.

## What the evidence shows

The intake-laminar measurement is the basis. It ran a merged tree with eighteen decode levers plus
three prerequisites enabled together and compared it with a base build, on four logit captures
(two models, two batch sizes) and a set of trace rows.

- **Exactness of the combined set.** The four captures are byte-identical between the two builds:
  same logit md5 at both batch sizes for both models. That is the exactness evidence, and it is for
  the set, not for a lever.
- **The KL rows are not evidence of anything.** Two byte-identical capture files compared against
  each other report a maximum KL divergence of about **0.0099**, which is the comparison tool's own
  noise floor. A KL figure near it distinguishes nothing, which is why the md5 equality above is
  the claim.
- **Speed, combined.** Decode gained a fraction of a percent on one model (**x1.0097** at 4096
  tokens, **x1.0079** at 16384) and **lost** about a percent on the other (**x0.9908**). Prefill
  gained more: **x1.1272** at 4096 tokens, **x1.2318** at 16384, **x1.4180** at 65536, and
  **x1.0541** on the other model at 4096.
- **Per lever, the trace rows.** Six of the audited decode switches never launched in the traces
  that were read. Two launched (a few hundred shared launches each) with no per-lever check: the
  fused-router check that exists is not those bits. One had its check mode cut from the row set
  that was run.

## What it does not show

- **No lever has a proven gain.** Not one of the twelve has a measurement of its own that shows it
  faster with parity and KL within the bar. The combined figures above are a set's, and the set
  includes a slower decode on one model.
- **No per-lever exactness, except where a check mode exists** (and for the one lever whose check
  was cut, not even that in the result that was read).
- **Nothing about the three prefill levers' speed.** They were written and priced as code; the card
  rows against their base tile were never run.
- **Nothing about the ON side of anything that only launched on the other side of a threshold.**
- **Nothing for the three levers the later decision covered** (the q/k norm + IMRoPE fusion, the
  rs_replay form, the rowsplit few-column product): their own builds are unmeasured, and the card
  A/B of the fusion recorded no gain - which is why they are off here, and why the threshold
  switch beside them is a measured number rather than an on/off.

## How a proof is recorded here

A lever gets a section of its own, headed by its switch name, and the section states the
measurement. **A decode lever** states the decode one:

    ### `GGML_OPENCL_<NAME>` - proven <date>

    <the arm and its base, the flags, the model and the depth>
    token parity: <identical ids, or the count that shows it>
    mean KL: <figure> nats against the baseline arm
    record: <a path in this repository that holds the rows>

**A prefill lever** states the prefill one - the same measurement rule, the shape a prompt-side
fusion can actually satisfy (amended 2026-12-20, extended 2026-12-21):

    ### `GGML_OPENCL_<NAME>` - proven <date>

    <the arm and its base, the flags, the model and the prompt depth>
    CHECK rows: 0 differing at every site   (the byte compare on the shipped tree)
    mean KL: <figure> nats against the all-off baseline arm
    argmax agreement: <figure of 0.99 or better>
    answers: byte-identical to the all-off arm
    record: <a path in this repository that holds the rows>

The cell accepts such a section as a proof only when it states its measurement - the decode shape
(parity and a mean KL no more than 0.03 nats worse than the baseline) or the prefill shape (the
CHECK rows at 0 differing, a KL against the all-off arm, the argmax agreement at 0.99 or better,
a byte-identical answer set) - and names a record that exists in this tree and carries a section of
its own with the same measurement. A section that states a KL figure worse than 0.03 nats is no
proof, whichever shape it also fills. A switch without such a section ships off, and a pin that
turns it on fails the build; a switch whose section resolves ships the value the cell pins and
fails the build if it ships another.

## The prefill proofs of 2026-12-21: the three prefill levers

A prefill-on/off arm ran the shipped series against the all-off arm on both served models, at the
prompt depths the graph serves, with the three levers at their production masks (the conversion
fusion on all three of its producers, both F32 tile switches, the hc row block). All three passed:
the CHECK rows of every site read 0 differing, the mean KL against the all-off arm is 0.0000 nats,
the argmax agreement is 1.0000, and the greedy answer set is byte-identical. The rows are in
`docs/prefill-lever-proofs.md`. The operator's ruling of 2026-12-21 ships a lever that passes this
gate on, with `=0` as its kill switch.

### `GGML_OPENCL_CVT_FUSE` - proven 2026-12-21

The conversion fusion on all three producers (swiglu, mul, silu) at the mask 7 the series now ships,
against the all-off baseline arm (the three levers at 0), on the prefill graph of both served models
(Qwen4-35B-A3B and Inkling 2 Mini):

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)
    record: docs/prefill-lever-proofs.md

### `GGML_OPENCL_F32MM_BM` - proven 2026-12-21

The router's tile at the BM 256 build the series now ships, against the same series with
`GGML_OPENCL_F32MM_BM=0`, on the prefill graph of both served models:

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)
    record: docs/prefill-lever-proofs.md

### `GGML_OPENCL_F32MM_GATE1` - proven 2026-12-21

The shared-expert gate's one-row tile at the BN 32 / BK 64 build the series now ships, against the
same series with `GGML_OPENCL_F32MM_GATE1=0`, on the prefill graph of both served models:

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)
    record: docs/prefill-lever-proofs.md

### `GGML_OPENCL_HC_NORM_ROW` - proven 2026-12-21

The row block form of the hc combine and the grouped norm, against the same series with
`GGML_OPENCL_HC_NORM_ROW=0`, on the prefill graph of both served models:

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)
    record: docs/prefill-lever-proofs.md

**Proofs on record so far: these four sections, the three prefill levers of 1.9.6.**