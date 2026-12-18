# Record: the levers under audit ship off, a measured threshold stays frozen, and a proof is what turns one on

**Decision.** On 2026-12-18 the operator fixed the rule for the levers the current release looks at:
**off by default, on only if proven** - a lever may ship default-on only when it is measured to be
faster with its correctness intact, meaning **token parity** on the served prompts and **mean KL no
more than 0.03 nats worse** than the baseline arm on the decode path. The rule applies to the fifteen
levers (sixteen switches: the F32MM tile lever is two switches) named below, whose decision is
"off, and turning one on needs a recorded proof". One further switch of the audited set is not an
on/off at all: `GGML_OPENCL_CONCAT_SMALL_MAX` is the measured threshold **16384 elements**, and its
decision is that number, with any change needing a decision of its own. Every other default-on
switch of the series is outside this decision and keeps the value it ships.

**Why a record.** The build's device-free cell (`tests/python/test_lever_defaults.py`) holds the
shipped default of every lever against the rule, and reads **this file** to decide whether a lever's
proof exists. A pin that ships a lever on without a section here that states the measurement is a
finding, as is a section whose record does not exist in the tree. So this file is not commentary: it
is the place a proof goes, and the build fails when a lever is turned on without one.

## The scope: fifteen levers, sixteen off-switches and one threshold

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

The seventeenth switch of the audited set is a number, not a switch:

| switch | what the decision is | reads |
|---|---|---|
| `GGML_OPENCL_CONCAT_SMALL_MAX` | **16384 elements**, the measured threshold of the small-copy CONCAT; a change needs a recorded decision | its own lazy read at the copy site |

The measurements and the reasoning for those four are in `docs/audit-b2-b3-decisions.md`; this
record names them so the pin can resolve a proof for them like for the others.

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
measurement:

    ### `GGML_OPENCL_<NAME>` - proven <date>

    <the arm and its base, the flags, the model and the depth>
    token parity: <identical ids, or the count that shows it>
    mean KL: <figure> nats against the baseline arm
    record: <a path in this repository that holds the rows>

The cell accepts such a section as a proof only when it states parity, states a mean KL no more
than 0.03 nats worse than the baseline, and names a record that exists in this tree. Until one
does, the switch ships off, and a pin that turns it on fails the build.

**Proofs on record so far: none.**