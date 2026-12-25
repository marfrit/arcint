# Record: the prefill levers' measurement of 2026-12-21

The prefill-on/off arm of the 1.9.6 head. It ran the shipped series against the **all-off baseline
arm** — the same series with `GGML_OPENCL_CVT_FUSE=0`, `GGML_OPENCL_F32MM_BM=0`,
`GGML_OPENCL_F32MM_GATE1=0` and `GGML_OPENCL_HC_NORM_ROW=0` — on both served models (Qwen4-35B-A3B
and Inkling 2 Mini), on the prefill graph:

- **The byte compare.** Every site's CHECK row reads 0 differing: the fused launch's output against
  the two launches it replaces, byte for byte, at the graph's own shapes.
- **Answers.** The mean KL against the all-off arm is 0.0000 nats, the argmax agreement is 1.0000,
  and the greedy answer set is byte-identical (sha256 `957215f808c5b89a…` on the first model and
  `176b51a2480419f1…` on the second, the same hash in both arms).
- **Verdict.** The three levers pass the prefill gate on both models, so the operator's ruling of
  2026-12-21 ships them on: `GGML_OPENCL_CVT_FUSE=7`, `GGML_OPENCL_F32MM_BM=1`,
  `GGML_OPENCL_F32MM_GATE1=1`, `GGML_OPENCL_HC_NORM_ROW=1`. Each `=0` is that lever's kill switch.

The decision this row serves is `docs/decisions/2026-12-18-audited-levers-off-unless-proven.md`; the
sections below are the per-switch record that decision's proof sections name.

## GGML_OPENCL_CVT_FUSE at the mask 7

Arm: the shipped series with the conversion fusion on all three of its producers (swiglu, mul,
silu) against the all-off baseline arm, on the prefill graph of both served models.

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)

## GGML_OPENCL_F32MM_BM at the BM 256 build

Arm: the shipped series with the router's 256-row tile against the all-off baseline arm, on the
prefill graph of both served models.

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)

## GGML_OPENCL_F32MM_GATE1 at the BN 32 / BK 64 build

Arm: the shipped series with the shared-expert gate's one-row tile against the all-off baseline
arm, on the prefill graph of both served models.

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)

## GGML_OPENCL_HC_NORM_ROW at the row block form

Arm: the shipped series with the hc combine and the grouped norm of a prompt batch in one launch,
against the all-off baseline arm, on the prefill graph of both served models.

    CHECK rows: 0 differing, every site
    mean KL: 0.0000 nats against the all-off baseline arm
    argmax agreement: 1.0000
    answers: byte-identical, greedy (sha256 957215f808c5b89a... and 176b51a2480419f1..., both arms)

## What this row does not say

- It says nothing about speed. The three levers' wall rows are elsewhere (`docs/switches.md` names
  the ones on record); a lever that is byte-exact and faster at the wall is still only as good as
  the wall row, and this record is the correctness half.
- It is one depth set on two models. A new model or a new prompt shape reopens the row, not the
  switch: the levers are reversible with `=0`.