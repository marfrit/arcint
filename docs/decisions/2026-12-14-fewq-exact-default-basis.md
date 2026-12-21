# Record: the default of `GGML_OPENCL_FEWQ_EXACT` rests on a row that is not significant (p = 0.095)

> Superseded value 2026-12-19: the operator set the head default of `GGML_OPENCL_FEWQ_EXACT` to **0**
> (`docs/decisions/2026-12-19-head-defaults.md`). The analysis below is the record of the earlier default-1
> decision and stays as written.

**Decision left in force.** This note changes no default and withdraws nothing. It records what the decision of
2026-12-14/15 was argued on, as read on 2026-12-18, so that a later reader does not mistake the task row for
evidence it does not carry.

## What the switch is

`GGML_OPENCL_FEWQ_EXACT` (series `0582`) sends the multi-column Q8_0 product (2..16 columns) to the exact
few-column path instead of the int8 product, and `GGML_OPENCL_FEWQ_SCOPE` keeps that opt-in to the verify shape.
It ships **default on** (`fewq_exact = 1`, with the scope switch the second half), i.e. every default start of the
release takes the exact path.

## What the decision was argued on

Two windows, and the record has to keep them apart. The arm that carried the flip (`ex1`: `FEWQ_EXACT=1`,
`FLAT_MC=8`, `ROWSPLIT_MC=1`, `CONCAT_SMALL_MAX=1048576`, `GDN_RS_INTEL=1`, default sampling, one pinned binary)
was measured in **the default-decision window of 2026-12-14**, 20 Prüfstand seeds, and that window's own rows are
the source of the `ex1` numbers below. Its **quoted base** was not measured in that window: the same table cites
the base arm (`mtp2`, the shipped MTP-2 shape) of the earlier **DFlash acceptance window of 2026-12-13**, quoted
cross-window — same card class, same flags, same seeds, the same pinned binary. The base's own
numbers (10/20, 75.90 t/s, answers 4/4) are from that earlier window; they are not a second arm measured beside
`ex1`.

| row | arm `ex1` (default-decision window, 2026-12-14) | quoted base (DFlash window, 2026-12-13) | reading |
|---|---|---|---|
| CSV task, 20 seeds, perfect runs | **15/20** | **10/20** | one-sided Fisher **p = 0.0954** (exact 19039/199578) |
| deep-context row, 16k | 80.20 / 80.30 | 75.90 | faster |
| answers, 4 tasks | 4/4 | 4/4 | identical |

The window that produced the `ex1` figures also found and fixed two defects in its own judging (an empty answer
file read as NOTRUN on top of nothing, and a comparison that accepted unjudged legs), so its verdict was
re-derived after the fix before it was used; the CSV counts above are that window's post-fix rows.

`tests/acceptance/answers.py` reads the same two counts. In the gate's own direction — "is the candidate
worse?" — it reports **p = 0.976** for this table and passes, which is the whole point: 15 perfect runs against 10
is nowhere near a difference the test can see. Read the other way, the way that would justify the change, the
test gives **p = 0.0954** (exact 19039/199578), which is also above the 0.05 bar. Both directions agree: no
significant difference either way. The script's self-test pins the same arithmetic on a table whose p an
independent implementation printed.

## What the p value means for admissibility

The release gate's answer-task bar is **one-sided Fisher, p < 0.05** (`DESIGN.md` §5,
`docs/decisions/2026-12-10-answer-quality-release-gate.md`). Read in the only direction that would justify a
change — "the new default is better than the base" — the table gives **p = 0.0954**, which is **above the bar**. So:

- **The CSV row does not establish a significant difference.** It is consistent with the exact path being equal to
  the base on this task at this sample size. Fifteen of twenty against ten of twenty is a difference the sample
  cannot separate; at 20 runs an arm it would need 16 against 10 to clear the bar (p = 0.0479) — 15 against 10,
  the row the decision had, is p = 0.0954.
- **The admissibility rule bounds the measured arm, not the base.** The defaults contract's D3 admits the `ex1`
  arm when its own CSV pass count is at least 10 of 20 **and** its Wilson interval overlaps the quoted base's; the
  base is a fixed reference and carries no threshold of its own. `ex1` at 15/20 against the base's 10/20 satisfies
  the count (15 ≥ 10) and overlaps it (15/20 is [0.531, 0.888], the base's [0.299, 0.701]), so the arm is
  admissible — but admissibility is not separation: the reference happens to measure 10/20, the weakest number
  the count rule would accept, so a comparison against it cannot demonstrate much at this sample size.
- **What carries the decision is the other rows**: 4/4 identical answers, the deep-context speed row, and the
  mechanism's own argument (the int8 product is the lossy one; the exact path is not). Those are the basis; the
  CSV row is not, and nothing here says the default is wrong — the direction of the evidence (exact is not worse
  on any row) is not contradicted by a non-significant CSV row.

## What a later reader should not do

- Do not cite "15/20 against 10/20" as a measured quality gain. It is a non-significant difference at the gate's
  own bar.
- Do not treat the 10/20 base as a strong reference. It is the weakest number the admissibility count would accept,
  and it was measured in a different window than the arm it is compared with (quoted, not paired).
- Do not read the `ex1` and base columns as one paired run of the same window: they are two windows, and only the
  CSV counts are compared across them.
- If the default is ever re-argued, the argument to make is the one above (mechanism plus the significant rows),
  and the way to settle the CSV half is a larger sample, not a re-reading of this one.