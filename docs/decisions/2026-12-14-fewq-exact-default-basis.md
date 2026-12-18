# Record: the default of `GGML_OPENCL_FEWQ_EXACT` rests on a row that is not significant (p = 0.095)

**Decision left in force.** This note changes no default and withdraws nothing. It records what the decision of
2026-12-14/15 was argued on, as read on 2026-12-18, so that a later reader does not mistake the task row for
evidence it does not carry.

## What the switch is

`GGML_OPENCL_FEWQ_EXACT` (series `0582`) sends the multi-column Q8_0 product (2..16 columns) to the exact
few-column path instead of the int8 product, and `GGML_OPENCL_FEWQ_SCOPE` keeps that opt-in to the verify shape.
It ships **default on** (`fewq_exact = 1`, with the scope switch the second half), i.e. every default start of the
release takes the exact path.

## What the decision was argued on

From the acceptance window of 2026-12-13/14, the arm carrying the flip against its base
(`ACCEPTANCE-DF3.md`, `ACCEPTANCE-DEFAULTS.md` D3, the window's own rows):

| row | arm `ex1` (exact path) | quoted base | reading |
|---|---|---|---|
| CSV task, 20 seeds, perfect runs | **15/20** | **10/20** | one-sided Fisher **p = 0.0954** (exact 19039/199578) |
| deep-context row, 16k | 80.20 / 80.30 | 75.90 | faster |
| answers, 4 tasks | 4/4 | 4/4 | identical |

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
- **The base is admissible by exactly zero margin.** `ACCEPTANCE-DEFAULTS.md` D3 admits a base at "CSV pass count
  ≥ 10/20", and the quoted base measures exactly 10/20. An arm can therefore not be "admissible" and "separable
  from this base" on the same axis: the reference sits on the floor of the admissibility rule, so the comparison
  starts from the weakest admissible reference the rule allows.
- **What carries the decision is the other rows**: 4/4 identical answers, the deep-context speed row, and the
  mechanism's own argument (the int8 product is the lossy one; the exact path is not). Those are the basis; the
  CSV row is not, and nothing here says the default is wrong — the direction of the evidence (exact is not worse
  on any row) is not contradicted by a non-significant CSV row.

## What a later reader should not do

- Do not cite "15/20 against 10/20" as a measured quality gain. It is a non-significant difference at the gate's
  own bar.
- Do not treat the 10/20 base as a strong reference. It is the weakest base D3 admits.
- If the default is ever re-argued, the argument to make is the one above (mechanism plus the significant rows),
  and the way to settle the CSV half is a larger sample, not a re-reading of this one.