# Decision: the release gate is the last release, not a fixed score — and its primary record is missing

**Date of the decision:** 2026-12-10. **Decided by:** the operator. **Status:** in force; the written basis is
partly second-hand (below). **Recorded here:** 2026-12-18, from the release record.

## The decision

The acceptance task (Prüfstand: a Lua CSV parser to RFC 4180, ten cases) has no fixed passing score. A release is
not judged on a score of its own but against the last release, on the same card in the same window:

1. **KL along the decode path as served** decides, by the answer-level bar of `DESIGN.md` §3.4/§5: at most
   **0.03 nats** and at most **1 point of argmax agreement** worse than the last release's own repeat.
2. **Each answer task runs 10 times an arm**, interleaved (the two binaries served alternately, one seed pair a
   round), at the served sampling; an answer's **best code block** is scored by executing it. The candidate fails
   only when its **perfect runs are significantly fewer — one-sided Fisher's exact test, p < 0.05**. Two perfect
   runs of ten against seven of ten fails; three against seven does not.

The single greedy run through the deployed package stays as a report (`pruefstand`, `pruefstand-agent` in
`tests/acceptance/cells.json`): two different programs can both score 10/10, and one greedy trajectory is one
sample. It cannot carry the gate, and it does not pretend to.

## What it replaced, and why

From 2026-10-15 until this decision the bar was **9 of 10 cases at temperature 0 through the deployed package**. A
fixed score on one trajectory is decided by the batch layout as much as by the build: one case flips, and the
release is red or green for a reason that is not the candidate's quality. On the served Qwen4-35B-A3B, 5 of 10
runs are perfect (`measured-here`, the 1.9.4 release window), so "three runs, all perfect" — the shape the older
sampled check used — fails the last release against itself in seven cases of eight. A comparison against the
release, over paired runs, does not have that failure: it asks whether the candidate is *worse*, and answers
"not shown" for everything the sample cannot separate.

## The primary record: not found

The decision is written in `DESIGN.md` §5 as "(operator, 2026-12-10)", and the release checklist that ships
generates from it. **The primary record of that day is not in the fleet's task store**: searching every stored
decision note of 2026-12-10 for this subject (the acceptance task, the Prüfstand cells, the 9/10 bar, the Fisher
rule) returns nothing. What exists is:

- **2026-12-14, a paraphrase by the release coordinator**: "the release rule is KL vs the previous release plus
  answer tasks fail only if significantly worse (one-sided Fisher p < 0.05, best code block; operator, 2026-12-10
  10:46)". This is the earliest written statement of the *release-level* rule, four days after the date it
  attributes it to, and it is a restatement, not a record of the conversation.
- **2026-12-11, the same criterion already in use for another gate**: an experiment opened that day (a KV-format
  question, not a release) specifies its answer task as "N=10 per arm, blocks of 5, one-sided Fisher p < 0.05 =
  FAIL" and wires exactly that bar. It shows the criterion in use one day after the decision date — which makes
  the paraphrase less isolated — but it is an experiment's gate spec, so it does not record the decision either.
- **2026-12-14, the same day, the concrete criteria** for the release gate as it then ran: 10 runs an arm,
  interleaved, seeds 1234..1243 on both arms, best-block scoring, one-sided Fisher on runs that scored 10/10, the
  mean cases per run as a second line, and "FAIL only if p < 0.05". That criterion was written down before the
  window that applied it, and the p-value figures the release then computed (20 perfect of 30 against 22 of 30,
  p = 0.389 — the figure `tests/acceptance/answers_selftest.py` reproduces) come from that run.
- **2026-12-10, 10:46 — the timestamp the paraphrase itself cites**: the stored note of that minute is a card
  power and voltage measurement on the reference request (taken with the operator present), not a release-gate
  decision. It is the only note of that minute, so the citation points at a subject it does not carry.

So the rule as it is enforced today is documented, reproducible and consistent with every record from 2026-12-11
onward; the attribution to 2026-12-10 rests on that paraphrase alone and **has no primary record**. This document
does not invent one. Two consequences, both intended:

- The rule stands as written, because it is the rule the releases since then were gated on and the operator's
  later statements ("the answer-level bar decides") are consistent with it. Nothing here withdraws or re-opens it.
- Anyone revisiting it should know that the date is second-hand. If a decision is to be revisited, revisit the
  text of `DESIGN.md` §5 and the criteria above — not the memory of a conversation that has no record.

## How it is run, and what FAIL means

| half | command | FAIL is |
|---|---|---|
| KL along the decode path | the release KL pair as served, `-b 1` against the last release's own capture (its own repeat as the reference), the units' flags; read on the twin-mode line of `tools/capture_vs_capture.py <ref> --baseline <release run A> <release run B> --candidate <candidate capture> --window <W>` | the bar line `bar (answer-level, unchanged): ... -> FAIL`: mean KL more than **+0.03 nats** worse, or argmax agreement more than **1 point** below the repeat (the tool's exit status is not the verdict; it prints the card's floor and the bar apart) |
| answer tasks | `tests/acceptance/answers.py --rows <rows> --label <served model>` on the 10-run interleaved arms of each served model | exit 1 — the candidate's perfect runs are significantly fewer, one-sided Fisher **p < 0.05**; exit 2 is UNMEASURABLE and never counts as a pass |

`ANSWERS PASS|FAIL|UNMEASURABLE` is printed on stdout in every case, including a usage error and an internal error
(both exit 2, so a caller that reads only the status cannot see a crash as a FAIL or as a decision). Only the
default invocation is the release gate — 10 runs an arm, the task's 10 cases, p < 0.05. A different shape has to be
declared with `--experiment`, and its verdict line then says `[EXPERIMENT: not the release gate]`; a run count
below 10 an arm is refused even then, because fewer runs is not the test the bar was set on.

`tests/acceptance/answers.py` is the decision itself: it reads one row per run (`seq arm run seed cases`) for both
arms, checks that the reading is the shape the gate needs (ten runs an arm, shared seed per run, distinct seeds
across runs, interleaved, no duplicate, no third arm), and prints the 2×2 table, the exact p as a fraction, and
`ANSWERS PASS|FAIL|UNMEASURABLE`. The script that *makes* the runs — serving both binaries, seeding, extracting the
best code block and executing it against the cases — is the operator's harness
(`docs/design-pruefstand-cell.md`); it needs the models and the card, which is why it is not the same script.

`tests/acceptance/run.py` and `tests/acceptance/ab.py` do not cover this and are not expected to: `run.py` compares
one printed metric per cell against a fixed reference (one sample, no second arm, no statistics — that is the
`pruefstand` cells' shape), and `ab.py` is the speed gate, which reports the answer bytes and gates the rate, not
the answers' quality.

## What this record does not claim

- It does not claim that the answer tasks were run this way before 2026-12-14: the earlier releases were gated on
  the 9/10 bar and on the KL pair, and a sampled-task reading appears in the release record only from 2026-12-14.
- It does not make the Prüfstand cells a gate. They keep `"gate": "report"` in `cells.json`, because one greedy
  run per arm cannot support a paired test; the gate is the row file above.