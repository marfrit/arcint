#!/usr/bin/env python3
"""The answer-task half of the release gate: the candidate against the last release.

DESIGN.md §5 ("Answers against the last release") and
docs/decisions/2026-12-10-answer-quality-release-gate.md: each answer task
runs 10 times an arm, interleaved, at the served sampling; an answer's best
code block is scored; the candidate fails only when its perfect runs are
significantly fewer -- one-sided Fisher's exact test, p < 0.05 (2 of 10
against 7 of 10 fails, 3 against 7 does not).

**Only the default invocation is the release gate**: 10 runs an arm, the
task's 10 cases, the bar p < 0.05. A different run count (never fewer than 10),
case count or bar is an experiment and has to say so with --experiment; its
verdict line then says it is not the release gate. Otherwise a caller could
report PASS against a shape the operator never agreed to.

What this script does NOT do, and why: it does not serve anything and it does
not score an answer. Scoring means executing the answer's best code block
against the task's cases, which is the operator's harness (the Prüfstand
wrapper, docs/design-pruefstand-cell.md) and needs the models and the card.
This script is the decision on the runs that harness made, so the decision
lives in the tree instead of in a job directory.

    answers.py --rows <rows.tsv> [--label <served model>]

`rows.tsv` is one header line and one line per run, in the order the runs
were made (comma- or whitespace-separated; a line without a comma is read
as whitespace-separated):

    seq   arm   run   seed   cases

- `seq`   the position in the interleaved sequence, strictly increasing
- `arm`   `old` (the last release's binary) or `new` (the candidate); nothing
          else -- an unknown arm is a defect of the reading, not a third arm
- `run`   1..N within its arm
- `seed`  the sampling seed of that run; the two arms must carry the same
          seed for the same run number, and the seeds must be DISTINCT across
          run numbers (ten rows on one seed are one paired outcome counted
          ten times, not ten runs)
- `cases` the cases the answer's best code block got right, 0..--cases

The file is checked before anything is decided: equal run counts per arm,
identical seed sets, distinct seeds, a strict old/new alternation, strictly
increasing `seq`, no duplicate (arm, run), no unknown arm. A run of the task
that is missing, duplicated or out of the interleave makes the reading
UNMEASURABLE -- which is never a PASS.

Every non-decision prints the same token a decision does, so a caller that
reads stdout alone cannot see a crash as a pass: `ANSWERS PASS|FAIL|UNMEASURABLE`.

Exit status: 0 PASS (the candidate is not significantly worse), 1 FAIL (its
perfect runs are significantly fewer, p below the bar), 2 UNMEASURABLE (the
rows are not the shape the gate needs, a usage error, or an internal error:
the gate did not run). Only a PASS or a FAIL is a decision.
"""
import argparse
import os
import sys
from fractions import Fraction
from math import comb

# The gate as the operator fixed it (DESIGN.md §5). Only the default
# invocation is the release gate; see --experiment.
PERFECT_BAR = Fraction(1, 20)   # one-sided, p < 0.05
RUNS_AN_ARM = 10                # the interleaved runs per arm
CASES = 10                      # the RFC 4180 task's cases (docs/llama-engine.md)
ARMS = ("old", "new")
COLUMNS = ("seq", "arm", "run", "seed", "cases")

PASS, FAIL, UNMEASURABLE = 0, 1, 2


def read_rows(path):
    """(rows, error). rows is a list of dicts with int seq/run/seed/cases and
    str arm; error is a one-line reason the file cannot be read at all."""
    if not os.path.isfile(path):
        return [], f"{path}: not found"
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in (l.strip() for l in f) if ln and not ln.startswith("#")]
    if not lines:
        return [], f"{path}: empty"
    # Fields are stripped on both sides, in the header as in the data: a
    # comma-separated header is normally written "seq, arm, run, seed, cases".
    head = [h.strip().lower() for h in
            (lines[0].split(",") if "," in lines[0] else lines[0].split())]
    if head != list(COLUMNS):
        return [], (f"{path}: header must be {' '.join(COLUMNS)} "
                    f"(got {' '.join(head)})")
    rows = []
    for n, line in enumerate(lines[1:], 2):
        fields = line.split(",") if "," in line else line.split()
        if len(fields) != len(COLUMNS):
            return [], (f"{path}:{n}: expected {len(COLUMNS)} fields, got {len(fields)}")
        raw = dict(zip(COLUMNS, (f.strip() for f in fields)))
        try:
            row = {"seq": int(raw["seq"]), "run": int(raw["run"]),
                   "seed": int(raw["seed"]), "cases": int(raw["cases"]),
                   "arm": raw["arm"]}
        except ValueError:
            return [], f"{path}:{n}: seq/run/seed/cases must be integers"
        rows.append(row)
    return rows, None


def check_shape(rows, runs_an_arm=RUNS_AN_ARM, cases=CASES):
    """[] if the rows are the shape the gate needs, else [reason, ...]. Every
    reason is a defect of the reading, not of the candidate."""
    want = runs_an_arm
    errors = []
    unknown = sorted({r["arm"] for r in rows} - set(ARMS))
    for arm in unknown:
        errors.append(f"arm {arm!r} is neither 'old' nor 'new': the file carries a "
                      f"third arm, and {sum(1 for r in rows if r['arm'] == arm)} row(s) "
                      "that no count here would see")
    for arm in ARMS:
        got = [r for r in rows if r["arm"] == arm]
        if len(got) != want:
            errors.append(f"{len(got)} run(s) in the {arm} arm, the gate needs {want}")
        runs = sorted(r["run"] for r in got)
        if runs != list(range(1, want + 1)):
            errors.append(f"the {arm} arm's run numbers are {runs}, expected 1..{want}")
        seen = set()
        for r in got:
            if r["run"] in seen:
                errors.append(f"duplicate {arm} run {r['run']}: one run cannot be counted twice")
            seen.add(r["run"])
            if not 0 <= r["cases"] <= cases:
                errors.append(f"{arm} run {r['run']}: cases {r['cases']} outside 0..{cases}")
        seeds = [r["seed"] for r in got]
        if len(set(seeds)) != len(seeds):
            repeated = sorted({s for s in seeds if seeds.count(s) > 1})
            errors.append(f"the {arm} arm repeats seed(s) {repeated} across run numbers: "
                          f"{len(seeds) - len(set(seeds))} row(s) are another run's outcome "
                          "on the same seed, not an independent run")
    seeds = {arm: {r["run"]: r["seed"] for r in rows if r["arm"] == arm} for arm in ARMS}
    for run in sorted(set(seeds["old"]) & set(seeds["new"])):
        if seeds["old"][run] != seeds["new"][run]:
            errors.append(f"run {run}: seed {seeds['old'][run]} in the old arm, "
                          f"{seeds['new'][run]} in the new one (the arms must share the seed)")
    seqs = [r["seq"] for r in rows]
    for a, b in zip(seqs, seqs[1:]):
        if b <= a:
            errors.append(f"seq not increasing at {a}->{b}: the file must be in run order")
            break
    ordered = sorted(rows, key=lambda r: r["seq"])
    for prev, cur in zip(ordered, ordered[1:]):
        if prev["arm"] == cur["arm"]:
            errors.append(f"seq {prev['seq']} and {cur['seq']} are both {cur['arm']}: "
                          "the arms are not interleaved")
            break
    return errors


def fisher_worse(perfect_new, runs_new, perfect_old, runs_old):
    """One-sided Fisher's exact p for "the candidate's perfect runs are fewer":
    P(X <= perfect_new) with X hypergeometric under the fixed margins, in
    exact integer arithmetic (no floats in the sum, no library needed)."""
    total_runs = runs_new + runs_old
    total_perfect = perfect_new + perfect_old
    denominator = comb(total_runs, total_perfect)
    numerator = sum(comb(runs_new, k) * comb(runs_old, total_perfect - k)
                    for k in range(max(0, total_perfect - runs_old), perfect_new + 1))
    return Fraction(numerator, denominator)


def decide(rows, cases=CASES, bar=PERFECT_BAR):
    """(verdict, lines): verdict is PASS or FAIL, lines the reading to print.
    Expects rows that already passed check_shape, and a bar as a Fraction:
    the comparison against p is exact, not through a float."""
    lines = []
    perfect = {}
    means = {}
    for arm in ARMS:
        got = [r["cases"] for r in rows if r["arm"] == arm]
        perfect[arm] = sum(1 for c in got if c == cases)
        means[arm] = sum(got) / len(got)
        lines.append(f"{arm}: {len(got)} runs, {perfect[arm]} perfect ({cases}/{cases}), "
                     f"mean {means[arm]:.2f} of {cases} cases a run")
    p = fisher_worse(perfect["new"], len([r for r in rows if r["arm"] == "new"]),
                     perfect["old"], len([r for r in rows if r["arm"] == "old"]))
    lines.append("")
    lines.append(f"{'':<8}{'perfect':>8}{'not perfect':>13}")
    for arm in ARMS:
        runs = len([r for r in rows if r["arm"] == arm])
        lines.append(f"{arm:<8}{perfect[arm]:>8}{runs - perfect[arm]:>13}")
    lines.append("")
    lines.append(f"one-sided Fisher: p = {float(p):.6f} (exact {p.numerator}/{p.denominator}); "
                 f"bar p < {float(bar):g} (exact {bar})")
    if p < bar:
        lines.append("the candidate's perfect runs are significantly fewer: FAIL")
        return FAIL, lines
    lines.append("not significantly worse than the last release: PASS")
    return PASS, lines


def _parser():
    """argparse, with every usage error turned into the gate's own
    UNMEASURABLE: a caller that reads the exit status alone must not see a
    typo as a FAIL (1) or a decision (0)."""
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            self.print_usage(sys.stderr)
            print(f"{self.prog}: error: {message}", file=sys.stderr)
            print(f"ANSWERS UNMEASURABLE: usage error: {message} (this is not a decision)")
            raise SystemExit(UNMEASURABLE)

    ap = Parser(description=__doc__,
                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="the runs file (seq arm run seed cases)")
    ap.add_argument("--label", default="", help="the served model, for the log's headline")
    ap.add_argument("--experiment", action="store_true",
                    help="deliberately depart from the gate's fixed shape (a run count above "
                         "10, another case count or bar); the verdict then says it is not the "
                         "release gate")
    ap.add_argument("--cases", default=str(CASES),
                    help=f"the task's case count (the gate's is {CASES})")
    ap.add_argument("--runs", default=str(RUNS_AN_ARM),
                    help=f"the runs an arm the reading was made with (the gate's is "
                         f"{RUNS_AN_ARM}, and never fewer)")
    ap.add_argument("--bar", default=str(float(PERFECT_BAR)),
                    help=f"the one-sided Fisher bar (the gate's is {float(PERFECT_BAR):g})")
    return ap


def main(argv=None):
    ap = _parser()
    args = ap.parse_args(argv)
    label = f" ({args.label})" if args.label else ""
    try:
        runs, cases, bar = _gate_shape(ap, args)
        rows, error = read_rows(args.rows)
        if error:
            return unmeasurable(label, error)
        errors = check_shape(rows, runs_an_arm=runs, cases=cases)
        if errors:
            for e in errors:
                print(f"  {e}", file=sys.stderr)
            # the reason rides the token too: a caller that reads stdout alone
            # still learns why there is no decision
            return unmeasurable(label, "the rows are not the gate's shape: "
                                + "; ".join(errors))
        print(f"answers against the last release{label}: {args.rows}")
        verdict, lines = decide(rows, cases=cases, bar=bar)
        for line in lines:
            print(line)
        word = "PASS" if verdict == PASS else "FAIL"
        shape = "" if (runs, cases, bar) == (RUNS_AN_ARM, CASES, PERFECT_BAR) else \
            " [EXPERIMENT: not the release gate]"
        print(f"\nANSWERS {word}{label}: {runs} run(s) an arm, {cases} cases, "
              f"bar p < {float(bar):g}{shape}")
        return verdict
    except SystemExit:
        raise
    except Exception as exc:   # noqa: BLE001 -- a crash is not a FAIL
        print(f"answers.py: internal error: {exc!r}", file=sys.stderr)
        print("ANSWERS UNMEASURABLE: internal error (see stderr); this is not a decision")
        return UNMEASURABLE


def unmeasurable(label, reason):
    """The one way out when there is no decision: the detail on stderr, the
    same `ANSWERS` token on stdout as a decision prints, exit 2."""
    print(f"UNMEASURABLE answers{label}: {reason}", file=sys.stderr)
    print(f"ANSWERS UNMEASURABLE{label}: {reason} (this is not a decision)")
    return UNMEASURABLE


def _gate_shape(ap, args):
    """(runs, cases, bar) as the gate's numbers, or a usage error. Anything
    away from the operator's shape needs --experiment; a run count below the
    arm size is refused even then (fewer than 10 runs an arm is not the test
    the decision was made on)."""
    def number(text, name):
        try:
            return int(text)
        except ValueError:
            ap.error(f"--{name} {text!r}: not an integer")

    runs = number(args.runs, "runs")
    cases = number(args.cases, "cases")
    try:
        bar = Fraction(args.bar)
    except (ValueError, ZeroDivisionError):
        ap.error(f"--bar {args.bar!r}: not a fraction (0.05, or 1/20)")
    if runs < RUNS_AN_ARM:
        ap.error(f"--runs {runs}: the gate's arm size is {RUNS_AN_ARM}, and fewer runs "
                 "is not the test the operator's bar was set on")
    if cases < 1:
        ap.error(f"--cases {cases}: a task has at least one case")
    if not 0 < bar < 1:
        ap.error(f"--bar {args.bar}: a p-value bar lies strictly between 0 and 1")
    if not args.experiment and (runs, cases, bar) != (RUNS_AN_ARM, CASES, PERFECT_BAR):
        ap.error(f"--runs {runs} --cases {cases} --bar {args.bar} departs from the gate's "
                 f"shape ({RUNS_AN_ARM} runs an arm, {CASES} cases, p < "
                 f"{float(PERFECT_BAR):g}); pass --experiment to do that deliberately")
    return runs, cases, bar


if __name__ == "__main__":
    sys.exit(main())