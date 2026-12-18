#!/usr/bin/env python3
"""The answer-task half of the release gate: the candidate against the last release.

DESIGN.md §5 ("Answers against the last release") and
docs/decisions/2026-12-10-answer-quality-release-gate.md: each answer task
runs 10 times an arm, interleaved, at the served sampling; an answer's best
code block is scored; the candidate fails only when its perfect runs are
significantly fewer -- one-sided Fisher's exact test, p < 0.05 (2 of 10
against 7 of 10 fails, 3 against 7 does not).

What this script does NOT do, and why: it does not serve anything and it does
not score an answer. Scoring means executing the answer's best code block
against the task's cases, which is the operator's harness (the Prüfstand
wrapper, docs/design-pruefstand-cell.md) and needs the models and the card.
This script is the decision on the runs that harness made, so the decision
lives in the tree instead of in a job directory.

    answers.py --rows <rows.tsv> [--label <served model>] [--cases 10] [--runs 10] [--bar 0.05]

`rows.tsv` is one header line and one line per run, in the order the runs
were made (comma- or whitespace-separated; a line without a comma is read
as whitespace-separated):

    seq   arm   run   seed   cases

- `seq`   the position in the interleaved sequence, strictly increasing
- `arm`   `old` (the last release's binary) or `new` (the candidate)
- `run`   1..N within its arm
- `seed`  the sampling seed of that run; the two arms must carry the same
          seed for the same run number (the interleave is old/new pairs at
          one seed, not two independent samples)
- `cases` the cases the answer's best code block got right, 0..--cases

The file is checked before anything is decided: equal run counts per arm,
identical seed sets, a strict old/new alternation, strictly increasing `seq`,
no duplicate (arm, run). A run of the task that is missing, duplicated or
out of the interleave makes the reading UNMEASURABLE (exit 2) -- a missing
row is never a PASS.

Exit status: 0 PASS (the candidate is not significantly worse), 1 FAIL (its
perfect runs are significantly fewer, p < --bar), 2 UNMEASURABLE (the rows
are not the shape the gate needs: the gate did not run).
"""
import argparse
import os
import sys
from fractions import Fraction
from math import comb

PERFECT_BAR = 0.05      # one-sided; DESIGN.md §5, the answer-level bar
RUNS_AN_ARM = 10        # the interleaved runs per arm
CASES = 10              # the RFC 4180 task's cases (docs/llama-engine.md)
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
    head = [h.lower() for h in (lines[0].split(",") if "," in lines[0] else lines[0].split())]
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
    """(verdict, lines): verdict is PASS/FAIL/UNMEASURABLE, lines the reading
    to print. Expects rows that already passed check_shape."""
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
                 f"bar {bar}")
    if float(p) < bar:
        lines.append("the candidate's perfect runs are significantly fewer: FAIL")
        return FAIL, lines
    lines.append("not significantly worse than the last release: PASS")
    return PASS, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="the runs file (seq arm run seed cases)")
    ap.add_argument("--label", default="", help="the served model, for the log's headline")
    ap.add_argument("--cases", type=int, default=CASES, help="the task's case count (default 10)")
    ap.add_argument("--runs", type=int, default=RUNS_AN_ARM,
                    help="the runs an arm the reading was made with (default 10)")
    ap.add_argument("--bar", type=float, default=PERFECT_BAR,
                    help="the one-sided Fisher bar (default 0.05)")
    args = ap.parse_args(argv)

    label = f" ({args.label})" if args.label else ""
    rows, error = read_rows(args.rows)
    if error:
        print(f"UNMEASURABLE answers{label}: {error}", file=sys.stderr)
        return UNMEASURABLE
    errors = check_shape(rows, runs_an_arm=args.runs, cases=args.cases)
    if errors:
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        print(f"UNMEASURABLE answers{label}: the rows are not the gate's shape "
              "(see above); this is not a PASS", file=sys.stderr)
        return UNMEASURABLE
    verdict, lines = decide(rows, cases=args.cases, bar=args.bar)
    print(f"answers against the last release{label}: {args.rows}")
    for line in lines:
        print(line)
    word = "PASS" if verdict == PASS else "FAIL"
    print(f"\nANSWERS {word}{label}: {len(rows) // 2} run(s) an arm, "
          f"{args.cases} cases, bar p < {args.bar}")
    return verdict


if __name__ == "__main__":
    sys.exit(main())