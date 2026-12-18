#!/usr/bin/env python3
"""Device-free tests of tests/acceptance/answers.py (ctest label unit).

The decision on hand-counted tables (2 of 10 against 7 of 10 fails, 3
against 7 does not -- DESIGN.md §5's own example), the exact p against a
figure an independent implementation printed, and the shape checks that
stand between a broken reading and a PASS: a missing run, a duplicate, two
arms on different seeds, an un-interleaved file. Then the whole script
against a fixture rows file, so the exit status is tested, not assumed.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import answers  # noqa: E402

FAILED = []
TOTAL = 0


def check(label, got, expect):
    global TOTAL
    TOTAL += 1
    ok = got == expect
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + ("" if ok else f" (got {got!r}, expected {expect!r})"))
    if not ok:
        FAILED.append(label)


def rows(perfect_old, perfect_new, runs=10):
    """An interleaved reading: the first perfect_* runs of an arm are perfect."""
    out, seq = [], 0
    for run in range(1, runs + 1):
        for arm, perfect in (("old", perfect_old), ("new", perfect_new)):
            seq += 1
            out.append({"seq": seq, "arm": arm, "run": run, "seed": 1233 + run,
                        "cases": 10 if run <= perfect else 6})
    return out


def verdict(perfect_old, perfect_new, runs=10, **kw):
    return answers.decide(rows(perfect_old, perfect_new, runs), **kw)[0]


def shape_errors(perfect_old=7, perfect_new=2, runs=10, mutate=None):
    r = rows(perfect_old, perfect_new, runs)
    if mutate:
        mutate(r)
    return answers.check_shape(r, runs_an_arm=runs)


def main():
    # the decision, on the bar's own examples
    check("RED: 2 of 10 against 7 of 10 -> FAIL", verdict(7, 2), answers.FAIL)
    check("3 of 10 against 7 of 10 -> PASS (the bar's own second example)", verdict(7, 3), answers.PASS)
    check("equal arms -> PASS", verdict(5, 5), answers.PASS)
    check("both arms perfect -> PASS", verdict(10, 10), answers.PASS)
    check("the candidate better -> PASS", verdict(3, 9), answers.PASS)
    check("RED: 0 of 10 against 10 of 10 -> FAIL", verdict(10, 0), answers.FAIL)

    # the exact test against figures printed by an independent implementation:
    # the release that first ran this gate printed p = 0.389 for 20 perfect
    # runs of 30 against 22 of 30, and p = 0.0349 for 2 of 10 against 7 of 10.
    p = answers.fisher_worse(20, 30, 22, 30)
    check("exact p for 20/30 against 22/30 reproduces 0.389 to four digits",
          round(float(p), 3), 0.389)
    check("exact p for 2/10 against 7/10 reproduces 0.0349 to four digits",
          round(float(answers.fisher_worse(2, 10, 7, 10)), 4), 0.0349)
    check("the test is one-sided: the same table read the other way is not small",
          float(answers.fisher_worse(7, 10, 2, 10)) > 0.9, True)
    check("p is a fraction of integers, not a float", isinstance(p, answers.Fraction), True)

    # the reading's shape: every defect is UNMEASURABLE, never a PASS
    check("a well-formed reading has no shape error", shape_errors(), [])
    check("RED: one run missing from an arm -> refused",
          any("the gate needs 10" in e for e in shape_errors(mutate=lambda r: r.pop(3))), True)
    check("RED: a duplicate (arm, run) -> refused",
          any("duplicate" in e for e in shape_errors(mutate=lambda r: r.append(dict(r[0])))), True)
    check("RED: the arms on different seeds -> refused",
          any("must share the seed" in e for e in shape_errors(mutate=lambda r: r[1].update(seed=9000))), True)
    check("RED: an un-interleaved file (both old runs first) -> refused",
          any("not interleaved" in e for e in
              shape_errors(mutate=lambda r: [x.update(seq=i + 1) for i, x in
                                             enumerate(sorted(r, key=lambda x: x["arm"]))])), True)
    check("RED: seq not increasing -> refused",
          any("seq not increasing" in e for e in shape_errors(mutate=lambda r: r.reverse())), True)
    check("RED: cases above the task's count -> refused",
          any("outside 0..10" in e for e in shape_errors(mutate=lambda r: r[0].update(cases=11))), True)
    check("a nine-run arm is refused at the gate's ten and accepted when --runs names it",
          (answers.check_shape(rows(7, 2, 9), runs_an_arm=9), bool(answers.check_shape(rows(7, 2, 9)))),
          ([], True))

    # end to end: the exit status is the contract the checklist reads
    def run(perfect_old, perfect_new, name="rows.tsv", extra=()):
        d = tempfile.mkdtemp(prefix="answers-selftest-")
        path = os.path.join(d, name)
        with open(path, "w") as f:
            f.write("seq arm run seed cases\n")
            for r in rows(perfect_old, perfect_new):
                f.write(f"{r['seq']} {r['arm']} {r['run']} {r['seed']} {r['cases']}\n")
        proc = subprocess.run([sys.executable, os.path.join(HERE, "answers.py"),
                               "--rows", path, "--label", "coder", *extra],
                              capture_output=True, text=True)
        return proc.returncode, proc.stdout + proc.stderr

    rc, out = run(7, 2)
    check("end to end: 2 of 10 against 7 of 10 -> exit 1, ANSWERS FAIL",
          (rc, "ANSWERS FAIL" in out, "p = 0.034889" in out), (1, True, True))
    rc, out = run(7, 3)
    check("end to end: 3 of 10 against 7 of 10 -> exit 0, ANSWERS PASS",
          (rc, "ANSWERS PASS" in out), (0, True))
    rc, out = run(7, 2, extra=("--bar", "0.01"))
    check("end to end: a bar below the p value passes", (rc, "ANSWERS PASS" in out), (0, True))
    rc, out = run(7, 2)
    check("end to end: the mean cases a run is printed for both arms",
          out.count("mean ") == 2, True)
    d = tempfile.mkdtemp(prefix="answers-selftest-")
    proc = subprocess.run([sys.executable, os.path.join(HERE, "answers.py"),
                           "--rows", os.path.join(d, "absent.tsv")],
                          capture_output=True, text=True)
    check("RED end to end: no rows file -> exit 2, UNMEASURABLE, never a PASS",
          (proc.returncode, "UNMEASURABLE" in proc.stderr, "ANSWERS PASS" in proc.stdout),
          (2, True, False))
    bad = os.path.join(d, "bad.tsv")
    with open(bad, "w") as f:
        f.write("seq arm run seed cases\n1 old 1 1 10\n2 old 2 2 10\n")
    proc = subprocess.run([sys.executable, os.path.join(HERE, "answers.py"), "--rows", bad],
                          capture_output=True, text=True)
    check("RED end to end: a file missing an arm -> exit 2, names the run count",
          (proc.returncode, "0 run(s) in the new arm" in proc.stderr), (2, True))

    if FAILED:
        print(f"\n{len(FAILED)} of {TOTAL} assertion(s) failed: {', '.join(FAILED)}", file=sys.stderr)
        return 1
    print(f"\nall {TOTAL} assertions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())