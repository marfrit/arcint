#!/usr/bin/env python3
"""Device-free tests of tests/acceptance/answers.py (ctest label unit).

The decision on hand-counted tables (2 of 10 against 7 of 10 fails, 3
against 7 does not -- DESIGN.md §5's own example), the exact p against a
figure an independent implementation printed, and every shape check that
stands between a broken reading and a PASS: a missing run, a duplicate, two
arms on different seeds, one seed repeated across runs, a third arm, an
un-interleaved file, a header written with spaces after the commas. Then the
whole script against fixture rows, so the exit status and the `ANSWERS` token
are tested, not assumed -- including the ones that must never read as a
decision: a usage error, a run count below the arm size, an internal error.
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

    # the exact test against figures an independent implementation printed:
    # the release that first ran this gate printed p = 0.389 for 20 perfect
    # runs of 30 against 22 of 30, and p = 0.0349 for 2 of 10 against 7 of 10.
    p = answers.fisher_worse(20, 30, 22, 30)
    check("exact p for 20/30 against 22/30 rounds to the release's 0.389",
          round(float(p), 3), 0.389)
    check("exact p for 2/10 against 7/10 rounds to 0.0349",
          round(float(answers.fisher_worse(2, 10, 7, 10)), 4), 0.0349)
    check("the test is one-sided: the same table read the other way is not small",
          float(answers.fisher_worse(7, 10, 2, 10)) > 0.9, True)
    check("p is a fraction of integers, not a float", isinstance(p, answers.Fraction), True)
    # exactness: p compared against a bar that IS p passes, against the next
    # fraction above it fails -- the comparison never goes through a float.
    check("the bar is compared exactly: p against a bar equal to p -> PASS",
          answers.decide(rows(7, 2), bar=answers.fisher_worse(2, 10, 7, 10))[0], answers.PASS)
    check("RED: the same table, a bar just above p -> FAIL",
          answers.decide(rows(7, 2), bar=answers.fisher_worse(2, 10, 7, 10) + answers.Fraction(1, 10 ** 6))[0],
          answers.FAIL)

    # the reading's shape: every defect is UNMEASURABLE, never a PASS
    check("a well-formed reading has no shape error", shape_errors(), [])
    check("RED: one run missing from an arm -> refused",
          any("the gate needs 10" in e for e in shape_errors(mutate=lambda r: r.pop(3))), True)
    check("RED: a duplicate (arm, run) -> refused",
          any("duplicate" in e for e in shape_errors(mutate=lambda r: r.append(dict(r[0])))), True)
    check("RED: the arms on different seeds -> refused",
          any("must share the seed" in e for e in shape_errors(mutate=lambda r: r[1].update(seed=9000))), True)
    check("RED: one seed repeated across every run -> refused (one outcome is not ten runs)",
          any("repeats seed" in e for e in
              shape_errors(mutate=lambda r: [x.update(seed=42) for x in r])), True)
    check("RED: a single repeated seed inside one arm -> refused",
          any("repeats seed" in e for e in
              shape_errors(mutate=lambda r: [x.update(seed=42) for x in r if x["run"] in (5, 6)])), True)
    check("RED: a third arm (arm 'foo') -> refused, not silently uncounted",
          any("neither 'old' nor 'new'" in e for e in
              shape_errors(mutate=lambda r: r.append(
                  {"seq": 21, "arm": "foo", "run": 1, "seed": 77, "cases": 999}))), True)
    check("RED: an un-interleaved file (both old runs first) -> refused",
          any("not interleaved" in e for e in
              shape_errors(mutate=lambda r: [x.update(seq=i + 1) for i, x in
                                             enumerate(sorted(r, key=lambda x: x["arm"]))])), True)
    check("RED: seq not increasing -> refused",
          any("seq not increasing" in e for e in shape_errors(mutate=lambda r: r.reverse())), True)
    check("RED: cases above the task's count -> refused",
          any("outside 0..10" in e for e in shape_errors(mutate=lambda r: r[0].update(cases=11))), True)
    check("a nine-run arm is refused at the gate's ten (the count is the CLI's minimum)",
          bool(answers.check_shape(rows(7, 2, 9))), True)

    # the rows file: a comma-separated header written with spaces parses
    d = tempfile.mkdtemp(prefix="answers-selftest-")

    def write(name, text):
        path = os.path.join(d, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def header_rows(header):
        body = "".join("{seq} {arm} {run} {seed} {cases}\n".format(**r) for r in rows(7, 2))
        return write("h.tsv", header + "\n" + body.replace(" ", ","))

    got, err = answers.read_rows(header_rows("seq, arm, run, seed, cases"))
    check("a comma header with spaces after the commas parses", (len(got), err), (20, None))
    got, err = answers.read_rows(header_rows("seq arm run seed cases"))
    check("a whitespace header still parses", (len(got), err), (20, None))

    # end to end: the exit status and the ANSWERS token are the contract the
    # checklist reads, for a decision and for everything that is not one
    def run(text=None, name="rows.tsv", extra=()):
        path = write(name, text if text is not None else
                     "seq arm run seed cases\n" + "".join(
                         "{seq} {arm} {run} {seed} {cases}\n".format(**r) for r in rows(7, 2)))
        proc = subprocess.run([sys.executable, os.path.join(HERE, "answers.py"),
                               "--rows", path, "--label", "coder", *extra],
                              capture_output=True, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def twenty_runs():
        return "seq arm run seed cases\n" + "".join(
            "{seq} {arm} {run} {seed} {cases}\n".format(**r) for r in rows(7, 2, 20))

    rc, out, _ = run()
    check("end to end: 2 of 10 against 7 of 10 -> exit 1, ANSWERS FAIL on stdout",
          (rc, "ANSWERS FAIL" in out, "p = 0.034889" in out), (1, True, True))
    rc, out, _ = run("seq arm run seed cases\n" + "".join(
        "{seq} {arm} {run} {seed} {cases}\n".format(**r) for r in rows(7, 3)))
    check("end to end: 3 of 10 against 7 of 10 -> exit 0, ANSWERS PASS",
          (rc, "ANSWERS PASS" in out), (0, True))
    rc, out, _ = run(extra=("--experiment", "--bar", "0.01"))
    check("end to end: a lower bar (an experiment) passes and says it is one",
          (rc, "ANSWERS PASS" in out, "EXPERIMENT: not the release gate" in out), (0, True, True))
    rc, out, _ = run(extra=("--runs", "20"))
    check("RED end to end: --runs 20 without --experiment -> exit 2, UNMEASURABLE on stdout",
          (rc, "ANSWERS UNMEASURABLE" in out, "ANSWERS PASS" in out), (2, True, False))
    rc, out, _ = run(twenty_runs(), extra=("--experiment", "--runs", "20"))
    check("end to end: --experiment --runs 20 is allowed and marked",
          (rc, "ANSWERS PASS" in out, "EXPERIMENT: not the release gate" in out), (0, True, True))
    rc, out, _ = run(extra=("--experiment", "--runs", "2"))
    check("RED end to end: an arm below the gate's ten runs is refused even as an experiment",
          (rc, "ANSWERS UNMEASURABLE" in out, "arm size" in out), (2, True, True))
    rc, out, _ = run(extra=("--experiment", "--bar", "2"))
    check("RED end to end: a bar outside (0, 1) is refused",
          (rc, "ANSWERS UNMEASURABLE" in out), (2, True))
    rc, out, _ = run(extra=("--bar", "bogus"))
    check("RED end to end: a non-numeric bar is a usage error, not a FAIL",
          (rc, "ANSWERS UNMEASURABLE" in out, "ANSWERS FAIL" in out), (2, True, False))
    rc, out, _ = run(extra=("--cases", "5"))
    check("RED end to end: another case count without --experiment is refused",
          (rc, "ANSWERS UNMEASURABLE" in out, "--experiment" in out), (2, True, True))
    rc, out, _ = run("seq arm run seed cases\n1 old 1 1 10\n2 old 2 2 10\n")
    check("RED end to end: a file missing an arm -> exit 2, UNMEASURABLE on stdout",
          (rc, "ANSWERS UNMEASURABLE" in out, "0 run(s) in the new arm" in out), (2, True, True))
    rc, out, _ = run(extra=())
    check("end to end: the mean cases a run is printed for both arms", out.count("mean "), 2)
    proc = subprocess.run([sys.executable, os.path.join(HERE, "answers.py"),
                           "--rows", os.path.join(d, "absent.tsv")],
                          capture_output=True, text=True)
    check("RED end to end: no rows file -> exit 2, UNMEASURABLE on stdout, never a PASS",
          (proc.returncode, "ANSWERS UNMEASURABLE" in proc.stdout, "ANSWERS PASS" in proc.stdout),
          (2, True, False))
    proc = subprocess.run([sys.executable, os.path.join(HERE, "answers.py")],
                          capture_output=True, text=True)
    check("RED end to end: no --rows at all -> usage error is UNMEASURABLE, never exit 1",
          (proc.returncode, "ANSWERS UNMEASURABLE" in proc.stdout), (2, True))
    # an internal error is not a FAIL either: forced in-process, so the exit
    # status and the stdout token are the ones a caller would see
    import contextlib
    import io
    import unittest.mock as mock
    buf = io.StringIO()
    with mock.patch.object(answers, "read_rows", side_effect=RuntimeError("boom")):
        with contextlib.redirect_stdout(buf):
            rc_internal = answers.main(["--rows", "whatever.tsv"])
    check("RED: an internal error -> exit 2, ANSWERS UNMEASURABLE on stdout, never exit 1",
          (rc_internal, "ANSWERS UNMEASURABLE" in buf.getvalue()), (2, True))
    rc, out, _ = run(extra=())
    check("end to end: the default invocation carries no EXPERIMENT marker",
          ("EXPERIMENT" in out), False)

    if FAILED:
        print(f"\n{len(FAILED)} of {TOTAL} assertion(s) failed: {', '.join(FAILED)}", file=sys.stderr)
        return 1
    print(f"\nall {TOTAL} assertions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())