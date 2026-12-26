#!/usr/bin/env python3
"""The S(N) curve gate over a card_mtp_curve.sh log directory, device-free.

    card_mtp_curve_gate.py <logdir> <widths,comma> [--json]

What it reads (the recipe's own files, no card):
  leg-N<w>-steady<1|2>.txt: the first `MD5 name=hash ...` line and per-answer
    decode lines (`decode <tok> tok in <s> s (<t/s>) ... | draft accept ...
    propose .. s, verify .. s, ...`), which the recipe writes;
  leg-N0-steady1.txt: the plain decode ms a token (1000 / the t/s column);
  trace-N<w>-<steady>.txt: `mtp2` lines (rows, acc, nmax, minp, tp, tv, ms, p)
    written by ARCINT_MTP_TRACE (src/exec/mtp_trace.h), one per verify round.

The curve, per width:
    AL  = mean(acc + 1) over the steady legs' drafted rounds (rows > 1): tokens
          a verify, 1 + the drafts the walk kept;
    R   = mean(round_ms) over the same rounds: the round's own duration;
    c   = R / plain_ms_a_token (the N=0 steady leg's decode line): the round
          cost in plain token steps;
    S   = AL / c: the speedup the width reaches.
Width 0 is the baseline: it has no drafted round (AL = 1.0, c = 1.0, S = 1.0).
The gate is parity first: every steady leg's greedy md5 against the N=0 leg's;
a width that differs fails the gate (exit 1) and the curve is still printed so
a reader sees it beside the failure.

The rule's red case is a test (tests/python/test_card_mtp_curve_gate.py): a
fixture in which the draft ids match (parity PASS, S > 1) and one where one
answer's hash differs (parity FAIL, exit 1).

The reading is a line's own terms, never an inferred time: a leg with no
decode line, a trace with no `mtp2` line, or a width with no steady leg is
reported MISSING, never as a number (the record counts what did not run).
"""
import json
import os
import re
import sys

DEC = re.compile(r"decode\s+(\d+) tok in\s+([\d.]+) s \(\s*([\d.]+) t/s\)")
ACC = re.compile(r"draft accept ([\d.]+)% \((\d+)/(\d+)\)")
VER = re.compile(r"(\d+) verifies \(([\d.]+) tokens a verify\)")
PRO = re.compile(r"propose ([\d.]+) s")
VFY = re.compile(r"verify ([\d.]+) s")
TR = re.compile(r"^mtp2 req=(\d+) seq=(\d+) pos=(-?\d+) rows=(\d+) acc=(-?\d+) nmax=(\d+) "
                r"minp=([-\d.]+) tp=([-\d.]+) tv=([-\d.]+) ms=([-\d.]+)")


def ms_a_token(path):
    """The plain decode's ms a token from the first decode line, or None."""
    if not os.path.exists(path):
        return None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = DEC.search(line)
            if not m:
                continue
            try:
                r = float(m.group(3))
            except ValueError:
                return None
            return 1000.0 / r if r > 0 else None
    return None


def leg_md5(path):
    """The leg's `MD5 a=hash b=hash` line, or None."""
    if not os.path.exists(path):
        return None
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("MD5 "):
                return line[4:].strip()
    return None


def leg_terms(path):
    """Per decode line: (accept %, verifies, tokens a verify, propose s, verify s)."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, errors="replace") as fh:
        for line in fh:
            m = DEC.search(line)
            if not m:
                continue
            rest = line[m.end(0):]
            a, v, p, f = ACC.search(rest), VER.search(rest), PRO.search(rest), VFY.search(rest)
            out.append({
                "accept": float(a.group(1)) if a else None,
                "verifies": int(v.group(1)) if v else None,
                "al": float(v.group(2)) if v else None,
                "propose_s": float(p.group(1)) if p else None,
                "verify_s": float(f.group(1)) if f else None,
            })
    return out


def trace_rounds(path):
    """The mtp2 rounds of one trace: rows, acc, nmax, ms, tp, tv."""
    rounds = []
    if not os.path.exists(path):
        return rounds
    with open(path, errors="replace") as fh:
        for line in fh:
            m = TR.match(line)
            if not m:
                continue
            rounds.append({
                "rows": int(m.group(4)), "acc": int(m.group(5)), "nmax": int(m.group(6)),
                "minp": float(m.group(7)), "tp": float(m.group(8)), "tv": float(m.group(9)),
                "ms": float(m.group(10)),
            })
    return rounds


def width_row(logdir, width, width_list, base_ms):
    legs = [f"steady1", f"steady2"]
    mds = [leg_md5(os.path.join(logdir, f"leg-N{width}-{leg}.txt")) for leg in legs]
    mds = [m for m in mds if m]
    base_md5 = leg_md5(os.path.join(logdir, f"leg-N{width_list[0]}-steady1.txt"))
    legs_present = sum(1 for leg in legs if os.path.exists(os.path.join(logdir, f"leg-N{width}-{leg}.txt")))
    if not mds or legs_present < len(legs):
        parity = "MISSING"
    elif base_md5 and all(m == base_md5 for m in mds):
        parity = "PASS"
    else:
        parity = "FAIL"
    terms = []
    for leg in legs:
        terms.extend(leg_terms(os.path.join(logdir, f"leg-N{width}-{leg}.txt")))
    accs = [t["accept"] for t in terms if t["accept"] is not None]
    als = [t["al"] for t in terms if t["al"] is not None]
    pros = [t["propose_s"] for t in terms if t["propose_s"] is not None]
    vfys = [t["verify_s"] for t in terms if t["verify_s"] is not None]
    rounds = []
    for leg in legs:
        rounds.extend(trace_rounds(os.path.join(logdir, f"trace-N{width}-{leg}.txt")))
    drafted = [r for r in rounds if r["rows"] > 1]
    if drafted:
        al = sum(r["acc"] + 1 for r in drafted) / len(drafted)
        rms = sum(r["ms"] for r in drafted) / len(drafted)
    elif rounds:
        al = 1.0
        rms = sum(r["ms"] for r in rounds) / len(rounds)
    else:
        al = None
        rms = None
    # a leg that did not run carries no number: only a running width has a curve row
    if legs_present < len(legs):
        al = rms = None
    c = (rms / base_ms) if (rms is not None and base_ms) else None
    s = (al / c) if (al is not None and c and c > 0) else None
    return {
        "width": width, "parity": parity, "md5": sorted(mds), "legs": legs_present,
        "rounds": len(drafted), "al": al, "r_ms": rms, "c": c, "s": s,
        "accept_pct": (sum(accs) / len(accs)) if accs else None,
        "al_line": (sum(als) / len(als)) if als else None,
        "propose_s": (sum(pros) / len(pros)) if pros else None,
        "verify_s": (sum(vfys) / len(vfys)) if vfys else None,
    }


def curve(logdir, widths):
    """The whole curve: the baseline ms a token, one row a width, the gate."""
    wl = [int(w) for w in widths]
    base_path = os.path.join(logdir, f"leg-N{wl[0]}-steady1.txt")
    base_ms = ms_a_token(base_path)
    rows = [width_row(logdir, w, wl, base_ms) for w in wl]
    bad = [r["width"] for r in rows if r["parity"] == "FAIL"]
    missing = [r["width"] for r in rows if r["parity"] == "MISSING"]
    gate = "PASS" if not bad and not missing else "FAIL"
    return {"logdir": logdir, "base_ms": base_ms, "widths": rows, "gate": gate,
            "parity_failed": bad, "missing": missing}


def fmt(v, spec):
    return "-" if v is None else spec % v


def render(rep):
    out = []
    out.append("N=%d plain baseline: %s ms a token" % (rep["widths"][0]["width"],
               fmt(rep["base_ms"], "%.2f")))
    out.append("width  parity  legs  rounds   AL    R ms    c      S      accept%  propose s  verify s")
    for r in rep["widths"]:
        out.append("N=%-3d %-7s %-5d %-7d %-6s %-8s %-6s %-6s %-7s %-10s %-9s" % (
            r["width"], r["parity"], r["legs"], r["rounds"],
            fmt(r["al"], "%.2f"), fmt(r["r_ms"], "%.2f"), fmt(r["c"], "%.3f"),
            fmt(r["s"], "%.3fx"), fmt(r["accept_pct"], "%.1f"), fmt(r["propose_s"], "%.2f"),
            fmt(r["verify_s"], "%.2f")))
    out.append("note: S = AL / c = AL * plain_ms_a_token / round_ms; the parity column is the gate's first "
               "clause, and the curve is printed beside a FAIL so the failure is read with the numbers.")
    out.append("note: read the traces too: tools/mtp_width_replay.py --json %s/trace-N*-steady*.txt" % rep["logdir"])
    out.append("GATE: %s (%d parity failure(s), %d missing width(s))" % (
        rep["gate"], len(rep["parity_failed"]), len(rep["missing"])))
    return "\n".join(out)


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: card_mtp_curve_gate.py <logdir> <widths,comma> [--json]")
    logdir, widths = argv[1], argv[2].split(",")
    rep = curve(logdir, widths)
    if "--json" in argv[3:]:
        print(json.dumps(rep, indent=2))
    else:
        print(render(rep))
    return 0 if rep["gate"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
