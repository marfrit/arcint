#!/usr/bin/env python3
"""Aggregate tools/b70_*_sweep.sh output directories into a Markdown table
(or JSON) with delta % against baseline, *_CHECK mismatch status, and
GGML_OPENCL_KINFO spill summaries.

Stdlib only. Supports:
  - llama-bench markdown tables:  | model | size | ... | test | t/s |
  - DFlash2 logs: reused/built counts and optional JSON timing fields
  - *_CHECK lines (e.g. "0 differing", "0 mismatches", "MISMATCH")
  - KINFO lines (patch 0566 format: "KINFO <name> ... spill=<n> ...")

Usage:
  tools/compare_b70_sweeps.py [--json] <sweep_dir> [<sweep_dir> ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

# llama-bench markdown row: e.g. "| ... | pp4096 | 1530.12 ± 4.10 |"
BENCH_ROW_RE = re.compile(r"\|\s*(?P<test>(?:pp|tg)\d+)\s*\|\s*(?P<tps>\d+(?:\.\d+)?)\s*(?:±|\+/-)?")
KINFO_SPILL_RE = re.compile(r"\bKINFO\s+(\S+)\s+.*?\bspill=(\d+)\b")
CHECK_BAD_RE = re.compile(r"\b(?:mismatch(?:es)?|differing)\s*[:=]\s*([1-9]\d*)|([1-9]\d*)\s+(?:mismatches|differing)\b", re.IGNORECASE)
CHECK_OK_RE = re.compile(r"\b0\s+(?:mismatches|differing)\b|\b(?:mismatches|differing)\s*[:=]\s*0\b", re.IGNORECASE)
REUSE_RE = re.compile(r"\b(\d+)\s+reused\s*/\s*(\d+)\s+built\b")


@dataclass
class ArmSummary:
    sweep_dir: str
    arm: str
    log_file: str
    metrics: Dict[str, List[float]] = field(default_factory=dict)
    max_spill: int = 0
    spill_kernels: int = 0
    check_status: str = "-"  # "PASS" | "FAIL" | "-"
    reused_built: str = "-"

    def mean_metric(self, key: str) -> Optional[float]:
        vals = self.metrics.get(key)
        return (sum(vals) / len(vals)) if vals else None


def parse_arm_log(sweep_dir: str, path: str) -> ArmSummary:
    arm = os.path.splitext(os.path.basename(path))[0]
    summary = ArmSummary(sweep_dir=os.path.basename(os.path.normpath(sweep_dir)), arm=arm, log_file=path)
    seen_ok = False
    seen_bad = False

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    spilled_names = set()
    for line in text.splitlines():
        mb = BENCH_ROW_RE.search(line)
        if mb:
            summary.metrics.setdefault(mb.group("test"), []).append(float(mb.group("tps")))
        mk = KINFO_SPILL_RE.search(line)
        if mk:
            spill = int(mk.group(2))
            if spill > summary.max_spill:
                summary.max_spill = spill
            if spill > 0:
                spilled_names.add(mk.group(1))
        if CHECK_BAD_RE.search(line):
            seen_bad = True
        elif CHECK_OK_RE.search(line):
            seen_ok = True
        mr = REUSE_RE.search(line)
        if mr:
            summary.reused_built = f"{mr.group(1)}/{mr.group(2)}"

    summary.spill_kernels = len(spilled_names)
    if seen_bad:
        summary.check_status = "FAIL"
    elif seen_ok:
        summary.check_status = "PASS"
    return summary


def load_sweep_dir(sweep_dir: str) -> List[ArmSummary]:
    if not os.path.isdir(sweep_dir):
        raise FileNotFoundError(f"not a directory: {sweep_dir}")
    logs = sorted(
        os.path.join(sweep_dir, fn)
        for fn in os.listdir(sweep_dir)
        if fn.endswith(".log")
    )
    return [parse_arm_log(sweep_dir, p) for p in logs]


def render_markdown(groups: Dict[str, List[ArmSummary]]) -> str:
    lines: List[str] = []
    for sweep_dir, arms in groups.items():
        lines.append(f"## {sweep_dir}")
        if not arms:
            lines.append("_No `.log` files found._\n")
            continue

        metric_keys = sorted({k for a in arms for k in a.metrics})
        base_means: Dict[str, float] = {}
        for k in metric_keys:
            base_vals = [v for a in arms if "base" in a.arm for v in a.metrics.get(k, [])]
            if base_vals:
                base_means[k] = sum(base_vals) / len(base_vals)

        cols = ["Arm"] + [f"{k} (t/s)" for k in metric_keys] + ["Reused/Built", "CHECK", "Max Spill (B)"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join("---" for _ in cols) + " |")

        for a in arms:
            row = [f"`{a.arm}`"]
            for k in metric_keys:
                m = a.mean_metric(k)
                if m is None:
                    row.append("-")
                elif k in base_means and base_means[k] > 0.0 and "base" not in a.arm:
                    pct = (m - base_means[k]) / base_means[k] * 100.0
                    row.append(f"{m:.2f} ({pct:+.1f}%)")
                else:
                    row.append(f"{m:.2f}")
            spill_cell = f"{a.max_spill} ({a.spill_kernels}k)" if a.spill_kernels else "0"
            row.extend([a.reused_built, a.check_status, spill_cell])
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dirs", nargs="+", help="One or more b70_*_sweep.sh output directories")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    args = ap.parse_args(argv)

    groups: Dict[str, List[ArmSummary]] = {}
    for d in args.sweep_dirs:
        groups[d] = load_sweep_dir(d)

    if args.json:
        print(json.dumps({k: [asdict(a) for a in v] for k, v in groups.items()}, indent=2))
    else:
        print(render_markdown(groups), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
