#!/usr/bin/env python3
"""Offline auditor for Q5_K (or any matching) OpenCL kernels using KINFO logs
and/or ocloc IGC shader dumps (.asm / .zeinfo).

Policy note (docs/decisions/2026-11-26-no-int8-requantised-q6k-q5k.md):
  Never requantize Q5_K/Q6_K weights to int8. Use this tool to diagnose and
  remove spills, indirect GRF accesses, and IGC rolled-loop retries in native
  Q5_K kernels.

Supported inputs (any mix of files or directories):
  1. Runtime logs containing GGML_OPENCL_KINFO=1 lines (patch 0566 format):
       KINFO <name> sg=<n> sgcount=<n> spill=<n> private=<n> local_mem=<n> ...
  2. ocloc IGC dump directories / files (*.asm, *.zeinfo) produced with:
       IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> ocloc compile ...

Flags reported per kernel:
  - SPILL:         KINFO spill>0 / private>0, or .zeinfo scratch/spill entries
  - INDIRECT_GRF:  register-indirect addressing (e.g. r[a0.0...], a0.0 indirect)
  - RETRY_ROLLED:  IGC retry dump filename containing "_1_" (rolled-loop retry)
  - ROLLED_LOOP:   backward jump loop count exceeding --max-loops (default 2)

Usage:
  tools/audit_q5k_isa.py [options] <path> [<path> ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Iterable, List

# Exact patch 0566 KINFO format:
#   KINFO %s sg=%zu sgcount=%zu spill=%llu private=%llu local_mem=%llu
#   wg_max=%zu wg_pref_mult=%zu compile_wg=%zu,%zu,%zu local=%zu,%zu,%zu global=%zu,%zu,%zu
KINFO_RE = re.compile(
    r"\bKINFO\s+(?P<name>\S+)"
    r"\s+sg=(?P<sg>\d+)"
    r"\s+sgcount=(?P<sgcount>\d+)"
    r"\s+spill=(?P<spill>\d+)"
    r"\s+private=(?P<private>\d+)"
    r"\s+local_mem=(?P<local_mem>\d+)"
    r"(?:\s+wg_max=(?P<wg_max>\d+))?"
    r"(?:\s+wg_pref_mult=(?P<wg_pref_mult>\d+))?"
)

ASM_KERNEL_RE = re.compile(r"^//\.kernel\s+(\S+)")
ASM_GRF_RE = re.compile(r"\bnumGRF=(\d+)")
ASM_LABEL_RE = re.compile(r"^(_0_\d+|L\d+):")
ASM_JUMP_RE = re.compile(r"^\s*(?:\(W[^)]*\)\s*)?(?:jmpi|goto|while)\b.*?(_0_\d+|L\d+)")
ASM_INDIRECT_RE = re.compile(r"\br\[a0\.\d+(?:[^\]]*)\]|\bmov\s+[^/\n]*\ba0\.\d+")
ASM_DPAS_RE = re.compile(r"\bdpas\b")
ASM_LDG_RE = re.compile(r"\bload\.ugm\b")
ASM_LDS_RE = re.compile(r"\bload\.slm\b")
ASM_SPILL_RE = re.compile(r"\b(?:spill_size|per_thread_memory_buffers|private_size)\b")


@dataclass
class KernelFinding:
    source: str
    kind: str  # "kinfo" | "asm" | "zeinfo"
    kernel: str
    sg: int = 0
    num_grf: int = 0
    spill_bytes: int = 0
    private_bytes: int = 0
    local_mem_bytes: int = 0
    indirect_grf: int = 0
    loops: int = 0
    dpas: int = 0
    load_ugm: int = 0
    load_slm: int = 0
    retry_dump: bool = False
    flags: List[str] = field(default_factory=list)


def matches_pattern(name: str, pattern: re.Pattern[str] | None) -> bool:
    return True if pattern is None else pattern.search(name) is not None


def parse_kinfo_text(text: str, source: str, pattern: re.Pattern[str] | None) -> List[KernelFinding]:
    findings: List[KernelFinding] = []
    for line in text.splitlines():
        m = KINFO_RE.search(line)
        if not m:
            continue
        name = m.group("name")
        if not matches_pattern(name, pattern):
            continue
        spill = int(m.group("spill"))
        private = int(m.group("private"))
        flags: List[str] = []
        if spill > 0 or private > 0:
            flags.append("SPILL")
        findings.append(
            KernelFinding(
                source=source,
                kind="kinfo",
                kernel=name,
                sg=int(m.group("sg")),
                spill_bytes=spill,
                private_bytes=private,
                local_mem_bytes=int(m.group("local_mem")),
                flags=flags,
            )
        )
    return findings


def parse_asm_text(
    text: str,
    source: str,
    pattern: re.Pattern[str] | None,
    max_loops: int,
) -> List[KernelFinding]:
    lines = text.splitlines()
    kernel_name = os.path.basename(source)
    num_grf = 0
    labels = {}
    loops = 0
    indirect_grf = 0
    dpas = 0
    ldg = 0
    lds = 0

    for i, line in enumerate(lines):
        mk = ASM_KERNEL_RE.match(line)
        if mk:
            kernel_name = mk.group(1)
        if num_grf == 0:
            mg = ASM_GRF_RE.search(line)
            if mg:
                num_grf = int(mg.group(1))
        ml = ASM_LABEL_RE.match(line)
        if ml:
            labels[ml.group(1)] = i

    if not matches_pattern(kernel_name, pattern):
        return []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        mj = ASM_JUMP_RE.match(line)
        if mj and mj.group(1) in labels and labels[mj.group(1)] < i:
            loops += 1
        if ASM_INDIRECT_RE.search(line):
            indirect_grf += 1
        if ASM_DPAS_RE.search(line):
            dpas += 1
        if ASM_LDG_RE.search(line):
            ldg += 1
        if ASM_LDS_RE.search(line):
            lds += 1

    retry_dump = "_1_" in os.path.basename(source)
    flags: List[str] = []
    if retry_dump:
        flags.append("RETRY_ROLLED")
    if indirect_grf > 0:
        flags.append("INDIRECT_GRF")
    if loops > max_loops:
        flags.append("ROLLED_LOOP")

    return [
        KernelFinding(
            source=source,
            kind="asm",
            kernel=kernel_name,
            num_grf=num_grf,
            indirect_grf=indirect_grf,
            loops=loops,
            dpas=dpas,
            load_ugm=ldg,
            load_slm=lds,
            retry_dump=retry_dump,
            flags=flags,
        )
    ]


def parse_zeinfo_text(text: str, source: str, pattern: re.Pattern[str] | None) -> List[KernelFinding]:
    """Parse IGC .zeinfo text blocks for scratch/spill/private memory entries."""
    findings: List[KernelFinding] = []
    cur_name: str | None = None
    cur_hits = 0

    def flush() -> None:
        nonlocal cur_name, cur_hits
        if cur_name and cur_hits > 0 and matches_pattern(cur_name, pattern):
            findings.append(
                KernelFinding(
                    source=source,
                    kind="zeinfo",
                    kernel=cur_name,
                    spill_bytes=cur_hits,  # count of scratch/spill entries in zeinfo block
                    flags=["SPILL"],
                )
            )
        cur_name = None
        cur_hits = 0

    for line in text.splitlines():
        mn = re.match(r"^\s*-\s*name:\s*(\S+)\s*$", line)
        if mn:
            flush()
            cur_name = mn.group(1)
            continue
        if cur_name is not None and ASM_SPILL_RE.search(line):
            cur_hits += 1
    flush()
    return findings


def iter_input_files(paths: Iterable[str]) -> List[str]:
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in sorted(files):
                    out.append(os.path.join(root, fn))
        else:
            out.append(p)
    return out


def audit_paths(
    paths: Iterable[str],
    pattern_str: str = r"q5_?[kK]",
    max_loops: int = 2,
) -> List[KernelFinding]:
    pattern = None if pattern_str.lower() == "all" else re.compile(pattern_str, re.IGNORECASE)
    findings: List[KernelFinding] = []

    for path in iter_input_files(paths):
        lower = path.lower()
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError as exc:
            print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
            continue

        if lower.endswith(".asm"):
            findings.extend(parse_asm_text(text, path, pattern, max_loops))
        elif lower.endswith(".zeinfo"):
            findings.extend(parse_zeinfo_text(text, path, pattern))
        else:
            kinfo = parse_kinfo_text(text, path, pattern)
            if kinfo:
                findings.extend(kinfo)
            elif "//.kernel " in text:
                findings.extend(parse_asm_text(text, path, pattern, max_loops))
    return findings


def format_table(findings: List[KernelFinding]) -> str:
    if not findings:
        return "No matching kernels found."
    header = (
        f"{'KERNEL':<42} {'KIND':<6} {'GRF/SG':<7} {'SPILL':<7} {'PRIV':<7} "
        f"{'IND':<4} {'LOOPS':<5} {'DPAS':<5} {'FLAGS'}"
    )
    lines = [header, "-" * len(header)]
    for f in findings:
        gs = str(f.num_grf) if f.kind == "asm" else (str(f.sg) if f.sg else "-")
        flag_str = ",".join(f.flags) if f.flags else "OK"
        lines.append(
            f"{f.kernel:<42} {f.kind:<6} {gs:<7} {f.spill_bytes:<7} {f.private_bytes:<7} "
            f"{f.indirect_grf:<4} {f.loops:<5} {f.dpas:<5} {flag_str}"
        )
    flagged = sum(1 for f in findings if f.flags)
    lines.append(f"\nSummary: {len(findings)} entries, {flagged} flagged")
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="KINFO log files, .asm/.zeinfo files, or dump directories")
    ap.add_argument(
        "--pattern",
        default=r"q5_?[kK]",
        help="Regex matching kernel names (default: q5_?[kK]; pass 'all' for every kernel)",
    )
    ap.add_argument(
        "--max-loops",
        type=int,
        default=2,
        help="Backward-jump loop count threshold before flagging ROLLED_LOOP (default: 2)",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of a table")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any SPILL, INDIRECT_GRF, or RETRY_ROLLED flag is present",
    )
    args = ap.parse_args(argv)

    findings = audit_paths(args.paths, pattern_str=args.pattern, max_loops=args.max_loops)
    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=2))
    else:
        print(format_table(findings))

    if args.strict:
        hard = {"SPILL", "INDIRECT_GRF", "RETRY_ROLLED"}
        if any(hard.intersection(f.flags) for f in findings):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
