#!/usr/bin/env python3
"""0370: the offline ISA check of the OpenCL copy kernels (cpy.cl), no enqueue.

Upstream #32251 (1ae047c92, in with the 74e7f44 pin) moved the generic copy kernels' destination
coordinates into the per-element loop as four 64-bit div/mod; Xe has no integer divider, so every
element ran the emulated 64-bit division (a math.inv sequence). This tool compiles cpy.cl with the
backend's options (ggml_opencl_make_compile_opts: -cl-std=CL3.0 -cl-mad-enable
-cl-unsafe-math-optimizations -cl-finite-math-only -cl-fast-relaxed-math) for bmg-g21 (B60) and
bmg-g31 (B70), dumps IGC's ISA and reports per kernel: the instruction count, math.inv in the
whole kernel and inside its loops (a loop = a branch back to a label above it: goto.b, jmpi,
while), the instructions inside loops (total and per loop), and calls.

  tools/ocloc_cpy_loops.py <tree>/ggml/src/ggml-opencl/kernels/cpy.cl <outdir> [--json out.json]

PASS: every generic row-mapped copy kernel (the seven typed ones and the f32 pack kernel) has no
math.inv and no call inside a loop, on both targets, one dump per kernel. Exit 0 on PASS, 1 on FAIL,
2 on a tool error. Needs ocloc (the compute runtime's offline compiler).
"""
import json
import os
import re
import subprocess
import sys

OPTS = ("-cl-std=CL3.0 -cl-mad-enable -cl-unsafe-math-optimizations "
        "-cl-finite-math-only -cl-fast-relaxed-math")
DEVICES = ("bmg-g21", "bmg-g31")
GENERIC = ("kernel_cpy_f16_f16", "kernel_cpy_f16_f32", "kernel_cpy_f32_f16", "kernel_cpy_f32_f32",
           "kernel_cpy_i32_i32", "kernel_cpy_i32_f32", "kernel_cpy_f32_i32", "kernel_cpy_f32_f32_pack")
REPORT_ONLY = ("kernel_cpy_f32_f32_rows", "kernel_cpy_f32_f32_flat", "kernel_cpy_f32_f32_run",
               "kernel_cpy_f32_f32_t01")

LABEL = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):\s*$")
BRANCH = re.compile(r"\b(goto(?:\.b)?|jmpi|while|brd|brc)\b\s*(?:\([^)]*\))?\s+(.*)$")


def analyse(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = f.readlines()
    lines = []      # (kind, text): kind = label | instr
    for r in raw:
        s = r.split("//", 1)[0].rstrip()
        if not s.strip():
            continue
        m = LABEL.match(s.strip())
        if m:
            lines.append(("label", m.group(1)))
        else:
            lines.append(("instr", s.strip()))
    pos = {t: i for i, (k, t) in enumerate(lines) if k == "label"}
    loops = []
    for i, (k, t) in enumerate(lines):
        if k != "instr":
            continue
        m = BRANCH.search(t)
        if not m:
            continue
        for tok in m.group(2).split():
            if tok in pos and pos[tok] < i:
                loops.append((pos[tok], i))
    in_loop = [False] * len(lines)
    for a, b in loops:
        for j in range(a, b + 1):
            in_loop[j] = True
    instrs = [(i, t) for i, (k, t) in enumerate(lines) if k == "instr"]
    inv = sum(1 for _, t in instrs if "math.inv" in t)
    inv_loop = sum(1 for i, t in instrs if "math.inv" in t and in_loop[i])
    call_loop = sum(1 for i, t in instrs if re.search(r"\bcall[a-z]*\b", t) and in_loop[i])
    loop_instrs = sum(1 for i, _ in instrs if in_loop[i])
    sizes = sorted(sum(1 for j in range(a, b + 1) if lines[j][0] == "instr") for a, b in loops)
    return {"instrs": len(instrs), "math_inv": inv, "math_inv_in_loop": inv_loop,
            "call_in_loop": call_loop, "loops": len(loops), "loop_instrs": loop_instrs, "loop_sizes": sizes}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    jpath = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    os.makedirs(out, exist_ok=True)
    bad = False
    report = {}
    ver = subprocess.run(["ocloc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    print(f"ocloc {ver[0] if ver else '?'}; options: {OPTS}")
    for dev in DEVICES:
        d = os.path.join(out, dev)
        os.makedirs(d, exist_ok=True)
        dump = os.path.join(d, "dump")
        if os.path.isdir(dump) and os.listdir(dump):
            print(f"{dump} is not empty: give a fresh <outdir>")
            return 2
        env = dict(os.environ, IGC_ShaderDumpEnable="1", IGC_DumpToCustomDir=dump)
        r = subprocess.run(["ocloc", "compile", "-q", "-device", dev, "-file", src, "-options", OPTS,
                            "-output", "cpy", "-out_dir", d], env=env, capture_output=True, text=True)
        print(f"== {dev} compile rc={r.returncode}")
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 2
        asms = [os.path.join(dump, f) for f in sorted(os.listdir(dump)) if f.endswith(".asm")]
        by_kernel = {}
        for a in asms:
            with open(a, encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = re.match(r"^//\.kernel (\S+)\s*$", line)
                    if m:
                        by_kernel.setdefault(m.group(1), []).append(a)
                        break
        report[dev] = {}
        for kn in GENERIC + REPORT_ONLY:
            files = by_kernel.get(kn, [])
            if not files:
                print(f"{kn}: no ISA dump")
                if kn in GENERIC:
                    bad = True
                continue
            a = analyse(files[0])
            a["dumps"] = len(files)
            report[dev][kn] = a
            gate = kn in GENERIC
            ok = (a["math_inv_in_loop"] == 0 and a["call_in_loop"] == 0 and a["dumps"] == 1) if gate else True
            if not ok:
                bad = True
            print(f"{kn}: instrs={a['instrs']} math.inv={a['math_inv']} math.inv_in_loop={a['math_inv_in_loop']} "
                  f"call_in_loop={a['call_in_loop']} loops={a['loops']} loop_instrs={a['loop_instrs']} "
                  f"loop_sizes={','.join(map(str, a['loop_sizes'])) or '-'} "
                  f"dumps={a['dumps']}{'' if gate else ' (report only)'}{'' if ok else '  <- FAIL'}")
    if jpath:
        with open(jpath, "w") as f:
            json.dump(report, f, indent=1, sort_keys=True)
    print("OCLOC-CPY-LOOPS: " + ("FAIL (a generic copy kernel divides inside its row loop)" if bad else
          "PASS (no math.inv or call inside a generic copy kernel's loop, both targets)"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
