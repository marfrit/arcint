#!/bin/bash
# Offline compile gate for the dense q5_0 flat matvec: the kernel builds for the card family
# and the pass prefetch keeps the planes in registers.
#
# The kernel walks the k axis in passes; one pass loads the four rows' qs, qh and d for the
# pass after it and dots the planes the pass before it loaded. The two live plane sets are 48
# GRF of the 128 the card hands a simd16 kernel, so the gate checks that the build stays out
# of the scratch surface instead of spilling the lookahead.
#
# ocloc compiles the kernel file for the card family without a GPU. Measured with ocloc
# 26.27.1 for bmg, the backend's build options:
#   pass loads its own planes : 1040 instructions, 114 GRF touched, 12 scalar plane loads
#   one pass ahead           : 1091 instructions, 116 GRF touched, 8 64-bit plane loads
# Both stay out of the scratch surface. The four qs words of a row go from two scalar loads
# to one 64-bit load.
# Usage: test-opencl-q5-0-prefetch-ocloc.sh <mul_mv_q5_0_f32_flat.cl> <work dir>
# A host without a usable ocloc skips the case (exit 77).
set -uo pipefail

CL=${1:?usage: test-opencl-q5-0-prefetch-ocloc.sh <mul_mv_q5_0_f32_flat.cl> <work dir>}
WORK=${2:?usage: test-opencl-q5-0-prefetch-ocloc.sh <mul_mv_q5_0_f32_flat.cl> <work dir>}
OCLOC=${OCLOC:-/usr/bin/ocloc}
DEV=${OCLOC_DEVICE:-bmg}
OPTIONS="-cl-std=CL3.0 -cl-mad-enable -cl-unsafe-math-optimizations -cl-finite-math-only -cl-fast-relaxed-math"

if ! [ -x "$OCLOC" ]; then
    echo "SKIP: no $OCLOC (this check needs the offline compiler only, no GPU)"
    exit 77
fi
rm -rf "$WORK"
mkdir -p "$WORK/igc"

IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$WORK/igc" \
    "$OCLOC" compile -device "$DEV" -file "$CL" -output "$WORK/k" -options "$OPTIONS" > "$WORK/compile.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
    echo "FAIL: $OCLOC compile for $DEV rejected the q5_0 flat matvec (rc=$rc)"
    grep -E " error" "$WORK/compile.log" | head -5
    exit 1
fi

asm=$(ls "$WORK"/igc/*_entry_*.asm 2>/dev/null | head -1)
if [ -z "$asm" ]; then
    echo "FAIL: the dump carries no kernel entry, the check would not cover the kernel"
    exit 1
fi

kn=$(grep -m1 -oE '^//\.kernel [A-Za-z0-9_]+' "$asm" | cut -d' ' -f2)
inst=$(grep -m1 -oE '^//\.instCount [0-9]+' "$asm" | cut -d' ' -f2)
if [ "$kn" != "kernel_mul_mv_q5_0_f32_flat" ]; then
    echo "FAIL: the entry is '$kn', not kernel_mul_mv_q5_0_f32_flat"
    exit 1
fi

# instruction lines only: the dump's options and declares name the scratch surface too
body() { grep -vE '^(//|$)' "$asm"; }
n_spill=$(body | grep -cwE 'scratch|spill|fill')
if [ "$n_spill" -ne 0 ]; then
    echo "FAIL: the pass prefetch spills ($n_spill scratch references)"
    body | grep -wE 'scratch|spill|fill' | head -5
    exit 1
fi

# a row's four qs words are one 64-bit load, twice: once in the prologue, once a pass
n_qs64=$(body | grep -cw 'load.ugm.d32x2.a64')
if [ "$n_qs64" -lt 8 ]; then
    echo "FAIL: $n_qs64 64-bit plane loads, expected the four rows of the first pass and of one lookahead"
    exit 1
fi

regs=$(body | grep -oE '\br[0-9]+' | sed 's/^r//' | sort -n | uniq | grep -vE '^(0|127)$' | wc -l)
echo "ocloc $DEV: $kn builds, ${inst:-?} instructions, no spill, $regs GRF touched, $n_qs64 64-bit plane loads"