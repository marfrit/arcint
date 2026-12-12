#!/bin/bash
# Offline compile gate for the copy kernels: the per-element copy loop carries no math.inv.
# The shipped text split the flat element ordinal with four 64-bit divides and modulos per
# element (i0 = n % ne0, ...); Xe has no 64-bit integer divider, so each compiles to a
# reciprocal (math.inv) plus a correction sequence, and the loop grew to ~936 instructions per
# element. The kernels now split the ordinal once per work item with shifted magic multiplies
# the host computes and carry the coordinates along the row.
#
# ocloc compiles the kernel file for the card family without a GPU. Measured with
# ocloc 26.27.1 for bmg, the backend's build options:
#   shipped text : kernel_cpy_f16_f16/f16_f32/f32_f16/f32_f32/i32_i32/i32_f32/f32_i32
#                  1030-1048 instructions, 9 math.inv each; kernel_cpy_f32_f32_pack 1236, 13
#   this text    : 692-705 instructions, 0 math.inv each; pack 907, 4 math.inv from its
#                  row/lane setup (lsz/tpr, lid/tpr, row % ne01), once per work item
# The seven type-pair kernels must carry 0; the pack kernel at most 4, its documented prologue.
# Usage: test-opencl-cpy-ocloc.sh <cpy.cl> <work dir>
# A host without a usable ocloc skips the case (exit 77).
set -uo pipefail

CL=${1:?usage: test-opencl-cpy-ocloc.sh <cpy.cl> <work dir>}
WORK=${2:?usage: test-opencl-cpy-ocloc.sh <cpy.cl> <work dir>}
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
    echo "FAIL: $OCLOC compile for $DEV rejected the copy kernels (rc=$rc)"
    grep -E " error" "$WORK/compile.log" | head -5
    exit 1
fi

n=0; bad=0
printf '%-26s %8s %6s\n' kernel instructions math.inv
for a in "$WORK"/igc/*_entry_*.asm; do
    [ -e "$a" ] || continue
    kn=$(grep -m1 -oE '^//\.kernel [A-Za-z0-9_]+' "$a" | cut -d' ' -f2)
    inst=$(grep -m1 -oE '^//\.instCount [0-9]+' "$a" | cut -d' ' -f2)
    inv=$(grep -v '^ *//' "$a" | grep -cwE 'math\.inv')
    case "$kn" in
        kernel_cpy_f32_f32_pack) limit=4 ;;   # its row/lane setup, once per work item
        kernel_cpy_f16_f16|kernel_cpy_f16_f32|kernel_cpy_f32_f16|kernel_cpy_f32_f32|\
        kernel_cpy_i32_i32|kernel_cpy_i32_f32|kernel_cpy_f32_i32) limit=0 ;;
        *) continue ;;                        # the flat, rows, t01 and run kernels never had the split
    esac
    n=$((n+1))
    flag=""
    [ "$inv" -gt "$limit" ] && { flag="  <-- FAIL (limit $limit)"; bad=$((bad+1)); }
    printf '%-26s %8s %6s%s\n' "$kn" "${inst:-?}" "$inv" "$flag"
done

# a kernel the regex did not find would be a silent pass
if [ $n -ne 8 ]; then
    echo "FAIL: $n of the 8 copy kernels in the dump, the check would not cover them"
    exit 1
fi
echo "ocloc ${DEV}: $((n-bad))/$n copy kernels within their math.inv limit"
[ $bad -eq 0 ]
