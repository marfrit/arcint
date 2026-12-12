#!/bin/bash
# Offline compile gate for the DPAS flash-attention prompt kernel: it is built once a head
# size, so every head size the dispatch maps has to compile. GPT-OSS 20B attends with head 64
# over an f16 cache and had no build at all; flash_attn_dpas.cl derives KC, NKB, NDC and its
# local tile from -DDK=, so the new variant is only compiled and measured here.
#
# ocloc compiles the kernel file for bmg-g21 without a GPU. Measured with
# ocloc 26.27.1 for bmg-g21, the options of the sub-group 16 build (-DDK=<n> -DFA_SG=16
# -DNSG=16 -DBK=32 -cl-intel-256-GRF-per-thread):
#   DK=128  grf 256 simd 16 slm 12288  scratch 0     (the build at 128 exists)
#   DK=64   grf 256 simd 16 slm  8192  scratch 0     (the new entry)
#   DK=256  grf 256 simd 16 slm 20480  scratch 16384 (the 256 build carries the query
#                                                     group's options beside these; its own
#                                                     limits are not this case's must)
# A variant that spills to scratch or grows a call is a loss on the device, so the head-64 build
# is pinned: scratch 0, at most 8 KiB of local memory, no call in the ISA.
# Usage: test-opencl-fa-dpas-ocloc.sh <flash_attn_dpas.cl> <work dir>
# A host without a usable ocloc skips the case (exit 77).
set -uo pipefail

CL=${1:?usage: test-opencl-fa-dpas-ocloc.sh <flash_attn_dpas.cl> <work dir>}
WORK=${2:?usage: test-opencl-fa-dpas-ocloc.sh <flash_attn_dpas.cl> <work dir>}
OCLOC=${OCLOC:-/usr/bin/ocloc}
DEV=${OCLOC_DEVICE:-bmg-g21}
# the head sizes the startup builds, ggml-opencl-fa-dpas-route.h's entries but the 512 one
# (tests/test-opencl-fa-dpas-route.cpp checks this list against the rule)
DKS="-DDK=256 -DDK=128 -DDK=64"
OPTIONS="-cl-std=CL3.0 -cl-mad-enable -cl-unsafe-math-optimizations -cl-finite-math-only -cl-fast-relaxed-math -cl-intel-256-GRF-per-thread -DFA_SG=16 -DNSG=16 -DBK=32"

if ! [ -x "$OCLOC" ]; then
    echo "SKIP: no $OCLOC (this check needs the offline compiler only, no GPU)"
    exit 77
fi
[ -r "$CL" ] || { echo "FAIL: $CL is not readable"; exit 1; }
rm -rf "$WORK"
mkdir -p "$WORK"

bad=0
for dko in $DKS; do
    dk=${dko#-DDK=}
    d=$WORK/dk$dk; mkdir -p "$d/igc"
    IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$d/igc" \
        "$OCLOC" compile -device "$DEV" -file "$CL" -output "$d/k" -options "$OPTIONS $dko" > "$d/compile.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] || ! ls "$d"/k*.bin >/dev/null 2>&1; then
        echo "FAIL: ocloc rejected $dko (rc=$rc)"
        grep -E " error" "$d/compile.log" | head -5 | sed 's/^/    /'
        bad=$((bad+1)); continue
    fi
    z=$(ls "$d"/igc/*.zeinfo 2>/dev/null | head -1)
    if [ -z "$z" ]; then
        echo "FAIL: $dko left no .zeinfo, its limits cannot be read"
        bad=$((bad+1)); continue
    fi
    calls=$(cat "$d"/igc/*_entry_*.asm 2>/dev/null | grep -v '^ *//' | grep -cwE 'call|calla')
    slm=$(grep -m1 -oE 'slm_size: *[0-9]+' "$z" | grep -oE '[0-9]+$')
    scratch=$(grep -A4 -m1 'per_thread_memory_buffers' "$z" | grep -cwE 'type: *scratch')
    printf 'DK=%-4s built: slm %s, scratch %s, calls %s\n' "$dk" "${slm:-?}" "${scratch:-?}" "${calls:-0}"
    if [ "$dk" = 64 ] && { [ "${calls:-1}" -ne 0 ] || [ "${scratch:-1}" -ne 0 ] || [ "${slm:-999999}" -gt 8192 ]; }; then
        echo "FAIL: the head-64 variant passes a limit (slm ${slm:-?} > 8192, scratch or calls above 0)"
        bad=$((bad+1))
    fi
done

[ $bad -eq 0 ] || { echo "ocloc $DEV: $bad of 3 head-size builds are not acceptable"; exit 1; }
echo "ocloc $DEV: 3/3 head sizes built, the head-64 variant within its limits"
