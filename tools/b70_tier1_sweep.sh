#!/usr/bin/env bash
# B70 Tier 1 lossless sweep for candidate-196 levers already in the patch series:
#   - 0569: GGML_OPENCL_CVT_FUSE=7      (check: GGML_OPENCL_CVT_FUSE_CHECK=1)
#   - 0570: GGML_OPENCL_F32MM_BM=1 + GGML_OPENCL_F32MM_GATE1=1
#                                       (check: GGML_OPENCL_F32MM_CHECK=1)
#   - 0571: GGML_OPENCL_HC_NORM_ROW=1   (check: GGML_OPENCL_HC_NORM_ROW_CHECK=1)
#   - 0525: GGML_OPENCL_KQ_RL=1         (check: GGML_OPENCL_KQ_RL_CHECK=1)
#   - 0580: GGML_OPENCL_GDN_RS_INTEL=1  (no byte-check switch; needs KL/parity row)
#   - 0504: GGML_OPENCL_ARGMAX_READ=0   (USM zero-copy argmax vs CL_TRUE default 1;
#                                       check in served run: ARCINT_GREEDY_DEVICE_CHECK=1)
#
# Usage:
#   tools/b70_tier1_sweep.sh --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
#       [--bench /path/to/llama-bench] [--pp 4096] [--tg 128] [--ub 2048] \
#       [--reps 3] [--out DIR] [--check] [--with-kinfo] [--dry-run]
#
# Proof protocol (docs/decisions/2026-12-18-audited-levers-off-unless-proven.md
# and 2026-12-19-head-defaults.md):
#   1. Run once with --check to capture byte-exact *_CHECK gates (0 differing).
#   2. Run interleaved A/B arms (base vs lever vs base) for prefill/decode wall
#      rows, plus prompt-text md5 parity outside this script.
#   3. Note: GGML_OPENCL_GDN_RS_INTEL changes verify-round sums and must pass
#      the 0.03 nats decode KL bar before any default flip.
set -euo pipefail

MODEL=""
BENCH="${LLAMA_BENCH:-llama-bench}"
PP=4096
TG=128
UB=2048
REPS=3
OUT="b70-tier1-sweep-$(date +%Y%m%d-%H%M%S)"
CHECK=0
WITH_KINFO=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)      MODEL="$2"; shift 2 ;;
        --bench)      BENCH="$2"; shift 2 ;;
        --pp)         PP="$2"; shift 2 ;;
        --tg)         TG="$2"; shift 2 ;;
        --ub)         UB="$2"; shift 2 ;;
        --reps)       REPS="$2"; shift 2 ;;
        --out)        OUT="$2"; shift 2 ;;
        --check)      CHECK=1; shift ;;
        --with-kinfo) WITH_KINFO=1; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        --)           shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$MODEL" ]]; then
    echo "error: --model is required" >&2
    exit 2
fi
if [[ "$DRY_RUN" -eq 0 && ! -x "$(command -v "$BENCH" || true)" ]]; then
    echo "error: llama-bench not executable: $BENCH (pass --bench or set LLAMA_BENCH)" >&2
    exit 2
fi
if [[ "$DRY_RUN" -eq 0 && ! -f "$MODEL" ]]; then
    echo "error: model file not found: $MODEL" >&2
    exit 2
fi

# Baseline pins all Tier 1 audited levers off explicitly.
BASE_ENV=(
    GGML_OPENCL_CVT_FUSE=0
    GGML_OPENCL_F32MM_BM=0
    GGML_OPENCL_F32MM_GATE1=0
    GGML_OPENCL_HC_NORM_ROW=0
    GGML_OPENCL_KQ_RL=0
    GGML_OPENCL_GDN_RS_INTEL=0
    GGML_OPENCL_ARGMAX_READ=1
)

# name | extra env vars | check env vars (used when --check is set)
ARMS=(
    "base||"
    "cvt_fuse|GGML_OPENCL_CVT_FUSE=7|GGML_OPENCL_CVT_FUSE_CHECK=1"
    "f32mm|GGML_OPENCL_F32MM_BM=1 GGML_OPENCL_F32MM_GATE1=1|GGML_OPENCL_F32MM_CHECK=1"
    "hc_norm_row|GGML_OPENCL_HC_NORM_ROW=1|GGML_OPENCL_HC_NORM_ROW_CHECK=1"
    "prefill_all3|GGML_OPENCL_CVT_FUSE=7 GGML_OPENCL_F32MM_BM=1 GGML_OPENCL_F32MM_GATE1=1 GGML_OPENCL_HC_NORM_ROW=1|GGML_OPENCL_CVT_FUSE_CHECK=1 GGML_OPENCL_F32MM_CHECK=1 GGML_OPENCL_HC_NORM_ROW_CHECK=1"
    "kq_rl|GGML_OPENCL_KQ_RL=1|GGML_OPENCL_KQ_RL_CHECK=1"
    "gdn_rs_intel|GGML_OPENCL_GDN_RS_INTEL=1|"
    "argmax_usm|GGML_OPENCL_ARGMAX_READ=0|ARCINT_GREEDY_DEVICE_CHECK=1"
)

run_arm() {
    local tag="$1"
    local name="$2"
    local extra_str="$3"
    local check_str="$4"

    local -a envs=("${BASE_ENV[@]}")
    if [[ -n "$extra_str" ]]; then
        read -r -a _e <<< "$extra_str"
        envs+=("${_e[@]}")
    fi
    if [[ "$CHECK" -eq 1 && -n "$check_str" ]]; then
        read -r -a _c <<< "$check_str"
        envs+=("${_c[@]}")
    fi
    if [[ "$WITH_KINFO" -eq 1 ]]; then
        envs+=("GGML_OPENCL_KINFO=1")
    fi

    local -a cmd=(
        "$BENCH"
        -m "$MODEL"
        -ngl 999
        -fa 1
        -ub "$UB"
        -p "$PP"
        -n "$TG"
        -r "$REPS"
        "${EXTRA_ARGS[@]}"
    )
    local logfile="$OUT/${tag}-${name}.log"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] env %s %s > %s 2>&1\n' "${envs[*]}" "${cmd[*]}" "$logfile"
        return 0
    fi
    echo "=== [$tag] $name ==="
    env "${envs[@]}" "${cmd[@]}" 2>&1 | tee "$logfile"
}

if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$OUT"
    {
        echo "date=$(date -Iseconds)"
        echo "model=$MODEL"
        echo "bench=$BENCH"
        echo "pp=$PP tg=$TG ub=$UB reps=$REPS check=$CHECK kinfo=$WITH_KINFO"
    } > "$OUT/meta.txt"
fi

if [[ "$CHECK" -eq 1 ]]; then
    REPS=1
    for entry in "${ARMS[@]}"; do
        IFS='|' read -r name extra_str check_str <<< "$entry"
        [[ "$name" == "base" ]] && continue
        run_arm "check" "$name" "$extra_str" "$check_str"
    done
else
    # Interleaved A/B order: base before, each arm, base after.
    run_arm "00" "base" "" ""
    idx=1
    for entry in "${ARMS[@]}"; do
        IFS='|' read -r name extra_str check_str <<< "$entry"
        [[ "$name" == "base" ]] && continue
        printf -v tag "%02d" "$idx"
        run_arm "$tag" "$name" "$extra_str" "$check_str"
        idx=$((idx + 1))
    done
    printf -v tag "%02d" "$idx"
    run_arm "$tag" "base" "" ""
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    echo "logs written to: $OUT"
    echo "next: compare prompt-text md5 for prefill arms, decode KL (<=0.03 nats) for gdn_rs_intel,"
    echo "      and run a separate served A/B with ARCINT_DFLASH_DEFER_INJECT=0 vs 1 if using DFlash2."
fi
