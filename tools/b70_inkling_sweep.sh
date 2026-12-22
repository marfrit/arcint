#!/usr/bin/env bash
# B70 sweep for Inkling 2 Mini levers already in candidate-196 (previously
# measured on B60 only — README.md "Known limits"):
#   - 0071/0168: GGML_OPENCL_KQ_MM_ID_I8=1
#   - 0190/0191: GGML_OPENCL_KQ_MM_ID_I8_WIDE=1
#   - 0222:      GGML_OPENCL_KQ_MM_ID_I8_XT=64
#   - 0264-0267: GGML_OPENCL_KQ_MM_ID_I8_2D=1
#   - 0198:      GGML_OPENCL_FA_PORT_GRF=128 vs 256
#
# Usage:
#   tools/b70_inkling_sweep.sh --model /path/to/Inkling-2-Mini-IQ4_NL.gguf \
#       [--bench /path/to/llama-bench] [--pp 4096] [--tg 128] [--ub 1024] \
#       [--reps 3] [--out DIR] [--with-kinfo] [--dry-run]
set -euo pipefail

MODEL=""
BENCH="${LLAMA_BENCH:-llama-bench}"
PP=4096
TG=128
UB=1024
REPS=3
OUT="b70-inkling-sweep-$(date +%Y%m%d-%H%M%S)"
WITH_KINFO=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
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

BASE_ENV=(
    GGML_OPENCL_KQ_MM_ID_I8=1
    GGML_OPENCL_KQ_MM_ID_I8_WIDE=0
    GGML_OPENCL_KQ_MM_ID_I8_XT=32
    GGML_OPENCL_KQ_MM_ID_I8_2D=0
    GGML_OPENCL_FA_PORT_GRF=256
)

ARMS=(
    "base_i8|"
    "wide|GGML_OPENCL_KQ_MM_ID_I8_WIDE=1"
    "wide_xt64|GGML_OPENCL_KQ_MM_ID_I8_WIDE=1 GGML_OPENCL_KQ_MM_ID_I8_XT=64"
    "id2d|GGML_OPENCL_KQ_MM_ID_I8_2D=1"
    "fa_grf128|GGML_OPENCL_FA_PORT_GRF=128"
    "id2d_fa128|GGML_OPENCL_KQ_MM_ID_I8_2D=1 GGML_OPENCL_FA_PORT_GRF=128"
)

run_arm() {
    local tag="$1" name="$2" extra_str="$3"
    local -a envs=("${BASE_ENV[@]}")
    if [[ -n "$extra_str" ]]; then read -r -a _e <<< "$extra_str"; envs+=("${_e[@]}"); fi
    if [[ "$WITH_KINFO" -eq 1 ]]; then envs+=("GGML_OPENCL_KINFO=1"); fi

    local -a cmd=("$BENCH" -m "$MODEL" -ngl 999 -fa 1 -ub "$UB" -p "$PP" -n "$TG" -r "$REPS" "${EXTRA_ARGS[@]}")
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
    printf 'date=%s\nmodel=%s\nbench=%s\npp=%s tg=%s ub=%s reps=%s kinfo=%s\n' \
        "$(date -Iseconds)" "$MODEL" "$BENCH" "$PP" "$TG" "$UB" "$REPS" "$WITH_KINFO" > "$OUT/meta.txt"
fi

run_arm "00" "base_i8" ""
idx=1
for entry in "${ARMS[@]}"; do
    IFS='|' read -r name extra_str <<< "$entry"
    [[ "$name" == "base_i8" ]] && continue
    printf -v tag "%02d" "$idx"
    run_arm "$tag" "$name" "$extra_str"
    idx=$((idx + 1))
done
printf -v tag "%02d" "$idx"
run_arm "$tag" "base_i8" ""

if [[ "$DRY_RUN" -eq 0 ]]; then
    echo "logs written to: $OUT"
    echo "note: check 0 spills in KINFO for fa_grf128 and record B70 KL parity for id2d."
fi
