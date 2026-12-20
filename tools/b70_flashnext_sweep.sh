#!/usr/bin/env bash
# B70 sweep for Qwen3.8-Flash-Next (IQ3_S) levers already in candidate-196:
#   - 0071/0168: GGML_OPENCL_KQ_MM_ID_I8=1 (FMT=iq3_s) — currently default OFF
#   - 0086/0087: LLAMA_GDN_REPLAY=1 — frees GDN snapshot VRAM for more cached experts
#   - 0570:      GGML_OPENCL_F32MM_BM=1 GGML_OPENCL_F32MM_GATE1=1
#   - 0190/0191: GGML_OPENCL_KQ_MM_ID_I8_WIDE=1 (only affects iq3_s once
#                mul_mm_id_iq3_s_i8_wide.draft.cl is integrated)
#
# Usage:
#   tools/b70_flashnext_sweep.sh --model /path/to/Qwen3.8-Flash-Next-IQ3_S.gguf \
#       [--bench /path/to/llama-bench] [--pp 4096] [--tg 128] [--ub 2048] \
#       [--reps 3] [--out DIR] [--check] [--with-kinfo] [--dry-run]
set -euo pipefail

MODEL=""
BENCH="${LLAMA_BENCH:-llama-bench}"
PP=4096
TG=128
UB=2048
REPS=3
OUT="b70-flashnext-sweep-$(date +%Y%m%d-%H%M%S)"
CHECK=0
WITH_KINFO=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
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

BASE_ENV=(
    GGML_OPENCL_KQ_MM_ID_I8=0
    GGML_OPENCL_KQ_MM_ID_I8_WIDE=0
    GGML_OPENCL_F32MM_BM=0
    GGML_OPENCL_F32MM_GATE1=0
    LLAMA_GDN_REPLAY=0
)

ARMS=(
    "base||"
    "id_i8_iq3s|GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_FMT=iq3_s|"
    "id_i8_wide|GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_FMT=iq3_s GGML_OPENCL_KQ_MM_ID_I8_WIDE=1|"
    "gdn_replay|LLAMA_GDN_REPLAY=1|"
    "f32mm|GGML_OPENCL_F32MM_BM=1 GGML_OPENCL_F32MM_GATE1=1|GGML_OPENCL_F32MM_CHECK=1"
    "combo|GGML_OPENCL_KQ_MM_ID_I8=1 GGML_OPENCL_KQ_MM_ID_I8_FMT=iq3_s LLAMA_GDN_REPLAY=1 GGML_OPENCL_F32MM_BM=1 GGML_OPENCL_F32MM_GATE1=1|GGML_OPENCL_F32MM_CHECK=1"
)

run_arm() {
    local tag="$1" name="$2" extra_str="$3" check_str="$4"
    local -a envs=("${BASE_ENV[@]}")
    if [[ -n "$extra_str" ]]; then read -r -a _e <<< "$extra_str"; envs+=("${_e[@]}"); fi
    if [[ "$CHECK" -eq 1 && -n "$check_str" ]]; then read -r -a _c <<< "$check_str"; envs+=("${_c[@]}"); fi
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
    printf 'date=%s\nmodel=%s\nbench=%s\npp=%s tg=%s ub=%s reps=%s check=%s kinfo=%s\n' \
        "$(date -Iseconds)" "$MODEL" "$BENCH" "$PP" "$TG" "$UB" "$REPS" "$CHECK" "$WITH_KINFO" > "$OUT/meta.txt"
fi

if [[ "$CHECK" -eq 1 ]]; then
    REPS=1
    for entry in "${ARMS[@]}"; do
        IFS='|' read -r name extra_str check_str <<< "$entry"
        [[ "$name" == "base" ]] && continue
        run_arm "check" "$name" "$extra_str" "$check_str"
    done
else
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
    echo "note: id_i8_iq3s and gdn_replay need a KL/parity row (<=0.03 nats) before flipping defaults."
fi
