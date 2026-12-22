#!/usr/bin/env bash
# B70 A/B sweep for DFlash2 speculative decoding optimizations:
#   - 43485d3a: ARCINT_DFLASH_DEFER_INJECT=0 vs 1  (defer single-lane verify inject)
#   - 0587:     ARCINT_DFLASH_OWN_ARENAS=0 vs 1    (standalone non-shared draft arenas)
#   - 0588:     ARCINT_SPEC_TOPK_CHECK=1           (verify logits top-k byte check)
#   - Diagnostics: LLAMA_DECODE_TIMING=1, optional GGML_OPENCL_KINFO=1
#
# Usage:
#   tools/b70_dflash2_sweep.sh --arcint /path/to/arcint --model /path/to/target.gguf \
#       --dflash /path/to/dflash.gguf [--prompt "text"] [--max-tokens 128] \
#       [--port 18920] [--out DIR] [--with-topk-check] [--with-kinfo] [--dry-run]
set -euo pipefail

ARCINT_BIN="${ARCINT_BIN:-arcint}"
MODEL=""
DFLASH=""
PROMPT="Write a concise technical explanation of sliding-window attention and KV cache reuse."
MAX_TOKENS=128
PORT=18920
OUT="b70-dflash2-sweep-$(date +%Y%m%d-%H%M%S)"
WITH_TOPK_CHECK=0
WITH_KINFO=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arcint)          ARCINT_BIN="$2"; shift 2 ;;
        --model)           MODEL="$2"; shift 2 ;;
        --dflash)          DFLASH="$2"; shift 2 ;;
        --prompt)          PROMPT="$2"; shift 2 ;;
        --max-tokens)      MAX_TOKENS="$2"; shift 2 ;;
        --port)            PORT="$2"; shift 2 ;;
        --out)             OUT="$2"; shift 2 ;;
        --with-topk-check) WITH_TOPK_CHECK=1; shift ;;
        --with-kinfo)      WITH_KINFO=1; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --)                shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$MODEL" || -z "$DFLASH" ]]; then
    echo "error: --model and --dflash are required" >&2
    exit 2
fi
if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -x "$(command -v "$ARCINT_BIN" || true)" ]] || { echo "error: arcint not executable: $ARCINT_BIN" >&2; exit 2; }
    [[ -f "$MODEL" ]] || { echo "error: model not found: $MODEL" >&2; exit 2; }
    [[ -f "$DFLASH" ]] || { echo "error: dflash model not found: $DFLASH" >&2; exit 2; }
    mkdir -p "$OUT"
    printf 'date=%s\narcint=%s\nmodel=%s\ndflash=%s\nmax_tokens=%s\ntopk_check=%s\nkinfo=%s\n' \
        "$(date -Iseconds)" "$ARCINT_BIN" "$MODEL" "$DFLASH" "$MAX_TOKENS" "$WITH_TOPK_CHECK" "$WITH_KINFO" > "$OUT/meta.txt"
fi

ARMS=(
    "00-base|ARCINT_DFLASH_DEFER_INJECT=0 ARCINT_DFLASH_OWN_ARENAS=0"
    "01-defer_inject|ARCINT_DFLASH_DEFER_INJECT=1 ARCINT_DFLASH_OWN_ARENAS=0"
    "02-own_arenas|ARCINT_DFLASH_DEFER_INJECT=0 ARCINT_DFLASH_OWN_ARENAS=1"
    "03-defer_and_arenas|ARCINT_DFLASH_DEFER_INJECT=1 ARCINT_DFLASH_OWN_ARENAS=1"
    "04-base|ARCINT_DFLASH_DEFER_INJECT=0 ARCINT_DFLASH_OWN_ARENAS=0"
)

run_arm() {
    local name="$1"
    local env_str="$2"
    local -a envs=(LLAMA_DECODE_TIMING=1)
    read -r -a _e <<< "$env_str"
    envs+=("${_e[@]}")
    if [[ "$WITH_TOPK_CHECK" -eq 1 ]]; then envs+=("ARCINT_SPEC_TOPK_CHECK=1"); fi
    if [[ "$WITH_KINFO" -eq 1 ]]; then envs+=("GGML_OPENCL_KINFO=1"); fi

    local log="$OUT/${name}.log"
    local out_json="$OUT/${name}.json"
    local -a srv_cmd=("$ARCINT_BIN" --gguf "$MODEL" --llama-dflash-gguf "$DFLASH" --port "$PORT" "${EXTRA_ARGS[@]}")

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] env %s %s > %s 2>&1  (2 consecutive greedy requests, max_tokens=%s)\n' \
            "${envs[*]}" "${srv_cmd[*]}" "$log" "$MAX_TOKENS"
        return 0
    fi

    echo "=== $name ==="
    env "${envs[@]}" "${srv_cmd[@]}" > "$log" 2>&1 &
    local pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' RETURN

    for _ in $(seq 1 90); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done

    local body
    body=$(python3 - "$PROMPT" "$MAX_TOKENS" <<'PY'
import json, sys
print(json.dumps({
    "temperature": 0,
    "max_tokens": int(sys.argv[2]),
    "messages": [{"role": "user", "content": sys.argv[1]}],
}))
PY
)
    # Two consecutive requests catch request-2 card faults (0585 regression guard).
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" > "$OUT/${name}.req1.json"
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" > "$out_json"

    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - RETURN

    # Quick summary of reused/built and parity md5
    grep -E "reused|built|dflash|TOPK_CHECK|KINFO" "$log" | tail -n 10 || true
}

for entry in "${ARMS[@]}"; do
    IFS='|' read -r name env_str <<< "$entry"
    run_arm "$name" "$env_str"
done

if [[ "$DRY_RUN" -eq 0 ]]; then
    echo "logs written to: $OUT"
    echo "compare outputs with: tools/compare_b70_sweeps.py $OUT"
fi
