#!/usr/bin/env bash
# Validation gate for Dory --llama-dory-kv last_loop + --llama-swa-window.
#
# Grounded in contrib/llama.cpp/drafts/dory-self-spec-and-swa.md and patch 0108:
#   `cache_layer` maps recurrent virtual layers to physical slot `p` with
#   `LLAMA_SWA_TYPE_STANDARD`. Before lifting the refusal in src/config.cpp /
#   src/core/dory.cpp, verify on a prompt longer than 2 * n_swa:
#     1. Short prompt (<= n_swa): greedy output matches non-SWA last_loop exactly.
#     2. Long prompt (> 2 * n_swa): completes cleanly past SWA wraparound and
#        matches non-SWA last_loop (or report exact divergence offset).
#     3. KV VRAM shrinkage is visible in load logs compared to non-SWA last_loop.
#
# Usage:
#   tests/test_dory_swa_last_loop.sh --arcint BIN --model GGUF \
#       [--swa 1024] [--n-ctx 4096] [--port 18921] [--out DIR] [--dry-run]
set -euo pipefail

ARCINT_BIN="${ARCINT_BIN:-arcint}"
MODEL=""
SWA=1024
N_CTX=4096
PORT=18921
OUT="dory-swa-last-loop-$(date +%Y%m%d-%H%M%S)"
DRY_RUN=0

usage() {
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arcint)  ARCINT_BIN="$2"; shift 2 ;;
        --model)   MODEL="$2"; shift 2 ;;
        --swa)     SWA="$2"; shift 2 ;;
        --n-ctx)   N_CTX="$2"; shift 2 ;;
        --port)    PORT="$2"; shift 2 ;;
        --out)     OUT="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *)         echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$MODEL" ]]; then
    echo "error: --model is required" >&2
    exit 2
fi
if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -x "$(command -v "$ARCINT_BIN" || true)" ]] || { echo "error: arcint not executable: $ARCINT_BIN" >&2; exit 2; }
    [[ -f "$MODEL" ]] || { echo "error: model not found: $MODEL" >&2; exit 2; }
    mkdir -p "$OUT"
fi

LONG_WORDS=$(( SWA * 2 + 256 ))

run_variant() {
    local tag="$1"
    shift
    local -a cmd=("$ARCINT_BIN" --gguf "$MODEL" --llama-dory-kv last_loop --n-ctx "$N_CTX" --port "$PORT" "$@")
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] %s > %s 2>&1  (short prompt + %d-word wraparound prompt)\n' "${cmd[*]}" "$OUT/${tag}.log" "$LONG_WORDS"
        return 0
    fi

    echo "=== $tag ==="
    "${cmd[@]}" > "$OUT/${tag}.log" 2>&1 &
    local pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' RETURN

    for _ in $(seq 1 90); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done

    local short_body long_body
    short_body='{"temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"Summarize sliding-window attention in one sentence."}]}'
    long_body=$(python3 - "$LONG_WORDS" <<'PY'
import json, sys
n = int(sys.argv[1])
prefix = " ".join(f"tok{i % 97}" for i in range(n))
msg = f"{prefix}\n\nQuestion: What is the capital of France? Answer in one word."
print(json.dumps({"temperature": 0, "max_tokens": 16, "messages": [{"role": "user", "content": msg}]}))
PY
)
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$short_body" > "$OUT/${tag}.short.json"
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$long_body" > "$OUT/${tag}.long.json"

    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - RETURN
}

echo "== Dory last_loop + --llama-swa-window wraparound gate (swa=$SWA, n_ctx=$N_CTX, long_words=$LONG_WORDS) =="
run_variant "no_swa"
run_variant "with_swa" --llama-swa-window "$SWA"

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] compare no_swa.{short,long}.json vs with_swa.{short,long}.json"
    echo "RESULT: DRY-RUN OK"
    exit 0
fi

python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
bad = 0
for kind in ("short", "long"):
    a = json.load(open(os.path.join(out, f"no_swa.{kind}.json")))["choices"][0]["message"]["content"]
    b = json.load(open(os.path.join(out, f"with_swa.{kind}.json")))["choices"][0]["message"]["content"]
    match = (a == b)
    print(f"{kind}: exact_match={match}")
    if not match:
        print(f"  no_swa  : {a!r}")
        print(f"  with_swa: {b!r}")
        bad = 1
sys.exit(bad)
PY
echo "RESULT: PASS (short + >2*n_swa wraparound match; safe to review lifting refusal)"
