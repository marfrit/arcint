#!/usr/bin/env bash
# CPU reproducer & validation gate for contrib/llama.cpp/drafts/0119-fix-paged-slot-collision.draft.patch
#
# Purpose:
#   Keep src/config.cpp's --lane-ctx refusal in place until ALL applicable gates
#   pass on a pinned llama.cpp (74e7f44) CPU build:
#     1. Patch apply check (git apply --check)
#     2. FLASH_ATTN_EXT CPU backend op test (non-paged src[5] / col0 > 0)
#     3. Unified-KV embedding cosine gate (docs/embedding-service.md:23-26:
#        -np 1 --no-kv-unified vs -np 2 --kv-unified must match >= 0.999;
#        pre-fix unified KV produced cos ~0.0787!)
#     4. Optional arcint --device CPU named-lanes smoke check (two distinct
#        prompts must not produce identical garbage outputs)
#
# Usage:
#   tests/test_unified_kv_0119.sh [options]
#     --llama-src DIR      Patched llama.cpp tree at pin 74e7f44 (for apply check)
#     --llama-build DIR    Build dir containing bin/test-backend-ops and/or bin/llama-embedding
#     --embd-model GGUF    Embedding model GGUF (e.g. Qwen3-Embedding-0.6B-Q8_0.gguf)
#     --arcint BIN         Built arcint binary (optional, for named-lanes sanity)
#     --model GGUF         Chat/LM model GGUF (optional, paired with --arcint)
#     --min-cos FLOAT      Cosine similarity pass threshold (default: 0.999)
#     --out DIR            Output directory for logs and JSON vectors
#     --dry-run            Print commands without executing them
#     -h, --help           Show this help
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_0119="$REPO_ROOT/contrib/llama.cpp/drafts/0119-fix-paged-slot-collision.draft.patch"

LLAMA_SRC=""
LLAMA_BUILD=""
EMBD_MODEL=""
ARCINT_BIN=""
MODEL=""
MIN_COS="0.999"
OUT="unified-kv-0119-$(date +%Y%m%d-%H%M%S)"
DRY_RUN=0

usage() {
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-src)   LLAMA_SRC="$2"; shift 2 ;;
        --llama-build) LLAMA_BUILD="$2"; shift 2 ;;
        --embd-model)  EMBD_MODEL="$2"; shift 2 ;;
        --arcint)      ARCINT_BIN="$2"; shift 2 ;;
        --model)       MODEL="$2"; shift 2 ;;
        --min-cos)     MIN_COS="$2"; shift 2 ;;
        --out)         OUT="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ ! -f "$PATCH_0119" ]]; then
    echo "error: missing draft patch: $PATCH_0119" >&2
    exit 1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$OUT"
fi

echo "== 0119 unified-KV CPU reproducer =="
echo "patch:   $PATCH_0119"
echo "min_cos: $MIN_COS"
echo "out:     $OUT"

RAN_ANY=0
FAILED=0

# Gate 1: Patch apply check
if [[ -n "$LLAMA_SRC" ]]; then
    RAN_ANY=1
    echo "--- Gate 1: git apply --check on $LLAMA_SRC ---"
    if ! run_cmd git -C "$LLAMA_SRC" apply --check "$PATCH_0119"; then
        echo "FAIL: Gate 1 (patch does not apply cleanly to $LLAMA_SRC)" >&2
        FAILED=1
    else
        echo "PASS: Gate 1"
    fi
else
    echo "SKIP: Gate 1 (--llama-src not provided)"
fi

# Gate 2: CPU FLASH_ATTN_EXT op test (exercises non-paged src[5] / col0 > 0)
if [[ -n "$LLAMA_BUILD" ]]; then
    TBO="$LLAMA_BUILD/bin/test-backend-ops"
    if [[ "$DRY_RUN" -eq 1 || -x "$TBO" ]]; then
        RAN_ANY=1
        echo "--- Gate 2: test-backend-ops -b CPU -o FLASH_ATTN_EXT ---"
        if ! run_cmd "$TBO" -b CPU -o FLASH_ATTN_EXT; then
            echo "FAIL: Gate 2 (CPU FLASH_ATTN_EXT failed)" >&2
            FAILED=1
        else
            echo "PASS: Gate 2"
        fi
    else
        echo "SKIP: Gate 2 ($TBO not found or not executable)"
    fi
else
    echo "SKIP: Gate 2 (--llama-build not provided)"
fi

# Gate 3: Unified-KV embedding cosine gate (docs/embedding-service.md:23-26)
if [[ -n "$LLAMA_BUILD" && -n "$EMBD_MODEL" ]]; then
    EMB_BIN="$LLAMA_BUILD/bin/llama-embedding"
    if [[ "$DRY_RUN" -eq 1 || ( -x "$EMB_BIN" && -f "$EMBD_MODEL" ) ]]; then
        RAN_ANY=1
        echo "--- Gate 3: Unified-KV embedding cosine check (min_cos >= $MIN_COS) ---"
        REF_JSON="$OUT/embd_ref_single.json"
        UNI_JSON="$OUT/embd_unified.json"
        PROMPTS="The capital of France is Paris."$'\n'"Explain sliding window attention in two sentences."$'\n'"42"
        if [[ "$DRY_RUN" -eq 1 ]]; then
            echo "[dry-run] $EMB_BIN -m $EMBD_MODEL --pooling last --embd-normalize 2 -np 1 --no-kv-unified --embd-output-format json ... > $REF_JSON"
            echo "[dry-run] $EMB_BIN -m $EMBD_MODEL --pooling last --embd-normalize 2 -np 2 --kv-unified --embd-output-format json ... > $UNI_JSON"
            echo "[dry-run] python3 <cosine_compare> $REF_JSON $UNI_JSON $MIN_COS"
        else
            PROMPTS_FILE="$OUT/embd_prompts.txt"
            printf '%s\n' "$PROMPTS" > "$PROMPTS_FILE"
            "$EMB_BIN" -m "$EMBD_MODEL" -ngl 0 --pooling last --embd-normalize 2 \
                -np 1 --no-kv-unified --embd-output-format json \
                --embd-separator $'\n' -f "$PROMPTS_FILE" > "$REF_JSON"
            "$EMB_BIN" -m "$EMBD_MODEL" -ngl 0 --pooling last --embd-normalize 2 \
                -np 2 --kv-unified --embd-output-format json \
                --embd-separator $'\n' -f "$PROMPTS_FILE" > "$UNI_JSON"
            if ! python3 - "$REF_JSON" "$UNI_JSON" "$MIN_COS" <<'PY'
import json, math, sys

ref_path, uni_path, min_cos_s = sys.argv[1], sys.argv[2], sys.argv[3]
min_cos = float(min_cos_s)

def load_vecs(path):
    raw = json.load(open(path))
    data = raw.get("data", raw)
    return [row["embedding"] for row in data]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0

ref = load_vecs(ref_path)
uni = load_vecs(uni_path)
if len(ref) != len(uni) or not ref:
    print(f"FAIL: row count mismatch ref={len(ref)} uni={len(uni)}", file=sys.stderr)
    sys.exit(1)

scores = [cosine(a, b) for a, b in zip(ref, uni)]
print(f"rows={len(scores)} min={min(scores):.8f} mean={sum(scores)/len(scores):.8f} max={max(scores):.8f} gate={min_cos}")
if min(scores) < min_cos:
    sys.exit(1)
PY
            then
                echo "FAIL: Gate 3 (unified-KV embedding cosine below $MIN_COS)" >&2
                FAILED=1
            else
                echo "PASS: Gate 3"
            fi
        fi
    else
        echo "SKIP: Gate 3 (missing $EMB_BIN or $EMBD_MODEL)"
    fi
else
    echo "SKIP: Gate 3 (--llama-build and --embd-model both required)"
fi

# Gate 4: Optional arcint CPU named-lanes smoke check
if [[ -n "$ARCINT_BIN" && -n "$MODEL" ]]; then
    RAN_ANY=1
    echo "--- Gate 4: arcint --device CPU named-lanes sanity ---"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[dry-run] start $ARCINT_BIN --gguf $MODEL --device CPU --served-model-name A,B --lane-ctx 512,512 and compare two distinct prompts"
    else
        echo "NOTE: Gate 4 expects a build where the --lane-ctx refusal is temporarily lifted under test."
        if [[ ! -x "$ARCINT_BIN" || ! -f "$MODEL" ]]; then
            echo "FAIL: Gate 4 (missing $ARCINT_BIN or $MODEL)" >&2
            FAILED=1
        else
            PORT=18919
            LOG="$OUT/arcint_lane_cpu.log"
            "$ARCINT_BIN" --gguf "$MODEL" --device CPU --port "$PORT" \
                --served-model-name lane_a,lane_b --lane-ctx 512,512 > "$LOG" 2>&1 &
            PID=$!
            trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT
            for _ in $(seq 1 60); do
                if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
                    break
                fi
                sleep 1
            done
            R1=$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
                -H 'Content-Type: application/json' \
                -d '{"model":"lane_a","temperature":0,"max_tokens":16,"messages":[{"role":"user","content":"Reply with the single word: banana"}]}')
            R2=$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
                -H 'Content-Type: application/json' \
                -d '{"model":"lane_b","temperature":0,"max_tokens":16,"messages":[{"role":"user","content":"Reply with the single word: bicycle"}]}')
            printf '%s\n' "$R1" > "$OUT/lane_a.json"
            printf '%s\n' "$R2" > "$OUT/lane_b.json"
            if ! python3 - "$OUT/lane_a.json" "$OUT/lane_b.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))["choices"][0]["message"]["content"].strip()
b = json.load(open(sys.argv[2]))["choices"][0]["message"]["content"].strip()
print(f"lane_a={a!r} lane_b={b!r}")
if not a or not b or a == b:
    sys.exit(1)
PY
            then
                echo "FAIL: Gate 4 (named lanes produced empty or identical outputs)" >&2
                FAILED=1
            else
                echo "PASS: Gate 4"
            fi
            kill "$PID" 2>/dev/null || true
            wait "$PID" 2>/dev/null || true
            trap - EXIT
        fi
    fi
else
    echo "SKIP: Gate 4 (--arcint and --model both required)"
fi

if [[ "$RAN_ANY" -eq 0 ]]; then
    echo "WARNING: no gates ran (pass --llama-src, --llama-build, --embd-model, and/or --arcint --model)." >&2
    exit 0
fi

if [[ "$FAILED" -ne 0 ]]; then
    echo "RESULT: FAIL (keep src/config.cpp --lane-ctx refusal in place)" >&2
    exit 1
fi

echo "RESULT: PASS (ready to review lifting --lane-ctx refusal after multi-lane DSpark test)"
