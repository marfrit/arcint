#!/usr/bin/env bash
# tools/b70_sycl_dflash2_conv_sweep.sh — 0780 SYCL DFlash2 conv A/B for the B70
# card window (TQ #550, child of #519).
#
# What this proves, per the mneme 1113185 MANDATORY RULE (regime-matched,
# fires > 0, binary settlement):
#   1. Parity (bit-exactness at the answer): every T=0 pair base-vs-conv must
#      produce byte-identical text — the SYCL kernel against the CPU reference
#      end to end (the same 8/8 exactness 0613 showed on OpenCL/B60).
#   2. First-fire exactness: the exactness leg runs with
#      ARCINT_DFLASH_WALK_CHECK=1 + ARCINT_DFLASH_FEAT_DEV_CHECK=1 and must log
#      zero mismatch lines.
#   3. fires > 0: the fires leg traces 4+ graph steps with
#      GGML_SYCL_FUSIONATOR_TRACE and counts `sycl_dflash2_conv` kernel records
#      (the stamp 0780's compute_one sets). fires == 0 invalidates the whole
#      sweep — never read it as "no speedup".
#   4. Regime-matched tg: {off,on} x K={3,5,7} x T={0,0.7} x {short,30k?},
#      laminar drafter config (FEAT_DEV=1, WALK=1, VERIFY_WALK_DEV=1 [default
#      on], SPEC_TOPK=1), one discarded warm-up request per leg (the first
#      draft run in a process pays +199% propose — card_mtp_curve's finding).
#   5. Drafter-model comparison: --dflash (w8a8-lumnus-q8a) vs --dflash-ref
#      (ref-q4km), both with the conv on/off pair.
#
# Card-window SOP (docs/sop-card-window.md): this script NEVER touches the
# live :8092 unit — it starts its own server on --port (default 18920), one
# fresh process per leg, and kills it after the leg. The operator coordinates
# the window (stopping/parking the live unit is the operator's call, sampler
# before every leg per SOP).
#
# Usage:
#   tools/b70_sycl_dflash2_conv_sweep.sh --arcint /path/to/arcint \
#       --model /path/to/qwen4-35b-a3b.gguf \
#       --dflash /flash-model/df3-gguf/dflash2-w8a8-lumnus-q8a.gguf \
#       [--dflash-ref /flash-model/df3-gguf/dflash2-ref-q4km.gguf] \
#       [--port 18920] [--out DIR] [--max-tokens 128] [--trace-steps 8] \
#       [--long-prompt FILE] [--legs base-k3-t0,conv-k3-t0,...] [--dry-run] \
#       [-- extra server args]
#
# Outputs in --out: <arm>.log (server log), <arm>.req1.json (warm-up, discarded),
# <arm>.req2.json (measured), summary.txt (one tab-separated line per leg),
# trace-fires.jsonl (fires leg). Aggregate with: tools/compare_b70_sweeps.py <out>
# (arms whose name contains "base" become the delta baseline).
set -euo pipefail

ARCINT_BIN="${ARCINT_BIN:-arcint}"
MODEL=""
DFLASH=""
DFLASH_REF=""
PORT=18920
OUT=""
MAX_TOKENS=128
TRACE_STEPS=8
LONG_PROMPT=""
LEGS=""
DRY_RUN=0
EXTRA_ARGS=()

usage() { sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arcint)       ARCINT_BIN="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --dflash)       DFLASH="$2"; shift 2 ;;
        --dflash-ref)   DFLASH_REF="$2"; shift 2 ;;
        --port)         PORT="$2"; shift 2 ;;
        --out)          OUT="$2"; shift 2 ;;
        --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
        --trace-steps)  TRACE_STEPS="$2"; shift 2 ;;
        --long-prompt)  LONG_PROMPT="$2"; shift 2 ;;
        --legs)         LEGS="$2"; shift 2 ;;
        --dry-run)      DRY_RUN=1; shift ;;
        --)             shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$MODEL" && -n "$DFLASH" ]] || { echo "error: --model and --dflash are required" >&2; exit 2; }
if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -x "$(command -v "$ARCINT_BIN" || true)" ]] || { echo "error: arcint not executable: $ARCINT_BIN" >&2; exit 2; }
    [[ -f "$MODEL"  ]] || { echo "error: model not found: $MODEL" >&2; exit 2; }
    [[ -f "$DFLASH" ]] || { echo "error: dflash model not found: $DFLASH" >&2; exit 2; }
    [[ -z "$DFLASH_REF" || -f "$DFLASH_REF" ]] || { echo "error: dflash-ref not found: $DFLASH_REF" >&2; exit 2; }
    [[ -z "$LONG_PROMPT" || -f "$LONG_PROMPT" ]] || { echo "error: long prompt not found: $LONG_PROMPT" >&2; exit 2; }
    OUT="${OUT:-b70-sycl-dflash2-conv-sweep-$(date +%Y%m%d-%H%M%S)}"
    mkdir -p "$OUT"
    {
        printf 'date=%s\narcint=%s\narcint_sha=%s\nmodel=%s\ndflash=%s\ndflash_ref=%s\n' \
            "$(date -Iseconds)" "$ARCINT_BIN" "$(sha256sum "$ARCINT_BIN" | cut -d' ' -f1)" "$MODEL" "$DFLASH" "${DFLASH_REF:--}"
        printf 'max_tokens=%s\ntrace_steps=%s\nlong_prompt=%s\n' \
            "$MAX_TOKENS" "$TRACE_STEPS" "${LONG_PROMPT:--}"
        printf 'laminar_env=LLAMA_DECODE_TIMING=1 ARCINT_DFLASH_FEAT_DEV=1 ARCINT_DFLASH_WALK=1 ARCINT_VERIFY_WALK_DEV=1 ARCINT_SPEC_TOPK=1\n'
    } > "$OUT/meta.txt"
    # Short prompt (same text as b70_dflash2_sweep.sh) and the optional 30k prompt.
    printf 'Write a concise technical explanation of sliding-window attention and KV cache reuse.' > "$OUT/prompt-short.txt"
    [[ -n "$LONG_PROMPT" ]] && cp "$LONG_PROMPT" "$OUT/prompt-long.txt"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    OUT="${OUT:-b70-sycl-dflash2-conv-sweep-DRYRUN}"
fi

# Laminar production drafter config (the regime the conv fires in). VERIFY_WALK_DEV
# defaults on in the backend (backend_llama.cpp:584); set it explicitly anyway so
# the leg env is self-documenting.
LAMINAR_ENV=(LLAMA_DECODE_TIMING=1 ARCINT_DFLASH_FEAT_DEV=1 ARCINT_DFLASH_WALK=1
             ARCINT_VERIFY_WALK_DEV=1 ARCINT_SPEC_TOPK=1)

want_leg() { [[ -z "$LEGS" ]] || [[ ",$LEGS," == *",$1,"* ]]; }

# run_arm <name> <conv 0|1> <K> <temp> <prompt short|long> <drafter gguf> <extra env string>
run_arm() {
    local name="$1" conv="$2" K="$3" temp="$4" pkind="$5" dflash="$6" extra_env="$7"
    if ! want_leg "$name"; then return 0; fi
    if [[ "$pkind" == "long" && -z "$LONG_PROMPT" ]]; then
        echo "=== $name SKIPPED (no --long-prompt given; the 30k leg needs one)"
        if [[ "$DRY_RUN" -eq 0 ]]; then
            printf '%s\tSKIPPED-no-long-prompt\n' "$name" >> "$OUT/summary.txt"
        fi
        return 0
    fi

    local -a envs=("${LAMINAR_ENV[@]}" "GGML_SYCL_DFLASH2_CONV=$conv")
    [[ -n "$extra_env" ]] && { local -a ee; read -r -a ee <<< "$extra_env"; envs+=("${ee[@]}"); }
    local -a srv_cmd=("$ARCINT_BIN" --gguf "$MODEL" --llama-dflash-gguf "$dflash"
                      --llama-dflash "$K" --port "$PORT" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}")

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] %s\n  env  %s\n  cmd  %s\n' "$name" "${envs[*]}" "${srv_cmd[*]}"
        return 0
    fi

    echo "=== $name (conv=$conv K=$K temp=$temp prompt=$pkind) ==="
    local log="$OUT/${name}.log"
    env "${envs[@]}" "${srv_cmd[@]}" > "$log" 2>&1 &
    local pid=$!
    trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' RETURN

    local up=0
    for _ in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        sleep 1
    done
    if [[ "$up" -ne 1 ]]; then
        echo "  SERVER FAILED TO COME UP — see $log" | tee -a "$OUT/summary.txt"
        kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; trap - RETURN
        return 1
    fi

    local body
    body=$(python3 - "$OUT/prompt-$pkind.txt" "$temp" "$MAX_TOKENS" <<'PY'
import json, sys
prompt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
print(json.dumps({
    "temperature": float(sys.argv[2]),
    "max_tokens": int(sys.argv[3]),
    "messages": [{"role": "user", "content": prompt}],
}))
PY
)
    # Two consecutive requests: req1 is the warm-up (discarded — the first draft
    # run in a process pays +199% propose), req2 is the measured one. Two also
    # catches request-2 card faults (the 0585 regression guard).
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" > "$OUT/${name}.req1.json"
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" > "$OUT/${name}.req2.json"

    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - RETURN

    # The measured decode line (last one; format: "decode N tok in S.SS s (T.T t/s)<suffix>")
    local dline tps md5
    dline=$(grep -E "tok in .* s \( *[0-9.]+ t/s\)" "$log" | tail -n 1 || true)
    tps=$(printf '%s' "$dline" | grep -oE "\(*[0-9.]+ t/s" | grep -oE "[0-9.]+" | tail -n 1 || echo "-")
    md5=$(python3 - "$OUT/${name}.req2.json" <<'PY'
import json, sys, hashlib
try:
    d = json.load(open(sys.argv[1], encoding="utf-8", errors="replace"))
    t = d["choices"][0]["message"].get("content") or ""
except Exception:
    t = "<unreadable>"
print(hashlib.sha256(t.encode()).hexdigest()[:16])
PY
)
    printf '%s\tconv=%s\tK=%s\ttemp=%s\t%s\tmd5=%s\t%s\n' \
        "$name" "$conv" "$K" "$temp" "tps=${tps}" "$md5" "$dline" >> "$OUT/summary.txt"

    # Named downgrade check: the conv-on arms must never refuse the op.
    if [[ "$conv" == "1" ]]; then
        local dg
        dg=$(grep -c "op=DFLASH2_CONV path=cpu" "$log" || true)
        printf '%s\tdowngrades=%s (must be 0)\n' "$name" "$dg" >> "$OUT/summary.txt"
        [[ "$dg" -eq 0 ]] || echo "  DOWNGRADE SEEN — the SYCL backend refused the op; see $log"
    fi
    # Fires count for the trace leg.
    if [[ -n "$extra_env" && "$extra_env" == *FUSIONATOR_TRACE* ]]; then
        local trace="$OUT/trace-fires.jsonl" fires
        fires=$(grep -o "sycl_dflash2_conv" "$trace" 2>/dev/null | wc -l || true)
        printf '%s\tfires=%s (must be > 0; if 0, raise --trace-steps or check the drafter graphs are traced)\n' \
            "$name" "$fires" >> "$OUT/summary.txt"
    fi
    # Mismatch check for the exactness leg.
    if [[ "$extra_env" == *"_CHECK=1"* ]]; then
        local mm
        mm=$(grep -cE "MISMATCH|mismatches: [1-9]|differing: [1-9]|[1-9][0-9]* (mismatches|differing)" "$log" || true)
        printf '%s\tcheck_mismatches=%s (must be 0)\n' "$name" "$mm" >> "$OUT/summary.txt"
    fi
    echo "  done: tps=$tps md5=$md5 (log: $log)"
}

# ---- the leg table -----------------------------------------------------------
# name | conv | K | temp | prompt | drafter | extra env
run_arm base-k3-t0        0 3 0   short "$DFLASH" ""
run_arm conv-k3-t0        1 3 0   short "$DFLASH" ""
run_arm base-k5-t0        0 5 0   short "$DFLASH" ""
run_arm conv-k5-t0        1 5 0   short "$DFLASH" ""
run_arm base-k7-t0        0 7 0   short "$DFLASH" ""
run_arm conv-k7-t0        1 7 0   short "$DFLASH" ""
run_arm base-k3-t07       0 3 0.7 short "$DFLASH" ""
run_arm conv-k3-t07       1 3 0.7 short "$DFLASH" ""
run_arm base-k3-t0-30k    0 3 0   long  "$DFLASH" ""
run_arm conv-k3-t0-30k    1 3 0   long  "$DFLASH" ""
run_arm exactness-walkcheck 1 3 0 short "$DFLASH" "ARCINT_DFLASH_WALK_CHECK=1 ARCINT_DFLASH_FEAT_DEV_CHECK=1"
run_arm fires-trace       1 3 0   short "$DFLASH" "GGML_SYCL_FUSIONATOR_TRACE=$OUT/trace-fires.jsonl GGML_SYCL_FUSIONATOR_STEPS=$TRACE_STEPS"
if [[ -n "$DFLASH_REF" ]]; then
    run_arm ref-base-k3-t0 0 3 0 short "$DFLASH_REF" ""
    run_arm ref-conv-k3-t0 1 3 0 short "$DFLASH_REF" ""
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    exit 0
fi

# ---- gates --------------------------------------------------------------------
echo
echo "=== GATES ==="
fail=0
parity_pair() { # name-a name-b
    local a="$OUT/$1.req2.json" b="$OUT/$2.req2.json"
    [[ -f "$a" && -f "$b" ]] || { echo "PARITY $1 vs $2: SKIPPED (missing leg)"; return 0; }
    local ma mb
    ma=$(awk -F'\t' -v n="$1" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^md5=/) {sub(/^md5=/,"",$i); print $i}}' "$OUT/summary.txt")
    mb=$(awk -F'\t' -v n="$2" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^md5=/) {sub(/^md5=/,"",$i); print $i}}' "$OUT/summary.txt")
    if [[ -n "$ma" && "$ma" == "$mb" ]]; then
        echo "PARITY $1 vs $2: PASS (md5 $ma)"
    else
        echo "PARITY $1 vs $2: FAIL ($ma vs $mb) — the conv arm is NOT bit-exact end to end"
        fail=1
    fi
}
parity_pair base-k3-t0 conv-k3-t0
parity_pair base-k5-t0 conv-k5-t0
parity_pair base-k7-t0 conv-k7-t0
[[ -n "$DFLASH_REF" ]] && parity_pair ref-base-k3-t0 ref-conv-k3-t0

if grep -q "^exactness-walkcheck" "$OUT/summary.txt" 2>/dev/null; then
    mm=$(awk -F'\t' '/^exactness-walkcheck/ {for(i=1;i<=NF;i++) if ($i ~ /^check_mismatches=/) {sub(/^check_mismatches=/,"",$i); print $i}}' "$OUT/summary.txt")
    [[ "$mm" == "0" ]] && echo "EXACTNESS (walk+feat check): PASS" || { echo "EXACTNESS: FAIL (mismatches=$mm)"; fail=1; }
fi
if grep -q "^fires-trace" "$OUT/summary.txt" 2>/dev/null; then
    fr=$(awk -F'\t' '/^fires-trace/ {for(i=1;i<=NF;i++) if ($i ~ /^fires=/) {sub(/^fires=/,"",$i); print $i}}' "$OUT/summary.txt" | awk '{print $1}')
    [[ -n "$fr" && "$fr" -gt 0 ]] && echo "FIRES: PASS ($fr sycl_dflash2_conv records)" || { echo "FIRES: FAIL ($fr) — fires==0 invalidates the A/B; raise --trace-steps"; fail=1; }
fi
if grep -q "downgrades=[1-9]" "$OUT/summary.txt" 2>/dev/null; then
    echo "DOWNGRADES: FAIL (a conv-on arm refused the op)"; fail=1
else
    echo "DOWNGRADES: PASS (no op=DFLASH2_CONV path=cpu in any conv-on leg)"
fi

echo
echo "summary: $OUT/summary.txt"
echo "aggregate: tools/compare_b70_sweeps.py $OUT"
echo "settlement (mandatory): promote GGML_SYCL_DFLASH2_CONV to default-ON or delete — no default-off parking."
[[ "$fail" -eq 0 ]] || exit 1