#!/usr/bin/env bash
# tools/b60_sycl_inkling_drafter_sweep.sh — TQ #557: Inkling-2-Mini DSpark drafter verification for the B60
# card window (Inkling 2 DSpark vs no drafter, fires > 0, T=0 parity, laminar flags).
#
# What this proves, per the mneme 1113185 MANDATORY RULE (regime-matched,
# fires > 0, binary settlement — and per AGENTS.md's Speculative Decoding SOP,
# the DFlash2 -> MTP/native-drafter fallback chain):
#   1. The model's only native drafter is Inkling 2's DSpark (inkling2-dspark-w1f32.gguf,
#      converted by tools/inkling2_dspark_to_gguf.py): Inkling-2-Mini carries no MTP
#      tensors (the 704-tensor scan of Inkling-2-Mini-IQ4_NL.gguf found none) and the
#      movetosycl §27.4 settle table records that the served Inkling-2 config has no
#      DFlash2 lane. This sweep verifies DSpark end to end.
#      A DFlash2 drafter for Inkling-2-Mini (Inkling-2-Mini-DFlash2-BF16.gguf) exists as
#      a community artifact; pass --dflash2 (the Q4_K_M serving-ready cast of it, see
#      the offline recipe below) to verify it end to end on top of the DSpark legs.
#      A DFlash2 arm is the AGENTS.md Speculative Decoding SOP's step-1 evidence when
#      one is available; DSpark is the step-2 fallback and is the default leg set.
#   2. T=0 parity (byte-exactness at the answer): every DSpark leg's greedy leg
#      (T=0, K={2,3,4} x shortlist={256,512} x {short,30k}) must produce
#      byte-identical reasoning_content + content to the plain (no-drafter) leg
#      on the same prompt — the device walk and the drafts against the plain
#      greedy path end to end.
#   3. fires > 0: every DSpark leg's log must carry the lever's fires line —
#      ARCINT_VERIFY_WALK_DEV=1 (greedy T=0, the device verify walk: "verify walk
#      on the device: N rounds answered on the card") or ARCINT_SPEC_TOPK=1
#      (T=0.7, the device top-k: "verify top-k: N rounds served by the device's
#      k pairs") — with N > 0. fires == 0 invalidates the leg; never read it as
#      "no speedup".
#   4. Exactness: the exactness leg runs with ARCINT_VERIFY_WALK_DEV_CHECK=1
#      and must log 0 differences in the CHECK arm.
#   5. 0 downgrades: every leg's log must carry no "path=cpu" / DOWNGRADE line.
#   6. Regime-matched tg: plain vs DSpark K={2,3,4} x shortlist={256,512}
#      x T={0,0.7} x {short,30k?}, one discarded warm-up request per leg (the
#      first draft run in a process pays +199% propose — card_mtp_curve's
#      finding). The 30k legs need --long-prompt; they SKIPPED otherwise.
#
# Card-window SOP (docs/sop-card-window.md): this script NEVER touches the
# live :8079 or :8092 units — it refuses those ports, starts its own server on
# --port (default 19020), verifies $PORT is free before each leg, and kills
# the child cleanly via an EXIT/INT/TERM trap.
#
# Usage:
#   tools/b60_sycl_inkling_drafter_sweep.sh --arcint /path/to/arcint \
#       --model /path/to/Inkling-2-Mini-IQ4_NL.gguf \
#       --drafter /path/to/inkling2-dspark-w1f32.gguf \
#       [--dflash2 /path/to/Inkling-2-Mini-DFlash2-Q4_K_M.gguf] \
#       [--port 19020] [--out DIR] [--max-tokens 128] \
#       [--long-prompt FILE] [--legs plain-t0-short,dspark-k2-sl256-t0-short,...] \
#       [--dry-run] [-- extra server args]
#
# Outputs in --out: <arm>.log (server log), <arm>.req1.json (warm-up, discarded),
# <arm>.req2.json (measured), summary.txt (one tab-separated line per leg).
#
# Note: DSpark reads no ARCINT_DFLASH_* env flags — the device handoff (target
# layer inputs) is hardwired in the drafter's constructor with a loud fallback.
# ARCINT_DFLASH_FEAT_DEV / ARCINT_DFLASH_WALK / ARCINT_DFLASH_WALK_CHECK are
# DFlash2-only levers; a DFlash2 leg arms them on top of the same laminar env.
#
# DFlash2 legs (--dflash2 <gguf>, optional): the Inkling-2-Mini DFlash2 drafter
# (Inkling-2-Mini-DFlash2-BF16.gguf, converted once offline to a serving-ready
# Q4_K_M drafter with F32 norms and F32 conv bases — see the offline recipe in
# contrib/llama.cpp/patches/0787-dflash2-inkling-loader-557.patch:
# norms/conv bases forced F32 + Q4_K_M weights, ~300 MiB) verified end to end
# (T=0, K={3,5} x {short,30k} + T=0.7 legs + a CHECK-arm exactness leg).
# A DFlash2 leg arms ARCINT_DFLASH_FEAT_DEV=1 + ARCINT_DFLASH_WALK=1 (the device
# handoff + the device lattice walk; ARCINT_DFLASH_WALK_CHECK=1 for the exactness
# leg) on top of ARCINT_VERIFY_WALK_DEV (T=0, greedy) / ARCINT_SPEC_TOPK (T>0) +
# LLAMA_DECODE_TIMING. DFlash2 has no --llama-dflash-shortlist (the shortlist is a
# DSpark lever; the DFlash2 drafter takes no shortlist) — the legs carry K only.
# The exactness leg arms ARCINT_DFLASH_FEAT_DEV_CHECK=1 + ARCINT_DFLASH_WALK_CHECK=1
# and must log 0 mismatches in both CHECK arms.
#
# A DFlash2 drafter is a BF16 artifact on disk; the serving-ready Q4_K_M cast
# is produced once offline (recipe in the patch), not per leg — the sweep does
# NOT quantize anything.
set -euo pipefail

ARCINT_BIN="${ARCINT_BIN:-arcint}"
MODEL=""
DRAFTER=""
DFLASH2=""
PORT=19020
OUT=""
MAX_TOKENS=128
LONG_PROMPT=""
LEGS=""
DRY_RUN=0
EXTRA_ARGS=()

usage() { sed -n '2,75p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arcint)       ARCINT_BIN="$2"; shift 2 ;;
        --model)        MODEL="$2"; shift 2 ;;
        --drafter)      DRAFTER="$2"; shift 2 ;;
        --dflash2)      DFLASH2="$2"; shift 2 ;;
        --port)         PORT="$2"; shift 2 ;;
        --out)          OUT="$2"; shift 2 ;;
        --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
        --long-prompt)  LONG_PROMPT="$2"; shift 2 ;;
        --legs)         LEGS="$2"; shift 2 ;;
        --dry-run)      DRY_RUN=1; shift ;;
        --)             shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$MODEL" && ( -n "$DRAFTER" || -n "$DFLASH2" ) ]] || { echo "error: --model and at least one of --drafter / --dflash2 are required" >&2; exit 2; }
if [[ "$PORT" == "8092" || "$PORT" == "8079" ]]; then
    echo "error: refusing --port $PORT (reserved for live serving units)" >&2
    exit 2
fi

ACTIVE_PID=""
cleanup_server() {
    if [[ -n "${ACTIVE_PID:-}" ]]; then
        kill "$ACTIVE_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do
            kill -0 "$ACTIVE_PID" 2>/dev/null || break
            sleep 0.2
        done
        kill -9 "$ACTIVE_PID" 2>/dev/null || true
        wait "$ACTIVE_PID" 2>/dev/null || true
        ACTIVE_PID=""
    fi
}
trap cleanup_server EXIT INT TERM

if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -x "$(command -v "$ARCINT_BIN" || true)" ]] || { echo "error: arcint not executable: $ARCINT_BIN" >&2; exit 2; }
    [[ -f "$MODEL"  ]] || { echo "error: model not found: $MODEL" >&2; exit 2; }
    [[ -z "$DRAFTER" || -f "$DRAFTER" ]] || { echo "error: drafter not found: $DRAFTER" >&2; exit 2; }
    [[ -z "$DFLASH2" || -f "$DFLASH2" ]] || { echo "error: dflash2 drafter not found: $DFLASH2" >&2; exit 2; }
    [[ -z "$LONG_PROMPT" || -f "$LONG_PROMPT" ]] || { echo "error: long prompt not found: $LONG_PROMPT" >&2; exit 2; }
    OUT="${OUT:-b60-inkling-drafter-sweep-$(date +%Y%m%d-%H%M%S)}"
    mkdir -p "$OUT"
    {
        printf 'date=%s\narcint=%s\narcint_sha=%s\nmodel=%s\ndrafter=%s\ndflash2=%s\n' \
            "$(date -Iseconds)" "$ARCINT_BIN" "$(sha256sum "$ARCINT_BIN" | cut -d' ' -f1)" "$MODEL" "${DRAFTER:--}" "${DFLASH2:--}"
        printf 'max_tokens=%s\nlong_prompt=%s\n' \
            "$MAX_TOKENS" "${LONG_PROMPT:--}"
        printf 'env=LLAMA_DECODE_TIMING=1; DSpark legs arm ARCINT_VERIFY_WALK_DEV=1 (greedy) or ARCINT_SPEC_TOPK=1 (T>0); DFlash2 legs arm ARCINT_DFLASH_FEAT_DEV=1 ARCINT_DFLASH_WALK=1 (+FEAT_DEV_CHECK/WALK_CHECK on the exactness leg) and the same verify levers\n'
    } > "$OUT/meta.txt"
    printf 'Write a concise technical explanation of sliding-window attention and KV cache reuse.' > "$OUT/prompt-short.txt"
    [[ -n "$LONG_PROMPT" ]] && cp "$LONG_PROMPT" "$OUT/prompt-long.txt"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    OUT="${OUT:-b60-inkling-drafter-sweep-DRYRUN}"
fi

want_leg() { [[ -z "$LEGS" ]] || [[ ",$LEGS," == *",$1,"* ]]; }

# run_arm <name> <plain|dspark|dflash2> <K> <shortlist> <temp> <prompt short|long> [extra ENV=VAL ...]
run_arm() {
    local name="$1" kind="$2" K="$3" shortlist="$4" temp="$5" pkind="$6"
    shift 6
    local -a extra_envs=("$@")
    if ! want_leg "$name"; then return 0; fi
    if [[ "$pkind" == "long" && -z "$LONG_PROMPT" ]]; then
        echo "=== $name SKIPPED (no --long-prompt given; the 30k leg needs one)"
        if [[ "$DRY_RUN" -eq 0 ]]; then
            printf '%s\tSKIPPED-no-long-prompt\n' "$name" >> "$OUT/summary.txt"
        fi
        return 0
    fi

    # T=0 legs arm the device verify walk (greedy: the walk is the greedy
    # lever; SPEC_TOPK stays unset so the walk is not starved by top-k).
    # T>0 legs arm the device top-k (the walk is greedy-only and stays off).
    local -a envs=(LLAMA_DECODE_TIMING=1)
    if [[ "$temp" == "0" ]]; then
        envs+=(ARCINT_VERIFY_WALK_DEV=1)
    else
        envs+=(ARCINT_SPEC_TOPK=1 ARCINT_VERIFY_WALK_DEV=0)
    fi
    # DFlash2 legs arm the device handoff (target layer inputs -> the drafter)
    # and the device lattice walk over the h_nextn buffer; the CHECK arm is an
    # extra --extra-envs on the exactness leg only.
    if [[ "$kind" == "dflash2" ]]; then
        envs+=(ARCINT_DFLASH_FEAT_DEV=1 ARCINT_DFLASH_WALK=1)
    fi
    envs+=("${extra_envs[@]+"${extra_envs[@]}"}")

    local -a srv_cmd=("$ARCINT_BIN" --gguf "$MODEL" --port "$PORT" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}")
    if [[ "$kind" == "dspark" ]]; then
        srv_cmd+=(--llama-dflash-gguf "$DRAFTER" --llama-dflash "$K" --llama-dflash-shortlist "$shortlist")
    elif [[ "$kind" == "dflash2" ]]; then
        srv_cmd+=(--llama-dflash-gguf "$DFLASH2" --llama-dflash "$K")
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] %s\n  env  %s\n  cmd  %s\n' "$name" "${envs[*]}" "${srv_cmd[*]}"
        return 0
    fi

    # Defensive B1 guard: refuse to start if a stale server already answers on $PORT.
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "error: port $PORT is already answering before leg $name — aborting to prevent tainted measurement" >&2
        return 1
    fi

    echo "=== $name ($kind K=$K shortlist=$shortlist temp=$temp prompt=$pkind) ==="
    local log="$OUT/${name}.log"
    env "${envs[@]}" "${srv_cmd[@]}" > "$log" 2>&1 &
    ACTIVE_PID=$!

    local up=0
    for _ in $(seq 1 180); do
        if ! kill -0 "$ACTIVE_PID" 2>/dev/null; then break; fi
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        sleep 1
    done
    if [[ "$up" -ne 1 ]]; then
        echo "  SERVER FAILED TO COME UP — see $log" | tee -a "$OUT/summary.txt"
        cleanup_server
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
    # Two consecutive requests: req1 is the warm-up (discarded), req2 is measured.
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" > "$OUT/${name}.req1.json"
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$body" > "$OUT/${name}.req2.json"

    cleanup_server

    local dline tps sha256 fires dg
    dline=$(grep -E "tok in .* s \( *[0-9.]+ t/s\)" "$log" | tail -n 1 || true)
    tps=$(printf '%s' "$dline" | grep -oE "\(*[0-9.]+ t/s" | grep -oE "[0-9.]+" | tail -n 1 || echo "-")
    sha256=$(python3 - "$OUT/${name}.req2.json" <<'PY'
import json, sys, hashlib
try:
    d = json.load(open(sys.argv[1], encoding="utf-8", errors="replace"))
    m = d["choices"][0]["message"]
    t = (m.get("reasoning_content") or "") + "|||" + (m.get("content") or "")
except Exception:
    t = "<unreadable>"
print(hashlib.sha256(t.encode()).hexdigest()[:16])
PY
)
    printf '%s\tkind=%s\tK=%s\tshortlist=%s\ttemp=%s\t%s\tsha256=%s\t%s\n' \
        "$name" "$kind" "$K" "$shortlist" "$temp" "tps=${tps}" "$sha256" "$dline" >> "$OUT/summary.txt"

    # downgrades: no path=cpu / DOWNGRADE line anywhere in the log
    dg=$(grep -ciE "path=cpu|DOWNGRADE" "$log" || true)
    printf '%s\tdowngrades=%s (must be 0)\n' "$name" "$dg" >> "$OUT/summary.txt"

    # fires: the lever's fires line for the leg's regime (the LAST request, req2)
    if [[ "$temp" == "0" ]]; then
        local vw
        vw=$(grep -oE "verify walk on the device: [0-9]+ rounds" "$log" | tail -n 1 | grep -oE "[0-9]+" || true)
        printf '%s\tverify_walk_fires=%s (must be > 0; the device walk answered greedy rounds)\n' "$name" "${vw:-0}" >> "$OUT/summary.txt"
        local vwf
        vwf=$(grep -oE "[0-9]+ fell back to the full rows" "$log" | tail -n 1 | grep -oE "^[0-9]+" || true)
        printf '%s\tverify_walk_fallbacks=%s (must be 0)\n' "$name" "${vwf:-0}" >> "$OUT/summary.txt"
        # exactness leg: 0 differences in the CHECK arm
        if [[ "${extra_envs[*]:-}" == *VERIFY_WALK_DEV_CHECK* ]]; then
            local mm
            mm=$(grep -oE "[0-9]+ differences in the CHECK arm" "$log" | tail -n 1 | grep -oE "^[0-9]+" || true)
            printf '%s\tverify_walk_check_mismatches=%s (must be 0)\n' "$name" "${mm:-0}" >> "$OUT/summary.txt"
        fi
    else
        local tk
        tk=$(grep -oE "verify top-k: [0-9]+ rounds served" "$log" | tail -n 1 | grep -oE "[0-9]+" || true)
        printf '%s\ttopk_fires=%s (must be > 0; the device served k pairs)\n' "$name" "${tk:-0}" >> "$OUT/summary.txt"
        local tkf
        tkf=$(grep -oE "[0-9]+ rows fell back to the full rows" "$log" | tail -n 1 | grep -oE "^[0-9]+" || true)
        printf '%s\ttopk_fallbacks=%s (must be 0)\n' "$name" "${tkf:-0}" >> "$OUT/summary.txt"
    fi

    # DSpark and DFlash2 legs: the drafter must have fired (drafts proposed > 0)
    if [[ "$kind" == "dspark" || "$kind" == "dflash2" ]]; then
        local dp
        dp=$(grep -oE "draft accept [0-9.]+% \([0-9]+/[0-9]+\)" "$log" | grep -oE "\([0-9]+/[0-9]+\)" | tail -n 1 | tr -d '()' | cut -d/ -f2 || true)
        printf '%s\tdraft_proposed=%s (must be > 0)\n' "$name" "${dp:-0}" >> "$OUT/summary.txt"
    fi
    # DFlash2 exactness leg: 0 mismatches in both CHECK arms (the feature handoff
    # and the device lattice walk). The CHECK arms log a summary line each.
    if [[ "${extra_envs[*]:-}" == *FEAT_DEV_CHECK* ]]; then
        local mm
        mm=$(grep -oE "feature device CHECK: [0-9]+ rows compared against the host extraction, [0-9]+ mismatches" "$log" | grep -oE "[0-9]+ mismatches" | grep -oE "^[0-9]+" | tail -n 1 || true)
        printf '%s\tfeat_check_mismatches=%s (must be 0)\n' "$name" "${mm:-0}" >> "$OUT/summary.txt"
    fi
    if [[ "${extra_envs[*]:-}" == *ARCINT_DFLASH_WALK_CHECK* ]]; then
        local wd
        wd=$(grep -oE "total-differ=[0-9]+" "$log" | tail -n 1 | grep -oE "[0-9]+" || true)
        printf '%s\twalk_check_mismatches=%s (must be 0)\n' "$name" "${wd:-0}" >> "$OUT/summary.txt"
    fi
    echo "  done: tps=$tps sha256=$sha256 (log: $log)"
}

# ---- the leg table --------------------------------------------------------------
# plain (no drafter): T=0 & T=0.7 x short & 30k
run_arm plain-t0-short   plain 0 0 0   short
run_arm plain-t0-30k     plain 0 0 0   long
run_arm plain-t07-short  plain 0 0 0.7 short
run_arm plain-t07-30k    plain 0 0 0.7 long
# DSpark, K={2,3,4} x shortlist={256,512} x T={0,0.7} x {short,30k}
# (DSpark legs run only when a drafter is given; --dflash2 alone serves the DFlash2 legs)
if [[ -n "$DRAFTER" ]]; then
    for K in 2 3 4; do
        for SL in 256 512; do
            run_arm "dspark-k${K}-sl${SL}-t0-short"  dspark "$K" "$SL" 0   short
            run_arm "dspark-k${K}-sl${SL}-t0-30k"    dspark "$K" "$SL" 0   long
            run_arm "dspark-k${K}-sl${SL}-t07-short" dspark "$K" "$SL" 0.7 short
            run_arm "dspark-k${K}-sl${SL}-t07-30k"   dspark "$K" "$SL" 0.7 long
        done
    done
    # exactness: the greedy device walk's CHECK arm, 0 differences
    run_arm exactness-t0-short dspark 3 512 0 short "ARCINT_VERIFY_WALK_DEV_CHECK=1"
fi

# DFlash2, K={3,5} x T={0,0.7} x {short,30k}: the device handoff + the device lattice walk
if [[ -n "$DFLASH2" ]]; then
    for K in 3 5; do
        run_arm "dflash2-k${K}-t0-short"  dflash2 "$K" 0 0   short
        run_arm "dflash2-k${K}-t0-30k"    dflash2 "$K" 0 0   long
        run_arm "dflash2-k${K}-t07-short" dflash2 "$K" 0 0.7 short
        run_arm "dflash2-k${K}-t07-30k"   dflash2 "$K" 0 0.7 long
    done
    # exactness: 0 mismatches in both CHECK arms (feature handoff + device lattice walk)
    run_arm exactness-dflash2-t0-short dflash2 3 0 0 short \
        "ARCINT_DFLASH_FEAT_DEV_CHECK=1" "ARCINT_DFLASH_WALK_CHECK=1"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    exit 0
fi

# ---- gates ---------------------------------------------------------------------
echo
echo "=== GATES ==="
fail=0
sha_of() { # leg name -> the sha256 of its req2 answer, or empty
    awk -F'\t' -v n="$1" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^sha256=/) {sub(/^sha256=/,"",$i); print $i}}' "$OUT/summary.txt"
}
parity_pair() { # plain-leg dspark-leg
    local ma mb
    ma=$(sha_of "$1"); mb=$(sha_of "$2")
    if [[ -z "$ma" || -z "$mb" ]]; then
        echo "PARITY $1 vs $2: SKIPPED (missing leg)"
        return 0
    fi
    if [[ "$ma" == "$mb" ]]; then
        echo "PARITY $1 vs $2: PASS (sha256 $ma)"
    else
        echo "PARITY $1 vs $2: FAIL ($ma vs $mb) — the DSpark greedy answer is NOT byte-identical to the plain greedy path"
        fail=1
    fi
}
if [[ -n "$DRAFTER" ]]; then
    for K in 2 3 4; do
        for SL in 256 512; do
            parity_pair plain-t0-short "dspark-k${K}-sl${SL}-t0-short"
            parity_pair plain-t0-30k   "dspark-k${K}-sl${SL}-t0-30k"
        done
    done
fi
# DFlash2: T=0 parity vs the plain greedy path (both K legs)
if [[ -n "$DFLASH2" ]]; then
    parity_pair plain-t0-short "dflash2-k3-t0-short"
    parity_pair plain-t0-30k   "dflash2-k3-t0-30k"
    parity_pair plain-t0-short "dflash2-k5-t0-short"
    parity_pair plain-t0-30k   "dflash2-k5-t0-30k"
fi

# fires: every DSpark leg must show the lever's fires line, > 0
if [[ -n "$DRAFTER" ]]; then
for K in 2 3 4; do
    for SL in 256 512; do
        for P in short 30k; do
            leg="dspark-k${K}-sl${SL}-t0-${P}"
            vw=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^verify_walk_fires=/) {sub(/^verify_walk_fires=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            if [[ -z "$vw" ]]; then echo "FIRES $leg: SKIPPED"; continue; fi
            [[ "$vw" -gt 0 ]] && echo "FIRES $leg: PASS ($vw rounds on the card)" || { echo "FIRES $leg: FAIL ($vw)"; fail=1; }
            vf=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^verify_walk_fallbacks=/) {sub(/^verify_walk_fallbacks=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            [[ "${vf:-0}" == "0" ]] && echo "FALLBACK $leg: PASS (0 fell back to the full rows)" || { echo "FALLBACK $leg: FAIL ($vf fell back)"; fail=1; }
        done
        for P in short 30k; do
            leg="dspark-k${K}-sl${SL}-t07-${P}"
            tk=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^topk_fires=/) {sub(/^topk_fires=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            if [[ -z "$tk" ]]; then echo "FIRES $leg: SKIPPED"; continue; fi
            [[ "$tk" -gt 0 ]] && echo "FIRES $leg: PASS ($tk rounds served by the device's k pairs)" || { echo "FIRES $leg: FAIL ($tk)"; fail=1; }
        done
        # DSpark legs must show the drafter fired
        for P in short 30k; do
            leg="dspark-k${K}-sl${SL}-t0-${P}"
            dp=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^draft_proposed=/) {sub(/^draft_proposed=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            if [[ -z "$dp" ]]; then echo "FIRES $leg: SKIPPED"; continue; fi
            [[ "$dp" -gt 0 ]] && echo "FIRES $leg (drafter): PASS ($dp drafts proposed)" || { echo "FIRES $leg (drafter): FAIL ($dp)"; fail=1; }
        done
    done
done
fi

# exactness leg: 0 CHECK-arm mismatches
if grep -q "^exactness-t0-short" "$OUT/summary.txt" 2>/dev/null; then
    mm=$(awk -F'\t' '/^exactness-t0-short/ {for(i=1;i<=NF;i++) if ($i ~ /^verify_walk_check_mismatches=/) {sub(/^verify_walk_check_mismatches=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
    [[ "${mm:-0}" == "0" ]] && echo "EXACTNESS (walk CHECK arm): PASS (0 mismatches)" || { echo "EXACTNESS: FAIL (mismatches=$mm)"; fail=1; }
fi
# DFlash2 exactness: 0 feature-handoff mismatches and 0 device-walk mismatches
if [[ -n "$DFLASH2" ]] && grep -q "^exactness-dflash2-t0-short" "$OUT/summary.txt" 2>/dev/null; then
    fm=$(awk -F'\t' '/^exactness-dflash2-t0-short/ {for(i=1;i<=NF;i++) if ($i ~ /^feat_check_mismatches=/) {sub(/^feat_check_mismatches=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
    wm=$(awk -F'\t' '/^exactness-dflash2-t0-short/ {for(i=1;i<=NF;i++) if ($i ~ /^walk_check_mismatches=/) {sub(/^walk_check_mismatches=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
    [[ "${fm:-0}" == "0" ]] && echo "EXACTNESS (DFlash2 feature CHECK arm): PASS (0 mismatches)" || { echo "EXACTNESS (DFlash2 feature CHECK arm): FAIL (mismatches=$fm)"; fail=1; }
    [[ "${wm:-0}" == "0" ]] && echo "EXACTNESS (DFlash2 lattice-walk CHECK arm): PASS (0 mismatches)" || { echo "EXACTNESS (DFlash2 lattice-walk CHECK arm): FAIL (mismatches=$wm)"; fail=1; }
fi
# DFlash2 fires: greedy legs must show the device verify walk > 0 and the drafter > 0
if [[ -n "$DFLASH2" ]]; then
    for K in 3 5; do
        for P in short 30k; do
            leg="dflash2-k${K}-t0-${P}"
            vw=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^verify_walk_fires=/) {sub(/^verify_walk_fires=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            if [[ -z "$vw" ]]; then echo "FIRES $leg: SKIPPED"; continue; fi
            [[ "$vw" -gt 0 ]] && echo "FIRES $leg: PASS ($vw rounds on the card)" || { echo "FIRES $leg: FAIL ($vw)"; fail=1; }
            dp=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^draft_proposed=/) {sub(/^draft_proposed=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            if [[ -z "$dp" ]]; then echo "FIRES $leg: SKIPPED"; continue; fi
            [[ "$dp" -gt 0 ]] && echo "FIRES $leg (DFlash2 drafter): PASS ($dp drafts proposed)" || { echo "FIRES $leg (DFlash2 drafter): FAIL ($dp)"; fail=1; }
        done
        for P in short 30k; do
            leg="dflash2-k${K}-t07-${P}"
            tk=$(awk -F'\t' -v n="$leg" '$1==n {for(i=1;i<=NF;i++) if ($i ~ /^topk_fires=/) {sub(/^topk_fires=/,"",$i); sub(/ .*/,"",$i); print $i}}' "$OUT/summary.txt")
            if [[ -z "$tk" ]]; then echo "FIRES $leg: SKIPPED"; continue; fi
            [[ "$tk" -gt 0 ]] && echo "FIRES $leg: PASS ($tk rounds served by the device's k pairs)" || { echo "FIRES $leg: FAIL ($tk)"; fail=1; }
        done
    done
fi

# downgrades: no leg may carry a path=cpu / DOWNGRADE line
if grep -q "downgrades=[1-9]" "$OUT/summary.txt" 2>/dev/null; then
    echo "DOWNGRADES: FAIL (a leg refused an op — the log has a path=cpu line)"
    grep -n "downgrades=[1-9]" "$OUT/summary.txt" | sed 's/^/  /'
    fail=1
else
    echo "DOWNGRADES: PASS (no path=cpu / DOWNGRADE line in any leg)"
fi

echo
echo "summary: $OUT/summary.txt"
echo "note: the 30k legs need --long-prompt; plain vs DSpark T=0 byte-identity is the parity gate. With --dflash2, plain vs DFlash2 T=0 byte-identity is added for K={3,5}."
[[ "$fail" -eq 0 ]] || exit 1
