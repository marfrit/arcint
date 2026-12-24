#!/usr/bin/env bash
# The MTP S(N) curve on a card: the MTP arm's speedup over plain decode at the
# widths N = 0, 1, 3, 5, 7, before and after the device-side verify walk and
# the device min-p stop.
#
# What it measures, per width and per leg:
#   - the offered load is tools/fn_sweep.py's six-answer set (the capital,
#     Strata's RFC 4180 Lua request, five prose answers), greedy, no thinking;
#   - the arm is `--llama-mtp N` over the served unit's own flags, with the
#     unit's opt-in drafting switches off/on as --switches says;
#   - per leg: the request's decode line (tokens, t/s, draft accept %, verifies,
#     tokens a verify, propose s, verify s), the answer's md5, and the per-round
#     `mtp2` lines (ARCINT_MTP_TRACE) that tools/mtp_width_replay.py reads;
#   - per width, from the trace: AL = mean(acc + 1), c = mean(round ms) / plain
#     ms a token (the N=0 steady leg's decode line), S = AL / c.
#
# The first draft run in a process pays +199 % propose (the campaign's finding),
# so every width runs a warm-up leg first and discards it; the two steady legs
# are what the curve is read from. A card window runs the recipe once with the
# switches OFF and once with them ON, in the same window on the same card, with
# the answer md5 parity compared first.
#
# SOP: docs/sop-card-window.md. The sampler starts before every leg and the leg
# aborts if its log is not growing; the card is named by PCI id, never by the
# DRM number; a stray leg process is swept by pid, never by pkill -f; a hard
# timeout -s KILL bounds every leg.
#
# Usage (a card window, the operator's seat named as an argument):
#   tools/card_mtp_curve.sh --seat "operator <name>, <iso time>" \
#       --binary /path/to/arcint --gguf /models/xxx.gguf \
#       --device GPU.1 --port 18960 --out DIR \
#       [--unit agent|coder|flashnext|qwen4] [--widths 0,1,3,5,7] \
#       [--switches "ARCINT_VERIFY_WALK_DEV=1 ARCINT_MTP_MIN_P_DEV=1"] \
#       [--unit-flags "--n-ctx 98304 --llama-kv q8_0"] [--assets DIR] \
#       [--depth-tokens N] [--dry-run]
#
# --dry-run prints the whole recipe (every leg's argv and env) and exits 0
# without touching a card, a model, or the network: it is the device-free check
# the recipe owes before the window is submitted.
#
# The assets directory (as tools/fn_sweep.py): mtp-vocab.json (the draft
# vocabulary an agent or coder table asks for), mtp-flash-next.gguf and
# expert-profile.bin for Flash-Next, corpus.txt when --depth-tokens > 0.
set -euo pipefail

SEAT="" BIN="" GGUF="" DEVICE="GPU.1" PORT=18960 OUT="" UNIT="agent"
WIDTHS="0,1,3,5,7" SWITCHES="" ASSETS="" UNIT_FLAGS_EXTRA="" DEPTH_TOKENS=0 DRY_RUN=0
EXTRA=()

usage() { sed -n '2,42p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seat)        SEAT="$2"; shift 2 ;;
    --binary)      BIN="$2"; shift 2 ;;
    --gguf)        GGUF="$2"; shift 2 ;;
    --device)      DEVICE="$2"; shift 2 ;;
    --port)        PORT="$2"; shift 2 ;;
    --out)         OUT="$2"; shift 2 ;;
    --unit)        UNIT="$2"; shift 2 ;;
    --widths)      WIDTHS="$2"; shift 2 ;;
    --switches)    SWITCHES="$2"; shift 2 ;;
    --unit-flags)  UNIT_FLAGS_EXTRA="$2"; shift 2 ;;
    --assets)      ASSETS="$2"; shift 2 ;;
    --depth-tokens) DEPTH_TOKENS="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=1; shift ;;
    --)            shift; EXTRA=("$@"); break ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "card_mtp_curve: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$BIN" || -z "$GGUF" ]]; then
  echo "card_mtp_curve: --binary and --gguf are required" >&2; exit 2
fi
[[ -n "$OUT" ]] || OUT="card-mtp-curve-$(date +%Y%m%d-%H%M%S)"

case "$UNIT" in
  flashnext) UNIT_FLAGS=(--n-ctx 131072 --llama-cpu-moe 48 --llama-threads 8 --llama-expert-cache 11600
                        --llama-kv q8_0 --llama-mtp 3 --llama-mtp-min-p 0.5 --llama-reserve-cells 20480
                        --queue-timeout 30) ;;
  agent)     UNIT_FLAGS=(--n-ctx 245760 --llama-kv q8_0:q4_0 --llama-mtp 5
                        --llama-mtp-vocab "$ASSETS/mtp-vocab.json" --queue-timeout 30 --repetition-penalty 1.0) ;;
  coder)     UNIT_FLAGS=(--n-ctx 98304 --llama-mtp 4 --llama-mtp-vocab "$ASSETS/mtp-vocab.json"
                        --llama-kv q8_0:q4_0 --queue-timeout 30) ;;
  qwen4)     UNIT_FLAGS=(--n-ctx 131072 --llama-kv q8_0 --llama-mtp 3 --queue-timeout 30) ;;
  *) echo "card_mtp_curve: --unit $UNIT: flashnext, agent, coder or qwen4" >&2; exit 2 ;;
esac
if [[ "$UNIT" == "flashnext" && -n "$ASSETS" ]]; then
  UNIT_FLAGS+=(--llama-expert-profile "$ASSETS/expert-profile.bin"
               --llama-mtp-gguf "$ASSETS/mtp-flash-next.gguf"
               --llama-mtp-vocab "$ASSETS/mtp-vocab.json")
fi
if [[ -n "$UNIT_FLAGS_EXTRA" ]]; then
  read -r -a _uf <<< "$UNIT_FLAGS_EXTRA"
  UNIT_FLAGS+=("${_uf[@]}")
fi

IFS=',' read -r -a WIDTH_ARR <<< "$WIDTHS"
read -r -a SW_ARR <<< "$SWITCHES"

# The flags a width leg runs: the unit's table with --llama-mtp replaced by
# the width, and the MTP-dependent flags dropped when the width is 0 (a plain
# decode refuses --llama-mtp-vocab / -gguf / -min-p / -depth-max / -policy /
# -cost-seed without --llama-mtp, as fn_sweep.py's --no-mtp does).
build_leg_flags() {   # width -> prints the argv tail, one word a line
  local n="$1" i flag
  local -a out=()
  for ((i=0; i<${#UNIT_FLAGS[@]}; i++)); do
    flag="${UNIT_FLAGS[$i]}"
    if [[ "$flag" == "--llama-mtp" ]]; then
      out+=("$flag" "$n"); i=$((i+1)); continue
    fi
    if [[ "$n" == "0" ]]; then
      case "$flag" in
        --llama-mtp-min-p|--llama-mtp-gguf|--llama-mtp-vocab|--llama-mtp-depth-max|--llama-mtp-policy)
          i=$((i+1)); continue ;;
        --llama-mtp-cost-seed) i=$((i+1)); continue ;;
      esac
    fi
    out+=("$flag")
  done
  printf '%s\n' "${out[@]}"
}

card_identity() {
  for c in /sys/class/drm/card[0-9]; do
    printf '  %-8s vendor %s device %s\n' "$(basename "$c")" \
      "$(cat "$c/device/vendor" 2>/dev/null || echo '?')" \
      "$(cat "$c/device/device" 2>/dev/null || echo '?')"
  done
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "== DRY-RUN card_mtp_curve: unit $UNIT on $DEVICE, widths $WIDTHS, port $PORT"
  echo "   binary $BIN  gguf $GGUF  out $OUT"
  echo "   switches: ${SW_ARR[*]:-none}"
  echo "   seat: ${SEAT:-<none named: the window names it>}"
  echo "   header the window prints before the first leg:"
  echo "     timestamp, binary sha256, gguf sha256/size, cards by PCI id"
  echo "     (arcint GPU.N is the OpenCL order, NOT the DRM order):"
  card_identity
  echo "     the sampler at 2 s (fdinfo drm-resident + VmRSS + MemAvailable) and the"
  echo "     watchdog (SIGKILL the leg at MemAvailable < 4 GiB); one fresh process a leg;"
  echo "     hard timeout -s KILL; strays swept by pid at the end, never pkill -f"
  echo "   legs:"
  for n in "${WIDTH_ARR[@]}"; do
    mapfile -t LF < <(build_leg_flags "$n")
    for leg in warmup steady1 steady2; do
      extra_s=""
      if (( ${#EXTRA[@]} )); then extra_s="${EXTRA[*]}"; fi
      printf '     env %sARCINT_MTP_TRACE=<out>/trace-N%s-%s.txt %s --engine llama --gguf %s --device %s --host 127.0.0.1 --port %s %s %s  # N=%s (%s)\n' \
        "${SW_ARR[*]:+${SW_ARR[*]} }" "$n" "$leg" "$BIN" "$GGUF" "$DEVICE" "$PORT" "${LF[*]}" "$extra_s" "$n" "$leg"
    done
  done
  if [[ "$DEPTH_TOKENS" -gt 0 ]]; then
    echo "   plus a ${DEPTH_TOKENS}-token prompt leg per width: $ASSETS/corpus.txt, decode at that depth"
  fi
  echo "   per leg: decode line terms, answer md5, ARCINT_MTP_TRACE=<out>/trace-N<w>-<leg>.txt"
  echo "   gate: parity first (every steady leg's greedy md5 against N=0), then S = AL/c"
  echo "            from the trace (AL = mean(acc+1), c = mean round ms / plain ms a token)"
  echo "   it does NOT touch a card, a model, or the network in this mode"
  exit 0
fi

# ---------------------------------------------------------------- a real leg
if [[ -z "$SEAT" ]]; then
  echo "card_mtp_curve: no seat named. Pass --seat 'operator <name>, <iso time>'." >&2
  echo "  The seat covers the card being free of serving units; this script does" >&2
  echo "  not stop or start any unit, and does not decide to occupy a card." >&2
  exit 2
fi
for tool in curl python3 awk sha256sum; do
  command -v "$tool" >/dev/null || { echo "card_mtp_curve: $tool is required" >&2; exit 77; }
done
[[ -x "$BIN" ]] || { echo "card_mtp_curve: no binary at $BIN" >&2; exit 2; }
[[ -f "$GGUF" ]] || { echo "card_mtp_curve: no artifact at $GGUF" >&2; exit 2; }
if [[ "$DEPTH_TOKENS" -gt 0 && ! -f "$ASSETS/corpus.txt" ]]; then
  echo "card_mtp_curve: --depth-tokens needs $ASSETS/corpus.txt" >&2; exit 2
fi

here="$(cd "$(dirname "$0")" && pwd)"
stamp="$(date -u +%Y%m%d-%H%M%SZ)"
mkdir -p "$OUT"
logdir="$OUT/$stamp"
mkdir -p "$logdir"

{
  echo "=== card MTP S(N) curve, $stamp"
  echo "seat: $SEAT"
  echo "binary: $BIN"
  echo "  sha256 $(sha256sum "$BIN" | cut -d' ' -f1)"
  echo "artifact: $GGUF"
  echo "  sha256(head 1MiB+size) $( { head -c 1048576 "$GGUF"; stat -c%s "$GGUF"; } | sha256sum | cut -d' ' -f1)"
  echo "unit: $UNIT  device: $DEVICE  widths: $WIDTHS  port: $PORT"
  echo "switches: ${SW_ARR[*]:-none}"
  echo "cards, by PCI id (arcint GPU.N is the OpenCL order, NOT the DRM order):"
  card_identity
  echo "host memory at start:"
  awk '/MemTotal|MemAvailable/ {printf "  %s %s\n", $1, $2}' /proc/meminfo
  echo "processes holding the devices at start:"
  ps -eo pid,comm,args | awk '/[a]rcint --engine/ {print "  pid " $1 " " substr($0, index($0,$2))}' || true
} | tee "$logdir/header.txt"

sam="$logdir/sampler.log"
(
  bin_re="^${BIN}\b"
  while :; do
    ts=$(date -u +%H:%M:%S)
    pid=$(pgrep -f "$bin_re" | head -1 || true)
    if [[ -n "$pid" ]]; then
      rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null || echo 0)
      drm=$(grep -h -E 'drm-resident' /proc/$pid/fdinfo/* 2>/dev/null | awk '{s+=$2} END{print s+0}')
      echo "$ts rss_kb=$rss drm_resident_kb=$drm"
    else
      echo "$ts no-leg-process"
    fi
    awk '/MemAvailable/ {print $1" "$2}' /proc/meminfo | tr ' ' '=' | tr '\n' ' '
    echo
    sleep 2
  done
) > "$sam" 2>&1 &
sampid=$!
sleep 5
[[ -s "$sam" ]] || { echo "card_mtp_curve: sampler log not growing, refusing to run" >&2; kill "$sampid" 2>/dev/null; exit 1; }
(
  while [[ -d /proc/$sampid ]]; do
    avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    if (( avail < 4194304 )); then
      pids=$(pgrep -f "^${BIN}\b" || true)
      [[ -n "$pids" ]] && kill -9 $pids
      echo "WATCHDOG: MemAvailable $avail kB, leg killed" >> "$sam"
      break
    fi
    sleep 2
  done
) &
wdpid=$!
trap 'kill -9 "$sampid" "$wdpid" 2>/dev/null || true' EXIT

run_one() {   # width leg [depth]
  local n="$1" leg="$2" depth="${3:-0}"
  local srv="$logdir/server-N${n}-${leg}.log"
  local trace="$logdir/trace-N${n}-${leg}.txt"
  local out_leg="$logdir/leg-N${n}-${leg}.txt"
  mapfile -t LF < <(build_leg_flags "$n")
  local -a envs=("ARCINT_MTP_TRACE=$trace")
  local i
  for ((i=0; i<${#SW_ARR[@]}; i++)); do envs+=("${SW_ARR[$i]}"); done
  if [[ "$UNIT" == "flashnext" ]]; then envs+=(GGML_OPENCL_BANK_STREAM=1 LLAMA_EXPERT_CACHE_CPU_MISSES=1); fi
  local -a cmd=("$BIN" --engine llama --gguf "$GGUF" --served-model-name m --device "$DEVICE"
                --host 127.0.0.1 --port "$PORT" "${LF[@]}")
  if (( ${#EXTRA[@]} )); then cmd+=("${EXTRA[@]}"); fi
  echo "=== N=$n $leg${depth:+ depth=$depth}: env ${envs[*]} ${cmd[*]}" | tee -a "$out_leg"
  env "${envs[@]}" timeout -s KILL 900 "${cmd[@]}" > "$srv" 2>&1 &
  local pid=$!
  local ready=0
  for _ in $(seq 1 240); do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  if (( ! ready )); then
    echo "LEG N=$n $leg: server never healthy; last 12 lines:" | tee -a "$out_leg"
    tail -12 "$srv" | sed 's/^/  /' | tee -a "$out_leg"
    kill -9 "$pid" 2>/dev/null || true
    return 0
  fi
  python3 - "$PORT" "$out_leg" "$srv" "$depth" "$ASSETS" <<'PY'
import hashlib, json, re, sys, time, urllib.request
port, out, srv, depth, assets = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
def post(text, n):
    body = {"model": "m", "messages": [{"role": "user", "content": text}],
            "max_tokens": n, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                               json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))["choices"][0]["message"]["content"] or ""
def tail_decode(path):
    lines = open(path, errors="replace").read().splitlines()
    d = [l for l in lines if "decode" in l and "tok in" in l]
    return d[-1] if d else ""
PROMPTS = [
    ("strata", 500, "Write a Lua function parse_csv(s) that parses CSV text according to RFC 4180 (quoted fields, "
                    "escaped quotes, CRLF and LF line endings, embedded newlines in quoted fields) and returns a "
                    "table of rows. Explain the design briefly, then give the code."),
    ("hash", 300, "Explain in about 250 words how a hash table handles collisions."),
    ("compiler", 300, "Describe in about 250 words how a compiler turns source code into machine code."),
    ("tcp", 300, "Explain in about 250 words how TCP congestion control works."),
    ("btree", 300, "Explain in about 250 words how a B-tree index speeds up database lookups."),
    ("gc", 300, "Describe in about 250 words how a generational garbage collector works."),
]
with open(out, "a") as f:
    f.write(f"== answers on port {port}\n")
post("What is the capital of France? Answer in one word.", 8)
with open(out, "a") as f:
    f.write("  warmup: discarded (the first draft run pays +199 % propose)\n")
md5s = []
for name, n, q in PROMPTS:
    t = post(q, n)
    time.sleep(0.3)
    m = hashlib.md5(t.encode()).hexdigest()[:8]
    md5s.append((name, m))
    with open(out, "a") as f:
        f.write(f"  {name:9s} md5 {m}  {tail_decode(srv).strip()}\n")
with open(out, "a") as f:
    f.write("MD5 " + " ".join(f"{k}={v}" for k, v in md5s) + "\n")
if depth > 0 and assets:
    corpus = open(assets + "/corpus.txt", errors="replace").read()
    q = corpus[:int(depth * 3.6)] + "\n\nSummarize the last paragraph above in one sentence."
    t = post(q, 24)
    time.sleep(0.3)
    m = hashlib.md5(t.encode()).hexdigest()[:8]
    with open(out, "a") as f:
        f.write(f"  depth{depth} md5 {m}  {tail_decode(srv).strip()}\n")
PY
  kill -9 "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  for p in $(pgrep -f "^${BIN}\b" || true); do kill -9 "$p" 2>/dev/null || true; done
  sleep 1
  grep -E '^MD5 ' "$out_leg" | tail -1 | sed "s/^/LEG N=$n $leg /" | tee -a "$logdir/summary.txt" || true
}

for n in "${WIDTH_ARR[@]}"; do
  run_one "$n" warmup
  run_one "$n" steady1
  run_one "$n" steady2
  if [[ "$DEPTH_TOKENS" -gt 0 ]]; then run_one "$n" "depth${DEPTH_TOKENS}" "$DEPTH_TOKENS"; fi
done

kill -9 "$sampid" "$wdpid" 2>/dev/null || true
sleep 2
left=$(pgrep -cf "^${BIN}\b" || true)
{
  echo "=== release $(date -u +%Y%m%d-%H%M%SZ): leftover leg processes: $left"
  awk '/MemAvailable/ {print "  " $1 " " $2}' /proc/meminfo
} | tee -a "$logdir/header.txt"

# ---------------------------------------------------------------- the gate
python3 "$here/card_mtp_curve_gate.py" "$logdir" "$WIDTHS"
rc=$?
echo "log: $logdir"
exit $rc
