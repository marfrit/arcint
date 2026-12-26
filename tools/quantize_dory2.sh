#!/usr/bin/env bash
# tools/quantize_dory2.sh — quantize a Dory 2.0 GGUF with the loop-control and
# state tensors kept at high precision (TQ #453, the arcint 2.0.0 card window).
#
# THE AUDIT (2026-12-26, evidence class `code`: the pin's src/llama-quant.cpp
# at 74e7f44 plus the 434-patch series; tensor names verified against the
# shipped file's 774 tensors, read-only):
#
#   llama-quantize carries NO dory2 rule. By the global rules alone it keeps
#   at source precision:
#     - every 1-D tensor (all *.bias, every *_norm.weight, ssm_a, ssm_dt.bias,
#       state_alpha.weight, loop_entry_norm.weight): the n_dims < 2 rule;
#     - blk.N.ssm_conv1d.weight (the Mamba/Kimi conv1d rule, [4, 11264] F32).
#   Everything else 2-D+ is quantized to the ftype's default type
#   (Q8_0 -> Q8_0, Q6_K -> Q6_K, Q4_K_M -> Q4_K; llama_ftype_get_default_type),
#   and that sweeps in the loop conditioning and state tensors the model
#   steers its loops by (patch 0615's registrations, confirmed in the GGUF):
#     loop_cond_up/down, loop_entry_gamma/beta, loop_exit_gate,
#     loop_input_mix, state_update,
#     blk.N.loop_gamma/beta/gate, blk.N.loop_adapter_gate/up/down,
#     blk.N.ssm_alpha, blk.N.ssm_beta, blk.N.ssm_out
#   The repo's precedent for looped arches is a llama.cpp patch guard (0134
#   inkling2, 0407/0415 qwen4exp/qwen35); 0615 (dory2) added none. This script
#   keeps the set above at F16 through the clean CLI flags llama-quantize
#   already has — --tensor-type takes one regex per entry (tools/quantize/
#   quantize.cpp, matched with std::regex_search on the tensor name) — so no
#   llama.cpp patch is needed. The override applies only where the default is
#   itself quantized, which holds for all three targets below.
#
# Size note (the shipped 4B file, counted from its 774-tensor header): the
# keep set is ~409 M parameters — the loop tensors ~155 M, state_update 9.4 M,
# ssm_alpha 6.8 M, ssm_beta 20.3 M and ssm_out 217.1 M. At F16 that is ~818 MB,
# against ~230 MB at Q4_K and ~434 MB at Q8_0. ssm_out is the bulk; --drop-keep
# '(^|\.)ssm_out\.weight$' takes it back to the default type if the KL gate
# says it does not need the precision.
#
# Usage:
#   tools/quantize_dory2.sh --input SRC.gguf --ftype q8_0|q6_k|q4_k_m
#       [--out DEST.gguf]          default: <input stem>-<ftype>.gguf beside SRC
#       [--quantize-bin PATH]      default: $LLAMA_QUANTIZE or llama-quantize on PATH
#       [--keep-type TYPE]         default f16 (the type the keep set lands at)
#       [--drop-keep PATTERN]      repeatable: a keep pattern to release (ERE)
#       [--output-tensor-type T]   pass-through (llama-quantize's own flag)
#       [--token-embedding-type T] pass-through
#       [--override-kv K=TYPE:V]   repeatable pass-through (e.g. dory2.num_loops=int:2)
#       [--nthread N]              pass-through positional
#       [--no-verify]              skip the before/after tensor-type check
#       [--dry-run]                print the command, run nothing
#       [--print-flags]            print only the --tensor-type flags, one per line
#
# The verify step re-reads both files' tensor headers (stdlib python, no
# dependency) and fails if a kept tensor did not land at --keep-type, or if a
# pattern matched nothing in the input (a renamed tensor would silently keep
# the default type). It prints the kept tensors with their input and output
# types and a type histogram of the output.
#
# iwolucion quantization (TQ #453's optional extra) is a different toolchain
# and is not this script's job.
set -euo pipefail

usage() { sed -n '2,56p' "$0" | sed 's/^# \{0,1\}//'; }

INPUT=""
FTYPE=""
OUT=""
QUANTIZE_BIN="${LLAMA_QUANTIZE:-}"
KEEP_TYPE="f16"
VERIFY=1
DRY=0
PRINT_FLAGS=0
NTHREAD=""
declare -a FLAGS=()
declare -a DROP_KEEP=()
declare -a OVERRIDE_KV=()

# The keep set: anchored EREs, matched against the whole tensor name by
# llama-quantize's --tensor-type (std::regex_search; the anchors make it exact).
# Verified against the shipped GGUF's names (2026-12-26, read-only).
declare -a KEEP_PATTERNS=(
    '(^|\.)loop_(cond_up|cond_down|entry_gamma|entry_beta|exit_gate|input_mix|gamma|beta|gate|adapter_gate|adapter_up|adapter_down)\.weight$'
    '(^|\.)state_update\.weight$'
    '(^|\.)ssm_(alpha|beta|out)\.weight$'
)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input)               INPUT="$2"; shift 2 ;;
        --ftype)               FTYPE="$2"; shift 2 ;;
        --out)                 OUT="$2"; shift 2 ;;
        --quantize-bin)        QUANTIZE_BIN="$2"; shift 2 ;;
        --keep-type)           KEEP_TYPE="$2"; shift 2 ;;
        --drop-keep)           DROP_KEEP+=("$2"); shift 2 ;;
        --output-tensor-type)  FLAGS+=(--output-tensor-type "$2"); shift 2 ;;
        --token-embedding-type) FLAGS+=(--token-embedding-type "$2"); shift 2 ;;
        --override-kv)         OVERRIDE_KV+=("$2"); shift 2 ;;
        --nthread)             NTHREAD="$2"; shift 2 ;;
        --no-verify)           VERIFY=0; shift ;;
        --dry-run)             DRY=1; shift ;;
        --print-flags)         PRINT_FLAGS=1; shift ;;
        -h|--help)             usage; exit 0 ;;
        *) echo "quantize_dory2: unknown flag: $1" >&2; usage >&2; exit 2 ;;
    esac
done

die() { echo "quantize_dory2: $1" >&2; exit 2; }

[[ -n "$INPUT" ]] || die "--input is required"
[[ -f "$INPUT" ]] || die "input not found: $INPUT"
case "$FTYPE" in
    q8_0|q6_k|q4_k_m) ;;
    "") die "--ftype is required (q8_0|q6_k|q4_k_m)" ;;
    *)  die "--ftype must be q8_0, q6_k or q4_k_m (got: $FTYPE)" ;;
esac

# Release any dropped keep patterns (exact match against the defaults).
if [[ ${#DROP_KEEP[@]} -gt 0 ]]; then
    declare -a KEPT=()
    for p in "${KEEP_PATTERNS[@]}"; do
        drop=0
        for d in "${DROP_KEEP[@]}"; do [[ "$p" == "$d" ]] && drop=1; done
        [[ $drop -eq 0 ]] && KEPT+=("$p")
    done
    KEEP_PATTERNS=("${KEPT[@]}")
fi
[[ ${#KEEP_PATTERNS[@]} -gt 0 ]] || die "--drop-keep removed every keep pattern"

for kv in ${OVERRIDE_KV[@]+"${OVERRIDE_KV[@]}"}; do
    FLAGS+=(--override-kv "$kv")
done
for p in "${KEEP_PATTERNS[@]}"; do
    FLAGS+=(--tensor-type "$p=$KEEP_TYPE")
done

if [[ $PRINT_FLAGS -eq 1 ]]; then
    # One --tensor-type pair per line, for inspection and the unit test.
    for ((i=0; i<${#FLAGS[@]}; i+=2)); do
        [[ "${FLAGS[$i]}" == "--tensor-type" ]] && echo "${FLAGS[$i+1]}"
    done
    exit 0
fi

if [[ -z "$OUT" ]]; then
    OUT="${INPUT%.gguf}-${FTYPE}.gguf"
fi

if [[ $DRY -eq 1 ]]; then
    bin="$QUANTIZE_BIN"
    [[ -n "$bin" ]] || bin="llama-quantize (not found; pass --quantize-bin or set LLAMA_QUANTIZE)"
    echo "llama-quantize ${FLAGS[*]} $INPUT $OUT $FTYPE${NTHREAD:+ $NTHREAD}"
    echo "  -> $OUT   (keep type: $KEEP_TYPE; verify: $([[ $VERIFY -eq 1 ]] && echo on || echo off))"
    exit 0
fi

if [[ -z "$QUANTIZE_BIN" ]]; then
    QUANTIZE_BIN="$(command -v llama-quantize || true)"
fi
[[ -n "$QUANTIZE_BIN" && -x "$QUANTIZE_BIN" ]] || die "llama-quantize not executable: '${QUANTIZE_BIN:-llama-quantize}' (pass --quantize-bin or set LLAMA_QUANTIZE; the binary must carry the arcint series — dory2 needs patch 0615)"

"$QUANTIZE_BIN" "${FLAGS[@]}" "$INPUT" "$OUT" "$FTYPE" ${NTHREAD:+"$NTHREAD"}

if [[ $VERIFY -eq 1 ]]; then
    if ! command -v python3 >/dev/null 2>&1; then
        echo "quantize_dory2: WARNING: python3 not found; skipped the tensor-type verify" >&2
    else
        python3 - "$INPUT" "$OUT" "$KEEP_TYPE" "${KEEP_PATTERNS[@]}" <<'PYEOF'
# Read both files' tensor headers (GGUF v2/v3, stdlib only) and check that
# every keep-pattern tensor landed at the keep type, that every pattern
# matched something in the input, and print the output's type histogram.
import re, struct, sys, collections

inp, outp, keep_type = sys.argv[1], sys.argv[2], sys.argv[3]
patterns = [re.compile(p) for p in sys.argv[4:]]
TYPE_NAMES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',
              10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',
              17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',
              23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}

def tensors(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF', path + ': not a GGUF'
    version, = struct.unpack('<I', f.read(4))
    assert version in (2, 3), '%s: GGUF version %d unsupported' % (path, version)
    n_tensors, = struct.unpack('<Q', f.read(8))
    n_kv, = struct.unpack('<Q', f.read(8))
    def rs():
        n, = struct.unpack('<Q', f.read(8))
        return f.read(n).decode('utf-8', 'replace')
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et, = struct.unpack('<I', f.read(4))
            n, = struct.unpack('<Q', f.read(8))
            for _ in range(n): rv(et)
            return None
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t]
        f.read(sz)
    for _ in range(n_kv):
        rs()
        t, = struct.unpack('<I', f.read(4))
        rv(t)
    out = []
    for _ in range(n_tensors):
        name = rs()
        n_dims, = struct.unpack('<I', f.read(4))
        f.read(8 * n_dims)
        ttype, = struct.unpack('<I', f.read(4))
        f.read(8)  # offset
        out.append((name, ttype))
    return out

in_t, out_t = tensors(inp), dict(tensors(outp))
bad = 0
hits = collections.Counter()
print('kept tensors (input type -> output type):')
for name, ttype in in_t:
    if any(p.search(name) for p in patterns):
        hits[name] += 1
        got = out_t.get(name)
        gname = TYPE_NAMES.get(got, str(got)) if got is not None else 'MISSING'
        ok = got is not None and gname.upper() == keep_type.upper()
        if not ok: bad += 1
        print('  %s %s -> %s %s' % (name, TYPE_NAMES.get(ttype, ttype), gname, '' if ok else 'FAIL'))
for i, p in enumerate(patterns):
    if not any(p.search(n) for n, _ in in_t):
        print('FAIL: keep pattern %d matched nothing in the input: %s' % (i, p.pattern))
        bad += 1
print('output type histogram:')
hist = collections.Counter(TYPE_NAMES.get(t, t) for t in out_t.values())
for name, n in sorted(hist.items(), key=lambda kv: -kv[1]):
    print('  %-8s %d' % (name, n))
if bad:
    print('quantize_dory2 verify: FAIL (%d)' % bad)
    sys.exit(1)
print('quantize_dory2 verify: OK (%d kept tensors at %s)' % (sum(hits.values()), keep_type.upper()))
PYEOF
    fi
fi

echo "quantize_dory2: wrote $OUT"