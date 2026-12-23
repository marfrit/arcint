# `llama-loan-kld` — Prefill Slot-Loan KL Gate Driver

Drives the loan-on arm of the prefill slot-loan KL gate (`llama_context_slot_loan_begin` / `_end`, folded in `0000-08-kv-windows-and-slot-loan.patch`). It reads the loan-off capture from `llama-perplexity --kl-divergence-base`, decodes the identical token chunks with the slot loan armed, and writes a matching KLD capture for row-by-row comparison via `tools/capture_vs_capture.py`.

## Build

`build-tools.sh` assembles a patched `llama.cpp` tree matching the Debian recipe and compiles both `llama-perplexity` and `llama-loan-kld` with embedded OpenCL kernels:

```bash
# --fresh requires an empty directory; or pass an existing patched tree
contrib/llama-loan-kld/build-tools.sh --fresh /tmp/loan-tools
TREE=/tmp/loan-tools/llama.cpp-74e7f44650e264c311e777cd894e24f9847dc050
```

Binaries live in `<tree>/build-tools/bin` and resolve `libllama` / `libggml` via RPATH there (do not copy standalone binaries out of that directory).

## Run

Run each arm in a fresh process with the unit's expert-cache and bank flags, passing `--ubatch-reserve 2048` (required to match the served `n_ubatch_reserve` beside an 8,192-token loan ubatch):

```bash
# 1. Loan-off baseline
"$TREE/build-tools/bin/llama-perplexity" -m "$GGUF" -f "$CORPUS" \
  -c 32768 -b 8192 -ub 2048 --kl-divergence-base /tmp/loan-off.kld ...

# 2. Loan-on capture
"$TREE/build-tools/bin/llama-loan-kld" --base /tmp/loan-off.kld \
  --out /tmp/loan-on.kld -m "$GGUF" -c 32768 -b 8192 -ub 8192 \
  --ubatch-reserve 2048 ...

# 3. Compare captures
python3 tools/capture_vs_capture.py /tmp/loan-off.kld /tmp/loan-on.kld
```

Large capture windows are scored in disjoint loan windows (`n_outputs = min(measure_ub, n_outputs_max)`) to stay within card VRAM.
