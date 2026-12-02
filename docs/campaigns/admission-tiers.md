# admission-tiers — a model admitted by tier ("optimized for", "verified", "runs"), a start refused only when it does not fit the card

**Closed 2026-11-25 (1.8.1).** Built with the spill guard (patches 0160, 0173; on, `--llama-allow-spill` opts
out). The design note (what the admission table encoded beyond geometry, the defaults an unknown architecture
needs, the tier of each model, operator decisions 2026-11-22 and 2026-11-23) is this document at qfndev 67b53e6a.

**What exists** (`code`, on `development`; DESIGN §2, README "Running"):
- `src/core/admission.cpp`, `admit_model`: the architecture and the geometry give the identity and the tier.
  **optimized for**: Inkling 2 Mini, the Qwen3.8 27B agent, Qwen3.8-Flash-Next. **verified**: the Qwen3.6 coder,
  Dory1.0-4B, Llama 2 7B (`/v1/completions`), Qwen3-TTS under `--tts`, Qwen2.5-VL-7B. **runs**: Gemma 4 E4B,
  Granite 4.2 8B, Mistral Small 3.2 24B, every other size of `qwen35` / `qwen35moe` / `qwen4exp` / `qwen2vl`, and
  every architecture not in the table. Before 1.8.1 a model outside the table was refused at load.
- A "runs" start: the neutral dialect (no tool calls parsed) unless the table names the model or its template
  carries the Qwen call form; no renderer material and no token mode; `--tool-grammar` refused at start and per
  request; a chat route without a template answers 400 `no chat template: use /v1/completions`; a start warning
  with the downgrade keys, the CPU-side placements and the graph splits (0160's graph counts).
- The spill guard, `src/core/spill_guard.h`: libllama's weights, context and compute, the expert cache's on-card
  bytes, a draft model or head, the process's other device bytes and the other clients, plus a 422 MiB growth
  margin (294 MiB, the worst growth measured past the prediction, + 128), against the xe driver's card total (0160:
  the Arc Pro B60 24,480 MiB, the B70 32,656; without it OpenCL's smaller global size, 23,256 MiB on the B60, and
  the refusal says so). A refusal names every part and the `--n-ctx` or `--llama-expert-cache` that fits (0173
  projects the cache's on-card bytes for a flag value without allocating).
- `/props`: `admission_tier` and `device_memory`.

**Numbers** (`measured-here`; 1.8.1 at 165 W (B60) / 220 W (B70), 1.8.4 uncapped (the default limit, 200 W on the
Arc Pro B60 / 275 W on the Arc Pro B70)):
- 1.8.1: every served configuration starts, the prediction within 106-172 MiB of the VRAM after the first request
  (the 27B agent on the B60 23,902 / 24,027 MiB, Flash-Next on the B70 26,122 / 26,294). Inkling 2 Mini on the B60 with
  the full-size SWA cache: 65,536 cells fit (23,459 / 23,585, a 60k needle answered), 131,072 refused (30,834).
  Flash-Next with a 40,000 MiB expert cache refused (53,627), `--llama-expert-cache 19107` suggested; that start
  measures 32,402 of the B70's 32,656 MiB after the first request (32,192 predicted).
- 1.8.4: Inkling 2 Mini with DSpark at 262,144 cells on the B60 in a fresh container refused (24,500 of 24,480 MiB);
  260,608 starts. A known limit since: with compute runtime 26.35 the driver holds about 341 MiB more than with
  26.27.

**Open, carried here:** a "runs" model served on a card is not on record (CHANGELOG 1.8.1). llama.cpp's `--fit` (the
pin `3e4dfa8`, `common/common.h:483-488`, `common/fit.cpp:373-460`: on by default, it lowers an unset context or
offload until the start fits the free memory with 1 GiB a device to spare) adjusts where arcint refuses and names
the value: the reference's mechanism, not built here; an operator question (`code`).

Related: [inkling2-mini-b60](inkling2-mini-b60.md), [swa-window-cache](swa-window-cache.md),
[flash-next-llama-engine](flash-next-llama-engine.md).
