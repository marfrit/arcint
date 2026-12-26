# arcint 2.0.0 — release notes (DRAFT)

Status: draft for the 2.0.0 release, prepared on `feat/tq465-release-prep`
(TQ #465). The version bump itself (`CMakeLists.txt` `project(arcint
VERSION …)`, `contrib/packaging/arcint/debian/changelog`, the tag) is the
release commit's job, as it was for 1.9.7. The feature range is
`git log origin/main..b3152b88` — 24 commits, the base this branch carries
(#446, #448, #449, #450, #451, #457, #460, #470 included) — plus the
release-prep commits of this branch, summarized under "Release prep".

**No measured number in this document is final.** The card-window gates that
produce them are queued in `tools/verify_2_0_0_card_window.py` and marked
**TBD** below until the B60/B70 window runs; the run's `manifest.json` is the
record. This follows CHANGELOG.md's rule: every number there was measured.

## What 2.0.0 is

The release of the looped and hybrid-generation model family on Intel Arc
Xe2: three new served architectures (Dory 2.0, Neutrino-2, Nanbeige 4.3-3B),
the OpenCL kernel and lever work behind them, the drafter/serving upgrades
that rode in with the 1.9.x series, and the release-prep tooling (quantization
audit, card-window harness, `qfndev` retirement).

## New architectures, served

- **Dory 2.0** (arch `dory2`, the looped nGPT/GDN hybrid; NVIDIA-Nemotron-Labs
  Dory2.0-4B): core patches 0614 (rectangular GDN states) and 0615 (dory2
  arch + dynamic loops) `0dc466f2`; serving — admission, hybrid KV+GDP
  sizing, CLI/`/props` and per-request loop routing `64806a78` (TQ #448/#450/
  #451); the Intel Xe2 rect-GDN kernels (S_K=64, S_V=32) and the sin/cos
  unary `e11a719e` (patch 0619). Dynamic loops 1-4 per request
  (`--llama-dory-loops`), `per_loop`/`last_loop` recurrent KV
  (`--llama-dory-kv`), TQ #449's CPU-verified bit-exactness of dynamic vs
  static loop counts in both modes.
- **Neutrino-2** (arch `inkling2_loop` + FV51 trellis quantization): FV51
  quant types, ggml/llama CPU support, lossless converter, spec & tests
  `4ceee248` (patches 0616/0617, TQ #457); serving layer — admission, KV
  sizing, chat template, effort/budget, tool calls, `/props` `b3152b88`
  (TQ #461). The OpenCL FV51 kernels (TQ #458) and the EAGLE-3 drafter
  (TQ #459) are **in flight, not in this range**; the harness marks their
  legs OWED until they land.
- **Nanbeige 4.3-3B** (the looped-trunk arch): port, KV sizing and serving
  `7d38a912` + reference fix `64a9842e` (patch 0618, TQ #470).

## OpenCL Xe2 kernels and levers

- Rect-GDN Intel kernels and the sin/cos unary for Dory 2.0 (0619)
  `e11a719e`.
- Q8_0 2D GEMM: row cap raised to 32,768 (the dense 6656×19968 FFN), `m`
  named on both DOWNGRADE lines, F32MM-TAKEN once a process (0a413e8c,
  TQ #446; patches 0220/0570).
- arcwell direct NVMe→VRAM P2P DMA loader and expert-cache fill (0605)
  `af81bc2e`.

## Drafter and serving upgrades

- Fused 16-lane DFlash2 grouped causal conv (0613) and the lossless CPU
  4-gram copy-lookup drafter `88611b6e` (TQ #466's building blocks; the
  served A/B itself is the card window's `drafter` suite).
- MTP: the draft head's top-1 probability is one row a token `f83e1195`;
  the min-p stop decided in the draft head's graph `bb9ca040`
  (ARCINT_MTP_MIN_P_DEV); the greedy verify's reduction on the device
  `efac6624` (ARCINT_VERIFY_WALK_DEV); the masked argmax of a logits row
  `502fc16f` (0612, ARCINT_MASK_DEV); the MTP S(N) curve recipe for a card
  window `4f39daa4` (`tools/card_mtp_curve.sh` + gate).
- MuseGlimmer chat dialect: to=self reasoning, ATEM tool calls, minja
  support `82a2af80`.
- Hygiene: 0612 patch context refreshed after 0606 `4df2f66b`; the six
  residual lever-gate decoys of TQ #367 closed `63a897a8`; README/docs
  condensed `a7d5cad2`; the 0590-0612 patch row merged
  `eae7ebe2`; glass-box stack mission linked `fa231dfc`.

## Release prep (this branch, TQ #465)

- **`qfndev` retired** at the tag `qfndev-history` (`d71c7ba1`, the tip of
  `origin/qfndev`); the branch model is `main` + `development`. Citations
  moved from "(on the `qfndev` branch)" to "(on tag `qfndev-history`)"
  across `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, `DESIGN.md`, `docs/`
  and five comment-only C++ files. Audit trail and the operator's push/delete
  steps: `docs/qfndev-retirement.md`.
- **Dory 2.0 quantization precision audit** (`docs/quant-dory2-audit.md`) +
  **`tools/quantize_dory2.sh`**: `llama-quantize` carries no dory2 rule — it
  keeps the 1-D tensors and `ssm_conv1d.weight` at source type and quantizes
  the loop-control and recurrent-state matrices to the file type. The helper
  keeps that set (~409 M params on the 4B file) at f16 through
  `--tensor-type` (clean CLI, no llama.cpp patch), with a post-run header
  verify. Feeds TQ #453's CPU prep.
- **Unified card-window harness** `tools/verify_2_0_0_card_window.py`
  (+ `tests/python/test_verify_2_0_0_card_window.py`): the 16 legs of the
  queued 2.0.0 checks across five suites (`q8gemm`, `dory2`, `neutrino2`,
  `nanbeige`, `drafter`), SOP-compliant (seat grant, PCI-id card identity,
  sampler + 4 GiB watchdog, hard timeouts, pid sweep), `--dry-run` plan
  mode, per-suite `--only` selectors, `manifest.json` record. Ready-to-install
  unit templates: `contrib/systemd/arcint-dory2.service`,
  `contrib/systemd/arcint-neutrino2.service` (README table updated; nothing
  installed by this prep).
- **Patch-series bookkeeping**: `contrib/llama.cpp/README.md` synced to the
  actual series — 434 patches, incremental `0097`–`0619` (422), the
  `0590`–`0619` row at 25.

## Card-window gate slots (TBD until measured)

All run through `tools/verify_2_0_0_card_window.py` on a B60/B70 window
(`--seat` required; the SOP is the script's). Status column: **TBD** until
the window runs; the harness exits 3 (incomplete) while any leg is OWED.

| TQ | gate | suite / legs | status |
|---|---|---|---|
| #446 | Q8_0 2D GEMM at the 32,768 cap: one TAKEN a process, q8_0 DOWNGRADE only above the cap with `m` named, no not-built | `q8gemm.ops`, `q8gemm.served` | TBD |
| #448/#450 | GATED_DELTA_NET + SIN/COS op cases; served BF16 at k=1,2,4 per_loop and k=4 last_loop: answers, t/s, zero DOWNGRADE | `dory2.ops`, `dory2.serve-*` | TBD |
| #453 | KL/logit parity of each quantized arm vs BF16 across k and mode, mean KLD ≤ 0.03 nats | `dory2.kl` | TBD (needs the #453 quant arms via `tools/quantize_dory2.sh`) |
| #458 | FV51 op cases on the card | `neutrino2.ops` | TBD (OWED until #458's build) |
| #459 | EAGLE-3 drafter serving smoke; acceptance line TBD until #459's log format | `neutrino2.draft` | TBD (OWED until #459 lands) |
| #461 | Neutrino-2 served smoke + 32K/131K needle + sustained t/s + zero DOWNGRADE | `neutrino2.serve`, `neutrino2.needle` | TBD |
| #466 | test-dflash2-conv twin parity (TAKEN path=sg16) + the external nanowire.sh A/B | `drafter.dflash2-conv`, `drafter.nanowire` | TBD |
| #470 | Nanbeige 4.3-3B Q8_0 served smoke + KL vs BF16 ≤ 0.03 nats | `nanbeige.serve`, `nanbeige.kl` | TBD |

Measured numbers to fill in after the window (per CHANGELOG's rule, none of
these is written here until measured): Dory 2.0 prefill/decode t/s at
k=1,2,4 and peak VRAM; Neutrino-2 needle answers and sustained t/s; Nanbeige
parity margins; the q8-2d served-shape numbers; the drafter A/B deltas.

## Upgrade notes

- Runtime dependency unchanged since 0.8.0: llama.cpp at the recipe's pin
  (`74e7f44`) with `contrib/llama.cpp/patches` applied (now 434), compiled
  into arcint; the host needs the OpenCL ICD loader and Intel's compute
  runtime.
- The `qfndev` branch is retired; tooling that fetched `origin/qfndev` must
  read the tag `qfndev-history` instead (`docs/qfndev-retirement.md` §2).
- The two new systemd unit templates are examples for the 2.0.0 models; they
  install as user units per `contrib/systemd/README.md`, and their measured
  numbers stay TBD until the window.