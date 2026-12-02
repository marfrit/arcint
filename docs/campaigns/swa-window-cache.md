# swa-window-cache — a sliding-window model's windowed layers cached at the window, not at the context

**Open.** `--llama-swa-window` (patch 0153, `src/core/swa_window.h`, on `development`) gives the sliding-window
layers a cache of the window plus a ubatch and resumes from a context checkpoint where a cut falls below it; since the
defaults entry toward 1.8.5 it is Inkling 2 Mini's default. Open: card rows for Dory1.0-4B and Gemma 4 E4B, a
default for any other sliding-window model (the reference's default; an operator question), and the cause of each
restore in served agent runs.

## Charter

The library's default context sizes every sliding-window (SWA) layer's cache to the whole context. At depth those
layers then hold, and their attention runs over, keys that the window masks out, and the cache takes card memory a
window never reads: on the Arc Pro B60 the full-size cache limited the 1.8.0 Inkling unit to 49,152 tokens. This
campaign owns the window-sized cache: the switch and its per-model default, the rule that keeps a prefix cut exact,
and the evidence that answers stay right while memory falls and decode at depth rises. Storing and restoring a
checkpoint is [kv-checkpoint-restore](kv-checkpoint-restore.md); finding the previous turn's prefix is
[turn-prefix-reuse](turn-prefix-reuse.md).

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| llama.cpp, the pin `3e4dfa8`: `common/common.h:579` (`swa_full = false`), `src/llama-kv-cache-iswa.cpp:73-81` (the size), `tools/server/server-context.cpp:3698` (`pos_min_thold`), `:3750-3795` (the checkpoint search, else "forcing full prompt re-processing"), `:3897-3902` (checkpoints for an SWA model), `common/common.h:639`, `:641` (32 a slot, 8,192 apart) | llama-server runs every SWA model on the window-sized cache, `GGML_PAD(min(size, n_swa + n_ubatch), 256)` cells, and takes context checkpoints for it; a cut whose retained history starts above `pos_next - n_swa` resumes from the newest checkpoint below that, else re-reads the prompt. The library's own `llama_context_default_params` keeps `swa_full = true` (`src/llama-context.cpp:3976`, `:4011`) | the same cache (`swa_full = false`) and the same checkpoint places and defaults (32, 8,192); the cut tested against the SWA cache's own oldest position through 0153 instead of the server's `pos_min` / `pos_max` pair (`docs/llama-engine.md`, its two deviations); on by default for Inkling 2 Mini only (Open) | `code` |
| FreeToken `ba31db2`: `python/freetoken/kvcache/swa_radix_cache.py:1-19`, `:88` (`match_prefix`); `hybrid_swa_pool.py:174` (`free_swa`), `:408-418` (the pool's size); `engine/config.py:100` (`swa_full_tokens_ratio = 0.2`) | a separate SWA page pool, by default 0.2 of the full pool's tokens (with a concurrency floor); a token's SWA KV is freed when it slides out of the window and its radix node becomes a tombstone; a cached prefix is reusable for the SWA layers up to the deepest node with a window of live tokens behind it (sglang's `SWARadixCache`) | one window a lane plus its checkpoints; a pool that keeps windows at many cached prefixes is the reference's mechanism, not built here (Open) | `code` |
| the vLLM XPU Inkling port `6b71b909` over trellis-serve `8f8e2fcc`, as [research-exl3-dspark-inkling](research-exl3-dspark-inkling.md) records it: `ring_prefix.py:4-45`, `vllm_model.py:248-298`; `xpu/exl3xpu/inkling2/sgl_model.py:33` | SWA K/V and the conv history in rings of 1,024 + 64 and 64 positions indexed by position; a prefix hit only within 32 positions of the live frontier or of a snapshot taken after the last prompt chunk | the window-sized cache with checkpoint resume; the ring's position-indexed write, which makes a speculative rollback free, is not built here (Open) | `code` |

## Gate

- **Answers right.** A resume from a checkpoint passes the answer-level bar of `CLAUDE.md` against a full prefill of
  the same prompt, per model; the cut without the rule (trim only) is the red case and must fail
  (`tools/swa_ckpt_probe.cpp`, `tests/test_swa_window.cpp`). On the card the window on against off, KL against the
  CPU base on the served configuration.
- **Memory.** The SWA layers hold `n_swa + n_ubatch` cells; a context the full-size cache cannot start on the card
  starts.
- **Speed, per phase.** Decode at depth on the served configuration rises; prefill does not fall beyond the
  run-to-run spread.
- **Prefix reuse.** The share of prompt tokens re-read in served agent runs, with each restore's cause named
  (the window rule or the recurrent part's refusal).
- A default for a model needs that model's card row.

## Current state

The CPU rows are the recipe host's 8-thread CPU build at f16 KV (2026-11-22). The 1.8.0 and 1.8.1 card rows are on
the Arc Pro B60 at 165 W, Inkling 2 Mini, q8_0 KV. The default row toward 1.8.5 is on the
Arc Pro B60 uncapped (the default limit, 200 W on the Arc Pro B60 / 275 W on the Arc Pro B70), the served
configuration, K q8_0 / V q4_0, ubatch 1,024.

### The mechanism (`code`, on `development`)

- The switch sets `swa_full = false`; the SWA layers keep `n_swa + n_ubatch` cells, padded to 256 (the pin's
  formula above).
- The pin's `seq_rm` on such a cache succeeds and drops the cells from the cut on, so a cut below the retained window
  would leave a hole under the next query's window. 0153 adds `llama_memory_attn_seq_pos_min`: the SWA cache's own
  oldest position (a hybrid memory's `seq_pos_min` is the max over its parts, and the recurrent cell sits at the
  newest position).
- `swa_window_trim_complete`: a cut to `common` is exact when that oldest position is at or below
  `common - n_swa + 1` (clamped at 0). Otherwise the lane resumes from the newest checkpoint at or below `common`
  and prefills from it; with none it clears. Both prefill paths ask it, the plain one and the drafting one
  (`src/exec/backend_llama.cpp`, `generate` and the speculative walk).
- The checkpoint's `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` state carries the SWA cells at the pin, so no state format
  changed; a window-sized SWA cache counts as memory that can be snapshotted, so `--llama-checkpoints` works on an
  SWA model that is neither hybrid nor recurrent (`backend_llama.cpp`, `can_snapshot`).
- Three states: unset, the model's default (`swa_window_model_default`: `inkling2`, `inkling2_loop`);
  `--llama-swa-window`; `--no-llama-swa-window`. The load line names who decided. On a model without SWA layers the
  flag warns and changes nothing.
- Dory's `--llama-dory-kv last_loop` is refused with the explicit flag only (`swa_window_dory_refused`): that
  mode's prefill depends on where its chunk boundaries fall, so a resume cannot be held to the same logits.
- A build against a llama.cpp tree without 0153 fails at configure.

### Measured

| row | figure | conditions | class |
|---|---|---|---|
| SWA cache at 131,072 cells | Inkling 2 Mini 24,576 -> 4,336 MiB; Dory1.0-4B `per_loop` 49,152 -> 12,720; Gemma 4 E4B 7,168 -> 2,088 | CPU, f16 | `measured-here` |
| SWA cache at 262,144 cells | Inkling 2 Mini 19,968 -> 3,426 MiB | CPU, q8_0:q4_0 | `measured-here` |
| one full-window checkpoint | 163.7 (Inkling) / 288.0 (Dory) / 20.0 (Gemma 4 E4B) MiB | CPU, f16 | `measured-here` |
| resume against a full prefill (`swa_ckpt_probe`) | same top token in every arm; mean KL Inkling 0.001496, Dory `per_loop` 0.011592, Gemma 4 E4B 0.022537, inside the bar; the batch-shape floor 0 for each. Trim only (red): Dory 5.887903, Gemma 22.814130, top token differs; skipped on Inkling (its recurrent part refuses the trim) | CPU, f16 | `measured-here` |
| Dory `last_loop` floor | the same prompt in another ubatch split 0.026827 nats; why the flag refuses it | CPU, f16 | `measured-here` |
| depth 16,384, llama-bench, one repetition | Gemma 4 E4B pp 48.33 -> 61.56 t/s (+27 %), tg64 8.67 -> 12.56 (+45 %); Inkling pp 18.79 -> 19.87, tg16 7.34 -> 7.94 (weight-bound on the CPU, no separable effect) | CPU, f16 | `measured-here` |
| the full-size cache in 1.8.0 | about 99.6 KB of KV a token at q8_0: the B60 unit at 49,152 tokens; served decode after a 15,790-token prompt 20.5 t/s (q8_0) / 24.3 (f16) against llama-bench's 30.4 / 31.9 at 16,384 with the window | Arc Pro B60 at 165 W | `measured-here` |
| the window, 1.8.1 | 49,152 cells: VRAM 21,334 -> 17,382 MiB; decode after the 15,790-token prompt 20.6 -> 30.5 t/s (+48 %), prefill 333 -> 370; 131,072 and 262,144 cells: decode 30.4, needles at 120k and 250k right; 262,144: 20,918 MiB after load, 22,031 after the needle | Arc Pro B60 at 165 W, served | `measured-here` |
| the spill guard's rows, 1.8.1 | the full-size cache at 65,536 cells fits (23,459 MiB predicted, 23,585 measured); at 131,072 it is refused (30,834) | Arc Pro B60 at 165 W | `measured-here` |
| the default, toward 1.8.5 (window on minus off) | KL against the CPU base 0.00000 nats / 0.00 pt at 2,048 tokens, -0.00017 / +0.06 at 32,768; prefill at 32k 1,048 against 956 t/s (+9.6 %, both at 36,864 cells: without the window 262,144 cells do not start on the card); time per verify step at 32k -36 % | Arc Pro B60 uncapped, served, DSpark width 3, greedy, two alternating pairs an arm | `measured-here` |
| two served agent runs (219 requests, prompts 19.6k to 128k tokens) | one full prefill each (the first request), 212 appends, 0 exact trims, 5 checkpoint restores (19-23 ms, 68.7 MiB at q8_0:q4_0; each re-read 1,156-4,291 tokens); prompt tokens re-read 0.91 % and 1.53 % of each run's; the restores' re-read cost bounded above by 22.8 s of 270 s of prefill wall, below by 0. At most 4,291 tokens each at the 1,048 t/s of the 32k prefill row, the five re-read in about 20.5 s or less (`inferred`) | Arc Pro B60, Inkling 2 Mini with DSpark on the served configuration; cap not recorded | `measured-here` |

The last row's cause is not separated: Inkling 2 Mini is hybrid, and the pin's hybrid `seq_rm` asks the recurrent
part first (`src/llama-memory-hybrid-iswa.cpp:148-154`), which rolls back a bounded number of tokens, so a diverging
turn restores without the window too. Two of the five restores cut back 63 and 78 tokens (`measured-here`, the same two runs), inside the window
rule's exact range, which points to the recurrent part (`inferred`).

### Open

- **Card rows for Dory1.0-4B and Gemma 4 E4B** with the flag: none on record (CHANGELOG 1.8.1).
- **A default for every sliding-window model**, as llama-server has: the reference's mechanism, not built here; an
  operator question. Priced from the CPU rows (`inferred`): Gemma 4 E4B's cache at 131,072 cells 7,168 -> 2,088 MiB
  and its CPU decode at 16k +45 %; Dory `per_loop` 49,152 -> 12,720 MiB. A Dory default would also need a rule for
  `last_loop`, which today is refused only with the explicit flag (`code`).
- **FreeToken's SWA pool** (windows kept at many cached prefixes, 0.2 of the full pool by default): the reference's
  mechanism, not built here; an operator question. Priced (`inferred`): what it can save is at most the restores'
  re-reads, the upper bound of 22.8 s of 270 s of prefill wall in the two runs above (about 20.5 s by the five
  restores' sizes), and as little as nothing where the recurrent
  part forces the restore anyway; its memory is the pool beside the window.
- **The ring's position-indexed write** of the vLLM port (a speculative rollback without a copy): the reference's
  mechanism, not built here; an operator question. Not priced: no measured rollback cost on record for arcint's
  drafters ([inkling2-dspark](inkling2-dspark.md)).
- **Each restore's cause.** A log line a trimmed request (the shared prefix, the lane's length, the attention
  `pos_min`, the rule's answer, whether `seq_rm` refused, the checkpoint taken) would separate the window's restores
  from the recurrent part's.

## Where it lives

- On `development`: `src/core/swa_window.h` (the rule, the refusal for a build without 0209, `/props`
  `checkpoints`, the three states and the per-model default); `src/config.h` / `src/config.cpp`
  (`--llama-swa-window`, `--no-llama-swa-window`); `src/exec/backend_llama.cpp` (the load line, `can_snapshot`, the
  two prefill paths); `contrib/llama.cpp/patches/0153` with its README section (the CPU record above);
  `docs/llama-engine.md` ("The window-sized SWA cache"); README "Running".
- Tests: `tests/test_swa_window.cpp` (red 4 of 7 on the old always-true rule), `tests/test_swa_window_default.cpp`,
  `tests/python/test_swa_window_default_sites.py`; the probe `tools/swa_ckpt_probe.cpp`.
- CHANGELOG: 1.8.1 ("`--llama-swa-window`"), toward 1.8.5 ("Inkling 2 Mini: the code defaults are the production
  unit's").
- Related: [kv-checkpoint-restore](kv-checkpoint-restore.md), [turn-prefix-reuse](turn-prefix-reuse.md),
  [inkling2-mini-b60](inkling2-mini-b60.md), [research-exl3-dspark-inkling](research-exl3-dspark-inkling.md).
