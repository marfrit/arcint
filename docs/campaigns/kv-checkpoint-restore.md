# kv-checkpoint-restore — conversation state kept between requests and across a restart

**Open: across a restart.** In process on the libllama engine since 2026-10-05; for a sliding-window cache at q8_0 /
q4_0 K/V on OpenCL refused in 1.8.1 and 1.8.2 and restored since 1.8.3 (patch 0209); writes into a split q8_0 / q4_0
tensor performed since 1.8.4 (0230, 0231). Lever 7 of `research-reference-audit.md` §4.

## Charter

An agent that re-sends a long history continues from saved conversation state (the KV, a hybrid model's recurrent
state, the sliding window) instead of prefilling it again: in process, and from disk after a server restart. The
prefix match itself, and the causes of a lost prefix between turns, are [turn-prefix-reuse](turn-prefix-reuse.md).

## Reference to follow

| reference | mechanism | arcint | class |
|---|---|---|---|
| llama.cpp, the pin (`3e4dfa8`): `tools/server/server-context.cpp:2542-2605` (save, eviction, supersede), `:4016-4085` (where), `:3698-3787` (restore); defaults `common/common.h:639-641` | context checkpoints: the partial state at the last user message, at a user message past the step, and 4 + n_ubatch and 4 tokens before the prompt's end; 32 a slot, step 8,192 | built, two deviations named in `docs/llama-engine.md` | `code` |
| the pin's prompt cache: `common/common.h:642` (`--cache-ram`, 8,192 MiB), `tools/server/server-task.cpp:1714-1880`, `server-context.cpp:308-336`, `:1785-1808` | a slot that takes another conversation moves its whole state, drafter state and checkpoints to host RAM; a later request restores the entry with the best shared prefix | not built (Open) | `code` |
| the pin's slot files: `common/arg.cpp:3635` (`--slot-save-path`), `server-context.cpp:5306-5330` (`POST /slots/{id}?action=save\|restore`), `:2909-3020`, `:2607-2733` | the slot's tokens and state in a file, the checkpoints appended (a recurrent state cannot be rewound); a restore checks the tokens against the vocabulary and the slot's context | not built (Open) | `code` |
| Strata (`5f0ae5b5`), in RAM: `include/strata/core/conversation_cache.hpp:257`, `src/program/generate.cpp:1113-1114`, `docs/DETAILS.md:715-777` | up to 6 checkpoints in RAM, the system-prompt one kept; parked conversations under a budget from the free RAM, up to 8,192 MiB; the image carries the attention KV with the QSA indexer state and the recurrent state; reuse needs equal tokens, the image's identity and the same steering mode; validated before restore (`conversation_kv_validate`, `conversation_snapshot.hpp:24`) | not built (Open) | `code` |
| Strata, on disk: `include/strata/core/conversation_file.hpp:25-90`, `:162-234`, `serve/server.py:3017`, `docs/DETAILS.md:779-820` | a conversation file bound to an identity (the model files sampled by size and first and last MiB, engine version, backend, KV type, context, RoPE, control vectors), refused before its payload is parsed; the deepest checkpoint only; about 1.2 GB for a 63K-token conversation | not built (Open) | `code`; size `paper` |
| Infernix (`b741710c`): `docs/maintainer/hybrid-prefix-cache-spec.md:384-425`, `src/models/qwen3_5/program/prefix/hybrid_cache.h:83` | the host tier (64-token KV blocks, recurrent snapshots) saved at an orderly stop and loaded at start when its fingerprint matches (artifact path, size and time, KV storage, speculative backend, RoPE, the binary's build id) | not built (Open) | `code` |
| inferzero (`39e8d1a`): `tools/server_cache.h:55-62`, `:390-420`; `tools/server.cpp:1112`, `:1129` | on disk: the state after a client's system prompt, and saved conversations, each under a size cap | not built (Open) | `code` |
| FreeToken (`ba31db2`): `python/freetoken/kvcache/hybrid_radix_cache.py:55-76` | a radix prefix cache with a recurrent snapshot per node, in memory; no file found | in memory | `code` |
| NInfer (`64d10fbf`): `src/models/common/qwen/prefix_identity.h:22`, `:46-47`, `:55` | a resident prefix compared token by token; no file found in `src/serve` | in memory | `code` |

Strata's tests: `tools/conversation_cache_parity.py`, `conversation_cache_isolation.py`, `conversation_cache_soak.py`,
`conversation_restore_speed.py` (`code`). Its write-up names parked conversations the largest single gain for agents
(§7(a), `paper`).

## Gate

- **In process** (met at q8_0 / q4_0 in 1.8.3, below): the restored state reads back byte-equal; the continuation
  passes the answer-level bar (`CLAUDE.md`) against a full re-read; the restore's wall time is below the prefill it
  replaces; a build that cannot write the bytes back refuses instead of restoring.
- **Across a restart** (open): a conversation of tens of thousands of tokens restored into a fresh process passes the
  answer-level bar against a cold prefill; the restore's wall time is below that prefill, per card and precision; a
  file written under another artifact hash, precision, block size, device or runtime is refused at load, each field
  red first.

## Current state

Card rows are from the Arc Pro B60 unless named. The 2026-10-05 rows: cap not recorded. The 1.8.1-1.8.4 rows: at
165 W (B60) / 220 W (B70).

### In process (libllama engine)

- **Where and what** (`code`, `src/exec/backend_llama.cpp:2989-3161`): the pin's rule above, per lane. A checkpoint is
  the `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` state (a hybrid or recurrent model's recurrent part, and the sliding window
  when `--llama-swa-window` sizes it, the default for Inkling 2 Mini on `development`) in host memory, with the
  drafter's carried state (MTP's row, DFlash2's window, DSpark's; a DSpark state that does not come back is warned and
  counted). A request resumes from the newest at or below the shared prefix, then trims the attention KV;
  `cache_prompt: false` never resumes.
- **Which models** (`code`, `:1251-1262`): hybrid, recurrent, and a window-sized SWA cache. An explicit
  `--llama-checkpoints` above 0 on any other model is refused at start (1.6.0); the default of 32 is not a request and
  keeps none there (`code`, `checkpoints_refusal`, `src/core/admission.cpp:82`). A window checkpoint no larger than an
  empty lane's state is dropped with one warning. The bytes are allocated, not zero-filled (1.7.0).
- **Measured** (`measured-here`, 2026-10-05, a 24.3k-token conversation, temperature 0): a thinking follow-up's
  prefill 38.75 -> 0.61 s on the dense 27B (Arc Pro B60, MTP 5, q8_0 KV) and 34.06 -> 0.54 s on the coder (Arc A770,
  MTP 4, q8_0:q4_0); taking them cost 39.05 -> 39.89 s on the first turn. A checkpoint is 149.6 MiB (dense 27B) and
  62.8 MiB (coder); a full Inkling 2 Mini window at f16 163.7 MiB (`measured-here`, CPU, 2026-11-22).

### q8_0 / q4_0 K/V with a sliding window

- **The defect** (1.8.0-1.8.2, `code`): the restore writes cells through views of the K / V tensors, and the pin's
  OpenCL q8_0 / q4_0 write returned on any view. Positions came back, bytes did not: Inkling 2 Mini at q8_0 could
  attend stale K/V for up to 1,024 positions after a resume, and Dory1.0-4B with `--llama-swa-window` too.
- **1.8.1 and 1.8.2** refused it: no checkpoints at such a start, and a changed earlier turn re-read its prompt (about
  1,067 t/s at the Inkling unit's settings, `measured-here`).
- **1.8.3, patch 0209** writes through a view of a plain non-weights q8_0 / q4_0 tensor; the generic and bf16 writes
  add the view offset, so a restore into a KV stream other than the first lands in its own rows. arcint's configure
  looks for 0209's marker in the llama tree (`ARCINT_LLAMA_KV_VIEW_WRITES`) and re-runs when that file changes; a
  build without it keeps 1.8.1's refusal and says so at load. `ARCINT_ASSUME_KV_VIEW_WRITES` is the red-case build:
  `/props` `build.red_case` names it, and the packaging refuses it.
- **Evidence** (`measured-here`, 2026-11-25): the op test red 34 of 64, green 64 of 64. The exact arms at q8_0 K /
  q4_0 V: without 0209 65.1 M / 79.1 M differing bytes and 129 of 129 differing logit rows; with it 0 bytes. With the
  key split forced to one, 1 of 129 rows differs (the decode row); at the default split every row differs by
  rounding, because the restore puts the window in other cells and the card's FA splits keys by cell. Served at about
  40k tokens (q8_0:q8_0): the read-back equal, KL against a full re-read 0.0010-0.0033 nats against a bar of 0.0317,
  argmax 100 %, the answers right, the restore 23-29 ms against a 45.5 s re-read, the checkpoint 88.7 MiB.
- **`/props` `checkpoints`** (1.8.3): `on`, `off`, or `off: <reason>` only where the refusal took checkpoints away.

### Writes into a split q8_0 / q4_0 tensor (1.8.4)

The pin's OpenCL backend splits a q8_0 / q4_0 tensor into a scale plane and a quant plane on a whole write, in any
buffer. Patch 0230 refuses a partial write that would go to that conversion (it read past the caller's data). Patch
0231 writes a whole-block range, a view or a second whole write of a split non-weights base into its planes
(`REFUSE_ALIGN` otherwise), never converts a split base again, and erases a re-initialised base from both split sets;
in a weights buffer a view or partial write stays refused. No served path made either write (`code`). CPU route
tables 8 of 8 and 27 of 27, red builds 4 of 8 and 13 of 27; on the card (`measured-here`) `test-opencl-kv-view-write`
88 of 88, the exact arms 0 differing bytes, the op suite's failing set the 157 known, and the served models (Flash-Next
on the Arc Pro B70) load and answer right.

### Across a restart

Nothing is written. Checkpoints and the lane's KV live in the process. arcint's `GET /slots` reports slot state only
(id, lane, `n_ctx`, `is_processing`, `n_cache`, the request id) and saves nothing (`src/api/slots.h`, `code`).

## Open

- **Across a restart** (the charter): the references' mechanism (the pin's slot files with their checkpoints,
  Strata's bound conversation files, Infernix's host-tier file), not built here; an operator question. Price
  (`inferred`): per saved conversation, the lane's KV at its depth plus one checkpoint (88.7-163.7 MiB measured above)
  on disk, and a file identity carrying the gate's tuple. The reference's own figure for the sum is about 1.2 GB for a
  63K-token conversation (Strata, `paper`). Against that, a 40k-token Inkling prompt re-read takes
  45.5 s (`measured-here`).
- **Parking across conversations**: the pin's `--cache-ram` and Strata's parked conversations, not built here; an
  operator question. Today a lane keeps one history, so a lane that serves another conversation in between re-reads
  the first one's prompt (`code`, `kv_prefix_common`). Price (`inferred`): host RAM up to a cap (the pin's default
  8,192 MiB) and a copy of the lane's state at each switch.
- **The weights-only rule** for the split conversion (promised in 1.8.1, not delivered): a whole write into any
  non-weights q8_0 / q4_0 tensor still converts it. arcint's trimmed draft head relies on that
  (`src/exec/llama_spec.cpp:257-266`: a buffer with no weights usage, written whole, then a matmul operand, `code`).
  So do the pin's LoRA adapters (`src/llama-adapter.cpp:392`, `:413`: no weights usage set, written whole, `code`) and
  test-backend-ops' sources, which sit in a plain buffer and are set whole (`inferred`, from a reading of the series).
  A rule keyed on the buffer's usage would leave them plain where the matmul arms expect the split; 0231 took the
  other way. Whether the rule is still wanted is an operator question.
- **The IQ4_NL split set** keeps the stale-entry exposure 0231 removed for q8_0 / q4_0 (0231's review, `code`). A
  reading of the series found no served path that re-initialises an IQ4_NL tensor inside a live buffer (`inferred`);
  the erase is a follow-up.
- **More than one KV stream**: 0209's fix is proven by its op test only (views at non-zero offsets); no served run
  with `--parallel` 2 or more on a sliding-window model.
- **DeepSeek4** reports `n_swa` 0 although its cache is sliding-window and hybrid; the build refusal and the
  window-sized cache key on `n_swa`, so neither covers it (`code`). Tier "runs", not served here.
- **The Arc Pro B70** has no restore row.

## Where it lives

- `development`: CHANGELOG 1.8.1 ("Fixed by refusal", known limits), 1.8.3 (checkpoints again, `/props`), 1.8.4
  (0230, 0231); `contrib/llama.cpp/README.md` sections 0153, 0209, 0230, 0231; `docs/llama-engine.md` "Context
  checkpoints"; README known limits.
- Code: `src/exec/backend_llama.cpp` (`Checkpoint`, `prefill_locked`, `save_ckpt_locked`, `restore_ckpt_locked`, the
  load decision); `src/core/swa_window.h`; `CMakeLists.txt` (the 0209 scan, the red-case option);
  `src/api/handlers.cpp`; `contrib/packaging/arcint/build-deb.sh`; `src/config.h`.
- Tests: `tests/test_swa_window.cpp`, `tests/test_props.cpp`, `tools/swa_ckpt_probe.cpp`; in the llama tree
  `tests/test-opencl-kv-view-write.cpp` (0209, 0231); `contrib/refkernels/soa-route/soa_route_test.cpp`.
- The retired OpenVINO engine's prefix cache and its tier rule: this document at 44b7a8fc.
- Related: [turn-prefix-reuse](turn-prefix-reuse.md), [inkling2-mini-b60](inkling2-mini-b60.md),
  [inkling2-dspark](inkling2-dspark.md).
