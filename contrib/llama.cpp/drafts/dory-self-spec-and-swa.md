# Dory: Self-Speculative Loop Drafting & `last_loop` SWA Window Feasibility

Grounded in `src/core/dory.h`, `src/core/dory.cpp`, `contrib/llama.cpp/patches/0108-dory-looped-ngpt.patch`,
and `contrib/llama.cpp/patches/0118-dory-loops-per-context.patch`.

---

## 1. `--llama-swa-window` with `last_loop` — Feasibility

### Why it is currently refused
- `docs/llama-engine.md:816` and `README.md:651–652` refuse `--llama-swa-window` alongside
  `--llama-dory-kv last_loop` (forcing `per_loop` to get the `49,152 -> 12,720 MiB` SWA saving).
- Yet `0108:460–465` shows:
  ```cpp
  hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
  cache_layer.push_back(recurrent && recurrent_kv_cache_mode == "last_loop" ? p : il);
  ```
  Each physical recurrent layer `p` is still a **standard sliding-window layer** of width
  `hparams.n_swa`; `last_loop` simply maps every loop iteration's virtual layer `il` to the
  same physical KV cache slot `p`.

### Exact conditions to safely allow `--llama-swa-window` + `last_loop`
1. **Cell count:** the ring still holds `n_swa + n_ubatch` cells per physical KV layer `p` —
   identical to `per_loop`, just fewer physical layers (`n_input + n_recurrent + n_output`
   instead of `n_input + n_recurrent * n_loops + n_output`).
2. **Checkpoint semantics:** a checkpoint taken after loop `N` already stores only loop `N`'s
   overwritten KV for physical layer `p` in `last_loop` mode (with or without SWA windowing).
3. **Full-attention (`*`) layers:** Dory mixes `S` (SWA) and `*` (full attention) layers
   (`0108:430`). Only `S` layers shrink to `n_swa + n_ubatch`; `*` layers stay full `n_ctx`.
4. **Validation gate before lifting refusal in `src/config.cpp` / `src/core/dory.cpp`:**
   - Verify `llama_memory_seq_windows` / SWA wraparound on `last_loop` with a prompt > `2 * n_swa`.
   - Compare logits/answers against `last_loop` without `--llama-swa-window` (must be bit-identical
     inside `n_swa` and match after wraparound).

---

## 2. Self-Speculative Loop Drafting (Zero Extra Weights)

Because patch `0118` (`--llama-dory-max-loops`) already supports runtime loop-count switching
via `llama_set_dory_loops(ctx_, want)` on `last_loop` with low distribution shift
(`KL +0.001..+0.006` across `1<->4`, `contrib/llama.cpp/README.md:6973`), Dory can run
lossless self-speculation without loading a separate drafter model:

### Protocol (single lane, `last_loop`, `N = unit_loops >= 2`)
1. **Draft phase (`k` steps, `loops = 1`):**
   - Call `llama_set_dory_loops(ctx_, 1)` — **patch `0118` already guarantees the KV cache is
     not touched** (`include/llama.h:1229–1231`: *"The cache is not touched"*). It is only
     `arcint`'s cross-turn slot reuse policy (`dory_reuse()` in `src/core/dory.h:119`) that
     forces `DoryReuse::Reprefill` across separate requests.
   - Always restore `unit_loops` on exit/error (see `dory-self-spec-prototype.h`).
   - Decode `k` greedy tokens at `[pos0 .. pos0 + k - 1]`. Because `1`-loop writes only the
     draft tail `[pos0 .. pos0 + k - 1]` into the `last_loop` cache, positions `< pos0` remain
     untouched `N`-loop KV!
   - **Important caveat:** on recurrent attention layers (`p`), loop `1` reads the `N`-loop KV
     for `< pos0` and `1`-loop KV for `[pos0 .. pos0 + k - 1]`. Every draft token is verified
     by the `N`-loop target below, so **output distribution is strictly lossless** (exact `N`-loop
     target text).
2. **Rollback draft tail:**
   - `llama_memory_seq_rm(mem, seq, pos0, -1)` drops only the `1`-loop draft cells.
3. **Verify phase (`1 + k` tokens, `loops = N`):**
   - Switch back to `llama_set_dory_loops_keep_kv(ctx_, N)`.
   - Decode `[id_last, draft_0, ..., draft_{k-1}]` at `[pos0 .. pos0 + k]` with `all_logits = true`.
   - Run the existing `walk_verify()` (`src/exec/verify_walk.h`) and `spec_round_commit()`.
   - `llama_memory_seq_rm(mem, seq, have.size(), -1)` drops the rejected tail.

### Expected payoff & break-even
- Draft cost per token is roughly `1 / N` of a full `N`-loop step (for `N = 4`, ~4× cheaper).
- Self-speculation wins whenever `draft_time(k, 1) + verify_time(1+k, N) < (1 + E[accepted]) * decode_time(1, N)`.
- Note: full `1`-loop vs `4`-loop KL was measured in `0118` at `0.0045` (`98.6%` agreement for `4->2`);
  expect higher acceptance on `2->4` than `1->4`. Sweep `draft_loops in {1, 2}` and `k in {2, 3, 4}` on B70.
