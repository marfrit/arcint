# DFlash2 & DSpark Draft-Side Host-Pull Elimination Plan

Grounded in `src/exec/dflash_walk.h`, `src/exec/llama_dflash.cpp:407–416`,
`src/exec/dspark_ring.h`, and `src/exec/llama_dspark.cpp:418, 606`.

---

## 1. DFlash2: Eliminate the Full Lattice Pull (`llama_get_embeddings_nextn`)

### What happens today
- `LlamaDflash::inject()` is **already** device-to-device when `ARCINT_DFLASH_FEAT_DEV=1`
  (default `1`, via `llama_batch_ext_add_embd_row`).
- `LlamaDflash::draft()` (`src/exec/llama_dflash.cpp:407–416`) still calls
  `llama_get_embeddings_nextn(ctx_dft_)` to pull the full `[n_block, n_embd_dec]` float
  lattice to host every draft round just so `dflash_walk()` (`src/exec/dflash_walk.h:34–55`)
  can run a tiny greedy chain over `top_k + top_k^2` floats per row.

### Device-side replacement (`kernel_dflash_walk`)
One single-sub-group (`SG=16` or `1` thread/lane per `k <= 32`) OpenCL kernel launched
right behind the drafter decode:
```c
// Inputs:
//   lattice: [n_rows, stride] f32 (row[0..k) = candidate ids as float,
//            row[k + pred*k .. k + pred*k + k) = transition scores)
//   top_k, p_min, n_max, n_rows, stride
// Output:
//   out_ids: [n_max] int32_t, out_count: [1] int32_t
//
// Logic (exact match to dflash_walk.h):
//   pred = 0; count = 0;
//   for (i = 1; i < n_rows && count < n_max; ++i) {
//       scores = lattice + i * stride + top_k + pred * top_k;
//       best   = argmax(scores[0..top_k-1])  // lowest index on tie
//       if (p_min > 0.f && 1.f / sum_exp(scores - scores[best]) < p_min) break;
//       out_ids[count++] = (int) lattice[i * stride + best];
//       pred = best;
//   }
//   *out_count = count;
```
- **Payoff:** Replaces a `[n_block, n_embd_dec] * 4 B` lattice transfer with `<= 32 B`
  (`n_max <= 7` ids + count), queued via `ggml_backend_opencl_get_tensors_async` (or USM
  host-alloc like `0504`).
- **Verification gate:** Bit-exact drafted token sequence vs `dflash_walk()` on the host
  across a greedy served run (`ARCINT_DFLASH_WALK_CHECK=1`).
- *(Note: `~LlamaDflash()` line 295 and `set_features(false)` line 568 are cold
  lifecycle/flip `llama_synchronize(ctx_dft_)` calls and should stay.)*

---

## 2. DSpark: Keep `ln.ring` (`f_rnn`) Device-Resident

### What happens today
- **Draft logits pull (`llama_dspark.cpp:418`):** Patch `0241`/`0236` (`llama_get_dspark_ids`)
  **already** avoids pulling logits whenever the shortlist (`--llama-dflash-shortlist K`,
  default `512`) or full-chain `ids` path is eligible. Only declined drafters (confidence
  head, `d2t` scatter, LoRA fold, no `rnn` head, bias width != vocab) fall back to
  `llama_get_logits_ith`.
- **`f_rnn` host ring pull (`llama_dspark.cpp:606`):** `LlamaDspark::inject()` calls
  `llama_get_embeddings_nextn(ctx_dft_)` on every chunk where `dspark_chunk_needs_rows()`
  is true (every verify round, plus prompt tail/checkpoints) to copy `f_rnn` rows into the
  host `DsparkRing` (`src/exec/dspark_ring.h:47–74`), which is later pushed back into the
  drafter graph.

### Device-side replacement
1. Allocate a tiny per-lane device ring tensor `ring_dev[block + 1, n_embd_dec]` (f32)
   plus `ring_pos[block + 1]` (i64) inside the DSpark draft context (a few dozen KiB).
2. At the end of `inject()`, run a 1-row device copy into slot `p % (block + 1)` and
   record `ring_pos[s] = p` — zero host pull during normal decode/verify rounds!
3. On **rollback** (`trim(from)`): invalidate matching `ring_pos[s] = -1` (host-tracked
   metadata array mirrors `ring_pos` so no GPU read is needed to check hits!).
4. On **checkpoint `save()` / `load()` only** (cold path): transfer the `<= block + 1`
   active rows via `ggml_backend_tensor_get` / `set`, keeping `DsparkRing::save/load`'s
   exact wire format (`src/exec/dspark_ring.h:99–144`).
