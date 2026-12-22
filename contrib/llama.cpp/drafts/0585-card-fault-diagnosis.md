# Why `0585` Faulted on the Second Request (and Safe Re-land Path)

In `b8b74f4e`, commits `0585` (`llama: graph arenas per topology with schedulers sharing the compute buffers`),
`0587` (`DFlash draft arenas own buffers`), and `0588` (`verify logits top-k as graph results`) were all reverted
together because **with `0585`, the plain serving shape faulted the card on its second request**.

## Separation of concerns

1. **`0588` (device verify logits top-k) is independent of `0585`.**
   - It only touched `res->get_sched()` at one line in `src/llama-context.cpp:3711`.
   - Rebased onto `sched.get()`, it is saved as
     [`0588-llama-verify-topk-standalone.draft.patch`](0588-llama-verify-topk-standalone.draft.patch)
     and can be integrated and tested on the B70 without `0585`.

2. **Why `0585` + `0587` should NOT be re-landed verbatim with shared child `gallocr`:**
   - `0585` introduces `ggml_backend_sched_new_child()` sharing the main scheduler's `gallocr` compute buffers.
   - On OpenCL, `ggml_vbuffer_reset()` frees tensor `extra` state on the **shared** buffer.
   - `0585` only bumps `pool->gen` inside `ggml_gallocr_alloc_graph` when `ggml_gallocr_buf_pool_shared(galloc) && ggml_vbuffer_has_reset(galloc->buffers[i])`.
   - When two arenas alternate on the same OpenCL context (or when a second request changes topology and leaves a stale `arena.allocated == true` across a reset/realloc), a tensor's OpenCL `extra` can be freed or reused while another arena still considers its graph allocated — faulting on the second request.
   - **Safe alternative:** give **each** topology arena its own standalone `ggml_backend_sched_new()` (as `0587` already did for `LLM_ARCH_DFLASH`, ~63.8 MiB on B70) — **no shared child `gallocr` at all** — and gate it behind `ctx_other != nullptr && model.arch == LLM_ARCH_DFLASH` so plain serving is completely untouched until tested!

## Next steps on B70
1. Test [`0588-llama-verify-topk-standalone.draft.patch`](0588-llama-verify-topk-standalone.draft.patch) alone with `ARCINT_SPEC_TOPK_CHECK=1`.
2. Implement standalone-only DFlash2 draft arenas (no `ggml_gallocr_new_child`) and verify `LLAMA_DECODE_TIMING=1` moves `ctx_other` from `0 reused / 100 built` to ~`98/100` reused without faulting request 2.
