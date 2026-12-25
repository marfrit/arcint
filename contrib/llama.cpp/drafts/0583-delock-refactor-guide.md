# Refactor Guide: Removing `0583` Dispatch & Kernel Locks (`ggml-opencl.cpp`)

Grounded in [`0583-opencl-one-context-many-threads.patch`](../patches/0583-opencl-one-context-many-threads.patch)
and [`docs/decisions/2026-12-19-opencl-one-context-many-threads.md`](../../../docs/decisions/2026-12-19-opencl-one-context-many-threads.md).

## Why `0583` exists
`ggml_cl_init(dev)` returns a single shared `ggml_backend_opencl_context *` per device to every
`ggml_backend_t` handle. Under concurrent handles (e.g. `test-backend-ops -b GPUOpenCL -j 4`),
threads raced on context initialization, lazy kernel compilation, `clSetKernelArg` on shared
`cl_kernel` objects, and the shared `cl_command_queue`, causing `SIGABRT` (NEO
`reference_tracked_object`) and corrupted outputs.

On a single-slot served unit, `dispatch_mu` is uncontended (1 lock/unlock per graph, not per op).
Do **not** simply revert `0583`; split **immutable device state** from **per-handle mutable state**
so concurrent handles run lock-free and safely.

---

## Step 1 — Replace `dev_ctx->init_mu` with `std::call_once` + atomic publish
- Move device-wide state into a new `struct ggml_cl_device_shared` stored on `dev_ctx`:
  - `std::atomic<ggml_cl_device_shared *> shared{nullptr};`
  - `std::once_flag shared_once;`
- Inside `ggml_cl_init(dev)`:
  - Initialize `cl_context`, device caps/flags, `program_cache` (once, before publish), and
    core immutable `cl_program` handles inside `std::call_once(dev_ctx->shared_once, ...)`.
  - Publish with `memory_order_release`; unlocked readers (`supports_op`,
    `sync_with_other_backends`, buffer funcs) load with `memory_order_acquire`.
  - Closes the pre-existing unlocked-reader race documented in `2026-12-19-opencl-one-context-many-threads.md:60–66`.

## Step 2 — Classify every field of `ggml_backend_opencl_context`

| Destination | Fields | Thread safety |
|---|---|---|
| **`ggml_cl_device_shared`** (1 per device) | `cl_device_id`, `cl_context`, device metadata/extension flags, `program_cache` (immutable post-init), core `cl_program`s, lazy `cl_program` map (`argsort`, `fa_dpas_512`, `fa_variant`) guarded by a cold-path build mutex | Immutable once built (`cl_program` is thread-safe in OpenCL for `clCreateKernel`) |
| **`ggml_backend_opencl_context`** (1 per `ggml_backend_t` handle) | `cl_command_queue`, **all `cl_kernel` objects** (created via cheap `clCreateKernel(shared_prog, name, &err)` — no recompile!), `graph_gen`, `kq_q8`/`kq_f16`/`kq_few`/`kq_i8` activation caches, `kq_route`, `prealloc_*` scratch buffers, `fa_port_class_scope`, `kq2d_tm_t`/`kq2d_wg_t`, `kq_rl_*` counters | Strictly thread-confined to the handle's owner |

> **VRAM note:** Per-handle `prealloc_*` buffers multiply if a single process opens many backend
> handles on one card (e.g. `-j 4`). Allocate them lazily on first graph compute (or return them
> to a small device-level free list between graphs).

## Step 3 — Remove `kernels_mu` from dispatch & `supports_op`
- Move lazy `cl_program` builds (`load_cl_kernels`, `load_cl_kernels_argsort`,
  `ggml_opencl_ensure_fa_dpas_512`, `ggml_opencl_ensure_fa_variant`) to populate
  `shared->programs` under a cold-path mutex (or per-key `std::once_flag`).
- Each handle instantiates its own `cl_kernel` handles from `shared->programs` without holding
  any lock during `clSetKernelArg` or enqueue.
- Keep the local-then-assign `k_old` release pattern in the `kq2d` tuning loop.
- Fixes the `fa.*` map mutation mismatch (`dispatch_mu` vs `kernels_mu`) noted in
  `2026-12-19-opencl-one-context-many-threads.md:68–74`.

## Step 4 — Delete `dispatch_mu`
- Once `ggml_backend_opencl_graph_compute` reads only `shared` (immutable) and its own
  `ggml_backend_opencl_context` (thread-confined `cl_kernel`s, `cl_command_queue`, scratch),
  remove `dispatch_mu` completely.
- Side-entry APIs (`ggml_backend_opencl_argmax_async`, `get_tensors_async`, `lend_*`,
  `set_tensor_slices`) automatically use their handle's own queue and kernels.
- Keep cold leaf locks (`g_cl_downgrade_mu`, `g_cl_ftrace_mutex`, null-pattern `mtx`, fewq `mu`)
  and make `ref_count` `std::atomic<int>` for safe teardown.

## Verification gate
1. `test-backend-ops -b GPUOpenCL -o ADD -j 4` (and `MUL_MAT`, `FLASH_ATTN`): 10× runs,
   0 `SIGABRT`, 0 sentinel mismatches.
2. `-j 1` served A/B vs `0583` baseline: equal or better ms/tok, identical logits.
3. Verify VRAM delta for multi-handle processes (`prealloc_*` lazy sizing).
