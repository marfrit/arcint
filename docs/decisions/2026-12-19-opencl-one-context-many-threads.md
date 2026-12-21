# Record: one backend context per device is shared, so its first touch, its lazy build and a graph's dispatch are serialized

**Decision.** On 2026-12-18 the OpenCL backend's concurrency defect is fixed inside 1.9.6 rather than shipped as a
disclosed known issue. `ggml_cl_init()` returns the one `ggml_backend_opencl_context` a device has, so every
`ggml_backend_t` of that device shares the context's programs, kernel objects, their argument state and its command
queue. Three things in the backend assumed one thread at a time and are now serialized on the context they belong
to; the kq2d tuning swap is local-then-assign.

**What was measured.** The card harness `test-backend-ops -b GPUOpenCL -o ADD` is the instrument: it opens one
backend per worker thread (`-j N`) on that shared context. At `-j 4`, with the same pin, driver and device, runs
abort (`SIGABRT`, NEO `reference_tracked_object`) during concurrent backend initialisation, or finish with wrong
results and an overwritten sentinel in one or two cases; at `-j 1` every run is clean. The rate is not a 1.9.6
property: the shipped prior release's own series shows the same shape (3 of 8 unclean runs at `-j 4`), the two 1.9.6
heads 2 of 8 and 1 of 8, and all of them 0 of 2 at `-j 1`. The aborts carry no `CL_INVALID_KERNEL` on the test
heads, so the release-of-a-live-kernel that an earlier window printed is one outcome of the concurrency, not its
definition.

**The serialisations (the review round added the second and third row's second half, the fourth row).**

| what | where | why |
|---|---|---|
| the first touch of the device's backend context | `dev_ctx->init_mu` in `ggml_cl_init`, **always taken** (no unlocked fast path) | a plain `if` let two threads build two contexts (and every kernel twice) on one device; an unlocked fast path over a field another thread writes is also a formal data race, and one uncontended mutex per backend-handle creation is not a hot path |
| the lazy kernel build | `backend_ctx->kernels_mu` in `load_cl_kernels` **and in `load_cl_kernels_argsort`**, the loaded flag read inside the lock | both builds write the context's program and kernel members, which every backend of the device reads; `load_cl_kernels_argsort` is called from `ggml_opencl_supports_op` (outside the dispatch lock) and from the ARGSORT op (inside it) |
| the program cache | created **once**, in `ggml_cl_init`, under `dev_ctx->init_mu`, before `dev_ctx->backend_ctx` is published; **nothing initialises it on the buffer path** (`ggml_backend_opencl_buffer_type_alloc_buffer` only calls `load_cl_kernels`) | the struct holds two `std::string`s with no internal lock and about a dozen builders read it outside `kernels_mu` (`load_cl_kernels_argmax` and `load_cl_kernels_top_k_ordered` hold only their own mutexes), so no lock taken on a build path could close a write against those readers. Written once, before any other thread can see the context, there is no write left to race; it needs the device only, nothing at buffer-allocation time |
| the flash-attention variants' leaf builders | `backend_ctx->kernels_mu` in `ggml_opencl_ensure_fa_dpas_512` and `ggml_opencl_ensure_fa_variant` | they check and mutate the shared kernel maps and read the loaded flag; the guard is a leaf (nothing inside calls `load_cl_kernels` or another locked function), so which kernels are built and when is unchanged |
| one graph's dispatch | `backend_ctx->dispatch_mu` in `ggml_backend_opencl_graph_compute` | the dispatch sets the arguments of the context's kernel objects per launch, so two graphs at once handed each other's pointers to the kernels: wrong results and stores outside the output |

The kq2d tuning loop now releases the slot value it read (`k_old`) instead of whatever is in the slot afterwards.

**Why a lock and not per-thread kernel objects.** The context owns every kernel and every program of the device, and
the dispatch of one node sets up to fourteen arguments on them; per-thread copies would mean a second full kernel
set (hundreds of `cl_kernel` objects, the programs behind them) per thread and a selection rule on every launch,
for a host shape the product does not run. A lock costs one uncontended mutex acquisition per graph - the units run
one slot and one graph at a time - and it is what `-j 1` does today. A harness that runs several graphs at once pays
serialization instead of corruption, which is the intended trade.

**What this does not change.** No default, switch, lever or environment name. The single-threaded path issues the
same launches in the same order, so its numerics are unchanged; the quality gate's speed A/B against the prior
release measures the uncontended lock.

**The final lock order.** Verified against the applied source, not assumed: every mutex site in the file was
enumerated and its enclosing function read.

| lock | is taken by | holds, while held |
|---|---|---|
| `dispatch_mu` | `ggml_backend_opencl_graph_compute` | -> `kernels_mu` (through every op path that builds on first use), -> `g_cl_downgrade_mu` (the downgrade lines), -> `g_cl_ftrace_mutex` (the launch and command hooks, and `ggml_cl_ftrace_graph_begin`, called at the top of the dispatch, which takes it at `20473` when the trace is enabled), -> the argmax and top_k loaders' own static mutexes, -> the null-pattern `mtx`, -> the fewq trace `mu` |
| `kernels_mu` | `load_cl_kernels`, `load_cl_kernels_argsort`, `ggml_opencl_ensure_fa_dpas_512`, `ggml_opencl_ensure_fa_variant` | -> `g_cl_downgrade_mu`, and conditionally -> `g_cl_ftrace_mutex` (`ggml_cl_id2d_build` -> `ggml_cl_ftrace_launch`) |
| `init_mu` | `ggml_cl_init` | -> `g_cl_ftrace_mutex` (`ggml_cl_ftrace_init` -> the probe's launch); nothing else |
| the argmax and top_k static mutexes | those two loaders | -> `g_cl_downgrade_mu` |
| `g_cl_downgrade_mu`, `g_cl_ftrace_mutex`, the null-pattern `mtx`, the fewq `mu`, the registry initialisation mutex | their own functions | nothing: leaves |

The graph is acyclic: no path from any lock leads back to one taken above it. No non-recursive lock is taken twice
on one thread: the buffer-allocation path takes no lock of its own (it calls `load_cl_kernels`, which takes
`kernels_mu` once - the cache check-and-init that used to sit there is gone), and `ggml_cl_init` is not called from
inside any guarded region of this patch.

**What is not covered.** `ref_count` and teardown (`ggml_cl_free`) stay unsynchronized: a backend is freed after its
own work has finished, and the device context outlives every backend. A host that frees a backend while another
thread computes on the same device context is outside what this record claims.

**Unlocked readers of `dev_ctx->backend_ctx` outside `ggml_cl_init`.** The field is read without a lock in
`ggml_opencl_supports_op`, in `sync_with_other_backends` and in several buffer functions. Those reads are
pre-existing and are **not** made safe by this patch: it serialises the creation, not those readers. A caller that
races one of them against the first creation of a context is outside the claim. They were left alone on purpose - a
rework of every reader (or making the field atomic and re-checking each reading site's expectations) is a wider
change than this release takes.

**The flash-attention shared state.** `ggml_opencl_ensure_fa_pre_kernels` mutates the `fa.*` maps and is called
from `ggml_cl_flash_attn` (under `dispatch_mu` only) and from `ggml_opencl_ensure_fa_variant` (under `kernels_mu`):
two different locks, so those mutations are **not** serialized against each other. The same holds for the other
`fa.*` mutations reachable from `ggml_opencl_supports_op`, which takes no dispatch lock. This is a deliberate
decision, not an oversight: the variant builder's maps are guarded where it builds, and serializing every program
builder on the shared context is a much larger change than this release carries. It is listed here so a reader does
not read the patch as covering it.

**The side-entry host APIs.** `ggml_backend_opencl_argmax_async`, the `get_tensors_async` paths, `lend_*` and
`set_tensor_slices` do not take `dispatch_mu`. The claim of this record is therefore: **one graph / one slot at a
time** on a context; those APIs were not audited, and a host that uses them concurrently with a graph compute is
outside it.
