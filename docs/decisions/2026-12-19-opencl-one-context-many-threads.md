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

**The three serialisations.**

| what | where | why |
|---|---|---|
| the first touch of the device's backend context | `dev_ctx->init_mu` in `ggml_cl_init` | a plain `if` let two threads build two contexts (and every kernel twice) on one device; the loser's context was orphaned while its thread kept using it |
| the lazy kernel build | `backend_ctx->kernels_mu` in `load_cl_kernels`; the loaded flag is read inside the lock | the build writes the context's program and kernel members, which every backend of the device reads; the flag alone was read outside any lock |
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

**What is not covered.** `ref_count` and teardown (`ggml_cl_free`) stay unsynchronized: a backend is freed after its
own work has finished, and the device context outlives every backend. A host that frees a backend while another
thread computes on the same device context is outside what this record claims.
