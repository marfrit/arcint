# inkling2-fa-bias-design — Inkling 2 Mini's relative-position bias and sinks inside the OpenCL flash-attention kernels

**Closed 2026-11-27 (1.8.3).** Built as 0140-0144 and 0146 in 1.8.0, with 0152's fix; the release review's open
item S3 closed by 0212 in 1.8.3. Its owed device runs are tracked in [inkling2-fa-port](inkling2-fa-port.md). The
design note (the model's bias read at source, the kernel inventory, upstream PR 32740's op contract and its slot
collision with paged attention, where the bias goes in each kernel, the test plan) is this document at qfndev
f90a1ee8.

**What exists** (`code`, on `development`; `contrib/llama.cpp/README.md`, one section a patch):
- **0140**: `ggml_flash_attn_ext_add_indexed_bias(fa, table, indices)`, the PR's contract in arcint's slots (the PR's
  `src[6]` / `src[7]` and `op_params` 5 are the paged attention's here): the table `src[12]`, the indices `src[13]`,
  the flag `op_params` i32 15; `table[head, indices[key, query], query]` is added to the mask before its F16 rounding.
  Every backend that accepts flash attention without the mechanism declines the op. `GGML_MAX_SRC` was 14 then; 20
  since 0193.
- **0141**, **0142**: the CPU reference in both score loops; `test-backend-ops` cases at the model's shape (head
  128, 24 query heads over 8 K/V heads, 1,025 bins, keys 1,024 / 1,025 / 1,088, 1 / 4 / 8 / 512 rows, the four K/V
  pairs, the zero sink) and the PR's standalone expectation test with two red cases.
- **0143**: decode and verify rows in `flash_attn_gqa_dpas.cl` and the `flash_attn_*_q1_split_intel` family as
  build-time variants (`-DFA_BIAS_TABLE=<n_bins>`, built on first use); `supports_op` declines a shape no variant
  covers with a `DOWNGRADE` reason; the split's merge joins the sinks.
- **0144**: prompt rows in the XMX kernels' mask epilogues (`flash_attn_dpas.cl` at sub-group 16 and 8,
  `flash_attn_dpas2.cl`), sinks after the key loop, the bias and sink as run-time arguments; the 9-64-row
  single-batch shape declined (a known slow path in 1.8.0).
- **0146**: the model's graph attaches the compact table `[n_head, n_bins, n_tokens]` and the indices
  `[n_kv, n_tokens]`; a backend that declines gets the dense fallback (the bias gathered and added to the mask in F32
  before the one F16 rounding).
- **0152**: the quantized pairs' prompt path, blocks of 16,384 keys, read every later block's bins at the first
  block's keys; the bins are read at `kv0 + key`.
- **0212**: the GQA decode variant falls back to the split kernel's variant when it cannot build or take the launch
  (`ggml_cl_fa_bias_route`, `DOWNGRADE ... reason=gqa-variant-unbuilt`) instead of aborting;
  `GGML_OPENCL_FA_BIAS_GQA_FAIL=1` forces the failure (red only).

**Numbers** (`measured-here`):
- 0146, CPU, Inkling 2 Mini IQ4_NL, context 2,048, three chunks, against mainline's flash-attention base: the indexed
  arm mean KL 0.000000, same top 99.967 %; red (the table read dropped) 4.011524, 27.208 %.
- 0152, the Arc Pro B70 at 220 W, IQ4_NL, KL at 32,768 tokens against the CPU's f16 logits: q8_0 / q8_0 K/V 0.037040
  (same top 94.586 %) before, 0.005965 (98.065 %) after, the CPU's own q8_0 / q8_0 0.005908; the needle at 64,000
  and 120,000 tokens found again.
- 0212, the Arc Pro B60 at 165 W, f16 K/V, `llama-perplexity` over 1,024 rows at batch 8: the forced fallback equals
  the `GGML_OPENCL_FA_GQA_MIN_ROWS=9` route bit for bit; against the unforced kernel 0.001345 nats, same top 98.431 %.

**Where the rest went.** Prompt batches run the port since 0193 (Inkling 2 Mini's default since 0269), which takes
the table bin-fastest, as the MUL_MAT emits it: the note's layout question, answered for prompt rows. Computing the
bias in the kernel from its factors (the note's other route) is the port's F2. 0212's owed runs (the
`test-backend-ops` suites forced and unforced, the paired run against the CPU at 8:4) are in
[inkling2-fa-port](inkling2-fa-port.md)'s Open.

Related: [inkling2-mini-b60](inkling2-mini-b60.md), [inkling2-fa-port](inkling2-fa-port.md).
