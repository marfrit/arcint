# Patch `0119` Unified KV Slot Collision — Root Cause Analysis

`--lane-ctx` is refused in `1.9.6` (`4e9499e8`) because enabling `kv_unified` produces
wrong output — the same garbage for every prompt, even on the CPU backend.

## Exact defects found in [`0119-ggml-fa-paged-kv.patch`](../patches/0119-ggml-fa-paged-kv.patch)

### Defect 1: `GGML_FA_SRC_PAGES` collides with upstream `op->src[5]`
In `ggml/src/ggml-impl.h` (`0119:258–261`):
```c
#define GGML_FA_SRC_PAGES       5
#define GGML_FA_SRC_RING_K      6
#define GGML_FA_SRC_RING_V      7
#define GGML_FA_SRC_TAG         8
```
Upstream `llama.cpp` at pin `74e7f44` already uses `op->src[5]` for non-paged K/V row lists
(seen in `0119:317`: `if (op->src[5] != nullptr || ggml_flash_attn_ext_has_bias(op))`).
Any graph that populates `src[5]` without calling `ggml_flash_attn_ext_set_pages()` is misread
as having a page table.

### Defect 2: CPU `ggml_compute_forward_flash_attn_ext` enters the paged path on non-paged ops
In `ggml/src/ggml-cpu/ops.cpp` (`0119:232`):
```c
if (dst->src[GGML_FA_SRC_PAGES] || dst->src[GGML_FA_SRC_TAG] || ggml_flash_attn_ext_mask_col0(dst) > 0) {
    ggml_compute_forward_flash_attn_ext_paged(params, dst);
    return;
}
```
When `src[5]` is non-null (or `mask->ne[0] < n_kv`, making `col0 > 0`):
1. `ggml_flash_attn_ext_n_kv()` computes `pages->ne[0] * op_params[GGML_FA_PARAM_PAGE_SIZE]`,
   where `op_params[5]` is `0` on a non-paged op!
2. `ggml_compute_forward_flash_attn_ext_paged()` clears `d.src[5..8] = nullptr` (`0119:127–129`),
   discarding the real `src[5]` tensor.
3. In `ggml_graph_plan()` (`0119:65–77`), extra space for the widened mask (`col0 > 0`) is
   **only** reserved inside `if (pages)`, so a non-paged op with `col0 > 0` writes `mg`
   directly past the end of `params->wdata`!

## Minimal surgical fix (zero slot renumbering across `0122–0131k`)
`ggml_flash_attn_ext_set_pages()` already enforces `page_size > 0` (`0119:345`), while
non-paged `FLASH_ATTN_EXT` ops zero-initialize `op_params[GGML_FA_PARAM_PAGE_SIZE]` to `0`:
1. Add `ggml_flash_attn_ext_is_paged(t)` checking `t->op_params[GGML_FA_PARAM_PAGE_SIZE] > 0 && t->src[GGML_FA_SRC_PAGES] != nullptr`.
2. Use `ggml_flash_attn_ext_is_paged(t)` in `ggml_flash_attn_ext_n_kv()`, `ggml_compute_forward_flash_attn_ext()`, `ggml_compute_forward_flash_attn_ext_paged()`, `ggml_graph_plan()`, and `ggml-opencl.cpp`'s `supports_op`.
3. In `ggml_graph_plan()`, reserve `size_m` whenever `col0 > 0` even if `!is_paged`.
4. Leave `src/config.cpp`'s `--lane-ctx` refusal in place until the draft patch passes the CPU reproducer (including unified KV embedding cosine check `docs/embedding-service.md:23–26` and multi-lane DSpark test).

See [`0119-fix-paged-slot-collision.draft.patch`](0119-fix-paged-slot-collision.draft.patch).
