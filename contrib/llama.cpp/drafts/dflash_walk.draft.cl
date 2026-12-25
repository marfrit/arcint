// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// On-device DFlash2 lattice walk replacing the full `[n_block, n_embd_dec]` f32
// host pull in src/exec/llama_dflash.cpp:407-416.
//
// Exact match to src/exec/dflash_walk.h:
//   - Row 0 is the anchor's row and is skipped.
//   - For i = 1 .. n_rows - 1 (up to n_max drafted tokens):
//       scores = row[top_k + pred * top_k .. top_k + pred * top_k + top_k)
//       best   = argmax(scores)  // lowest index on tie (std::max_element rule)
//       if p_min > 0.f && 1.f / sum_exp(scores - scores[best]) < p_min: break
//       out_ids[count++] = (int) row[best]
//       pred = best
//
// Payoff: replaces a `[n_block, n_embd_dec] * 4 B` host transfer per draft
// round with `<= 32 B` (`out_ids[n_max]` + `out_count`), queued behind the
// drafter decode via ggml_backend_opencl_get_tensors_async (or USM host-alloc).
//
// Integration notes:
//   - Dispatch 1 work-group of local size 16 (`intel_reqd_sub_group_size(16)`),
//     one work-group per lane (`get_group_id(0)` indexes `beg[k]`).
//   - Requires `top_k > 0 && top_k + top_k * top_k <= stride`.
//   - Verify bit-exact drafted tokens vs host dflash_walk() behind
//     ARCINT_DFLASH_WALK_CHECK=1.

#ifdef DFLASH_WALK_DRAFT_REFERENCE

__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_dflash_walk(
        global const float * lattice, ulong off_lat,
        global const int   * beg,       // [n_parts] starting row offset per lane (< 0 skips)
        global const int   * n_max_arr, // [n_parts] per-lane draft cap
        int n_rows, int stride, int top_k, float p_min,
        int max_draft,
        global int * out_ids,           // [n_parts, max_draft]
        global int * out_count) {       // [n_parts]
    const int part = (int) get_group_id(0);
    const int lane = (int) get_sub_group_local_id();
    const int b    = beg[part];
    const int nmax = min(n_max_arr[part], max_draft);

    if (b < 0 || nmax <= 0 || top_k <= 0 || top_k + top_k * top_k > stride) {
        if (lane == 0) {
            out_count[part] = 0;
        }
        return;
    }

    global const float * base = (global const float *) ((global const char *) lattice + off_lat)
                              + (ulong) b * (ulong) stride;
    global int * dst = out_ids + (ulong) part * (ulong) max_draft;

    int pred  = 0;
    int count = 0;

    for (int i = 1; i < n_rows && count < nmax; ++i) {
        global const float * row    = base + (ulong) i * (ulong) stride;
        global const float * scores = row + top_k + pred * top_k;

        // Local best over lane's strided indices; tie keeps lowest index.
        float best_v = -INFINITY;
        int   best_j = top_k;
        for (int j = lane; j < top_k; j += 16) {
            const float v = scores[j];
            if (v > best_v || (v == best_v && j < best_j)) {
                best_v = v;
                best_j = j;
            }
        }

        const float gmax = sub_group_reduce_max(best_v);
        const int   cand = (best_v == gmax) ? best_j : top_k;
        const int   best = sub_group_reduce_min(cand);

        if (p_min > 0.0f) {
            float lsum = 0.0f;
            for (int j = lane; j < top_k; j += 16) {
                lsum += exp(scores[j] - gmax);
            }
            const float sum = sub_group_reduce_add(lsum);
            if (1.0f / sum < p_min) {
                break;
            }
        }

        if (lane == 0) {
            dst[count] = (int) row[best];
        }
        ++count;
        pred = best;
    }

    if (lane == 0) {
        out_count[part] = count;
    }
}

#endif // DFLASH_WALK_DRAFT_REFERENCE
