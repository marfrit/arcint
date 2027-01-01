// A window-sized sliding-window (SWA) KV cache (--llama-swa-window): after a
// prefix cut, what the cache still holds decides whether the cut is exact.
//
// With the library's full-size SWA cache (swa_full = true, the default until
// this flag) every prefix trim keeps the whole history, so a lane can trim to
// any shared prefix and resume. With swa_full = false the SWA layers hold only
// n_swa + n_ubatch cells, so llama.cpp's seq_rm() on the SWA cache succeeds
// while silently leaving a hole: the next query at position `common` attends
// over [common - n_swa + 1, common], and the cells below the cache's oldest
// retained cell are gone. The trim is exact only when the retained history
// starts at or below that oldest key; otherwise the lane must resume from a
// checkpoint (or clear and re-prefill), which is what the backend does.
#pragma once

#include <cstddef>
#include <string>

namespace lgc {

// `pos_min` is llama_memory_attn_seq_pos_min() of the lane before the cut (the SWA
// cache's oldest retained position, -1 when it holds nothing), `common` the
// shared prefix in tokens, `n_swa` the model's sliding window (0: no SWA, the
// ordinary attention cache trims exactly). True: trimming to `common` leaves
// every key the next query at `common` can attend to.
inline bool swa_window_trim_complete(int n_swa, long long pos_min, size_t common) {
    if (n_swa <= 0) return true;
    if (pos_min < 0) return false;                       // nothing retained: the window cannot be there
    const long long need_from = common > (size_t) n_swa ? (long long) common - n_swa + 1 : 0;
    return pos_min <= need_from;
}

// Whether this start must not save or restore checkpoints. A checkpoint
// (PARTIAL_ONLY) carries a sliding-window cache's cells (every swa type but none),
// and the restore writes them through views of the K / V tensors. On the pinned
// llama.cpp's OpenCL backend a view write into a q8_0 or q4_0 tensor returns
// without writing, so a restore would bring back the cells' positions and not
// their bytes: the window would attend stale keys and values. 1.8.1 and 1.8.2
// refused every such start. contrib/llama.cpp 0209 performs the write (1.8.3), so
// the refusal now stands only where the binary's llama.cpp lacks it. The SYCL
// backend never had the defect (its set_tensor copies bytes at tensor->data +
// offset and ggml_new_tensor_impl folds the view's offset into tensor->data), and
// CMakeLists.txt verifies both halves of that at configure; a SYCL build against
// a tree that changes either one keeps 1.8.1's refusal.
// `on_gpu`: the model runs on a GPU backend that takes this path (the device the
// build picked — OpenCL or SYCL; the `view_writes` argument decides whether that
// backend's llama.cpp carries the view write); `k_q4q8` / `v_q4q8`: the K / V cache type is
// q8_0 or q4_0; `view_writes`: the llama.cpp tree the binary was built against
// writes through a q8_0 / q4_0 view (found at configure,
// ARCINT_LLAMA_KV_VIEW_WRITES: the OpenCL 0209 marker, or the SYCL byte-copy and
// folded view_offs check; the recipe builds the whole series, so a release always
// does). A build against a tree without it keeps 1.8.1's refusal instead of
// restoring wrong cells.
inline bool swa_ckpt_restore_refused(int n_swa, bool on_gpu, bool k_q4q8, bool v_q4q8, bool view_writes) {
    return n_swa > 0 && on_gpu && (k_q4q8 || v_q4q8) && !view_writes;
}

// /props `checkpoints`: "on", "off", or "off: <reason>" for the refusal above (a build
// whose llama.cpp lacks the view-write path).
// The reason is named only where the refusal took checkpoints away, a start that
// would have kept them (`ckpt_max` > 0, --llama-checkpoints, and a memory that can
// snapshot: hybrid, recurrent, or a window-sized SWA cache). A model with a sliding
// window but no snapshotting memory (Dory without --llama-swa-window) is refused
// too, and had no checkpoints to lose: plain "off". `refused` is
// swa_ckpt_restore_refused's answer for the start.
inline const char* checkpoints_status(int ckpt_max, bool can_snapshot, bool refused) {
    if (ckpt_max <= 0 || !can_snapshot) return "off";
    return refused ? "off: a q8_0 / q4_0 sliding-window cache cannot be restored on this backend by this build "
                     "(its llama.cpp lacks the view-write patch); a changed earlier turn re-reads the prompt"
                   : "on";
}

// ---------------------------------------------------------------------------------------------
// --llama-swa-window as a three-state option, and the per-model default of it.
//
// The state a start carries: -1 unset (neither flag: the model's own default decides), 1 set by
// --llama-swa-window, 0 set by --no-llama-swa-window. Only the unset case is new; a text of the
// flag keeps today's meaning.
//
// The load line of src/exec/backend_llama.cpp resolves the state through these functions: the
// window member, cp.swa_full, and the Dory last_loop refusal.
//
// The model's default: true where the window-sized sliding-window cache is the code default. Inkling
// 2 Mini (arch "inkling2", and its loop model "inkling2_loop") runs it; every other architecture the
// binary loads keeps the library's full-size cache, so its prefix reuse stays exact as measured.
inline bool swa_window_model_default(const std::string& arch) {
    return arch == "inkling2" || arch == "inkling2_loop";
}

// What a start gets: the flag's value when a flag set it, the model's default when neither did.
inline bool swa_window_effective(int state, const std::string& arch) {
    return state < 0 ? swa_window_model_default(arch) : state != 0;
}

// The Dory last_loop refusal (--llama-swa-window with a last_loop KV, whose prefill is
// chunk-boundary dependent) stands only for an EXPLICITLY set flag: a model's own default must
// never refuse a Dory start, since Dory's architecture keeps the full-size cache anyway. Today's
// rule for the two states the bool could reach, unchanged: refuse when the flag was set and the
// mode is last_loop.
inline bool swa_window_dory_refused(int state, bool last_loop) {
    return state > 0 && last_loop;
}

}  // namespace lgc
