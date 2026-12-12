// 0236: the DSpark full chain's drafted ids (llama_set_dspark_ids): a drafted step's pick is the graph's ARGMAX of
// its logits, [n_blocks] I32 — the HIGHEST id among equal maxima (ggml's rule: ggml-cpu/vec.h's
// ggml_vec_argmax_f32, and the OpenCL ARGMAX of patch 0240), the id the host's dspark_pick takes on the logits it
// would otherwise copy (arcint src/exec/dspark_ring.h, the last maximum). Shared by src/models/dflash.cpp and
// tests/test-dspark-shortlist.cpp; ggml only.
#pragma once

#include "ggml.h"

#include <cstdint>

// step i's pick: argmax_V( softcap(base_i + bias) ), the ops in the full path's order; [n_blocks] I32. bias is the
// Markov correction w2 . m (+ b) as the caller built it (the d2t scatter, if any), softcap 0 when there is none: the
// ARGMAX sees the logits the host's pick would see. The same node is the next step's conditioning (the chain's
// `prev`), so the ids path scans the step's logits once.
static inline ggml_tensor * dspark_ids_step(ggml_context * ctx, ggml_tensor * base_i, ggml_tensor * bias, float softcap) {
    ggml_tensor * col = ggml_add(ctx, base_i, bias);
    if (softcap > 0.0f) {
        col = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, col, 1.0f/softcap)), softcap);
    }
    return ggml_argmax(ctx, col);
}
