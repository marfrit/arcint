// LoopCD-Hidden and its numerical rails, spelled as graph builders.
//
// The reference is loopedqwen-next's apply_loop_cd_hidden
// (loop_math.py:508-536), called between the last core pass
// and the coda by the vLLM model (modeling_looped_qwen3_5.py:1186-1193) through its guarded variant
// outlier_guarded_loopcd_hidden (loop_guards.py:257-333); inside the pass loop the same model calls
// the orbit damper riccati_damp_step (loop_guards.py:376-433). These two builders are the engine's
// version of those three functions on the hc stream, in the reference's own order of operations.
//
// The engine's stream is [n_embd, hc, n_tokens] where the reference's is [..., hc*n_embd]: a "global"
// extent here is one reduction over the whole hc-wide block of a token, which is what the reference's
// dim=-1 means on its flattened tensor. "per_stream" is apply_loop_cd_hidden's other row
// (rms_mode="per_stream", loop_math.py:526-536) and has no guarded counterpart in the reference: the
// outlier rail and the rms match then run per stream, the same algebra, one extent narrower.
#ifndef LLAMA_LOOP_CD_H
#define LLAMA_LOOP_CD_H

#include "ggml.h"

// RMS_EPS of both references (loop_math.py:23, loop_guards.py:33)
#define LOOP_CD_RMS_EPS   1e-6f
// RICCATI_RHO_MAX (loop_guards.py:25): a bound at or above it is refused, and phi^-1 is its value
#define LOOP_RICCATI_RHO_MAX 0.618034f
// the reference's zero-velocity threshold, riccati_damp_step (loop_guards.py:427-428)
#define LOOP_RICCATI_NORM_EPS 1e-12f
// the pass the orbit rail starts on: min_pass_idx of riccati_damp_step (loop_guards.py:402), which the
// model also passes explicitly, so a damper that ran earlier would bound a step the reference lets free
#define LOOP_RICCATI_MIN_PASS 3

enum llama_loop_cd_rms_mode {
    LLAMA_LOOP_CD_RMS_GLOBAL     = 0,   // one rms per token over all hc streams - the reference's own call
    LLAMA_LOOP_CD_RMS_PER_STREAM = 1,   // one rms per (stream, token): the streams keep their own scale
};

// The cross-pass extrapolation at the last core exit. mf is the exit of the last pass, rf the exit of
// the pass loop_cd_ref names, both [d, s, n]. ext = mf + omega*(mf - rf), then the rms match of ext to
// mf over the mode's extent, then back to mf's own type (loop_math.py:521-536).
//
// omega 0 returns mf itself, before any node and before any cast - the reference returns the tensor
// (loop_math.py:519-520) and that is what makes the shipped artifact (omega 0) bit-identical.
// outlier_thresh 0 is the unguarded arithmetic (detect_outlier_mask_fp32 returns an all-true mask,
// loop_guards.py:56-57); above 0 the channels with |mf| > thresh*rms(mf) stay exactly mf and are kept
// out of both rms sums (loop_guards.py:293-317).
struct ggml_tensor * loop_cd_hidden(
        struct ggml_context * ctx,
        struct ggml_tensor * mf,
        struct ggml_tensor * rf,
        float omega, int rms_mode, bool rms_match, float outlier_thresh);

// The pass step h_prev -> h_cand, contracted so that ||h_next - h_prev|| <= rho*||prev_delta|| per
// token (loop_guards.py:411-433). rho 0, pass_idx below min_pass_idx, or no prev_delta returns h_cand
// itself, without a node: the reference's own early return (loop_guards.py:402-409) and the reason a
// file with the rail off is the graph without it. The reference does this in FP64; there is no FP64
// in the engine's graph, so it is the same algebra in the stream's type with the reductions in FP32.
struct ggml_tensor * loop_riccati_damp(
        struct ggml_context * ctx,
        struct ggml_tensor * h_prev,
        struct ggml_tensor * h_cand,
        const struct ggml_tensor * prev_delta,
        float rho_guard, int pass_idx, int min_pass_idx);

#endif // LLAMA_LOOP_CD_H
