#ifndef QWEN35_LOOP_H
#define QWEN35_LOOP_H
// arcint llama.cpp model: qwen35_loop (27B looped trunk) — adapter math. tq id 42,
// commit 5, 2026-12-05. Ported from the MIT reference adapter code
// ref/loopedqwen/looped_qwen38.py at the lines SPEC-looped-27b.md §3.4 names
// (:478-507 entry, :545-570 mixer, :345-430 core LoRA) and SPEC §3.4; evidence
// class: code (the reference file, read here) + paper (the SPEC that cites it).
//
// Single stream: every tensor here is [n_embd, n_tokens] (hc = 1), so none of
// Flash-Next's stream flattening transfers. The gate tables are 2-D in GGUF order
// ([axis, gate_slots], axis = n_embd for the entry/mixer vectors and lora_rank for
// a site), so a gate column is a row of the table, and a column index is a pass
// index — not a fold into the base weight (SPEC §10 R8).
//
// Exported for the oracle in tests/test-qwen35-loop.cpp (SPEC §11 R8), the way
// 0412 exported src/loop-cd.h. Nothing else calls these but the loop graph.
#include "ggml.h"

#define QWEN35_LOOP_ADAPTER_EPS 1e-5f  // entry/mixer RMSNorms, SPEC §3.4 port choice
#define QWEN35_LOOP_RMS_EPS     1e-6f  // the eps inside rms() / rms_match, SPEC §3.4

// row `col` of a [axis, n_cols] F32 gate table as [axis, 1]. GGUF order: `axis` is
// ne[0], so a row is a contiguous slice and `col` indexes ne[1]. Names the tensor
// in the abort.
ggml_tensor * qwen35_loop_gate_row(struct ggml_context * ctx, ggml_tensor * t,
                                   int axis, int col, const char * name);

// base + row(t_pass, col_pass) + row(t_rem, col_rem). `base` may be null (a site
// with no base vector, SPEC §8.1: only the entry's g_state/g_mix and a block's
// gamma have one). Returns [axis, 1].
ggml_tensor * qwen35_loop_gate_sum(struct ggml_context * ctx,
                                   ggml_tensor * base,
                                   ggml_tensor * t_pass, int col_pass,
                                   ggml_tensor * t_rem,  int col_rem,
                                   int axis, const char * name);

// x * rms(ref) / rms(x) per token — SPEC §3.4's _rms_match (:61-71). NOTE this is
// the DIVIDING form; Flash-Next's entry used mul_ref_rms (no division,
// qwen4exp-loop.cpp:1058-1062), so the two archs differ here on purpose.
ggml_tensor * qwen35_loop_rms_match(struct ggml_context * ctx,
                                    ggml_tensor * x, ggml_tensor * ref);

// LoopCD-Hidden at the trunk's seam (SPEC §4, the LoopCD work), between the last core pass's exit and the
// coda:   ext = mf + omega*(mf - rf), then rms_match(ext, mf), one extent per token.
//
// The arithmetic is not written twice. It is the ported builder loop_cd_hidden (src/loop-cd.h, defined
// at src/models/qwen4exp-loop.cpp:716, which Flash-Next's 0413 shipped), called through the hc = 1 view
// of this arch's stream: mf and rf are [n_embd, n_tokens] here, not [d, hc, n], so the builder is handed
// [d, 1, n] and LLAMA_LOOP_CD_RMS_GLOBAL reduces the whole [n_embd] of a token - which is SPEC §3.4's
// _rms_match extent exactly, and why this arch has no rms_mode: no loop.loop_cd_rms_mode key is read and
// there is no per-stream arm to select. The result is reshaped back to [n_embd, n_tokens] for the coda.
//
// omega 0 returns mf itself, node-free (the builder's own early return, loop_math.py:519-520). That is
// what makes an inert file 0419's graph rather than a graph that computes an identity.
//
// outlier_thresh is deliberately not an argument. v1 of this artifact reserves the rail (SPEC §4, D-5):
// the key loads and is reported, and no caller can hand the builder a threshold.
ggml_tensor * qwen35_loop_cd(struct ggml_context * ctx, ggml_tensor * mf, ggml_tensor * rf,
                             float omega, bool rms_match);

// workspace_entry.forward (:478-507, SPEC §3.4):
//   af = anchor_hidden, sf = the previous pass's exit state (m_prev), both [H, nt]
//   na = RMSNorm(af)*norm_a, ns = RMSNorm(sf)*norm_s     (1.0-centred weights)
//   s_hat = rms_match(ns, af)
//   delta = entry_b(entry_a(concat[ns ; na]))            ([2H,128] then [128,H])
//   out = af + tanh(gs)*(s_hat - af) + gm*delta
// gs and gm are the gate sums of g_state_* and g_mix_* at (pe, re); gs is bounded
// by tanh, gm is NOT bounded (SPEC §3.4, R5).
ggml_tensor * qwen35_loop_entry(struct ggml_context * ctx,
                                ggml_tensor * af, ggml_tensor * sf,
                                int pe, int re, int H,
                                ggml_tensor * norm_s, ggml_tensor * norm_a,
                                ggml_tensor * g_state_base,
                                ggml_tensor * g_state_pass, ggml_tensor * g_state_rem,
                                ggml_tensor * g_mix_base,
                                ggml_tensor * g_mix_pass, ggml_tensor * g_mix_rem,
                                ggml_tensor * entry_a, ggml_tensor * entry_b);

// core_step mixer (:545-570, SPEC §3.4), the first form because this artifact is
// single-stream: x + dk*x + g*delta with u = RMSNorm(m_prev)*mix_norm and
// delta = mix_b(mix_a(u)). dk (dkappa) is unbounded like g (gamma).
ggml_tensor * qwen35_loop_mixer(struct ggml_context * ctx,
                                ggml_tensor * x, ggml_tensor * m_prev,
                                int pe, int re, int H,
                                ggml_tensor * mix_norm,
                                ggml_tensor * gamma_base, ggml_tensor * dk_base,
                                ggml_tensor * gamma_pass, ggml_tensor * gamma_rem,
                                ggml_tensor * dkappa_pass, ggml_tensor * dkappa_rem,
                                ggml_tensor * mix_a, ggml_tensor * mix_b);

// One LoRA site's delta (SPEC §3.4, §10 R8):
//   y = base(x) + scale * B(gate * (A x)), gate = 1 + pass_row + rem_row on the
//   RANK axis. a is [in, rank], b is [rank, out] in GGUF order, so no transpose
//   appears here; scale = lora_alpha / lora_rank (2.0 for v3).
// Returns the delta only — the caller adds it to the base projection's result, and
// must not fold it into the (quantised) base weight.
ggml_tensor * qwen35_loop_lora_delta(struct ggml_context * ctx,
                                     ggml_tensor * x,
                                     ggml_tensor * a, ggml_tensor * b,
                                     ggml_tensor * pass_t, ggml_tensor * rem_t,
                                     int pe, int re, int rank, float scale,
                                     const char * name);

// A scalar F32 constant, for the epsilons the reference adds inside rms().
ggml_tensor * qwen35_loop_scalar(struct ggml_context * ctx, float v);

#endif // QWEN35_LOOP_H
