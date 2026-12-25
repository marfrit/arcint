// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// Two remaining lossless Hyper-Connection (HC) decode fusions for Qwen4-35B-A3B
// and Qwen3.8-Flash-Next (patch 0494 already covers mv_scale_act, hc_post_gate,
// hc_post_norm, mv_hc_pre, and shexp_gate_add):
//
//   1. kernel_hc_post_rinv_f32  (modelled on inferzero's hc_combine_rms / ARC_HC_RINV)
//      Combines the sublayer output into each residual stream c and writes that
//      stream's next-mixer 1 / rms (`rinv[m * HC + c]`) in the same launch,
//      saving a separate reduction pass over all HC streams before hc_down.
//      (Unlike 0494's hc_post_norm, this leaves the streams un-normalized in
//      place and emits only the scalar rinv per stream.)
//
//   2. kernel_mv_hc_pre_q8_1_sg (modelled on inferzero's ARC_HC_UP1_QUANT:
//      B70 UD-Q4_K_XL 87.6 -> 73.1 ms, +1.1% decode at 16K)
//      Given the mixed f32 row written by DSV4_HC_PRE (mv_hc_pre), immediately
//      quantizes it into arcint's two-term q8_1 activation layout (xq, xd, xs,
//      matching kernel_quantize_q8_1_sg in mul_mv_kq_q8_1.cl, patch 0000-01)
//      so the following K-quant/Q8_0 matvec needs no separate quantize launch.
//
// Integration notes:
//   - Gate each behind an opt-in switch (e.g. GGML_OPENCL_HC_POST_RINV=1 and
//     GGML_OPENCL_HC_PRE_Q8_1=1) with a _CHECK=1 arm comparing every byte
//     against the unfused chain before flipping any default.
//   - Verify exact reduction order matches kernel_rms_norm_mul /
//     kernel_quantize_q8_1_sg on B70 (zero differing bytes in CHECK).

#ifdef HC_DECODE_FUSIONS_DRAFT_REFERENCE

// 1. HC residual combine + next-mixer per-stream 1 / rms (one WG per (stream, row))
//    grid: (256, HC, nrows), local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_hc_post_rinv_f32(
        global float       * res,       // [nrows, HC, E], updated in place
        global const float * out,       // [nrows, E], sublayer output
        global const float * inject,    // [nrows, ld], raw scatter weights (pre-sigmoid)
        int ld, int off, int E, int HC, float eps,
        global float       * rinv) {    // [nrows, HC], output 1 / rms per stream
    const int li = (int) get_local_id(0);
    const int ls = (int) get_local_size(0);
    const int c  = (int) get_group_id(1);
    const int m  = (int) get_group_id(2);
    const float w = 2.0f / (1.0f + exp(-inject[(ulong) m * (ulong) ld + (ulong) (off + c)] / (float) HC));
    global float * xr = res + ((ulong) m * (ulong) HC + (ulong) c) * (ulong) E;
    global const float * orow = out + (ulong) m * (ulong) E;

    float ss = 0.0f;
    for (int i = li; i < E; i += ls) {
        const float v = xr[i] + w * orow[i];
        xr[i] = v;
        ss += v * v;
    }
    ss = work_group_reduce_add(ss);
    if (li == 0) {
        rinv[m * HC + c] = rsqrt(ss / (float) E + eps);
    }
}

// 2. Two-term q8_1 activation quantize helper for one 32-value block inside a
//    16-lane sub-group (verbatim arithmetic of kernel_quantize_q8_1_sg in
//    mul_mv_kq_q8_1.cl, patch 0000-01). Can be called as the epilogue of
//    hc_pre / mv_hc_pre when the mixed row fits one work-group (E % 32 == 0).
static inline void hc_quant32_q8_1_sg16(
        const float v0, const float v1, int lane, int b, int n,
        global char * xq, global float * xd, global float * xs) {
    float amax = fmax(fabs(v0), fabs(v1));
    float sum  = v0 + v1;
    amax = sub_group_reduce_max(amax);
    sum  = sub_group_reduce_add(sum);

    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    const char q0  = convert_char_sat_rte(v0 * id);
    const char q1  = convert_char_sat_rte(v1 * id);
    const float r0 = v0 - d * (float) q0;
    const float r1 = v1 - d * (float) q1;
    float rmax = sub_group_reduce_max(fmax(fabs(r0), fabs(r1)));

    const float d2  = rmax / 127.0f;
    const float id2 = d2 > 0.0f ? 1.0f / d2 : 0.0f;
    xq[b * 32 + lane]          = q0;
    xq[b * 32 + 16 + lane]     = q1;
    xq[n + b * 32 + lane]      = convert_char_sat_rte(r0 * id2);
    xq[n + b * 32 + 16 + lane] = convert_char_sat_rte(r1 * id2);
    if (lane == 0) {
        xd[b]          = d;
        xd[n / 32 + b] = d2;
        xs[b]          = sum;
    }
}

// Standalone fused HC_PRE weighted sum + two-term q8_1 quantize for 1 token.
// Each 16-lane sub-group owns one 32-value block of the mixed row: writes both
// the f32 mixed row (for non-q8_1 consumers) and (xq, xd, xs) for the matvec
// immediately following it.
// grid: (E / 32 * 16, 1, 1), local: (min(E / 32 * 16, 256), 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_hc_pre_q8_1_f32(
        global const float * streams,   // [HC, E]
        global const float * gates,     // [HC], pre-applied or softmaxed weights
        int E, int HC,
        global float * mixed_out,       // [E] f32 output (nullable if unused)
        global char  * xq,              // [2 * E] int8 codes + residual codes
        global float * xd,              // [2 * (E / 32)] scales + residual scales
        global float * xs) {            // [E / 32] per-32 float sums
    const int b    = (int) get_global_id(0) / 16;
    const int lane = (int) get_sub_group_local_id();
    if (b * 32 >= E) {
        return;
    }
    const int i0 = b * 32 + lane;
    const int i1 = i0 + 16;
    float v0 = 0.0f, v1 = 0.0f;
    for (int c = 0; c < HC; ++c) {
        const float gc = gates[c];
        global const float * sr = streams + (ulong) c * (ulong) E;
        v0 += gc * sr[i0];
        v1 += gc * sr[i1];
    }
    if (mixed_out != (global float *) 0) {
        mixed_out[i0] = v0;
        mixed_out[i1] = v1;
    }
    hc_quant32_q8_1_sg16(v0, v1, lane, b, E, xq, xd, xs);
}

#endif // HC_DECODE_FUSIONS_DRAFT_REFERENCE
