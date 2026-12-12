// GGML OpenCL DPAS flash-attention prompt kernels - pure dispatch decision, no device.
//
// ggml-opencl-fa-dpas-route.h - which head sizes the DPAS prompt kernel
// (flash_attn_dpas.cl, built once per head size with -DDK=) covers, and which
// entry of the backend's kernel arrays a call uses, as one pure function (no cl_
// call, no backend state), so a CPU test can drive every case,
// tests/test-opencl-fa-dpas-route.cpp. The build loop and the dispatcher share
// the rule, so a call cannot be mapped to an entry the build never fills.
//
// Entries:
//   0  head 256 (the Qwens), every K/V form
//   1  head 128 (Mistral Small 24B), every K/V form
//   2  head 512: not a request's head size but the sinks carve-out, reached by
//      its own conditions (two work-groups a head, one a half of V's columns)
//      and built on first use. A call that only says 512 stays on the fallback,
//      so this entry is never returned.
//   3  head 64 with an f16 K/V cache (GPT-OSS 20B): the plain prompt. The
//      FA_CARRY and quantized K/V forms are not built there, nor are the decode
//      kernels' bias variants; the prompt kernel reads the indexed bias itself.
//      The dispatcher passes the cache type as GGML_OPENCL_FA_DPAS_64 allows, unset on.
//
// Anything else, an asymmetric head (d_head_v != d_head_q) included, has no
// DPAS kernel; flash_attn_f32_f16.cl takes those prompts.

#ifndef GGML_OPENCL_FA_DPAS_ROUTE_H
#define GGML_OPENCL_FA_DPAS_ROUTE_H

#define GGML_CL_FA_DPAS_IDX_512 2   // the sinks carve-out, built on first use
#define GGML_CL_FA_DPAS_IDX_64  3   // head 64, f16 K/V cache, sub-group 16 build

#ifdef FA_DPAS_ROUTE_RED
#  define GGML_CL_FA_DPAS_NIDX 3    // compiled before the widening, for the red run
#else
#  define GGML_CL_FA_DPAS_NIDX 4    // the kernel arrays' size and the build loop's bound
#endif

// the entry for a prompt's head sizes, -1 when no DPAS kernel covers it.
// f16kv: the K/V cache holds f16, not q8_0 / q4_0
static inline int ggml_cl_fa_dpas_idx(int dk, int dv, int f16kv) {
    if (dk != dv) {
        return -1;
    }
    if (dk == 256) {
        return 0;
    }
    if (dk == 128) {
        return 1;
    }
#ifdef FA_DPAS_ROUTE_RED
    (void) f16kv;
    return -1;
#else
    return dk == 64 && f16kv ? GGML_CL_FA_DPAS_IDX_64 : -1;
#endif
}

// the -DDK= of an entry, what the build loop compiles it with
static inline int ggml_cl_fa_dpas_dk(int idx) {
    return idx == 0 ? 256 : idx == 1 ? 128 : idx == GGML_CL_FA_DPAS_IDX_512 ? 512 :
           idx == GGML_CL_FA_DPAS_IDX_64 ? 64 : -1;
}

// whether the startup builds the entry (the 512 form comes on first use)
static inline int ggml_cl_fa_dpas_startup(int idx) {
    return idx >= 0 && idx < GGML_CL_FA_DPAS_NIDX && idx != GGML_CL_FA_DPAS_IDX_512;
}

// whether the entry has the whole build family: the FA_CARRY and the quantized
// K/V forms here, the GQA decode kernels beside it. The head-64 entry is the
// plain prompt kernel only, so its calls keep today's route in all those forms
static inline int ggml_cl_fa_dpas_full(int idx) {
    return idx == 0 || idx == 1;
}

#endif // GGML_OPENCL_FA_DPAS_ROUTE_H
