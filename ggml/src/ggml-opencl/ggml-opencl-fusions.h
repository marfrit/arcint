#pragma once
// 0284: the OpenCL backend's declared fusions (the trace's fusion_catalogue) and the state of each in a run, pure
// (CPU-testable). The table is the node loop's 19 fusions in loop order, one entry a line; the state reads the
// facts the loop's gates read, filled by ggml-opencl.cpp.
// 0286: the table and the state rule. GGML_OPENCL_DISABLE_FUSION first (off, every fusion); then the fusion's own
// switch (off); then a kernel, a device family or a build this process lacks (downgraded, the reason in the
// DOWNGRADE key grammar); else on. Red arms (GGML_FTRACE_RED, never defined by a product build): 18, 19; 21, 22,
// 23 (0292).
// 0292: the conv tail (0283) is two more fusions of the node loop, and GGML_OPENCL_FUSE_CONV_ADD is a mode (0 off,
// 1 item C alone, 2 item C and the tail; unset 2 since 0288): 21 entries, the mode and the tail's kernels as facts.
// The GPT-OSS routing tops (bias add, argsort, gather, softmax over k) are the catalogue's last entry: the loop
// runs that arm before the MoE epilogue arms, but a table appended to keeps every earlier entry's id, so a reader of
// an older trace still names the same fusion. The dense matvec's bias arm (mm_bias) opens its window one node
// earlier on the same ADD, so it yields the ADD the routing span leads: the span's seven skipped nodes stay.
#include "ggml-ftrace.h"

#include <cstdlib>

#define GGML_CL_FUSION_COUNT 23

struct ggml_cl_fusion_desc {
    const char * name;
    const char * chains;   // JSON text
    const char * sw;       // the switch text
};

struct ggml_cl_fusion_facts {
    bool         disable_fusion;          // GGML_OPENCL_DISABLE_FUSION set
    bool         adreno_build;            // GGML_OPENCL_USE_ADRENO_KERNELS defined
    bool         family_ok;               // gpu_family INTEL or ADRENO
    bool         fuse_ngpt, fuse_cpy_run, fuse_moe_bias_glu, fuse_moe_bias_combine, fuse_moe_combine;
    bool         fuse_rms_add, fuse_qk_norm_rope, fuse_mm_glu, fuse_mm_bias;
    bool         fuse_moe_route_gptoss;    // the GPT-OSS routing tops' switch
    int          fuse_0049, fuse_0050;
    int          fuse_conv_add;           // GGML_OPENCL_FUSE_CONV_ADD's mode: 0 off, 1 item C alone, 2 item C and the tail
    const char * env_scale_act;           // getenv("GGML_OPENCL_FUSE_SCALE_ACT"), NULL unset
    const char * env_topk_moe;            // getenv("GGML_OPENCL_FUSE_TOPK_MOE"), NULL unset
    bool         k_ngpt_slerp, k_scale_act, k_cpy_run, k_topk_moe, k_topk_moe_sigmoid;
    bool         k_rms_norm_mul_rope, k_sigmoid_mul, k_ssm_conv_add;   // k_ssm_conv_add: both conv-add kernels
    bool         k_ssm_conv_tail;         // both conv-tail kernels (0283)
    bool         k_mm_bias;               // the flat q5_0, flat q8_0 and slice-sum kernels all exist
    bool         k_moe_route;             // the routing tops' kernel
};

struct ggml_cl_fusion_verdict {
    int          state;    // a GGML_FTRACE_FUSION_* value; -1 for an id outside 0..GGML_CL_FUSION_COUNT-1
    const char * reason;   // NULL for ON and for -1
};

// the node loop's 23 fusions in loop order, one entry a line: the name its groups carry, its chains, its switch.
// The routing tops' arm runs before the MoE epilogue arms and its entry sits last.
static const ggml_cl_fusion_desc ggml_cl_fusion_descs[GGML_CL_FUSION_COUNT] = {
    { "ngpt", "[[\"RMS_NORM\",\"SCALE\",\"SUB\",\"MUL\",\"ADD\",\"RMS_NORM\",\"SCALE\"]]", "GGML_OPENCL_FUSE_NGPT (default on; 0 turns it off)" },
    { "scale_act", "[[\"SCALE\",\"SILU\"],[\"SCALE\",\"SIGMOID\",\"SCALE\"],[\"SCALE\",\"SIGMOID\"]]", "GGML_OPENCL_FUSE_SCALE_ACT (default on; 0 turns it off)" },
    { "cpy_run", "[[{\"op\":\"CPY\",\"repeat\":true}]]", "GGML_OPENCL_FUSE_CPY_RUN (default on; 0 turns it off)" },
    { "topk_moe", "[[\"SOFT_MAX\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"CLAMP\",\"DIV\"]]", "GGML_OPENCL_FUSE_TOPK_MOE (default on; 0 turns it off)" },
    { "topk_moe_sigmoid", "[[\"SIGMOID\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"CLAMP\",\"DIV\"],[\"SIGMOID\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"SCALE\",\"DIV\"],[\"SIGMOID\",\"ADD\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"CLAMP\",\"DIV\"],[\"SIGMOID\",\"ADD\",\"ARGSORT\",\"GET_ROWS\",\"SUM_ROWS\",\"SCALE\",\"DIV\"]]", "GGML_OPENCL_FUSE_TOPK_MOE (default on; 0 turns it off)" },
    { "norm_mul_add", "[[\"NORM\",\"MUL\",\"ADD\"]]", "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" },
    { "group_norm_mul_add", "[[\"GROUP_NORM\",\"MUL\",\"ADD\"]]", "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" },
    { "moe_bias_glu", "[[\"MUL_MAT_ID\",\"ADD_ID\",\"MUL_MAT_ID\",\"ADD_ID\",\"SWIGLU_OAI\"]]", "GGML_OPENCL_FUSE_MOE_BIAS_GLU (default on; 0 turns it off)" },
    { "moe_bias_combine", "[[\"ADD_ID\",\"MUL\",{\"op\":\"ADD\",\"repeat\":true}]]", "GGML_OPENCL_FUSE_MOE_BIAS_COMBINE and GGML_OPENCL_FUSE_MOE_COMBINE (default on; 0 in either turns it off)" },
    { "moe_combine", "[[\"MUL\",{\"op\":\"ADD\",\"repeat\":true}]]", "GGML_OPENCL_FUSE_MOE_COMBINE (default on; 0 turns it off)" },
    { "mm_bias", "[[\"MUL_MAT\",\"ADD\"]]", "GGML_OPENCL_FUSE_MM_BIAS (default on; 0 turns it off)" },
    { "rms_norm_mul_add", "[[\"RMS_NORM\",\"MUL\",\"ADD\"]]", "GGML_OPENCL_FUSE_RMS_ADD (default on; 0 turns it off)" },
    { "rms_norm_mul_rope", "[[\"RMS_NORM\",\"MUL\",\"ROPE\"]]", "GGML_OPENCL_FUSE_QK_NORM_ROPE (default off; 1 turns it on)" },
    { "rms_norm_mul", "[[\"RMS_NORM\",\"MUL\"]]", "GGML_OPENCL_DISABLE_FUSION (set: every fusion off)" },
    { "gdn_cpy", "[[\"GATED_DELTA_NET\",\"CPY\"]]", "GGML_OPENCL_FUSE_0050 bit 1 (default 3: on)" },
    { "sigmoid_mul", "[[\"SIGMOID\",\"MUL\"]]", "GGML_OPENCL_FUSE_0049 bit 4 (default 7: on)" },
    { "ssm_conv_add", "[[\"SSM_CONV\",\"ADD\"]]", "GGML_OPENCL_FUSE_CONV_ADD (default tail: on; 1, on, true, yes: on, item C alone; 0, off, false, no: off)" },
    { "ssm_conv_add_scale", "[[\"SSM_CONV\",\"ADD\",\"SCALE\"]]", "GGML_OPENCL_FUSE_CONV_ADD (default tail: on; 1, on, true, yes: off, item C alone; 0, off, false, no: off)" },
    { "ssm_conv_add_scale_add", "[[\"SSM_CONV\",\"ADD\",\"SCALE\",\"ADD\"]]", "GGML_OPENCL_FUSE_CONV_ADD (default tail: on; 1, on, true, yes: off, item C alone; 0, off, false, no: off)" },
    { "ssm_conv_silu", "[[\"SSM_CONV\",\"SILU\"]]", "GGML_OPENCL_FUSE_0049 bit 2 (default 7: on)" },
    { "rms_norm_scale", "[[\"RMS_NORM\",\"SCALE\"]]", "GGML_OPENCL_FUSE_0049 bit 1 (default 7: on)" },
    { "mul_mat_glu", "[[\"MUL_MAT\",\"MUL_MAT\",\"REGLU\"],[\"MUL_MAT\",\"MUL_MAT\",\"GEGLU\"],[\"MUL_MAT\",\"MUL_MAT\",\"SWIGLU\"],[\"MUL_MAT\",\"MUL_MAT\",\"GEGLU_ERF\"],[\"MUL_MAT\",\"MUL_MAT\",\"GEGLU_QUICK\"],[\"MUL_MAT\",\"MUL_MAT\",\"SWIGLU_CLAMP\"],[\"MUL_MAT\",\"MUL_MAT\",\"SITU\"]]", "GGML_OPENCL_FUSE_MM_GLU (default on; 0 turns it off; Adreno builds only)" },
    { "moe_route_gptoss", "[[\"ADD\",\"RESHAPE\",\"ARGSORT\",\"VIEW\",\"GET_ROWS\",\"RESHAPE\",\"SOFT_MAX\",\"RESHAPE\"]]", "GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS (default on; 0 turns it off)" },
};

static inline const ggml_cl_fusion_desc * ggml_cl_fusion_table(void) {
    return ggml_cl_fusion_descs;
}

static inline ggml_cl_fusion_verdict ggml_cl_fusion_state(int id, const ggml_cl_fusion_facts * f) {
    if (id < 0 || id >= GGML_CL_FUSION_COUNT || f == nullptr) {
        return { -1, nullptr };
    }

#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 18)
    if (f->disable_fusion) {
        return { GGML_FTRACE_FUSION_OFF, "GGML_OPENCL_DISABLE_FUSION is set" };
    }
#endif

    // the matchers read these two texts with atoi: set and 0 is off; unset or any other value is on
    const bool scale_act_off = f->env_scale_act != nullptr && std::atoi(f->env_scale_act) == 0;
    const bool topk_moe_off  = f->env_topk_moe  != nullptr && std::atoi(f->env_topk_moe)  == 0;

    const char * off  = nullptr;   // the fusion's own switch says no
    const char * down = nullptr;   // asked for, and this process cannot make it

    switch (id) {
        case 0:   // ngpt: the kernel before the device family, as its gate reads them
            off  = f->fuse_ngpt ? nullptr : "switched off by GGML_OPENCL_FUSE_NGPT";
            down = !f->k_ngpt_slerp ? "path=fallback reason=not-built what=ngpt_slerp" :
                   !f->family_ok    ? "path=fallback reason=device what=ngpt" : nullptr;
            break;
        case 1:   // scale_act
            off  = scale_act_off ? "switched off by GGML_OPENCL_FUSE_SCALE_ACT" : nullptr;
            down = f->k_scale_act ? nullptr : "path=fallback reason=not-built what=scale_act";
            break;
        case 2:   // cpy_run
            off  = f->fuse_cpy_run ? nullptr : "switched off by GGML_OPENCL_FUSE_CPY_RUN";
            down = f->k_cpy_run ? nullptr : "path=fallback reason=not-built what=cpy_run";
            break;
        case 3:   // topk_moe
            off  = topk_moe_off ? "switched off by GGML_OPENCL_FUSE_TOPK_MOE" : nullptr;
            down = f->k_topk_moe ? nullptr : "path=fallback reason=not-built what=topk_moe";
            break;
        case 4:   // topk_moe_sigmoid
            off  = topk_moe_off ? "switched off by GGML_OPENCL_FUSE_TOPK_MOE" : nullptr;
            down = f->k_topk_moe_sigmoid ? nullptr : "path=fallback reason=not-built what=topk_moe_sigmoid";
            break;
        case 7:   // moe_bias_glu
            off  = f->fuse_moe_bias_glu ? nullptr : "switched off by GGML_OPENCL_FUSE_MOE_BIAS_GLU";
            break;
        case 8:   // moe_bias_combine: its own switch before moe_combine's
            off  = !f->fuse_moe_bias_combine ? "switched off by GGML_OPENCL_FUSE_MOE_BIAS_COMBINE" :
                   !f->fuse_moe_combine      ? "switched off by GGML_OPENCL_FUSE_MOE_COMBINE" : nullptr;
            break;
        case 9:   // moe_combine
            off  = f->fuse_moe_combine ? nullptr : "switched off by GGML_OPENCL_FUSE_MOE_COMBINE";
            break;
        case 10:  // mm_bias: the dense matvec's bias epilogue
            off  = f->fuse_mm_bias ? nullptr : "switched off by GGML_OPENCL_FUSE_MM_BIAS";
            down = f->k_mm_bias ? nullptr : "path=fallback reason=not-built what=mm_bias";
            break;
        case 11:  // rms_norm_mul_add
            off  = f->fuse_rms_add ? nullptr : "switched off by GGML_OPENCL_FUSE_RMS_ADD";
            break;
        case 12:  // rms_norm_mul_rope
            off  = f->fuse_qk_norm_rope ? nullptr : "opt-in: GGML_OPENCL_FUSE_QK_NORM_ROPE=1 turns it on";
            down = f->k_rms_norm_mul_rope ? nullptr : "path=fallback reason=not-built what=rms_norm_mul_rope";
            break;
        case 14:  // gdn_cpy
            off  = (f->fuse_0050 & 1) ? nullptr : "GGML_OPENCL_FUSE_0050 bit 1 clear";
            break;
        case 15:  // sigmoid_mul
            off  = (f->fuse_0049 & 4) ? nullptr : "GGML_OPENCL_FUSE_0049 bit 4 clear";
            down = f->k_sigmoid_mul ? nullptr : "path=fallback reason=not-built what=sigmoid_mul";
            break;
        case 16:  // ssm_conv_add: on in the modes 1 and 2; patch 0262's own key for its kernels not built
#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 23)
            off  = f->fuse_conv_add == 0 ? "switched off by GGML_OPENCL_FUSE_CONV_ADD=0" : nullptr;
#endif
            down = f->k_ssm_conv_add ? nullptr : "op=SSM_CONV_ADD path=chain reason=not-built";
            break;
        case 17:  // ssm_conv_add_scale, 0283's four-node form
        case 18:  // ssm_conv_add_scale_add, 0283's five-node form: the mode 2 only. Item C's kernels are read before
                  // the tail's: the dispatch reaches the tail only through item C's gate, which prints 0262's key
            if (f->fuse_conv_add == 0) {
                off = "switched off by GGML_OPENCL_FUSE_CONV_ADD=0";
            } else if (f->fuse_conv_add == 1) {
#if !(defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 21)
                off = "GGML_OPENCL_FUSE_CONV_ADD=1 is item C alone: the tail not active";
#endif
            }
#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 22
            down = !f->k_ssm_conv_tail ? "op=SSM_CONV_ADD_SCALE path=conv-add reason=not-built" :   // arm 22: the tail's kernels first
                   !f->k_ssm_conv_add  ? "op=SSM_CONV_ADD path=chain reason=not-built" : nullptr;
#else
            down = !f->k_ssm_conv_add  ? "op=SSM_CONV_ADD path=chain reason=not-built" :
                   !f->k_ssm_conv_tail ? "op=SSM_CONV_ADD_SCALE path=conv-add reason=not-built" : nullptr;
#endif
            break;
        case 19:  // ssm_conv_silu
            off  = (f->fuse_0049 & 2) ? nullptr : "GGML_OPENCL_FUSE_0049 bit 2 clear";
            break;
        case 20:  // rms_norm_scale
            off  = (f->fuse_0049 & 1) ? nullptr : "GGML_OPENCL_FUSE_0049 bit 1 clear";
            break;
        case 21:  // mul_mat_glu: its kernels exist in Adreno builds only
            off  = f->fuse_mm_glu ? nullptr : "switched off by GGML_OPENCL_FUSE_MM_GLU";
            down = f->adreno_build ? nullptr : "path=fallback reason=not-built what=mul_mat_glu";
            break;
        case 22:  // moe_route_gptoss: the GPT-OSS routing tops, a kernel of its own program
            off  = f->fuse_moe_route_gptoss ? nullptr : "switched off by GGML_OPENCL_FUSE_MOE_ROUTE_GPTOSS";
            down = f->k_moe_route ? nullptr : "path=fallback reason=not-built what=moe_route_gptoss";
            break;
        default:  // 5 norm_mul_add, 6 group_norm_mul_add, 13 rms_norm_mul: only GGML_OPENCL_DISABLE_FUSION
            break;
    }

#if defined(GGML_FTRACE_RED) && GGML_FTRACE_RED == 19
    if (down != nullptr) {   // arm 19: a downgrade read before the switch
        return { GGML_FTRACE_FUSION_DOWNGRADED, down };
    }
#endif
    if (off != nullptr) {
        return { GGML_FTRACE_FUSION_OFF, off };
    }
    if (down != nullptr) {
        return { GGML_FTRACE_FUSION_DOWNGRADED, down };
    }

    return { GGML_FTRACE_FUSION_ON, nullptr };
}
