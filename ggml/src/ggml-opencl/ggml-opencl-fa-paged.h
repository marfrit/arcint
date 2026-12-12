#pragma once

// The paged FLASH_ATTN_EXT predicate (0119's page table, 0122/0123z's kernels),
// as plain data so a device-free test drives the same logic the backend's
// supports_op runs and the dispatcher aborts on (arcint's
// tests/test_fa_paged_predicate.cpp). The kernel improvements live in
// flash_attn_gqa_dpas.cl (decode) and flash_attn_dpas.cl's conversion
// (prefill); a false here must mean the kernel cannot read the case, and a
// true must mean the dispatcher takes the GQA decode kernel or the f16-block
// prefill conversion -- the two forms that read a page table.
//
// Patch 0123zzzzz6 (I5 review C/D): one predicate for both sides. The shape's
// rows, mask and op params and the caps' built kernels and switches decide the
// form; the dispatcher calls it before choosing, so supports_op cannot accept a
// shape the dispatcher would abort on.

#include "ggml.h"

#include <algorithm>
#include <cstdint>

struct ggml_cl_fa_paged_shape {
    // tensor types, as enum ggml_type values
    int q_type, k_type, v_type;
    // q rows, heads, streams; k/v head width, heads, streams
    int64_t q_ne1, q_ne2, q_ne3;
    int64_t k_ne0, k_ne2, k_ne3;
    int64_t v_ne0, v_ne2, v_ne3;
    // the attention mask beside the op: type, rows, columns, heads, streams
    bool    mask_present;
    int     mask_type;
    int64_t mask_ne0, mask_ne1, mask_ne2, mask_ne3;
    // the op's params: ALiBi slope, logit softcap, sinks present
    float   max_bias, logit_softcap;
    bool    sinks_present;
    // causal attention, the batch of K/V batches, the page table's shape
    bool    causal;
    int64_t n_batch;
    bool    table_ok;
    // the ring rows are whole pages and its K/V pair is present or absent together
    bool    ring_ok;
};

struct ggml_cl_fa_paged_caps {
    // the GQA decode kernels (direct and staged) and the f16 conversion and
    // carry prefill kernels are built, for this K/V pair at head size 256
    // (0131k: kernels_prefill also needs the pair's own prompt kernel, which the
    // dispatcher's prompt branch requires before it reaches the conversion)
    bool kernels_gqa_direct, kernels_gqa_staged, kernels_prefill;
    // the Intel split decode kernel for this pair is built (0123's q1 split)
    bool split_decode;
    // one work-group holds `tiles` 8-row (head, token) tiles
    int  tiles;
    // GGML_OPENCL_FA_WIDE_VERIFY and GGML_OPENCL_FA_INTEL_SPLIT switches
    bool wide_on, intel_split_on;
    // 0131k: the split decode's merge kernel at head size 256, which every GQA decode
    // launch reads (split_decode implies it; the wide call needs it on its own)
    bool merge;
};

// the KV pair the kernels were built for
static inline bool ggml_cl_fa_paged_kv_ok(const ggml_cl_fa_paged_shape & s) {
    // the agent's cache pair and the other pairs the kernels were built for.
    // The enum's values are ggml.h's: Q4_0 is 2, Q8_0 is 8 -- window 228 showed a
    // literal 4 for Q4_0, which declined the agent's pair and accepted f16 only.
    const bool kv_ok =
        (s.k_type == GGML_TYPE_Q8_0 && s.v_type == GGML_TYPE_Q4_0) ||
        (s.k_type == GGML_TYPE_Q8_0 && s.v_type == GGML_TYPE_Q8_0) ||
        (s.k_type == GGML_TYPE_Q4_0 && s.v_type == GGML_TYPE_Q4_0) ||
        (s.k_type == GGML_TYPE_F16    && s.v_type == GGML_TYPE_F16);
    return kv_ok;
}

// 0131k: the slot of a quantized K/V pair in the Intel split decode's kernel array
// (q_q1_split_intel: q8q8, q8q4, q4q4, the dispatcher's kvq order); -1 for any other
// pair. The GQA arrays index from f16 at 0, so their index is this slot + 1; the caps
// used that index here, which read the next pair's split and, for q4/q4, past the array
static inline int ggml_cl_fa_paged_split_slot(int k_type, int v_type) {
    return k_type == GGML_TYPE_Q8_0 && v_type == GGML_TYPE_Q8_0 ? 0
         : k_type == GGML_TYPE_Q8_0 && v_type == GGML_TYPE_Q4_0 ? 1
         : k_type == GGML_TYPE_Q4_0 && v_type == GGML_TYPE_Q4_0 ? 2 : -1;
}

// the tensor shapes the kernels index
static inline bool ggml_cl_fa_paged_shape_ok(const ggml_cl_fa_paged_shape & s) {
    return s.q_type == GGML_TYPE_F32 && s.q_ne1 >= 1 && s.q_ne3 == 1 &&
           s.k_ne0 == 256 && s.v_ne0 == 256 &&
           s.k_ne3 == 1 && s.v_ne3 == 1 &&
           s.k_ne2 > 0 && s.v_ne2 == s.k_ne2 && s.q_ne2 % s.k_ne2 == 0;
}

// the mask the kernels read: an f16 mask a page wide per query row; a call
// without a mask attends the whole page table
static inline bool ggml_cl_fa_paged_mask_ok(const ggml_cl_fa_paged_shape & s) {
    return !s.mask_present ||
           (s.mask_type == GGML_TYPE_F16 && s.mask_ne1 >= s.q_ne1 && s.mask_ne2 >= 1);
}

// no ALiBi, no softcap, no sinks: the paged kernels take plain attention
static inline bool ggml_cl_fa_paged_params_ok(const ggml_cl_fa_paged_shape & s) {
    return !s.sinks_present && s.max_bias == 0.0f && s.logit_softcap == 0.0f;
}

// the form the dispatcher takes for this shape: 1 = GQA decode (one work-group
// per KV head and split), 2 = f16-block prefill conversion, 0 = no paged form
static inline int ggml_cl_fa_paged_form(const ggml_cl_fa_paged_shape & s, const ggml_cl_fa_paged_caps & c) {
    if (!s.table_ok || !ggml_cl_fa_paged_kv_ok(s) || !ggml_cl_fa_paged_shape_ok(s) ||
        !ggml_cl_fa_paged_mask_ok(s) || !ggml_cl_fa_paged_params_ok(s) || !s.ring_ok) {
        return 0;
    }
    const int64_t G = s.q_ne2 / s.k_ne2;
    // 0131k: the dispatcher's own order, so supports_op accepts exactly the shapes
    // that end on a kernel reading the table. Before, the 1-8-row clause checked the
    // split kernel alone (the A770 builds the split but no GQA kernel: accepted here,
    // aborted there), and every other shape counted as the conversion, which takes
    // only 9+ rows.
    // A decode of r rows runs on the GQA kernel, which reads the table: the split
    // decode (intel_q_decode) only opens that path, and the dispatcher then needs
    // the direct kernel (the staged form is built only beside it, and 4+ rows take
    // the direct one) and G*r within the 8-row (head, token) tiles
    const auto gqa_decode = [&](int64_t r) {
        return c.kernels_gqa_direct && c.split_decode && c.intel_split_on && G*r <= (int64_t) c.tiles*8;
    };
    const bool row_call = s.n_batch == 1 && s.mask_present && s.mask_ne2 == 1;
    if (!s.causal) {
        // 1-8 rows: the GQA decode, or nothing (the conversion does not take them)
        if (s.q_ne1 >= 1 && s.q_ne1 <= 8) {
            return gqa_decode(s.q_ne1) ? 1 : 0;
        }
        // 9-64 rows in one wide GQA call (0124: one batch, one stream's mask)
        if (s.q_ne1 <= 64 && row_call && c.wide_on && c.kernels_gqa_direct && c.merge &&
            G*s.q_ne1 <= (int64_t) c.tiles*8) {
            return 1;
        }
        // 0131m: 0028's row blocks take no paged call (they ran outside the overlap's
        // chain); the rest goes to the conversion below
    }
    // 9+ rows otherwise (causal ones too): the f16 conversion, which reads the table
    if (s.q_ne1 > 8 && c.kernels_prefill) {
        return 2;
    }
    return 0;
}

// true exactly where the kernels handle a paged case
static inline bool ggml_cl_fa_paged_ok(const ggml_cl_fa_paged_shape & s, const ggml_cl_fa_paged_caps & c) {
    return ggml_cl_fa_paged_form(s, c) != 0;
}

// the reason a shape was declined, for the DOWNGRADE line and the debug print
static inline const char * ggml_cl_fa_paged_reason(const ggml_cl_fa_paged_shape & s, const ggml_cl_fa_paged_caps & c) {
    if (!s.table_ok)             return "page-table";
    if (!ggml_cl_fa_paged_kv_ok(s)) return "kv-type";
    if (!ggml_cl_fa_paged_shape_ok(s)) return "shape";
    if (!ggml_cl_fa_paged_mask_ok(s)) return "mask";
    if (!ggml_cl_fa_paged_params_ok(s)) return "sinks-alibi-softcap";
    if (!s.ring_ok)               return "ring";
    if ((s.q_ne2/s.k_ne2)*std::min<int64_t>(s.q_ne1, 8) > (int64_t) c.tiles*8) return "rows";
    if (!c.kernels_gqa_direct && !c.kernels_gqa_staged &&
        !c.kernels_prefill)       return "no-kernel";
    return "no-form";
}
