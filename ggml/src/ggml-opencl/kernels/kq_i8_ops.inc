// kq_i8_ops.inc -- the int8 DPAS expert GEMM's device-side helpers and its
// dispatch rule, shared verbatim by the int8 DPAS kernel (mul_mm_kq_i8.cl, by a
// source prepend at build time) and the device-free test
// (tests/test-opencl-kq-i8.cpp). One text, so a red mutation in the test is a
// mutation of the kernel.
//
// Evidence classes for the claims here are in contrib/llama.cpp/README.md
// (0071) and docs/campaigns/int8-dpas-prompt-experts.md.
//
// Layout references (all `code`): ggml's dequantize_row_iq3_s /
// dequantize_row_iq4_nl in ggml/src/ggml-quants.c; the plane forms the tile
// kernel already uses (patch 0022) in mul_mm_kq_f16.cl; Strata's ESIMD
// decoders (esimd_moe.dp.cpp, gate_up/down) for the signed int8 pieces and the
// q8_1 activation form.

#ifndef KQ_I8_OPS_INC
#define KQ_I8_OPS_INC

#ifdef __cplusplus
#include <cstdint>
typedef std::uint32_t kq_u32;
typedef std::uint8_t  kq_u8;
typedef std::int8_t   kq_s8;
typedef std::int16_t  kq_i16;
#define KQ_CONST const
#else
// OpenCL C: uint / uchar / char / short exist.
typedef uint   kq_u32;
typedef uchar  kq_u8;
typedef char   kq_s8;
typedef short  kq_i16;
#define KQ_CONST const constant
#endif

// little-endian 32-bit word from four bytes (the plane fields are not 4-byte
// aligned in every tensor, so no uint loads)
static inline kq_u32 kq_i8_u32(const kq_u8 *b) {
    return (kq_u32)b[0] | ((kq_u32)b[1] << 8) | ((kq_u32)b[2] << 16) | ((kq_u32)b[3] << 24);
}

// Four sign bits of a IQ2-family nibble -> 0xFF in the bytes to negate, then
// negate by (g ^ mask) + mask: one add and one xor a byte, no carry or borrow
// crosses a byte because no grid value is 0 (IQ3_S grid values are 1..15).
static inline kq_u32 kq_i8_signs4(kq_u32 g, kq_u32 nib) {
    const kq_u32 m = ((nib * 0x00204081u) & 0x01010101u);
    return (g ^ (m * 255u)) + m;
}

// IQ3_S: one 32-weight block of one row as eight packed dwords of signed int8
// values (values 4i..4i+3 in w[i]), from the planes the tile kernel holds:
// q0/q1 the 8 qs bytes, qh the high-index byte, s0 the 4 sign bytes, grid =
// iq3s_grid (512 uint32 entries from ggml-common.h / ggml-quants.c, each four
// codebook bytes). Same arithmetic as dequantize_row_iq3_s: for r = 0..7, qsw
// byte r&3 of q0/q1, its 9th index bit is qh bit r; signs nibble r&1 of signs
// byte r/2 (low nibble for the even r, high for the odd one).
static inline void kq_i8_decode_iq3s(kq_u32 q0, kq_u32 q1, kq_u32 s0, kq_u32 qh,
                                     KQ_CONST kq_u32 *grid, kq_u32 w[8]) {
    for (int r = 0; r < 8; ++r) {
        const kq_u32 qsw = r < 4 ? q0 : q1;
        const kq_u32 idx = ((qsw >> (8 * (r & 3))) & 0xFFu) | (((qh >> r) & 1u) << 8);
        const kq_u32 nib = (s0 >> (8 * (r >> 1))) >> (4 * (r & 1));
        w[r] = kq_i8_signs4(grid[idx], nib & 0xFu);
    }
}

// IQ4_NL: one 32-value block of one row as eight packed dwords. The 16 stored
// bytes are 4-bit codes; dequantize_row_iq4_nl's order is values k = j and
// k = 16 + j for stored byte j (low nibble first), so dwords 0..3 are the low
// nibbles and dwords 4..7 the high ones. kv = kvalues_iq4nl as 16 signed
// bytes; no rounding, the codebook is already int8.
static inline void kq_i8_decode_iq4nl(kq_u32 qd0, kq_u32 qd1, kq_u32 qd2, kq_u32 qd3,
                                      KQ_CONST kq_s8 *kv, kq_u32 w[8]) {
    const kq_u32 qd[4] = { qd0, qd1, qd2, qd3 };
    for (int j = 0; j < 4; ++j) {
        const kq_u32 q = qd[j];
        const kq_u32 l0 = (kq_u32)(kq_u8)kv[q & 0xFu],      l1 = (kq_u32)(kq_u8)kv[(q >> 8) & 0xFu];
        const kq_u32 l2 = (kq_u32)(kq_u8)kv[(q >> 16) & 0xFu], l3 = (kq_u32)(kq_u8)kv[(q >> 24) & 0xFu];
        const kq_u32 h0 = (kq_u32)(kq_u8)kv[(q >> 4) & 0xFu],  h1 = (kq_u32)(kq_u8)kv[(q >> 12) & 0xFu];
        const kq_u32 h2 = (kq_u32)(kq_u8)kv[(q >> 20) & 0xFu], h3 = (kq_u32)(kq_u8)kv[(q >> 28) & 0xFu];
        w[j]     = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
        w[j + 4] = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
    }
}

// IQ3_S's per-32 weight scale from a 256-block's 4 scale bytes: nibble p&1 of
// byte p>>1, factor d * (1 + 2 sc) (dequantize_row_iq3_s).
static inline int kq_i8_iq3s_sc(kq_u8 scale_byte, int p) {
    return (scale_byte >> (4 * (p & 1))) & 0xFu;
}

// q8_1 activation quantization of one 32-value block, llama.cpp's q8_1 grid
// (ggml quantize_row_q8_1): scale = amax / 127, code = round(x / scale) with
// round half away from zero. Strata's kernels build the same values in ESIMD
// (esimd_moe.dp.cpp quantize_rows: adj = +-0.5, convert). The integer sum q8_1
// also stores is NOT needed by this kernel form: each 32-block's int32 DPAS
// product is converted to float and scaled by (weight scale x activation
// scale), which replaces the integer mad on a per-super-block accumulator.
static inline float kq_i8_amax32(const float *x) {
    float a = 0.f;
    for (int i = 0; i < 32; ++i) {
        const float v = x[i] < 0.f ? -x[i] : x[i];
        a = v > a ? v : a;
    }
    return a;
}

static inline void kq_i8_quant32(const float *x, kq_s8 q[32], float *scale) {
    const float amax = kq_i8_amax32(x);
    const float d = amax / 127.f;
    const float id = amax > 0.f ? 127.f / amax : 0.f;
    for (int i = 0; i < 32; ++i) {
        const float y = x[i] * id;
        q[i] = (kq_s8)(y < 0.f ? y - 0.5f : y + 0.5f);   // truncation toward zero
    }
    *scale = d;
}

// ---- the block indices ----
// The int8 kernel's block loop counts kb in ELEMENTS of K (k0 += 256,
// kb += 32) while the fp16 tile kernel indexes its 32-weight sub-block j32 =
// kb / 32 and reads it through LB_BI(T, r, nbr, j32) = r * nbr + j32 /
// LB_SUBS(T), LB_P(T, j32) = j32 % LB_SUBS(T) (LB_SUBS(IQ3_S) = 8). The
// earlier int8 kernel read kb as if it were that 32-block index, so the
// weight reads landed outside the block on the last experts (round 3's card
// defect). These helpers are the fp16 path's arithmetic, one text for the
// kernels and the test.
static inline int kq_i8_iq3s_sb(int kb) { return kb / 256; }          // IQ3_S super-block of an element offset
static inline int kq_i8_iq3s_p(int kb)  { return (kb / 32) & 7; }     // its 32-sub-block, LB_P's p
static inline int kq_i8_iq4nl_blk(int kb) { return kb / 32; }         // IQ4_NL's 32-block index, LB_BI's j32

// Q5_0's fifth bit: one nibble of qh holds the bit-4 of four q5_0 codes, and the
// packed qs byte holds code j in its low and code j + 16 in its high nibble, so
// the nibble's four bits spread to bit 4 of four bytes.
static inline uint kq_i8_q5_spread(uint h) {
    return ((h & 1u) << 4) | ((h & 2u) << 11) | ((h & 4u) << 18) | ((h & 8u) << 25);
}

// the activation column of a route pair p, the fp16 tile kernel's form:
// (i % ne11) + t * ne11 with i = p % n_used (the slot) and t = p / n_used (the
// token). With a broadcast b (ne11 = 1, the served gate/up) a token's n_used
// pairs share one column, so the int8 activation is stored once a column and
// not once a pair (the fp16 path's size, n_cols = ne11 * ne12, not n_pairs).
static inline int kq_i8_col(int p, int n_used, int ne11) {
    const int t = n_used > 0 ? p / n_used : 0;
    const int i = n_used > 0 ? p % n_used : 0;
    return ne11 > 0 ? (i % ne11) + t * ne11 : t;
}

// ---- the grouped expert matvec's addressing (the shared part) ----
// The rule: a routed pair k of a [n_used, n_tok] ids tensor sits at slot k % n_used and token
// k / n_used (the route's pair index is token * n_used + slot); its activation column is
// (slot % ne11) + token * ne11, the same form as kq_i8_col. With a broadcast b (ne11 = 1, the
// served gate/up) a token's n_used slots share one column, so the activation is stored once a
// column and not once a pair. These three sit in the SHARED part: the grouped matvec's program
// gets this file prepended (load_cl_kernels), so one text serves the host test and the kernels.
// KQ_IDG_RED == 2 is the CPU test's mutation of the column (the modulo dropped); it reads past
// the activation buffer at small T, so it is never defined in a product or kernel build.
static inline int kq_idg_slot(int k, int n_used) { return k % n_used; }
static inline int kq_idg_tok(int k, int n_used)  { return k / n_used; }
#if defined(KQ_IDG_RED) && KQ_IDG_RED == 2
static inline int kq_idg_col(int i, int t, int ne11) { return i + t * ne11; }
#else
static inline int kq_idg_col(int i, int t, int ne11) { return (i % ne11) + t * ne11; }
#endif

// ---- 0266: the 2D-block expert GEMM's route-packed activation (the shared part) ----
// The rule: the route (kernel_moe_route_tiles) sorts the pairs p = token * n_used + slot by expert
// into pairs[]; a packed row s is a position of that list. The id2d program (mul_mm_id_i8_2d.cl,
// this file prepended) copies the quantized activation of pairs[s] into row s, so an expert's
// pairs are consecutive rows and a 32-row block read takes a route tile:
//   kq_id2d_col    the source column of the quantized activation row s is copied from, the form of
//                  kq_i8_col (down: the pair itself; a broadcast gate/up, ne11 = 1: the token);
//   kq_id2d_xq     the byte of code k of packed row s: rows of ne00 bytes, back to back;
//   kq_id2d_xd     the f32 scale of 32-block kb of packed row s: block-major, pitch tp, so the
//                  scales of eight consecutive rows of one block are one load;
//   kq_id2d_groups the 8-pair DPAS groups a slice of `count` pairs runs, rounded up.
// A pair's output rows stay at kq_idg_tok * nb2 + kq_idg_slot * nb1.
// The mutations (KQ_ID2D_RED): 2 drops the column's modulo -- the CPU test's only, it reads past the
// activation at a broadcast and is never defined in a product or kernel build; 4 drops a slice's
// partial last group, on the CPU and, through the program's extra options, on the card.
#if defined(KQ_ID2D_RED) && KQ_ID2D_RED == 2
static inline int kq_id2d_col(int p, int n_used, int ne11) { return (p % n_used) + (p / n_used) * ne11; }
#else
static inline int kq_id2d_col(int p, int n_used, int ne11) { return ((p % n_used) % ne11) + (p / n_used) * ne11; }
#endif
static inline int kq_id2d_xq(int s, int k, int ne00) { return s * ne00 + k; }
static inline int kq_id2d_xd(int s, int kb, int tp) { return kb * tp + s; }
#if defined(KQ_ID2D_RED) && KQ_ID2D_RED == 4
static inline int kq_id2d_groups(int count) { return count / 8; }
#else
static inline int kq_id2d_groups(int count) { return (count + 7) / 8; }
#endif

// ---- host-only: the dispatch rule, the format list and the launch sizing ----
// Nothing below is called by the kernels: it is the backend's and the test's
// decision text. It sits behind #ifdef __cplusplus so the OpenCL program never
// sees it -- a string literal here is __constant char *, which an OpenCL C
// pointer cannot take (round 6's build blocker: Intel's compiler and clang-18
// both refused the assembly, and the silent fallback measured the fp16 tile).
#ifdef __cplusplus

// ---- the dispatch rule (host-only) ----
// GGML_OPENCL_KQ_MM_ID_I8: unset -> 0, the fp16 tile kernel (this patch keeps
// int8 opt-in; a later commit flips the default to auto and records the B60's
// KL/task/speed first). 0 -> fp16; 1 -> int8 wherever the format is handled;
// auto -> 2, int8 while the expert group's mean rows per expert are at or
// under the crossover. Returns 0 fp16, 1 int8, 2 auto. The s8 DPAS is a
// sub-group 16 primitive and the arm needs its kernels, so a sub-group 8
// device or a missing kernels pointer is fp16 whatever the switch says.
// Host-only text: the test includes it as C++, the OpenCL program never sees it.
static inline int kq_i8_mode(const char *env, int sg, int kernels) {
    if (sg != 16 || kernels == 0) return 0;
    if (env != 0 && env[0] != 0) {
        if (env[0] == 'a' || env[0] == 'A') return 2;
        long v = 0;
        for (const char *c = env; *c >= '0' && *c <= '9' && v < 1000000; ++c) v = v * 10 + (*c - '0');
        return v != 0 ? 1 : 0;
    }
    return 0;
}

// 0233: the int8 arm's refusal, named. A switch the gate turns away (GGML_OPENCL_KQ_MM_ID_I8=1/2) logs one
// DOWNGRADE line a key (0222's rule), instead of disappearing into the fp16 path. Two verdicts are the designed
// route and print nothing: an auto switch under its crossover (the verdict is ok there), and a short batch (a
// decode step, a verify: n_tok under the GEMM's minimum), which is the matvec's whatever the switch says.
enum { KQ_I8_ARM_OK = 0, KQ_I8_ARM_NOT_ASKED, KQ_I8_ARM_NO_GEMM, KQ_I8_ARM_SG8, KQ_I8_ARM_NO_KERNELS,
       KQ_I8_ARM_FMT_LIST, KQ_I8_ARM_FMT_KERNEL, KQ_I8_ARM_SHAPE_NE00, KQ_I8_ARM_SHAPE_NE01,
       KQ_I8_ARM_SHORT_BATCH, KQ_I8_ARM_TYPE };
static inline const char * kq_i8_arm_reason(int r) {
    return r == KQ_I8_ARM_NOT_ASKED ? "not-asked" : r == KQ_I8_ARM_NO_GEMM ? "no-gemm" : r == KQ_I8_ARM_SG8 ? "sg8" :
           r == KQ_I8_ARM_NO_KERNELS ? "no-kernels" : r == KQ_I8_ARM_FMT_LIST ? "fmt-list" :
           r == KQ_I8_ARM_FMT_KERNEL ? "fmt-kernel" : r == KQ_I8_ARM_SHAPE_NE00 ? "shape-ne00" :
           r == KQ_I8_ARM_SHAPE_NE01 ? "shape-ne01" : r == KQ_I8_ARM_SHORT_BATCH ? "short-batch" :
           r == KQ_I8_ARM_TYPE ? "type" : "ok";
}
// mode_wanted: the switch as asked, kq_i8_mode(env, 16, 1). short_batch: n_tok under the GEMM's minimum.
// gemm_able: the type has an fp16 tile kernel and there are at most 512 experts. type_i8: the type is one the arm
// has a format for (IQ3_S, IQ4_NL). The rest is the arm's conjunction, in its order.
static inline int kq_i8_arm_refusal(int mode_wanted, int short_batch, int gemm_able, int sg, int kernels, int type_i8,
                                    int fmt_allowed, int fmt_kernel, int is_iq3s, long ne00, long ne01) {
    if (mode_wanted == 0) return KQ_I8_ARM_NOT_ASKED;
#ifndef KQ_I8_ARM_RED_SHORT_IS_NO_GEMM
    if (short_batch) return KQ_I8_ARM_SHORT_BATCH;
#else
    if (short_batch) return KQ_I8_ARM_NO_GEMM;
#endif
    if (!gemm_able) return KQ_I8_ARM_NO_GEMM;
    if (sg != 16) return KQ_I8_ARM_SG8;
    if (!kernels) return KQ_I8_ARM_NO_KERNELS;
#ifndef KQ_I8_ARM_RED_NO_TYPE
    if (!type_i8) return KQ_I8_ARM_TYPE;
#endif
    if (!fmt_allowed) return KQ_I8_ARM_FMT_LIST;
    if (!fmt_kernel) return KQ_I8_ARM_FMT_KERNEL;
    if (ne00 <= 0 || ne01 <= 0) return KQ_I8_ARM_SHAPE_NE00;
#ifndef KQ_I8_ARM_RED_NO_SHAPE
    if (is_iq3s ? ne00 % 256 != 0 : ne00 % 32 != 0) return KQ_I8_ARM_SHAPE_NE00;
    if (ne01 % 16 != 0) return KQ_I8_ARM_SHAPE_NE01;
#endif
    return KQ_I8_ARM_OK;
}
// whether a verdict prints a DOWNGRADE line and counts: a refusal does; ok, not-asked and the short batch do not
static inline int kq_i8_arm_logged(int r) {
    return r != KQ_I8_ARM_OK && r != KQ_I8_ARM_NOT_ASKED && r != KQ_I8_ARM_SHORT_BATCH;
}
// the line's path=: what runs in the arm's place (gemm: the batch takes a GEMM; ids8: sub-group 8's int8 arm;
// id2: the tokens-as-a kernel)
static inline const char * kq_i8_arm_path(int gemm, int ids8, int id2) {
    return !gemm ? "matvec" : ids8 ? "i8-sg8" : id2 ? "id2" : "tile";
}

// ---- the per-format list ----
// GGML_OPENCL_KQ_MM_ID_I8_FMT: a comma or whitespace separated list of iq3_s
// and iq4_nl (case-insensitive), the formats the int8 arm may take. Unset,
// empty, whitespace-only or a value with no token is both, the behaviour when
// the arm is on. A format not in the list takes the fp16 tile; a layer whose gate/up are
// int8 while its down is fp16 reroutes through the cache key's rc.i8, so the
// route is per call and correct.
static inline char kq_i8_lower(char c) {
    return c >= 'A' && c <= 'Z' ? (char)(c + 32) : c;
}

static inline int kq_i8_sep(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',';
}

static inline int kq_i8_fmt_allowed(const char *fmt, int is_iq4nl) {
    if (fmt == 0) return 1;                     // unset: both formats
    const char *name = is_iq4nl ? "iq4_nl" : "iq3_s";
    const char *c = fmt;
    int seen = 0;
    for (;;) {
        while (kq_i8_sep(*c)) ++c;              // commas and whitespace, \n and \r too
        if (*c == 0) return seen ? 0 : 1;       // no token at all -> both; else no match
        seen = 1;
        const char *t = c;
        while (*c && !kq_i8_sep(*c)) ++c;
        const char *n = name;
        const char *p = t;
        while (p < c && *n != 0 && kq_i8_lower(*p) == *n) { ++p; ++n; }
        if (p == c && *n == 0) return 1;
    }
}

// whether the int8 program is built at all: the same switch the dispatch reads
// (unset and 0 are off), so the default path does not pay a program compile a
// unit start. The OpenCL program is only worth building when the arm can run.
// the program is gated before its kernels exist, so the parse is asked with
// the kernels present: the program gate is "would the arm run here".
static inline int kq_i8_program_wanted(const char *env) {
    return kq_i8_mode(env, 16, 1) != 0 ? 1 : 0;
}

// ---- the Q8_0 prompt arm (host-only) ----
// GGML_OPENCL_Q8_MM_ID: unset is ON (the prompt arm of a Q8_0 MUL_MAT_ID has
// no other GEMM), `0` or `off` (case-insensitive) turns it off. The Q8_0
// decode arm is separate (mul_mv_iq_q8_1.cl) and not gated by this. Both arms
// share the int8 program, so either one wanting it builds the program.
static inline int kq_i8_q80_wanted(const char *env) {
    if (env == 0 || env[0] == 0) return 1;
    if (env[0] == '0') return 0;                 // "0", "0x", anything starting 0
    const char *c = env, *o = "off";
    while (*c != 0 && *o != 0 && kq_i8_lower(*c) == *o) { ++c; ++o; }
    return (c != env && *o == 0 && *c == 0) ? 0 : 1;
}

// ---- the wide tile (host-only) ----
// GGML_OPENCL_KQ_MM_ID_I8_WIDE: the int8 expert tile at a 512-column band a
// work-group (mul_mm_kq_i8_wide.cl) instead of 128. Unset is OFF: with the knob
// unset no wide program is built and both int8 formats keep the narrow tile,
// bit-identical. `1` or `on` (case-insensitive) turns it on; any other value,
// `0` and `off` leave it off.
static inline int kq_i8_wide_wanted(const char *env) {
    if (env == 0 || env[0] == 0) return 0;
    if (env[0] == '0') return 0;                 // "0", "0x", anything starting 0
    if (kq_i8_lower(env[0]) == 'o') {
        const char *c = env, *o = "off";
        while (*c != 0 && *o != 0 && kq_i8_lower(*c) == *o) { ++c; ++o; }
        if (c != env && *o == 0 && *c == 0) return 0;
    }
    if (kq_i8_lower(env[0]) == 'o') {
        const char *c = env, *o = "on";
        while (*c != 0 && *o != 0 && kq_i8_lower(*c) == *o) { ++c; ++o; }
        if (c != env && *o == 0 && *c == 0) return 1;
    }
    return env[0] == '1' ? 1 : 0;                // "1", "1..." on; anything else off
}

// ---- 0222: the 64-pair wide tile (host-only) ----
// GGML_OPENCL_KQ_MM_ID_I8_XT: the pairs a wide int8 tile carries. Only the exact text "64" asks for 64; unset, empty,
// "32" and anything else keep 32, today's tile and route, bit-identical (the 64-pair program is not even built).
static inline int kq_i8_xt_wanted(const char *env) {
    return (env != 0 && env[0] == '6' && env[1] == '4' && env[2] == 0) ? 64 : 32;
}

// The reasons the 64-pair tile is refused for a launch (0 = it takes it), as the DOWNGRADE line names them.
enum { KQ_I8_XT_OK = 0, KQ_I8_XT_NOT_ASKED, KQ_I8_XT_NOT_WIDE, KQ_I8_XT_NOT_BUILT, KQ_I8_XT_CACHE, KQ_I8_XT_SHAPE };
static inline const char * kq_i8_xt_reason(int r) {
    return r == KQ_I8_XT_NOT_ASKED ? "not-asked" : r == KQ_I8_XT_NOT_WIDE ? "not-wide" : r == KQ_I8_XT_NOT_BUILT ? "not-built" :
           r == KQ_I8_XT_CACHE ? "expert-cache" : r == KQ_I8_XT_SHAPE ? "shape" : "ok";
}

// The gate of a MUL_MAT_ID launch already on the int8 arm: whether its tile is 64 pairs. Only the wide tile has a
// 64-pair program (built with I8W_XT=64 and I8W_SKIP=1, the 8-pair groups past a tile's real count skipped), so the
// knob must ask for 64, the launch must be on the wide tile with the 64-pair kernel built for its format, the weights
// must not be an expert cache's slots or bank (their -1 ids and bank stages were not checked with this tile), and the
// shape must be one the wide tile serves: K a multiple of 32 (an IQ4_NL / Q8_0 block), rows a multiple of 16 (the
// wide tile's rule), at most 512 experts (the route kernel's local counters) and at least 16 tokens (the GEMM arm).
static inline int kq_i8_xt64_refusal(int xt_wanted, int wide, int kernel64_built, int cache_src,
                                     long ne00, long ne01, long n_expert, long n_tok) {
    if (xt_wanted != 64)   return KQ_I8_XT_NOT_ASKED;
    if (!wide)             return KQ_I8_XT_NOT_WIDE;
    if (!kernel64_built)   return KQ_I8_XT_NOT_BUILT;
    if (cache_src)         return KQ_I8_XT_CACHE;
    if (ne00 <= 0 || ne00 % 32 != 0 || ne01 <= 0 || ne01 % 16 != 0 || n_expert < 1 || n_expert > 512 || n_tok < 16) {
        return KQ_I8_XT_SHAPE;
    }
    return KQ_I8_XT_OK;
}
// the tile in pairs the route cuts and the kernel carries: 64 when the gate passes, else 32
static inline int kq_i8_tile_pairs(int refusal) { return refusal == KQ_I8_XT_OK ? 64 : 32; }

// ---- the gate of the grouped expert matvec (host-only) ----
// The rule: the grouped matvec of a MUL_MAT_ID whose weights are plain card-resident IQ4_NL or
// Q8_0 tensors takes a launch at 2..8 rows and min_rows (GGML_OPENCL_KQ_ID_GROUP_MIN) at least;
// GGML_OPENCL_KQ_ID_GROUP=1 asks for it (only that exact text). The tests run in the order
// NOT_ASKED (the switch did not ask), ROWS (n_tok under min_rows or over 8), NOT_BUILT (the type's
// grouped kernel or the route kernel is missing), SG (sub-group size other than 16), CACHE (an
// expert cache's slots / bank), TYPE (a type the arm has no kernel for), SHAPE (ne00 not a
// multiple of 32, ne01 not positive, n_used outside 1..16, more than 512 experts -- the route
// kernel's counters -- ne11 neither 1 nor n_used, or fewer experts than slots); anything else is
// OK. The verdict's name is the DOWNGRADE line's reason=. The dispatch calls this at the head of
// the !gemm branch of ggml_cl_mul_mat_id_kq and in ggml_cl_mul_mat_id_q8_0 after its
// expert-cache refusal. KQ_IDG_RED == 1 is the CPU test's mutation of the row bound (n_tok > 8
// dropped).
enum { KQ_IDG_OK = 0, KQ_IDG_NOT_ASKED, KQ_IDG_ROWS, KQ_IDG_NOT_BUILT, KQ_IDG_SG, KQ_IDG_CACHE, KQ_IDG_TYPE,
       KQ_IDG_SHAPE };
static inline const char * kq_idg_reason(int r) {
    return r == KQ_IDG_OK ? "ok" : r == KQ_IDG_NOT_ASKED ? "not-asked" : r == KQ_IDG_ROWS ? "rows" :
           r == KQ_IDG_NOT_BUILT ? "not-built" : r == KQ_IDG_SG ? "sg8" : r == KQ_IDG_CACHE ? "expert-cache" :
           r == KQ_IDG_TYPE ? "type" : r == KQ_IDG_SHAPE ? "shape" : "unknown";
}
// the switch as asked: only the exact text "1" is on
static inline int kq_idg_wanted(const char * env) {
    return env != 0 && env[0] == '1' && env[1] == 0 ? 1 : 0;
}
// the smallest row count the arm takes: only the one-character texts "2" .. "8", else 4
static inline int kq_idg_min_rows(const char * env) {
    return env != 0 && env[0] >= '2' && env[0] <= '8' && env[1] == 0 ? env[0] - '0' : 4;
}
static inline int kq_idg_refusal(int asked, int min_rows, int built, int sg, int cache_src, int type_ok,
                                 long ne00, long ne01, long n_expert, long n_used, long ne11, long n_tok) {
    if (asked == 0) return KQ_IDG_NOT_ASKED;
#if defined(KQ_IDG_RED) && KQ_IDG_RED == 1
    if (n_tok < min_rows) return KQ_IDG_ROWS;
#else
    if (n_tok < min_rows || n_tok > 8) return KQ_IDG_ROWS;
#endif
    if (built == 0) return KQ_IDG_NOT_BUILT;
    if (sg != 16) return KQ_IDG_SG;
    if (cache_src != 0) return KQ_IDG_CACHE;
    if (type_ok == 0) return KQ_IDG_TYPE;
    if (ne00 % 32 != 0 || ne01 <= 0 || n_used < 1 || n_used > 16 || n_expert > 512 ||
        !(ne11 == 1 || ne11 == n_used) || n_expert < n_used) {
        return KQ_IDG_SHAPE;
    }
    return KQ_IDG_OK;
}

// ---- 0266: the 2D-block expert GEMM (host-only) ----
// The rule: GGML_OPENCL_KQ_MM_ID_I8_2D=1 (only that exact text) asks for the expert GEMM of a prompt
// batch on the 2D-block int8 family, the arm `id2d` (mul_mm_id_i8_2d.cl): IQ4_NL and Q8_0 experts,
// the activation packed in the route's order. The gate is a pure function of the launch; its tests
// run in this order and the first that holds is the verdict:
//   NOT_ASKED  the switch did not ask;
//   SHORT      a decode step, a verify, a batch under the GEMM's minimum (the matvec's designed route);
//   SG         a sub-group size other than 16;
//   NOT_I8     the launch is not on the int8 expert arm;
//   NOT_BUILT  the type's id2d kernel, the pack kernel or the route kernel is missing;
//   CACHE      an expert cache's slots / bank, or weights in host memory;
//   TYPE       a type the arm has no kernel for (it has IQ4_NL and Q8_0);
//   SHAPE      K not a positive multiple of 32 -- NOT of 256: the activation keeps one scale per 32
//              of K, today's quantizer, so the served down projection (K 1,152 = 4.5 x 256) passes;
//              rows not a positive multiple of 16; experts outside 1..512 (the route kernel's
//              counters); slots outside 1..16; ne11 neither 1 nor the slot count; fewer experts than
//              slots; fewer than 16 tokens;
//   LIMIT      the 2D block surfaces (rows and bytes under 2^24) and the host's int sizes;
//   ALIGN      the block surfaces' geometry, which the dispatch reads off the device and the planes;
// anything else is OK. The verdict's name is the DOWNGRADE line's reason=; NOT_ASKED and SHORT are the
// designed routes and print nothing. Every verdict but OK runs today's path for that launch.
// KQ_ID2D_RED: 1 tests K against 256 in SHAPE (the dense gate's rule copied); 3 drops the scale
// pitch's overhang.
enum { KQ_ID2D_OK = 0, KQ_ID2D_NOT_ASKED, KQ_ID2D_SHORT, KQ_ID2D_SG, KQ_ID2D_NOT_I8, KQ_ID2D_NOT_BUILT,
       KQ_ID2D_CACHE, KQ_ID2D_TYPE, KQ_ID2D_SHAPE, KQ_ID2D_LIMIT, KQ_ID2D_ALIGN };
struct kq_id2d_plan_t { int tile; long n_pairs; long max_tiles; long tp; long xq_bytes; long xd_count; };
static inline const char * kq_id2d_reason(int r) {
    return r == KQ_ID2D_OK ? "ok" : r == KQ_ID2D_NOT_ASKED ? "not-asked" : r == KQ_ID2D_SHORT ? "short-batch" :
           r == KQ_ID2D_SG ? "sg8" : r == KQ_ID2D_NOT_I8 ? "not-i8" : r == KQ_ID2D_NOT_BUILT ? "not-built" :
           r == KQ_ID2D_CACHE ? "expert-cache" : r == KQ_ID2D_TYPE ? "type" : r == KQ_ID2D_SHAPE ? "shape" :
           r == KQ_ID2D_LIMIT ? "limit" : r == KQ_ID2D_ALIGN ? "align" : "unknown";
}
// the switch as asked: only the exact text "1" is on
static inline int kq_id2d_wanted(const char * env) {
    return env != 0 && env[0] == '1' && env[1] == 0 ? 1 : 0;
}
// whether a verdict prints a DOWNGRADE line and counts: every refusal but the two designed routes
static inline int kq_id2d_logged(int r) {
    return r != KQ_ID2D_OK && r != KQ_ID2D_NOT_ASKED && r != KQ_ID2D_SHORT ? 1 : 0;
}
// the line's path=: what runs in the arm's place. Off the int8 arm it is the caller's own name
// (kq_i8_arm_path); on it the 64-pair wide tile, the wide tile or the narrow int8 tile.
static inline const char * kq_id2d_path(int i8_arm, int wide, int tile, const char * other) {
    return i8_arm == 0 ? other : (wide != 0 && tile == 64) ? "xt64" : wide != 0 ? "wide" : "i8";
}
static inline int kq_id2d_refusal(int asked, int short_batch, int sg, int i8_arm, int built, int cache_src,
                                  int type_ok, int align_ok, long ne00, long ne01, long n_expert, long n_used,
                                  long ne11, long n_tok) {
    if (asked == 0) return KQ_ID2D_NOT_ASKED;
    if (short_batch != 0) return KQ_ID2D_SHORT;
    if (sg != 16) return KQ_ID2D_SG;
    if (i8_arm == 0) return KQ_ID2D_NOT_I8;
    if (built == 0) return KQ_ID2D_NOT_BUILT;
    if (cache_src != 0) return KQ_ID2D_CACHE;
    if (type_ok == 0) return KQ_ID2D_TYPE;
#if defined(KQ_ID2D_RED) && KQ_ID2D_RED == 1
    if (ne00 <= 0 || ne00 % 256 != 0 ||
#else
    if (ne00 <= 0 || ne00 % 32 != 0 ||
#endif
        ne01 <= 0 || ne01 % 16 != 0 || n_expert < 1 || n_expert > 512 || n_used < 1 || n_used > 16 ||
        !(ne11 == 1 || ne11 == n_used) || n_expert < n_used || n_tok < 16) {
        return KQ_ID2D_SHAPE;
    }
    if (n_expert * ne01 >= 16777216L || ne00 >= 16777216L || n_used * n_tok >= 16777216L ||
        ne00 * n_used * n_tok >= 2147483648L) {
        return KQ_ID2D_LIMIT;
    }
    if (align_ok == 0) return KQ_ID2D_ALIGN;
    return KQ_ID2D_OK;
}
// The launch's sizes. tile: the pairs of a route slice. max_tiles: the route's bound (a slice holds
// at least one pair and an expert has ceil(count / 32) of them). tp: the scales' pitch -- a slice
// reads 32 scales from any packed row, so the pitch covers n_pairs + 31 and is a multiple of 32.
// xq_bytes: the packed codes, n_pairs rows of ne00 bytes. xd_count: the packed scales, a pitch a
// 32-block of K.
static inline kq_id2d_plan_t kq_id2d_plan(long ne00, long n_expert, long n_used, long n_tok) {
    kq_id2d_plan_t p;
    p.tile      = 32;
    p.n_pairs   = n_used * n_tok;
    p.max_tiles = (p.n_pairs + 31) / 32 + (n_expert < p.n_pairs ? n_expert : p.n_pairs);
#if defined(KQ_ID2D_RED) && KQ_ID2D_RED == 3
    p.tp        = ((p.n_pairs + 31) / 32) * 32;
#else
    p.tp        = ((p.n_pairs + 62) / 32) * 32;
#endif
    p.xq_bytes  = p.n_pairs * ne00;
    p.xd_count  = (ne00 / 32) * p.tp;
    return p;
}

// The group's mean routed pairs (rows) per expert. n_expert is the matrix's
// expert count; min(n_expert, n_pairs) is the upper bound of the experts a
// call touches, so the mean is never understated (Strata reads the real cnt
// per expert; a prompt's routing fills all 512 experts of Flash-Next, so the
// bound is tight there).
static inline long kq_i8_mean_pairs(long n_pairs, int n_expert) {
    const long d = n_expert < n_pairs ? n_expert : n_pairs;
    return d > 0 ? n_pairs / d : 0;
}

// auto: int8 at or under the crossover (Strata's measured 130-250 rows per
// expert on a B70; the B60's value is measured, GGML_OPENCL_KQ_MM_ID_I8_CROSS).
static inline int kq_i8_auto_use(long mean_pairs, int cross) {
    return mean_pairs <= (long)cross ? 1 : 0;
}

#endif  // __cplusplus

#endif  // KQ_I8_OPS_INC
