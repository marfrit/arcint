// 0071: device-free tests for the int8 DPAS expert GEMM's pieces.
//   - the s8 decode of IQ3_S and IQ4_NL against ggml's own dequantizers
//     (dequantize_row_iq3_s / dequantize_row_iq4_nl), value for value;
//   - the block indices of an element offset kb against the fp16 tile
//     kernel's own indexing (sub-block j32 = kb / 32, LB_BI / LB_P);
//   - the q8_1-style 32-value activation quantizer (scale and codes);
//   - the dispatch rule (env, sub-group, crossover), the per-format list,
//     and the program gate;
//   - the activation's column mapping (per column, not per route pair);
//   - the ASSEMBLED int8 program as load_cl_kernels builds it: the .inc, then
//     mul_mm_kq_f16.cl, then mul_mm_kq_i8.cl, compiled as OpenCL C when a
//     clang is present, and text-checked always (no C++-only token, no
//     reserved OpenCL type name used as an identifier).
// One text: the helpers are ggml/src/ggml-opencl/kernels/kq_i8_ops.inc, which
// the int8 kernel also gets (prepended by ggml-opencl.cpp), so a mutation here
// is a mutation of the kernel. No GPU, no OpenCL runtime.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cctype>
#include <string>
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>

#include "ggml-quants.h"
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_CPP
#include "kq_i8_ops.inc"

static int g_bad = 0;
#define CHECK(cond, what) do { if (!(cond)) { std::printf("FAIL: %s\n", what); ++g_bad; } } while (0)

// the little-endian word at a plane offset, as the kernel reads it
static inline kq_u32 rd32(const uint8_t * p) { return kq_i8_u32(p); }

// ---- IQ3_S: one random block, its 256 values against ggml's dequantizer ----
static void check_iq3s(std::mt19937 & rng, int rounds) {
    for (int t = 0; t < rounds; ++t) {
        std::vector<uint8_t> raw(sizeof(block_iq3_s));
        for (auto & b : raw) b = (uint8_t)(rng() & 0xFF);
        // a sane fp16 d and a non-zero grid index: any bytes are valid codes,
        // the low byte of d is kept arbitrary (a half), the high byte sane
        block_iq3_s * blk = (block_iq3_s *)raw.data();
        const ggml_half dh = ggml_fp32_to_fp16(0.001f + 0.0001f * (rng() % 60));
        std::memcpy(&blk->d, &dh, 2);
        float ref[QK_K];
        dequantize_row_iq3_s(blk, ref, QK_K);
        // the plane form the kernel reads: qs plane 64, qh plane 8, signs 32,
        // scales 4, d at the front (one row, nblk blocks = 1)
        uint8_t d2[2], qs[64], qh[8], signs[32], scales[4];
        std::memcpy(d2, &blk->d, 2);
        std::memcpy(qs, blk->qs, 64);
        std::memcpy(qh, blk->qh, 8);
        std::memcpy(signs, blk->signs, 32);
        std::memcpy(scales, blk->scales, 4);
        const float d = ggml_fp16_to_fp32(blk->d);
        for (int p = 0; p < 8; ++p) {   // the block's eight 32-weight sub-blocks
            kq_u32 w[8];
            kq_i8_decode_iq3s(rd32(qs + p * 8), rd32(qs + p * 8 + 4), rd32(signs + p * 4), qh[p], iq3s_grid, w);
            const int sc = kq_i8_iq3s_sc(scales[p >> 1], p);
            const float ws = d * (float)(1 + 2 * sc);
            for (int j = 0; j < 8; ++j) {
                const uint8_t * b = (const uint8_t *)&w[j];
                for (int m = 0; m < 4; ++m) {
                    const int k = p * 32 + j * 4 + m;
                    const int8_t code = (int8_t)b[m];
                    const float got = ws * (float)code;
                    const float want = ref[k];
                    if (got != want) {
                        std::printf("FAIL: IQ3_S k %d decode %d want %g got %g\n", k, code, want, got);
                        ++g_bad;
                        return;
                    }
                }
            }
        }
    }
}

// ---- IQ4_NL: one random block, 32 values ----
static void check_iq4nl(std::mt19937 & rng, int rounds) {
    for (int t = 0; t < rounds; ++t) {
        std::vector<uint8_t> raw(sizeof(block_iq4_nl));
        for (auto & b : raw) b = (uint8_t)(rng() & 0xFF);
        block_iq4_nl * blk = (block_iq4_nl *)raw.data();
        const ggml_half dh = ggml_fp32_to_fp16(0.001f + 0.0001f * (rng() % 60));
        std::memcpy(&blk->d, &dh, 2);
        float ref[QK4_NL];
        dequantize_row_iq4_nl(blk, ref, QK4_NL);
        const float d = ggml_fp16_to_fp32(blk->d);
        uint32_t qd[4];
        std::memcpy(qd, blk->qs, 16);
        kq_u32 w[8];
        kq_i8_decode_iq4nl(qd[0], qd[1], qd[2], qd[3], kvalues_iq4nl, w);
        for (int j = 0; j < 8; ++j) {
            const uint8_t * b = (const uint8_t *)&w[j];
            for (int m = 0; m < 4; ++m) {
                const int k = j * 4 + m;
                const int8_t code = (int8_t)b[m];
                const float got = d * (float)code;
                const float want = ref[k];
                if (got != want) {
                    std::printf("FAIL: IQ4_NL k %d decode %d want %g got %g\n", k, code, want, got);
                    ++g_bad;
                    return;
                }
            }
        }
    }
}

// ---- the block indices against the fp16 path ----
// The kernel's block loop counts kb in ELEMENTS of K (k0 += 256, kb += 32).
// The fp16 tile kernel indexes its 32-sub-block j32 = kb / 32 and reads it
// through LB_BI(T, r, nbr, j32) = r * nbr + j32 / LB_SUBS(T) and
// LB_P(T, j32) = j32 % LB_SUBS(T); LB_SUBS(IQ3_S) = 8, so IQ3_S's super-block
// is j32 / 8 = kb / 256 and its p is j32 % 8 = (kb / 32) & 7; IQ4_NL's flat
// 32-block is j32 = kb / 32. Every kb of K 640 and 2560 is checked; the old
// formulas (kb / 8, kb & 7, kb) fail on the first kb past a block.
static void check_indices(void) {
    for (const int K : { 640, 2560 }) {
        const int n32 = K / 32;
        for (int kb = 0; kb < K; kb += 32) {
            const int j32 = kb / 32;                    // the fp16 path's sub-block
            const int sb  = j32 / 8;                    // LB_BI: j32 / LB_SUBS(IQ3_S)
            const int p   = j32 % 8;                    // LB_P: j32 % LB_SUBS(IQ3_S)
            CHECK(kq_i8_iq3s_sb(kb) == sb, "index: IQ3_S super-block of kb");
            CHECK(kq_i8_iq3s_p(kb) == p, "index: IQ3_S sub-block of kb");
            CHECK(kq_i8_iq4nl_blk(kb) == j32, "index: IQ4_NL 32-block of kb");
        }
        CHECK(n32 == K / 32, "index: n32");
    }
    // the last element offset of each K, named: K 640's last block is
    // super-block 2 (a partial one), K 2560's is 9 with p 7
    CHECK(kq_i8_iq3s_sb(640 - 32) == 2 && kq_i8_iq3s_p(640 - 32) == 3, "index: K 640's last kb");
    CHECK(kq_i8_iq3s_sb(2560 - 32) == 9 && kq_i8_iq3s_p(2560 - 32) == 7, "index: K 2560's last kb");
}

// ---- the activation quantizer ----
static void check_quant(void) {
    float x[32];
    int8_t q[32];
    float sc;
    for (int i = 0; i < 32; ++i) x[i] = 1.0f;
    kq_i8_quant32(x, q, &sc);
    CHECK(sc == 1.0f / 127.0f, "quant: scale = amax / 127");
    for (int i = 0; i < 32; ++i) CHECK(q[i] == 127, "quant: 1.0 -> 127");
    // round half away from zero (q8_1's roundf): the .5 cases are the red line
    const float v[6] = { 0.5f, 1.5f, -0.5f, -1.5f, 126.5f, -126.5f };
    const int  want[6] = { 1, 2, -1, -2, 127, -127 };
    for (int i = 0; i < 32; ++i) x[i] = 0.f;
    for (int i = 0; i < 6; ++i) x[i] = v[i];
    // amax = 126.5 -> d = 126.5/127, id = 127/126.5; a code is round(x*id)
    kq_i8_quant32(x, q, &sc);
    CHECK(sc == 126.5f / 127.0f, "quant: scale from the .5 max");
    for (int i = 0; i < 6; ++i) CHECK(q[i] == want[i], "quant: round half away from zero");
    for (int i = 6; i < 32; ++i) CHECK(q[i] == 0, "quant: zero stays zero");
    // y exactly at a half integer (amax 127 -> id 1): 0.5 -> 1, -0.5 -> -1.
    // round-to-nearest-even gives 0 for both; this is the .5 red line.
    for (int i = 0; i < 32; ++i) x[i] = 0.f;
    x[0] = 0.5f; x[1] = 127.0f; x[2] = -0.5f; x[3] = -1.5f; x[4] = 126.5f; x[5] = -126.5f;
    kq_i8_quant32(x, q, &sc);
    CHECK(sc == 1.0f, "quant: amax 127 has scale 1");
    CHECK(q[0] == 1 && q[1] == 127 && q[2] == -1 && q[3] == -2, "quant: .5 away from zero at scale 1");
    CHECK(q[4] == 127 && q[5] == -127, "quant: 126.5 -> 127, -126.5 -> -127");
    // a block below 1e-30 quantizes to zeros with scale 0
    for (int i = 0; i < 32; ++i) x[i] = 0.f;
    kq_i8_quant32(x, q, &sc);
    CHECK(sc == 0.f, "quant: an all-zero block has scale 0");
    for (int i = 0; i < 32; ++i) CHECK(q[i] == 0, "quant: an all-zero block is zeros");
}

// ---- the dispatch rule ----
// this patch keeps int8 opt-in: unset is 0, auto and 1 only by the switch. The
// expected values here flip in the commit that makes auto the default.
static void check_dispatch(void) {
    CHECK(kq_i8_mode(nullptr, 16, 1) == 0, "unset -> off (this patch)");
    CHECK(kq_i8_mode("", 16, 1) == 0, "empty -> off (this patch)");
    CHECK(kq_i8_mode(nullptr, 8, 1) == 0, "SG 8 -> fp16");
    CHECK(kq_i8_mode(nullptr, 16, 0) == 0, "no kernels -> fp16");
    CHECK(kq_i8_mode("0", 16, 1) == 0, "=0 off");
    CHECK(kq_i8_mode("1", 16, 1) == 1, "=1 forced on SG 16 with the kernels");
    CHECK(kq_i8_mode("1", 8, 1) == 0, "dispatch: switch on, SG 8 -> fp16");
    CHECK(kq_i8_mode("1", 16, 0) == 0, "dispatch: switch on, no kernels -> fp16");
    CHECK(kq_i8_mode("auto", 16, 1) == 2, "=auto");
    CHECK(kq_i8_mode("auto", 8, 1) == 0, "dispatch: auto on SG 8 -> fp16");
    CHECK(kq_i8_mode("Auto", 16, 1) == 2, "=Auto");
    CHECK(kq_i8_mode("2", 16, 1) == 1, "any other number forces int8");
    CHECK(kq_i8_mode("off", 16, 1) == 0, "an unparsable word is 0");
    CHECK(kq_i8_mean_pairs(10240, 512) == 20, "10,240 pairs / 512 experts = 20");
    CHECK(kq_i8_mean_pairs(81920, 512) == 160, "81,920 pairs / 512 experts = 160");
    CHECK(kq_i8_mean_pairs(160, 512) == 1, "experts bound by the pairs: 160 pairs, 160 experts");
    CHECK(kq_i8_mean_pairs(0, 512) == 0, "no pairs -> 0");
    CHECK(kq_i8_auto_use(20, 128) == 1, "20 rows per expert: int8");
    CHECK(kq_i8_auto_use(128, 128) == 1, "at the crossover: int8");
    CHECK(kq_i8_auto_use(129, 128) == 0, "above the crossover: fp16");
    CHECK(kq_i8_auto_use(160, 128) == 0, "160 rows (an 8k chunk): fp16");
}

// ---- 0233: the int8 arm's refusal, named ----
// the reasons a forced switch the gate turns away prints, in the conjunction's
// order (the DOWNGRADE line's reason=). No GPU: the rule is the backend's and
// this test's decision text.
// A short batch is the matvec's route: no line. path= names what runs instead.
static void check_arm_refusal() {
    // (mode, short_batch, gemm_able, sg, kernels, type_i8, fmt_allowed, fmt_kernel, is_iq3s, ne00, ne01)
    CHECK(kq_i8_arm_refusal(0, 0, 1, 16, 1, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_NOT_ASKED, "arm: unset -> not-asked");
    CHECK(kq_i8_arm_refusal(1, 1, 1, 16, 1, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_SHORT_BATCH, "arm: forced, a decode step -> short-batch");
    CHECK(kq_i8_arm_refusal(2, 1, 1, 16, 1, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_SHORT_BATCH, "arm: auto, a verify -> short-batch");
    CHECK(kq_i8_arm_refusal(1, 1, 0, 8, 0, 0, 0, 0, 0, 256, 16) == KQ_I8_ARM_SHORT_BATCH, "arm: a short batch comes before every refusal");
    CHECK(kq_i8_arm_logged(kq_i8_arm_refusal(1, 1, 1, 16, 1, 1, 1, 1, 0, 256, 16)) == 0, "arm: the short batch prints no line");
    CHECK(kq_i8_arm_refusal(1, 0, 0, 16, 1, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_NO_GEMM, "arm: no tile kernel or more than 512 experts -> no-gemm");
    CHECK(kq_i8_arm_logged(kq_i8_arm_refusal(1, 0, 0, 16, 1, 1, 1, 1, 0, 256, 16)) == 1, "arm: a real no-gemm refusal is logged");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 8, 0, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_SG8, "arm: SG 8 -> sg8");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 0, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_NO_KERNELS, "arm: kernels missing -> no-kernels");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 0, 0, 0, 0, 256, 16) == KQ_I8_ARM_TYPE, "arm: Q4_K (no int8 format) -> type, not fmt-list");
    CHECK(std::strcmp(kq_i8_arm_reason(kq_i8_arm_refusal(1, 0, 1, 16, 1, 0, 0, 0, 0, 256, 16)), "type") == 0, "arm: Q4_K's reason text is type");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 1, 0, 1, 0, 256, 16) == KQ_I8_ARM_FMT_LIST, "arm: format left out -> fmt-list");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 1, 1, 0, 0, 256, 16) == KQ_I8_ARM_FMT_KERNEL, "arm: format kernel missing -> fmt-kernel");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 1, 1, 1, 1, 520, 16) == KQ_I8_ARM_SHAPE_NE00, "arm: IQ3_S K not a 256 multiple -> shape-ne00");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 1, 1, 1, 0, 520, 16) == KQ_I8_ARM_SHAPE_NE00, "arm: IQ4_NL K not a 32 multiple -> shape-ne00");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 1, 1, 1, 0, 256, 520) == KQ_I8_ARM_SHAPE_NE01, "arm: 520 rows -> shape-ne01");
    CHECK(kq_i8_arm_refusal(1, 0, 1, 16, 1, 1, 1, 1, 0, 256, 16) == KQ_I8_ARM_OK, "arm: the served shape -> ok");
    CHECK(kq_i8_arm_logged(KQ_I8_ARM_OK) == 0 && kq_i8_arm_logged(KQ_I8_ARM_NOT_ASKED) == 0, "arm: ok and not-asked print no line");
    CHECK(kq_i8_arm_logged(KQ_I8_ARM_TYPE) == 1 && kq_i8_arm_logged(KQ_I8_ARM_SHAPE_NE01) == 1, "arm: type and shape refusals are logged");
    CHECK(std::strcmp(kq_i8_arm_path(0, 0, 0), "matvec") == 0, "arm: path, no GEMM -> matvec");
    CHECK(std::strcmp(kq_i8_arm_path(0, 1, 1), "matvec") == 0, "arm: path, no GEMM wins over ids8 / id2 -> matvec");
    CHECK(std::strcmp(kq_i8_arm_path(1, 1, 0), "i8-sg8") == 0, "arm: path, sub-group 8's int8 arm -> i8-sg8");
    CHECK(std::strcmp(kq_i8_arm_path(1, 0, 1), "id2") == 0, "arm: path, the tokens-as-a kernel -> id2");
    CHECK(std::strcmp(kq_i8_arm_path(1, 0, 0), "tile") == 0, "arm: path, the fp16 tile -> tile");
    CHECK(std::strcmp(kq_i8_arm_reason(KQ_I8_ARM_SHORT_BATCH), "short-batch") == 0, "arm: reason text short-batch");
    CHECK(std::strcmp(kq_i8_arm_reason(KQ_I8_ARM_SHAPE_NE01), "shape-ne01") == 0, "arm: reason text shape-ne01");
    CHECK(std::strcmp(kq_i8_arm_reason(KQ_I8_ARM_OK), "ok") == 0, "arm: reason text ok");
}

// ---- the per-format list ----
// GGML_OPENCL_KQ_MM_ID_I8_FMT: a comma list of iq3_s and iq4_nl; unset is
// both. A format not named takes the fp16 tile, so iq3_s-only makes IQ4_NL
// fp16 and the reverse. The dispatch conjunction multiplies this by
// kq_i8_mode, so the arm off stays off for every format.
static void check_formats(void) {
    CHECK(kq_i8_fmt_allowed(nullptr, 0) == 1 && kq_i8_fmt_allowed(nullptr, 1) == 1,
          "fmt: unset -> both");
    CHECK(kq_i8_fmt_allowed("", 0) == 1 && kq_i8_fmt_allowed("", 1) == 1,
          "fmt: empty -> both");
    CHECK(kq_i8_fmt_allowed(" ", 0) == 1 && kq_i8_fmt_allowed(" ", 1) == 1,
          "fmt: whitespace-only -> both");
    CHECK(kq_i8_fmt_allowed("\t", 0) == 1 && kq_i8_fmt_allowed("\t", 1) == 1,
          "fmt: a tab-only value -> both");
    CHECK(kq_i8_fmt_allowed("iq3_s", 0) == 1 && kq_i8_fmt_allowed("iq3_s", 1) == 0,
          "fmt: iq3_s only -> IQ4_NL fp16");
    CHECK(kq_i8_fmt_allowed("iq4_nl", 0) == 0 && kq_i8_fmt_allowed("iq4_nl", 1) == 1,
          "fmt: iq4_nl only -> IQ3_S fp16");
    CHECK(kq_i8_fmt_allowed("iq4_nl,iq3_s", 0) == 1 && kq_i8_fmt_allowed("iq4_nl,iq3_s", 1) == 1,
          "fmt: both named -> both");
    CHECK(kq_i8_fmt_allowed("iq3_s , iq4_nl", 0) == 1 && kq_i8_fmt_allowed("iq3_s , iq4_nl", 1),
          "fmt: spaces around the commas are trimmed");
    CHECK(kq_i8_fmt_allowed("iq3_s iq4_nl", 0) == 1 && kq_i8_fmt_allowed("iq3_s iq4_nl", 1) == 1,
          "fmt: whitespace is a separator too");
    CHECK(kq_i8_fmt_allowed("iq3_s\tiq4_nl", 0) == 1 && kq_i8_fmt_allowed("iq3_s\tiq4_nl", 1) == 1,
          "fmt: a tab separates tokens too");
    CHECK(kq_i8_fmt_allowed("\n", 0) == 1 && kq_i8_fmt_allowed("\n", 1) == 1,
          "fmt: a newline-only value -> both");
    CHECK(kq_i8_fmt_allowed("\r", 0) == 1 && kq_i8_fmt_allowed("\r", 1) == 1,
          "fmt: a carriage-return-only value -> both");
    CHECK(kq_i8_fmt_allowed("iq3_s\niq4_nl", 0) == 1 && kq_i8_fmt_allowed("iq3_s\niq4_nl", 1) == 1,
          "fmt: a newline separates tokens too");
    CHECK(kq_i8_fmt_allowed("IQ3_S", 0) == 1 && kq_i8_fmt_allowed("IQ3_S", 1) == 0,
          "fmt: names are case-insensitive (iq3_s)");
    CHECK(kq_i8_fmt_allowed("IQ4_NL", 0) == 0 && kq_i8_fmt_allowed("IQ4_NL", 1) == 1,
          "fmt: names are case-insensitive (iq4_nl)");
    CHECK(kq_i8_fmt_allowed(",", 0) == 1 && kq_i8_fmt_allowed(",", 1) == 1,
          "fmt: a separators-only value -> both");
    CHECK(kq_i8_fmt_allowed(" , , ", 0) == 1 && kq_i8_fmt_allowed(" , , ", 1) == 1,
          "fmt: spaces and commas only -> both");
    CHECK(kq_i8_fmt_allowed("iq2_xs", 0) == 0 && kq_i8_fmt_allowed("iq2_xs", 1) == 0,
          "fmt: an unlisted format takes fp16");
    CHECK(kq_i8_fmt_allowed("iq3_sx", 0) == 0, "fmt: a prefix is not a token");
    CHECK(kq_i8_fmt_allowed("iq4_nl,", 1) == 1 && kq_i8_fmt_allowed("iq4_nl,", 0) == 0,
          "fmt: a trailing comma is fine");
}

// ---- the int8 program is built only when the arm is on ----
// unset and 0 are off: the default path must not pay a second program compile a
// unit start. The gate reads the same switch the dispatch reads.
static void check_program(void) {
    CHECK(kq_i8_program_wanted(nullptr) == 0, "program: unset -> not built");
    CHECK(kq_i8_program_wanted("") == 0, "program: empty -> not built");
    CHECK(kq_i8_program_wanted("0") == 0, "program: =0 -> not built");
    CHECK(kq_i8_program_wanted("off") == 0, "program: an unparsable word -> not built");
    CHECK(kq_i8_program_wanted("1") == 1, "program: =1 -> built");
    CHECK(kq_i8_program_wanted("auto") == 1, "program: auto -> built");
}

// 0190: the wide tile's knob. Unset is OFF, which is the whole point of the
// patch: with the knob unset no wide program is built and the narrow tile runs
// as today.
static void check_wide(void) {
    CHECK(kq_i8_wide_wanted(nullptr) == 0, "wide: unset -> off");
    CHECK(kq_i8_wide_wanted("") == 0, "wide: empty -> off");
    CHECK(kq_i8_wide_wanted("0") == 0, "wide: =0 -> off");
    CHECK(kq_i8_wide_wanted("off") == 0, "wide: off -> off");
    CHECK(kq_i8_wide_wanted("OFF") == 0, "wide: OFF -> off");
    CHECK(kq_i8_wide_wanted("1") == 1, "wide: =1 -> on");
    CHECK(kq_i8_wide_wanted("on") == 1, "wide: on -> on");
    CHECK(kq_i8_wide_wanted("ON") == 1, "wide: ON -> on");
    CHECK(kq_i8_wide_wanted("yes") == 0, "wide: an unparsable word -> off");
}

// 0222: the 64-pair tile's knob and gate. The knob: only the exact "64" asks for it. The gate is fed the shapes of
// the graph exports' MUL_MAT_ID lines (src0 ne00 = K, ne01 = rows, ne02 = experts; the ids' ne1 = tokens):
//   Inkling 2 Mini ffn_moe_down-*     IQ4_NL [1152, 2304, 128] (nb 18 / 648 / 1,492,992), ub 512 / 1024 / 2048
//   Inkling 2 Mini ffn_moe_gate_up-*  IQ4_NL [2304, 2304, 128] (nb 18 / 1,296 / 2,985,984), the same ubatches
//   Inkling 2 Mini layers 20-23       Q8_0, the same two shapes (the Q8_0 prompt arm)
//   0192's 4,608-row gate/up          IQ4_NL [2304, 4608, 128] (9 bands)
//   Flash-Next down                   IQ4_NL [640, 2560, 512], its expert cache's .slots / .bank
static void check_xt64(void) {
    CHECK(kq_i8_xt_wanted(nullptr) == 32, "xt: unset -> 32");
    CHECK(kq_i8_xt_wanted("") == 32, "xt: empty -> 32");
    CHECK(kq_i8_xt_wanted("32") == 32, "xt: 32 -> 32");
    CHECK(kq_i8_xt_wanted("64") == 64, "xt: 64 -> 64");
    CHECK(kq_i8_xt_wanted("640") == 32, "xt: 640 -> 32 (only the exact text)");
    CHECK(kq_i8_xt_wanted("6") == 32, "xt: 6 -> 32");
    CHECK(kq_i8_xt_wanted("on") == 32, "xt: on -> 32 (a number, not a switch)");
    CHECK(kq_i8_xt_wanted("1") == 32, "xt: 1 -> 32");
    struct shape { const char * what; long ne00, ne01, n_expert; };
    const shape served[] = {
        { "inkling ffn_moe_down",    1152, 2304, 128 },
        { "inkling ffn_moe_gate_up", 2304, 2304, 128 },
        { "0192 gate/up 4,608 rows", 2304, 4608, 128 },
        { "flash-next down",          640, 2560, 512 },
    };
    for (const shape & s : served) {
        for (long n_tok : { 512L, 1024L, 2048L, 16L }) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "xt64 gate: %s at %ld tokens, knob 64, wide, built -> 64", s.what, n_tok);
            CHECK(kq_i8_tile_pairs(kq_i8_xt64_refusal(64, 1, 1, 0, s.ne00, s.ne01, s.n_expert, n_tok)) == 64, msg);
            std::snprintf(msg, sizeof(msg), "xt64 gate: %s at %ld tokens, knob unset -> 32 (today)", s.what, n_tok);
            CHECK(kq_i8_tile_pairs(kq_i8_xt64_refusal(32, 1, 1, 0, s.ne00, s.ne01, s.n_expert, n_tok)) == 32, msg);
            CHECK(kq_i8_xt64_refusal(32, 1, 1, 0, s.ne00, s.ne01, s.n_expert, n_tok) == KQ_I8_XT_NOT_ASKED, "xt64 gate: knob unset -> not-asked (no DOWNGRADE line)");
            std::snprintf(msg, sizeof(msg), "xt64 gate: %s, the narrow tile -> 32 (not-wide)", s.what);
            CHECK(kq_i8_xt64_refusal(64, 0, 1, 0, s.ne00, s.ne01, s.n_expert, n_tok) == KQ_I8_XT_NOT_WIDE, msg);
            std::snprintf(msg, sizeof(msg), "xt64 gate: %s, no 64-pair program -> 32 (not-built)", s.what);
            CHECK(kq_i8_xt64_refusal(64, 1, 0, 0, s.ne00, s.ne01, s.n_expert, n_tok) == KQ_I8_XT_NOT_BUILT, msg);
            std::snprintf(msg, sizeof(msg), "xt64 gate: %s, an expert cache's slots / bank -> 32 (expert-cache)", s.what);
            CHECK(kq_i8_xt64_refusal(64, 1, 1, 1, s.ne00, s.ne01, s.n_expert, n_tok) == KQ_I8_XT_CACHE, msg);
        }
    }
    // shapes the wide tile does not serve keep 32
    CHECK(kq_i8_xt64_refusal(64, 1, 1, 0, 1150, 2304, 128, 512) == KQ_I8_XT_SHAPE, "xt64 gate: K not a multiple of 32 -> shape");
    CHECK(kq_i8_xt64_refusal(64, 1, 1, 0, 1152, 2306, 128, 512) == KQ_I8_XT_SHAPE, "xt64 gate: rows not a multiple of 16 -> shape");
    CHECK(kq_i8_xt64_refusal(64, 1, 1, 0, 1152, 2304, 520, 512) == KQ_I8_XT_SHAPE, "xt64 gate: more than 512 experts -> shape");
    CHECK(kq_i8_xt64_refusal(64, 1, 1, 0, 1152, 2304, 128, 15) == KQ_I8_XT_SHAPE, "xt64 gate: under 16 tokens -> shape");
    CHECK(std::strcmp(kq_i8_xt_reason(KQ_I8_XT_CACHE), "expert-cache") == 0, "xt64 gate: the reason text");
    CHECK(kq_i8_tile_pairs(KQ_I8_XT_OK) == 64 && kq_i8_tile_pairs(KQ_I8_XT_SHAPE) == 32, "xt64 gate: the tile from the verdict");
}

// ---- 0251 T-G: the grouped expert matvec's gate, fed the served verify shapes ----
// The gate is kq_idg_refusal in kq_i8_ops.inc's host-only block: the function the dispatch calls at
// the head of the !gemm branch of ggml_cl_mul_mat_id_kq and in ggml_cl_mul_mat_id_q8_0 after its
// expert-cache refusal. No GPU here: this is a path test of the rule and a RULE test of the
// dispatch -- the CPU backend never runs the OpenCL dispatch.
//
// The shapes come ONLY from the served unit's verify-shape graph exports:
//   contrib/refkernels/trellis-fa/fixtures/inkling-kv84-ub8.txt   the 8-row verify  (T = 8)
//   contrib/refkernels/trellis-fa/fixtures/inkling-kv84-ub4.txt   the 4-row verify  (T = 4)
// Each file holds eight MUL_MAT_ID lines: 93-96 of the one-row decode graph (T = 1) and 97-100 of
// the T-row graph. In each group of four the order is Q8_0 down (ffn_moe_down-20), Q8_0 gate/up
// (ffn_moe_gate_up-20), IQ4_NL down (ffn_moe_down-0), IQ4_NL gate/up (ffn_moe_gate_up-0). From a
// line: src0 is the expert matrix [ne00, ne01, n_expert] (IQ4_NL type 20, Q8_0 type 8), src1 the
// activations [K, ne11, T] -- ne11 8 for down, 1 for the broadcast gate/up, and ne1 is the row
// count -- and src2 the ids view [n_used, T] with nb1 512, so n_used 8. The last field is the
// tensor's name, not a number. inkling-q8kv-ub512.txt lines 123-126 carry the same four shapes at
// 512 rows and agree with these files in every number but the token count.
static void check_idg(void) {
    // GGML_OPENCL_KQ_ID_GROUP=1 asks for the arm; GGML_OPENCL_KQ_ID_GROUP_MIN is the smallest row
    // count it takes, 2..8, default 4 (the largest is fixed at 8).
    CHECK(kq_idg_wanted(nullptr) == 0, "idg switch: unset -> off");
    CHECK(kq_idg_wanted("") == 0, "idg switch: empty -> off");
    CHECK(kq_idg_wanted("0") == 0, "idg switch: =0 -> off");
    CHECK(kq_idg_wanted("2") == 0, "idg switch: =2 -> off (a number, not the switch)");
    CHECK(kq_idg_wanted("on") == 0, "idg switch: on -> off (not the exact text)");
    CHECK(kq_idg_wanted("11") == 0, "idg switch: =11 -> off");
    CHECK(kq_idg_wanted("1") == 1, "idg switch: =1 -> on");
    CHECK(kq_idg_min_rows(nullptr) == 4, "idg min: unset -> 4");
    CHECK(kq_idg_min_rows("") == 4, "idg min: empty -> 4");
    CHECK(kq_idg_min_rows("1") == 4, "idg min: =1 -> 4 (under the arm)");
    CHECK(kq_idg_min_rows("9") == 4, "idg min: =9 -> 4 (over the arm)");
    CHECK(kq_idg_min_rows("x") == 4, "idg min: not a number -> 4");
    CHECK(kq_idg_min_rows("22") == 4, "idg min: =22 -> 4");
    CHECK(kq_idg_min_rows("2") == 2, "idg min: =2 -> 2");
    CHECK(kq_idg_min_rows("8") == 8, "idg min: =8 -> 8");

    struct shape { const char * what; long ne00, ne01, n_expert, ne11; int n_used; };
    const shape served[] = {
        { "q8_0 ffn_moe_down-20",     1152, 2304, 128, 8, 8 },   // line 97 (93 at one row)
        { "q8_0 ffn_moe_gate_up-20",  2304, 2304, 128, 1, 8 },   // line 98 (94)
        { "iq4_nl ffn_moe_down-0",    1152, 2304, 128, 8, 8 },   // line 99 (95)
        { "iq4_nl ffn_moe_gate_up-0", 2304, 2304, 128, 1, 8 },   // line 100 (96)
    };
    for (const shape & s : served) {
        char msg[200];
        // the served verify: asked, minimum 4, the kernels built, sub-group 16, plain card-resident
        // weights, a type the arm has a kernel for (for the Q8_0 lines the dispatch passes the same
        // 1), and the export line's shapes. The row counts are the two files' T (4 and 8) and the
        // rows between them.
        for (long n_tok : { 4L, 8L, 5L, 6L, 7L }) {
            std::snprintf(msg, sizeof(msg), "idg gate: %s at %ld rows -> ok", s.what, n_tok);
            CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, n_tok) == KQ_IDG_OK, msg);
        }
        // under the default minimum by the minimum that asks for it
        for (long n_tok : { 2L, 3L }) {
            std::snprintf(msg, sizeof(msg), "idg gate: %s at %ld rows, minimum 2 -> ok", s.what, n_tok);
            CHECK(kq_idg_refusal(1, 2, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, n_tok) == KQ_IDG_OK, msg);
            std::snprintf(msg, sizeof(msg), "idg gate: %s at %ld rows, minimum 4 -> rows", s.what, n_tok);
            CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, n_tok) == KQ_IDG_ROWS, msg);
        }
        // a decode step (the files' one-row lines) and a batch over the arm: rows, whatever the minimum
        for (int min_rows : { 2, 4 }) {
            std::snprintf(msg, sizeof(msg), "idg gate: %s at 1 row, minimum %d -> rows", s.what, min_rows);
            CHECK(kq_idg_refusal(1, min_rows, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 1) == KQ_IDG_ROWS, msg);
        }
        // one check a (shape, row count): the row bound is what KQ_IDG_RED=1 mutates
        for (long n_tok : { 9L, 15L }) {
            std::snprintf(msg, sizeof(msg), "idg gate: %s at %ld rows, minimum 4 -> rows", s.what, n_tok);
            CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, n_tok) == KQ_IDG_ROWS, msg);
        }
        // every refusal of its own, named
        std::snprintf(msg, sizeof(msg), "idg gate: %s, the switch off -> not-asked", s.what);
        CHECK(kq_idg_refusal(0, 4, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_NOT_ASKED, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, no grouped kernel -> not-built", s.what);
        CHECK(kq_idg_refusal(1, 4, 0, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_NOT_BUILT, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, a sub-group 8 device -> sg8", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 8, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_SG, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, an expert cache's slots / bank -> expert-cache", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 1, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_CACHE, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, a type with no grouped kernel -> type", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 0, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_TYPE, msg);
        // the order of the tests: an earlier verdict wins
        std::snprintf(msg, sizeof(msg), "idg gate: %s, the switch off comes before every refusal", s.what);
        CHECK(kq_idg_refusal(0, 4, 0, 8, 1, 0, s.ne00 - 2, s.ne01, 513, 17, 4, 1) == KQ_IDG_NOT_ASKED, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s at 1 row: rows comes before not-built and expert-cache", s.what);
        CHECK(kq_idg_refusal(1, 4, 0, 16, 1, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 1) == KQ_IDG_ROWS, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, not-built comes before sg8", s.what);
        CHECK(kq_idg_refusal(1, 4, 0, 8, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_NOT_BUILT, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, sg8 comes before expert-cache", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 8, 1, 1, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_SG, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, expert-cache comes before type", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 1, 0, s.ne00, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_CACHE, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, type comes before shape", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 0, s.ne00 - 2, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_TYPE, msg);
        // shape, one field bent a check, the rest the export line's
        std::snprintf(msg, sizeof(msg), "idg gate: %s, ne00 %ld is not a multiple of 32 -> shape", s.what, s.ne00 - 2);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00 - 2, s.ne01, s.n_expert, s.n_used, s.ne11, 4) == KQ_IDG_SHAPE, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, ne11 4 is neither 1 nor n_used -> shape", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, s.n_used, 4, 4) == KQ_IDG_SHAPE, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, 4 experts with 8 slots -> shape", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, 4, 8, 8, 4) == KQ_IDG_SHAPE, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, 17 slots -> shape", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, s.n_expert, 17, 17, 4) == KQ_IDG_SHAPE, msg);
        std::snprintf(msg, sizeof(msg), "idg gate: %s, 513 experts -> shape", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, 513, s.n_used, s.ne11, 4) == KQ_IDG_SHAPE, msg);
        // the bounds' other side: 512 experts and 16 slots are inside it
        std::snprintf(msg, sizeof(msg), "idg gate: %s, 512 experts and 16 slots -> ok", s.what);
        CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, s.ne00, s.ne01, 512, 16, 16, 4) == KQ_IDG_OK, msg);
    }
    // Flash-Next's expert cache (the shape check_xt64's table carries as "flash-next down": IQ4_NL
    // [640, 2560, 512], ten experts of 512, so n_used 10 and a down projection's ne11 10): its
    // slots / bank are out of the arm. Without the cache the same shape is inside the 512 bound.
    CHECK(kq_idg_refusal(1, 4, 1, 16, 1, 1, 640, 2560, 512, 10, 10, 4) == KQ_IDG_CACHE,
          "idg gate: flash-next down [640,2560,512] with the expert cache -> expert-cache");
    CHECK(kq_idg_refusal(1, 4, 1, 16, 0, 1, 640, 2560, 512, 10, 10, 4) == KQ_IDG_OK,
          "idg gate: flash-next down [640,2560,512] without a cache -> ok (512 experts are inside the bound)");
    // the DOWNGRADE line's reason=, a verdict a text
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_OK), "ok") == 0, "idg gate: the reason text ok");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_NOT_ASKED), "not-asked") == 0, "idg gate: the reason text not-asked");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_ROWS), "rows") == 0, "idg gate: the reason text rows");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_NOT_BUILT), "not-built") == 0, "idg gate: the reason text not-built");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_SG), "sg8") == 0, "idg gate: the reason text sg8");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_CACHE), "expert-cache") == 0, "idg gate: the reason text expert-cache");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_TYPE), "type") == 0, "idg gate: the reason text type");
    CHECK(std::strcmp(kq_idg_reason(KQ_IDG_SHAPE), "shape") == 0, "idg gate: the reason text shape");
}

// ---- 0251 T-A: the grouped expert matvec's addressing ----
// kq_idg_slot / kq_idg_tok / kq_idg_col sit in the SHARED part of kq_i8_ops.inc (the part an OpenCL
// program sees). 0254's second program gets that file prepended, so from then on one text serves
// this host test and the grouped kernels: a path test. At this commit no kernel includes the file
// yet, so what follows is a rule test of the shared text until 0254's prepend.
static void check_idg_addr(void) {
    // the served ids view of every export line: ne [8, T], so n_used 8 and T rows
    const int n_used = 8;
    for (int T = 2; T <= 8; ++T) {
        char msg[200];
        bool seen[8][8];
        for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) seen[a][b] = false;
        for (int k = 0; k < n_used * T; ++k) {
            const int slot = kq_idg_slot(k, n_used);
            const int tok  = kq_idg_tok(k, n_used);
            std::snprintf(msg, sizeof(msg), "idg addr: T=%d pair %d of %d: slot %d", T, k, n_used * T, k % n_used);
            CHECK(slot == k % n_used, msg);
            std::snprintf(msg, sizeof(msg), "idg addr: T=%d pair %d of %d: token %d", T, k, n_used * T, k / n_used);
            CHECK(tok == k / n_used, msg);
            if (slot >= 0 && slot < n_used && tok >= 0 && tok < T) seen[slot][tok] = true;
        }
        bool bijection = true;
        for (int i = 0; i < n_used; ++i) {
            for (int t = 0; t < T; ++t) {
                if (!seen[i][t]) bijection = false;
            }
        }
        std::snprintf(msg, sizeof(msg), "idg addr: T=%d the (slot, token) pairs are a bijection onto [0,8) x [0,%d)", T, T);
        CHECK(bijection, msg);
        // the activation column: ne11 8 is the down line's (src1 ne1 8 = n_used), ne11 1 the gate/up
        // line's broadcast. Every slot of a token reads that token's one column there.
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < n_used; ++i) {
                std::snprintf(msg, sizeof(msg), "idg addr: T=%d ne11=8 slot %d token %d: column %d", T, i, t, i + 8 * t);
                CHECK(kq_idg_col(i, t, 8) == i + 8 * t, msg);
                std::snprintf(msg, sizeof(msg), "idg addr: T=%d ne11=1 slot %d token %d: column %d", T, i, t, t);
                CHECK(kq_idg_col(i, t, 1) == t, msg);
            }
        }
        // the rows the pair writes: dst + token * nb2 + slot * nb1. The export line gives the
        // output's type and ne only (f32, `0 2304 8 T 1`), not its strides: a contiguous f32 tensor
        // of that ne has nb1 = 2304 * 4 = 9216 and nb2 = 8 * 9216 = 73728, derived here.
        const long nb1 = 2304 * 4, nb2 = 8 * 9216;
        long offs[64];
        for (int k = 0; k < n_used * T; ++k) {
            const long off = (long) kq_idg_tok(k, n_used) * nb2 + (long) kq_idg_slot(k, n_used) * nb1;
            std::snprintf(msg, sizeof(msg), "idg addr: T=%d pair %d: the dst offset is inside the T x nb2 output", T, k);
            CHECK(off >= 0 && off < (long) T * nb2, msg);
            offs[k] = off;
        }
        bool distinct = true;
        for (int a = 0; a < n_used * T; ++a) {
            for (int b = a + 1; b < n_used * T; ++b) {
                if (offs[a] == offs[b]) distinct = false;
            }
        }
        std::snprintf(msg, sizeof(msg), "idg addr: T=%d the %d pairs write %d distinct row sets", T, n_used * T, n_used * T);
        CHECK(distinct, msg);
    }
}

// ---- the activation's column mapping ----
// the fp16 tile kernel's column, (i % ne11) + t * ne11, not the route pair: a
// broadcast b (ne11 = 1, the served gate/up) holds one activation a token.
static void check_columns(void) {
    CHECK(kq_i8_col(0, 10, 1) == 0, "col: slot 0 of token 0, broadcast b");
    CHECK(kq_i8_col(9, 10, 1) == 0, "col: slot 9 of token 0 shares the column");
    CHECK(kq_i8_col(10, 10, 1) == 1, "col: token 1's first slot is column 1");
    CHECK(kq_i8_col(13, 10, 2) == 3, "col: p 13 -> t 1, i 3, ne11 2 -> 3");
    CHECK(kq_i8_col(0, 10, 5) == 0 && kq_i8_col(7, 10, 5) == 2, "col: ne11 5 -> i % 5");
    // the served gate/up at an 8k chunk, K 2560: per column, not per pair
    const size_t n_cols = 8192, n_pairs = 10 * n_cols, k = 2560;
    CHECK(n_cols * k == 20971520, "col: 8k chunk, K 2560 -> 21 MB of int8 codes a column");
    CHECK(n_pairs * k == 209715200, "col: a per-pair buffer is 210 MB");
    CHECK(2 * n_cols * k == 41943040, "col: the fp16 path's activation is 42 MB");
}

// ---- the assembled int8 program is OpenCL C text too ----
// load_cl_kernels assembles it as kq_i8_ops.inc + mul_mm_kq_f16.cl (the weight
// tables the int8 kernel reads) + mul_mm_kq_i8.cl; this test compiles the same
// text, with a prelude for the Intel subgroup builtins clang's OpenCL header
// does not declare for the spir64 target (the device compiler does). The tests
// read the three files by their paths, so a mutation in any of them is the
// program's mutation.

// the Intel builtins the text uses, by the text's own types (as_short8 of a
// ushort8 block read, the s8 and f16 DPAS); the card compile gate needs the
// same declarations with Intel's compiler.
static const char * const kq_i8_prelude =
    "// prelude: the Intel subgroup builtins clang's OpenCL header leaves out\n"
    "ushort8 intel_sub_group_block_read_us8(const __local ushort * p);\n"
    "uint8   intel_sub_group_block_read8(const __local uint * p);\n"
    "int     intel_sub_group_shuffle_xor(int x, uint lane);\n"
    "int8    intel_sub_group_i8_i8_matrix_mad_k32(short8 a, int8 b, int8 c);\n"
    "__attribute__((overloadable)) float8 intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 c);\n"
    "__attribute__((overloadable)) float8 intel_sub_group_f16_f16_matrix_mad_k16(int8 a, int8 b, float8 c);\n";

// every overloaded prelude declaration carries __attribute__((overloadable)):
// a clang front end (clang-18 was seen) rejects two same-name declarations
// without it as "conflicting types", which failed this test and exited 1. A
// name declared twice is the overload set; each line of it must say so. Red:
// dropping the attribute from one line fails here without needing a clang.
// the declaration without its attribute clauses, so the first '(' is the
// parameter list's and the token before it is the function's name
static std::string without_attrs(std::string d) {
    size_t p;
    while ((p = d.find("__attribute__")) != std::string::npos) {
        const size_t e = d.find("))", p);
        d.erase(p, e == std::string::npos ? std::string::npos : e + 2 - p);
    }
    return d;
}

static void check_prelude_overloads(void) {
    std::vector<std::string> lines;
    size_t at = 0;
    while (at < std::strlen(kq_i8_prelude)) {
        const size_t nl = std::strchr(kq_i8_prelude + at, '\n') - kq_i8_prelude;
        lines.emplace_back(kq_i8_prelude + at, nl - at);
        at = nl + 1;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string di = without_attrs(lines[i]);
        const size_t par = di.find('(');
        if (par == std::string::npos) continue;
        size_t b = par;
        while (b > 0 && (std::isalnum((unsigned char)di[b - 1]) || di[b - 1] == '_')) --b;
        const std::string name = di.substr(b, par - b);
        int n = 0;
        for (const std::string & l : lines) {
            const std::string dl = without_attrs(l);
            const size_t p2 = dl.find('(');
            if (p2 == std::string::npos) continue;
            size_t b2 = p2;
            while (b2 > 0 && (std::isalnum((unsigned char)dl[b2 - 1]) || dl[b2 - 1] == '_')) --b2;
            if (dl.substr(b2, p2 - b2) == name) ++n;
        }
        if (n > 1 && lines[i].find("overloadable") == std::string::npos) {
            std::printf("FAIL: opencl: overloaded prelude declaration %s has no overloadable attribute\n", name.c_str());
            ++g_bad;
        }
    }
    CHECK(true, "opencl: prelude overloads carry the overloadable attribute");
}

// nesting-aware: a conditional inside a kept branch is kept whole, and the
// __cplusplus branches are dropped with their own open/else/close directives, so
// a nested #if inside the host block can never end the skip early. The old
// scanner ended a skip on any #endif and emitted the initial block's #endif,
// which left the include guard unbalanced.
static std::string opencl_part(const std::string & text) {
    struct Frame { bool skip; bool ours; bool parent_skip; bool else_seen; };
    std::vector<Frame> st;
    bool skip = false;
    std::string out;
    size_t at = 0;
    while (at < text.size()) {
        const size_t nl = text.find('\n', at);
        const std::string line = text.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
        const size_t q = line.find_first_not_of(" \t");
        const std::string d = q == std::string::npos ? std::string() : line.substr(q);
        const bool ours = d.rfind("#ifdef __cplusplus", 0) == 0 || d.rfind("#if defined(__cplusplus)", 0) == 0;
        const bool ifd = d.rfind("#if", 0) == 0;
        const bool els = d.rfind("#else", 0) == 0 || d.rfind("#elif", 0) == 0;
        const bool end = d.rfind("#endif", 0) == 0;
        if (ours) {
            st.push_back(Frame{ true, true, skip, false });
            skip = true;
        } else if (ifd) {
            st.push_back(Frame{ skip, false, skip, false });
            if (!skip) out += line, out += '\n';
        } else if (els) {
            if (!st.empty() && st.back().ours && !st.back().else_seen) {
                st.back().else_seen = true;
                skip = false;                       // the kept #else branch, directive dropped
            } else if (!(st.empty() ? skip : st.back().parent_skip)) {
                out += line, out += '\n';
            }
        } else if (end) {
            const bool emit = !st.empty() && !st.back().ours && !st.back().parent_skip;
            const bool parent = st.empty() ? skip : st.back().parent_skip;
            if (!st.empty()) st.pop_back();
            skip = parent;
            if (emit) out += line, out += '\n';
        } else if (!skip) {
            out += line;
            out += '\n';
        }
        at = nl == std::string::npos ? text.size() : nl + 1;
    }
    return out;
}

// opencl_part's nesting and its empty-stack #else: a conditional inside the
// dropped host block keeps its open/else/close together; a top-level #else
// must read `skip`, not an empty stack. Red: the ternary inverted -> the last
// case reads st.back() on an empty vector and the test exits non-zero.
static void check_opencl_part(void) {
    const std::string h =
        "#ifdef __cplusplus\n"
        "#if 0\n"
        "hidden nested\n"
        "#else\n"
        "hidden else\n"
        "#endif\n"
        "#endif\n"
        "open body\n"
        "#if SG == 8\n"
        "sg8\n"
        "#else\n"
        "sg16\n"
        "#endif\n"
        "tail\n";
    const std::string cl = opencl_part(h);
    CHECK(cl.find("open body") != std::string::npos, "opencl_part: a kept line survives a nested host block");
    CHECK(cl.find("hidden") == std::string::npos, "opencl_part: nested host lines are dropped");
    CHECK(cl.find("#if SG == 8") != std::string::npos && cl.find("#else") != std::string::npos &&
          cl.find("#endif") != std::string::npos, "opencl_part: a kept conditional keeps its directives");
    CHECK(cl.find("sg8") != std::string::npos && cl.find("sg16") != std::string::npos,
          "opencl_part: kept conditional branches survive");
    const std::string t = opencl_part("#else\ntop\n");
    CHECK(t.find("top") != std::string::npos, "opencl_part: a top-level else is emitted without an empty-stack read");
}

// drop the comments, so a comment that names a type never reads as an identifier
static std::string strip_comments(const std::string & text) {
    std::string out;
    size_t at = 0;
    while (at < text.size()) {
        if (text[at] == '/' && at + 1 < text.size() && text[at + 1] == '/') {
            const size_t nl = text.find('\n', at);
            at = nl == std::string::npos ? text.size() : nl;   // keep the newline
        } else if (text[at] == '/' && at + 1 < text.size() && text[at + 1] == '*') {
            const size_t end = text.find("*/", at + 2);
            at = end == std::string::npos ? text.size() : end + 2;
            out += ' ';
        } else {
            out += text[at];
            ++at;
        }
    }
    return out;
}

// a reserved OpenCL type name used as an identifier: the form `name =` with a
// one-token initializer (`==` is not one; `name *`, `name xs[...]`, `const
// name * p` are the type's uses). Round 2's blocker was `const int j = unit >>
// 1, half = unit & 1;` in I8_STAGE; this catches it without a compiler.
static bool reserved_ident(const std::string & cl, const char * name) {
    const std::string nm(name);
    size_t at = 0;
    while ((at = cl.find(nm, at)) != std::string::npos) {
        const size_t e = at + nm.size();
        const bool left_ok  = at == 0 || !(std::isalnum((unsigned char)cl[at - 1]) || cl[at - 1] == '_');
        const bool right_ok = e >= cl.size() || !(std::isalnum((unsigned char)cl[e]) || cl[e] == '_');
        if (left_ok && right_ok) {
            size_t k = e;
            while (k < cl.size() && (cl[k] == ' ' || cl[k] == '\t')) ++k;
            if (k < cl.size() && cl[k] == '=' && (k + 1 >= cl.size() || cl[k + 1] != '=')) return true;
        }
        at = e;
    }
    return false;
}

static std::string read_text(const char * path, bool * ok) {
    *ok = false;
    std::FILE * f = std::fopen(path, "rb");
    if (f == nullptr) return std::string();
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    *ok = true;
    return text;
}

// the identifier as a whole token in cl text
static bool has_ident(const std::string & cl, const std::string & nm) {
    size_t at = 0;
    while ((at = cl.find(nm, at)) != std::string::npos) {
        const size_t e = at + nm.size();
        const bool left  = at == 0 || !(std::isalnum((unsigned char)cl[at - 1]) || cl[at - 1] == '_');
        const bool right = e >= cl.size() || !(std::isalnum((unsigned char)cl[e]) || cl[e] == '_');
        if (left && right) return true;
        at = e;
    }
    return false;
}

// clang, clang-18, clang-19, or $CLANG (first that runs); empty when none
static std::string find_clang(void) {
    const char * env = std::getenv("CLANG");
    if (env != nullptr && env[0] != 0 &&
        std::system((std::string(env) + " --version >/dev/null 2>&1").c_str()) == 0) {
        return env;
    }
    for (const char * c : { "clang", "clang-18", "clang-19" }) {
        if (std::system((std::string(c) + " --version >/dev/null 2>&1").c_str()) == 0) return c;
    }
    return std::string();
}

static void check_opencl_text(void) {
    bool ok_inc = false, ok_f16 = false, ok_i8 = false;
    const std::string inc = read_text(KQ_I8_INC_PATH, &ok_inc);
    const std::string f16 = read_text(KQ_I8_F16_PATH, &ok_f16);
    const std::string kr  = read_text(KQ_I8_KR_PATH,  &ok_i8);
    CHECK(ok_inc, "opencl: kq_i8_ops.inc is readable");
    CHECK(ok_f16, "opencl: mul_mm_kq_f16.cl is readable");
    CHECK(ok_i8,  "opencl: mul_mm_kq_i8.cl is readable");
    if (!ok_inc || !ok_f16 || !ok_i8) return;
    // the backend's assembly order: helpers, then the mm source's tables, then the kernel
    const std::string prog = inc + f16 + kr;
    const std::string cl = strip_comments(opencl_part(prog));
    // the .inc's OpenCL part must carry no string literal: the host-only block
    // (the dispatch rule and the format list) is behind #ifdef __cplusplus and
    // opencl_part drops it. Round 6's blocker was a literal there -> OpenCL C
    // sees __constant char *, an address-space change both compilers refused.
    const std::string inc_cl = strip_comments(opencl_part(inc));
    if (inc_cl.find('"') != std::string::npos) {
        std::printf("FAIL: opencl: a string literal in the .inc's OpenCL part (it is __constant char *)\n");
        ++g_bad;
    }
    CHECK(inc_cl.find('"') == std::string::npos, "opencl: no string literal outside the .inc's host-only block");
    // every kq_i8_* identifier the .cl kernels call must be defined in the
    // .inc's OpenCL part. Round 7's blocker: kq_i8_col, called by I8_STAGE,
    // sat in the host-only block, so clang at SG16 reported 4 uses of an
    // undeclared identifier. This check needs no clang.
    const std::string kr_cl = strip_comments(kr);
    std::vector<std::string> called;
    for (size_t at2 = 0; (at2 = kr_cl.find("kq_i8_", at2)) != std::string::npos; ) {
        size_t e2 = at2 + 6;
        while (e2 < kr_cl.size() && (std::isalnum((unsigned char)kr_cl[e2]) || kr_cl[e2] == '_')) ++e2;
        const std::string nm = kr_cl.substr(at2, e2 - at2);
        if (std::find(called.begin(), called.end(), nm) == called.end()) called.push_back(nm);
        at2 = e2;
    }
    CHECK(!called.empty(), "opencl: the kernels call kq_i8_* helpers");
    for (const std::string & nm : called) {
        const bool defined = has_ident(inc_cl, nm);
        if (!defined) std::printf("FAIL: opencl: the kernel calls %s, not defined in the .inc's OpenCL part\n", nm.c_str());
        CHECK(defined, "opencl: every kq_i8_* the kernels call is in the OpenCL part");
    }
    check_prelude_overloads();
    // the C++-only tokens a CL front end does not know; nullptr is the red line
    for (const char * tok : { "nullptr", "std::", "template<", "constexpr", "static_cast", "reinterpret_cast" }) {
        const bool bad = cl.find(tok) != std::string::npos;
        if (bad) std::printf("FAIL: opencl: C++-only token %s in the OpenCL part\n", tok);
        CHECK(!bad, "opencl: no C++-only token in the OpenCL part");
    }
    // a reserved type name used as an identifier (the round-2 blocker: `half`)
    for (const char * nm : { "half", "float", "double", "int", "char", "short", "long",
                             "uchar", "ushort", "uint", "ulong", "bool", "void" }) {
        const bool bad = reserved_ident(cl, nm);
        if (bad) std::printf("FAIL: opencl: reserved type name %s used as an identifier\n", nm);
        CHECK(!bad, "opencl: no reserved type name used as an identifier");
    }
    // compile the assembled program, when a clang exists; without one the text
    // checks are its pre-run (the device compile is the card gate's job)
    const std::string cc = find_clang();
    if (cc.empty()) {
        std::printf("note: no clang (clang, clang-18, clang-19, $CLANG); the assembled program's compile is skipped\n");
        return;
    }
    std::FILE * w = std::fopen(KQ_I8_ASSEMBLED_PATH, "wb");
    CHECK(w != nullptr, "opencl: the assembled program is writable");
    if (w == nullptr) return;
    const std::string all = std::string(kq_i8_prelude) + prog;
    std::fwrite(all.data(), 1, all.size(), w);
    std::fclose(w);
    for (const char * sg : { "16", "8" }) {
        const std::string cmd = cc + " -target spir64 -x cl -cl-std=CL3.0 -DSG=" + sg +
                               " -fsyntax-only \"" + KQ_I8_ASSEMBLED_PATH + "\" >/dev/null 2>&1";
        const int rc = std::system(cmd.c_str());
        if (rc != 0) std::printf("FAIL: opencl: the assembled int8 program does not compile at SG%s (%s)\n", sg, cc.c_str());
        CHECK(rc == 0, "opencl: the assembled int8 program compiles as OpenCL C");
    }
}

// 0190: the wide tile's own text, assembled as the backend assembles it (the
// helpers, the mm source's tables, the wide kernels) and compiled when a clang
// is present. Its geometry is the dispatch's: 16 sub-groups of 16 lanes, two
// columns a lane, so 512 columns a work-group.
static void check_wide_text(void) {
    bool ok_w = false, ok_inc = false, ok_f16 = false;
    const std::string w   = read_text(KQ_I8_WIDE_PATH, &ok_w);
    const std::string inc = read_text(KQ_I8_INC_PATH, &ok_inc);
    const std::string f16 = read_text(KQ_I8_F16_PATH, &ok_f16);
    CHECK(ok_w,   "opencl-wide: mul_mm_kq_i8_wide.cl is readable");
    if (!ok_w || !ok_inc || !ok_f16) return;
    const std::string cl = strip_comments(w);
    for (const char * arg : { "#define I8W_XSG 16", "#define I8W_NC 2", "#define I8W_XT 32" }) {
        const bool has = cl.find(arg) != std::string::npos || w.find(arg) != std::string::npos;
        CHECK(has, "opencl-wide: the geometry the dispatch assumes is in the source");
    }
    // both kernels of the file exist: the IQ4_NL one the int8 arm takes and the
    // Q8_0 one its prompt arm takes
    CHECK(has_ident(cl, "kernel_mul_mm_id_iq4_nl_i8_wide"), "opencl-wide: the IQ4_NL wide kernel");
    CHECK(has_ident(cl, "kernel_mul_mm_id_q8_0_i8_wide"),   "opencl-wide: the Q8_0 wide kernel");
    // every kq_i8_* helper it calls is defined in the .inc's OpenCL part
    const std::string inc_cl = strip_comments(opencl_part(inc));
    std::vector<std::string> called;
    for (size_t at = 0; (at = cl.find("kq_i8_", at)) != std::string::npos; ) {
        size_t e = at + 6;
        while (e < cl.size() && (std::isalnum((unsigned char)cl[e]) || cl[e] == '_')) ++e;
        const std::string nm = cl.substr(at, e - at);
        if (std::find(called.begin(), called.end(), nm) == called.end()) called.push_back(nm);
        at = e;
    }
    CHECK(!called.empty(), "opencl-wide: the wide kernels call kq_i8_* helpers");
    for (const std::string & nm : called) {
        const bool defined = has_ident(inc_cl, nm);
        if (!defined) std::printf("FAIL: opencl-wide: the kernel calls %s, not defined in the .inc\n", nm.c_str());
        CHECK(defined, "opencl-wide: every kq_i8_* the wide kernels call is in the OpenCL part");
    }
    for (const char * tok : { "nullptr", "std::", "template<", "constexpr", "static_cast", "reinterpret_cast" }) {
        const bool bad = cl.find(tok) != std::string::npos;
        if (bad) std::printf("FAIL: opencl-wide: C++-only token %s in the OpenCL source\n", tok);
        CHECK(!bad, "opencl-wide: no C++-only token");
    }
    for (const char * nm : { "half", "float", "double", "int", "char", "short", "long",
                             "uchar", "ushort", "uint", "ulong", "bool", "void" }) {
        const bool bad = reserved_ident(cl, nm);
        if (bad) std::printf("FAIL: opencl-wide: reserved type name %s used as an identifier\n", nm);
        CHECK(!bad, "opencl-wide: no reserved type name used as an identifier");
    }
    const std::string cc = find_clang();
    if (cc.empty()) {
        std::printf("note: no clang; the wide program's compile is skipped\n");
        return;
    }
    std::FILE * f = std::fopen(KQ_I8_WIDE_ASSEMBLED_PATH, "wb");
    CHECK(f != nullptr, "opencl-wide: the assembled wide program is writable");
    if (f == nullptr) return;
    const std::string all = std::string(kq_i8_prelude) + inc + f16 + w;
    std::fwrite(all.data(), 1, all.size(), f);
    std::fclose(f);
    const std::string cmd = cc + " -target spir64 -x cl -cl-std=CL3.0 -DSG=16" +
                            " -fsyntax-only \"" + KQ_I8_WIDE_ASSEMBLED_PATH + "\" >/dev/null 2>&1";
    const int rc = std::system(cmd.c_str());
    if (rc != 0) std::printf("FAIL: opencl-wide: the assembled wide program does not compile (%s)\n", cc.c_str());
    CHECK(rc == 0, "opencl-wide: the assembled wide program compiles as OpenCL C");
    // 0222: the same text as the 64-pair program (I8W_XT=64, I8W_SKIP=1), as load_cl_kernels builds it
    const std::string cmd64 = cc + " -target spir64 -x cl -cl-std=CL3.0 -DSG=16 -DI8W_XT=64 -DI8W_SKIP=1" +
                              " -fsyntax-only \"" + KQ_I8_WIDE_ASSEMBLED_PATH + "\" >/dev/null 2>&1";
    const int rc64 = std::system(cmd64.c_str());
    if (rc64 != 0) std::printf("FAIL: opencl-wide: the 64-pair program does not compile (%s)\n", cc.c_str());
    CHECK(rc64 == 0, "opencl-wide: the 64-pair program compiles as OpenCL C");
}

// 0222: the skip's text in the wide source: the group count rounds UP (a partial last group runs), every loop the
// skip bounds uses the same count, and with I8W_SKIP unset the program is today's (I8W_ROWS is I8W_XT, every group on)
static void check_xt64_text(void) {
    bool ok_w = false;
    const std::string w = read_text(KQ_I8_WIDE_PATH, &ok_w);
    CHECK(ok_w, "opencl-wide64: mul_mm_kq_i8_wide.cl is readable");
    if (!ok_w) return;
    const std::string cl = strip_comments(w);
    CHECK(cl.find("#define I8W_SKIP 0") != std::string::npos, "opencl-wide64: I8W_SKIP defaults to 0");
    CHECK(cl.find("sub_group_broadcast((te.z + 7) >> 3, 0)") != std::string::npos, "opencl-wide64: ng = ceil(te.z / 8), uniform");
    CHECK(cl.find("#define I8W_ROWS        (i8w_ng * 8)") != std::string::npos, "opencl-wide64: the staged rows = ng * 8");
    CHECK(cl.find("#define I8W_ROWS        I8W_XT") != std::string::npos, "opencl-wide64: unset, the staged rows = I8W_XT (today)");
    CHECK(cl.find("#define I8W_GROUP_ON(g) 1") != std::string::npos, "opencl-wide64: unset, every group runs (today)");
    CHECK(cl.find("if (I8W_GROUP_ON(g))") != std::string::npos, "opencl-wide64: the DPAS loop asks the group predicate");
    CHECK(cl.find("u < I8W_ROWS * nb * 2") != std::string::npos && cl.find("u < I8W_ROWS * nb;") != std::string::npos,
          "opencl-wide64: both staging loops bounded by I8W_ROWS");
    CHECK(cl.find("const int j = u / I8W_ROWS, row = u % I8W_ROWS;") != std::string::npos, "opencl-wide64: the scale loop's index by I8W_ROWS");
    CHECK(cl.find("if (slot >= te.y + te.z) continue;") != std::string::npos, "opencl-wide64: the store stops at the real count");
}

// ---- 0264 T-G: the 2D-block expert GEMM's gate, fed the served prompt shapes ----
// The gate is kq_id2d_refusal in kq_i8_ops.inc's host-only block: the function the dispatch calls directly after
// the 0222 block of ggml_cl_mul_mat_id_kq and after the 64-pair gate of ggml_cl_mul_mat_id_q8_0_prompt. No GPU
// here: a PATH test of the rule and a RULE test of the dispatch -- the CPU backend never runs the OpenCL
// dispatch. B.5 checks the call sites' text and B.4 is the card check (its TAKEN line proves the launch).
//
// The shapes come from the served unit's 1,024-token prompt graph exports:
//   contrib/refkernels/trellis-fa/fixtures/inkling-q8kv-ub1024.txt, MUL_MAT_ID lines 123-126 (the same four
//   at 512 and 2,048 rows: lines 123-126 of inkling-q8kv-ub512.txt / inkling-q8kv-ub2048.txt)
// In each group of four the order is Q8_0 down (ffn_moe_down-20), Q8_0 gate/up (ffn_moe_gate_up-20), IQ4_NL
// down (ffn_moe_down-0), IQ4_NL gate/up (ffn_moe_gate_up-0). From a line: src0 is the expert matrix
// [ne00, ne01, n_expert] (Q8_0 type 8, IQ4_NL type 20), src1 the activations [K, ne11, T] -- ne11 8 for down,
// 1 for the broadcast gate/up -- and src2 the ids view [n_used, T] with nb1 512, so n_used 8. The last field
// is the tensor's name, not a number. Down's K is 1,152 = 4.5 x 256: K is a multiple of 32, not the dense
// gate's 256, and the two down rows are the checks that catch a copied 256 rule (RED 1).
static void check_id2d_gate(void) {
    struct shape { const char * what; long ne00, ne01, n_expert, ne11; int n_used; };
    const shape served[] = {
        { "q8_0 ffn_moe_down-20",     1152, 2304, 128, 8, 8 },   // line 123
        { "q8_0 ffn_moe_gate_up-20",  2304, 2304, 128, 1, 8 },   // line 124
        { "iq4_nl ffn_moe_down-0",    1152, 2304, 128, 8, 8 },   // line 125
        { "iq4_nl ffn_moe_gate_up-0", 2304, 2304, 128, 1, 8 },   // line 126
    };
    // one launch's arguments: the accepted values, then the ones a check bends
    struct args {
        int asked, short_batch, sg, i8_arm, built, cache_src, type_ok, align_ok;
        long ne00, ne01, n_expert, ne11, n_tok;
        int n_used;
    };
    auto base = [](const shape & s, long n_tok) {
        return args{ 1, 0, 16, 1, 1, 0, 1, 1, s.ne00, s.ne01, s.n_expert, s.ne11, n_tok, s.n_used };
    };
    auto ask = [](const args & a) {
        return kq_id2d_refusal(a.asked, a.short_batch, a.sg, a.i8_arm, a.built, a.cache_src, a.type_ok, a.align_ok,
                               a.ne00, a.ne01, a.n_expert, a.n_used, a.ne11, a.n_tok);
    };
    char msg[240];

    // G1: the switch, only the exact text "1"
    CHECK(kq_id2d_wanted(nullptr) == 0, "id2d gate: switch: unset -> 0");
    CHECK(kq_id2d_wanted("") == 0, "id2d gate: switch: empty -> 0");
    CHECK(kq_id2d_wanted("0") == 0, "id2d gate: switch: =0 -> 0");
    CHECK(kq_id2d_wanted("2") == 0, "id2d gate: switch: =2 -> 0");
    CHECK(kq_id2d_wanted("on") == 0, "id2d gate: switch: on -> 0");
    CHECK(kq_id2d_wanted("11") == 0, "id2d gate: switch: =11 -> 0");
    CHECK(kq_id2d_wanted("1 ") == 0, "id2d gate: switch: `1 ` -> 0");
    CHECK(kq_id2d_wanted("1") == 1, "id2d gate: switch: =1 -> 1");

    for (const shape & s : served) {
        // G2: the export line at the three fixture row counts and the arm's tails
        for (long n_tok : { 1024L, 512L, 2048L, 16L, 17L, 1000L }) {
            std::snprintf(msg, sizeof(msg), "id2d gate: %s at %ld tokens -> ok", s.what, n_tok);
            CHECK(ask(base(s, n_tok)) == KQ_ID2D_OK, msg);
        }
        // G3: one refusal a check, the rest the export line's
        args a = base(s, 1024); a.asked = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, the switch off -> not-asked", s.what);
        CHECK(ask(a) == KQ_ID2D_NOT_ASKED, msg);
        a = base(s, 1024); a.short_batch = 1;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, a decode step -> short-batch", s.what);
        CHECK(ask(a) == KQ_ID2D_SHORT, msg);
        a = base(s, 1024); a.sg = 8;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, a sub-group 8 device -> sg8", s.what);
        CHECK(ask(a) == KQ_ID2D_SG, msg);
        a = base(s, 1024); a.i8_arm = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, a launch off the int8 arm -> not-i8", s.what);
        CHECK(ask(a) == KQ_ID2D_NOT_I8, msg);
        a = base(s, 1024); a.built = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, the program not built -> not-built", s.what);
        CHECK(ask(a) == KQ_ID2D_NOT_BUILT, msg);
        a = base(s, 1024); a.cache_src = 1;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, an expert cache's slots / bank -> expert-cache", s.what);
        CHECK(ask(a) == KQ_ID2D_CACHE, msg);
        a = base(s, 1024); a.type_ok = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, a type the arm has no kernel for -> type", s.what);
        CHECK(ask(a) == KQ_ID2D_TYPE, msg);
        a = base(s, 1024); a.align_ok = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, weight planes not 64-byte aligned -> align", s.what);
        CHECK(ask(a) == KQ_ID2D_ALIGN, msg);

        // G4: the order of the tests, the first that holds is the verdict
        const long limit = s.ne00 == 2304 ? 116509L : 233017L;   // ne00 * 8 * n_tok >= 2^31
        a = base(s, 1024); a.asked = 0; a.short_batch = 1; a.sg = 8; a.i8_arm = 0; a.built = 0; a.cache_src = 1;
        a.type_ok = 0; a.align_ok = 0; a.ne00 = s.ne00 - 2; a.n_expert = 513;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, the switch off comes before every refusal", s.what);
        CHECK(ask(a) == KQ_ID2D_NOT_ASKED, msg);
        a = base(s, 1024); a.short_batch = 1; a.sg = 8; a.i8_arm = 0; a.built = 0; a.cache_src = 1;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, short-batch comes before sg8 and not-built", s.what);
        CHECK(ask(a) == KQ_ID2D_SHORT, msg);
        a = base(s, 1024); a.sg = 8; a.i8_arm = 0; a.built = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, sg8 comes before not-i8 and not-built", s.what);
        CHECK(ask(a) == KQ_ID2D_SG, msg);
        a = base(s, 1024); a.i8_arm = 0; a.built = 0; a.cache_src = 1;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, not-i8 comes before not-built", s.what);
        CHECK(ask(a) == KQ_ID2D_NOT_I8, msg);
        a = base(s, 1024); a.built = 0; a.cache_src = 1; a.type_ok = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, not-built comes before expert-cache", s.what);
        CHECK(ask(a) == KQ_ID2D_NOT_BUILT, msg);
        a = base(s, 1024); a.cache_src = 1; a.type_ok = 0; a.ne00 = s.ne00 - 2;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, expert-cache comes before type", s.what);
        CHECK(ask(a) == KQ_ID2D_CACHE, msg);
        a = base(s, 1024); a.type_ok = 0; a.ne00 = s.ne00 - 2;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, type comes before shape", s.what);
        CHECK(ask(a) == KQ_ID2D_TYPE, msg);
        a = base(s, 1024); a.ne00 = s.ne00 - 2; a.align_ok = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, shape comes before align", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, limit); a.align_ok = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s at the %ld-token limit, align 0 -> limit", s.what, limit);
        CHECK(ask(a) == KQ_ID2D_LIMIT, msg);

        // G5: shape, one field bent a check, the rest the export line's
        a = base(s, 1024); a.ne00 = s.ne00 - 2;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, ne00 %ld is not a multiple of 32 -> shape", s.what, s.ne00 - 2);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.ne01 = 2306;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 2306 rows are not a multiple of 16 -> shape", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.ne01 = 0;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 0 rows -> shape", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.ne11 = 4;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, ne11 4 is neither 1 nor n_used -> shape", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.n_used = 17; a.ne11 = 17;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 17 slots -> shape", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.n_expert = 513;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 513 experts -> shape", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.n_expert = 4;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 4 experts with 8 slots -> shape", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        a = base(s, 1024); a.n_tok = 15;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 15 tokens -> shape (under the GEMM's minimum)", s.what);
        CHECK(ask(a) == KQ_ID2D_SHAPE, msg);
        // the bounds' other side: 512 experts, 16 slots, 16 tokens are inside it
        a = base(s, 16); a.n_expert = 512; a.n_used = 16; a.ne11 = 16;
        std::snprintf(msg, sizeof(msg), "id2d gate: %s, 512 experts and 16 slots at 16 tokens -> ok", s.what);
        CHECK(ask(a) == KQ_ID2D_OK, msg);

        // G6: the limits, the 2D block surfaces and the host's int sizes
        a = base(s, limit);
        std::snprintf(msg, sizeof(msg), "id2d gate: %s at the %ld-token limit -> limit", s.what, limit);
        CHECK(ask(a) == KQ_ID2D_LIMIT, msg);
        a = base(s, limit - 1);
        std::snprintf(msg, sizeof(msg), "id2d gate: %s one token below the limit -> ok", s.what);
        CHECK(ask(a) == KQ_ID2D_OK, msg);
    }
    CHECK(ask(args{ 1, 0, 16, 1, 1, 0, 1, 1, 32, 16, 128, 8, 2097152, 8 }) == KQ_ID2D_LIMIT,
          "id2d gate: ne00 32, 16 rows, 128 experts at 2,097,152 tokens -> limit (n_used * n_tok)");
    CHECK(ask(args{ 1, 0, 16, 1, 1, 0, 1, 1, 1152, 32768, 512, 8, 1024, 8 }) == KQ_ID2D_LIMIT,
          "id2d gate: 512 experts x 32,768 rows -> limit (n_expert * ne01)");
    CHECK(ask(args{ 1, 0, 16, 1, 1, 0, 1, 1, 1152, 32752, 512, 8, 1024, 8 }) == KQ_ID2D_OK,
          "id2d gate: 512 experts x 32,752 rows -> ok (one below the block surface)");

    // G7: Flash-Next's down line, the shape check_xt64's table carries as "flash-next down"
    CHECK(ask(args{ 1, 0, 16, 1, 1, 1, 1, 1, 640, 2560, 512, 10, 1024, 10 }) == KQ_ID2D_CACHE,
          "id2d gate: flash-next down [640,2560,512] with the expert cache -> expert-cache");
    CHECK(ask(args{ 1, 0, 16, 1, 1, 0, 1, 1, 640, 2560, 512, 10, 1024, 10 }) == KQ_ID2D_OK,
          "id2d gate: flash-next down [640,2560,512] without a cache -> ok");

    // G8: the DOWNGRADE line's reason=, the verdicts of the enum's order
    struct txt { int r; const char * why; };
    const txt reasons[] = {
        { KQ_ID2D_OK, "ok" }, { KQ_ID2D_NOT_ASKED, "not-asked" }, { KQ_ID2D_SHORT, "short-batch" },
        { KQ_ID2D_SG, "sg8" }, { KQ_ID2D_NOT_I8, "not-i8" }, { KQ_ID2D_NOT_BUILT, "not-built" },
        { KQ_ID2D_CACHE, "expert-cache" }, { KQ_ID2D_TYPE, "type" }, { KQ_ID2D_SHAPE, "shape" },
        { KQ_ID2D_LIMIT, "limit" }, { KQ_ID2D_ALIGN, "align" },
    };
    for (const txt & x : reasons) {
        std::snprintf(msg, sizeof(msg), "id2d gate: the reason text of verdict %d is %s", x.r, x.why);
        CHECK(std::strcmp(kq_id2d_reason(x.r), x.why) == 0, msg);
    }
    CHECK(std::strcmp(kq_id2d_reason(99), "unknown") == 0, "id2d gate: a verdict outside the enum is unknown");

    // G9: which verdicts print and count a line: ok, not-asked and the short batch are the designed routes
    struct log { int r; int want; };
    const log logs[] = {
        { KQ_ID2D_OK, 0 }, { KQ_ID2D_NOT_ASKED, 0 }, { KQ_ID2D_SHORT, 0 }, { KQ_ID2D_SG, 1 },
        { KQ_ID2D_NOT_I8, 1 }, { KQ_ID2D_NOT_BUILT, 1 }, { KQ_ID2D_CACHE, 1 }, { KQ_ID2D_TYPE, 1 },
        { KQ_ID2D_SHAPE, 1 }, { KQ_ID2D_LIMIT, 1 }, { KQ_ID2D_ALIGN, 1 },
    };
    for (const log & x : logs) {
        std::snprintf(msg, sizeof(msg), "id2d gate: logged(%d) is %d", x.r, x.want);
        CHECK(kq_id2d_logged(x.r) == x.want, msg);
    }

    // G10: the path= name of what runs in the arm's place
    CHECK(std::strcmp(kq_id2d_path(1, 1, 64, "tile"), "xt64") == 0, "id2d gate: path, the wide tile at 64 pairs -> xt64");
    CHECK(std::strcmp(kq_id2d_path(1, 1, 32, "tile"), "wide") == 0, "id2d gate: path, the wide tile at 32 pairs -> wide");
    CHECK(std::strcmp(kq_id2d_path(1, 0, 32, "tile"), "i8") == 0, "id2d gate: path, the narrow int8 tile -> i8");
    CHECK(std::strcmp(kq_id2d_path(1, 0, 64, "tile"), "i8") == 0, "id2d gate: path, no wide tile, tile 64 -> i8");
    CHECK(std::strcmp(kq_id2d_path(0, 1, 64, "matvec"), "matvec") == 0, "id2d gate: path, off the int8 arm -> the caller's text");
    CHECK(std::strcmp(kq_id2d_path(0, 0, 32, "tile"), "tile") == 0, "id2d gate: path, off the int8 arm -> the caller's tile");
}

// ---- 0264 T-P: the plan the dispatch sizes its pack buffers, its scale pitch and its route with ----
// kq_id2d_plan in kq_i8_ops.inc's host-only block: the function the dispatch sizes its pack buffers (xq_bytes),
// its scale pitch (tp) and its route (max_tiles) with. A path test of the rule, a rule test of the dispatch
// (the CPU backend never runs the OpenCL dispatch; B.5 checks the call sites' text and B.4 is the card check).
// The figures are literals, never computed by calling the product.
static void check_id2d_plan(void) {
    struct plan_row { long n_tok, n_pairs, max_tiles, tp, xq1152, xq2304, xd1152, xd2304; };
    const plan_row rows[] = {
        // n_tok, n_pairs = 8 x n_tok, max_tiles = ceil(n_pairs / 32) + min(128, n_pairs),
        // tp = ceil((n_pairs + 62) / 32) * 32 (the pitch covers n_pairs + 31 scales, a multiple of 32),
        // xq_bytes = n_pairs x K, xd_count = (K / 32) x tp
        { 1024, 8192,  384, 8224,  9437184, 18874368, 296064, 592128 },   // 128 experts x 8 slots, 1,024 tokens
        { 512,  4096,  256, 4128,  4718592, 9437184,  148608, 297216 },   // the 512-token fixture
        { 2048, 16384, 640, 16416, 18874368, 37748736, 590976, 1181952 }, // the 2,048-token fixture
        { 16,   128,   132, 160,   147456,  294912,   5760,   11520 },    // the GEMM's minimum
        { 17,   136,   133, 192,   156672,  313344,   6912,   13824 },    // one pair past 16
    };
    char msg[220];
    for (long K : { 1152L, 2304L }) {
        for (const plan_row & p : rows) {
            const kq_id2d_plan_t plan = kq_id2d_plan(K, 128, 8, p.n_tok);
            std::snprintf(msg, sizeof(msg), "id2d plan: K %ld at %ld tokens: tile %d", K, p.n_tok, plan.tile);
            CHECK(plan.tile == 32, msg);
            std::snprintf(msg, sizeof(msg), "id2d plan: K %ld at %ld tokens: n_pairs %ld", K, p.n_tok, plan.n_pairs);
            CHECK(plan.n_pairs == p.n_pairs, msg);
            std::snprintf(msg, sizeof(msg), "id2d plan: K %ld at %ld tokens: max_tiles %ld", K, p.n_tok, plan.max_tiles);
            CHECK(plan.max_tiles == p.max_tiles, msg);
            std::snprintf(msg, sizeof(msg), "id2d plan: K %ld at %ld tokens: tp %ld", K, p.n_tok, plan.tp);
            CHECK(plan.tp == p.tp, msg);
            std::snprintf(msg, sizeof(msg), "id2d plan: K %ld at %ld tokens: xq_bytes %ld", K, p.n_tok, plan.xq_bytes);
            CHECK(plan.xq_bytes == (K == 1152 ? p.xq1152 : p.xq2304), msg);
            std::snprintf(msg, sizeof(msg), "id2d plan: K %ld at %ld tokens: xd_count %ld", K, p.n_tok, plan.xd_count);
            CHECK(plan.xd_count == (K == 1152 ? p.xd1152 : p.xd2304), msg);
        }
    }
}

// ---- 0264 T-A: the route-packed activation's addressing (the shared part) ----
// kq_id2d_col / kq_id2d_xq / kq_id2d_xd / kq_id2d_groups sit in the SHARED part of kq_i8_ops.inc (the part an
// OpenCL program sees). The id2d program will get that file prepended (as the grouped matvec's program does),
// so from then on one text serves this host test and the kernels: a path test. At this commit no kernel
// includes these functions: a rule test of the shared text until the id2d program's prepend (B.5's S4 checks
// it).
//
// The ids buffer has the EXPORT's layout: an int32 parent of 128 columns a token, the 8 used ids in columns
// 0..7, read as the dispatch reads the view, at byte t * 512 + 4 * i (the ids line's nb `4 512`).
// The route is a MODEL of kernel_moe_route_tiles' contract (kernels/mul_mm_kq_f16.cl:2173-2204), not the
// kernel: the card cases of 0265 (B.4) run the kernel. The contract: pairs[] holds every pair p = t * 8 + i
// once, grouped by expert ascending; the order INSIDE an expert is not defined (the kernel fills it with
// atomics); the tiles are (expert, first, count) with count <= 32, an expert's tiles consecutive.
struct id2d_tile { int expert, first, count; };

static void id2d_route_model(const std::vector<int32_t> & ids, int n_cols, int n_tok, int n_used, int n_expert,
                             bool desc, std::vector<int> & pairs, std::vector<id2d_tile> & tiles) {
    std::vector<std::vector<int>> by((size_t) n_expert);
    for (int t = 0; t < n_tok; ++t) {
        for (int i = 0; i < n_used; ++i) {
            const int e = ids[(size_t) t * n_cols + i];
            if (e < 0) continue;                                   // an expert cache's other branch: no tile
            by[e < n_expert ? e : n_expert - 1].push_back(t * n_used + i);   // the kernel's min(r, n_expert - 1)
        }
    }
    pairs.clear();
    tiles.clear();
    for (int e = 0; e < n_expert; ++e) {
        std::vector<int> & v = by[e];
        if (desc) std::sort(v.rbegin(), v.rend());
        else      std::sort(v.begin(), v.end());
        const int base = (int) pairs.size();
        pairs.insert(pairs.end(), v.begin(), v.end());
        for (int s0 = 0; s0 < (int) v.size(); s0 += 32) {
            tiles.push_back(id2d_tile{ e, base + s0, (int) std::min(32, (int) v.size() - s0) });
        }
    }
}

// a served launch's per-expert counts laid out by tests/test-backend-ops.cpp's rule (:6552-6573): the run-length
// list L (expert e repeated cnt[e] times, e ascending), ids[t][i] = L[i * n + t]
static void id2d_ids_replay(std::vector<int32_t> & ids, const int cnt[128], int n_tok) {
    std::vector<int> list;
    for (int e = 0; e < 128; ++e) for (int c = 0; c < cnt[e]; ++c) list.push_back(e);
    ids.assign((size_t) 128 * n_tok, 0);
    for (int t = 0; t < n_tok; ++t) {
        for (int i = 0; i < 8; ++i) ids[(size_t) t * 128 + i] = list[(size_t) i * n_tok + t];
    }
}

static void check_id2d_pack(void) {
    // the three served launch count rows, copied from tests/test-backend-ops.cpp:6528-6530 (p5_replay rows
    // 3 / 4 / 5), number for number
    static const int cnt_a[128] = {
        0, 83, 685, 0, 4, 0, 0, 122, 78, 0, 296, 25, 0, 0, 7, 0,
        15, 0, 232, 0, 438, 82, 48, 0, 0, 4, 21, 151, 3, 2, 28, 20,
        12, 28, 0, 71, 99, 0, 128, 131, 142, 1, 2, 4, 0, 0, 0, 0,
        221, 0, 1, 109, 10, 6, 49, 4, 6, 0, 6, 36, 0, 3, 13, 0,
        603, 2, 287, 129, 11, 148, 35, 0, 1, 553, 268, 0, 5, 202, 58, 193,
        63, 138, 66, 1, 4, 17, 1, 85, 12, 275, 28, 63, 8, 20, 186, 44,
        0, 1, 91, 30, 331, 3, 181, 8, 0, 131, 0, 26, 0, 49, 0, 5,
        1, 2, 22, 20, 0, 23, 3, 144, 1, 1, 88, 81, 0, 13, 0, 5,
    };
    static const int cnt_b[128] = {
        0, 61, 514, 0, 8, 0, 0, 179, 68, 0, 389, 41, 2, 0, 7, 0,
        13, 0, 128, 4, 549, 65, 6, 4, 0, 3, 22, 173, 3, 2, 23, 20,
        2, 0, 2, 44, 100, 1, 117, 126, 260, 11, 15, 15, 0, 0, 0, 0,
        167, 2, 2, 171, 39, 12, 71, 9, 1, 1, 16, 33, 5, 11, 12, 0,
        551, 5, 341, 59, 24, 39, 39, 0, 2, 538, 244, 30, 55, 211, 35, 146,
        68, 124, 62, 7, 3, 16, 3, 152, 39, 348, 6, 28, 9, 24, 88, 28,
        0, 0, 96, 23, 358, 2, 273, 3, 0, 122, 0, 21, 0, 45, 3, 4,
        0, 3, 27, 20, 0, 52, 3, 120, 2, 1, 83, 30, 2, 43, 0, 3,
    };
    static const int cnt_c[128] = {
        1, 67, 104, 280, 15, 2, 1, 2, 200, 8, 402, 0, 245, 263, 0, 97,
        0, 44, 46, 118, 0, 316, 54, 12, 23, 40, 69, 7, 111, 13, 72, 5,
        189, 0, 3, 4, 11, 0, 26, 189, 0, 15, 22, 4, 0, 5, 91, 1,
        86, 3, 1, 97, 40, 0, 432, 27, 0, 204, 13, 25, 0, 2, 77, 63,
        68, 28, 15, 219, 0, 3, 3, 3, 256, 3, 8, 159, 0, 29, 7, 10,
        0, 157, 13, 5, 57, 25, 601, 14, 76, 100, 1, 0, 3, 97, 36, 4,
        64, 41, 15, 0, 3, 21, 83, 80, 0, 13, 22, 122, 1, 7, 8, 18,
        278, 39, 71, 7, 26, 47, 53, 28, 163, 2, 87, 244, 24, 12, 0, 366,
    };
    // the literals a routing must reproduce: tiles of 32 pairs, experts touched, the largest expert, the pairs
    // and the sum of the 8-pair groups over the tiles. The served rows are the launches' own; bal, skew and
    // tails are the other slopes (every expert 64 pairs, one expert all 8,192, and counts 1..64 twice).
    struct route { const char * tag; int n; long tiles, touched, max_pairs, pairs, groups; };
    const route lit[] = {
        { "u1024a", 1024, 314, 96, 685, 8192, 1073 },
        { "u1024b", 1024, 320, 104, 551, 8192, 1072 },
        { "u1024c", 1024, 320, 110, 601, 8192, 1071 },
        { "bal",    1024, 256, 128, 64, 8192, 1024 },
        { "skew",   1024, 256, 1, 8192, 8192, 1024 },
        { "tails",  520,  192, 128, 64, 4160, 576 },
    };
    const int n_used = 8;
    char msg[300];
    for (const route & r : lit) {
        std::vector<int32_t> ids;
        if (std::strcmp(r.tag, "u1024a") == 0) id2d_ids_replay(ids, cnt_a, r.n);
        else if (std::strcmp(r.tag, "u1024b") == 0) id2d_ids_replay(ids, cnt_b, r.n);
        else if (std::strcmp(r.tag, "u1024c") == 0) id2d_ids_replay(ids, cnt_c, r.n);
        else if (std::strcmp(r.tag, "bal") == 0) {
            ids.assign((size_t) 128 * r.n, 0);
            for (int t = 0; t < r.n; ++t) for (int i = 0; i < n_used; ++i) ids[(size_t) t * 128 + i] = (8 * t + i) % 128;
        } else if (std::strcmp(r.tag, "skew") == 0) {
            ids.assign((size_t) 128 * r.n, 0);
        } else {   // tails: expert e holds (e % 64) + 1 pairs, laid out by the served rows' rule
            int cnt[128];
            for (int e = 0; e < 128; ++e) cnt[e] = (e % 64) + 1;
            id2d_ids_replay(ids, cnt, r.n);
        }
        const int n_pairs = n_used * r.n;
        // the two in-expert orders: pairs ascending and pairs descending (the kernel's atomics define neither)
        for (const char * ord : { "ascending", "descending" }) {
            const bool desc = std::strcmp(ord, "descending") == 0;
            std::vector<int> pairs;
            std::vector<id2d_tile> tiles;
            id2d_route_model(ids, 128, r.n, n_used, 128, desc, pairs, tiles);

            // A1a: the model and the table -- every pair once, every tile row of the tile's expert, the counts
            // summing to n_pairs, and the routing's literals
            int dup = 0, off_expert = 0, out_range = 0, seen = 0;
            std::vector<int> visits((size_t) n_pairs, 0);
            for (const int p : pairs) {
                if (p < 0 || p >= n_pairs) { ++out_range; continue; }
                if (visits[p]++ != 0) ++dup; else ++seen;
            }
            for (const id2d_tile & tl : tiles) {
                for (int s = tl.first; s < tl.first + tl.count; ++s) {
                    const int p = pairs[s];
                    if (ids[(size_t) (p / n_used) * 128 + (p % n_used)] != tl.expert) ++off_expert;
                }
            }
            std::vector<int> cnt_by(128, 0);
            for (int t = 0; t < r.n; ++t) for (int i = 0; i < n_used; ++i) ++cnt_by[ids[(size_t) t * 128 + i]];
            int touched = 0, max_pairs = 0;
            for (int c : cnt_by) { if (c > 0) ++touched; if (c > max_pairs) max_pairs = c; }
            std::snprintf(msg, sizeof(msg),
                          "id2d pack: %s %s order: the model and the table (unseen %d, twice %d, rows off "
                          "their expert %d, tiles %d vs %ld, touched %d vs %ld, largest %d vs %ld, pairs %d vs %ld)",
                          r.tag, ord, n_pairs - seen, dup, off_expert, (int) tiles.size(), r.tiles, touched,
                          r.touched, max_pairs, r.max_pairs, n_pairs, r.pairs);
            CHECK(dup == 0 && off_expert == 0 && out_range == 0 && seen == n_pairs && (int) pairs.size() == n_pairs &&
                  (int) tiles.size() == r.tiles && touched == r.touched && max_pairs == r.max_pairs &&
                  (long) n_pairs == r.pairs, msg);

            // A1b: the 8-pair groups a slice of each tile's count runs, rounded up
            long groups = 0;
            for (const id2d_tile & tl : tiles) groups += kq_id2d_groups(tl.count);
            std::snprintf(msg, sizeof(msg), "id2d pack: %s %s order: the 8-pair groups over the tiles %ld vs %ld",
                          r.tag, ord, groups, r.groups);
            CHECK(groups == r.groups, msg);

            // A2: the source column of the quantized activation, for ne11 8 (the down lines 123 / 125) and
            // ne11 1 (the gate/up lines 124 / 126), and the byte it names in the export's activation, with the
            // export line's src1 strides as literals (down nb1 4608, nb2 36864; gate/up nb1 9216, nb2 9216)
            for (int ne11 : { 8, 1 }) {
                const long nb1 = ne11 == 8 ? 4608 : 9216;
                const long nb2 = ne11 == 8 ? 36864 : 9216;
                int miss = 0;
                for (int s = 0; s < n_pairs; ++s) {
                    const int p = pairs[s], t = p / n_used, i = p % n_used;
                    const int col = kq_id2d_col(p, n_used, ne11);
                    const bool right = ne11 == 8 ? col == p : col == t;
                    if (!right || (long) col * nb1 != (long) t * nb2 + (long) (i % ne11) * nb1) ++miss;
                }
                std::snprintf(msg, sizeof(msg),
                              "id2d pack: %s %s order: the source column for ne11 %d (%d rows miss)",
                              r.tag, ord, ne11, miss);
                CHECK(miss == 0, msg);
            }

            // A4: the codes and the scales in bounds, for (K 1152, ne11 8) the down line and (K 2304,
            // ne11 1) the gate/up line, over the plan the dispatch sizes its buffers with
            struct proj { long K; int ne11; };
            const proj projs[] = { { 1152, 8 }, { 2304, 1 } };
            for (const proj & pr : projs) {
                const kq_id2d_plan_t plan = kq_id2d_plan(pr.K, 128, 8, r.n);
                // A4a: a packed row is ne00 bytes of codes; a 32-row block read clamps to the surface's rows
                int miss = 0;
                for (const id2d_tile & tl : tiles) {
                    if (kq_id2d_xq(tl.first, 0, (int) pr.K) != tl.first * pr.K) ++miss;
                    const long last = std::min((long) tl.first + 31, (long) n_pairs - 1);
                    const long b = kq_id2d_xq((int) last, (int) pr.K - 1, (int) pr.K);
                    if (b != last * pr.K + pr.K - 1 || b < 0 || b >= plan.xq_bytes) ++miss;
                }
                std::snprintf(msg, sizeof(msg),
                              "id2d pack: %s %s order: the codes of K %ld in bounds of xq_bytes %ld "
                              "(%d tiles miss)", r.tag, ord, pr.K, plan.xq_bytes, miss);
                CHECK(miss == 0, msg);
                // A4b: the scales are block-major at pitch tp, which covers 32 scales from any packed row
                miss = 0;
                for (const id2d_tile & tl : tiles) {
                    if (kq_id2d_xd(tl.first, 0, (int) plan.tp) != tl.first) ++miss;
                    const long b = kq_id2d_xd(tl.first + 31, (int) (pr.K / 32) - 1, (int) plan.tp);
                    const long want = ((long) (pr.K / 32) - 1) * plan.tp + tl.first + 31;
                    if (b != want || b < 0 || b >= plan.xd_count) ++miss;
                }
                std::snprintf(msg, sizeof(msg),
                              "id2d pack: %s %s order: the scales of K %ld at pitch %ld in bounds of "
                              "xd_count %ld (%d tiles miss)", r.tag, ord, pr.K, plan.tp, plan.xd_count, miss);
                CHECK(miss == 0, msg);
            }

            // A5: the rows a pair writes, at token * nb2 + slot * nb1. The output line gives the output's ne
            // `2304 8 T 1` and not its strides: a contiguous f32 output has nb1 = 2304 * 4 = 9216 and
            // nb2 = 8 * 9216 = 73728, derived here.
            const long nb1 = 9216, nb2 = 73728;
            int miss = 0;
            std::vector<long> offs((size_t) n_pairs, 0);
            for (int s = 0; s < n_pairs; ++s) {
                const int p = pairs[s];
                const long o = (long) kq_idg_tok(p, n_used) * nb2 + (long) kq_idg_slot(p, n_used) * nb1;
                if (o < 0 || o >= (long) r.n * nb2) ++miss;
                offs[s] = o;
            }
            std::sort(offs.begin(), offs.end());
            for (int s = 1; s < n_pairs; ++s) if (offs[s] == offs[s - 1]) ++miss;
            std::snprintf(msg, sizeof(msg),
                          "id2d pack: %s %s order: the output rows (%d pairs miss or repeat a row set)",
                          r.tag, ord, miss);
            CHECK(miss == 0, msg);
        }
    }
    // A6: the groups of a count are (count + 7) / 8, rounded up (a partial last group runs)
    int miss = 0;
    for (int c = 0; c <= 32; ++c) if (kq_id2d_groups(c) != (c + 7) / 8) ++miss;
    std::snprintf(msg, sizeof(msg), "id2d pack: the 8-pair groups of a count 0..32 (%d counts miss (c + 7) / 8)", miss);
    CHECK(miss == 0, msg);
}

// ---- 0264 T-S: the dispatch's call sites in the source (a text check) ----
// Reads ggml-opencl.cpp and the id2d program's file through the paths tests/CMakeLists.txt defines. A source
// check proves the dispatch names the rule; it does not prove the launch: B.4 with its TAKEN line does.
static void check_id2d_source(void) {
    bool ok_src = false, ok_id2d = false;
    const std::string src   = read_text(KQ_I8_OPENCL_SRC_PATH, &ok_src);
    const std::string prog  = read_text(KQ_I8_ID2D_PATH, &ok_id2d);
    CHECK(ok_src, "id2d src: ggml-opencl.cpp is readable");
    const std::string cl = strip_comments(src);
    char msg[260];

    // S1: the switch, the rule's calls, the two log texts and the program's file, anywhere in the source
    const char * needs[] = {
        "getenv(\"GGML_OPENCL_KQ_MM_ID_I8_2D\")",
        "kq_id2d_wanted(",
        "kq_id2d_logged(",
        "kq_id2d_plan(",
        "kq_id2d_path(",
        "op=MUL_MAT_ID type=%s path=%s reason=%s what=id2d",
        "TAKEN src=opencl op=MUL_MAT_ID type=%s path=id2d tile=32 skip=1",
        "mul_mm_id_i8_2d.cl",
    };
    for (const char * n : needs) {
        std::snprintf(msg, sizeof(msg), "id2d src: ggml-opencl.cpp holds `%s`", n);
        CHECK(cl.find(n) != std::string::npos, msg);
    }

    // S2: in ggml_cl_mul_mat_id_kq, the gate is called after the 0222 block and before the kernel choice
    const size_t kq_begin = cl.find("static bool ggml_cl_mul_mat_id_kq(");
    const size_t kq_end   = kq_begin == std::string::npos ? std::string::npos
                             : cl.find("static bool ggml_cl_mul_mat_id_q8_0(", kq_begin);
    bool s2 = false;
    if (kq_begin != std::string::npos && kq_end != std::string::npos && kq_end > kq_begin) {
        const std::string span = cl.substr(kq_begin, kq_end - kq_begin);
        const size_t xt = span.find("kq_i8_xt64_refusal(");
        const size_t g  = span.find("kq_id2d_refusal(");
        const size_t k  = span.find("cl_kernel kernel = ids8 ? ids8_kernel");
        s2 = xt != std::string::npos && g != std::string::npos && k != std::string::npos && xt < g && g < k;
    }
    CHECK(s2, "id2d src: in ggml_cl_mul_mat_id_kq the gate lies after the 64-pair gate and before the kernel choice");

    // S3: in ggml_cl_mul_mat_id_q8_0_prompt, the gate lies after its 64-pair gate and before the route
    const size_t q_begin = cl.find("static bool ggml_cl_mul_mat_id_q8_0_prompt(");
    const size_t q_end   = q_begin == std::string::npos ? std::string::npos
                             : cl.find("static void ggml_cl_mul_mat_id(ggml_backend_t backend", q_begin);
    bool s3 = false;
    if (q_begin != std::string::npos && q_end != std::string::npos && q_end > q_begin) {
        const std::string span = cl.substr(q_begin, q_end - q_begin);
        const size_t xt = span.find("kq_i8_xt64_refusal(");
        const size_t g  = span.find("kq_id2d_refusal(");
        const size_t r  = xt == std::string::npos ? std::string::npos : span.find("kernel_moe_route_tiles", xt);
        s3 = xt != std::string::npos && g != std::string::npos && r != std::string::npos && xt < g && g < r;
    }
    CHECK(s3, "id2d src: in ggml_cl_mul_mat_id_q8_0_prompt the gate lies after its 64-pair gate and before the route");

    // S4: the id2d program's file is readable and uses the shared text's four functions as whole identifiers
    CHECK(ok_id2d, "id2d src: kernels/mul_mm_id_i8_2d.cl is readable");
    const std::string pc = strip_comments(prog);
    for (const char * nm : { "kq_id2d_col", "kq_id2d_xq", "kq_id2d_xd", "kq_id2d_groups" }) {
        std::snprintf(msg, sizeof(msg), "id2d src: the id2d program holds `%s` as a whole identifier", nm);
        CHECK(has_ident(pc, nm), msg);
    }
}

int main() {
    std::mt19937 rng(11);
    check_iq3s(rng, 400);
    check_iq4nl(rng, 400);
    check_indices();
    check_quant();
    check_dispatch();
    check_arm_refusal();
    check_formats();
    check_program();
    check_wide();
    check_xt64();
    check_idg();
    check_idg_addr();
    check_id2d_gate();
    check_id2d_plan();
    check_id2d_pack();
    check_id2d_source();
    check_columns();
    check_opencl_part();
    check_opencl_text();
    check_wide_text();
    check_xt64_text();
    if (g_bad == 0) std::printf("test-opencl-kq-i8: all OK\n");
    return g_bad == 0 ? 0 : 1;
}
