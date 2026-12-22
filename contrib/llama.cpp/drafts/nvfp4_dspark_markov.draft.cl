// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// GPU GET_ROWS kernel for GGML_TYPE_NVFP4, targeted at unsloth's
// dspark-Inkling-2-Mini-Q8_0 drafter whose markov_w1/joint weights are NVFP4.
// Today OpenCL declines NVFP4 GET_ROWS to the CPU, making that drafter slower
// than plain decoding (README.md "Known limits", GitHub #11).
//
// Layout (ggml block_nvfp4, QK_NVFP4 = 64):
//   - 4 UE4M3 scale bytes (one per 16 values; 0x00 and 0x7F decode to 0.0f)
//   - 32 packed E2M1 nibble bytes (low nibble = value 0..7 of each 16-value
//     group, high nibble = value 8..15; check exact byte order against
//     ggml-common.h `block_nvfp4` at pin 74e7f44 before enabling).
//
// Integration notes:
//   - Add to ggml/src/ggml-opencl/kernels/get_rows.cl and wire GGML_TYPE_NVFP4
//     into ggml_opencl_supports_op(GET_ROWS) + dispatch.
//   - Verify with: test-backend-ops -b GPUOpenCL -o GET_ROWS -p type_a=nvfp4
//     and compare DSpark markov_w1 rows bit-for-bit against the CPU backend.

#ifdef NVFP4_GET_ROWS_DRAFT_REFERENCE

static inline float nvfp4_ue4m3_to_f32(uchar x) {
    // Matches inferzero/zero/kernels/decode.cl UE4M3 decode (0x00 and 0x7F -> 0)
    const uint e = (x >> 3) & 15u;
    const uint m = x & 7u;
    const bool z = (x == 0u || x == 0x7Fu);
    const int  M = z ? 0 : (e == 0u ? (int) m : 8 + (int) m);
    const int  E = (z || e == 0u) ? 1 : (int) e;
    return ldexp((float) M, E - 11);
}

static inline float nvfp4_e2m1_to_f32(uchar nibble) {
    // Exact E2M1 magnitude table (IEEE-style 4-bit float, bias 1)
    const float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    const float v = mag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// One work-item per 64-value NVFP4 block of the requested row.
// src0: [ne00, ne01] NVFP4 blocks (36 bytes/block, nb01 bytes/row)
// src1: row indices (int32)
// dst:  [ne00, n_rows] F32 (nb1 bytes/row)
kernel void kernel_get_rows_nvfp4_f32(
        global const char * src0, ulong off0,
        global const char * src1, ulong off1,
        global char       * dst,  ulong offd,
        int ne00, ulong nb01,
        int n_rows, ulong nb1, ulong nb10) {
    const int nblk = ne00 / 64;
    const int blk  = (int) get_global_id(0);
    const int r    = (int) get_global_id(1);
    if (blk >= nblk || r >= n_rows) {
        return;
    }
    const int row_idx = *((global const int *) (src1 + off1 + (ulong) r * nb10));
    global const uchar * bp = (global const uchar *) (src0 + off0 + (ulong) row_idx * nb01) + (ulong) blk * 36;
    global float * out = (global float *) (dst + offd + (ulong) r * nb1) + (ulong) blk * 64;

    // 4 sub-blocks of 16 values each (1 UE4M3 scale + 8 packed bytes)
    _Pragma("unroll")
    for (int sb = 0; sb < 4; ++sb) {
        const float sc = nvfp4_ue4m3_to_f32(bp[sb]);
        global const uchar * qs = bp + 4 + sb * 8;
        global float * o = out + sb * 16;
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            const uchar q = qs[i];
            o[i]     = nvfp4_e2m1_to_f32(q & 0x0Fu) * sc;
            o[i + 8] = nvfp4_e2m1_to_f32((q >> 4) & 0x0Fu) * sc;
        }
    }
}

#endif // NVFP4_GET_ROWS_DRAFT_REFERENCE
