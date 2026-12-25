// DRAFT — NOT IN contrib/llama.cpp/patches/ (no Intel GPU / ocloc / llama.cpp
// tree in this environment to compile or run test-backend-ops).
//
// Tiled SG16 F32xF32 prompt GEMM for Flash-Next's remaining prompt-only
// DOWNGRADE key `f32 k=2560 cols=16+` (the MTP head's router: ~88.6 ms,
// ~1.1-1.4% of a 4K/32K prefill; README.md:872, CHANGELOG.md:832).
//
// Why this kernel:
//   - Patch 0570 specialized mul_mm_f32_f32_l4_lm.cl for skinny shapes
//     (BM=256 for router, BN=32/BK=64 for 1-row gate), but wide K=2560 with
//     cols >= 16 still hits generic fallback when shape guards miss.
//   - This standalone kernel uses SG16 coalesced loads with SLM-staged
//     A/B tiles (BM=64, BN=64, BK=16) and exact F32 accumulation (no FP16
//     rounding, zero accuracy risk for routers!).
//
// Integration notes:
//   - Add to ggml/src/ggml-opencl/kernels/mul_mm_f32_f32_l4_lm.cl (or its own
//     program) guarded by GGML_OPENCL_F32MM_K2560=1 (default 0).
//   - Dispatch when src0->type == F32 && src1->type == F32 &&
//     ne00 % 16 == 0 && ne11 >= 16 (and existing 0570 skinny paths decline).
//   - Verify with: test-backend-ops -b GPUOpenCL -o MUL_MAT -p type_a=f32,type_b=f32
//     including shape (k=2560, m=512, n=2048) and check 0 spills via KINFO=1.

#ifdef F32MM_WIDE_K_DRAFT_REFERENCE

#define F32K_BM 64
#define F32K_BN 64
#define F32K_BK 16
#define F32K_TM 4
#define F32K_TN 4
#define F32K_WG_M (F32K_BM / F32K_TM)   // 16
#define F32K_WG_N (F32K_BN / F32K_TN)   // 16 -> 256 threads/WG

// src0 (A): [K, M] column-major (row m stride = nb01 bytes, contiguous in K)
// src1 (B): [K, N] column-major (col n stride = nb11 bytes, contiguous in K)
// dst  (C): [M, N] column-major (col n stride = nb1  bytes, contiguous in M)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void kernel_mul_mm_f32_f32_wide_k(
        global const char * src0, ulong off0, ulong nb01,
        global const char * src1, ulong off1, ulong nb11,
        global char       * dst,  ulong offd, ulong nb1,
        int K, int M, int N) {
    const int tm = (int) get_local_id(0);   // 0..15 (row tile index)
    const int tn = (int) get_local_id(1);   // 0..15 (col tile index)
    const int lid = tn * F32K_WG_M + tm;    // 0..255
    const int bm0 = (int) get_group_id(0) * F32K_BM;
    const int bn0 = (int) get_group_id(1) * F32K_BN;

    local float sA[F32K_BK][F32K_BM + 1];   // +1 padding avoids bank conflicts
    local float sB[F32K_BK][F32K_BN + 1];

    float acc[F32K_TN][F32K_TM];
    _Pragma("unroll")
    for (int j = 0; j < F32K_TN; ++j) {
        _Pragma("unroll")
        for (int i = 0; i < F32K_TM; ++i) {
            acc[j][i] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += F32K_BK) {
        // Cooperatively load A[F32K_BM, F32K_BK] and B[F32K_BK, F32K_BN]
        // 256 threads load 64 * 16 = 1024 floats = 4 floats/thread each.
        _Pragma("unroll")
        for (int load = 0; load < 4; ++load) {
            const int idx = lid + load * 256;
            const int lm  = idx / F32K_BK;   // 0..63
            const int lk  = idx % F32K_BK;   // 0..15
            const int gm  = bm0 + lm;
            const int gk  = k0 + lk;
            const float va = (gm < M && gk < K)
                ? *((global const float *) (src0 + off0 + (ulong) gm * nb01) + gk)
                : 0.0f;
            sA[lk][lm] = va;

            const int ln  = idx / F32K_BK;   // 0..63
            const int gn  = bn0 + ln;
            const float vb = (gn < N && gk < K)
                ? *((global const float *) (src1 + off1 + (ulong) gn * nb11) + gk)
                : 0.0f;
            sB[lk][ln] = vb;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        _Pragma("unroll")
        for (int kk = 0; kk < F32K_BK; ++kk) {
            float a_reg[F32K_TM];
            float b_reg[F32K_TN];
            _Pragma("unroll")
            for (int i = 0; i < F32K_TM; ++i) {
                a_reg[i] = sA[kk][tm * F32K_TM + i];
            }
            _Pragma("unroll")
            for (int j = 0; j < F32K_TN; ++j) {
                b_reg[j] = sB[kk][tn * F32K_TN + j];
            }
            _Pragma("unroll")
            for (int j = 0; j < F32K_TN; ++j) {
                _Pragma("unroll")
                for (int i = 0; i < F32K_TM; ++i) {
                    acc[j][i] = fma(a_reg[i], b_reg[j], acc[j][i]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    _Pragma("unroll")
    for (int j = 0; j < F32K_TN; ++j) {
        const int gn = bn0 + tn * F32K_TN + j;
        if (gn >= N) {
            continue;
        }
        global float * c_col = (global float *) (dst + offd + (ulong) gn * nb1);
        _Pragma("unroll")
        for (int i = 0; i < F32K_TM; ++i) {
            const int gm = bm0 + tm * F32K_TM + i;
            if (gm < M) {
                c_col[gm] = acc[j][i];
            }
        }
    }
}

#endif // F32MM_WIDE_K_DRAFT_REFERENCE
