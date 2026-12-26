#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                        \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_fails++;                                                               \
        }                                                                            \
    } while (0)

static void test_nf_quants_and_matmul() {
    CHECK(ggml_blck_size(GGML_TYPE_NF4_FV51) == 128, "NF4 qk");
    CHECK(ggml_type_size(GGML_TYPE_NF4_FV51) == 66,  "NF4 bytes");
    CHECK(ggml_blck_size(GGML_TYPE_NF5_FV51) == 64,  "NF5 qk");
    CHECK(ggml_type_size(GGML_TYPE_NF5_FV51) == 42,  "NF5 bytes");
    CHECK(ggml_blck_size(GGML_TYPE_NF3_FV51) == 128, "NF3 qk");
    CHECK(ggml_type_size(GGML_TYPE_NF3_FV51) == 50,  "NF3 bytes");

    const ggml_type types[3] = { GGML_TYPE_NF4_FV51, GGML_TYPE_NF5_FV51, GGML_TYPE_NF3_FV51 };
    const int64_t K = 256;
    const int64_t M = 4;
    const int64_t N = 2;

    std::vector<float> x_data((size_t)(K * N));
    for (size_t i = 0; i < x_data.size(); ++i) {
        x_data[i] = sinf(0.13f * (float) i + 0.5f);
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init");

    for (ggml_type qt : types) {
        ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w = ggml_new_tensor_2d(ctx, qt, K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        memcpy(x->data, x_data.data(), x_data.size() * sizeof(float));

        const size_t nblk_row = (size_t)(K / ggml_blck_size(qt));
        const size_t bsz = ggml_type_size(qt);
        uint8_t * wp = (uint8_t *) w->data;
        for (int64_t r = 0; r < M; ++r) {
            for (size_t b = 0; b < nblk_row; ++b) {
                uint8_t * blk = wp + ((size_t) r * nblk_row + b) * bsz;
                uint16_t d = ggml_fp32_to_fp16(0.25f + 0.125f * (float) ((r + b) & 3));
                memcpy(blk, &d, 2);
                for (size_t j = 2; j < bsz; ++j) {
                    blk[j] = (uint8_t) ((r * 37 + b * 17 + j * 13 + 7) & 0xff);
                }
            }
        }

        std::vector<float> w_f32((size_t)(K * M));
        const ggml_to_float_t to_f32 = ggml_get_type_traits(qt)->to_float;
        CHECK(to_f32 != nullptr, "to_float for %s", ggml_type_name(qt));
        for (int64_t r = 0; r < M; ++r) {
            to_f32((const char *) w->data + (size_t) r * w->nb[1], w_f32.data() + (size_t) r * (size_t) K, K);
        }

        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_graph_compute(cpu, gf);

        const float * yp = (const float *) y->data;
        float max_err = 0.0f;
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t r = 0; r < M; ++r) {
                double ref = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    ref += (double) w_f32[(size_t) r * (size_t) K + (size_t) k] * (double) x_data[(size_t) n * (size_t) K + (size_t) k];
                }
                float err = fabsf(yp[n * M + r] - (float) ref);
                if (err > max_err) max_err = err;
            }
        }
        CHECK(max_err < 1e-4f, "%s matmul max_err=%.6g", ggml_type_name(qt), max_err);
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
}

static void test_fv51_rot_roundtrip() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    const int64_t dims[2] = { 2304, 3072 };
    for (int64_t C : dims) {
        const int64_t nb = C / 256;
        const int64_t T  = 3;
        ggml_init_params p = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, T);
        ggml_tensor * sg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        ggml_tensor * Q  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb, nb);

        float * xp = (float *) x->data;
        for (int64_t i = 0; i < C * T; ++i) xp[i] = cosf(0.07f * (float) i);
        float * sgp = (float *) sg->data;
        for (int64_t i = 0; i < C; ++i) sgp[i] = ((i * 7 + 3) & 1) ? 1.0f : -1.0f;

        std::vector<double> u((size_t) nb);
        double un2 = 0.0;
        for (int64_t i = 0; i < nb; ++i) { u[(size_t) i] = sin((double)(i + 1) * 0.73); un2 += u[(size_t) i] * u[(size_t) i]; }
        float * Qp = (float *) Q->data;
        for (int64_t r = 0; r < nb; ++r) {
            for (int64_t c = 0; c < nb; ++c) {
                double val = (r == c ? 1.0 : 0.0) - 2.0 * u[(size_t) r] * u[(size_t) c] / un2;
                Qp[r * nb + c] = (float) val;
            }
        }

        ggml_tensor * fwd = ggml_fv51_rot(ctx, x, sg, Q, false);
        ggml_tensor * inv = ggml_fv51_rot(ctx, fwd, sg, Q, true);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, inv);
        ggml_backend_graph_compute(cpu, gf);

        const float * fp = (const float *) fwd->data;
        const float * ip = (const float *) inv->data;
        float max_err = 0.0f;
        for (int64_t i = 0; i < C * T; ++i) {
            float err = fabsf(ip[i] - xp[i]);
            if (err > max_err) max_err = err;
        }
        CHECK(max_err < 1e-4f, "FV51_ROT C=%lld roundtrip max_err=%.6g", (long long) C, max_err);

        for (int64_t t = 0; t < T; ++t) {
            double nx = 0.0, nf = 0.0;
            for (int64_t i = 0; i < C; ++i) {
                nx += (double) xp[t * C + i] * xp[t * C + i];
                nf += (double) fp[t * C + i] * fp[t * C + i];
            }
            CHECK(fabs(nx - nf) / nx < 1e-5, "FV51_ROT C=%lld t=%lld norm drift %.6g", (long long) C, (long long) t, fabs(nx - nf) / nx);
        }
        ggml_free(ctx);
    }
    ggml_backend_free(cpu);
}

static void test_fv51_trellis_mm_and_id() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    const int64_t K = 1152; // 2 trellis super-blocks (2 * 576 = 1152)
    const int64_t R = 4;
    const int64_t T = 2;

    ggml_init_params p = { 8 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * lut = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 4, 1024);
    int8_t * lp = (int8_t *) lut->data;
    for (int i = 0; i < 4096; ++i) lp[i] = (int8_t) ((i * 29 + 11) % 121 - 60);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    float * xp = (float *) x->data;
    for (int64_t i = 0; i < K * T; ++i) xp[i] = sinf(0.05f * (float) i);

    const int rates[3] = { 4, 6, 8 };
    const int64_t n_exp = 3;
    std::vector<uint8_t> concat_pay;
    uint32_t meta_vals[3 * 4] = {};

    std::vector<ggml_tensor *> mm_outs;
    ggml_tensor * al_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, R, n_exp);
    uint16_t * al_all_p = (uint16_t *) al_all->data;

    for (int e = 0; e < n_exp; ++e) {
        const int rate = rates[e];
        const int64_t row_bytes = (K / 576) * 18 * rate;
        meta_vals[e * 4 + 0] = (uint32_t) rate;               // col 0: gu rate
        meta_vals[e * 4 + 1] = (uint32_t) rate;               // col 1: dn rate
        meta_vals[e * 4 + 2] = (uint32_t) concat_pay.size();  // col 2: gu offset
        meta_vals[e * 4 + 3] = (uint32_t) concat_pay.size();  // col 3: dn offset

        ggml_tensor * pay = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, row_bytes, R);
        ggml_tensor * al  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, R);
        uint8_t * pp = (uint8_t *) pay->data;
        uint16_t * ap = (uint16_t *) al->data;
        for (int64_t r = 0; r < R; ++r) {
            ap[r] = ggml_fp32_to_fp16(0.5f + 0.25f * (float) (e + r));
            al_all_p[e * R + r] = ap[r];
            for (int64_t j = 0; j < row_bytes; ++j) {
                uint8_t b = (uint8_t) ((e * 71 + r * 31 + j * 17 + 5) & 0xff);
                pp[r * row_bytes + j] = b;
                concat_pay.push_back(b);
            }
        }
        mm_outs.push_back(ggml_fv51_trellis_mm(ctx, pay, al, lut, x, rate, (int32_t) K));
    }

    ggml_tensor * pay_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) concat_pay.size());
    memcpy(pay_all->data, concat_pay.data(), concat_pay.size());
    ggml_tensor * meta = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, n_exp);
    memcpy(meta->data, meta_vals, sizeof(meta_vals));

    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, T);
    int32_t * idsp = (int32_t *) ids->data;
    idsp[0] = 0; idsp[1] = 2;
    idsp[2] = 1; idsp[3] = 0;

    ggml_tensor * x3 = ggml_reshape_3d(ctx, x, K, 1, T);
    ggml_tensor * y_id = ggml_fv51_trellis_mm_id(ctx, pay_all, al_all, meta, lut, x3, ids, 0);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (auto * t : mm_outs) ggml_build_forward_expand(gf, t);
    ggml_build_forward_expand(gf, y_id);
    ggml_backend_graph_compute(cpu, gf);

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < 2; ++s) {
            const int ex = idsp[t * 2 + s];
            const float * ref = (const float *) mm_outs[(size_t) ex]->data + t * R;
            const float * got = (const float *) ((const char *) y_id->data + (size_t) s * y_id->nb[1] + (size_t) t * y_id->nb[2]);
            float max_err = 0.0f;
            bool nonzero = false;
            for (int64_t r = 0; r < R; ++r) {
                if (fabsf(ref[r]) > 1e-6f) nonzero = true;
                float err = fabsf(got[r] - ref[r]);
                if (err > max_err) max_err = err;
            }
            CHECK(nonzero, "trellis output should be nonzero (t=%lld ex=%d)", (long long) t, ex);
            CHECK(max_err < 1e-6f, "TRELLIS_MM_ID vs TRELLIS_MM t=%lld s=%lld ex=%d err=%.6g",
                  (long long) t, (long long) s, ex, max_err);
        }
    }

    ggml_free(ctx);
    ggml_backend_free(cpu);
}

int main() {
    test_nf_quants_and_matmul();
    test_fv51_rot_roundtrip();
    test_fv51_trellis_mm_and_id();
    if (g_fails == 0) {
        printf("test_fv51: ALL PASSED\n");
        return 0;
    }
    fprintf(stderr, "test_fv51: %d FAILURE(S)\n", g_fails);
    return 1;
}
