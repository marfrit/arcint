// The f16 ADD kernel's rounding rule, device-free.
//
// The CPU computes a binary op in f32 and rounds the result once
// (ggml/src/ggml-cpu/binary-ops.cpp, vec_binary_op_contiguous). The OpenCL
// f16 kernels used to round each f32 operand to f16 first and then add in
// f16, which is a second rounding on every element and one f16 ulp on some.
//
// This file replays the kernel's arithmetic on host threads against the CPU's
// rule at the shapes the suite runs: src0 f16, src1 f32, dst f16, at
// [33, 5, 2, 1] (src1 the same shape) and at [256, 5, 2, 1] with src1 a
// broadcast row of one element. Both shapes take kernel_add_f16, not the
// vec4 row kernel.
//
// The replay shows the two-rounding rule differs from the CPU's rule and the
// one-rounding rule matches it bit for bit. The kernel text is what pins the
// arithmetic the device runs; a kernel that rounds an operand before the add
// fails here.
//
// No GPU, no OpenCL runtime.
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_bad = 0;

#define CHECK(cond, what) do { if (!(cond)) { std::printf("FAIL: %s\n", what); ++g_bad; } } while (0)

// kernel_add_f16 with src1 f32, read back from add.cl before the fix: the f32
// operand converts to f16 first, then the add of two halves rounds again
static ggml_fp16_t rule_two_roundings(ggml_fp16_t a, float b) {
    return ggml_fp32_to_fp16(ggml_fp16_to_fp32(a) + ggml_fp16_to_fp32(ggml_fp32_to_fp16(b)));
}

// kernel_add_f16 with src1 f32, the f32 accumulate: both operands as f32,
// one add, one rounding to dst
static ggml_fp16_t rule_one_rounding(ggml_fp16_t a, float b) {
    return ggml_fp32_to_fp16(ggml_fp16_to_fp32(a) + b);
}

// the CPU's rule for src0 f16, src1 f32, dst f16
static ggml_fp16_t rule_cpu(ggml_fp16_t a, float b) {
    return ggml_fp32_to_fp16(ggml_fp16_to_fp32(a) + b);
}

static double nmse(const std::vector<float> & x, const std::vector<float> & y) {    double ab = 0.0, a0 = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        ab += (x[i] - y[i]) * (x[i] - y[i]);
        a0 += x[i] * x[i];
    }
    return ab / a0;
}

// one f16 ulp at the magnitude of v
static float ulp_at(float v) {
    const ggml_fp16_t h = ggml_fp32_to_fp16(v);
    return std::fabs(ggml_fp16_to_fp32((ggml_fp16_t) (h + 1)) - ggml_fp16_to_fp32(h));
}

struct replay {
    std::vector<float> cpu;      // CPU rule
    std::vector<float> one;      // f32 accumulate, one rounding
    std::vector<float> two;      // f16 operand rounding, then a f16 add
    int     differing_two = 0;   // elements where the two-rounding rule misses the CPU
    int     differing_one = 0;   // elements where the f32-accumulate rule misses the CPU
    double  nmse_two = 0.0;

    // the first element where the two-rounding rule misses the CPU, for the example
    bool        have_example = false;
    size_t      at = 0;
    ggml_fp16_t ex_a = 0, ex_cpu = 0, ex_two = 0;
    float       ex_b = 0.0f;
};

// the kernel's indexing: row (i1, i2, i3) of dst, i0 across ne00, src1 element
// i0 % ne10, strides from the tensors themselves
static replay run(const int64_t * ne0, const int64_t * ne1, uint32_t seed) {
    ggml_init_params p = { (size_t) 8*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ne0[0], ne0[1], ne0[2], ne0[3]);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne1[0], ne1[1], ne1[2], ne1[3]);

    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float * bd = (float *) b->data;
    for (int64_t i = 0; i < ggml_nelements(b); ++i) {
        bd[i] = dist(gen);
    }
    ggml_fp16_t * ad = (ggml_fp16_t *) a->data;
    for (int64_t i = 0; i < ggml_nelements(a); ++i) {
        ad[i] = ggml_fp32_to_fp16(dist(gen));   // src0 is stored f16
    }

    replay r;
    const size_t n = (size_t) ggml_nelements(a);
    r.cpu.resize(n);
    r.one.resize(n);
    r.two.resize(n);

    const int64_t ne00 = a->ne[0], ne01 = a->ne[1], ne02 = a->ne[2], ne03 = a->ne[3];
    const int64_t ne10 = b->ne[0], ne11 = b->ne[1], ne12 = b->ne[2], ne13 = b->ne[3];

    size_t k = 0;
    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i01 = 0; i01 < ne01; ++i01) {
                const int64_t i13 = i03 % ne13, i12 = i02 % ne12, i11 = i01 % ne11;
                const ggml_fp16_t * ap = (const ggml_fp16_t *) ((const char *) a->data + i01*a->nb[1] + i02*a->nb[2] + i03*a->nb[3]);
                const float * bp = (const float *) ((const char *) b->data + i11*b->nb[1] + i12*b->nb[2] + i13*b->nb[3]);
                for (int64_t i0 = 0; i0 < ne00; ++i0) {
                    const int64_t i10 = i0 % ne10;
                    const ggml_fp16_t x = *(const ggml_fp16_t *) ((const char *) ap + i0*a->nb[0]);
                    const float y = *(const float *) ((const char *) bp + i10*b->nb[0]);
                    const ggml_fp16_t c = rule_cpu(x, y);
                    const ggml_fp16_t o = rule_one_rounding(x, y);
                    const ggml_fp16_t t = rule_two_roundings(x, y);
                    r.cpu[k] = ggml_fp16_to_fp32(c);
                    r.one[k] = ggml_fp16_to_fp32(o);
                    r.two[k] = ggml_fp16_to_fp32(t);
                    r.differing_one += (o != c);
                    r.differing_two += (t != c);
                    if (t != c && !r.have_example) {
                        r.have_example = true;
                        r.at = k;
                        r.ex_a = x;
                        r.ex_b = y;
                        r.ex_cpu = c;
                        r.ex_two = t;
                    }
                    ++k;
                }
            }
        }
    }
    r.nmse_two = nmse(r.two, r.cpu);
    ggml_free(ctx);
    return r;
}

int main(void) {
    // ---- the suite's shapes: the f32 accumulate is bit-exact with the CPU ----
    struct shape { const char * name; int64_t ne0[4]; int64_t ne1[4]; };
    const shape shapes[] = {
        { "[33, 5, 2, 1], src1 same shape",     { 33, 5, 2, 1 }, { 33, 5, 2, 1 } },
        { "[256, 5, 2, 1], src1 row of one",    { 256, 5, 2, 1 }, { 1, 1, 1, 1 } },
    };

    for (const shape & s : shapes) {
        const replay r = run(s.ne0, s.ne1, 1234);
        std::printf("%s: two-rounding elements off %d of %zu, nmse %.4g; f32-accumulate elements off %d\n",
                    s.name, r.differing_two, r.two.size(), r.nmse_two, r.differing_one);
        CHECK(r.differing_one == 0, "the f32 accumulate reproduces the CPU bit for bit");
        CHECK(r.differing_two > 0, "the two-rounding rule is what the suite's error came from");
        // the suite's bound is nmse 1e-7; the double rounding sits at the same order
        CHECK(r.nmse_two > 5e-8 && r.nmse_two < 2e-6, "the two-rounding nmse is O(1e-7)");

        // the miss is bounded by the src1's rounding plus the sum's rounding: half ulp each,
        // which a cancelling sum can show at a larger fraction of the result's own ulp
        if (r.have_example) {
            const float c = ggml_fp16_to_fp32(r.ex_cpu), t = ggml_fp16_to_fp32(r.ex_two);
            const float bound = 0.5f * (ulp_at(r.ex_b) + ulp_at(c));
            std::printf("  first miss at %zu: src0 0x%04x (%.9g), src1 %.9g, cpu 0x%04x (%.9g), two 0x%04x (%.9g), delta %.9g, bound %.9g\n",
                        r.at, (unsigned) r.ex_a, (double) ggml_fp16_to_fp32(r.ex_a), (double) r.ex_b,
                        (unsigned) r.ex_cpu, (double) c, (unsigned) r.ex_two, (double) t,
                        (double) (c - t), (double) bound);
            CHECK(c != t, "the two-rounding rule misses the CPU on an element");
            CHECK(std::fabs(c - t) <= bound, "the miss stays inside the two rounding errors");
        } else {
            CHECK(false, "the two-rounding rule has an element example");
        }
    }

    // ---- the kernel text is the arithmetic the device runs ----
#ifdef GGML_OPENCL_ADD_CL_PATH
    {
        FILE * f = std::fopen(GGML_OPENCL_ADD_CL_PATH, "rb");
        CHECK(f != nullptr, "add.cl opens");
        if (f != nullptr) {
            std::vector<char> buf(65536, 0);
            const size_t len = std::fread(buf.data(), 1, buf.size() - 1, f);
            std::fclose(f);
            const std::string src(buf.data(), len);

            for (const char * name : { "kernel_add_f16", "kernel_add_row_f16" }) {
                const size_t a = src.find(std::string("kernel void ") + name + "(");
                CHECK(a != std::string::npos, "the f16 add kernel is in add.cl");
                if (a == std::string::npos) {
                    continue;
                }
                const size_t b = src.find("\nkernel void ", a + 12);
                const std::string body = src.substr(a, b == std::string::npos ? std::string::npos : b - a);

                // the operands stay f32 until the single rounding into dst
                CHECK(body.find("float v0") != std::string::npos || body.find("float4 v0") != std::string::npos,
                      "an f16 add kernel accumulates in f32");
                CHECK(body.find("convert_half(*((global float") == std::string::npos,
                      "an f16 add kernel does not round an f32 operand to f16 before the add");
                CHECK(body.find("convert_half4(src0_f32") == std::string::npos &&
                      body.find("convert_half4(src1_f32") == std::string::npos,
                      "the row kernel does not round an f32 operand to f16 before the add");
                CHECK(body.find("convert_half(v0 + v1)") != std::string::npos ||
                      body.find("convert_half4(v0 + v1)") != std::string::npos,
                      "an f16 add kernel rounds the sum to dst exactly once");
                CHECK(body.find("half4 v0, v1") == std::string::npos && body.find("half v0, v1") == std::string::npos,
                      "an f16 add kernel does not keep the sum in f16");
            }
        }
    }
#endif

    if (g_bad != 0) {
        std::printf("%d of the f16 add rounding checks failed\n", g_bad);
        return 1;
    }
    std::printf("f16 add rounding: all OK device-free\n");
    return 0;
}
