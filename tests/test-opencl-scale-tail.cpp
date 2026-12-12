// Device-free tests for the OpenCL SCALE launch's rounded tail: the element-count
// bound of the dense kernels and the dispatch that hands it over.
//
// The backend rounds every launch's global size up to a whole local size (the
// uniform-work-group rule in ggml-opencl-uniform.h), so a dense SCALE launch has
// work-items past its element count. Each of those work-items still executes the
// kernel's store, so a kernel without a bound writes past dst: the tail of the
// last work-group lands in whatever follows the buffer (a neighbouring tensor or
// the end of the allocation), which is the over-write this test pins.
//
// T-L replays the launches through the kernels' single store (one element or one
// float4/half4 a work-item), the dispatch's grid (elements, or elements/4 on the
// aligned vec4 path, local size 64) and the rounding helper itself, against a
// bounded dst with a sentinel behind it. The bound it honours comes from the
// kernel's own text: a kernel that declares the element count and exits the
// tail writes nothing past the count. Values inside the buffer are checked
// against the CPU's scale and bias.
//
// T-S reads the dispatch's and the kernel sources' text: the dense kernels take
// the count and exit at it, the dispatch sets it for both types, and the
// row-contiguous kernels keep their own bounded loop (their grid steps over
// rows, so no tail leaves a row).
//
// No GPU, no OpenCL runtime. Shapes are the failing report's ([10,10,10,10] and
// [100,10,10,10], both f16) plus odd counts on the scalar path.
#include "ggml.h"
#include "ggml-opencl-uniform.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_ok = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

static std::string slurp(const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

// a kernel's body, from its 'kernel void <name>(' to the brace that closes it,
// comments stripped so prose cannot satisfy or trip a check
static std::string kernel_body(const std::string & text, const char * name) {
    const std::string head = std::string("kernel void ") + name + "(";
    const size_t p = text.find(head);
    if (p == std::string::npos) return std::string();
    const size_t open = p + head.size() - 1;
    int depth = 1;
    size_t i = open + 1, end = std::string::npos;
    for (; i < text.size(); ++i) {
        if (text.compare(i, 2, "//") == 0) {
            const size_t nl = text.find('\n', i);
            i = nl == std::string::npos ? text.size() : nl;
            continue;
        }
        if (text.compare(i, 2, "/*") == 0) {
            const size_t e = text.find("*/", i + 2);
            i = e == std::string::npos ? text.size() : e + 1;
            continue;
        }
        if (text[i] == '(') ++depth;
        if (text[i] == ')') { if (--depth == 0) { end = i; break; } }
    }
    if (end == std::string::npos) return std::string();
    // the parameters, then the body
    size_t b = text.find('{', end);
    if (b == std::string::npos) return std::string();
    int bdepth = 1;
    size_t j = b + 1, close = std::string::npos;
    for (; j < text.size(); ++j) {
        if (text.compare(j, 2, "//") == 0) {
            const size_t nl = text.find('\n', j);
            j = nl == std::string::npos ? text.size() : nl;
            continue;
        }
        if (text.compare(j, 2, "/*") == 0) {
            const size_t e = text.find("*/", j + 2);
            j = e == std::string::npos ? text.size() : e + 1;
            continue;
        }
        if (text[j] == '{') ++bdepth;
        if (text[j] == '}') { if (--bdepth == 0) { close = j; break; } }
    }
    if (close == std::string::npos) return std::string();
    return text.substr(p, close + 1 - p);
}

// the parameter list of a kernel, comments stripped
static std::string kernel_params(const std::string & block) {
    const size_t open = block.find('(');
    if (open == std::string::npos) return std::string();
    int depth = 1;
    size_t i = open + 1;
    std::string out;
    for (; i < block.size(); ++i) {
        if (block.compare(i, 2, "//") == 0) {
            const size_t nl = block.find('\n', i);
            i = nl == std::string::npos ? block.size() : nl;
            continue;
        }
        if (block.compare(i, 2, "/*") == 0) {
            const size_t e = block.find("*/", i + 2);
            i = e == std::string::npos ? block.size() : e + 1;
            continue;
        }
        if (block[i] == '(') ++depth;
        if (block[i] == ')') { if (--depth == 0) break; }
        out += block[i];
    }
    return out;
}

// the text's bound: the element count is a parameter and the tail exits at it
static bool has_tail_exit(const std::string & block) {
    return block.find("int n") != std::string::npos && block.find("get_global_id(0) >= n") != std::string::npos &&
           block.find("return") != std::string::npos;
}

// ---- T-L: the launches replayed against a bounded dst ----
struct shape {
    const char * name;
    int64_t ne[4];
    float scale, bias;
    bool f16;
};

static const shape SHAPES[] = {
    { "f16 [10,10,10,10]", { 10, 10, 10, 10 }, 2.0f, 1.0f, true },   // the report's case, the vec4 path
    { "f16 [100,10,10,10]", { 100, 10, 10, 10 }, 0.5f, 0.0f, true }, // the report's second case
    { "f16 [7]",            { 7, 1, 1, 1 },     3.0f, 0.0f, true },   // the scalar path, a ragged count
    { "f16 [13,3,1,1]",     { 13, 3, 1, 1 },    1.5f, -0.5f, true }, // 39 elements, the scalar path
    { "f32 [10,10,10,10]",  { 10, 10, 10, 10 }, 2.0f, 1.0f, false }, // the f32 control: already bounded
};

// the dispatch's grid: the count is the element count (or /4 on the vec4 path),
// local size 64, then the backend's rounding; a ragged or misaligned count takes
// the scalar kernel
static size_t grid_and_items(const shape & s, bool & vec4) {
    size_t n = 1;
    for (int i = 0; i < 4; ++i) n *= (size_t) s.ne[i];
    vec4 = n % 4 == 0;
    if (vec4) n /= 4;
    size_t g = n;
    const size_t l = 64;
    ggml_cl_round_up_global_work_size(&g, &l, 1);
    return g;
}

static void t_launch(const std::string & cl, const char * k4_name, const char * k_name, bool f16) {
    const std::string block4  = kernel_body(cl, k4_name);
    const std::string block1  = kernel_body(cl, k_name);
    CHECK(!block4.empty() && !block1.empty(), "T-L the dense kernels %s and %s are in the source", k4_name, k_name);
    if (block4.empty() || block1.empty()) return;

    const bool bound4 = has_tail_exit(block4);
    const bool bound1 = has_tail_exit(block1);

    for (const shape & s : SHAPES) {
        if (s.f16 != f16) continue;
        bool vec4 = false;
        const size_t g = grid_and_items(s, vec4);
        const bool bound = vec4 ? bound4 : bound1;
        size_t n = 1;
        for (int i = 0; i < 4; ++i) n *= (size_t) s.ne[i];
        const size_t items = vec4 ? n / 4 : n;
        const size_t esz = s.f16 ? 2 : 4;
        const size_t span = vec4 ? 4 * esz : esz;   // bytes one work-item writes

        // dst: the elements, then a sentinel behind them
        std::vector<unsigned char> dst(n * esz);
        std::vector<unsigned char> tail(4096, 0xA5);
        // the source: small integers, exact in half and in float
        std::vector<float> src(n);
        for (size_t i = 0; i < n; ++i) src[i] = (float) ((int) (i % 9) - 4);

        size_t written_past = 0, first_past = 0; bool have_first = false;
        size_t wrong = 0, unwritten = 0;
        std::vector<unsigned char> seen(n, 0);
        for (size_t it = 0; it < g; ++it) {
            if (bound && it >= items) continue;
            const size_t at = it * span;
            const size_t row = vec4 ? it * 4 : it;   // the element the store lands on
            if (at + span > dst.size()) {
                // past the dst: in the sentinel region, so count the bytes it would touch
                size_t over = 0;
                for (size_t b = 0; b < span; ++b) if (at + b >= dst.size()) { if (tail[(at + b) - dst.size()] == 0xA5) ++over; tail[(at + b) - dst.size()] = 0x00; }
                written_past += over;
                if (!have_first) { first_past = at; have_first = true; }
                continue;
            }
            for (size_t e = 0; e < (vec4 ? 4 : 1); ++e) {
                const size_t el = row + e;
                if (el >= n) continue;
                const float v = src[el] * s.scale + s.bias;
                if (s.f16) {
                    const ggml_fp16_t h = ggml_fp32_to_fp16(v);
                    std::memcpy(&dst[el * 2], &h, 2);
                } else {
                    std::memcpy(&dst[el * 4], &v, 4);
                }
                seen[el] = 1;
            }
        }

        for (size_t el = 0; el < n; ++el) {
            if (!seen[el]) { ++unwritten; continue; }
            float got;
            if (s.f16) {
                ggml_fp16_t h; std::memcpy(&h, &dst[el * 2], 2);
                got = ggml_fp16_to_fp32(h);
            } else {
                std::memcpy(&got, &dst[el * 4], 4);
            }
            const float want = src[el] * s.scale + s.bias;
            const double tol = s.f16 ? 1e-3 * std::fabs((double) want) + 1e-3 : 0.0;
            if (std::fabs((double) got - (double) want) > tol) ++wrong;
        }

        CHECK(written_past == 0, "T-L %s: the launch writes %zu byte(s) past dst (%zu elements, %zu work-items, %zu items%s, local 64), first byte %zu",
              s.name, written_past, n, items, g, vec4 ? " vec4" : " scalar", first_past);
        CHECK(wrong == 0 && unwritten == 0, "T-L %s: %zu element(s) wrong against the CPU scale, %zu unwritten",
              s.name, wrong, unwritten);
    }
}

// ---- T-S: the dispatch's and the kernels' text ----
static void t_source(const std::string & src, const std::string & cl) {
    // the dispatch region of ggml_cl_scale
    const size_t p = src.find("static void ggml_cl_scale(");
    CHECK(p != std::string::npos, "T-S the dispatch ggml_cl_scale exists");
    if (p != std::string::npos) {
        const size_t q = src.find("static void ", p + 10);
        const std::string region = src.substr(p, q == std::string::npos ? std::string::npos : q - p);
        CHECK(region.find("&n_arg") != std::string::npos, "T-S1 the dense launch passes the element count");
        CHECK(region.find("if (!is_f16)") == std::string::npos,
              "T-S2 the count reaches both types, not f32 only");
        CHECK(region.find("sizeof(int), &n_arg") != std::string::npos, "T-S3 the count is the int argument");
    }
    // the dense kernels: the count parameter and the tail exit
    for (const char * name : { "kernel_scale_f32", "kernel_scale_f32_4", "kernel_scale_f16", "kernel_scale_f16_4" }) {
        const std::string block = kernel_body(cl, name);
        CHECK(!block.empty(), "T-S4 %s is in the source", name);
        if (block.empty()) continue;
        const bool count = kernel_params(block).find("int n") != std::string::npos;
        CHECK(count, "T-S5 %s takes the element count", name);
        CHECK(has_tail_exit(block), "T-S6 %s exits the rounded tail", name);
    }
    // the row-contiguous kernels: a bounded loop, no count argument
    for (const char * name : { "kernel_scale_f16_nc", "kernel_scale_f32_nc" }) {
        const std::string block = kernel_body(cl, name);
        CHECK(!block.empty(), "T-S7 %s is in the source", name);
        if (block.empty()) continue;
        CHECK(block.find("i0 < ne00") != std::string::npos, "T-S8 %s loops over its row's elements only", name);
    }
}

int main() {
#ifdef GGML_OPENCL_SRC_PATH
    const std::string src = slurp(GGML_OPENCL_SRC_PATH);
#else
    const std::string src = slurp("ggml/src/ggml-opencl/ggml-opencl.cpp");
#endif
#ifdef GGML_OPENCL_SCALE_CL_PATH
    const std::string cl = slurp(GGML_OPENCL_SCALE_CL_PATH);
#else
    const std::string cl = slurp("ggml/src/ggml-opencl/kernels/scale.cl");
#endif
    CHECK(!src.empty() && !cl.empty(), "the dispatch and the kernel source are readable");
    if (src.empty() || cl.empty()) return 1;

    t_launch(cl, "kernel_scale_f16_4", "kernel_scale_f16", true);
    t_launch(cl, "kernel_scale_f32_4", "kernel_scale_f32", false);
    t_source(src, cl);

    std::printf("test-opencl-scale-tail: %d ok, %d failed\n", g_ok, g_bad);
    return g_bad == 0 ? 0 : 1;
}
