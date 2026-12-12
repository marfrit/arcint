// Device-free tests for the generic copy kernels' destination coordinates and for the copy
// dispatch's kernel choice.
//
// The shipped kernel text split the flat element ordinal with four 64-bit divides and modulos
// PER ELEMENT (i0 = n % ne0, ...) so that a strided destination got its stride right. Xe has
// no 64-bit integer divider: each of the four compiles to a reciprocal and a correction
// sequence, and the copy loop grew from ~36 to ~936 instructions per element - Inkling's
// residual-stack writes (a strided [n_embd,1,4] destination view) ran 4.4x the production
// build's time. The kernels now split the ordinal once per work item, in 32-bit shifted
// magic multiplies the host computes (ggml-opencl-cpy-coords.h), and carry the coordinates
// across the elements a work item walks. The results are the same bytes at the same places.
//
// T-C replays that arithmetic against exact division: the magic quotient for every divisor a
// tensor dimension gives, the mulhi limb form against a 128-bit reference, and the carried
// walk against the shipped formula for the shapes the model uses, every lane and step,
// including destinations whose dim 0 is 1 (a wrap per step) and steps wider than a row.
// T-R feeds the dispatch's own route predicate the real shapes: Inkling's residual stack must
// stay on the generic kernel today (the flat path wants a contiguous destination, the rows
// rule wants one shape) - the documented gap, which a later rows-form change would flip.
// T-T reads the two sources: no kernel keeps the four-line split, and the dispatch sets the
// magic pairs and asks the route predicate.
//
// No GPU, no OpenCL runtime.
#include "ggml-opencl-cpy-coords.h"
#include "ggml-opencl-cpy-route.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int g_ok = 0;
static int g_bad = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_ok; } else { std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); ++g_bad; } } while (0)

//------------------------------------------------------------------------------
// T-C: the coordinate arithmetic
//------------------------------------------------------------------------------

static void t_divisors(void) {
    // the magic quotient against exact division, for the divisors a dimension can be
    std::vector<uint32_t> ds;
    for (uint32_t d = 1; d <= 4096; ++d) {
        ds.push_back(d);
    }
    for (uint32_t d : { 65521u, 100000u, 1000000u, 16777213u, 536870912u, 1073741824u, 2147483647u, 2147483646u }) {
        ds.push_back(d);
    }
    std::mt19937_64 rng(109109);
    for (uint32_t d : ds) {
        const ggml_cl_cpy_div dv = ggml_cl_cpy_div_for(d);
        std::vector<uint64_t> ns = { 0, 1, 2, (uint64_t) d - 1, (uint64_t) d, (uint64_t) d + 1,
            2 * (uint64_t) d - 1, 2 * (uint64_t) d, 2 * (uint64_t) d + 1,
            (uint64_t) 1 << 20, (uint64_t) 1 << 32, ((uint64_t) 1 << 32) + (uint64_t) d,
            (((uint64_t) 1) << 63) - 1, (((uint64_t) 1) << 63) - 2 };
        for (int i = 0; i < 120; ++i) {
            ns.push_back(rng() >> (rng() % 64));
        }
        for (uint64_t n : ns) {
            CHECK(ggml_cl_cpy_div_apply(n, dv) == n / (uint64_t) d,
                  "divisor %u dividend %llu: %llu, exact %llu", d, (unsigned long long) n,
                  (unsigned long long) ggml_cl_cpy_div_apply(n, dv), (unsigned long long) (n / d));
            if (g_bad > 8) {
                return;   // one family of failures is enough to read
            }
        }
    }
}

static void t_mulhi(void) {
    // the limb form of mul_hi(ulong, ulong) against a 128-bit product
    std::mt19937_64 rng(4711);
    for (int i = 0; i < 200000; ++i) {
        uint64_t n = rng(), m = rng();
        if (i % 5 == 0) { n >>= rng() % 64; }
        if (i % 7 == 0) { m >>= rng() % 64; }
        const uint64_t hi = (uint64_t) (__extension__ (((unsigned __int128) n * m) >> 64));
        CHECK(ggml_cl_cpy_mulhi(n, m) == hi, "mulhi %llu * %llu: %llu, exact %llu",
              (unsigned long long) n, (unsigned long long) m,
              (unsigned long long) ggml_cl_cpy_mulhi(n, m), (unsigned long long) hi);
        if (g_bad > 8) {
            return;
        }
    }
}

struct t_shape {
    const char * name;
    int      ne[3];      // the destination's dims 0..2
    uint64_t nb[4];      // the destination's strides
    int      rows;       // ne1*ne2*ne3 of the source's row grid
};

static void t_walk(void) {
    // the carried walk against the shipped per-element formula, over the shapes the model
    // writes and the awkward ones: dim 0 of 1, a destination dim 0 below a local size, steps
    // wider than the row, strides that are not multiples of a float
    const int n_embd[] = { 768, 1024, 4096 };
    std::vector<t_shape> shapes;
    for (int e : n_embd) {
        // Inkling's residual stack: a [n_embd, 4] source into a strided [n_embd, 1, 4] view
        shapes.push_back({ "inkling-residual", { e, 1, 4 },
            { 4, 4 * (uint64_t) e, 4 * (uint64_t) e * 16, 4 * (uint64_t) e * 64 }, 4 });
    }
    shapes.push_back({ "strided-rows", { 128, 4, 8 }, { 4, 512, 2048, 16384 }, 32 });
    shapes.push_back({ "dim0-below-lsz", { 8, 3, 5 }, { 4, 32, 96, 96 }, 15 });
    shapes.push_back({ "dim0-one", { 1, 7, 3 }, { 7, 7, 7, 7 }, 21 });
    shapes.push_back({ "odd-strides", { 5, 9, 2 }, { 16, 5 * 16 + 4, 9 * (5 * 16 + 4) + 8, 96 }, 18 });
    shapes.push_back({ "broadcast-dim1", { 64, 4, 1 }, { 4, 0, 4 * 64, 4 * 64 }, 4 });

    for (const t_shape & s : shapes) {
        const ggml_cl_cpy_div dv[3] = { ggml_cl_cpy_div_for((uint32_t) s.ne[0]),
                                        ggml_cl_cpy_div_for((uint32_t) s.ne[1]),
                                        ggml_cl_cpy_div_for((uint32_t) s.ne[2]) };
        const uint64_t nrows = (uint64_t) s.ne[1] * s.ne[2] * s.rows;
        const uint64_t nbits = nrows * (uint64_t) s.ne[0];
        for (int step : { 1, 2, 7, 8, 32, 64, 128, 256 }) {
            for (int lane : { 0, 19, 63, 94 }) {
                // a work item starts at any row's base plus its lane and walks `step` on
                for (uint64_t base = 0; base < nbits; base += (uint64_t) (s.ne[0] * (s.ne[1] + 3))) {
                    const uint64_t n0 = base + (uint64_t) lane;
                    if (n0 >= nbits) {
                        break;
                    }
                    ggml_cl_cpy_coords c = ggml_cl_cpy_coords_seed(n0, s.ne, dv, s.nb);
                    for (uint64_t n = n0; n < nbits; n += (uint64_t) step) {
                        const ggml_cl_cpy_coords e = ggml_cl_cpy_coords_exact(n, s.ne, s.nb);
                        CHECK(c.off == e.off && c.i0 == e.i0 && c.i1 == e.i1 && c.i2 == e.i2 && c.i3 == e.i3,
                              "%s ne=[%d,%d,%d] step %d lane %d ordinal %llu: off %llu (i %u %u %u %u), exact %llu (i %u %u %u %u)",
                              s.name, s.ne[0], s.ne[1], s.ne[2], step, lane, (unsigned long long) n,
                              (unsigned long long) c.off, c.i0, c.i1, c.i2, c.i3,
                              (unsigned long long) e.off, e.i0, e.i1, e.i2, e.i3);
                        if (g_bad > 8) {
                            return;
                        }
                        ggml_cl_cpy_coords_advance(&c, (uint32_t) step, s.ne, s.nb);
                    }
                }
            }
        }
    }
}

//------------------------------------------------------------------------------
// T-R: the dispatch's route predicate
//------------------------------------------------------------------------------

struct t_tensor {
    int64_t ne[4];
    size_t  nb[4];
};

// one route case: the four ne/nb arrays the predicate reads stay alive in the case
struct t_route_case {
    int64_t ne0[4], ne1[4];
    size_t  nb0[4], nb1[4];
    struct ggml_cl_cpy_route_args a;
    t_route_case(int ts0, int ts1, const t_tensor & s, const t_tensor & d,
            int flat_on = 1, int t01_on = 0) {
        for (int i = 0; i < 4; ++i) {
            ne0[i] = s.ne[i];
            ne1[i] = d.ne[i];
            nb0[i] = s.nb[i];
            nb1[i] = d.nb[i];
        }
        a.ts0 = ts0;
        a.ts1 = ts1;
        a.ne0 = ne0;
        a.nb0 = nb0;
        a.nelem0 = (uint64_t) s.ne[0] * s.ne[1] * s.ne[2] * s.ne[3];
        a.ne1 = ne1;
        a.nb1 = nb1;
        a.nelem1 = (uint64_t) d.ne[0] * d.ne[1] * d.ne[2] * d.ne[3];
        a.flat_on = flat_on;
        a.t01_on  = t01_on;
        a.has_flat = 1;
        a.has_rows = 1;
        a.has_pack = 1;
        a.has_t01  = 1;
    }
    enum ggml_cl_cpy_route_kind route() const {
        return ggml_cl_cpy_route(&a);
    }
};

static const char * t_route_name(enum ggml_cl_cpy_route_kind r) {
    switch (r) {
        case GGML_CL_CPY_ROUTE_FLAT:    return "flat";
        case GGML_CL_CPY_ROUTE_ROWS:    return "rows";
        case GGML_CL_CPY_ROUTE_T01:     return "t01";
        case GGML_CL_CPY_ROUTE_PACK:    return "pack";
        case GGML_CL_CPY_ROUTE_GENERIC: return "generic";
    }
    return "?";
}

static void t_route(void) {
    // the flat path: contiguous both sides, equal element counts
    {
        const t_tensor s = { { 4096, 4, 1, 1 }, { 4, 16384, 65536, 65536 } };
        const t_tensor d = { { 4096, 4, 1, 1 }, { 4, 16384, 65536, 65536 } };
        const t_route_case c(0, 0, s, d);
        CHECK(c.route() == GGML_CL_CPY_ROUTE_FLAT, "contiguous copy takes %s, expected flat", t_route_name(c.route()));
        const t_route_case off(0, 0, s, d, 0);
        CHECK(off.route() == GGML_CL_CPY_ROUTE_GENERIC,
              "GGML_OPENCL_CPY_FLAT=0 takes %s, expected generic", t_route_name(off.route()));
    }
    // ggml_is_contiguous exempts an unused dimension: a destination whose dims 1..3 are 1 keeps
    // padded strides there and still counts contiguous, so the copy takes the flat kernel
    {
        const t_tensor s = { { 4096, 1, 1, 1 }, { 4, 16384, 16384, 16384 } };
        const t_tensor d = { { 4096, 1, 1, 1 }, { 4, 65536, 65536, 65536 } };
        const t_route_case c(0, 0, s, d);
        CHECK(c.route() == GGML_CL_CPY_ROUTE_FLAT, "padded single-row copy takes %s, expected flat",
              t_route_name(c.route()));
    }
    // the rows path: one shape, rows contiguous on both sides, rows over 256 long
    {
        const t_tensor s = { { 4096, 8, 2, 1 }, { 4, 16384, 131072, 262144 } };
        const t_tensor d = { { 4096, 8, 2, 1 }, { 4, 16384, 200000, 400000 } };
        const t_route_case c(0, 0, s, d);
        CHECK(c.route() == GGML_CL_CPY_ROUTE_ROWS, "strided-row copy takes %s, expected rows", t_route_name(c.route()));
    }
    // the transpose path: an eligible (0,1) swap, only with its knob on
    {
        const t_tensor s = { { 128, 512, 1, 1 }, { 2048, 4, 262144, 262144 } };
        const t_tensor d = { { 128, 512, 1, 1 }, { 4, 512, 262144, 262144 } };
        const t_route_case off(0, 0, s, d, 1, 0);
        const t_route_case on(0, 0, s, d, 1, 1);
        CHECK(on.route() == GGML_CL_CPY_ROUTE_T01,
              "(0,1)-swap copy with the transpose knob on takes %s, expected t01", t_route_name(on.route()));
        CHECK(off.route() == GGML_CL_CPY_ROUTE_GENERIC,
              "(0,1)-swap copy with the transpose knob off takes %s, expected generic", t_route_name(off.route()));
    }
    // the pack path: f32 -> f32 with a row shorter than 32 elements, a strided destination
    {
        const t_tensor s = { { 16, 4, 1, 1 }, { 4, 64, 256, 256 } };
        const t_tensor d = { { 16, 4, 1, 1 }, { 4, 256, 1024, 1024 } };
        const t_route_case c(0, 0, s, d);
        CHECK(c.route() == GGML_CL_CPY_ROUTE_PACK, "short-row copy takes %s, expected pack", t_route_name(c.route()));
    }
    // the generic path: the two shapes differ, so the flat and the rows rules refuse it and
    // the destination is a strided view. Inkling's residual stack: the source is [n_embd, 4]
    // and the destination a [n_embd, 1, 4] view of a larger buffer. Documented gap: today this
    // runs the generic kernel; a rows-form change would take it.
    for (int e : { 768, 1024, 4096 }) {
        const t_tensor s = { { e, 4, 1, 1 }, { 4, 4 * (size_t) e, 16 * (size_t) e, 16 * (size_t) e } };
        const t_tensor d = { { e, 1, 4, 1 }, { 4, 16 * (size_t) e, 16 * (size_t) e, 64 * (size_t) e } };
        const t_route_case c(0, 0, s, d);
        CHECK(c.route() == GGML_CL_CPY_ROUTE_GENERIC, "residual stack n_embd %d takes %s, expected generic",
              e, t_route_name(c.route()));
    }
    // a type pair the optional kernels do not cover runs the generic one
    {
        const t_tensor s = { { 4096, 4, 1, 1 }, { 4, 16384, 65536, 65536 } };
        const t_tensor d = { { 4096, 1, 4, 1 }, { 4, 16384, 16384, 65536 } };
        const t_route_case c(0, 1 /* f16 */, s, d);
        CHECK(c.route() == GGML_CL_CPY_ROUTE_GENERIC, "f32 -> f16 padded copy takes %s, expected generic",
              t_route_name(c.route()));
    }
    // the kernels a device did not build are not routes
    {
        const t_tensor s = { { 4096, 4, 1, 1 }, { 4, 16384, 65536, 65536 } };
        const t_tensor d = { { 4096, 4, 1, 1 }, { 4, 16384, 65536, 65536 } };
        t_route_case c(0, 0, s, d);
        c.a.has_flat = 0;
        CHECK(c.route() == GGML_CL_CPY_ROUTE_ROWS,
              "a build without the flat kernel keeps the row-mapped path: %s, expected rows", t_route_name(c.route()));
    }
}

//------------------------------------------------------------------------------
// T-T: the sources' text
//------------------------------------------------------------------------------

static std::string t_slurp(const char * path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// a kernel's text, from 'kernel void <name>(' to the line holding its closing brace alone
static std::string t_kernel(const std::string & text, const char * name) {
    const std::string head = std::string("kernel void ") + name + "(";
    const size_t p = text.find(head);
    if (p == std::string::npos) {
        return std::string();
    }
    const size_t end = text.find("\n}\n", p);
    return text.substr(p, end == std::string::npos ? std::string::npos : end - p);
}

static void t_text(void) {
    const std::string cl = t_slurp(CPY_ROUTE_CL_PATH);
    CHECK(!cl.empty(), "cannot read the copy kernels' source");
    const char * names[] = {
        "kernel_cpy_f16_f16", "kernel_cpy_f16_f32", "kernel_cpy_f32_f16", "kernel_cpy_f32_f32",
        "kernel_cpy_i32_i32", "kernel_cpy_f32_f32_pack", "kernel_cpy_i32_f32", "kernel_cpy_f32_i32",
    };
    for (const char * nm : names) {
        const std::string k = t_kernel(cl, nm);
        CHECK(!k.empty(), "%s: not in the copy kernels' source", nm);
        if (k.empty()) {
            continue;
        }
        CHECK(k.find("n % ne0") == std::string::npos && k.find("n / ne0") == std::string::npos,
              "%s: keeps the per-element ordinal split", nm);
        CHECK(k.find("cpy_dst_seed(") != std::string::npos, "%s: does not split the ordinal with cpy_dst_seed", nm);
        CHECK(k.find("cpy_dst_advance(") != std::string::npos, "%s: does not carry the coordinates with cpy_dst_advance", nm);
        CHECK(k.find("ulong m0, uint s0, ulong m1, uint s1, ulong m2, uint s2") != std::string::npos,
              "%s: takes no magic pairs for the destination's divisors", nm);
    }
    const std::string disp = t_slurp(CPY_ROUTE_OPENCL_SRC_PATH);
    CHECK(disp.find("ggml_cl_cpy_route(&rt)") != std::string::npos,
          "the copy dispatch does not ask the route predicate");
    CHECK(disp.find("route == GGML_CL_CPY_ROUTE_FLAT") != std::string::npos &&
          disp.find("route == GGML_CL_CPY_ROUTE_ROWS") != std::string::npos &&
          disp.find("route == GGML_CL_CPY_ROUTE_T01") != std::string::npos &&
          disp.find("route == GGML_CL_CPY_ROUTE_PACK") != std::string::npos,
          "the copy dispatch does not switch on the route predicate");
    int magic_sites = 0;
    for (size_t p = disp.find("ggml_cl_cpy_div_for("); p != std::string::npos;
         p = disp.find("ggml_cl_cpy_div_for(", p + 1)) {
        ++magic_sites;
    }
    CHECK(magic_sites >= 3, "the dispatch computes the magic pairs at %d sites, expected 3", magic_sites);
}

int main() {
    t_divisors();
    t_mulhi();
    t_walk();
    t_route();
    t_text();
    std::printf("test-opencl-cpy-route: %d ok, %d failed\n", g_ok, g_bad);
    return g_bad ? 1 : 0;
}
