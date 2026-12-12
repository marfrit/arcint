// ggml-opencl-cpy-coords.h - the generic copy kernels' destination coordinates, division-free,
// as host arithmetic so a CPU test can replay it against exact division without a device.
//
// A generic cpy kernel writes element `n` of the source's flat order to the rank-4 coordinates
// the destination's dimensions give it: i0 = n % ne0, i1 = (n/ne0) % ne1, i2 = (n/ne0/ne1) % ne2,
// i3 = n/ne0/ne1/ne2. Xe has no 64-bit integer divider: each of those divides compiles to a
// reciprocal plus a correction sequence, so the per-element form put four of them in the loop.
// The kernels now split the ordinal once per work item and carry the coordinates across the
// elements they walk (kernels/cpy.cl: cpy_dst_seed / cpy_dst_advance, mirrored here).
//
// The split is spelled without a divider: the host turns each destination divisor into a
// (mul, sh) pair, and the kernel's quotient is `mul_hi(n, mul) >> sh`, or `n >> sh` when mul is
// 0, which is what a power of two uses (d == 1 included). For a divisor that is not a power of
// two, sh is floor(log2 d) and mul is ceil(2^(64+sh) / d): mul*d - 2^(64+sh) is below d, hence
// below 2^(sh+1), and `mul_hi(n, mul) >> sh` then equals floor(n/d) for every dividend below
// 2^63. A copy is far below that: its ordinals are bounded by a device buffer's element count.
//
// The carry keeps `off = i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3` for the current element and steps it
// with the ordinal: +step at dim 0, and on a wrap the column deltas `nb1 - ne0*nb0` (dim 0 back
// to 0, dim 1 up by one) and its two counterparts. Any step and any destination strides hold.
#ifndef GGML_OPENCL_CPY_COORDS_H
#define GGML_OPENCL_CPY_COORDS_H

#include <stdint.h>

struct ggml_cl_cpy_div {
    uint64_t mul;   // the magic multiplier; 0 selects the shift
    uint32_t sh;    // the shift, floor(log2 d) or log2 d of a power of two
};

struct ggml_cl_cpy_coords {
    uint32_t i0, i1, i2, i3;
    uint64_t off;   // i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3
};

// the high 64 bits of n*m from 32-bit limbs, what the kernel's mul_hi(ulong, ulong) returns
static inline uint64_t ggml_cl_cpy_mulhi(uint64_t n, uint64_t m) {
    const uint64_t a = n >> 32, b = n & 0xFFFFFFFFull;
    const uint64_t c = m >> 32, d = m & 0xFFFFFFFFull;
    const uint64_t ad = a * d, bc = b * c;
    const uint64_t lo = (ad & 0xFFFFFFFFull) + (bc & 0xFFFFFFFFull);   // < 2^33
    const uint64_t thi = (ad >> 32) + (bc >> 32) + (lo >> 32);         // floor((a*d + b*c) / 2^32)
    const uint64_t t32 = (lo & 0xFFFFFFFFull) << 32;                   // the mid word's 2^32 term
    const uint64_t p0  = b * d;
    return a * c + thi + ((t32 + p0) < t32 ? 1 : 0);
}

// the quotient the kernel spells: mulhi(n, mul) >> sh, a shift when mul is 0
static inline uint64_t ggml_cl_cpy_div_apply(uint64_t n, struct ggml_cl_cpy_div dv) {
    return dv.mul ? (ggml_cl_cpy_mulhi(n, dv.mul) >> dv.sh) : (n >> dv.sh);
}

// a divisor (>= 1) as (mul, sh): a power of two is a shift, anything else is the magic multiply
static inline struct ggml_cl_cpy_div ggml_cl_cpy_div_for(uint32_t d) {
    struct ggml_cl_cpy_div dv;
    dv.mul = 0;
    dv.sh  = 0;
    uint64_t p = 1;                                     // 2^sh
    while ((p << 1) <= (uint64_t) d) {
        p <<= 1;
        ++dv.sh;
    }
    if ((d & (d - 1)) == 0) {
        return dv;                                      // power of two, d == 1 included
    }
    // mul = ceil(2^(64+sh) / d), from 2^64 = q*d + r split into two 64-bit steps
    const uint64_t q0  = UINT64_MAX / d;               // floor((2^64 - 1)/d)
    const uint64_t r0  = UINT64_MAX % d;               // (2^64 - 1) mod d
    const uint64_t rr  = (r0 + 1) % d;                 // 2^64 mod d
    const uint64_t q   = q0 + (r0 + 1 == (uint64_t) d ? 1 : 0);   // floor(2^64/d)
    const uint64_t hp  = p * rr;                       // 2^sh * (2^64 mod d), below 2^61 for int dims
    dv.mul = p * q + hp / d + ((hp % d) != 0 ? 1 : 0);
    return dv;
}

// the coordinates of a flat ordinal and its destination byte offset
static inline struct ggml_cl_cpy_coords ggml_cl_cpy_coords_seed(uint64_t n,
        const int * ne, const struct ggml_cl_cpy_div * dv, const uint64_t * nb) {
    const uint64_t q1 = ggml_cl_cpy_div_apply(n, dv[0]);
    const uint64_t q2 = ggml_cl_cpy_div_apply(q1, dv[1]);
    const uint64_t q3 = ggml_cl_cpy_div_apply(q2, dv[2]);
    struct ggml_cl_cpy_coords c;
    c.i0 = (uint32_t) (n - q1 * (uint64_t) ne[0]);
    c.i1 = (uint32_t) (q1 - q2 * (uint64_t) ne[1]);
    c.i2 = (uint32_t) (q2 - q3 * (uint64_t) ne[2]);
    c.i3 = (uint32_t) q3;
    c.off = (uint64_t) c.i0 * nb[0] + (uint64_t) c.i1 * nb[1] +
            (uint64_t) c.i2 * nb[2] + (uint64_t) c.i3 * nb[3];
    return c;
}

// the kernel's carry: the next element this work item walks, `step` ordinals later
static inline void ggml_cl_cpy_coords_advance(struct ggml_cl_cpy_coords * c, uint32_t step,
        const int * ne, const uint64_t * nb) {
    c->i0 += step;
    c->off += (uint64_t) step * nb[0];
    while (c->i0 >= (uint32_t) ne[0]) {
        c->i0  -= (uint32_t) ne[0];
        c->off += nb[1] - (uint64_t) ne[0] * nb[0];
        c->i1  += 1;
    }
    while (c->i1 >= (uint32_t) ne[1]) {
        c->i1  -= (uint32_t) ne[1];
        c->off += nb[2] - (uint64_t) ne[1] * nb[1];
        c->i2  += 1;
    }
    while (c->i2 >= (uint32_t) ne[2]) {
        c->i2  -= (uint32_t) ne[2];
        c->off += nb[3] - (uint64_t) ne[2] * nb[2];
        c->i3  += 1;
    }
}

// the shipped form, for the test: exact division, the same offset expression
static inline struct ggml_cl_cpy_coords ggml_cl_cpy_coords_exact(uint64_t n,
        const int * ne, const uint64_t * nb) {
    struct ggml_cl_cpy_coords c;
    const uint64_t q1 = n / (uint64_t) ne[0];
    const uint64_t q2 = q1 / (uint64_t) ne[1];
    const uint64_t q3 = q2 / (uint64_t) ne[2];
    c.i0 = (uint32_t) (n - q1 * (uint64_t) ne[0]);
    c.i1 = (uint32_t) (q1 - q2 * (uint64_t) ne[1]);
    c.i2 = (uint32_t) (q2 - q3 * (uint64_t) ne[2]);
    c.i3 = (uint32_t) q3;
    c.off = (uint64_t) c.i0 * nb[0] + (uint64_t) c.i1 * nb[1] +
            (uint64_t) c.i2 * nb[2] + (uint64_t) c.i3 * nb[3];
    return c;
}

#endif // GGML_OPENCL_CPY_COORDS_H
