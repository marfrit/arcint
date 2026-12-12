// ggml-opencl-gdn-shape.h - 0228: the shape check of gated_delta_net_intel.cl, a pure function (CPU-testable).
// A shape is (r_tg, r_pp, nsg, tc): rows per sub-group for one token and for a prompt, sub-groups per prompt
// work-group, tokens per staged chunk. The prompt kernel stages two chunks in local float buf[2][CH_FLOATS],
// CH_FLOATS = tc * (2 * S_V + nsg * r_pp + 2) with S_V = 128, and reads both with 16-byte sub-group block reads:
// buf[1] starts 4 * CH_FLOATS bytes in, so CH_FLOATS % 4 == 0 is required (else buf[1] is 8 bytes off 16).
#pragma once

#include <cstddef>
#include <cstdint>

static inline bool ggml_cl_gdn_intel_shape_ok(int r_tg, int r_pp, int nsg, int tc, int sg, size_t max_wg_size,
                                              uint64_t local_mem) {
    const auto fits = [&](int r) { return r > 0 && 128 % r == 0 && r <= sg; };
    if (!(fits(r_tg) && fits(r_pp) && nsg > 0 && tc > 0 && 128 % (r_pp * nsg) == 0)) return false;
    if ((size_t)nsg * sg > max_wg_size) return false;
    const uint64_t ch_floats = (uint64_t)tc * (2 * 128 + (uint64_t)nsg * r_pp + 2);
    if ((uint64_t)2 * ch_floats * sizeof(float) > local_mem) return false;
#ifndef GGML_CL_GDN_SHAPE_RED_NO_ALIGN
    if (ch_floats % 4 != 0) return false;   // buf[1] on a 16-byte boundary
#endif
    return true;
}
