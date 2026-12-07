// bias_factor_math.h — the arithmetic of the table-free relative bias.
//
// A layer's bias at (row, head, bin) is a rank-16 product of two factors: the weight
// B[i, bin] read from the file and the graph tensor R[i, head, row], both f32. This
// header holds the exact double sum, the four candidates against it (f16 factors,
// main-plus-residual, bf16, drop-15), the f64 control that must reproduce the exact
// value, the per-layer statistic in nats, and the verdict on the f16 factors.
//
// Header-only, C++17; the standard library and ggml.h for the f16 conversion only.
// No llama call here: the model run and the self-test call the same functions.

#ifndef BFS_MATH_H
#define BFS_MATH_H

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

constexpr int    bfs_rank     = 16;      // the factors' rank
constexpr int    bfs_per_dec  = 64;      // histogram bins a decade
constexpr int    bfs_hist_len = 960;     // 64 bins a decade over [1e-12, 1e3)
constexpr double bfs_hist_lo  = 1e-12;   // the histogram's first edge
constexpr double bfs_factor_hi = 65504.0; // the f16 maximum: the factor bound of the STOP rule
constexpr double bfs_limit_rms  = 1.0e-3; // the operator's thresholds on one bias' error
constexpr double bfs_limit_p999 = 4.0e-3;
constexpr double bfs_limit_max  = 1.6e-2;
constexpr int    bfs_last_pos   = 262143; // the last position of the unit's 262,144-token context

// The candidates compared against the exact double sum; these index the statistic's arrays.
enum bfs_cand {
    bfs_cand_f64 = 0,  // the control: the same double sum by the candidate path
    bfs_cand_f16,      // both factors rounded to f16 once, the sum in float
    bfs_cand_res,      // each factor as its f16 main value plus its f16 residual
    bfs_cand_bf16,     // mutant: as f16, the rounding to the top 16 bits of the float
    bfs_cand_drop15,   // mutant: as f16, the terms i = 0..14 only
    bfs_cand_n
};

// round to f16: clamp to the f16 range, one rounding, back to float.
// Red 1 replaces the whole body with the argument: no rounding, no clamp.
inline float bfs_round_f16(float x) {
#if defined(BFS_RED) && BFS_RED == 1
    return x;
#endif
    if (x > 65504.0f) {
        x = 65504.0f;
    } else if (x < -65504.0f) {
        x = -65504.0f;
    }
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

// mutant rounding: round-to-nearest-even to the top 16 bits of the float's bits, after
// the same clamp. The bits of a negative float keep the sign apart from exponent and
// mantissa, so the constant is added to the magnitude bits only.
inline float bfs_round_bf16(float x) {
    if (x > 65504.0f) {
        x = 65504.0f;
    } else if (x < -65504.0f) {
        x = -65504.0f;
    }
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// tau(p) = 1 + alpha * log(max(1, (p + 1) / floor)), in double.
inline double bfs_tau_of(int64_t p, double alpha, double floor_len) {
    const double ratio = (double) (p + 1) / floor_len;
    return 1.0 + alpha * std::log(std::max(1.0, ratio));
}

// the row's scale: 1 on a sliding-window layer, and on a full-attention layer
// tau(last position) / tau(row), the graph's tau already inside Rcur multiplied out.
// Red 3 returns 1 for every layer.
inline double bfs_tau_scale(bool is_glb, int q, double alpha, double floor_len) {
#if defined(BFS_RED) && BFS_RED == 3
    return 1.0;
#endif
    if (!is_glb) {
        return 1.0;
    }
    return bfs_tau_of(bfs_last_pos, alpha, floor_len) / bfs_tau_of(q, alpha, floor_len);
}

// one layer's statistic: the layer's slot and physical layer, its shape and kind, the
// largest row scale, and per candidate the largest and the summed-square scaled delta;
// the f16 candidate additionally carries the histogram the 99.9 % point comes from.
struct bfs_layer {
    int    il      = 0;      // the cache slot the graph names Rcur-<il>
    int    p       = 0;      // the physical layer the bias is read from
    bool   is_glb  = false;
    int    n_head  = 0;
    int    extent  = 0;
    int    rows    = 0;
    double scale   = 0.0;    // the largest row scale: row 0
    double maxR    = 0.0;    // the largest scaled |R|
    double maxB    = 0.0;    // the largest |B|
    double maxA    = 0.0;    // the largest scaled sum of |R_i * B_i|
    double n_elems = 0.0;    // rows * n_head * extent
    double max[bfs_cand_n] = {};
    double sq[bfs_cand_n]  = {};
    double p999  = 0.0;      // the f16 candidate's 99.9 % point, a bin's upper edge
    double hist[bfs_hist_len] = {};
};

inline double bfs_rms(const bfs_layer & L, int k) {
    return std::sqrt(L.sq[k] / L.n_elems);
}

// is the layer over a threshold for this candidate? rms or max, and for the f16
// candidate the 99.9 % point as well. Red 2 makes this answer false everywhere; the
// STOP rule does not go through here.
inline bool bfs_over(const bfs_layer & L, int k) {
#if defined(BFS_RED) && BFS_RED == 2
    return false;
#endif
    if (bfs_rms(L, k) > bfs_limit_rms) {
        return true;
    }
    if (L.max[k] > bfs_limit_max) {
        return true;
    }
    if (k == bfs_cand_f16 && L.p999 > bfs_limit_p999) {
        return true;
    }
    return false;
}

// the f64 candidate: the same double products and sum by its own path, ascending i.
// Against the exact value it must give a delta of exactly 0.
inline double bfs_sum_f64(const float * r, const float * b) {
    double acc = 0.0;
    for (int i = 0; i < bfs_rank; ++i) {
        acc += (double) r[i] * (double) b[i];
    }
    return acc;
}

// one layer's statistic over its rows. The rounded copies of R and B are made once a
// layer. The rows are cut into `threads` contiguous ranges, one thread each with its own
// accumulators; they are merged in range order (largest of a maximum, sums added).
inline bfs_layer bfs_layer_stat(int il, int p, const float * R, const float * B,
                                int n_head, int extent, int rows, bool is_glb,
                                double alpha, double floor_len, int threads) {
    bfs_layer L;
    L.il      = il;
    L.p       = p;
    L.is_glb  = is_glb;
    L.n_head  = n_head;
    L.extent  = extent;
    L.rows    = rows;
    L.n_elems = (double) rows * n_head * extent;
    L.scale   = bfs_tau_scale(is_glb, 0, alpha, floor_len);

    // the rounded factor copies: f16 main (shared by the f16 candidate and the main term
    // of the residual candidate), the residual, and the mutant's top-16-bit rounding.
    const int64_t n_r = (int64_t) bfs_rank * n_head * rows;
    std::vector<float> rf(n_r), rh(n_r), rl(n_r), rb(n_r);
    for (int64_t j = 0; j < n_r; ++j) {
        const float x = R[j];
        const float h = bfs_round_f16(x);
        rf[j] = h;
        rh[j] = h;
        rl[j] = bfs_round_f16(x - h);
        rb[j] = bfs_round_bf16(x);
    }
    const int64_t n_b = (int64_t) bfs_rank * extent;
    std::vector<float> bf(n_b), bh(n_b), bl(n_b), bb(n_b);
    for (int64_t j = 0; j < n_b; ++j) {
        const float x = B[j];
        const float h = bfs_round_f16(x);
        bf[j] = h;
        bh[j] = h;
        bl[j] = bfs_round_f16(x - h);
        bb[j] = bfs_round_bf16(x);
        L.maxB = std::max(L.maxB, (double) std::fabs(x));
    }

    struct part {
        double max[bfs_cand_n]  = {};
        double sq[bfs_cand_n]   = {};
        double hist[bfs_hist_len] = {};
        double maxR = 0.0;
        double maxA = 0.0;
    };

    int nt = threads < 1 ? 1 : threads;
    if (nt > rows) {
        nt = rows;
    }
    std::vector<part> parts((size_t) nt);
    std::vector<std::thread> pool;
    pool.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        const int q0 = (int) ((int64_t) t * rows / nt);
        const int q1 = (int) ((int64_t) (t + 1) * rows / nt);
        pool.emplace_back([&, t, q0, q1]() {
            part & P = parts[t];
            for (int q = q0; q < q1; ++q) {
                const double scale = bfs_tau_scale(is_glb, q, alpha, floor_len);
                for (int h = 0; h < n_head; ++h) {
                    const int64_t base = (int64_t) bfs_rank * ((int64_t) h + (int64_t) n_head * q);
                    for (int j = 0; j < bfs_rank; ++j) {
                        P.maxR = std::max(P.maxR, std::fabs((double) R[base + j]) * scale);
                    }
                    for (int d = 0; d < extent; ++d) {
                        const int64_t off = (int64_t) bfs_rank * d;
                        double exact = 0.0;
                        double abs_sum = 0.0;
                        for (int j = 0; j < bfs_rank; ++j) {
                            const double pr = (double) R[base + j];
                            const double pb = (double) B[off + j];
                            exact   += pr * pb;
                            abs_sum += std::fabs(pr * pb);
                        }
                        const double s64 = bfs_sum_f64(R + base, B + off);
                        float s16 = 0.0f;
                        float sbf = 0.0f;
                        float s1 = 0.0f;
                        float s2 = 0.0f;
                        float s3 = 0.0f;
                        float sd = 0.0f;
                        for (int j = 0; j < bfs_rank; ++j) {
                            s16 += rf[base + j] * bf[off + j];
                            sbf += rb[base + j] * bb[off + j];
                            s1  += rh[base + j] * bh[off + j];
                            s2  += rh[base + j] * bl[off + j];
                            s3  += rl[base + j] * bh[off + j];
                            if (j < bfs_rank - 1) {
                                sd += rf[base + j] * bf[off + j];
                            }
                        }
                        const float res = (s1 + s2) + s3;
                        const double delta[bfs_cand_n] = {
                            std::fabs(s64 - exact) * scale,
                            std::fabs((double) s16 - exact) * scale,
                            std::fabs((double) res - exact) * scale,
                            std::fabs((double) sbf - exact) * scale,
                            std::fabs((double) sd  - exact) * scale,
                        };
                        P.maxA = std::max(P.maxA, abs_sum * scale);
                        for (int k = 0; k < bfs_cand_n; ++k) {
                            P.max[k] = std::max(P.max[k], delta[k]);
                            P.sq[k] += delta[k] * delta[k];
                        }
                        // the f16 candidate's histogram: 64 bins a decade over [1e-12, 1e3),
                        // a delta of exactly 0 in the first bin.
                        int bin = 0;
                        if (delta[bfs_cand_f16] > 0.0) {
                            bin = (int) std::floor(bfs_per_dec * (std::log10(delta[bfs_cand_f16]) + 12.0));
                            bin = std::min(std::max(bin, 0), bfs_hist_len - 1);
                        }
                        P.hist[bin] += 1.0;
                    }
                }
            }
        });
    }
    for (auto & w : pool) {
        w.join();
    }
    for (int t = 0; t < nt; ++t) {
        for (int k = 0; k < bfs_cand_n; ++k) {
            L.max[k] = std::max(L.max[k], parts[t].max[k]);
            L.sq[k] += parts[t].sq[k];
        }
        for (int b = 0; b < bfs_hist_len; ++b) {
            L.hist[b] += parts[t].hist[b];
        }
        L.maxR = std::max(L.maxR, parts[t].maxR);
        L.maxA = std::max(L.maxA, parts[t].maxA);
    }

    // the 99.9 % point: the upper edge of the first bin whose cumulative count reaches
    // ceil(0.999 * N).
    const double target = std::ceil(0.999 * L.n_elems);
    double cum = 0.0;
    for (int b = 0; b < bfs_hist_len; ++b) {
        cum += L.hist[b];
        if (cum >= target) {
            L.p999 = std::pow(10.0, (double) (b + 1) / bfs_per_dec - 12.0);
            break;
        }
    }
    return L;
}

// the verdict on the f16 factors: the exit code (0 pass, 1 fail, 4 stop) and the line.
struct bfs_verdict_result {
    int         code = 0;
    std::string line;
};

inline bfs_verdict_result bfs_verdict(const std::vector<bfs_layer> & layers) {
    const int n = (int) layers.size();
    char buf[512];

    // 1. a scaled factor above the f16 maximum: the kernel cannot hold it at all.
    for (const auto & L : layers) {
        if (L.maxR > bfs_factor_hi || L.maxB > bfs_factor_hi) {
            std::snprintf(buf, sizeof(buf),
                    "[bfs] VERDICT f16: STOP (a factor above 65504: layer %d maxR %.6g maxB %.6g)",
                    L.il, L.maxR, L.maxB);
            return { 4, buf };
        }
    }

    // 2. the f16 candidate over a threshold on any layer: the first offender, and on it
    // the first offending metric in the order rms, 99.9 % point, max.
    int over = 0;
    int first = -1;
    for (int j = 0; j < n; ++j) {
        if (bfs_over(layers[j], bfs_cand_f16)) {
            ++over;
            if (first < 0) {
                first = j;
            }
        }
    }
    if (first >= 0) {
        const bfs_layer & L = layers[first];
        const char * metric = "rms";
        double value = bfs_rms(L, bfs_cand_f16);
        if (!(value > bfs_limit_rms)) {
            if (L.p999 > bfs_limit_p999) {
                metric = "p999";
                value  = L.p999;
            } else {
                metric = "max";
                value  = L.max[bfs_cand_f16];
            }
        }
        std::snprintf(buf, sizeof(buf),
                "[bfs] VERDICT f16: FAIL (%d of %d layers over; first: layer %d %s %.3e) -> PORT_BIAS_RES=1",
                over, n, L.il, metric, value);
        return { 1, buf };
    }

    // 3. every layer holds.
    std::snprintf(buf, sizeof(buf), "[bfs] VERDICT f16: PASS (%d layers) -> PORT_BIAS_RES=0", n);
    return { 0, buf };
}

#endif // BFS_MATH_H
