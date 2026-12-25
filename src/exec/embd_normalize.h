#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

// The norm an embedding vector carries out of the backend (--embd-normalize,
// a request's own `embd_normalize` override).
//
// Ported from llama.cpp's `common_embd_normalize` (common/common.cpp:1943 at
// the pin), the function its server calls on a pooled vector before it answers
// (tools/server/server-context.cpp, send_embedding): same case numbering, same
// expressions and therefore the same precisions -- the products and the p-norm
// terms are computed in float exactly as upstream computes them, and only the
// accumulation is the double upstream accumulates into. A vector arcint serves
// and the same vector llama.cpp server serves are then bit-comparable, not
// merely close. One difference: this takes and returns a std::vector instead of
// a raw in/out pair, because both arcint backends already hold one.
//
// A header, not a .cpp in one of the backends: the llama backend and the stub
// have to apply the SAME norm, or the device-free shape suites would test a
// different normaliser than the served one.
namespace lgc {

// -1 none, 0 max absolute (scaled to an int16 range), 1 taxicab, 2 euclidean,
// N > 2 the p-norm. A vector whose norm is 0 comes out all-zero rather than
// NaN: upstream divides by the norm only when it is positive, and this keeps
// that rule.
inline std::vector<float> embd_normalize(const std::vector<float>& in, int norm) {
    double sum = 0.0;

    switch (norm) {
        case -1:  // no normalisation
            sum = 1.0;
            break;
        case 0:   // max absolute
            for (float v : in) {
                if (sum < std::abs(v)) sum = std::abs(v);
            }
            sum /= 32760.0;   // make an int16 range
            break;
        case 2:   // euclidean
            for (float v : in) sum += v * v;
            sum = std::sqrt(sum);
            break;
        default:  // p-norm (euclidean is p-norm p=2; 1 is taxicab)
            for (float v : in) sum += std::pow(std::abs(v), norm);
            sum = std::pow(sum, 1.0 / norm);
            break;
    }

    const float scale = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;

    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] * scale;
    return out;
}

}  // namespace lgc
