// The device-side mask reduction (ARCINT_MASK_DEV, llama.cpp 0612): the masked argmax of one logits row.
//
// The card folds a row's first index of the largest unmasked logit with the serial loop's comparison
// (the strict > keeps the first index of equal values: the rule kernel_argmax_first_f32 keeps),
// skipping every index whose bit in the vocabulary's 1-bit mask is set (word i >> 5, bit i & 31).
// -1 when every index is masked, or when the mask words are too few for the vocabulary: the caller
// reads the row (the sampler's own all-masked fallback). Pure, so the cell asks the rule on synthetic
// rows (tests/test_mask_dev.cpp), as verify_walk.h and dflash_walk.h are.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace lgc {

// the masked first-index argmax; -1 when every index in [0, vocab) is masked, or when bits is too
// short for the vocabulary (a refusal, the caller reads the row)
inline int masked_argmax(const float* row, size_t vocab, const uint32_t* bits, size_t n_words) {
    if (row == nullptr || bits == nullptr || vocab == 0 || n_words < (vocab + 31) / 32) return -1;
    int   best = -1;
    float top  = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocab; ++i) {
        if ((bits[i >> 5] >> (i & 31)) & 1u) continue;
        const float v = row[i];
        if (v > top) {
            top  = v;
            best = static_cast<int>(i);
        }
    }
    return best;
}

// the vocabulary's mask bits from a list of masked ids: word i >> 5, bit i & 31; ids outside
// [0, vocab) are dropped (a token of another vocabulary is not this row's)
inline std::vector<uint32_t> mask_bits_for_ids(const std::vector<int>& ids, size_t vocab) {
    std::vector<uint32_t> bits((vocab + 31) / 32, 0u);
    for (int id : ids)
        if (id >= 0 && static_cast<size_t>(id) < vocab) bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    return bits;
}

}  // namespace lgc
