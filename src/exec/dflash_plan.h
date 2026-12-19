// Which of a prompt decode's rows the DFlash2 drafter injects
// (src/exec/llama_dflash.cpp, inject): a prefill announces the prompt rows the
// drafter takes (prefill_plan: its sliding window at the last draft, and the
// window before each context checkpoint the prefill saves), and a part whose
// rows all lie outside that plan injects none. The target extracts layer
// inputs for a whole decode, so the same answer decides whether a decode needs
// them extracted at all (decode_multi). A pure function, its cases in
// tests/test_dflash_plan.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace lgc {

// A lane's planned prompt rows, [from, to) ranges
using DflashKeep = std::vector<std::pair<size_t, size_t>>;

// The first row of a part at `pos` with `n` rows that the plan keeps, `n` when
// it keeps none of them. A part that asks for every token's logits (a verify)
// injects every row, as the reference injects every row; so does a part with
// no plan (a drafter that takes the whole prompt).
inline size_t dflash_first_row(const DflashKeep& keep, size_t pos, size_t n, bool all_logits) {
    if (all_logits || keep.empty()) return 0;
    size_t i0 = n;
    for (const auto& [a, b] : keep)
        if (b > pos && a < pos + n) i0 = std::min(i0, a > pos ? a - pos : size_t{0});
    return i0;
}

}  // namespace lgc