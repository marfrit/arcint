// The drafter's mask token id (exec/llama_dflash.cpp, --llama-dflash-gguf).
// Pure: no model, so the resolution is testable on its own
// (tests/test_dflash_mask.cpp), as the lattice walk is on synthetic lattices.
//
// A served drafter carries the target's vocabulary, and a drafter-only GGUF
// carries none: it declares tokenizer.ggml.model = "no_vocab" with its size in
// dflash.vocab_size, and libllama's no_vocab path returns before it reads
// tokenizer.ggml.mask_token_id (llama-vocab.cpp:2293-2316), so the vocabulary
// resolves no mask token there. The mask is the draft's own declaration and
// only its id is used - the draft's rows are filled with it and the target
// verifies them - so the id the file does carry is taken, as long as it lies
// inside the drafter's vocabulary, which the loader has already made the
// target's.
#pragma once

#include <cstdlib>

namespace lgc {

// No such id (LLAMA_TOKEN_NULL).
constexpr int kDflashNoToken = -1;

// `from_vocab`: the vocabulary's mask id, kDflashNoToken when it has none.
// `declared`: the file's tokenizer.ggml.mask_token_id as text, nullptr when
// the key is absent. `n_vocab`: the drafter's vocabulary size.
inline int dflash_mask_token(int from_vocab, const char* declared, int n_vocab) {
    if (from_vocab != kDflashNoToken) return from_vocab;
    if (declared == nullptr) return kDflashNoToken;
    const int id = std::atoi(declared);
    if (id < 0 || id >= n_vocab) return kDflashNoToken;
    return id;
}

}  // namespace lgc