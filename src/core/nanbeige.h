#pragma once
#include <string>

namespace lgc {

// Nanbeige 4.3 3B ('nanbeige', the pin's looped trunk, contrib/llama.cpp 0616): block_count
// physical blocks run num_loops passes over one set of weights, each pass with its own KV slot,
// and output_norm at the end of every loop when skip_loop_final_norm is false or absent, once
// after the last loop when it is true (the pin's src/models/nanbeige.cpp, checked line against
// the model's modeling_nanbeige.py - `code`, the HF tree). The engine expands
// n_layer_all = block_count * num_loops before it allocates, so the KV cache carries one slot
// per execution layer: 44 for the shipped file's 22 blocks at 2 loops.
//
// The numbers below are pure, so the load check, the log line, /props and the tests all say the
// same arithmetic (the shape core/dory.h's kv_layers has for Dory).

// The KV layers a file with `block_count` physical blocks and `num_loops` passes carries: one
// slot per execution layer, block_count * num_loops. A pass count below 1 - an absent key, the
// engine's own default - reads as one pass: the unlooped file. 0 when the file declares no
// blocks, which is a refusal upstream, never a size.
int nanbeige_kv_layers(int block_count, int num_loops);

// The refusal for a load whose built layers are not the ones the file's loop count implies: the
// physical blocks must be block_count and the KV (execution) layers block_count * num_loops -
// the same rule as dory_check_kv, because the same failure is the same here: a loop count that
// did not take effect would serve the unlooped model at half the KV and wrong answers, with no
// line saying so. Empty text: nothing to refuse.
std::string nanbeige_check_loaded(int block_count, int num_loops, int kv_layers_built, int physical_built);

}  // namespace lgc