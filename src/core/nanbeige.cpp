#include "core/nanbeige.h"

namespace lgc {

int nanbeige_kv_layers(int block_count, int num_loops) {
    if (block_count < 1) {
        return 0;
    }
    return block_count * (num_loops < 1 ? 1 : num_loops);
}

std::string nanbeige_check_loaded(int block_count, int num_loops, int kv_layers_built, int physical_built) {
    if (block_count < 1) {
        return "nanbeige: the file declares no nanbeige.block_count; the looped trunk's geometry is unknown";
    }
    if (physical_built != block_count) {
        return "nanbeige: libllama built " + std::to_string(physical_built) + " physical blocks, the file declares " +
               std::to_string(block_count) + " (contrib/llama.cpp patch 0616: llama_model_n_layer_physical answers the blocks)";
    }
    const int kv_want = nanbeige_kv_layers(block_count, num_loops);
    if (kv_layers_built != kv_want) {
        const int passes = num_loops < 1 ? 1 : num_loops;
        return "nanbeige: libllama built " + std::to_string(kv_layers_built) + " KV layers, the file's " +
               std::to_string(block_count) + " blocks at " + std::to_string(passes) + " loops imply " +
               std::to_string(kv_want);
    }
    return {};
}

}  // namespace lgc