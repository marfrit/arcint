#include "core/neutrino2.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace lgc {
namespace {

// The effort names the map folds, trimmed and lower-cased as the template
// folds them (`reasoning_effort | trim | lower`). The off words match
// reasoning_effort_off_alias in core/chat.cpp - the same five, so an effort
// the template would suppress also maps the budget to 0.
std::string fold(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    std::string out(s.substr(b, e - b));
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool is_off_word(const std::string& w) {
    return w == "none" || w == "off" || w == "false" || w == "0" || w == "disabled";
}

}  // namespace

int neutrino2_kv_layers(int block_count, int loop_start, int loop_end, int loop_passes) {
    if (block_count < 1) return 0;
    const int passes = loop_passes < 2 ? 1 : loop_passes;   // a missing key is the engine's 1
    const int core   = std::max(0, std::min(loop_end, block_count) - std::max(0, loop_start));
    return block_count + (passes - 1) * core;
}

Neutrino2AttentionSplit neutrino2_attention_split(const std::vector<bool>& swa_per_physical,
                                                  int loop_start, int loop_end, int loop_passes) {
    Neutrino2AttentionSplit split;
    if (swa_per_physical.empty()) return split;
    const int passes = loop_passes < 2 ? 1 : loop_passes;
    const int start  = std::max(0, loop_start);
    const int end    = std::min(loop_end, static_cast<int>(swa_per_physical.size()));
    for (int i = 0; i < static_cast<int>(swa_per_physical.size()); ++i) {
        // A prelude or coda layer runs once; a core layer runs every pass.
        const int runs = (i >= start && i < end) ? passes : 1;
        if (swa_per_physical[i]) split.swa += runs;
        else split.full += runs;
    }
    return split;
}

std::vector<bool> neutrino2_parse_swa_pattern(std::string_view meta_value) {
    // libllama renders a boolean array as "[true, true, ..., false]"
    // (llama-impl.cpp, gguf_kv_to_str). Tokens only; anything else is no
    // pattern, and the load does not depend on one.
    std::vector<bool> out;
    size_t pos = meta_value.find('[');
    size_t end = meta_value.rfind(']');
    if (pos == std::string_view::npos || end == std::string_view::npos || end < pos) return out;
    std::string_view body = meta_value.substr(pos + 1, end - pos - 1);
    size_t cur = 0;
    while (cur <= body.size()) {
        const size_t comma = body.find(',', cur);
        std::string_view tok = body.substr(cur, comma == std::string_view::npos ? std::string_view::npos : comma - cur);
        const std::string w = fold(tok);
        if (w == "true") out.push_back(true);
        else if (w == "false") out.push_back(false);
        if (comma == std::string_view::npos) break;
        cur = comma + 1;
    }
    return out;
}

std::string neutrino2_check_loaded(int block_count, int loop_start, int loop_end, int loop_passes,
                                   int kv_layers_built, int physical_built) {
    if (block_count < 1)
        return "neutrino2: the file declares no inkling2_loop.block_count; the looped core's geometry is unknown";
    if (physical_built != block_count)
        return "neutrino2: libllama built " + std::to_string(physical_built) + " physical blocks, the file declares " +
               std::to_string(block_count) + " (contrib/llama.cpp patch 0137: llama_model_n_layer_physical answers the blocks)";
    const int kv_want = neutrino2_kv_layers(block_count, loop_start, loop_end, loop_passes);
    if (kv_layers_built != kv_want) {
        const int passes = loop_passes < 2 ? 1 : loop_passes;
        return "neutrino2: libllama built " + std::to_string(kv_layers_built) + " KV layers, the file's " +
               std::to_string(block_count) + " blocks with the core [" + std::to_string(loop_start) + ", " +
               std::to_string(loop_end) + ") at " + std::to_string(passes) + " passes imply " + std::to_string(kv_want);
    }
    return {};
}

long long neutrino2_kv_bytes(int full_layers, int swa_layers, long long n_ctx, long long swa_cells,
                             int n_head_kv, int head_dim, int k_bytes, int v_bytes) {
    const long long cell = static_cast<long long>(n_head_kv) * head_dim;
    const long long full = static_cast<long long>(full_layers) * n_ctx * cell * (k_bytes + v_bytes);
    const long long win  = static_cast<long long>(swa_layers) * swa_cells * cell * (k_bytes + v_bytes);
    return full + win;
}

int neutrino2_thinking_budget(bool effort_present, std::string_view effort_level) {
    if (!effort_present) return kNeutrino2ThinkBudgetDefault;   // the template's own default 0.45
    const std::string w = fold(effort_level);
    if (is_off_word(w)) return 0;
    if (w == "minimal" || w == "low") return 2048;
    if (w == "medium") return 4096;
    if (w == "high" || w == "xhigh" || w == "max") return 12288;
    // A numeric effort - the template takes 0.0-0.99 as a number - folds by
    // value. Not a number at all is the default tier: the strict-effort
    // check refuses an unknown name with a 400 before rendering.
    if (!w.empty() && w.find_first_not_of("0123456789.") == std::string::npos) {
        const double n = std::strtod(w.c_str(), nullptr);
        if (n <= 0.0) return 0;
        if (n <= 0.2) return 2048;
        if (n < 0.8) return 4096;
        return 12288;
    }
    return kNeutrino2ThinkBudgetDefault;
}

int neutrino2_request_thinking_budget(bool req_budget_set, int req_budget, int unit_budget,
                                      bool effort_present, std::string_view effort_level) {
    if (req_budget_set) return req_budget;    // the client's, 0 included
    if (unit_budget > 0) return unit_budget;  // the operator's --think-budget
    return neutrino2_thinking_budget(effort_present, effort_level);
}

}  // namespace lgc