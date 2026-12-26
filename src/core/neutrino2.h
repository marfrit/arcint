#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace lgc {

// Neutrino-2 (Fermion Research's compression of Inkling-2-Mini; GGUF
// architecture `inkling2_loop` with `inkling2_loop.fv51 = true`, TQ #460):
// the KV sizing of the loop core, the load contract and the thinking-budget
// map of the reference server. The dialect served is Inkling's own - the
// bundled chat_template.jinja writes the same <|message_*|> / <|content_*|>
// framing and the same call form as Inkling 2 Mini's template (the model
// card: base_model Inkling-2-Mini) - so the template probe (core/chat.cpp),
// the parser (core/toolcall.cpp) and the grammar (core/toolgrammar.h) are
// all reused as-is and nothing here touches the chat path.

// The KV (execution) layers a file with `block_count` physical blocks, a
// loop core [loop_start, loop_end) and `loop_passes` passes carries: the
// pin's own expansion (the inkling2_loop cache-slot arithmetic, contrib/
// llama.cpp patch 0137) - the prelude and the coda once, the core once per
// pass, one KV slot per execution layer. The bundled file: 24 blocks, core
// [6, 18), 3 passes -> 24 + 2 * 12 = 48. A pass count below 2 (a missing
// key, the engine's default) reads as 1 pass: no expansion. 0 when the file
// declares no blocks; that is an upstream refusal, never a size.
int neutrino2_kv_layers(int block_count, int loop_start, int loop_end, int loop_passes);

// The sliding-window / full-attention split of those execution layers.
// `swa_per_physical` is the file's attention.sliding_window_pattern, one
// flag per physical layer (true = sliding window), as the backend reads it
// (neutrino2_parse_swa_pattern); a core layer's flag counts once per pass.
// The bundled file: 20 of the 24 physical layers are local, the globals at
// 5, 11, 17, 23 with 11 and 17 inside the core -> 40 windowed + 8 full
// slots at 3 passes. Empty input: no split (0, 0).
struct Neutrino2AttentionSplit {
    int swa  = 0;
    int full = 0;
};
Neutrino2AttentionSplit neutrino2_attention_split(const std::vector<bool>& swa_per_physical,
                                                  int loop_start, int loop_end, int loop_passes);

// The file's attention.sliding_window_pattern as libllama's meta string
// renders a boolean array - "[true, true, ..., false]" - one flag per
// physical layer. Empty vector when the key is absent or holds no boolean
// token: an unread pattern is no split, and the load refuses on the layer
// counts alone (neutrino2_check_loaded), never on the split.
std::vector<bool> neutrino2_parse_swa_pattern(std::string_view meta_value);

// The rejection for a load whose built layers are not what the file's loop
// geometry implies: the physical blocks must be `block_count` and the KV
// (execution) layers what the expansion says - the same rule as
// nanbeige_check_loaded, because the same failure is the same thing here: a
// loop geometry that did not take effect would serve the unrolled model with
// the wrong KV, without saying so in any line. Empty text: nothing to refuse.
std::string neutrino2_check_loaded(int block_count, int loop_start, int loop_end, int loop_passes,
                                   int kv_layers_built, int physical_built);

// The KV cache bytes of a context: full-attention layers hold `n_ctx` cells,
// sliding-window layers hold `swa_cells` (the window plus the ubatch under
// --llama-swa-window - the model's default for inkling2_loop, or the
// library's full-size cache at n_ctx without it), each cell n_head_kv *
// head_dim elements for K and for V each, at k_bytes / v_bytes per element.
// The 131,072-token claim on a 24 GB card (docs/neutrino2-fv51-spec.md; the
// model card's --ctx 131k): 8 full layers at f16 are 4.0 GiB, the 40
// windowed layers about 0.24 GiB at window 1024 plus a 512-token ubatch,
// against ~4.86 GB of weights - it fits; the full-size SWA cache alone
// would be about 21.5 GiB and would not.
long long neutrino2_kv_bytes(int full_layers, int swa_layers, long long n_ctx, long long swa_cells,
                             int n_head_kv, int head_dim, int k_bytes, int v_bytes);

// The thinking budget (in tokens; 0: the switch is off) the reference
// server scales by effort (Neutrino-2's model card: "thinking budget of up
// to 4,096 at medium, 2,048 at low, 12,288 at high, 0 at none, scaled by
// effort"; `paper`, the card shipped with the weights). The template's
// seven effort names fold onto the card's four tiers: none/off -> 0,
// minimal/low -> 2048, medium -> 4096, high/xhigh/max -> 12288. A numeric
// effort - the template takes 0.0-0.99 as a number - folds by value: 0 -> 0,
// at most 0.2 -> 2048, under 0.8 -> 4096, 0.8 and above -> 12288. No effort
// stated at all is the default tier, 4096 (the template's own default 0.45
// is medium). An unknown name also takes the default: the strict-effort
// check (check_strict_reasoning_effort) refuses with a 400 before rendering,
// so the map never sees one. Names are matched as the template matches
// them: trimmed, lower-cased.
int neutrino2_thinking_budget(bool effort_present, std::string_view effort_level);

// The budget a Neutrino-2 request runs with, the sources in their order:
// the request's own think_budget override (set, 0 included, wins), the
// unit's --think-budget (the sampler defaults, set wins), the effort-scaled
// map, and off when nothing is stated. `req_budget_set` / `req_budget` are
// the request's chat_template_kwargs.think_budget, `unit_budget` the
// sampler defaults', `effort_present` / `effort_level` the effective
// effort (effective_reasoning_effort; a numeric effort arrives as its text).
int neutrino2_request_thinking_budget(bool req_budget_set, int req_budget, int unit_budget,
                                      bool effort_present, std::string_view effort_level);

// The default thinking budget: the card's medium tier. The unit's default
// when neither the request nor the unit named a budget and no effort says
// otherwise; /props reports it as thinking_budget_default.
constexpr int kNeutrino2ThinkBudgetDefault = 4096;

}  // namespace lgc