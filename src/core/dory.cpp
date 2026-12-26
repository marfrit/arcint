#include "core/dory.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace lgc {

std::string dory_option_refusal(std::string_view arch, bool mtp, bool dflash, bool layer_split,
                                const DoryOptions& opt, bool projector) {
    if (!dory_arch(arch)) {
        if (opt.max_loops > 0)
            return "--llama-dory-max-loops is the per-request loop count of a 'dory' or 'dory2' model; this GGUF is a '" + std::string(arch) + "'";
        if (opt.loops > 0)
            return "--llama-dory-loops is the loop count of a 'dory' or 'dory2' model; this GGUF is a '" + std::string(arch) + "'";
        if (!opt.kv_mode.empty())
            return "--llama-dory-kv is the recurrent KV mode of a 'dory' or 'dory2' model; this GGUF is a '" + std::string(arch) + "'";
        return {};
    }
    const bool d2 = dory2_arch(arch);
    const std::string arch_nm = d2 ? "'dory2'" : "'dory'";
    if (opt.max_loops > 0) {
        if (opt.max_loops > kDoryMaxLoops)
            return "--llama-dory-max-loops " + std::to_string(opt.max_loops) + ": the port runs 1 to " + std::to_string(kDoryMaxLoops);
        if (!d2 && !opt.kv_mode.empty() && opt.kv_mode != "last_loop")
            return "--llama-dory-max-loops needs the last_loop recurrent KV: with per_loop a request at another count "
                   "would read cache layers that no earlier request wrote";
        if (projector)
            return "--llama-dory-max-loops: a " + arch_nm + " model has no projector; start without --mmproj and --tts";
        if (opt.loops > opt.max_loops)
            return "--llama-dory-max-loops " + std::to_string(opt.max_loops) + " is below --llama-dory-loops " +
                   std::to_string(opt.loops);
    }
    if (mtp)
        return "--llama-mtp: a " + arch_nm + " model has no MTP head; start without --llama-mtp (and its -vocab/-gguf/-policy flags)";
    if (dflash)
        return "--llama-dflash-gguf: there is no DFlash2 drafter for a " + arch_nm + " model; start without it";
    if (layer_split)
        return "--llama-layer-split: a " + arch_nm + " model counts physical blocks and executed layers apart, and a split of "
               "that has not been run; serve it on one card";
    return {};
}

std::string dory_resolve(const DoryGguf& g, const DoryOptions& opt, DoryServed& out) {
    const bool d2 = g.arch == "dory2";
    const std::string tag = d2 ? "dory2" : "dory";
    if (g.n_input <= 0 || g.n_recurrent <= 0 || g.n_output <= 0)
        return tag + ": the GGUF's input/recurrent/output layer counts are missing or zero";
    DoryServed s;
    s.arch = tag;
    if (opt.loops > 0) {
        s.loops        = opt.loops;
        s.loops_source = "flag";
    } else if (g.loops > 0) {
        s.loops        = g.loops;
        s.loops_source = "gguf";
    } else {
        return tag + ": the GGUF carries no " + tag + ".num_loops; pass --llama-dory-loops N (1 to 4)";
    }
    if (s.loops > kDoryMaxLoops)
        return tag + ": " + std::to_string(s.loops) + " loops; the port runs 1 to " + std::to_string(kDoryMaxLoops);
    if (!opt.kv_mode.empty()) {
        if (!dory_kv_mode_valid(opt.kv_mode)) return tag + ": --llama-dory-kv takes per_loop or last_loop";
        s.kv_mode   = opt.kv_mode;
        s.kv_source = "flag";
    } else if (!g.kv_mode.empty()) {
        if (!dory_kv_mode_valid(g.kv_mode))
            return tag + ": the GGUF's " + tag + ".recurrent_kv_cache_mode is '" + g.kv_mode + "', not per_loop or last_loop";
        s.kv_mode   = g.kv_mode;
        s.kv_source = "gguf";
    } else {
        s.kv_mode   = "per_loop";   // libllama's default for an absent key (patch 0108)
        s.kv_source = "default";
    }
    const char* allowed = d2 ? "M*-" : "S*-";
    if (static_cast<int>(g.pattern.size()) != g.n_input + g.n_recurrent + g.n_output ||
        g.pattern.find_first_not_of(allowed) != std::string::npos)
        return tag + ": " + tag + ".layer_pattern is missing or does not give one of " +
               (d2 ? "M (GDP), * (attention) or - (MLP)" : "S, * or -") + " for each of the " +
               std::to_string(g.n_input + g.n_recurrent + g.n_output) + " blocks";
    // dory1: S and * are both attention blocks (- is MLP); dory2: * is attention, M is GDP, - MLP
    auto attn_at = [&](int from, int n) {
        int a = 0;
        for (int i = from; i < from + n; ++i)
            a += (d2 ? g.pattern[static_cast<size_t>(i)] == '*' : g.pattern[static_cast<size_t>(i)] != '-');
        return a;
    };
    auto count_m = [&](int from, int n) {
        int a = 0;
        for (int i = from; i < from + n; ++i) a += g.pattern[static_cast<size_t>(i)] == 'M';
        return a;
    };
    s.kv_layers = attn_at(0, g.n_input) + attn_at(g.n_input, g.n_recurrent) * (s.kv_mode == "per_loop" ? s.loops : 1) +
                  attn_at(g.n_input + g.n_recurrent, g.n_output);
    if (d2) {
        // GDP state layers stay per-loop in both KV modes (23/34/45/56 at 1..4 loops)
        s.gdp_state_layers = count_m(0, g.n_input) + count_m(g.n_input, g.n_recurrent) * s.loops +
                             count_m(g.n_input + g.n_recurrent, g.n_output);
    }
    s.physical_layers = g.n_input + g.n_recurrent + g.n_output;
    // dory2's trained ceiling from loop_conditioning.max_loops; dory1's fixed 4
    const int ceiling = d2 ? std::min(kDoryMaxLoops, g.max_loops > 0 ? g.max_loops : kDoryMaxLoops) : kDoryMaxLoops;
    if (d2 && g.max_loops > 0 && s.loops > g.max_loops)
        return "dory2: " + std::to_string(s.loops) + " loops exceeds the file's loop_conditioning.max_loops " +
               std::to_string(g.max_loops);
    if (d2 && g.max_loops > kDoryMaxLoops)
        return "dory2: loop_conditioning.max_loops " + std::to_string(g.max_loops) + "; the port runs 1 to " +
               std::to_string(kDoryMaxLoops);
    s.max_loops = opt.max_loops;
    if (s.max_loops > 0) {
        if (!d2 && s.kv_mode != "last_loop")
            return "dory: --llama-dory-max-loops needs the last_loop recurrent KV; this model serves " + s.kv_mode;
        if (s.max_loops > ceiling)
            return tag + ": --llama-dory-max-loops " + std::to_string(s.max_loops) + "; the port runs 1 to " +
                   std::to_string(ceiling) + " here" +
                   (d2 && g.max_loops > 0 && s.max_loops > g.max_loops
                        ? " (the file's loop_conditioning.max_loops " + std::to_string(g.max_loops) + ")"
                        : std::string());
        if (s.max_loops < s.loops)
            return tag + ": --llama-dory-max-loops " + std::to_string(s.max_loops) + " is below the unit's " +
                   std::to_string(s.loops) + " loops (" + s.loops_source + ")";
        if (d2 && g.max_loops > 0 && s.max_loops > g.max_loops)
            return "dory2: --llama-dory-max-loops " + std::to_string(s.max_loops) +
                   " is above the file's loop_conditioning.max_loops " + std::to_string(g.max_loops);
    }
    s.executed_layers = g.n_input + g.n_recurrent * s.loops + g.n_output;
    // the tables libllama builds are those of the largest count a request may run
    s.table_layers = g.n_input + g.n_recurrent * std::max(s.loops, s.max_loops) + g.n_output;
    out               = s;
    return {};
}

std::string dory_check_loaded(const DoryServed& s, int n_layer_reported, int n_layer_physical_reported) {
    if (n_layer_physical_reported != s.physical_layers)
        return "dory: libllama reports " + std::to_string(n_layer_physical_reported) + " physical blocks, the file's counts say " +
               std::to_string(s.physical_layers);
    if (n_layer_reported != s.table_layers)
        return "dory: libllama executes " + std::to_string(n_layer_reported) + " layers, " +
               std::to_string(std::max(s.loops, s.max_loops)) + " loops imply " + std::to_string(s.table_layers) + "; the loop count did not take effect";
    return {};
}

std::string dory_check_kv(const DoryServed& s, int kv_layers_built) {
    if (kv_layers_built != s.kv_layers)
        return "dory: libllama built " + std::to_string(kv_layers_built) + " KV cache layers, recurrent KV " + s.kv_mode + " at " +
               std::to_string(s.loops) + " loops implies " + std::to_string(s.kv_layers) + "; the KV mode did not take effect";
    return {};
}

bool dory_effort_known(std::string_view e) {
    return e == "none" || e == "off" || e == "minimal" || e == "low" || e == "medium" || e == "high" || e == "xhigh";
}

int dory_loops_for_effort(std::string_view e, int unit_loops, int max_loops) {
    int n = unit_loops;
    if (e.empty()) {
    } else if (e == "none" || e == "off" || e == "minimal" || e == "low") {
        n = 1;
    } else if (e == "medium") {
        n = 2;
    } else if (e == "high" || e == "xhigh") {
        n = 4;
    } else {
        return 0;
    }
    if (max_loops > 0) n = std::min(n, max_loops);
    return std::max(n, 1);
}

std::string dory_request_loops(bool present, bool is_string, std::string_view level, int unit_loops,
                               int max_loops, int& loops) {
    loops = 0;
    if (present && !is_string)
        return std::string("chat_template_kwargs.reasoning_effort must be a string, one of ") + kDoryEffortNames +
               " (this unit chooses the Dory loop count by the reasoning effort)";
    if (present && !dory_effort_known(level))
        return "reasoning effort '" + std::string(level) + "' is not one of " + kDoryEffortNames +
               " (exact, lower case; this unit chooses the Dory loop count by the reasoning effort)";
    loops = dory_loops_for_effort(present ? level : std::string_view(), unit_loops, max_loops);
    return {};
}

std::vector<std::pair<std::string, int>> dory_effort_map(int unit_loops, int max_loops, std::string_view unit_default_effort) {
    std::vector<std::pair<std::string, int>> m;
    for (const char* e : {"", "none", "off", "minimal", "low", "medium", "high", "xhigh"}) {
        int n = dory_loops_for_effort(*e ? std::string_view(e) : unit_default_effort, unit_loops, max_loops);
        if (n == 0) n = dory_loops_for_effort({}, unit_loops, max_loops);   // a default outside the names: refused at the start
        m.emplace_back(*e ? e : "unset", n);
    }
    return m;
}

DoryReuse dory_reuse(int slot_loops, int want_loops, std::size_t cached_tokens) {
    return cached_tokens > 0 && slot_loops != want_loops ? DoryReuse::Reprefill : DoryReuse::Keep;
}

std::string dory_check_max(int asked_max, int unit_loops, unsigned lib_max) {
    if (asked_max > 0) {
        if (static_cast<unsigned>(asked_max) == lib_max) return {};
        return "dory: --llama-dory-max-loops " + std::to_string(asked_max) + ", but libllama built its tables for " +
               std::to_string(lib_max) + " loops; the maximum did not take effect";
    }
    if (static_cast<unsigned>(unit_loops) == lib_max) return {};
    return "dory: libllama built its tables for " + std::to_string(lib_max) + " loops, the unit runs " +
           std::to_string(unit_loops) + ": LLAMA_DORY_MAX_LOOPS is set in the environment; unset it, or pass "
           "--llama-dory-max-loops to serve per-request counts";
}

namespace {
double kv_elem_bytes(std::string_view t) {
    if (t == "q8_0") return 34.0 / 32.0;
    if (t == "q4_0") return 18.0 / 32.0;
    return 2.0;   // f16
}
}  // namespace

std::uint64_t dory_kv_bytes(int kv_layers, int n_kv_heads, int head_dim, std::int64_t tokens, std::string_view k_type,
                            std::string_view v_type) {
    const double per_token_layer = static_cast<double>(n_kv_heads) * head_dim * (kv_elem_bytes(k_type) + kv_elem_bytes(v_type));
    return static_cast<std::uint64_t>(per_token_layer * kv_layers * static_cast<double>(tokens));
}

std::uint64_t dory_compute_bytes(std::int64_t mask_cells, int n_ubatch) {
    if (mask_cells <= 0 || n_ubatch <= 0) return 0;
    return static_cast<std::uint64_t>(n_ubatch) *
           (kDoryComputeRowBytes + kDoryMaskBytesPerCellRow * static_cast<std::uint64_t>(mask_cells));
}

std::uint64_t dory_card_weight_bytes(std::string_view load_log) {
    static constexpr std::string_view key = " model buffer size =";
    std::uint64_t sum = 0;
    size_t at = 0;
    while (at < load_log.size()) {
        size_t eol = load_log.find('\n', at);
        if (eol == std::string_view::npos) eol = load_log.size();
        const std::string_view line = load_log.substr(at, eol - at);
        at = eol + 1;
        const size_t k = line.find(key);
        if (k == std::string_view::npos) continue;
        // the buffer's name is the word before the key
        size_t ne = k;
        while (ne > 0 && line[ne - 1] == ' ') --ne;
        size_t ns = ne;
        while (ns > 0 && line[ns - 1] != ' ' && line[ns - 1] != ':') --ns;
        const std::string_view name = line.substr(ns, ne - ns);
        if (name.empty() || name.substr(0, 3) == "CPU") continue;
        const std::string rest(line.substr(k + key.size()));
        char* end = nullptr;
        const double mib = std::strtod(rest.c_str(), &end);
        if (end == rest.c_str() || !std::isfinite(mib) || mib <= 0.0) continue;
        while (*end == ' ') ++end;
        if (std::string_view(end).substr(0, 3) != "MiB") continue;
        sum += static_cast<std::uint64_t>(mib * 1024.0 * 1024.0 + 0.5);
    }
    return sum;
}

DoryCardForecast dory_card_forecast(std::uint64_t weights_on_card, std::uint64_t kv_bytes, std::int64_t mask_cells,
                                    int n_ubatch) {
    DoryCardForecast f;
    f.weights = weights_on_card;
    f.kv      = kv_bytes;
    f.compute = dory_compute_bytes(mask_cells, n_ubatch);
    f.backend = kDoryBackendPeakBytes;
    return f;
}

DoryStartForecast dory_start_forecast(std::uint64_t weights_on_card, int kv_layers, std::string_view k_type,
                                      std::string_view v_type, std::int64_t pool, int lanes, bool unified,
                                      std::int64_t reserve_cells, int n_ubatch) {
    DoryStartForecast s;
    s.cells      = dory_pool_cells(pool, lanes, unified);
    s.mask_cells = dory_mask_cells(pool, lanes, unified, reserve_cells);
    s.card = dory_card_forecast(weights_on_card, dory_kv_bytes(kv_layers, kDoryKvHeads, kDoryHeadDim, s.cells, k_type, v_type),
                                s.mask_cells, n_ubatch);
    return s;
}

namespace {
double mib(std::uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }
}  // namespace

std::string dory_forecast_line(const DoryCardForecast& f, std::uint64_t card_bytes, int n_ubatch, bool weights_from_load) {
    char card[96];
    if (card_bytes > 0) std::snprintf(card, sizeof(card), " of the card's %.0f MiB (OpenCL's figure)", mib(card_bytes));
    else card[0] = '\0';
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "dory: card memory forecast %.0f MiB at the peak%s: weights %.0f (%s), KV %.0f, compute %.0f at micro-batch %d, "
                  "backend %.0f (measured on an A770)",
                  mib(f.total()), card, mib(f.weights),
                  weights_from_load ? "libllama's card buffers" : "the whole file: no card buffer line was read", mib(f.kv),
                  mib(f.compute), n_ubatch, mib(f.backend));
    return buf;
}

std::string dory_fit_warning(const DoryCardForecast& f, std::uint64_t card_bytes, std::int64_t tokens, int kv_layers,
                             std::string_view k_type, std::string_view v_type) {
    if (card_bytes == 0) return {};
    if (f.total() <= card_bytes) return {};
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "dory: %.0f MiB are forecast past the card's %.0f MiB (OpenCL's figure): the KV cache %.0f MiB (%d layers x "
                  "%lld cells, %.*s:%.*s), the weights %.0f, the compute buffer %.0f, the backend %.0f; lower --n-ctx, use "
                  "--llama-kv q8_0:q4_0, fewer --llama-dory-loops, --llama-dory-kv last_loop, or a smaller --prefill-ubatch",
                  mib(f.total()), mib(card_bytes), mib(f.kv), kv_layers, static_cast<long long>(tokens),
                  static_cast<int>(k_type.size()), k_type.data(), static_cast<int>(v_type.size()), v_type.data(), mib(f.weights),
                  mib(f.compute), mib(f.backend));
    return buf;
}

std::string dory_boot_line(const DoryServed& s) {
    return "dory: loops " + std::to_string(s.loops) + " (" + s.loops_source + ")" +
           (s.max_loops > 0 ? ", per request up to " + std::to_string(s.max_loops) : std::string()) + ", recurrent KV " + s.kv_mode + " (" + s.kv_source +
           "), " + std::to_string(s.physical_layers) + " blocks, " + std::to_string(s.executed_layers) + " layers executed, " +
           std::to_string(s.kv_layers) + " KV cache layers";
}

// ---- dory2 (Dory 2.0 4B, hybrid GDP + NoPE attention + ReLU2) ----

int dory2_loops_for_effort(std::string_view e, int unit_loops, int max_loops) {
    int n = unit_loops;
    if (e.empty()) {
    } else if (e == "none" || e == "off" || e == "minimal") {
        n = 1;
    } else if (e == "low") {
        // low is a flexible level: 2 on a unit whose own count is 2 or more, else 1
        n = unit_loops >= 2 ? 2 : 1;
    } else if (e == "medium") {
        n = 2;
    } else if (e == "high" || e == "xhigh") {
        n = 4;
    } else {
        return 0;
    }
    if (max_loops > 0) n = std::min(n, max_loops);
    return std::max(n, 1);
}

std::vector<std::pair<std::string, int>> dory2_effort_map(int unit_loops, int max_loops, std::string_view unit_default_effort) {
    std::vector<std::pair<std::string, int>> m;
    for (const char* e : {"", "none", "off", "minimal", "low", "medium", "high", "xhigh"}) {
        int n = dory2_loops_for_effort(*e ? std::string_view(e) : unit_default_effort, unit_loops, max_loops);
        if (n == 0) n = dory2_loops_for_effort({}, unit_loops, max_loops);
        m.emplace_back(*e ? e : "unset", n);
    }
    return m;
}

std::string dory_override_loops(int present_is_int, long long value, int max_loops, int& loops) {
    loops = 0;
    if (!present_is_int)
        return "num_loops must be an integer in [1, " + std::to_string(max_loops) + "]";
    if (value < 1 || value > max_loops)
        return "num_loops must be in [1, " + std::to_string(max_loops) + "]; got " + std::to_string(value);
    loops = static_cast<int>(value);
    return {};
}

std::string dory2_request_loops(const DoryLoopOverride& ov, bool present, bool is_string,
                                std::string_view level, int unit_loops, int max_loops, int& loops) {
    loops = 0;
    if (ov.present) {
        if (const std::string no = dory_override_loops(ov.is_int ? 1 : 0, ov.value, max_loops, loops); !no.empty())
            return no;
        return {};
    }
    if (present && !is_string)
        return std::string("chat_template_kwargs.reasoning_effort must be a string, one of ") + kDoryEffortNames +
               " (this unit chooses the Dory 2.0 loop count by the reasoning effort)";
    if (present && !dory_effort_known(level))
        return "reasoning effort '" + std::string(level) + "' is not one of " + kDoryEffortNames +
               " (exact, lower case; this unit chooses the Dory 2.0 loop count by the reasoning effort)";
    loops = dory2_loops_for_effort(present ? level : std::string_view(), unit_loops, max_loops);
    return {};
}

std::uint64_t dory2_kv_bytes(int kv_layers, int n_kv_heads, int head_dim, std::int64_t tokens,
                             std::string_view k_type, std::string_view v_type) {
    return dory_kv_bytes(kv_layers, n_kv_heads, head_dim, tokens, k_type, v_type);
}

std::uint64_t dory2_compute_bytes(std::int64_t mask_cells, int n_ubatch) {
    // Dory 2.0 uses one global attention mask family (no sliding window); the compute buffer's mask
    // term is one f16 mask [cells, micro-batch] = 2*2 bytes a cell and row, plus the same constant
    // row term as Dory1.0 (the A770's measured constant, not re-measured on a dory2 card).
    return dory_compute_bytes(mask_cells, n_ubatch);
}

Dory2StartForecast dory2_start_forecast(std::uint64_t weights_on_card, int kv_layers, int gdp_layers, int slots,
                                        std::string_view k_type, std::string_view v_type, std::int64_t pool,
                                        int lanes, bool unified, std::int64_t reserve_cells, int n_ubatch) {
    Dory2StartForecast s;
    s.cells      = dory_pool_cells(pool, lanes, unified);
    s.mask_cells = dory_mask_cells(pool, lanes, unified, reserve_cells);
    s.card.weights = weights_on_card;
    s.card.kv      = dory2_kv_bytes(kv_layers, 8, 128, s.cells, k_type, v_type);
    s.card.gdp     = dory2_gdp_state_bytes(gdp_layers, slots);
    s.card.compute = dory2_compute_bytes(s.mask_cells, n_ubatch);
    s.card.backend = kDoryBackendPeakBytes;
    return s;
}

std::string dory2_forecast_line(const Dory2CardForecast& f, std::uint64_t card_bytes, int n_ubatch, bool weights_from_load) {
    char card[96];
    if (card_bytes > 0) std::snprintf(card, sizeof(card), " of the card's %.0f MiB (OpenCL's figure)", mib(card_bytes));
    else card[0] = '\0';
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "dory2: card memory forecast %.0f MiB at the peak%s: weights %.0f (%s), KV %.0f, GDP state %.0f, compute %.0f at "
                  "micro-batch %d, backend %.0f (measured on an A770)",
                  mib(f.total()), card, mib(f.weights),
                  weights_from_load ? "libllama's card buffers" : "the whole file: no card buffer line was read", mib(f.kv),
                  mib(f.gdp), mib(f.compute), n_ubatch, mib(f.backend));
    return buf;
}

std::string dory2_fit_warning(const Dory2CardForecast& f, std::uint64_t card_bytes, std::int64_t tokens, int kv_layers,
                              int gdp_layers, int slots, std::string_view k_type, std::string_view v_type) {
    if (card_bytes == 0) return {};
    if (f.total() <= card_bytes) return {};
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "dory2: %.0f MiB are forecast past the card's %.0f MiB (OpenCL's figure): the KV cache %.0f MiB (%d layers x "
                  "%lld cells, %.*s:%.*s), the GDP state %.0f (%d layers x %d slot%s), the weights %.0f, the compute buffer %.0f, "
                  "the backend %.0f; lower --n-ctx, use --llama-kv q8_0:q4_0, fewer --llama-dory-loops, --llama-dory-kv last_loop, "
                  "or a smaller --prefill-ubatch",
                  mib(f.total()), mib(card_bytes), mib(f.kv), kv_layers, static_cast<long long>(tokens),
                  static_cast<int>(k_type.size()), k_type.data(), static_cast<int>(v_type.size()), v_type.data(), mib(f.gdp),
                  gdp_layers, slots, slots == 1 ? "" : "s", mib(f.weights), mib(f.compute), mib(f.backend));
    return buf;
}

std::string dory2_boot_line(const DoryServed& s) {
    return "dory2: loops " + std::to_string(s.loops) + " (" + s.loops_source + ")" +
           (s.max_loops > 0 ? ", per request up to " + std::to_string(s.max_loops) : std::string()) +
           ", recurrent KV " + s.kv_mode + " (" + s.kv_source + "), " + std::to_string(s.physical_layers) +
           " blocks, " + std::to_string(s.executed_layers) + " layers executed, " + std::to_string(s.kv_layers) +
           " KV cache layers, " + std::to_string(s.gdp_state_layers) + " GDP state layers";
}

}  // namespace lgc
