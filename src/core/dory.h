#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <cstddef>
#include <utility>
#include <vector>

namespace lgc {

// Dory1.0-4B ('dory'): a looped nGPT. The file holds 72 physical blocks (16
// input, 40 recurrent, 16 output); the 40 recurrent ones run `loops` times, so
// libllama executes 16 + 40 * loops + 16 layers (112 at 2 loops, 192 at 4) over
// one set of weights. `llama_model_n_layer` reports the executed count, which
// is why admission matches the physical one (contrib/llama.cpp patch 0108).
//
// Two knobs change what is computed, and both are the operator's, never a
// silent default of this process: the loop count (`dory.num_loops`, the file
// ships 4) and the recurrent KV mode (`dory.recurrent_kv_cache_mode`:
// `per_loop` keeps one KV per loop and layer, `last_loop` one per layer, each
// loop overwriting the last). With neither flag the file's own value serves, and
// the boot line and /props name the value and where it came from.
constexpr int kDoryMaxLoops = 4;   // libllama's cap (patch 0108)

inline bool dory_kv_mode_valid(std::string_view m) { return m == "per_loop" || m == "last_loop"; }

// dory2 ('dory2', Dory 2.0 4B): a looped hybrid GDP + NoPE attention + ReLU2 model with 52
// physical blocks (14 input, 24 recurrent, 14 output), pattern M*- (M = GDP, * = attention,
// - = MLP). The recurrent segment runs `loops` times (1..4), so libllama executes
// 14 + 24*loops + 14 layers (52/76/100/124). Attention KV is shared only in last_loop mode
// (layer count 6); in per_loop it grows per loop (2 + 3*k + 1 -> 6/9/12/15). GDP recurrent + conv
// state stays per-loop in both modes (6 + 11*k + 6 -> 23/34/45/56 layers, ~900 KiB/layer/slot).
inline bool dory_arch(std::string_view arch) { return arch == "dory" || arch == "dory2"; }
inline bool dory2_arch(std::string_view arch) { return arch == "dory2"; }

// Per-request explicit loop override (`extra_body.vllm_xargs.num_loops` or
// `chat_template_kwargs.num_loops`), 1..max_loops. An override wins over the effort mapping.
// `present` and `is_int` come from the request parser (JSON integer only); 1..max_loops is
// checked by dory_override_loops, which fills `loops` on success or returns the refusal text.
struct DoryLoopOverride {
    bool        present = false;
    bool        is_int  = false;
    long long   value   = 0;
};

// Validate a num_loops override value against `max_loops`: JSON integer only (bool/string/float
// refused), 1..max_loops. Empty text = valid, caller reads `value`. 0/negative/above max is refused
// with a text naming 'num_loops' and the served range.
std::string dory_override_loops(int present_is_int, long long value, int max_loops, int& loops);

// What the operator asked for (--llama-dory-loops, --llama-dory-kv); 0 and empty
// are "the file's own".
struct DoryOptions {
    int         loops = 0;
    std::string kv_mode;
    // --llama-dory-max-loops (contrib/llama.cpp 0118): the largest count a request may ask for; 0 = off,
    // every request runs `loops`. It is not a metadata override: libllama reads it from the environment
    // (LLAMA_DORY_MAX_LOOPS), set by the backend before the load.
    int         max_loops = 0;
    bool any() const { return loops > 0 || !kv_mode.empty(); }
};

// Options that a 'dory' model cannot run with, and the dory knobs on any other
// architecture. Empty when the combination is fine. Run before the load, from
// the GGUF's architecture string.
//   --llama-mtp / --llama-dflash: Dory has no MTP head and no DFlash2 drafter.
//   --llama-layer-split: the layer placement counts the physical blocks and the
//   executed ones apart (patch 0108), and a split of that has not been run.
//   --mmproj / --tts with --llama-dory-max-loops: the multimodal and speech decodes do not set the count.
std::string dory_option_refusal(std::string_view arch, bool mtp, bool dflash, bool layer_split,
                                const DoryOptions& opt, bool projector = false);

// The GGUF's own metadata, read from the loaded model; 0 / empty = absent.
struct DoryGguf {
    std::string arch = "dory";   // "dory" or "dory2"
    int         n_input     = 0;
    int         n_recurrent = 0;
    int         n_output    = 0;
    int         loops       = 0;
    int         max_loops   = 0;   // dory2.loop_conditioning.max_loops (the trained ceiling; dory1 has none = 4)
    std::string kv_mode;
    std::string pattern;   // dory.layer_pattern: dory1 one of S/*/-; dory2 one of M (GDP), * (attention), - (MLP)
};

// What serves, and where each value came from ("flag", "gguf", or "default":
// the key is absent and libllama's own default applies).
struct DoryServed {
    int         loops = 0;
    std::string kv_mode;
    std::string loops_source;
    std::string kv_source;
    int         physical_layers = 0;
    // the layers a request at the unit's own count executes (dory1: 16 + 40 * loops + 16; dory2:
    // 14 + 24 * loops + 14); reported on /props and in the boot line
    int         executed_layers = 0;
    // the layers of the tables libllama built (llama_model_n_layer): at --llama-dory-max-loops N those
    // of N loops, whatever count a request runs. Equal to executed_layers with the flag off. Sizing and
    // the load checks read this one; nothing sized reads executed_layers.
    int         table_layers    = 0;
    int         max_loops       = 0;   // --llama-dory-max-loops; 0 = off, every request runs `loops`
    // the layers that hold a KV cache once libllama has built the model: the attention blocks of the input
    // and output segments, and the recurrent segment's attention blocks once per loop (per_loop) or once
    // (last_loop). Derived from the pattern here and counted again from the built graph after the load.
    int         kv_layers = 0;
    // dory2 only: GDP recurrent + conv state layers, one per-loop state cell (23/34/45/56 at 1..4
    // loops); 0 on dory1.
    int         gdp_state_layers = 0;
    // dory2 only: which dory family served ("dory" or "dory2"); empty on other arches.
    std::string arch = "";
};

// The seven reasoning-effort names the map knows, exact and case-sensitive (the chat template reads the
// same strings): none off minimal low medium high xhigh.
bool dory_effort_known(std::string_view effort);
constexpr const char* kDoryEffortNames = "none, off, minimal, low, medium, high, xhigh";

// The loop count of one effort level (--llama-dory-max-loops). Empty: the unit's count. none, off,
// minimal, low: 1; medium: 2; high, xhigh: 4; the result is capped at `max_loops` (never below 1).
// A level that is not one of the seven names (any other case included) gives 0: the caller decides
// what that means (the request path refuses it). `unit_loops` is --llama-dory-loops or the file's count.
int dory_loops_for_effort(std::string_view effort, int unit_loops, int max_loops);

// dory2 effort-to-loop: none/off/minimal -> 1; low -> 1 or 2 (2 when unit_loops >= 2, else 1);
// medium -> 2; high/xhigh -> 4, capped at max_loops (never below 1). Unknown level -> 0.
int dory2_loops_for_effort(std::string_view effort, int unit_loops, int max_loops);

// The map as /props prints it for dory2 (same fixed order and unset rule as dory_effort_map).
std::vector<std::pair<std::string, int>> dory2_effort_map(int unit_loops, int max_loops,
                                                           std::string_view unit_default_effort = {});

// The decision for one dory2 request: explicit num_loops override (when present and valid) wins
// over the effective effort. `override` is the request's override descriptor (dory_override_loops
// fills `loops` when present); when present and invalid, or effort present and invalid, `loops` = 0
// and the error text is returned. Neither present: unit_loops.
std::string dory2_request_loops(const DoryLoopOverride& ov, bool present, bool is_string,
                                std::string_view level, int unit_loops, int max_loops, int& loops);

// The count a request runs at: GenerationInput::dory_loops, where 0 means the unit's own count
// (a request that carries none, /v1/completions, the flag off).
inline int dory_run_loops(int requested, int unit_loops) { return requested > 0 ? requested : unit_loops; }

// The decision for one request with --llama-dory-max-loops on: the count it runs at, or an error text
// (the 400's message; `loops` is then 0). `present`, `is_string` and `level` are the request's effective
// effort (core/chat.h effective_reasoning_effort: the explicit chat_template_kwargs.reasoning_effort,
// else the typed field, else the unit's --chat-template-kwarg default). Not present: the unit's count.
// Present and not a string, or a string outside the seven names: refused, never a fallback.
std::string dory_request_loops(bool present, bool is_string, std::string_view level, int unit_loops,
                               int max_loops, int& loops);

// The map as /props prints it, in a fixed order: ("unset", n), ("none", ..), .. ("xhigh", ..), each
// already capped at max_loops. "unset" is what a request that names no effort runs on THIS unit: the
// count of `unit_default_effort` (the unit's --chat-template-kwarg reasoning_effort) when there is one,
// else `unit_loops`.
std::vector<std::pair<std::string, int>> dory_effort_map(int unit_loops, int max_loops,
                                                         std::string_view unit_default_effort = {});

// What a slot does with the cells it holds when a request comes at `want_loops`. A cache written at
// another count is not continued: continuing it moved the mean KL by +0.001 to +0.006 nats over the
// floor and cost up to 1.6 points of argmax agreement over six count transitions (the table is in the
// 0118 section of contrib/llama.cpp/README.md, measured-here, CPU; worst single conversation 5.0), so the
// slot is dropped and the prompt prefilled again at the new count. A slot holding nothing has nothing
// to drop.
enum class DoryReuse { Keep, Reprefill };
DoryReuse dory_reuse(int slot_loops, int want_loops, std::size_t cached_tokens);

// After the load: libllama's maximum (llama_model_dory_loops_max) must be the one the flag asked for, or
// with the flag off (`asked_max` 0) the unit's own count. A mismatch means the tables were built for
// another count: LLAMA_DORY_MAX_LOOPS not honoured with the flag on, or set in the environment with the
// flag off. Either is a refusal, never a quiet fallback; the second names the variable and the flag.
// Empty when it matches.
std::string dory_check_max(int asked_max, int unit_loops, unsigned lib_max);

// The effective values. Returns an error text (and leaves `out` unset) for
// metadata the port does not run; empty on success.
std::string dory_resolve(const DoryGguf& g, const DoryOptions& opt, DoryServed& out);

// After the load: the layer count libllama reports must be the one the resolved
// loop count implies, which is the proof that the override (or the file's value)
// took effect rather than a fallback. Empty when it matches.
std::string dory_check_loaded(const DoryServed& s, int n_layer_reported, int n_layer_physical_reported);

// After the context: the number of KV cache layers libllama built (counted from the reserved graph's
// cache tensors) must be the number the resolved KV mode implies. The proof that --llama-dory-kv, or the
// file's value, took effect: 96 against 36 layers at 4 loops. Empty when it matches.
std::string dory_check_kv(const DoryServed& s, int kv_layers_built);

// The KV cache's size for `tokens` cells over `kv_layers` layers of `n_kv_heads` x `head_dim`, in bytes,
// for the --llama-kv types ("f16", "q8_0", "q4_0"). Sliding-window layers count at full length: the
// library default swa_full keeps them so (prefix reuse stays exact).
std::uint64_t dory_kv_bytes(int kv_layers, int n_kv_heads, int head_dim, std::int64_t tokens, std::string_view k_type,
                            std::string_view v_type);

// The card memory a Dory start is forecast to hold at its peak, by term. Every term but the cache is
// measured-here (an A770, the Q5_K_M file, 2 loops, last_loop, q8_0:q4_0, 2026-11-12). The constants come from
// a series at micro-batch 256 and 512 over contexts of 8,192 to 131,072 cells: against the card's resident
// memory at the four peaks of that series at micro-batch 512 the sum is 24.9 / 16.8 / 0.7 / 0.6 MiB high (8,192
// / 32,768 / 65,536 / 131,072 cells) and never below one; against its one peak at micro-batch 256 (8,192 cells)
// it is 32.4 MiB high. A later run at 196,608 cells (micro-batch 512, prompts to 176,888 tokens) peaked 0.2 MiB
// under the sum. The margin over the three deepest peaks is under 1 MiB, and no prompt deeper than 176,888
// tokens has been run.
struct DoryCardForecast {
    std::uint64_t weights = 0;   // the weight buffers libllama placed on the card (the input embedding stays in host RAM)
    std::uint64_t kv      = 0;   // dory_kv_bytes; libllama's two KV lines read 0.04 MiB more at 131,072 cells (7,488.04)
    std::uint64_t compute = 0;   // dory_compute_bytes: the card's compute buffer
    std::uint64_t backend = 0;   // kDoryBackendPeakBytes: card memory outside libllama's buffers
    std::uint64_t total() const { return weights + kv + compute + backend; }
};

// The card's compute buffer, per micro-batch row (measured-here: libllama's "OpenCL compute buffer size"
// lines, 39.0109 / 78.0216 MiB at 8,192 cells and 159.0109 / 318.0216 MiB at 131,072 cells for micro-batch
// 256 / 512). The part that grows with the context is the attention mask: [cells, micro-batch] in f16 under
// flash attention, once for the global layers and once for the sliding ones (code: libllama's
// build_attn_inp_kq_mask and build_attn_inp_kv_iswa), 4 bytes a cell and row. The old forecast had no such
// term and read 2,048 bytes a cell low at micro-batch 512.
// `mask_cells` is the cell count of one sequence's mask (code: libllama's n_ctx_seq): the whole pool with one
// lane or a unified cache, one lane's share with --parallel N. Only one lane has been measured. With
// --llama-reserve-cells R libllama reserves the buffer for R cells and keeps it there: a batch that ends deeper
// in the cache takes smaller micro-batches instead (code: llama_context::decode's n_ubatch_eff, contrib
// llama.cpp 0052), so the mask's area stays at R cells x the micro-batch (code, not measured for Dory). The one
// exception in that code is its floor of 2 rows a micro-batch with one lane: a batch deeper than 256 x R cells
// (micro-batch 512) takes a mask wider than the reserve's; the forecast does not model that case.
constexpr std::uint64_t kDoryComputeRowBytes     = 127020;
constexpr std::uint64_t kDoryMaskBytesPerCellRow = 2 * 2;
std::uint64_t dory_compute_bytes(std::int64_t mask_cells, int n_ubatch);

// The cells libllama allocates for a pool of `pool` cells over `lanes` sequences (code: llama_context's
// constructor): the pool is padded to 256, and without a unified cache each lane's share is padded to 256 again
// and the pool becomes lanes x that. --n-ctx 197,889 allocates 198,144 cells, so the forecast takes these
// figures, not the flag's.
inline std::int64_t dory_pad256(std::int64_t n) { return n <= 0 ? 0 : (n + 255) / 256 * 256; }
inline std::int64_t dory_seq_cells(std::int64_t pool, int lanes, bool unified) {
    const std::int64_t p = dory_pad256(pool);
    return unified || lanes <= 1 ? p : dory_pad256(p / lanes);
}
inline std::int64_t dory_pool_cells(std::int64_t pool, int lanes, bool unified) {
    const std::int64_t s = dory_seq_cells(pool, lanes, unified);
    return unified || lanes <= 1 ? s : s * lanes;
}
inline std::int64_t dory_mask_cells(std::int64_t pool, int lanes, bool unified, std::int64_t reserve_cells = 0) {
    const std::int64_t s = dory_seq_cells(pool, lanes, unified);
    const std::int64_t r = dory_pad256(reserve_cells);
    return r > 0 && r < s ? r : s;
}

// Card memory the driver counts for the process outside libllama's weight, KV and compute buffers
// (measured-here, the A770, fdinfo's resident VRAM against libllama's lines): 134 MiB at load, 678 MiB more
// with the first request, and 14 to 46 MiB more by the deepest fill (14 at micro-batch 256). At the peaks it
// was 833.1 / 841.2 / 857.3 / 857.4 MiB at 8,192 / 32,768 / 65,536 / 131,072 cells (micro-batch 512), 825.6 MiB
// at 8,192 cells with micro-batch 256, and in a later run 857.8 MiB at 196,608 cells (857.5 resident after the
// deepest prompt); the constant is the largest of the six, rounded up, which leaves 0.2 MiB at the deepest.
// Prompt depth and context size moved together in these runs, so which of the two the last 14 to 46 MiB follow
// is not separated. What allocates this memory has not been measured, so it is carried as a constant of that
// card and build, not derived.
constexpr std::uint64_t kDoryBackendPeakBytes = 858ull << 20;

// The bytes of the weight buffers libllama placed on a card, summed from the load's own lines
// ("load_tensors:       OpenCL model buffer size =  2853.58 MiB"); buffers named CPU... are host memory and
// do not count. 0 when the text holds no card buffer line. Every other buffer name counts as the card's: an
// expert cache's host-side bank carries the backend's name too, which no Dory file reaches (it has no experts).
std::uint64_t dory_card_weight_bytes(std::string_view load_log);

DoryCardForecast dory_card_forecast(std::uint64_t weights_on_card, std::uint64_t kv_bytes, std::int64_t mask_cells, int n_ubatch);

// The forecast of one start, composed from what the start is given: the pool it asks libllama for (--n-ctx x
// the lanes, or the sum of --lane-ctx), the lanes, whether the cache is unified, --llama-reserve-cells and the
// micro-batch. `cells` is the pool libllama allocates (the count the cache term and the warning take),
// `mask_cells` the cells one sequence's mask spans (the count the compute term takes). The start chooses the
// weight figure (libllama's card buffer lines, or the whole file when none was read) and supplies the card's
// OpenCL figure; every cell count and every other term comes from this call, so the tests run the composition
// the served line comes from. The cache geometry is the published Dory1.0-4B file's: 4 KV heads of 256
// (DESIGN.md).
constexpr int kDoryKvHeads = 4;
constexpr int kDoryHeadDim = 256;
struct DoryStartForecast {
    std::int64_t     cells      = 0;
    std::int64_t     mask_cells = 0;
    DoryCardForecast card;
};
DoryStartForecast dory_start_forecast(std::uint64_t weights_on_card, int kv_layers, std::string_view k_type,
                                      std::string_view v_type, std::int64_t pool, int lanes, bool unified,
                                      std::int64_t reserve_cells, int n_ubatch);

// The start line, logged for every Dory start: the forecast and its terms in MiB against the card's
// OpenCL global memory. `weights_from_load` false names the fallback (the whole file's tensor bytes, which
// overstates the card's share by the input embedding).
std::string dory_forecast_line(const DoryCardForecast& f, std::uint64_t card_bytes, int n_ubatch, bool weights_from_load);

// A start-time warning (empty when it fits): the forecast against the card's OpenCL global memory, which
// Intel's runtime reports below the card's memory (measured-here, clinfo on the card host: 16,225,243,136 bytes
// of CL_DEVICE_GLOBAL_MEM_SIZE, 15,473.6 MiB, for the A770's 16,288 MiB; it is the query the start itself makes
// for the card figure; ggml prints it truncated as "15473 MB", the forecast line rounded as 15474). arcint
// cannot see the free VRAM of an OpenCL card, so this is a forecast against that total, not a refusal: a
// start past the figure is not stopped.
// The rule has no margin of its own: it fires when the sum passes the figure. The rule before it (the file's
// bytes plus the cache against 92 % of the figure) fired from about 187,996 cells in the measured
// configuration, where this forecast stands 593 MiB under the figure at micro-batch 512 (807 at 256); this one
// fires from 198,030 cells at micro-batch 512 (201,892 at 256) by the arithmetic, which is a --n-ctx above
// 197,888 (201,728), the next allocation being 198,144 cells (201,984).
std::string dory_fit_warning(const DoryCardForecast& f, std::uint64_t card_bytes, std::int64_t tokens, int kv_layers,
                             std::string_view k_type, std::string_view v_type);

// dory2's card forecast: same structure as dory_card_forecast, plus the GDP state term
// (`gdp_bytes` = dory2_gdp_state_bytes, which libllama places in the card's RS buffer). Adds no new
// measured constant: the A770's Dory1.0 constants stand in for the backend term, and the state term
// is the arithmetic over libllama's own RS line format.
struct Dory2CardForecast {
    std::uint64_t weights = 0;
    std::uint64_t kv      = 0;
    std::uint64_t gdp     = 0;
    std::uint64_t compute = 0;
    std::uint64_t backend = 0;
    std::uint64_t total() const { return weights + kv + gdp + compute + backend; }
};

// The dory2 KV bytes: attention KV layers (6 last_loop, 2+3k+1 per_loop) of 8 KV heads x 128 head
// dim; the GDP state is carried separately by dory2_gdp_state_bytes. Same arithmetic as
// dory_kv_bytes, named for the dory2 geometry.
std::uint64_t dory2_kv_bytes(int kv_layers, int n_kv_heads, int head_dim, std::int64_t tokens,
                             std::string_view k_type, std::string_view v_type);
std::uint64_t dory2_compute_bytes(std::int64_t mask_cells, int n_ubatch);

struct Dory2StartForecast {
    std::int64_t     cells      = 0;
    std::int64_t     mask_cells = 0;
    Dory2CardForecast card;
};
Dory2StartForecast dory2_start_forecast(std::uint64_t weights_on_card, int kv_layers, int gdp_layers,
                                        int slots, std::string_view k_type, std::string_view v_type,
                                        std::int64_t pool, int lanes, bool unified,
                                        std::int64_t reserve_cells, int n_ubatch);
// The dory2 forecast line/warning: same contract as dory_forecast_line / dory_fit_warning, with
// the GDP state term named.
std::string dory2_forecast_line(const Dory2CardForecast& f, std::uint64_t card_bytes, int n_ubatch,
                                bool weights_from_load);
std::string dory2_fit_warning(const Dory2CardForecast& f, std::uint64_t card_bytes, std::int64_t tokens,
                              int kv_layers, int gdp_layers, int slots, std::string_view k_type,
                              std::string_view v_type);

// dory2's boot line: same shape as dory_boot_line, with the GDP state layers named too.
// e.g. "dory2: loops 4 (gguf), per request up to 4, recurrent KV per_loop (gguf), 52 blocks, 124
// layers executed, 15 KV cache layers, 45 GDP state layers"
std::string dory2_boot_line(const DoryServed& s);

// dory2's recurrent+conv GDP state bytes for `gdp_layers` layers over `slots` state slots, at f32
// (libllama's R (f32) / S (f32)). Every GDP layer's state is S_k=64, S_v=32, H_k=8, H_v=96, m=3,
// conv_dim = 3*3072 + 4*512 = 11264, d_conv=4: R (d_conv-1)*conv_dim = 3*11264 = 33,792 floats
// (135,168 bytes) + S 64*32*96 = 196,608 floats (786,432 bytes) = 921,600 bytes = 900 KiB a layer
// a slot (measured-here: libllama's RS buffer lines, Dory2.0 4 loops per_loop 56 GDP layers = 49.22
// MiB; 23 layers 20.21 MiB).
constexpr std::uint64_t kDory2GdpStateBytesPerLayer = (3ull * 3072ull + 4ull * 512ull) * 3ull * 4ull + 64ull * 32ull * 96ull * 4ull;
inline std::uint64_t dory2_gdp_state_bytes(int gdp_layers, int slots) {
    return kDory2GdpStateBytesPerLayer * static_cast<std::uint64_t>(gdp_layers) * static_cast<std::uint64_t>(slots);
}

// The boot line: "loops 4 (gguf), recurrent KV per_loop (gguf), 72 blocks, 192 layers executed".
std::string dory_boot_line(const DoryServed& s);

}  // namespace lgc
