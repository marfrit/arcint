#pragma once

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <atomic>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>
#include "core/chat.h"
#include "core/dialect.h"
#include "core/dory.h"
#include "core/sampling.h"

// The seam between "arcint owns the serving" and "llama.cpp owns the math"
// (DESIGN.md §1). Everything above this interface — HTTP, scheduling, stop
// handling, tool-call parsing, usage accounting — is backend-agnostic and
// testable on a machine with no GPU in it.
namespace lgc {

class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    virtual std::vector<int> encode(std::string_view text)        = 0;
    // llama-server's /tokenize `add_special`: the same encode with the
    // vocabulary's BOS/EOS rule (llama_tokenize's add_special flag). The
    // default ignores the flag and delegates to the plain encode, which is
    // the right answer for a vocabulary without the rule and for the stub.
    virtual std::vector<int> encode(std::string_view text, bool add_special) {
        (void)add_special;
        return encode(text);
    }
    virtual std::string      decode(const std::vector<int>& ids)  = 0;
    virtual std::string      decode_one(int id)                   = 0;
    virtual int              eos_id() const                       = 0;
    // The vocabulary's BOS id, or -1 when it has none. The count path applies
    // the llama backend's BOS rule with it: a vocabulary that wants BOS gets it
    // prepended when the rendered prompt did not already write it.
    virtual int              bos_id() const { return -1; }
    // The vocabulary's size, for a scan over every id's piece (the loop-guard
    // door needs it to find the multi-newline tokens). Default 0: a tokenizer
    // that cannot enumerate offers no door mask and keeps today's behaviour.
    virtual int              vocab_size() const { return 0; }

    // The ids a tag string occupies when it is a SINGLE special token, empty
    // when the vocabulary spells it as ordinary text. The think-block mask
    // needs the difference: a tag that is one control token can be blocked in
    // the logits; a tag the model spells as text cannot, and is matched as text
    // instead. Default empty keeps every other Tokenizer working.
    virtual std::vector<int> special_ids(std::string_view tag) { (void)tag; return {}; }
};

// loop-guard door: the ids whose decoded piece is newline characters only,
// two or more of them (the double, triple ... newline tokens). Pure: one pass
// over the vocabulary the tokenizer owns, no cache and no shared state, so the
// backend can run it once at model load and several threads can call it at
// once. The single-newline id is not in the result.
inline std::vector<int> scan_loop_guard_door_ids(Tokenizer& tok) {
    std::vector<int> out;
    const int n = tok.vocab_size();
    for (int id = 0; id < n; ++id) {
        const std::string piece = tok.decode_one(id);
        size_t newlines = 0;
        bool   only     = true;
        for (char c : piece) {
            if (c == '\n') ++newlines;
            else { only = false; break; }
        }
        if (only && newlines >= 2) out.push_back(id);
    }
    return out;
}

// "key\tcount\n" lines (ggml_backend_opencl_downgrades) to pairs; a line without a tab
// or a number is dropped, and a truncated last line with it.
inline std::vector<std::pair<std::string, uint64_t>> parse_downgrades(const std::string& text) {
    std::vector<std::pair<std::string, uint64_t>> out;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) break;
        const std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos || tab == 0 || tab + 1 >= line.size()) continue;
        const std::string num = line.substr(tab + 1);
        if (num.find_first_not_of("0123456789") != std::string::npos || num.size() > 19) continue;
        out.emplace_back(line.substr(0, tab), std::stoull(num));
    }
    return out;
}

// One source's "key\tcount\n" text read the way its function asks (a length query, then
// the read): ggml_backend_opencl_downgrades (0100) and llama_placement_downgrades (0111).
// A text that grew between the two calls is cut at the buffer; its cut last line is
// dropped here, so that the next source's first line cannot join it.
using DowngradeTextFn = size_t (*)(char*, size_t);
inline std::string read_downgrade_text(DowngradeTextFn fn) {
    if (fn == nullptr) return {};
    const size_t need = fn(nullptr, 0);
    std::string  text(need + 1, '\0');
    fn(text.data(), text.size());
    text.resize(std::strlen(text.c_str()));
    const size_t nl = text.rfind('\n');
    text.resize(nl == std::string::npos ? 0 : nl + 1);
    return text;
}

// The keys and counts of every source, in source order (each source's keys are its own,
// "src=opencl ..." or "src=llama ...").
inline std::vector<std::pair<std::string, uint64_t>> collect_downgrades(std::initializer_list<DowngradeTextFn> fns) {
    std::string all;
    for (DowngradeTextFn fn : fns) all += read_downgrade_text(fn);
    return parse_downgrades(all);
}

// One card's spill-guard figures for /props on a split: the worst card's verdict is also the
// top-level device_memory verdict, and `cards` lists every card's own numbers.
struct CardMemoryStatus {
    size_t total = 0, weights = 0, context = 0, compute = 0, cache = 0, draft = 0;
    size_t other = 0, unlisted = 0;
    bool   driver = false, fits = true;
    int    fit_n_ctx = 0;
    size_t fit_cache = 0;        // free on-card bytes for the cache
    size_t fit_cache_flag_mib = 0;   // the --llama-expert-cache flag value that fits
    std::string verdict;
};

struct ModelStatus {
    // Two names. `id` is the served file's own name (the GGUF's file name; the
    // stub's "stub") and never moves. `served_id` is what the outside world is
    // told — the same thing unless --served-model-name says otherwise
    // (DESIGN.md §4.2). A roster or proxy that discovers names from /v1/models
    // pins itself to whatever it finds there, so that name has to be settable
    // without touching which file is asserted.
    std::string id;
    std::string served_id;
    // The weight format the file carries (llama.cpp's file-type name, "Q4_K -
    // Medium", "IQ2_XS - 2.3125 bpw"); empty when nothing is loaded (the stub),
    // which /v1/models and /props print as null.
    std::string quant;
    // The GGUF's general.architecture ("qwen35", "qwen35moe", ...); empty for
    // the stub.
    std::string arch;
    bool        loaded       = false;
    bool        stub         = false;
    int         n_ctx        = 0;   // what this server is running with
    int         n_ctx_train  = 0;   // what the model was trained for
    int         n_layer      = 0;
    bool        mtp_enabled  = false;
    // --mmproj loaded: the chat endpoint takes image_url parts (docs/
    // milestone-1.2.0.md A2). The stub is false, so tests/roundtrip.sh's
    // text-only refusal exercises that branch.
    bool        mmproj_loaded = false;
    // The spill guard's accounting: libllama's own record of what it placed, after the context
    // was created: on the card(s) by kind, the host's buffers, and the card's memory (0 when unknown)
    size_t      mem_device_weights = 0, mem_device_context = 0, mem_device_compute = 0, mem_host = 0, mem_card = 0;
    // The spill guard: the card figure the guard used (xe's region total when
    // the driver answered, OpenCL's global size otherwise), the device-wide used and this
    // process's residency, the other clients' share, the deliberate host bank, and the
    // verdict. `mem_spill_fits` false with `mem_spill_refused` false is an
    // --llama-allow-spill start; both false and refused true is a start that did not happen.
    bool        mem_card_from_driver = false;
    bool        mem_used_known = false;
    size_t      mem_driver_used = 0, mem_process_vram0 = 0, mem_other_clients = 0;
    size_t      mem_host_banks = 0;   // pinned expert banks, by design; disjoint from the breakdown's host buffers
    // Device demand outside llama_get_memory_breakdown, from its own accounting:
    // the expert cache's slots/Q8_0 banks/gather mirror/loan tail, the MTP/DFlash draft model,
    // context and head rows, and this process's fdinfo bytes above the known demand (a
    // projector, lazily grown scratch, the KV stream: anything the allocation grep misses).
    size_t      mem_cache_device = 0, mem_draft_device = 0, mem_unlisted = 0;
    size_t      mem_growth_margin = 0;
    bool        mem_spill_fits = true, mem_spill_refused = false;
    int         mem_worst_card = 0;   // the card the verdict fields describe (the worst on a split)
    int         mem_fit_n_ctx = 0;
    size_t      mem_fit_cache = 0;        // free on-card bytes for the cache
    size_t      mem_fit_cache_flag_mib = 0;   // the --llama-expert-cache flag value that fits
    std::string mem_spill_verdict;   // "fits", "allowed-spill" or "refused"
    std::vector<CardMemoryStatus> mem_cards;   // one per card, its own figures and verdict
    // The projector's own capabilities, from libmtmd's
    // `mtmd_get_cap_from_file` (EXPERIMENTAL at the pin): whether its clip
    // half takes images (`inp_vision`) and/or audio (`inp_audio`). /props
    // reports them so the image path and the audio-generation path can be told
    // apart from the projector alone, not only from --tts. False on the stub.
    bool        mmproj_vision = false;
    bool        mmproj_audio  = false;
    // --tts and a mmproj whose gen half supports audio generation: the speech
    // routes are served (docs/milestone-1.2.0.md A4). False on the stub and on
    // a build without --tts, which is how the route refuses clearly.
    bool        tts = false;
    // The enrolled voices this process may serve, enabled entries only (D5),
    // in the profile directory's name order. Names only — never a path, a
    // reference or bytes, which is why /props carries the count and
    // GET /v1/audio/voices the names.
    std::vector<std::string> voices;
    // The served embedding vector's width: llama_model_n_embd_out, the
    // dimension a pooled vector has (which differs from the input width for the
    // models whose two differ). 0 when the backend publishes nothing, which
    // /props and /v1/models print as null rather than as a zero that would read
    // as a real dimension.
    int         n_embd = 0;
    // --embedding: the routes are served (docs/embedding-service.md). False on
    // a start without the flag, which is how they refuse clearly.
    bool        embedding = false;
    // The pooling the context actually runs, as a name: "none", "mean", "cls"
    // or "last". The llama backend reads it off the created context
    // (llama_pooling_type), so it is the artifact's metadata resolved through
    // --pooling, never the flag alone; empty when the backend publishes
    // nothing. `none` is not OpenAI-compatible, which the OAI route refuses.
    std::string pooling;
    bool        dflash_enabled = false;   // --llama-dflash-gguf: the DFlash2 or DSpark drafter loaded
    int         dflash_drafts  = 0;       // its drafts a verify: --llama-dflash capped by its block
    std::string dflash_kind;              // "dflash2", "dspark" (Inkling 2), or "eagle3_v2" (Neutrino-2); empty when none
    uint64_t    weights_bytes = 0;
    // A Dory model (core/dory.h): the loop count and recurrent KV mode that serve, each with
    // where it came from, and the physical and executed layer counts. present is false for
    // every other model and the stub, which /props prints as null.
    bool       dory_present          = false;
    DoryServed dory;
    int        dory_loop_draft       = 0;   // --llama-dory-loop-draft N (0: off)
    int        dory_loop_draft_loops = 0;   // --llama-dory-loop-draft-loops D (0 when off)

    // The looped 27B (arch qwen35_loop, contrib/llama.cpp 0414-0422): the pass count the context
    // runs, the file's ceiling (loop.max_passes), the passes its cache rows cover and the count it
    // was trained at (loop.count), and the row space that reserve costs the sequence: the looped
    // trunk's blocks plus (reserved - 1) * (loop.end - loop.start) slot rows, which is what
    // llama_model_n_layer answers for this arch (n_layer_physical answers the blocks). present is
    // false for every other model and for the stub, which /props prints as null.
    bool loop_present          = false;
    int    loop_passes = 0, loop_passes_max = 0, loop_passes_reserved = 0, loop_passes_file = 0;
    int    loop_state_rows     = 0;

    // Nanbeige 4.3 3B (arch 'nanbeige', the pin's looped trunk, contrib/llama.cpp 0618): the loop
    // count and block count the file declares, the KV layers they imply (core/nanbeige.h: one
    // slot per execution layer) and the norm flag the graph runs. present is false for every
    // other model and for the stub, which /props prints as null.
    bool nanbeige_present     = false;
    int  nanbeige_loops       = 0;
    int  nanbeige_block_count = 0;
    int  nanbeige_kv_layers   = 0;
    bool nanbeige_skip_norm   = false;

    // Neutrino-2 (arch 'inkling2_loop' with fv51=true, contrib/llama.cpp 0616/0617):
    // the fv51 flag, the loop geometry the file declares, the KV (execution) layers
    // they imply (core/neutrino2.h: the prelude and coda once, the core once per
    // pass - 48 for the bundled file's 24 blocks at 3 passes over core [6, 18)),
    // the sliding-window / full-attention split of those layers, the window the
    // SWA layers keep and the model's default thinking budget (the reference
    // server's effort-scaled table at medium). present is false for every other
    // model and for the stub, which /props prints as null.
    bool neutrino2_present      = false;
    int  neutrino2_block_count  = 0;
    int  neutrino2_loop_start   = 0;
    int  neutrino2_loop_end     = 0;
    int  neutrino2_loop_passes  = 0;
    int  neutrino2_kv_layers    = 0;
    int  neutrino2_swa_layers   = 0;
    int  neutrino2_full_layers  = 0;
    int  neutrino2_swa_window   = 0;
    int  neutrino2_think_budget = 0;

    // The KV precision actually served, as --llama-kv set it ("f16", "q8_0",
    // "q8_0:q4_0"; config.h's llama_kv_dtype): /props reads this instead of
    // guessing from cfg. Empty when nothing is loaded (the stub backend),
    // which is what lets /props print null rather than a default that was
    // never served.
    std::string kv_precision;
    // The KV stream as served (--llama-kv-resident, docs/campaigns/kv-streaming-design.md):
    // the resident budget in MiB, whether the card's attention takes paged K/V at start,
    // and the state the stream is in. /props reads this, so a refused or inert flag is
    // visible before a request.
    struct KvServed {
        int  resident_mib   = 0;
        int  decode_mib     = 0;
        bool paged_fa       = false;   // the card took a paged FLASH_ATTN_EXT at the start probe
        bool requested      = false;   // --llama-kv-resident was given with a budget
    } kv_stream;
    // The model may open a think block with the angle-bracket or the
    // square-bracket tag as well as the Qwen tag: set by the llama engine
    // for the Mistral Small 24B family (Cydonia 24B, Magistral tunes). The
    // Qwens keep the Qwen tag alone, so an answer of theirs that merely
    // starts with such text stays content.
    ChatDialect dialect;
    // The tiers: the tier the load's admission decision returned, and whether the GGUF
    // or --chat-template-file carried a template. A "runs" start without one serves
    // /v1/completions and answers chat routes with a 400; there is no ChatML guess.
    std::string admission_tier;   // "optimized for", "verified", "runs"; empty on the stub
    // 1.8.1: the context checkpoints of this start, "on", "off" (none asked, or nothing to snapshot)
    // or "off: <reason>" (a q8_0 / q4_0 sliding-window cache on OpenCL); empty on the stub
    std::string checkpoints;
    bool        has_chat_template = true;   // the stub and test fixtures render; the llama load sets it

    SamplerDefaults sampler_defaults;
};

// What the caller does with each emitted piece.
enum class Control {
    Continue,
    Stop,    // a stop sequence matched — finish_reason "stop"
    Cancel,  // the client is gone — abort at the next boundary (§3.7)
};

using TokenCallback = std::function<Control(std::string_view piece, int token_id)>;

enum class FinishReason { Stop, Length, Abort, Loop };

// Why a request ended as Abort. Both sources leave FinishReason::Abort; the
// slot line names the cause, because a SIGTERM was logged as "client gone"
// on the card (DESIGN §3.7). None: the reason was not Abort.
enum class AbortCause { None, ClientGone, StopSignal, Cancelled };

const char* finish_reason_name(FinishReason r);

// One text-to-speech request, in the OpenAI /v1/audio/speech shape minus the
// fields the API refuses (D5): no reference audio ever crosses this seam.
// `voice` is an enrolled name (ModelStatus::voices); the backend resolves it
// to its own server-side profile. `text` is what is spoken, `sampler` the
// request's own sampling (temperature/top_p/top_k/seed/...), applied to the
// backbone's codec-token sampling.
struct SpeechInput {
    std::string text;
    std::string voice;
    SamplerParams sampler;
};

// One embeddings request (POST /v1/embeddings, POST /embeddings): the inputs
// already tokenised by the API -- one id vector per input, in the request's
// order -- and the norm their pooled vectors carry out (-1 none, 0 max-abs,
// 1 taxicab, 2 euclidean, N > 2 the p-norm; llama.cpp's common_embd_normalize
// numbering, resolved from --embd-normalize and the request's own override).
// No sampler rides along: an embeddings request draws no token.
struct EmbeddingInput {
    std::vector<std::vector<int>> prompts;
    int                           normalize = 2;
};

// One input's answer: the vectors the pooling produced, and the token count
// the request's usage is the sum of. A pooled context (mean/cls/last) gives one
// vector per input; pooling `none` gives one per token, which is what
// llama.cpp's own (non-OpenAI) route answers and the OpenAI route refuses.
struct EmbeddingRow {
    std::vector<std::vector<float>> vectors;
    int                             n_tokens = 0;
};

// A request the backend cannot serve because of its own content (an image it
// cannot read or decode, too many or too large images, a prompt that with its
// image tokens exceeds the lane): the handlers answer it with 400, every other
// exception from generate() with 500. Thrown before any token is emitted.
struct InputError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The prompt over the lane, counted with its image tokens: the handlers answer
// it with the text path's context_length_exceeded body (DESIGN §3.8).
struct ContextOverflowError : InputError {
    ContextOverflowError(int prompt_tokens_, int n_ctx_)
        : InputError("prompt over the lane"), prompt_tokens(prompt_tokens_), n_ctx(n_ctx_) {}
    int prompt_tokens;
    int n_ctx;
};

struct GenerationInput {
    // --llama-dory-max-loops: the loop count this request runs at, from its reasoning effort
    // (core/dory.h dory_loops_for_effort). 0: the unit's count (and every request with the flag off).
    int dory_loops = 0;

    // OpenAI image_url parts of this request, in the order their markers appear
    // in `prompt` (`docs/milestone-1.2.0.md §3`). Empty on a text request; the
    // backend's multimodal branch reads the bytes and encodes them.
    std::vector<ImagePart> images;

    std::string   prompt;
    // The request's `cache_prompt` (llama.cpp server's switch, default true):
    // false means this request's prompt is evaluated in full — no prefix
    // reuse and no checkpoint resume. KV kept after the full prefill is still
    // available to a later request that allows reuse.
    bool cache_prompt = true;
    // arcint.priority == "background": preserve the slot's existing KV state,
    // token history, and checkpoints around this turn so background requests
    // (naming, compaction, summaries) never evict an active interactive session.
    bool preserve_kv = false;
    // Optional captured KV snapshot to restore onto the slot before prefix
    // matching (when the slot no longer holds the referenced response's tokens).
    std::shared_ptr<const std::vector<uint8_t>> restore_kv_state;
    std::vector<int>                            restore_kv_tokens;
    // When non-empty, THESE are the prompt and `prompt` is not tokenised
    // (CompletionRequest::prompt_ids; the KLD gate's replay of the reference
    // capture's token windows).
    std::vector<int> prompt_ids;
    // The tokens the API already made of `prompt` (the one tokenisation of the
    // request), so the backend does not tokenise the same text again for its
    // sampler and its count. Empty when nothing counted the text yet; the
    // backend then tokenises it once. `prompt_ids` wins over this.
    std::vector<int> prompt_ids_text;
    SamplerParams sampler;

    // Names of the tools this request declared. A real backend ignores this —
    // the tools already reached the model through the chat template — but the
    // stub backend needs them to synthesise a tool call so the parsing path can
    // be exercised without a GPU.
    std::vector<std::string> tool_names;

    // clean-turns step 2: the declared tools with their schemas, for the
    // tool-call grammar (SamplerParams::tool_grammar). Filled only when the
    // request's calls are parsed at all (tools declared, tool_choice not
    // "none"), so a request whose calls would not be parsed is never
    // constrained either. `parallel_tool_calls` as the request said (OpenAI
    // default true): the grammar then admits more than one call.
    std::vector<ToolSpec> tools;
    bool                  parallel_tool_calls = true;

    // clean-turns: the rendered prompt ended inside a think block, and whether
    // this artifact answers to the wider tag family. The API knows both from the
    // template (Prepared::think_open / dialect); the backend needs
    // them because the mask must engage before the FIRST sample, not after the
    // first emitted piece. SamplerParams::thinking_turn is the request's
    // enable_thinking after the operator default, so llava's answer row never
    // switches in a non-thinking turn.
    bool think_open          = false;
    // ... or right after a block the template closed (ThinkStart::Closed): the
    // tracker then skips a repeated closer at the lead as the split does.
    bool think_closed        = false;
    ChatDialect dialect;

    // The client-liveness probe for this request: false once the peer's
    // connection is gone. Empty when nothing is watched (a direct call to the
    // seam in a test). The routes fill it in from the request's socket before
    // the generation starts, so the backend runs the prepared input itself and
    // nothing copies the prompt or the images to attach a probe. The backend
    // calls it at every batch boundary of a prefill (--prefill-chunk) and at least every 0.5 s
    // of wall time in decode, without writing to the stream, and ends the
    // request as Abort when it says gone (DESIGN §3.7: the phases that write
    // nothing -- a long prompt's prefill, a tool call buffered to the turn's
    // end -- would otherwise not see it).
    std::function<bool()> peer_alive;

    // The process's stop flag (SIGTERM/SIGINT): set while a request runs, the
    // request ends at its next token or batch boundary as Abort. Null when no
    // stop signal exists (a direct call to the seam).
    const std::atomic<bool>* stop = nullptr;

    // Cancel by id (docs/campaigns/feyntalk.md Cancel, W4): the route ORs this
    // flag into the peer_alive closure, so every boundary check the engine
    // already makes sees a cancel exactly as it sees a close; `abort_cause_of`
    // reads it after the stop flag to name the cause. Null when no cancel is
    // possible (a direct call to the seam).
    std::shared_ptr<std::atomic<bool>> cancel;
};

struct GenerationStats {
    // --llama-dory-max-loops: the loop count the request ran at (0: the flag is off) and whether
    // the change from its slot's count made the backend prefill the prompt again
    int    dory_loops        = 0;
    bool   dory_reprefill    = false;
    // the looped 27B (contrib/llama.cpp 0414-0419): the pass count the request ran at; 0 with the
    // switch off or no looped file (ModelStatus::loop_passes says what the context runs either way)
    int    loop_passes       = 0;
    int    prompt_tokens     = 0;
    int    completion_tokens = 0;
    int    cache_hit_tokens  = 0;
    int    draft_proposed    = 0;
    int    draft_accepted    = 0;
    // verify steps (one target decode of [last, drafts...] each): the
    // accepted drafts + steps over steps is the tokens a verify
    int    draft_steps       = 0;
    // loop-guard: what the ladder did in this request. Zero on every request
    // without the switch -- the decode line and the response only print them
    // when they moved.
    int    loop_detections   = 0;
    int    loop_nudges       = 0;
    int    loop_slaps        = 0;
    int    loop_aborts       = 0;
    // loop-guard door: closes by the model's own draw while the door was open,
    // and draws whose top-k candidates held a masked multi-newline token.
    int    loop_self_closes  = 0;
    int    loop_door_masked  = 0;
    // gap 2: draws whose candidates held an end-of-generation id the door
    // removed inside the open block.
    int    loop_door_eog_masked = 0;
    // feyntalk W3.4 context guard: closes forced by the reserve (not by the
    // loop guard), arms that could not force a closer (text-closer family),
    // and the emitted-token index the forced closer took (-1: none).
    int    loop_context_closes    = 0;
    int    loop_context_no_closer = 0;
    int    loop_think_closes      = 0;   // closes forced by the thinking budget
    int    loop_context_token_index = -1;
    // Wall time spent copying the whole model state so a rejected draft can be
    // rolled back. On the stateful path this is the price of speculation.
    // What the prefix cache costs on the way in. It is the same host round-trip
    // that makes speculation unprofitable, paid once per prompt, and it would
    // otherwise hide inside prefill_seconds and be read as prefill being slow.
    double snapshot_seconds = 0.0;
    // Where a decode step actually goes. The graph is only part of it, and the
    // rest was invisible until these existed.
    double decode_forward_seconds = 0.0;   // the language model
    double decode_embed_seconds   = 0.0;   // the embeddings model, once per token
    double decode_sample_seconds  = 0.0;   // logits copy + penalties + argmax
    double decode_emit_seconds    = 0.0;   // detokenize, stop scan, stream out
    // Waiting for the device while the other lane had it. Broken out because it
    // otherwise hides inside whichever phase happened to block, and a decode
    // step that spent 10 ms queueing did not spend 10 ms gathering embeddings.
    double decode_wait_seconds    = 0.0;
    double draft_rollback_seconds = 0.0;
    double draft_verify_seconds   = 0.0;   // the one pass that checks all drafts
    // The propose phase's own cost -- turnstile wait, embed.infer() for the
    // anchor token, and the drafter itself (MTP layer+head, DFlash, or the
    // n-gram drafter) -- previously invisible (M11, DESIGN §7.0.2aa row):
    // nothing timed it, so it fell into the served decode line's "other" on
    // every drafting request.
    double draft_propose_seconds   = 0.0;
    double draft_reforward_seconds = 0.0;  // re-running the accepted prefix after a reject
    double prefill_seconds   = 0.0;
    // Where prefill goes, mirroring the decode breakdown. It existed for decode
    // and not for prefill, which is why a 2026-08-29 profile could account for
    // ~100 us/token of node time against ~445 us/token served and nobody could
    // say where the rest was. Each is net of the turnstile wait, which is its
    // own term.
    double prefill_embed_seconds   = 0.0;   // the embeddings gather, incl. its copy
    double prefill_forward_seconds = 0.0;   // the language model
    double prefill_blocks_seconds  = 0.0;   // KV page allocation
    double prefill_restore_seconds = 0.0;   // cache lookup, restore, row zeroing
    double cache_promote_seconds   = 0.0;   // host tier -> pages, when the hit was tiered
    double prefill_wait_seconds    = 0.0;   // waiting for the device
    double decode_seconds    = 0.0;
    // The host-free loop's first counter: the sampling decisions this request took over a logits row, and how
    // many rows it pulled to the host to take them. A plain decode step is one decision; a verify round is one,
    // and its rows are 1 + the drafts in it. A decision the card answered carries its id and pulls no row, so
    // these two numbers are the transport the loop still pays: a greedy single-lane step without a mask, a
    // penalty or a grammar in its way is 0 rows of 1, and a verify round is every row of its batch. Printed on
    // the decode line; the speech path (audio frames, not text) does not count here.
    int    logits_steps        = 0;   // decisions (plain steps + verify rounds)
    int    logits_rows_pulled  = 0;   // rows copied to the host for them
    int    logits_rows_device  = 0;   // rows whose id came from the card's argmax (ARCINT_GREEDY_DEVICE)
    // What the other lane cost this one: graph executions that had to wait for
    // their turn, and how long they waited (DESIGN.md §4.1). Zero on an idle
    // server, which is how a contended run is told from a solo one. The p95 is
    // over decode steps, because that is the stall a reader feels.
    int    stalled_steps       = 0;
    double stall_total_seconds = 0.0;
    double stall_p95_seconds   = 0.0;
    double stall_max_seconds   = 0.0;

    // Cumulative DFlash2 failures on the lane this request ran on, counted
    // since the lane last loaded (not reset per request): a lane whose
    // drafter keeps disabling itself request after request is a persistently
    // failing head, and that trend is only visible if the counter survives
    // the per-lane re-arm at the next dflash_reset. Zero on a backend with no
    // drafter, or a lane that has never failed.
    int dflash_lane_failures = 0;

    // clean-turns review B4: tool-call grammar desyncs on this request -- the
    // constraint lost sync with the generated text and the rest of the turn
    // ran unconstrained (fail open, so the turn can still end). Zero is the
    // normal value; anything else is printed on the decode line, where the
    // operator looks for the request's own numbers.
    int grammar_desyncs = 0;

    // Inkling's call grammar triggered after a thinking block the think-block
    // tracker did not cover (0 or 1): the grammar is dormant only in the
    // first thinking block of a turn (core/toolgrammar.h, the known limit), so
    // such a trigger may have started inside reasoning. Printed on the decode
    // line when non-zero.
    int grammar_late_think = 0;

    // An aborted request never finished its prefill: the tokens actually
    // prefilled (the `have` growth) in prompt_tokens_prefilled, so the slot
    // line reports what happened instead of the whole prompt. Negative: the
    // prefill ended (or never ran).
    int prompt_tokens_prefilled = -1;
    // Set by the backend when it returns Abort (None otherwise).
    AbortCause abort_cause = AbortCause::None;

    double prefill_rate() const {
        const int n = prompt_tokens_prefilled >= 0 ? prompt_tokens_prefilled : prompt_tokens;
        return prefill_seconds > 0.0 ? n / prefill_seconds : 0.0;
    }
    double decode_rate() const {
        return decode_seconds > 0.0 ? completion_tokens / decode_seconds : 0.0;
    }
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual const ModelStatus& status() const = 0;
    virtual Tokenizer&         tokenizer()    = 0;

    // The prefill-slot-loan's current state, as llama_context_slot_loan_state
    // reports it ("off", "armed", "out", "poisoned", "broken"), for /props and
    // the request-start refusal. The stub and a backend without the loan: "off".
    virtual std::string slot_loan_state() const { return "off"; }

    // The paths taken other than the one a weight's type promises, with how often
    // (ggml_backend_opencl_downgrades, patch 0100), and the weights the card declined at
    // load, placed in host memory (llama_placement_downgrades, patch 0111), for /props.
    // The log carries the same keys as "DOWNGRADE <key>" the first time each occurs.
    // Counts reset with the process. The stub and a backend without them: none.
    virtual std::vector<std::pair<std::string, uint64_t>> downgrades() const { return {}; }

    // --llama-mtp-policy cost's learned per-width round cost table (Strata's
    // log line), for /props; empty when the policy is off. Reads under the
    // context's lock, as slot_loan_state does.
    virtual std::string mtp_cost_table() const { return {}; }

    // The think tags' token ids the artifact's vocabulary holds as one special
    // token, per pair (ThinkBlockIds::open_close_ids), or empty when none. The
    // reasoning split and the sampler's tracker decide those roles by id; a
    // pair with -1 keeps the text behaviour. Filled once at load, not per
    // request.
    virtual ThinkBlockIds think_block_ids(ChatDialect dialect) const {
        (void)dialect;
        return {};
    }

    // Renders a chat request into the model's own prompt format. DESIGN.md §3.7
    // makes the artifact the single source of truth for the template, so this
    // is the backend's job: only it knows which template shipped with the
    // weights. The stub answers with ChatML because it has no artifact.
    virtual std::string render_chat(const ChatRequest& req) const = 0;
    // What the artifact's template can do, in llama.cpp's /props vocabulary:
    // a proxy reads `supports_preserve_reasoning` there to mark a model as
    // reasoning, and a discovering client shows its thinking knob only then.
    // Until 2026-08-30 arcint published nothing here and the fleet's local
    // models came up "non-reasoning" in every client.
    virtual nlohmann::json template_caps() const { return nlohmann::json::object(); }

    // feyntalk W6a (docs/campaigns/feyntalk.md, D4; W6a review findings 2/3):
    // the renderer material. The capability is separate from the material so
    // `/props` never builds the body; the build is lazy (the first GET or the
    // first token-mode request), once and thread-safe, and a material the
    // canonical hash cannot encode leaves the unit servable with token mode off.
    virtual bool renderer_capable() const { return false; }
    // The hash of the material; builds it once on first use (W6 follow-up 3
    // keeps `/props` off this accessor). Empty when the unit is not capable or
    // the build failed. The request's hash check reads it.
    virtual std::string renderer_hash() const { return {}; }
    // The hash of the already-built material, from the cache; empty before the
    // first build, when not capable, or while a build holds the lock (try_lock:
    // `/props` never waits it out). Does NOT build.
    virtual std::string renderer_hash_cached() const { return {}; }
    // The pre-serialized body the endpoint serves, built once with the material
    // and cached; empty when not capable or the build failed.
    virtual const std::string& renderer_material_json() const {
        static const std::string kEmpty;
        return kEmpty;
    }

    // `slot` is the lane this request owns for its whole life (DESIGN.md §4.1).
    // Every piece of mutable execution state — InferRequests, GDN checkpoint
    // rows, the KV block table, the MTP head's own KV — is indexed by it, which
    // is what makes two concurrent sequences independent rather than merely
    // interleaved.
    virtual FinishReason generate(const GenerationInput& in, int slot,
                                  const TokenCallback& on_piece, GenerationStats& stats) = 0;

    // GET /slots (--slots): the KV cells each slot's sequence holds, indexed by
    // the same `slot` index generate() takes. The count is the position of the
    // last cell written for that sequence plus one — the cells the sequence
    // occupies NOW, whether or not a request is running on it: a released slot
    // keeps its sequence until the next request on it clears it.
    //
    // llama-server's /slots has no field for this quantity. Its closest name,
    // n_prompt_tokens_cache, counts the prompt tokens a task REUSED from the
    // cache (code, the llama.cpp tree arcint builds against,
    // tools/server/server-context.cpp:749: stats.n_prompt_cached) — a per-task
    // statistic, not the cells held, so arcint names this one plainly instead of
    // borrowing a name that would mean something else.
    // Cheap by construction: the engine reads it under the same lock /props
    // reads the loan state under (one lookup per sequence, no traversal) and
    // copies the numbers out, so the JSON is built outside the lock. Empty: the
    // backend has nothing to report.
    virtual std::vector<int> kv_positions() const { return {}; }

    // Explicit snapshot capture/restore for a slot's KV sequence state.
    // capture_slot_state succeeds when `slot` currently holds `expected_tokens`
    // (allowing an engine-prepended BOS or a 1-token stop-string tail) and
    // copies the serialized sequence state into `out` and the exact slot token
    // vector into `captured_tokens`.
    // restore_slot_state loads a previously captured state back into `slot`.
    virtual bool capture_slot_state(int slot, const std::vector<int>& expected_tokens,
                                    std::vector<uint8_t>& out,
                                    std::vector<int>& captured_tokens) {
        (void)slot; (void)expected_tokens; (void)out; (void)captured_tokens;
        return false;
    }
    virtual bool restore_slot_state(int slot, const std::vector<int>& tokens,
                                    const std::vector<uint8_t>& state) {
        (void)slot; (void)tokens; (void)state;
        return false;
    }

    // One enrolled voice's waveform for `in.text` (docs/speech-service.md).
    // `slot` is the lane. On success `wav` holds the container's bytes and
    // `error` is empty; on refusal or failure `error` says why and `wav` is
    // untouched. The container is named by the request's response_format
    // (prepare_speech admits only WAV).
    //
    // The default refuses: a backend with no TTS (the stub) says so here; the
    // route has already refused a build without --tts (prepare_speech).
    virtual bool generate_speech(const SpeechInput& in, int slot, std::string& wav,
                                 std::string& error, GenerationStats& stats) {
        (void)in; (void)slot; (void)wav; (void)stats;
        error = "this backend has no TTS";
        return false;
    }

    // One pooled vector per prompt of `in.prompts` (docs/embedding-service.md).
    // `slot` is the lane, as in generate(): the sequence its tokens are decoded
    // on, and the sequence the pooled row is read from. On success `out` holds
    // one EmbeddingRow per prompt, in order, the vectors already normalised by
    // `in.normalize`; on failure `error` says why and `out` is NOT usable -- it
    // is cleared on entry and left partially filled, holding a row for each
    // input that got through before the failure. A caller that gets false must
    // not answer those rows (run_embeddings answers 400 or 500 by the error and
    // drops `rows`).
    //
    // An input the client made too long for the pooling is the client's: an
    // input past the lane throws ContextOverflowError, one that does not fit the
    // micro-batch a mean/cls row needs, or that a non-causal model cannot chunk,
    // throws InputError. Both are the handlers' 400.
    //
    // The lane is left as the language path expects to find it -- no cells, an
    // empty token list, no checkpoints -- on every exit, the refusals included.
    //
    // The default refuses, as generate_speech's does: the route has already
    // refused a start without --embedding (prepare_embeddings), so this is the
    // answer for a caller that reached the seam directly.
    virtual bool embed(const EmbeddingInput& in, int slot, std::vector<EmbeddingRow>& out,
                       std::string& error, GenerationStats& stats) {
        (void)in; (void)slot; (void)out; (void)stats;
        error = "this backend has no embeddings";
        return false;
    }
};

// The stub's trained context: a plausible stand-in (the larger Qwen3 family's),
// so n_ctx_train and the context default have something to differ from.
inline constexpr int kStubNCtxTrain = 262144;

// The prompt's ids without the backend's BOS rule: the explicit id prompt, the
// API's already-made tokens, or one tokenisation of the text. One call per
// request: the API stores `prompt_ids_text` when it counted the text, and the
// backend reuses it for the sampler and the count instead of tokenising again.
inline std::vector<int> prompt_ids_raw(const GenerationInput& in, Tokenizer& tok) {
    if (!in.prompt_ids.empty()) return in.prompt_ids;
    if (!in.prompt_ids_text.empty()) return in.prompt_ids_text;
    return tok.encode(in.prompt);
}

// The stub: no weights, no card, deterministic synthetic output, with a fixed
// identity (id "stub", `served_name` when given) and a plausible trained
// context, so the whole HTTP surface runs in the device-free suites.
// `delay_ms` inserts artificial per-token latency so that cancellation and
// streaming can be observed; zero for the fastest possible round-trip.
// `lane_ctx`: named lanes' caps (--lane-ctx), by slot; generation on a lane
// stops at its cap. Empty: every slot at n_ctx.
// `prefill_ubatches`: how many ubatches the simulated prefill takes, so the
// prefill's cancellation boundaries (a gone client, a stop signal) are on the
// tested path. 1 keeps the immediate prefill it always had.
// `cfg`: the start's own configuration, so the stub publishes what the unit
// asked for -- the embeddings mode, its pooling and the vector width its
// deterministic vectors have (DESIGN.md §4: the stub serves the whole surface,
// and a route's refusal is a served configuration, not a missing model). Null
// outside a server (a test that only needs the generation seam).
struct Config;
std::unique_ptr<Backend> make_stub_backend(int n_ctx, int delay_ms = 0,
                                           const std::string& served_name = {},
                                           const std::vector<int>& lane_ctx = {},
                                           const SamplerDefaults& sampler = {},
                                           int prefill_ubatches = 1,
                                           const nlohmann::json& renderer_material = {},
                                           const Config* cfg = nullptr);

#ifdef ARCINT_LLAMA
// The libllama executor (ggml OpenCL), the GGUF in --gguf.
struct Config;
std::unique_ptr<Backend> make_llama_backend(const Config& cfg, int n_ctx);
#endif

}  // namespace lgc
