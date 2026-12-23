#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "config.h"
#include "core/toolcall.h"
#include "exec/backend.h"
#include "exec/embd_normalize.h"
#include "util/log.h"
#include "util/utf8.h"

namespace lgc {
namespace {

// The stub's fixed identity (its plausible trained context is backend.h's
// kStubNCtxTrain).
constexpr const char* kStubId = "stub";

// The width of the stub's embedding vectors: wide enough that a norm, a
// dimension assertion and a base64 round trip all have something to say about,
// narrow enough that a device-free suite's JSON stays readable.
constexpr int kStubNEmbd = 16;

// ---------------------------------------------------------------- tokenizer
//
// A reversible, deterministic splitter — emphatically not a BPE. Token counts
// will differ from the real tokenizer (the llama engine uses the GGUF's own,
// DESIGN.md §3.7), which is why the stub claims no real context numbers.
class StubTokenizer final : public Tokenizer {
public:
    StubTokenizer() {
        // Id 0 is EOS and decodes to nothing.
        pieces_.emplace_back("");
        ids_.emplace("", 0);
    }

    std::vector<int> encode(std::string_view text) override {
        std::vector<int> out;
        size_t           i = 0;
        while (i < text.size()) {
            const size_t start = i;
            if (is_word_byte(text[i])) {
                while (i < text.size() && is_word_byte(text[i])) ++i;
            } else {
                ++i;
            }
            out.push_back(intern(text.substr(start, i - start)));
        }
        return out;
    }

    std::string decode(const std::vector<int>& ids) override {
        std::string out;
        for (int id : ids) out += decode_one(id);
        return out;
    }

    std::string decode_one(int id) override {
        std::lock_guard<std::mutex> guard(mutex_);
        if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) return {};
        return pieces_[static_cast<size_t>(id)];
    }

    int eos_id() const override { return 0; }

    int vocab_size() const override { return static_cast<int>(pieces_.size()); }

private:
    // Letters, digits, underscore and every non-ASCII byte glue together; each
    // remaining ASCII byte stands alone. Concatenating the pieces reproduces the
    // input byte for byte, which is the only property the rest of the engine
    // relies on at M0.
    static bool is_word_byte(char c) {
        const unsigned char b = static_cast<unsigned char>(c);
        if (b >= 0x80) return true;
        return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') ||
               b == '_';
    }

    int intern(std::string_view piece) {
        std::lock_guard<std::mutex> guard(mutex_);
        const std::string           key(piece);
        auto                        it = ids_.find(key);
        if (it != ids_.end()) return it->second;

        const int id = static_cast<int>(pieces_.size());
        pieces_.push_back(key);
        ids_.emplace(key, id);
        return id;
    }

    std::mutex                             mutex_;
    std::vector<std::string>               pieces_;
    std::unordered_map<std::string, int>   ids_;
};

// ------------------------------------------------------------------ backend
class StubBackend final : public Backend {
public:
    StubBackend(int n_ctx, int delay_ms, const std::string& served_name,
                const std::vector<int>& lane_ctx, const SamplerDefaults& sampler,
                int prefill_ubatches, const nlohmann::json& renderer_material,
                const Config* cfg)
        : delay_ms_(delay_ms), prefill_ubatches_(std::max(1, prefill_ubatches)), lane_ctx_(lane_ctx),
          renderer_material_(renderer_material) {
        status_.id               = kStubId;
        status_.served_id        = served_name.empty() ? std::string(kStubId) : served_name;
        status_.n_ctx_train      = kStubNCtxTrain;
        status_.loaded           = true;
        status_.stub             = true;
        status_.n_ctx            = n_ctx;
        status_.mtp_enabled      = false;
        status_.weights_bytes    = 0;
        status_.sampler_defaults = sampler;
        // The embeddings surface (DESIGN.md §4: the stub serves the whole
        // surface, so the shape suites run on any host). What the stub
        // publishes is what the start asked for: the mode, and the pooling the
        // flag named. Without --pooling it publishes "none", which is where
        // llama.cpp lands when a GGUF carries no pooling key of its own
        // (llama-context.cpp's UNSPECIFIED -> hparams -> NONE) -- the stub has
        // no metadata to fall back to, and a pooling it invented would let the
        // OpenAI route's refusal go untested.
        status_.n_embd    = kStubNEmbd;
        status_.embedding = cfg != nullptr && cfg->embedding;
        if (status_.embedding) status_.pooling = (cfg->pooling.empty() ? "none" : cfg->pooling);
    }

    const ModelStatus& status() const override { return status_; }
    Tokenizer&         tokenizer() override { return tokenizer_; }

    std::string render_chat(const ChatRequest& req) const override {
        return render_chatml_stub(req);
    }
    // W6a's test seam: the stub loads no artifact, so its material is empty by
    // default (the endpoint answers 404). A fixture that needs to exercise the
    // token-mode hash checks injects a synthetic bundle here; it is never built
    // from a vocabulary, and the production stub never has one. The synthetic
    // bundle is already built, so the capability/hash accessors read it; the
    // serialized body is cached on the first GET (W6a review finding 3).
    bool renderer_capable() const override {
        return renderer_material_.is_object() && renderer_material_.contains("hash") &&
               renderer_material_["hash"].is_string();
    }
    std::string renderer_hash() const override {
        return renderer_capable() ? renderer_material_["hash"].get<std::string>() : std::string();
    }
    // The stub's synthetic material is already built, so the cached read and
    // the build-capable read are the same; the W6 follow-up's try_lock semantics
    // live in the llama backend.
    std::string renderer_hash_cached() const override { return renderer_hash(); }
    const std::string& renderer_material_json() const override {
        if (!renderer_capable()) {
            static const std::string kEmpty;
            return kEmpty;
        }
        if (!renderer_json_built_) {
            renderer_material_json_ = renderer_material_.dump();
            renderer_json_built_   = true;
        }
        return renderer_material_json_;
    }

    // The lane index is real here too: the stub has no per-lane state to index
    // with it, but it does have to prove the plumbing — the concurrency gates
    // (two lanes, cancellation of one, admission of a third) run against this
    // backend in CI, where there is no card.
    FinishReason generate(const GenerationInput& in, int slot, const TokenCallback& on_piece,
                          GenerationStats& stats) override {
        using clock = std::chrono::steady_clock;
        // a named lane stops at its own cap (--lane-ctx)
        const int n_ctx = lane_ctx_.empty()
                              ? status_.n_ctx
                              : lane_ctx_[static_cast<size_t>(std::clamp(slot, 0, static_cast<int>(lane_ctx_.size()) - 1))];

        const auto prefill_start = clock::now();
        const auto prompt_ids    = prompt_ids_raw(in, tokenizer_);
        stats.prompt_tokens      = static_cast<int>(prompt_ids.size());

        // Save slot state when preserve_kv is requested (background priority),
        // restoring it on exit regardless of finish reason.
        const bool       preserve = in.preserve_kv && slot >= 0;
        int              saved_cells = 0;
        std::vector<int> saved_tokens;
        if (preserve) {
            std::lock_guard<std::mutex> guard(kv_mutex_);
            if (static_cast<size_t>(slot) < kv_cells_.size())
                saved_cells = kv_cells_[static_cast<size_t>(slot)];
            if (static_cast<size_t>(slot) < slot_tokens_.size())
                saved_tokens = slot_tokens_[static_cast<size_t>(slot)];
        }
        struct PreserveGuard {
            const StubBackend* self;
            int                slot;
            bool               active;
            int                cells;
            std::vector<int>   tokens;
            ~PreserveGuard() {
                if (!active) return;
                self->note_cells(slot, cells);
                self->note_tokens(slot, tokens);
            }
        } preserve_guard{this, slot, preserve, saved_cells, std::move(saved_tokens)};

        // Restore captured KV state when provided and the slot doesn't already match.
        bool restored_snapshot = false;
        if (!preserve && in.cache_prompt && in.restore_kv_state && !in.restore_kv_state->empty() &&
            !in.restore_kv_tokens.empty()) {
            restored_snapshot = restore_slot_state(slot, in.restore_kv_tokens, *in.restore_kv_state);
        }

        // Stub has no real KV cache (existing tests expect cached_tokens == 0 on
        // normal turns); report cache_hit_tokens only when a snapshot was explicitly
        // restored onto this slot so snapshot restore is observable without a GPU.
        if (restored_snapshot && slot >= 0) {
            std::lock_guard<std::mutex> guard(kv_mutex_);
            if (static_cast<size_t>(slot) < slot_tokens_.size()) {
                const auto& have = slot_tokens_[static_cast<size_t>(slot)];
                size_t common = 0;
                const size_t lim = std::min(have.size(), prompt_ids.size());
                while (common < lim && have[common] == prompt_ids[common]) ++common;
                if (common == prompt_ids.size() && common > 0) --common;
                stats.cache_hit_tokens = static_cast<int>(common);
            }
        }

        // GET /slots reads the cells a slot's sequence holds; the stub has no
        // KV, but it keeps the count its own loop implies, so the field is
        // testable without a card.
        std::vector<int> live_tokens = prompt_ids;
        note_cells(slot, stats.prompt_tokens);
        note_tokens(slot, live_tokens);
        // The prefill in its ubatches, as the real backend's loop: one cancel
        // check a boundary, so a gone client or a stop signal is seen there
        // and not only when the first token fails to write (DESIGN §3.7).
        for (int u = 0; u < prefill_ubatches_; ++u) {
            if (abort_requested(in)) {
                // the prefill stopped after `u` of its ubatches: report what it
                // prefilled, not the whole prompt, and which source ended it
                stats.prompt_tokens_prefilled =
                    static_cast<int>(stats.prompt_tokens) * u / prefill_ubatches_;
                stats.abort_cause   = cause(in);
                stats.prefill_seconds =
                    std::chrono::duration<double>(clock::now() - prefill_start).count();
                return FinishReason::Abort;
            }
        }
        stats.prefill_seconds =
            std::chrono::duration<double>(clock::now() - prefill_start).count();

        const std::string reply = synthesise(in, stats.prompt_tokens);
        const auto        ids   = tokenizer_.encode(reply);

        const auto decode_start = clock::now();
        FinishReason reason     = FinishReason::Stop;

        for (int id : ids) {
            // A stop signal or a gone client ends the request at the token
            // boundary, and the slot is free at once. Checked every token: the
            // stub has no step cost worth throttling.
            if (abort_requested(in)) {
                stats.abort_cause = cause(in);
                reason = FinishReason::Abort;
                break;
            }
            if (in.sampler.max_tokens >= 0 &&
                stats.completion_tokens >= in.sampler.max_tokens) {
                reason = FinishReason::Length;
                break;
            }
            if (n_ctx > 0 &&
                stats.prompt_tokens + stats.completion_tokens >= n_ctx) {
                reason = FinishReason::Length;
                break;
            }

            if (delay_ms_ > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
            }

            const std::string piece = tokenizer_.decode_one(id);
            ++stats.completion_tokens;
            live_tokens.push_back(id);
            note_cells(slot, stats.prompt_tokens + stats.completion_tokens);
            note_tokens(slot, live_tokens);

            // A byte-level detokenizer routinely hands out half of a multi-byte
            // code point. Splitting multi-byte pieces here keeps the streaming
            // hold-back path (§3.7) on the tested path rather than the hoped-for
            // one.
            const Control c = utf8::count_codepoints(piece) < piece.size()
                                  ? emit_split(piece, id, on_piece)
                                  : on_piece(piece, id);
            if (c == Control::Stop) {
                reason = FinishReason::Stop;
                break;
            }
            if (c == Control::Cancel) {
                stats.abort_cause = AbortCause::ClientGone;   // the write failed
                reason = FinishReason::Abort;
                break;
            }
        }

        stats.decode_seconds = std::chrono::duration<double>(clock::now() - decode_start).count();
        return reason;
    }

    // The stub loads no model and no projector: the route's own refusal has
    // already fired for a build without --tts (prepare_speech), so this is the
    // belt-and-braces answer for a caller that reached the seam directly.
    bool generate_speech(const SpeechInput&, int, std::string&, std::string& error,
                         GenerationStats&) override {
        error = "this backend has no TTS: the stub loads no model";
        return false;
    }

    // A deterministic stand-in for a model's pooled vector, so the whole
    // embeddings surface -- the shapes, the refusals, the norms, the base64
    // round trip -- is testable with no model and no card. The same ids give
    // the same floats, different ids different ones; nothing here is a
    // embedding of anything, and the vector width is the stub's own.
    //
    // Two properties of the real backend are modelled because a route test can
    // see them: an input past the lane is the client's 400 (the llama backend
    // throws ContextOverflowError for it), and the lane is left EMPTY -- the
    // stub's `cells` are 0 afterwards, as the real lane's are, so /slots cannot
    // show an embedding request's cells and the next request on the lane starts
    // from position 0 (exec/backend_llama.cpp, LaneGuard in embed()).
    bool embed(const EmbeddingInput& in, int slot, std::vector<EmbeddingRow>& out,
               std::string& error, GenerationStats& stats) override {
        if (!status_.embedding) {
            error = "this backend has no embeddings: the stub serves them with --embedding";
            return false;
        }
        const int cap = lane_ctx_.empty()
                            ? status_.n_ctx
                            : lane_ctx_[static_cast<size_t>(std::clamp(slot, 0, static_cast<int>(lane_ctx_.size()) - 1))];
        const bool pooled = status_.pooling != "none";
        out.clear();
        out.reserve(in.prompts.size());
        note_cells(slot, 0);   // entered empty
        for (const std::vector<int>& ids : in.prompts) {
            if (cap > 0 && static_cast<int>(ids.size()) > cap)
                throw ContextOverflowError(static_cast<int>(ids.size()), cap);
            EmbeddingRow row;
            row.n_tokens = static_cast<int>(ids.size());
            if (pooled) {
                // one vector for the whole input, as a pooled context gives
                row.vectors.push_back(embd_normalize(stub_vector(ids), in.normalize));
            } else {
                // pooling none: one vector per token, which is what llama.cpp's
                // own route answers and the OpenAI route refuses
                for (int id : ids) row.vectors.push_back(stub_vector({id}));
            }
            stats.prompt_tokens += row.n_tokens;
            out.push_back(std::move(row));
        }
        note_cells(slot, 0);   // and left empty: no cells, nothing to inherit
        return true;
    }

private:
    // The two cancellation sources, one check: the process's stop flag, then
    // the client's connection (the probe peeks the socket and writes nothing).
    static bool abort_requested(const GenerationInput& in) {
        if (in.stop != nullptr && in.stop->load(std::memory_order_relaxed)) return true;
        // The route ORs the cancel flag into peer_alive; reading it here too
        // makes the stub's own boundary the same check as the real backend's.
        if (in.cancel && in.cancel->load(std::memory_order_relaxed)) return true;
        return in.peer_alive && !in.peer_alive();
    }

    // Which source ended it: the stop flag first, then the cancel flag, then
    // the closed peer (the campaign's naming order).
    static AbortCause cause(const GenerationInput& in) {
        if (in.stop != nullptr && in.stop->load(std::memory_order_relaxed))
            return AbortCause::StopSignal;
        if (in.cancel && in.cancel->load(std::memory_order_relaxed)) return AbortCause::Cancelled;
        return AbortCause::ClientGone;
    }

    static Control emit_split(const std::string& piece, int id, const TokenCallback& on_piece) {
        const size_t cut = piece.size() / 2;
        const Control first = on_piece(std::string_view(piece).substr(0, cut), id);
        if (first != Control::Continue) return first;
        // The tail of ONE token carries no id. This is deliberately the OTHER
        // side from StopMatcher: the stop matcher keeps the id with the LAST
        // part of a held stop string (stop.cpp take()), while the stub announces
        // the token on the FIRST part here — the token event precedes the
        // token's bytes on the stub's own split, and the shadow's split bytes
        // still reach the UTF-8 hold-back. One callback with the id is one token
        // event either way. Qualifier (W6 D3 edge c): on the engine path a
        // stop-string hold can emit a token's first part with -1 and its id with
        // the last part, so there the token event follows some of that token's
        // bytes; the token is still announced once, and the turn-end
        // shadow == decode(tokens) equality is unaffected.
        return on_piece(std::string_view(piece).substr(cut), -1);
    }

    std::string synthesise(const GenerationInput& in, int prompt_tokens) const {
        std::string out = log::format(
            "arcint stub backend \xc2\xb7 no model loaded \xc2\xb7 %s (%s)\n"
            "prompt %d tokens, sampler %s. Gr\xc3\xbc\xc3\x9f""e aus der Werkstatt.",
            status_.served_id.c_str(), kStubId, prompt_tokens,
            in.sampler.greedy() ? "greedy"
                                : log::format("temp %.2f", in.sampler.temperature).c_str());

        // A four-byte code point, deliberately surrounded by ASCII so the
        // tokenizer hands it out as its own piece and emit_split() tears it in
        // half. Without one, nothing in the HTTP path ever exercises the
        // streaming hold-back against a full-width sequence — the rest of this
        // reply is two-byte Latin-1 supplement at most.
        out += " \xf0\x9f\xa7\xa9";

        if (!in.tool_names.empty()) {
            // The one spelling of the call tags (core/toolcall.h); the emitted
            // bytes are unchanged.
            out += '\n';
            out.append(tool_call_tags().open);
            out += "\n{\"name\": \"";
            out += in.tool_names.front();
            out += "\", \"arguments\": {}}\n";
            out.append(tool_call_tags().close);
        }
        return out;
    }

    // The stub's vector: a hash of the ids spread over the stub's width. No
    // component is zero (a zero vector would normalise to zero and hide a
    // normaliser that never ran), and every value is inside [-1, 1), so the
    // norms differ by the norm asked for and not by the input's scale.
    static std::vector<float> stub_vector(const std::vector<int>& ids) {
        uint32_t h = 2166136261u;   // FNV-1a over the ids
        for (int id : ids) {
            h ^= static_cast<uint32_t>(id);
            h *= 16777619u;
        }
        std::vector<float> v(static_cast<size_t>(kStubNEmbd));
        for (int j = 0; j < kStubNEmbd; ++j) {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;   // xorshift32: one cheap step per component
            double u = static_cast<double>(h) / 2147483648.0 - 1.0;
            if (u == 0.0) u = 0.5;
            v[static_cast<size_t>(j)] = static_cast<float>(u);
        }
        return v;
    }

    // The cells each slot's sequence holds, as generate()'s loop implies them:
    // the prompt's, plus one per decoded token. Held after the request ends —
    // the same shape the engine's KV has, where a released slot keeps its
    // sequence until the next request on it clears it.
    void note_cells(int slot, int cells) const {
        std::lock_guard<std::mutex> guard(kv_mutex_);
        if (slot < 0) return;
        if (kv_cells_.size() <= static_cast<size_t>(slot))
            kv_cells_.resize(static_cast<size_t>(slot) + 1, 0);
        kv_cells_[static_cast<size_t>(slot)] = cells;
    }

    void note_tokens(int slot, const std::vector<int>& tokens) const {
        std::lock_guard<std::mutex> guard(kv_mutex_);
        if (slot < 0) return;
        if (slot_tokens_.size() <= static_cast<size_t>(slot))
            slot_tokens_.resize(static_cast<size_t>(slot) + 1);
        slot_tokens_[static_cast<size_t>(slot)] = tokens;
    }

    std::vector<int> kv_positions() const override {
        std::lock_guard<std::mutex> guard(kv_mutex_);
        return kv_cells_;
    }

    bool capture_slot_state(int slot, const std::vector<int>& expected_tokens,
                            std::vector<uint8_t>& out,
                            std::vector<int>& captured_tokens) override {
        std::lock_guard<std::mutex> guard(kv_mutex_);
        if (slot < 0 || static_cast<size_t>(slot) >= slot_tokens_.size()) return false;
        const auto& have = slot_tokens_[static_cast<size_t>(slot)];
        if (expected_tokens.empty() || have.empty()) return false;
        const size_t cmp_len = std::min(have.size(), expected_tokens.size());
        const size_t min_len = expected_tokens.size() > 1 ? expected_tokens.size() - 1 : expected_tokens.size();
        if (have.size() < min_len) return false;
        if (!std::equal(expected_tokens.begin(),
                        expected_tokens.begin() + static_cast<long>(cmp_len),
                        have.begin())) {
            return false;
        }
        // Synthetic stub KV blob: 4-byte magic "STKV" + raw int32 token ids.
        out.resize(4 + have.size() * sizeof(int32_t));
        out[0] = 'S'; out[1] = 'T'; out[2] = 'K'; out[3] = 'V';
        for (size_t i = 0; i < have.size(); ++i) {
            const int32_t v = static_cast<int32_t>(have[i]);
            std::memcpy(out.data() + 4 + i * sizeof(int32_t), &v, sizeof(int32_t));
        }
        captured_tokens = have;
        return true;
    }

    bool restore_slot_state(int slot, const std::vector<int>& tokens,
                            const std::vector<uint8_t>& state) override {
        std::lock_guard<std::mutex> guard(kv_mutex_);
        if (slot < 0 || tokens.empty() || state.size() < 4) return false;
        if (state[0] != 'S' || state[1] != 'T' || state[2] != 'K' || state[3] != 'V') return false;
        if (state.size() != 4 + tokens.size() * sizeof(int32_t)) return false;
        if (slot_tokens_.size() <= static_cast<size_t>(slot))
            slot_tokens_.resize(static_cast<size_t>(slot) + 1);
        if (kv_cells_.size() <= static_cast<size_t>(slot))
            kv_cells_.resize(static_cast<size_t>(slot) + 1, 0);
        slot_tokens_[static_cast<size_t>(slot)] = tokens;
        kv_cells_[static_cast<size_t>(slot)]    = static_cast<int>(tokens.size());
        return true;
    }

    int           delay_ms_ = 0;
    int           prefill_ubatches_ = 1;
    std::vector<int> lane_ctx_;   // --lane-ctx, by slot
    nlohmann::json renderer_material_;   // W6a test seam; empty in production
    mutable bool   renderer_json_built_ = false;
    mutable std::string renderer_material_json_;
    ModelStatus   status_;
    StubTokenizer tokenizer_;
    mutable std::mutex kv_mutex_;
    mutable std::vector<int> kv_cells_;   // by slot (the engine's sequence index)
    mutable std::vector<std::vector<int>> slot_tokens_;
};

}  // namespace

const char* finish_reason_name(FinishReason r) {
    switch (r) {
        case FinishReason::Stop:   return "stop";
        case FinishReason::Length: return "length";
        case FinishReason::Abort:  return "abort";
        case FinishReason::Loop:   return "loop";
    }
    return "stop";
}

std::unique_ptr<Backend> make_stub_backend(int n_ctx, int delay_ms, const std::string& served_name,
                                           const std::vector<int>& lane_ctx,
                                           const SamplerDefaults& sampler,
                                           int prefill_ubatches,
                                           const nlohmann::json& renderer_material,
                                           const Config* cfg) {
    return std::make_unique<StubBackend>(n_ctx, delay_ms, served_name, lane_ctx, sampler,
                                         prefill_ubatches, renderer_material, cfg);
}

}  // namespace lgc
