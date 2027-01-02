#include "api/handlers.h"

#include <stdexcept>
#include <optional>
#include <functional>
#include <cstdint>
#include <limits>
#include <string_view>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <set>

#include "api/error.h"
#include "api/generate.h"
#include "api/raw_trace.h"
#include "api/metrics.h"
#include "api/renderer.h"
#include "api/request_id.h"
#include "api/responses_state.h"
#include "build_info.h"
#include "core/stop.h"
#include "core/admission.h"
#include "core/neutrino2.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "util/log.h"
#include "util/text.h"
#include "util/utf8.h"

namespace lgc::api {

double decode_other_seconds(const GenerationStats& stats) {
    return stats.decode_seconds - stats.decode_forward_seconds - stats.decode_embed_seconds -
           stats.decode_sample_seconds - stats.decode_emit_seconds - stats.decode_wait_seconds -
           stats.draft_verify_seconds - stats.draft_propose_seconds;
}

bool prompt_ends_inside_think_block(std::string_view prompt, ChatDialect dialect) {
    if (dialect.neutral()) return false;   // the neutral dialect has no text tags
    // Built on think_tag_pairs(), the one table the split and the sampler's mask
    // read, so no marker is written out here. The opener ends the prompt with or
    // without one line break after it: the Qwen3.x templates write the break,
    // Qwen4-35B-A3B's ends on the opener itself. An opener that already ends in a
    // newline (Gemma 4's) is the prompt's end as it stands.
    for (const auto& [open, close] : think_tag_pairs(dialect)) {
        if (prompt.ends_with(open)) return true;
        if (!open.ends_with('\n') && prompt.ends_with(open + "\n")) return true;
    }
    return false;
}

bool prompt_ends_after_think_block(std::string_view prompt, ChatDialect dialect) {
    if (dialect.neutral()) return false;   // ids only, and the rendered prompt carries no text tag
    // Inkling and Muse Glimmer end every message block with a shared closer;
    // a prompt that ends there did not end after a think block.
    if (dialect.inkling() || dialect.muse_glimmer()) return false;
    // The layout after the closer is the template's, not part of the tag.
    while (!prompt.empty() && (prompt.back() == '\n' || prompt.back() == ' ')) prompt.remove_suffix(1);
    for (const auto& [open, close] : think_tag_pairs(dialect)) {
        if (prompt.ends_with(close)) return true;
    }
    return false;
}

// The decode line's conditional terms, extracted from log_stats (review B4
// follow-up) so the stats wiring is unit-testable at the struct level: the
// value decode_suffix_for returns is the one that lands on the line.
std::string decode_suffix_for(const GenerationStats& stats) {
    std::string decode_suffix;
    if (stats.decode_seconds > 0.0) {
        const double other = decode_other_seconds(stats);
        decode_suffix = log::format(
            " | graph %.2f s, embed %.2f s, sample %.2f s, emit %.2f s, wait %.2f s, "
            "other %.2f s",
            stats.decode_forward_seconds, stats.decode_embed_seconds,
            stats.decode_sample_seconds, stats.decode_emit_seconds,
            stats.decode_wait_seconds, other);
        // The rows the loop still pulls to the host, and the ones it does not: the decision a card's argmax
        // answered carries the id and leaves the row where it was computed. Zero of N is the fast path; a
        // verify round is one step and 1 + drafts rows. Printed on every request whose decode took a decision
        // over a row, so a later arm can assert zero from the line instead of inferring it; a path that counts
        // nothing (the speech path, the stub) keeps the line it had.
        if (stats.logits_steps > 0) {
            decode_suffix += log::format(" | rows pulled %d of %d steps (%d from the card)",
                                         stats.logits_rows_pulled, stats.logits_steps,
                                         stats.logits_rows_device);
        }
    }
    // Printed whenever a subtracted term is non-zero, not only when a draft was
    // proposed: propose time accrues on every paged drafting cycle, so a request
    // that proposed nothing would otherwise subtract a term it never shows.
    if (stats.draft_proposed > 0 || stats.draft_propose_seconds > 0.0) {
        decode_suffix += log::format(
            " | draft accept %.1f%% (%d/%d), propose %.2f s, verify %.2f s, re-forward %.2f s, "
            "rollback %.2f s",
            stats.draft_proposed > 0 ? 100.0 * stats.draft_accepted / stats.draft_proposed : 0.0,
            stats.draft_accepted,
            stats.draft_proposed, stats.draft_propose_seconds, stats.draft_verify_seconds,
            stats.draft_reforward_seconds, stats.draft_rollback_seconds);
        // the acceptance length: the tokens a verify emits on average
        if (stats.draft_steps > 0)
            decode_suffix += log::format(", %d verifies (%.2f tokens a verify)", stats.draft_steps,
                                         static_cast<double>(stats.draft_accepted + stats.draft_steps) / stats.draft_steps);
    }
    // Visible even on a request that drafted nothing at all: a lane whose
    // drafter is currently off (disabled by an earlier failure, re-armed only
    // at the next request) proposes zero drafts and would otherwise vanish
    // from this line entirely.
    if (stats.dflash_lane_failures > 0) {
        decode_suffix +=
            log::format(" | dflash lane failures %d (cumulative)", stats.dflash_lane_failures);
    }
    // Tool-call grammar desyncs, review B4: the constraint lost sync with the
    // text and the rest of the request ran unconstrained (fail open, so the
    // turn can still end). Printed only when non-zero, as the drafting terms,
    // so a request without a broken constraint keeps the line it always had.
    if (stats.grammar_desyncs > 0) {
        decode_suffix +=
            log::format(" | grammar desync %d (turn unconstrained after desync)", stats.grammar_desyncs);
    }
    // Inkling: the call grammar triggered after a later thinking block opened
    // (core/toolgrammar.h, the known limit's audit). Only when it happened.
    if (stats.grammar_late_think > 0) {
        decode_suffix += log::format(" | grammar after a later think block %d", stats.grammar_late_think);
    }
    // What the other lane cost this one. Printed only when it happened, so a
    // single-stream run's line is the line it always was, and a p95 rather than
    // a mean because one long stall inside many short steps is exactly what a
    // mean hides (DESIGN.md §4.1).
    if (stats.stalled_steps > 0) {
        decode_suffix += log::format(" | stall p95 %.0f ms max %.0f ms (%d step%s, %.2f s total)",
                                     1000.0 * stats.stall_p95_seconds,
                                     1000.0 * stats.stall_max_seconds, stats.stalled_steps,
                                     stats.stalled_steps == 1 ? "" : "s",
                                     stats.stall_total_seconds);
    }
    // the looped 27B (contrib/llama.cpp 0414-0422): the pass count this request's loop ran at, on
    // the decode line where the answer's own cost is named. Printed only when it is set, so a
    // request to any other model keeps the line it always had, and once per request however many
    // arms answered it (the count is set before the arms dispatch, backend_llama.cpp).
    if (stats.loop_passes > 0) decode_suffix += log::format(" | loop passes %d", stats.loop_passes);
    // loop-guard: the ladder's counters, printed only when one moved, so a
    // request without the switch keeps exactly the line it always had.
    if (loop_guard_moved(stats)) {
        decode_suffix += log::format(" | loop guard: detected %d, nudged %d, slapped %d, aborted %d, "
                                     "self-closed %d, door masked %d, door EOG masked %d",
                                     stats.loop_detections, stats.loop_nudges, stats.loop_slaps,
                                     stats.loop_aborts, stats.loop_self_closes, stats.loop_door_masked,
                                     stats.loop_door_eog_masked);
    }
    // feyntalk W3.4: the context guard's close is its own event, not a
    // loop-guard rung; named on the same line, only when it moved.
    if (stats.loop_context_closes || stats.loop_context_no_closer) {
        decode_suffix += log::format(" | context guard: closed %d, no closer %d",
                                     stats.loop_context_closes, stats.loop_context_no_closer);
    }
    if (stats.loop_think_closes) {
        decode_suffix += log::format(" | thinking budget: closed %d", stats.loop_think_closes);
    }
    return decode_suffix;
}

// A plain json: the response body is one, so an ordered_json here cannot make
// the key order on the wire anything but alphabetical. Order is therefore not
// a contract -- the object's seven keys and their values are (see the handler
// tests, which read the serialized response and the stream's finish frame).
nlohmann::json loop_guard_json(const GenerationStats& stats) {
    return nlohmann::json{{"detections", stats.loop_detections},
                {"nudges", stats.loop_nudges},
                {"slaps", stats.loop_slaps},
                {"aborts", stats.loop_aborts},
                {"self_closes", stats.loop_self_closes},
                {"door_masked", stats.loop_door_masked},
                {"door_eog_masked", stats.loop_door_eog_masked},
                // feyntalk W3.4: not a ladder rung -- the context guard's own
                // counter, and the arms that had no closer id to force.
                {"context_closes", stats.loop_context_closes},
                {"context_no_closer", stats.loop_context_no_closer},
                {"think_closes", stats.loop_think_closes}};
}

namespace {

using json = nlohmann::json;

// `with_index` adds the per-call index. A streaming delta requires it (the
// official OpenAI SDKs model ChoiceDeltaToolCall.index as a required int, and
// reject a chunk without it); a non-streaming message does not carry it.
json tool_calls_json(const std::vector<ToolCall>& calls, bool with_index) {
    json out = json::array();
    for (size_t i = 0; i < calls.size(); ++i) {
        const ToolCall& c = calls[i];
        json            entry{{"id", c.id},
                              {"type", "function"},
                              {"function", {{"name", c.name}, {"arguments", c.arguments}}}};
        if (with_index) entry["index"] = static_cast<int>(i);
        out.push_back(std::move(entry));
    }
    return out;
}

// Effective context: --n-ctx wins, else the model's trained length, else the
// backend's. Zero means "unknown", and an unknown context cannot be enforced —
// which is why the stub is given one explicitly.
int effective_n_ctx(const Context& ctx) { return ctx.backend->status().n_ctx; }

bool sse_send(const SseWriter& write, const json& payload) {
    std::string frame = "data: ";
    frame += dump_json(payload);
    frame += "\n\n";
    return write(frame);
}

}  // namespace

// -------------------------------------------------------------------- slots
SlotPool::SlotPool(int count)
    : busy_(static_cast<size_t>(std::max(1, count)), false),
      rid_(static_cast<size_t>(std::max(1, count))) {}

SlotPool::Lease& SlotPool::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        if (pool_ != nullptr && index_ >= 0) pool_->release(index_);
        pool_        = other.pool_;
        index_       = other.index_;
        other.pool_  = nullptr;
        other.index_ = -1;
    }
    return *this;
}

SlotPool::Lease::~Lease() {
    if (pool_ != nullptr && index_ >= 0) pool_->release(index_);
}

SlotPool::Lease SlotPool::acquire_for(double timeout_seconds, std::string_view request_id,
                                      bool prefer_back) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto some_free = [this] {
        return std::find(busy_.begin(), busy_.end(), false) != busy_.end();
    };
    if (!some_free()) {
        if (timeout_seconds <= 0.0) return Lease();
        ++waiting_;
        const bool got = cv_.wait_for(
            lock, std::chrono::duration<double>(timeout_seconds), some_free);
        --waiting_;
        if (!got) return Lease();
    }

    int index = -1;
    if (prefer_back) {
        for (int i = static_cast<int>(busy_.size()) - 1; i >= 0; --i) {
            if (!busy_[static_cast<size_t>(i)]) {
                index = i;
                break;
            }
        }
    } else {
        const auto it = std::find(busy_.begin(), busy_.end(), false);
        index         = static_cast<int>(it - busy_.begin());
    }
    busy_[static_cast<size_t>(index)] = true;
    // Bound while still under mutex_, in the same act as marking the slot busy:
    // there is no window in which a slot is busy and carries the previous
    // request's id.
    rid_[static_cast<size_t>(index)].assign(request_id);
    return Lease(this, index);
}

SlotPool::Lease SlotPool::try_acquire(int index, std::string_view request_id) {
    // Continuation affinity: one look, never a wait and never another index.
    // Falling back is the caller's job (acquire_slot).
    std::lock_guard<std::mutex> guard(mutex_);
    if (index < 0 || static_cast<size_t>(index) >= busy_.size() || busy_[static_cast<size_t>(index)])
        return Lease();
    busy_[static_cast<size_t>(index)] = true;
    rid_[static_cast<size_t>(index)].assign(request_id);
    return Lease(this, index);
}

void SlotPool::release(int index) {
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (index >= 0 && static_cast<size_t>(index) < busy_.size()) {
            busy_[static_cast<size_t>(index)] = false;
            // The id belongs to the request, not to the slot: cleared with the
            // lease, so a finished request is never still reported.
            rid_[static_cast<size_t>(index)].clear();
        }
    }
    cv_.notify_one();
}

int SlotPool::total() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return static_cast<int>(busy_.size());
}

int SlotPool::free() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return static_cast<int>(std::count(busy_.begin(), busy_.end(), false));
}

int SlotPool::queue_depth() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return waiting_;
}

std::vector<SlotPool::State> SlotPool::snapshot() const {
    // Two vectors of trivial state copied out; no allocation beyond the result.
    // Everything that costs more than that — the lane names, the backend's cell
    // counts, the JSON — happens outside this lock (see api/slots.cpp).
    std::lock_guard<std::mutex> guard(mutex_);
    std::vector<State>          out;
    out.reserve(busy_.size());
    for (size_t i = 0; i < busy_.size(); ++i)
        out.push_back(State{static_cast<int>(i), static_cast<bool>(busy_[i]), rid_[i]});
    return out;
}

// ------------------------------------------------------------- admission
std::optional<HttpResult> acquire_slot(const Context& ctx, SlotPool::Lease& out,
                                       std::string_view request_id, bool prefer_back) {
    // under named lanes every request is admitted on its lane's own pool
    if (!ctx.lanes.empty()) throw std::logic_error("acquire_slot without a lane under named lanes");
    const double timeout = ctx.cfg != nullptr ? ctx.cfg->queue_timeout_s : 0.0;
    out = ctx.slots->acquire_for(timeout, request_id, prefer_back);
    if (out.index() >= 0) return std::nullopt;

    // Not "server busy": the numbers that say how many lanes there are and
    // how many are free (the body's slots object carries them).
    std::string why =
        log::format("all %d lane%s are busy", ctx.slots->total(),
                    ctx.slots->total() == 1 ? "" : "s");
    why += timeout > 0.0
               ? log::format("; waited %.1f s. Retry, or raise --parallel with the memory to "
                             "back it.", timeout)
               : "; no lane came free. Retry, raise --queue-timeout to wait, or raise "
                 "--parallel with the memory to back it.";

    json body = error_body(why, "server_error", "no_slot_available");
    body["slots"] = {{"total", ctx.slots->total()},
                     {"free", ctx.slots->free()},
                     {"queue_depth", ctx.slots->queue_depth()},
                     {"queue_timeout_s", timeout}};
    return HttpResult{503, std::move(body)};
}

// ------------------------------------------------------------- named lanes
std::vector<Lane> make_lanes(const Config& cfg, std::vector<std::unique_ptr<SlotPool>>& pools) {
    std::vector<Lane> lanes;
    if (!cfg.named_lanes()) return lanes;
    for (size_t i = 0; i < cfg.lane_names.size() && i < cfg.lane_ctx.size(); ++i) {
        pools.push_back(std::make_unique<SlotPool>(1));
        lanes.push_back(Lane{cfg.lane_names[i], cfg.lane_ctx[i], static_cast<int>(i), pools.back().get()});
    }
    return lanes;
}

std::optional<HttpResult> resolve_lane(const Context& ctx, const std::string& model, int& lane) {
    lane = -1;
    if (ctx.lanes.empty()) return std::nullopt;
    for (size_t i = 0; i < ctx.lanes.size(); ++i) {
        if (ctx.lanes[i].name == model) {
            lane = static_cast<int>(i);
            return std::nullopt;
        }
    }
    // No name, or the artifact's own: the first lane. Every lane serves that
    // artifact, and a client that took the canonical id from /v1/models
    // should land where an unnamed request does, not on a 404.
    if (model.empty() || model == ctx.backend->status().id) {
        lane = 0;
        return std::nullopt;
    }
    std::string served;
    for (const Lane& l : ctx.lanes) served += (served.empty() ? "" : ", ") + l.name;
    return HttpResult{404, error_body(log::format("The model '%s' does not exist: this server's lanes are %s "
                                                  "(the model field picks the lane)",
                                                  model.c_str(), served.c_str()),
                                      "invalid_request_error", "model_not_found", "model")};
}

int lane_n_ctx(const Context& ctx, int lane) {
    if (lane >= 0 && static_cast<size_t>(lane) < ctx.lanes.size()) return ctx.lanes[static_cast<size_t>(lane)].n_ctx;
    return effective_n_ctx(ctx);
}

namespace {

// Every lane's admission state, for /health and the 503
json lanes_json(const Context& ctx) {
    json out = json::array();
    for (const Lane& l : ctx.lanes) {
        out.push_back(json{{"name", l.name},
                           {"n_ctx", l.n_ctx},
                           {"slots_total", l.pool->total()},
                           {"slots_free", l.pool->free()},
                           {"queue_depth", l.pool->queue_depth()}});
    }
    return out;
}

int slots_total(const Context& ctx) {
    if (ctx.lanes.empty()) return ctx.slots->total();
    int n = 0;
    for (const Lane& l : ctx.lanes) n += l.pool->total();
    return n;
}

int slots_free(const Context& ctx) {
    if (ctx.lanes.empty()) return ctx.slots->free();
    int n = 0;
    for (const Lane& l : ctx.lanes) n += l.pool->free();
    return n;
}

int queue_depth(const Context& ctx) {
    if (ctx.lanes.empty()) return ctx.slots->queue_depth();
    int n = 0;
    for (const Lane& l : ctx.lanes) n += l.pool->queue_depth();
    return n;
}

}  // namespace

std::optional<HttpResult> acquire_slot(const Context& ctx, int lane, SlotPool::Lease& out, int& slot,
                                       int affinity_slot, std::string_view request_id,
                                       bool prefer_back) {
    if (lane < 0 || static_cast<size_t>(lane) >= ctx.lanes.size()) {
        // A continuation first tries the slot the referenced response ran on,
        // without waiting; a refusal there falls back to the ordinary acquire
        // (docs/campaigns/feyntalk.md State: "then falls back").
        if (affinity_slot >= 0) {
            out = ctx.slots->try_acquire(affinity_slot, request_id);
            if (out.index() >= 0) {
                slot = out.index();
                return std::nullopt;
            }
        }
        auto err = acquire_slot(ctx, out, request_id, prefer_back);
        slot     = out.index();
        return err;
    }
    // The lane's own pool: a busy lane waits (--queue-timeout) or is refused
    // by itself, and another lane is never taken instead (a lane is a memory
    // reservation of its own size, DESIGN §4.3)
    const Lane&  l       = ctx.lanes[static_cast<size_t>(lane)];
    const double timeout = ctx.cfg != nullptr ? ctx.cfg->queue_timeout_s : 0.0;
    // The named lane's pool has one lease; its sequence is what the entry
    // records, so the affinity look is index 0 of that pool.
    if (affinity_slot >= 0) {
        out = l.pool->try_acquire(0, request_id);
        if (out.index() >= 0) {
            slot = l.seq;
            return std::nullopt;
        }
    }
    out                  = l.pool->acquire_for(timeout, request_id);
    slot                 = out.index() >= 0 ? l.seq : -1;
    if (out.index() >= 0) return std::nullopt;

    std::string why = log::format("lane '%s' (n_ctx %d) is busy", l.name.c_str(), l.n_ctx);
    why += timeout > 0.0 ? log::format("; waited %.1f s. Retry, or use another lane's name if its "
                                       "context suits the request.", timeout)
                         : "; no wait configured. Retry, raise --queue-timeout to wait, or use another "
                           "lane's name if its context suits the request.";
    json body     = error_body(why, "server_error", "no_slot_available");
    body["slots"] = {{"lane", l.name},
                     {"total", l.pool->total()},
                     {"free", l.pool->free()},
                     {"queue_depth", l.pool->queue_depth()},
                     {"queue_timeout_s", timeout}};
    body["lanes"]          = lanes_json(ctx);   // as /health has them
    return HttpResult{503, std::move(body)};
}

// ----------------------------------------------------------------- /health
json health(const Context& ctx) {
    const ModelStatus& st = ctx.backend->status();
    json h = json{{"status", st.loaded ? "ok" : "loading"},
                {"model", st.served_id},
                {"loaded", st.loaded},
                {"stub", st.stub},
                {"slots_free", slots_free(ctx)},
                {"slots_total", slots_total(ctx)},
                {"queue_depth", queue_depth(ctx)}};
    // named lanes: each lane's own counts (the totals above sum them)
    if (!ctx.lanes.empty()) h["lanes"] = lanes_json(ctx);
    return h;
}

// ------------------------------------------------------------------ /props
json props(const Context& ctx) {
    const ModelStatus&    st  = ctx.backend->status();
    const Config&         cfg = *ctx.cfg;
    const SamplerDefaults sd  = st.sampler_defaults;

    // `id` is what this endpoint is called; `canonical_id` is which artifact is
    // behind it. They differ only under --served-model-name, and both are
    // always present so a rename never costs identity.
    json model = {{"id", st.served_id},
                  {"canonical_id", st.id},
                  {"served_model_name", cfg.served_model_name.empty()
                                            ? json(nullptr)
                                            : json(cfg.served_model_name)},
                  {"quant", st.quant.empty() ? json(nullptr) : json(st.quant)},
                  {"loaded", st.loaded},
                  {"stub", st.stub},
                  {"n_ctx", st.n_ctx}};

    // Which names a request may put in its `model` field. Both of these are
    // recognised; anything else is served anyway and noted at -v, because one
    // process serves exactly one model and there is nothing else it could mean.
    // Said out loud rather than left to be inferred from the list. Named lanes
    // (§4.2, amended 2026-10-07) make the field binding: each lane's name
    // picks it, the canonical id (and an empty name) the first lane, and any
    // other name is a 404.
    json answers_to = json::array();
    if (ctx.lanes.empty()) {
        answers_to.push_back(st.served_id);
    } else {
        for (const Lane& l : ctx.lanes) answers_to.push_back(l.name);
    }
    if (std::find(answers_to.begin(), answers_to.end(), json(st.id)) == answers_to.end()) answers_to.push_back(st.id);
    model["answers_to"]             = std::move(answers_to);
    model["enforces_model_field"]   = !ctx.lanes.empty();

    // Zero means "the backend reports nothing" (the stub): null says that; 0
    // would be a lie.
    auto maybe_int = [](int v) { return v > 0 ? json(v) : json(nullptr); };
    auto maybe_str = [](const std::string& v) { return v.empty() ? json(nullptr) : json(v); };
    model["architecture"]  = maybe_str(st.arch);
    model["n_ctx_train"]   = maybe_int(st.n_ctx_train);
    model["n_layer"]       = maybe_int(st.n_layer);
    model["weights_bytes"] = st.weights_bytes > 0 ? json(st.weights_bytes) : json(nullptr);
    // The embeddings surface's two model facts: the width of a served vector
    // and the pooling the context runs (read off the loaded context, so it is
    // the artifact's metadata resolved through --pooling). Null on a unit that
    // publishes neither, as the other model fields do.
    model["n_embd"]        = maybe_int(st.n_embd);
    model["pooling"]       = maybe_str(st.pooling);

    json p = json{
        {"model", std::move(model)},
        // 1.8.1: the admission decision, "optimized for" / "verified" / "runs" (null on the stub)
        {"admission_tier", st.admission_tier.empty() ? json(nullptr) : json(st.admission_tier)},
        // 1.8.1: whether this start keeps context checkpoints, and why not (null on the stub)
        {"checkpoints", st.checkpoints.empty() ? json(nullptr) : json(st.checkpoints)},
        {"chat_template", {{"present", st.has_chat_template}}},
        {"chat_template_caps", ctx.backend->template_caps()},
        // feyntalk W6a (docs/campaigns/feyntalk.md, D4; review findings 1/3):
        // the capability, not the material. "ready" means token mode serves and
        // the endpoint can build the body; the hash is the cached one from the
        // first build (the first GET or token request), never computed here.
        {"token_mode", api::renderer_ready(ctx) ? "ready" : "off"},
        {"renderer_hash", [&]() {
             const std::string h = api::renderer_hash(ctx);
             return h.empty() ? json(nullptr) : json(h);
         }()},
        // What is actually served, not a Config default the load path may
        // never have read. `kv_dtype` comes off ModelStatus, which the llama
        // backend fills from --llama-kv (config.h's llama_kv_dtype); the stub
        // leaves it empty on purpose, which is what lets this print null
        // instead of guessing.
        // cache_prompt (llama.cpp server's switch) is served on both completion
        // routes: false evaluates a request's prompt in full, reusing no prefix
        // and resuming no checkpoint. Named here so a client can see it supported.
        {"cache", {{"kv_dtype", st.kv_precision.empty() ? json(nullptr) : json(st.kv_precision)},
                   {"cache_prompt", "supported (default true; false evaluates the prompt in full)"}}},
        // The KV stream (0119-0122, docs/campaigns/kv-streaming-design.md): what was asked
        // and what the card's start probe answered. `requested` false is off; `paged_fa`
        // false with requested true can only be seen under the red switch, because the
        // start refuses that combination.
        {"kv_stream", {{"requested", st.kv_stream.requested},
                       {"resident_mib", st.kv_stream.resident_mib},
                       {"decode_mib", st.kv_stream.decode_mib},
                       {"paged_fa", st.kv_stream.paged_fa}}},
        // The prefill-slot-loan's live state, so a refused request ("state is
        // out/poisoned/broken") is explained here. "off": no loan configured (the
        // default), "armed": the cache set one up at load, "out": lent right now.
        {"slot_loan", {{"state", ctx.backend->slot_loan_state()}}},
        // Paths other than the one a weight's type promises, since the process
        // started: an empty array is "none seen", not "none possible".
        {"downgrades", [&] {
             json arr = json::array();
             for (const auto& d : ctx.backend->downgrades()) arr.push_back({{"key", d.first}, {"count", d.second}});
             return arr;
         }()},
        {"mtp", {{"requested", std::string(cfg.llama_mtp > 0 ? "on" : "off")},
                 {"enabled", st.mtp_enabled},
                 // --llama-mtp-policy: the width rule the serving path runs, and
                 // the table it has learned so far (null when the policy is off).
                 // Section 5.2's "/props reports the policy and the learned table".
                 {"policy", std::string(cfg.llama_mtp_policy ? "cost" : "off")},
                 // --llama-mtp-depth-max: the active draft cutoff in tokens, 0
                 // for none (concept-mining item 6, src/exec/spec_depth.h). A
                 // turn that decodes slower/differently past a depth is
                 // explained here.
                 {"depth_max", cfg.llama_mtp_depth_max},
                 {"cost_table", [&]() {
                      const std::string t = ctx.backend->mtp_cost_table();
                      return t.empty() ? json(nullptr) : json(t);
                  }()}}},
        {"dflash", {{"requested", std::string(cfg.llama_dflash_on() ? "on" : "off")},
                    {"enabled", st.dflash_enabled},
                    // the drafter's own count: --llama-dflash capped by its trained block
                    {"drafts", st.dflash_drafts > 0 ? json(st.dflash_drafts) : json(nullptr)},
                    // which driver serves the GGUF: "dflash2", or "dspark" for Inkling 2's Markov drafter
                    {"kind", st.dflash_kind.empty() ? json(nullptr) : json(st.dflash_kind)}}},
        // A Dory model (looped nGPT, core/dory.h): the loop count and the recurrent KV mode that SERVE,
        // each with where it came from ("flag", "gguf", or "default" for an absent key), and the
        // physical block count against the layers executed (model.n_layer is the weights' count).
        // Null on every other model.
        {"dory", [&]() {
             if (!st.dory_present) return json(nullptr);
             const bool d2 = st.dory.arch == "dory2";
             const std::string arch_out = d2 ? "dory2" : (st.arch.empty() ? "dory" : st.arch);
             json j = json{{"arch", arch_out},
                           {"loops", st.dory.loops},
                           {"loops_source", st.dory.loops_source},
                           {"recurrent_kv", st.dory.kv_mode},
                           {"recurrent_kv_source", st.dory.kv_source},
                           {"physical_layers", st.dory.physical_layers},
                           {"executed_layers", st.dory.executed_layers},
                           // the KV cache layers libllama built, counted from its graph at load
                           {"kv_cache_layers", st.dory.kv_layers},
                           // --llama-dory-max-loops: the most loops a request may run (0: off, every request
                           // runs "loops"); with it on, the effort -> loops map ("unset" is a request
                           // that names no effort: the unit's default effort's count, else "loops").
                           // "executed_layers" stays what a request at the unit's own count executes.
                           // /v1/completions has no effort: it runs the unit's count.
                           {"max_loops", st.dory.max_loops},
                           // dory2 only: GDP recurrent+conv state layers per loop (23/34/45/56).
                           // null on dory1.
                           {"gdp_state_layers", d2 ? json(st.dory.gdp_state_layers) : json(nullptr)},
                           {"loop_draft", st.dory_loop_draft},
                           {"loop_draft_loops", st.dory_loop_draft > 0 ? json(st.dory_loop_draft_loops) : json(nullptr)},
                           {"effort_loops", [&]() {
                                if (st.dory.max_loops <= 0) return json(nullptr);
                                json m = json::object();
                                // "unset": the unit's default effort's count when --chat-template-kwarg
                                // reasoning_effort=... is set, else --llama-dory-loops
                                std::string unit_effort;
                                for (const auto& [k, text] : cfg.chat_template_kwarg_defaults) {
                                    if (k != "reasoning_effort") continue;
                                    const json v = json::parse(text, nullptr, /*allow_exceptions=*/false);
                                    if (v.is_string()) unit_effort = v.get<std::string>();
                                }
                                const auto& map = d2 ? dory2_effort_map(st.dory.loops, st.dory.max_loops, unit_effort)
                                                     : dory_effort_map(st.dory.loops, st.dory.max_loops, unit_effort);
                                for (const auto& [e, n] : map) m[e] = n;
                                return m;
                            }()}};
             return j;
         }()},
        // The looped 27B (arch qwen35_loop, contrib/llama.cpp 0414-0422): the pass count the context
        // runs, what the file allows (loop.max_passes), what its cache rows cover and what it was
        // trained at. null for every other model. The count belongs to the context and lives as long
        // as the process: a request cannot ask for another one, and the switch is opt-in, so a
        // `passes` of 1 with `switch` 0 is a looped file served unlooped.
        {"qwen35_loop", [&]() {
             if (!st.loop_present) return json(nullptr);
             return json{{"passes", st.loop_passes},
                         {"max_passes", st.loop_passes_max},
                         {"reserved_passes", st.loop_passes_reserved},
                         {"file_passes", st.loop_passes_file},
                         // the recurrent rows the reserve costs each sequence: blocks + (reserved - 1)
                         // * (loop.end - loop.start), so T = 4 on a file that allows 8 pays 8 passes
                         // of memory until LLAMA_QWEN35_LOOP_PASSES says otherwise
                         {"state_rows", st.loop_state_rows},
                         {"switch", cfg.llama_qwen35_loop_passes}};
         }()},
        // Nanbeige 4.3 3B (arch 'nanbeige', the pin's looped trunk, contrib/llama.cpp 0618): the
        // loops the file declares, the physical blocks, the KV layers they imply (block_count *
        // loops, one slot per execution layer) and the norm flag the graph runs. Null for every
        // other model.
        {"nanbeige", [&]() {
             if (!st.nanbeige_present) return json(nullptr);
             return json{{"loops", st.nanbeige_loops},
                         {"physical_blocks", st.nanbeige_block_count},
                         {"kv_cache_layers", st.nanbeige_kv_layers},
                         {"skip_loop_final_norm", st.nanbeige_skip_norm}};
         }()},
        // Neutrino-2 (arch 'inkling2_loop' with fv51=true, contrib/llama.cpp 0616/0617): the fv51
        // flag, the loop geometry the file declares, the KV (execution) layers they imply (the
        // prelude and coda once, the core once per pass - 48 for the bundled file, core/neutrino2.h),
        // the sliding-window / full-attention split of those layers, the window the SWA layers keep
        // and the model's default thinking budget (the reference server's effort-scaled table at
        // medium). Null for every other model.
        {"neutrino2", [&]() {
             if (!st.neutrino2_present) return json(nullptr);
             return json{{"fv51", true},
                         {"block_count", st.neutrino2_block_count},
                         {"loop_start", st.neutrino2_loop_start},
                         {"loop_end", st.neutrino2_loop_end},
                         {"loop_passes", st.neutrino2_loop_passes},
                         {"kv_cache_layers", st.neutrino2_kv_layers},
                         {"swa_layers", st.neutrino2_swa_layers},
                         {"full_layers", st.neutrino2_full_layers},
                         {"swa_window", st.neutrino2_swa_window},
                         {"thinking_budget_default", st.neutrino2_think_budget}};
         }()},
        // The unit's --chat-template-kwarg defaults, next to the sampler's: the
        // typed enable_thinking and every generic key, as the value a request
        // that does not carry the key gets. An empty object when none was given.
        {"chat_template_kwargs_default", [&]() {
             json d = json::object();
             if (cfg.think_default) d["enable_thinking"] = *cfg.think_default;
             for (const auto& [k, text] : cfg.chat_template_kwarg_defaults) {
                 json v = json::parse(text, nullptr, /*allow_exceptions=*/false);
                 if (!v.is_discarded()) d[k] = std::move(v);
             }
             return d;
         }()},
        {"sampler_defaults",
         {{"temperature", sd.temperature},
          {"top_p", sd.top_p},
          {"top_k", sd.top_k},
          {"min_p", sd.min_p},
          {"repetition_penalty", sd.repetition_penalty},
          {"presence_penalty", sd.presence_penalty},
          // The row a thinking-off request starts from, null for each field
          // the operator did not set (it then falls back to the normal row
          // above). "configured" is false when no --nothink-* flag was given:
          // then every request gets the normal row, byte-identically to before.
          {"nothink",
           {{"configured", sd.nothink_row},
            {"temperature", sd.nothink_temperature ? json(*sd.nothink_temperature) : json(nullptr)},
            {"top_p", sd.nothink_top_p ? json(*sd.nothink_top_p) : json(nullptr)},
            {"top_k", sd.nothink_top_k ? json(*sd.nothink_top_k) : json(nullptr)},
            {"min_p", sd.nothink_min_p ? json(*sd.nothink_min_p) : json(nullptr)},
            {"presence_penalty",
             sd.nothink_presence_penalty ? json(*sd.nothink_presence_penalty) : json(nullptr)}}},
          // clean-turns: whether the think-block mask is on for requests that
          // send nothing. /props says what the server is running with, so a
          // turn that ends differently than yesterday's is explained here.
          {"think_eog_mask", sd.think_eog_mask},
          // feyntalk W3.4: the context guard's reserve in tokens; 0 is off.
          {"think_ctx_reserve", sd.think_ctx_reserve},
          {"think_budget", sd.think_budget},
          {"tool_grammar", sd.tool_grammar},
          // loop-guard: the served switch and its thresholds, so a turn that
          // ends differently than yesterday's is explained here.
          {"loop_guard",
           {{"mode", loop_guard_name(sd.loop_guard)},
            {"match", loop_guard_match_name(sd.loop_guard_match)},
            {"window", sd.loop_guard_window},
            {"threshold", sd.loop_guard_threshold},
            {"grace", sd.loop_guard_grace},
            {"door_grace", sd.loop_guard_door_grace}}},
          // llava: the answer row after the think block; null is "not set", so
          // an operator can tell the switch off from a value that happens to
          // equal the thinking row's.
          {"answer",
           {{"temperature", sd.answer_temperature ? json(*sd.answer_temperature) : json(nullptr)},
            {"top_p", sd.answer_top_p ? json(*sd.answer_top_p) : json(nullptr)},
            {"top_k", sd.answer_top_k ? json(*sd.answer_top_k) : json(nullptr)},
            {"min_p", sd.answer_min_p ? json(*sd.answer_min_p) : json(nullptr)},
            {"presence_penalty",
             sd.answer_presence_penalty ? json(*sd.answer_presence_penalty) : json(nullptr)},
            {"frequency_penalty",
             sd.answer_frequency_penalty ? json(*sd.answer_frequency_penalty) : json(nullptr)}}},
          {"provenance", sd.provenance}}},
        {"slots",
         {{"total", slots_total(ctx)},
          {"queue_timeout_s", cfg.queue_timeout_s}}},
        // 1.8.1: libllama's accounting of what this process placed (bytes), against the card's
        // memory, and the spill guard's verdict beside it. `card` is the figure allocations come
        // out of: the driver's xe region total ("driver") or OpenCL's global size ("opencl", a
        // logged fallback). Host-resident bytes by design are listed, never the reason for a refusal.
        {"device_memory",
         {{"weights", st.mem_device_weights},
          {"context", st.mem_device_context},
          {"compute", st.mem_device_compute},
          {"host", st.mem_host},
          {"host_banks", st.mem_host_banks},
          {"expert_cache", st.mem_cache_device},
          {"draft", st.mem_draft_device},
          {"process_unlisted", st.mem_unlisted},
          {"card", st.mem_card},
#ifdef ARCINT_LLAMA_SYCL
          {"card_source", st.mem_card_from_driver ? "driver" : "level_zero"},
#else
          {"card_source", st.mem_card_from_driver ? "driver" : "opencl"},
#endif
          {"driver_used", st.mem_used_known ? json(st.mem_driver_used) : json(nullptr)},
          {"process_vram0", st.mem_process_vram0},
          {"other_clients", st.mem_other_clients},
          {"growth_margin", st.mem_growth_margin},
          {"verdict",
           {{"state", st.mem_spill_verdict},
            {"fits", st.mem_spill_fits},
            {"refused", st.mem_spill_refused},
            {"fit_n_ctx", st.mem_fit_n_ctx},
            {"fit_cache_mib", st.mem_fit_cache_flag_mib},
            {"fit_cache_bytes", st.mem_fit_cache},
            {"worst_card", st.mem_worst_card}}},
          {"cards", [&] {
               json arr = json::array();
               for (const auto& c : st.mem_cards) {
                   arr.push_back(json{{"total", c.total}, {"weights", c.weights}, {"context", c.context},
                                      {"compute", c.compute}, {"cache", c.cache}, {"draft", c.draft},
                                      {"other", c.other}, {"unlisted", c.unlisted},
#ifdef ARCINT_LLAMA_SYCL
                                      {"card_source", c.driver ? "driver" : "level_zero"},
#else
                                      {"card_source", c.driver ? "driver" : "opencl"},
#endif
                                      {"fits", c.fits}, {"fit_n_ctx", c.fit_n_ctx},
                                      {"fit_cache_mib", c.fit_cache_flag_mib},
                                      {"fit_cache_bytes", c.fit_cache}, {"state", c.verdict}});
               }
               return arr;
           }()}}},
        // DESIGN.md §3.7: the turn-end tool-call cut the server runs with; the
        // routes apply it per request at the end of a generation.
        {"tool_call_cut", cfg.tool_call_cut},
        {"build",
         {{"version", ARCINT_VERSION},
          {"git", ARCINT_GIT_SHA},
          {"type", ARCINT_BUILD_TYPE},
          {"compiler", ARCINT_COMPILER},
          // a red-case build option compiled in (CMakeLists.txt): empty in a served build; the
          // packaging refuses a binary that carries one (contrib/packaging/arcint/build-deb.sh)
          {"red_case", [] {
               json a = json::array();
#ifdef ARCINT_ASSUME_KV_VIEW_WRITES
               a.push_back("ARCINT_ASSUME_KV_VIEW_WRITES: RED-CASE BUILD, q8_0 / q4_0 sliding-window checkpoints "
                           "restored without the view-write patch; not for serving");
#endif
               return a;
           }()}}},
        // The multimodal/audio presence: the backbone, the projector and its
        // own halves (libmtmd's cap), the served TTS flag and the enrolled-voice
        // count (names not required on /props by D5; GET /v1/audio/voices
        // carries them). All describe what this server actually loaded.
        {"multimodal",
         {{"backbone_loaded", st.loaded && !st.stub},
          {"mmproj_loaded", st.mmproj_loaded},
          {"vision", st.mmproj_vision},
          {"audio", st.mmproj_audio}}},
        {"tts", st.tts},
        {"voices", static_cast<int>(st.voices.size())},
        // The embeddings mode as served (docs/embedding-service.md): the gate
        // the routes read, the pooling the context runs and the norm its
        // vectors carry out. `normalize` is the flag's value because that is
        // what a request gets when it does not override it with its own
        // embd_normalize; the pooling comes off the model status, as the model
        // fields above do.
        {"embedding", {{"enabled", st.embedding},
                       {"pooling", st.pooling.empty() ? json(nullptr) : json(st.pooling)},
                       {"normalize", cfg.embd_normalize}}},
        {"endpoints",
         json::array({"/health", "/props", "/v1/chat/completions", "/v1/completions",
                      "/v1/responses", "/v1/responses/{id}/cancel",
                      "/v1/responses/snapshots", "/v1/responses/{id}/snapshot",
                      "/v1/models", "/v1/audio/speech", "/v1/audio/voices",
                      "/v1/embeddings", "/embeddings",
                      "/tokenize", "/detokenize"})}};
    // --metrics adds GET /metrics, so it is named here only when it is served.
    if (cfg.metrics) p["endpoints"].push_back("/metrics");
    // --slots adds GET /slots, same rule: the list says what this process serves.
    if (cfg.slots) p["endpoints"].push_back("/slots");
    // The Responses store's live state (docs/campaigns/feyntalk.md State):
    // what it retains now, and the limits that bound it. A process without a
    // store (a test seam) says null rather than a zero that would read as empty.
    if (ctx.responses) {
        const auto limits = ctx.responses->limits();
        p["responses"] = {{"entries", ctx.responses->entries()},
                          {"snapshots", ctx.responses->snapshot_count()},
                          {"bytes", ctx.responses->bytes()},
                          {"limit_entries", limits.entries},
                          {"limit_bytes", limits.bytes},
                          {"limit_ttl_s", limits.ttl_s},
                          {"persist_dir", !cfg.responses_dir.empty()}};
    } else {
        p["responses"] = nullptr;
    }
    if (!ctx.lanes.empty()) {
        json lanes = json::array();
        for (const Lane& l : ctx.lanes) lanes.push_back(json{{"name", l.name}, {"n_ctx", l.n_ctx}, {"seq", l.seq}});
        p["lanes"] = std::move(lanes);
    }
    return p;
}

// ------------------------------------------------------------- /v1/models
json models(const Context& ctx) {
    // One process serves one model (§2). The list has one entry (one per
    // named lane) so that OpenAI clients which probe this endpoint keep
    // working.
    //
    // It carries the context length because this is the only place a
    // discovering proxy looks: it reads n_ctx (among a few spellings) from
    // the model object here and asks /props for nothing but the template
    // capabilities. A context published on /props alone reaches no client,
    // and a client with no context falls back to its own default against a
    // server configured for 262144. `n_ctx` is what this process is
    // actually running with; `n_ctx_train` is the artifact's ceiling, so a
    // caller can see both and tell them apart.
    //
    // Named lanes (§4.2, amended 2026-10-07): one entry per lane name, with
    // that lane's context, so a proxy sees the subagent lane at its size.
    const ModelStatus& st = ctx.backend->status();
    auto maybe_int = [](int v) { return v > 0 ? json(v) : json(nullptr); };
    auto entry     = [&](const std::string& id, int n_ctx, int lanes) {
        json e{{"id", id},
               {"object", "model"},
               {"owned_by", "arcint"},
               {"n_ctx", maybe_int(n_ctx)},
               {"n_ctx_train", maybe_int(st.n_ctx_train)},
               {"quant", st.quant.empty() ? json(nullptr) : json(st.quant)},
               // the embedding vector's width and its pooling: a client that
               // discovers what it can ask this model for reads them here, as
               // it reads n_ctx (docs/embedding-service.md)
               {"n_embd", maybe_int(st.n_embd)},
               {"pooling", st.pooling.empty() ? json(nullptr) : json(st.pooling)},
               {"lanes", lanes}};
        // The artifact this endpoint actually serves, which --served-model-name
        // may have renamed. Always present, so a rename never hides identity.
        e["canonical_id"] = st.id;
        return e;
    };
    json data = json::array();
    if (ctx.lanes.empty()) {
        data.push_back(entry(st.served_id, st.n_ctx, ctx.slots->total()));
    } else {
        for (const Lane& l : ctx.lanes) data.push_back(entry(l.name, l.n_ctx, l.pool->total()));
    }
    return json{{"object", "list"}, {"data", std::move(data)}};
}

// -------------------------------------------------------- /v1/audio/voices
json voices(const Context& ctx) {
    // The enrolled names only, never a path or bytes (D5). Empty is normal: a
    // server without --tts, or one whose profiles directory has no enabled
    // entries yet. The list is a probe, not an admission gate.
    json names = json::array();
    for (const std::string& v : ctx.backend->status().voices) names.push_back(v);
    return json{{"voices", std::move(names)}};
}

// ---------------------------------------------------------------- prepare
namespace {

// The template render as an answer. Only the exception a template raises for
// its own failure is the request's 400: the vendored minja rethrows every
// std::exception raised while rendering as a located std::runtime_error at two
// sites - Expression::evaluate and TemplateNode::render in
// third_party/minja/minja.hpp (re-check both on a minja bump) - so a value the
// template cannot use (a nlohmann type_error, an out_of_range) or a message it
// rejects (raise_exception) arrives here as a runtime_error; that includes an
// allocation failure inside the render itself. An engine fault outside the
// render (std::bad_alloc, a std::logic_error from the engine's own helpers) is
// not the client's and is left to propagate to the route's 500.
std::optional<HttpResult> render_template(const Context& ctx, const ChatRequest& req,
                                         std::string& out, std::string_view rid) {
    try {
        out = ctx.backend->render_chat(req);
    } catch (const std::runtime_error& e) {
        log::warn("req", "template render refused: %s%s", e.what(),
                  rid_suffix(rid).c_str());
        return HttpResult{400, invalid_request(log::format(
            "the chat template could not render this request: %s", e.what()))};
    }
    return std::nullopt;
}

// The effort a Neutrino-2 request renders at, as the thinking-budget map's
// input (core/neutrino2.h): the effective level's text, or a numeric effort's
// value as text - effective_reasoning_effort keeps no value for a non-string
// kwarg, and the template takes 0.0-0.99 as a number (chat.cpp stores it in
// chat_template_kwargs). Empty when no effort is stated.
std::string neutrino2_effort_text(const ChatRequest& req) {
    const EffectiveEffort eff = effective_reasoning_effort(req);
    if (!eff.present) return {};
    if (eff.is_string) return eff.level;
    if (req.chat_template_kwargs.is_object()) {
        const auto it = req.chat_template_kwargs.find("reasoning_effort");
        if (it != req.chat_template_kwargs.end() && it->is_number()) return std::to_string(it->get<double>());
    }
    return {};
}

std::optional<HttpResult> finish_prepare(const Context& ctx, int lane, const std::string& prompt,
                                         const SamplerOverrides& overrides,
                                         GenerationInput& input, int& prompt_tokens,
                                         bool nothink = false,
                                         const std::vector<int>& prompt_ids = {},
                                         int known_prompt_tokens = -1,
                                         const std::vector<int>& prompt_ids_text = {},
                                         int model_think_budget = 0) {
    // The row first: a request that resolves to thinking off starts from the
    // operator's non-thinking row when one is configured. The request's own
    // fields apply after this and still win.
    SamplerParams sampler = sampler_from_defaults(ctx.backend->status().sampler_defaults, nothink);
    // Neutrino-2's model default (TQ #460), the lowest precedence of the three:
    // the unit's --think-budget already sits in the defaults above, the request's
    // own think_budget lands through the overrides below. The caller derives it
    // from the request's effort (core/neutrino2.h); 0 - effort none, or nothing
    // derived - leaves the switch as the defaults left it.
    if (model_think_budget > 0 && sampler.think_budget <= 0) sampler.think_budget = model_think_budget;
    if (auto err = sampler_apply(sampler, overrides)) {
        return HttpResult{400, invalid_request(*err)};
    }

    // A token-id prompt is counted as given. A text prompt is tokenised once,
    // here, and the tokens go to the backend (`input.prompt_ids_text`), so its
    // sampler and its count do not tokenise the same text again (audit 15: the
    // request's one tokenisation, one llama_tokenize pass). The W3.5 fit pass
    // already encoded the prompt it served and hands the tokens and the count
    // in (N3), so a drop loop's last encode is not repeated either.
    std::vector<int> text_ids = prompt_ids_text;
    if (!prompt_ids.empty()) {
        prompt_tokens = static_cast<int>(prompt_ids.size());
    } else {
        if (text_ids.empty()) text_ids = ctx.backend->tokenizer().encode(prompt);
        prompt_tokens = known_prompt_tokens >= 0 ? known_prompt_tokens
                                                 : static_cast<int>(text_ids.size());
    }

    // DESIGN.md §3.8 — reject, with the numbers. No truncation, no shift.
    // Against the request's lane: a subagent lane's prompt over its cap is
    // refused at that cap, even where the agent lane would hold it.
    const int n_ctx = lane_n_ctx(ctx, lane);
    if (n_ctx > 0 && prompt_tokens >= n_ctx) {
        return HttpResult{400, context_overflow(prompt_tokens, n_ctx)};
    }

    input.prompt          = prompt;
    input.prompt_ids      = prompt_ids;
    input.prompt_ids_text = prompt_ids.empty() ? std::move(text_ids) : std::vector<int>{};
    input.sampler         = std::move(sampler);
    // The stop flag belongs to the request's whole life: a SIGTERM/SIGINT
    // while it runs ends it at the backend's next token or batch boundary,
    // rather than waiting out a long prefill (DESIGN §3.7).
    input.stop = ctx.stop_flag;
    return std::nullopt;
}

}  // namespace

std::optional<HttpResult> prepare_chat(const Context& ctx, const nlohmann::ordered_json& body,
                                       PreparedChat& out) {
    ChatRequest req;
    if (auto err = parse_chat_request(body, req)) {
        return HttpResult{400, invalid_request(*err)};
    }
    return prepare_from_chat(ctx, std::move(req), out);
}

// feyntalk W3.5: clear the oldest non-empty replayed reasoning block in the
// render copy. Messages, tool calls and tool outputs stay exactly as they came.
static bool drop_oldest_reasoning(std::vector<ChatMessage>& messages) {
    for (ChatMessage& m : messages) {
        if (m.reasoning.empty()) continue;
        m.reasoning.clear();
        return true;
    }
    return false;
}

// A --embedding unit with a pooling other than none is a VECTOR unit. Its
// context's embeddings output is set once, at the load, and never toggled
// (exec/backend_llama.cpp's ctor), and a context that outputs embeddings with a
// pooling other than none skips the LM head in every graph it builds
// (llama-graph.cpp's build_logits drops t_logits), so a generation on it would
// read logits that were never computed. --pooling none keeps the head and
// serves both routes. Refused where the request arrives, naming the reason and
// the way out, in the shape the --tts unit's refusals have.
static std::optional<HttpResult> refuse_language_on_embedding_unit(const ModelStatus& st) {
    if (!st.embedding || st.pooling.empty() || st.pooling == "none") return std::nullopt;
    return HttpResult{400, invalid_request(log::format(
        "this unit serves embeddings (--embedding --pooling %s): its context outputs pooled vectors and builds no "
        "LM head, so it answers no language route. POST /v1/embeddings for vectors; serve text from a unit "
        "without --embedding, or from an --embedding --pooling none unit (per-token rows, POST /embeddings)",
        st.pooling.c_str()))};
}

// The half of the old prepare_chat that runs after the body is parsed: lane
// resolution, the template default, the render, the sampler and the think
// state. The Responses route maps its request into a ChatRequest and calls this
// same function, so there is one prompt builder and not two
// (docs/campaigns/feyntalk.md W1).
std::optional<HttpResult> prepare_from_chat(const Context& ctx, ChatRequest req, PreparedChat& out,
                                            const PromptFit* fit,
                                            const std::vector<int>* explicit_prompt_ids) {
    // The lane first: its name may be a 404, and its cap is the 400's
    int lane = -1;
    if (auto err = resolve_lane(ctx, req.model, lane)) return err;
    const ModelStatus& st = ctx.backend->status();
    if (lane < 0 && !req.model.empty() && req.model != st.served_id && req.model != st.id) {
        log::verbose("req", "request names model '%s'; this process serves '%s'%s",
                     req.model.c_str(), st.served_id.c_str(),
                     rid_suffix(out.request_id).c_str());
    }

    // An image part needs the multimodal projector. The parser accepts the
    // part shape; this process admits it only when --mmproj loaded (docs/
    // milestone-1.2.0.md A2), so a text-only server answers the same refusal
    // it always did.
    for (const ChatMessage& m : req.messages) {
        if (m.images.empty()) continue;
        if (!st.mmproj_loaded) {
            return HttpResult{400, invalid_request("image_url parts need a multimodal projector "
                                                    "(--mmproj; docs/milestone-1.2.0.md)")};
        }
    }
    // A speech unit's talker emits codec tokens, not text: a chat answer from
    // it would be noise with a 200 (docs/milestone-1.2.0.md A4).
    if (st.tts) {
        return HttpResult{400, invalid_request("this unit serves speech (--tts): POST /v1/audio/speech; "
                                               "chat completions are not served here")};
    }
    // A pooled --embedding unit has no LM head to read (see the helper's note).
    if (auto err = refuse_language_on_embedding_unit(st)) return err;
    // The "runs" tier without a template: no ChatML guess. /v1/completions serves; the chat
    // route names the cause, never a rendered prompt the model was not trained on.
    if (!st.has_chat_template) {
        return HttpResult{400, invalid_request(runs_no_chat_template_refusal())};
    }
    // A template with its own effort map (Inkling's) raises on a level it does
    // not know: answer that with a 400 naming the allowed set, before the render.
    {
        const json caps = ctx.backend->template_caps();
        if (caps.value("reasoning_effort_strict", false)) {
            const std::vector<std::string> levels =
                caps.value("reasoning_effort_levels", std::vector<std::string>{});
            if (auto err = check_strict_reasoning_effort(req, levels)) {
                return HttpResult{400, invalid_request(*err)};
            }
        }
    }

    PreparedChat prep;
    // The id the route lambda put on the struct before calling prepare: the
    // local replaces `out` at the end of the function, so it has to inherit it.
    prep.request_id = out.request_id;
    prep.req   = std::move(req);
    prep.lane  = lane;
    prep.model = lane >= 0 ? ctx.lanes[static_cast<size_t>(lane)].name : st.served_id;

    // The operator's template default. Applied only when the request said
    // nothing itself (neither chat_template_kwargs.enable_thinking nor
    // reasoning_effort), so a request always wins.
    if (!prep.req.has_enable_thinking && ctx.cfg->think_default) {
        prep.req.enable_thinking     = *ctx.cfg->think_default;
        prep.req.has_enable_thinking = true;
    }

    // The operator's other chat_template_kwargs defaults (--chat-template-kwarg
    // KEY=VALUE): added for every key the request does not carry, so the request's
    // value wins, an explicit false included. Every route that prepares through
    // here gets them (chat, /v1/responses, /tokenize's chat form).
    apply_template_kwarg_defaults(prep.req, ctx.cfg->chat_template_kwarg_defaults);

    // --llama-dory-max-loops: this request's loop count from the same source as the template's
    // effort (effective_reasoning_effort: chat_template_kwargs.reasoning_effort, else the typed field, which
    // the unit's --chat-template-kwarg default has filled in above). The template may receive a mapped name
    // (minimal -> low, high <-> xhigh) while the count comes from the unmapped one; each mapped pair has the
    // same count. Decided before the render and the fit pass, so an effort 400 wins over a template or
    // context-overflow error. A level outside the seven names, or a non-string kwarg, is a 400. With the
    // flag off none of this runs and input.dory_loops stays 0. A typed empty string and a kwarg null
    // read as no effort, as for the template.
    if (const ModelStatus& dst = ctx.backend->status(); dst.dory_present && dst.dory.max_loops > 0) {
        const EffectiveEffort eff = effective_reasoning_effort(prep.req);
        int                   loops = 0;
        if (dst.dory.arch == "dory2") {
            // dory2: explicit num_loops override wins over the effort map; both validated here.
            DoryLoopOverride ov;
            ov.present = prep.req.has_num_loops;
            ov.is_int  = prep.req.num_loops_is_int;
            ov.value   = prep.req.num_loops_value;
            if (const std::string no = dory2_request_loops(ov, eff.present, eff.is_string, eff.level, dst.dory.loops,
                                                           dst.dory.max_loops, loops);
                !no.empty()) {
                const char* param = ov.present
                                        ? (prep.req.chat_template_kwargs.is_object() && prep.req.chat_template_kwargs.contains("num_loops")
                                               ? "chat_template_kwargs.num_loops"
                                               : "vllm_xargs.num_loops")
                                        : (eff.present && prep.req.chat_template_kwargs.contains("reasoning_effort")
                                               ? "chat_template_kwargs.reasoning_effort"
                                               : "reasoning_effort");
                return HttpResult{400, invalid_request(no, param)};
            }
        } else {
            if (const std::string no = dory_request_loops(eff.present, eff.is_string, eff.level, dst.dory.loops,
                                                          dst.dory.max_loops, loops);
                !no.empty())
                return HttpResult{400, invalid_request(no, eff.present && prep.req.chat_template_kwargs.contains("reasoning_effort")
                                                               ? "chat_template_kwargs.reasoning_effort"
                                                               : "reasoning_effort")};
        }
        prep.input.dory_loops = loops;
    }
    // A template that guards reasoning_effort with a closed set (Qwen4's: xhigh, high, low, off)
    // raises on any other name. The render (template_context) takes a level outside the set to the
    // nearest one there, and this says so once a request; a word with no level in the set, or a
    // non-string kwarg, is a 400 naming the set (and the field the client sent) instead of the
    // template's exception. The client's own enable_thinking wins either way: false gives the
    // template no level, so none is checked; true keeps thinking on against an off word. Otherwise a
    // level that maps to off is thinking off for the whole request (the sampler row too), as the
    // typed none/off are. An off word against a set without off passes as before.
    {
        const std::vector<std::string> set =
            ctx.backend->template_caps().value("reasoning_effort_set", std::vector<std::string>{});
        const EffectiveEffort eff = effective_reasoning_effort(prep.req);
        if (!set.empty() && eff.present && !(prep.req.has_enable_thinking && !prep.req.enable_thinking) &&
            !(eff.is_string && reasoning_effort_passes_unchanged(eff.level, set))) {
            const bool        kwarg = prep.req.chat_template_kwargs.is_object() &&
                                      prep.req.chat_template_kwargs.contains("reasoning_effort") &&
                                      !prep.req.reasoning_effort_typed_number;
            const char*       param = kwarg ? "chat_template_kwargs.reasoning_effort" : "reasoning_effort";
            const std::string sent  = eff.is_string ? "'" + eff.level + "'"
                                                    : prep.req.chat_template_kwargs.at("reasoning_effort").dump();
            const std::string level = eff.is_string ? map_reasoning_effort_to_set(eff.level, set) : std::string();
            const std::string names = reasoning_effort_set_text(set);
            if (level.empty())
                return HttpResult{400, invalid_request(std::string(param) + " " + sent +
                                                           " is not in this template's set (" + names +
                                                           ") and has no nearest level there",
                                                       param)};
            const bool kept_on = level == "off" && client_enable_thinking_true(prep.req);
            if (kept_on)
                log::warn("req", "reasoning_effort %s is off for this template, and enable_thinking=true wins: "
                          "no level%s", sent.c_str(), rid_suffix(prep.request_id).c_str());
            else if (level != eff.level)
                log::warn("req", "reasoning_effort %s is not in this template's set (%s): using '%s'%s",
                          sent.c_str(), names.c_str(), level.c_str(), rid_suffix(prep.request_id).c_str());
            if (level == "off" && !kept_on) {
                prep.req.enable_thinking     = false;
                prep.req.has_enable_thinking = true;
            }
        }
    }
    // A request that still says nothing is the kind of turn the model's template
    // makes of it (ChatDialect::thinks_by_default): for Gemma 4 a non-thinking
    // one. Resolved here, before the render, so the template, the non-thinking
    // sampler row and thinking_turn below all agree.
    if (!prep.req.has_enable_thinking && !st.dialect.thinks_by_default()) {
        prep.req.enable_thinking     = false;
        prep.req.has_enable_thinking = true;
    }

    // §3.7: only parse tool-call syntax when the request actually declared
    // tools. Otherwise the raw text goes back untouched.
    // The "runs" tier's neutral dialect parses no tool calls: the raw text is the answer and
    // the start warning says so. A Qwen-dialect "runs" model (its template carries the form)
    // keeps the existing parse.
    prep.parse_tool_calls = !prep.req.tools.empty() && prep.req.tool_choice != "none" &&
                           !st.dialect.neutral();
    if (prep.parse_tool_calls) prep.schemas = tool_schemas(prep.req.tools);
    // --tool-call-cut: item (the default) mints the cut call at the turn's
    // end, text keeps the pre-switch behaviour of leaving the markup in the
    // answer. The routes read this at the end of a generation.
    prep.tool_call_cut_item = ctx.cfg->tool_call_cut != "text";

    for (const ToolSpec& t : prep.req.tools) prep.input.tool_names.push_back(t.name);
    // clean-turns step 2: the schemas reach the backend only when the calls
    // are parsed, so the grammar never constrains a call nobody would read.
    if (prep.parse_tool_calls) {
        prep.input.tools               = prep.req.tools;
        prep.input.parallel_tool_calls = prep.req.parallel_tool_calls;
    }

    std::string prompt;
    int         fit_tokens = -1;   // N3: the count the fit pass already made
    std::vector<int> fit_ids;      // and the tokens of the prompt it served
    const bool has_explicit_ids = explicit_prompt_ids != nullptr && !explicit_prompt_ids->empty();
    if (has_explicit_ids) {
        // Explicit token IDs (arcint.input_ids): skip template rendering and
        // inspect only the tail tokens to detect open/closed think state.
        const size_t n     = explicit_prompt_ids->size();
        const size_t start = n > 8 ? n - 8 : 0;
        std::vector<int> tail(explicit_prompt_ids->begin() + static_cast<long>(start),
                              explicit_prompt_ids->end());
        const std::string tail_text = ctx.backend->tokenizer().decode(tail);
        prep.dialect                = ctx.backend->status().dialect;
        prep.think_open             = prompt_ends_inside_think_block(tail_text, prep.dialect);
        prep.think_closed           = !prep.think_open && prompt_ends_after_think_block(tail_text, prep.dialect);
    } else if (fit != nullptr && fit->drop_reasoning) {
        // feyntalk W3.5: `truncation: "auto"`, reasoning first. The render copy
        // is local: prep.req (the echo and the stored state) keeps the full
        // history. Drop one replayed reasoning block at a time, oldest first,
        // re-render and recount until the prompt fits n_ctx - reserve. Only
        // ChatMessage::reasoning is cleared -- no message body, tool call or
        // tool output is dropped or edited. The most recent assistant turn's
        // reasoning is the last to go because the loop walks messages in order.
        //
        // N2: a template that does not reference reasoning_content cannot
        // render any of it, so the whole pass is skipped and nothing is
        // counted. The llama backend reports that capability explicitly; a
        // backend without the key (the stub) is treated as "may render", so
        // the pass stays accurate instead of guessing.
        const json caps = ctx.backend->template_caps();
        const bool template_renders_reasoning =
            !caps.contains("supports_preserve_reasoning")
            || (caps["supports_preserve_reasoning"].is_boolean()
                && caps["supports_preserve_reasoning"].get<bool>());
        ChatRequest render_req = prep.req;
        const int   n_ctx      = lane_n_ctx(ctx, lane);
        const int   limit      = n_ctx > 0 ? n_ctx - fit->reserve : 0;
        auto render = [&](std::string& out) {
            return render_template(ctx, render_req, out, prep.request_id);
        };
        auto tokenize = [&](const std::string& p) {
            return ctx.backend->tokenizer().encode(p);
        };
        if (auto err = render(prompt)) return *err;
        fit_ids = tokenize(prompt);
        const int before = static_cast<int>(fit_ids.size());
        int       tokens = before;
        int       blocks = 0;
        if (template_renders_reasoning) {
            // N2: a drop is counted only when the re-rendered prompt actually
            // changed. Reasonings the template hides (an assistant turn before
            // the last user message) are cleared for the iteration but not
            // counted, and their unchanged render does not advance the count.
            while (n_ctx > 0 && tokens > limit && drop_oldest_reasoning(render_req.messages)) {
                std::string next;
                if (auto err = render(next)) return *err;
                // R2: compare the rendered bytes first. A hidden reasoning block
                // (an assistant turn before the last user message) leaves the
                // render unchanged, so the token count is not recomputed -- the
                // encode was the near-245k-token cost per hidden block on the
                // agent. A changed render is a real drop even when its token
                // count happens to be equal.
                if (next == prompt) continue;
                prompt  = next;
                fit_ids = tokenize(next);
                tokens  = static_cast<int>(fit_ids.size());
                ++blocks;
            }
        }
        prep.truncation.blocks_dropped = blocks;
        prep.truncation.tokens_before  = before;
        prep.truncation.tokens_after   = tokens;
        prep.truncation.reserve        = fit->reserve;
        // N1: auto may truncate, it never refuses more than disabled. Being
        // over the fit limit after the drops are exhausted is not a refusal:
        // the fall-through is finish_prepare's own >= n_ctx check (the context
        // guard forces the closer early when it is on). Only a prompt that
        // reaches n_ctx is the 400, and it keeps the counts.
        if (n_ctx > 0 && tokens >= n_ctx) {
            return HttpResult{400,
                              context_overflow_truncated(tokens, n_ctx, fit->reserve, blocks,
                                                         tokens - n_ctx)};
        }
        fit_tokens = tokens;
    } else {
        if (auto err = render_template(ctx, prep.req, prompt, prep.request_id)) return *err;
    }
    // The template decides whether the answer starts inside a think block; the
    // split of reasoning from content below follows that, not a guess.
    if (!has_explicit_ids) {
        prep.dialect = ctx.backend->status().dialect;
        prep.think_open = prompt_ends_inside_think_block(prompt, prep.dialect);
        // Thinking off on the Qwen templates: the block is already closed, and a
        // closer the model repeats at the answer's lead is dropped by the split.
        prep.think_closed = !prep.think_open && prompt_ends_after_think_block(prompt, prep.dialect);
    }
    // The split, like the backend's mask, decides the block by token id where
    // the artifact's vocabulary spells a tag as one special token.
    prep.think_ids = ctx.backend->think_block_ids(prep.dialect);
    // The backend has to know the same thing: its mask engages before the first
    // sample, where the API's reasoning split has not seen a token yet.
    prep.input.think_open          = prep.think_open;
    prep.input.think_closed        = prep.think_closed;
    prep.input.dialect = prep.dialect;
    // The rendered prompt is the one thing that decides what the model saw.
    // When an answer differs from a reference run this is the first question,
    // and reconstructing it after the fact is guesswork (§3.7).
    if (log::enabled(log::Level::Debug)) {
        log::debug("prompt", "%zu bytes:\n%s", prompt.size(), prompt.c_str());
    }
    // Resolved after the operator's template default above: only a request
    // that ends up with thinking off gets the non-thinking row.
    const bool nothink = prep.req.has_enable_thinking && !prep.req.enable_thinking;
    // Neutrino-2 (TQ #460): the thinking budget the reference server scales by
    // effort (model card: 0 at none, 2048 at low, 4096 at medium, 12288 at
    // high), derived for this model when neither the request's own think_budget
    // nor the unit's --think-budget named one; an explicit budget, 0 included,
    // is the client's or the operator's and is never remapped. Other models
    // derive nothing: their budget is the operator's flag or off.
    int model_think_budget = 0;
    {
        const ModelStatus& n2st = ctx.backend->status();
        // A thinking-off turn opens no block to bound: the derivation stands down and the
        // defaults (or the request's own budget) answer as they did before this existed.
        if (n2st.neutrino2_present && !nothink) {
            const EffectiveEffort eff = effective_reasoning_effort(prep.req);
            model_think_budget = neutrino2_request_thinking_budget(
                static_cast<bool>(prep.req.sampler.think_budget), prep.req.sampler.think_budget.value_or(0),
                n2st.sampler_defaults.think_budget, eff.present, neutrino2_effort_text(prep.req));
        }
    }
    if (auto err = finish_prepare(ctx, lane, prompt, prep.req.sampler, prep.input, prep.prompt_tokens,
                                  nothink, has_explicit_ids ? *explicit_prompt_ids : std::vector<int>{},
                                  fit_tokens, fit_ids, model_think_budget)) {
        return err;
    }
    // llava: the answer row switches only in a turn the request declared as
    // thinking (enable_thinking after the operator default above). A request
    // that says nothing is resolved above to the template's own default (true
    // for the Qwen templates, false for Gemma 4's); one that
    // says false keeps the thinking row, whatever tags the model writes. A
    // thinking turn whose block never opened is the sampler's own guard. Set
    // after finish_prepare, which owns input.sampler.
    prep.input.sampler.thinking_turn = prep.req.enable_thinking;
    // llama.cpp server's cache_prompt: false evaluates this request's prompt
    // in full and resumes no checkpoint; the lane's KV still stays for a later
    // request that allows reuse.
    prep.input.cache_prompt = prep.req.cache_prompt;
    // the media, in marker order across the whole request (the renderer put one
    // marker per part into the prompt)
    for (const ChatMessage& m : prep.req.messages)
        for (const ImagePart& img : m.images) prep.input.images.push_back(img);

    prep.id      = next_id("chatcmpl");
    prep.created = now_seconds();
    out          = std::move(prep);
    return std::nullopt;
}

std::optional<HttpResult> prepare_completion(const Context& ctx, const json& body,
                                             PreparedCompletion& out) {
    CompletionRequest req;
    if (auto err = parse_completion_request(body, req)) {
        return HttpResult{400, invalid_request(*err)};
    }

    int lane = -1;
    if (auto err = resolve_lane(ctx, req.model, lane)) return err;
    if (ctx.backend->status().tts) {
        return HttpResult{400, invalid_request("this unit serves speech (--tts): POST /v1/audio/speech; "
                                               "completions are not served here")};
    }
    // A pooled --embedding unit has no LM head to read (see the helper's note).
    if (auto err = refuse_language_on_embedding_unit(ctx.backend->status())) return err;

    PreparedCompletion prep;
    prep.request_id = out.request_id;  // inherited: the local replaces `out`
    prep.req   = std::move(req);
    prep.lane  = lane;
    prep.model = lane >= 0 ? ctx.lanes[static_cast<size_t>(lane)].name : ctx.backend->status().served_id;
    if (auto err =
            finish_prepare(ctx, lane, prep.req.prompt, prep.req.sampler, prep.input, prep.prompt_tokens,
                           /*nothink=*/false, prep.req.prompt_ids)) {
        return err;
    }

    // llama.cpp server's cache_prompt: false evaluates this request's prompt
    // in full and resumes no checkpoint (set before the prompt's start state).
    prep.input.cache_prompt = prep.req.cache_prompt;

    // The same start state the chat path gives the mask and the loop guard: a
    // raw prompt that ends inside an open block starts the turn there, so the
    // masks engage before the first sample and a loop in the reasoning is
    // watched. Before this the completions path always started undecided, so a
    // prompt the template had left open was never watched.
    prep.input.dialect = ctx.backend->status().dialect;
    prep.input.think_open          = prompt_ends_inside_think_block(
        prep.req.prompt, ctx.backend->status().dialect);

    prep.id      = next_id("cmpl");
    prep.created = now_seconds();
    out          = std::move(prep);
    return std::nullopt;
}

std::optional<HttpResult> prepare_speech(const Context& ctx, const json& body, PreparedSpeech& out) {
    if (!body.is_object()) return HttpResult{400, invalid_request("request body must be a JSON object")};

    // D5, first: any reference-audio field is refused before the body is
    // parsed. The enrolment route is the tool, not this endpoint, and the
    // message says so rather than leaving a client to guess a field name.
    static const char* const kReferenceFields[] = {
        "reference_audio", "speaker_file", "sample_audio", "audio", "reference",
        "voice_sample", "speaker_ref", "speaker_reference"};
    for (const char* f : kReferenceFields) {
        if (!body.contains(f)) continue;
        return HttpResult{400, error_body(
            log::format("'%s' is not accepted: voice cloning takes enrolled voices only. Enrol a voice "
                        "with tools/tts_enrol.py (docs/speech-service.md D5), then ask for it by its "
                        "name with `voice`; GET /v1/audio/voices lists the names this server serves.",
                        f),
            "invalid_request_error", "invalid_request_error", f)};
    }

    SpeechRequest req;
    if (auto err = parse_speech_request(body, req)) return HttpResult{400, invalid_request(*err)};

    int lane = -1;
    if (auto err = resolve_lane(ctx, req.model, lane)) return err;

    // The availability refusals, in the order a build would fail them. The
    // process's own --tts is checked first, then the projector, so a text-only
    // server answers the same clear "no TTS" it always would.
    const ModelStatus& st = ctx.backend->status();
    // A pooled --embedding context builds no LM head, so a talker sampling
    // tokens from it would read logits that were never computed (helper above).
    if (auto err = refuse_language_on_embedding_unit(st)) return err;
    if (!ctx.cfg->tts)
        return HttpResult{400, invalid_request("this build has no TTS: run with --tts and an "
                                               "audio-generation --mmproj (docs/milestone-1.2.0.md D4)")};
    if (!st.mmproj_loaded)
        return HttpResult{400, invalid_request("the speech routes need an --mmproj with the "
                                               "audio-generation half: this server loaded none")};
    if (!st.tts)
        return HttpResult{400, invalid_request("the loaded --mmproj carries no audio-generation half: "
                                               "the speaker encoder and acoustic decoder are missing "
                                               "(docs/milestone-1.2.0.md D4)")};

    // The voice must be one the server enrolled (D5); the list is names only.
    bool enrolled = false;
    for (const std::string& v : st.voices) if (v == req.voice) { enrolled = true; break; }
    if (!enrolled) {
        std::string known;
        for (const std::string& v : st.voices) known += (known.empty() ? "" : ", ") + v;
        return HttpResult{400, invalid_request(log::format(
            "The voice '%s' is not enrolled. This server serves %s (GET /v1/audio/voices). Enrol a "
            "voice with tools/tts_enrol.py --name NAME --audio FILE --text FILE --profiles DIR "
            "(docs/speech-service.md D5); the API never takes reference audio.",
            req.voice.c_str(), known.empty() ? "no voices" : known.c_str()))};
    }

    PreparedSpeech prep;
    prep.request_id = out.request_id;  // inherited: the local replaces `out`
    prep.req   = std::move(req);
    prep.lane  = lane;
    prep.model = lane >= 0 ? ctx.lanes[static_cast<size_t>(lane)].name : st.served_id;

    SamplerParams sampler = sampler_from_defaults(st.sampler_defaults);
    if (auto err = sampler_apply(sampler, prep.req.sampler))
        return HttpResult{400, invalid_request(*err)};
    prep.input.text    = prep.req.text;
    prep.input.voice   = prep.req.voice;
    prep.input.sampler = std::move(sampler);

    out = std::move(prep);
    return std::nullopt;
}

namespace {

// llama.cpp server's json_is_array_and_contains_numbers (tools/server/
// server-common.cpp): true when any element of the array is an integer, which
// is how it tells a list of inputs from one input given as a list of token ids.
bool array_has_numbers(const json& v) {
    if (!v.is_array()) return false;
    for (const json& e : v) {
        if (e.is_number_integer()) return true;
    }
    return false;
}

// The 400 llama.cpp server answers for an input it cannot read
// (server-common.cpp's tokenize_input_subprompt).
HttpResult bad_input_shape() {
    return HttpResult{400, invalid_request(
        "\"input\" elements must be a string, a list of tokens, a JSON object containing a "
        "content list, or a list of mixed strings & tokens",
        "input")};
}

// One token id a client named: an integer the vocabulary holds. A negative id,
// an id past the vocabulary and a value that does not fit a 32-bit int are all
// the client's mistake, and each names the id it sent -- llama.cpp server reads
// the number into an int (or a 64-bit one into 32 bits) and decodes whatever it
// got, which reaches the model as some other token. `n_vocab` 0 is a tokenizer
// that cannot enumerate: only the sign and the 64-bit range are checked then.
std::optional<HttpResult> bad_token_id(const json& e, int n_vocab) {
    if (!e.is_number_integer()) return bad_input_shape();
    // a JSON number wider than a signed 32-bit int, in either sign: refused
    // rather than truncated to an int
    long long v = 0;
    if (e.is_number_unsigned()) {
        const auto u = e.get<unsigned long long>();
        if (u > static_cast<unsigned long long>(std::numeric_limits<int>::max()))
            return HttpResult{400, invalid_request(log::format(
                "a token id of %llu does not fit this vocabulary: ids are 32-bit, 0..%d",
                u, n_vocab > 0 ? n_vocab - 1 : 0), "input")};
        v = static_cast<long long>(u);
    } else {
        v = static_cast<long long>(e.get<std::int64_t>());
    }
    if (v < 0)
        return HttpResult{400, invalid_request(log::format(
            "a token id of %lld is negative: this vocabulary's ids start at 0", v), "input")};
    if (n_vocab > 0 && v >= n_vocab)
        return HttpResult{400, invalid_request(log::format(
            "a token id of %lld is past this vocabulary: its ids are 0..%d", v, n_vocab - 1), "input")};
    return std::nullopt;
}

// One input's tokens, in the shapes llama.cpp server accepts
// (server-common.cpp's tokenize_input_subprompt and
// tokenize_oai_content_array): a string, a list of token ids, a mix of the two,
// or the OpenAI content array's text parts concatenated. A media part needs the
// projector, which this route does not run, so it is refused rather than
// embedded as the text around it. An id is checked against the vocabulary
// wherever it sits -- the id list and the mixed list alike.
std::optional<HttpResult> tokenize_embedding_input(Tokenizer& tok, const json& p,
                                                   std::vector<int>& ids) {
    if (p.is_string()) {
        // add_special, as llama.cpp server tokenises an embedding input
        ids = tok.encode(p.get<std::string>(), /*add_special=*/true);
        return std::nullopt;
    }
    if (p.is_array()) {
        bool numbers = false, strings = false;
        for (const json& e : p) {
            if (e.is_number_integer()) { numbers = true; continue; }
            if (e.is_string()) { strings = true; continue; }
            return bad_input_shape();
        }
        const int n_vocab = tok.vocab_size();
        if (numbers && !strings) {   // a list of token ids
            ids.reserve(p.size());
            for (const json& e : p) {
                if (auto err = bad_token_id(e, n_vocab)) return err;
                ids.push_back(e.get<int>());
            }
            return std::nullopt;
        }
        std::string text;   // strings alone, or llama.cpp's mixed list
        for (const json& e : p) {
            if (e.is_string()) { text += e.get<std::string>(); continue; }
            if (auto err = bad_token_id(e, n_vocab)) return err;
            text += tok.decode_one(e.get<int>());
        }
        ids = tok.encode(text, /*add_special=*/true);
        return std::nullopt;
    }
    if (p.is_object() && p.contains("content")) {
        const json& c = p["content"];
        if (!c.is_array()) return HttpResult{400, invalid_request("\"content\" must be an array", "input")};
        std::string text;
        for (const json& part : c) {
            if (!part.is_object()) return bad_input_shape();
            const std::string type = part.value("type", std::string());
            if (!type.empty() && type != "text") {
                return HttpResult{400, invalid_request(log::format(
                    "a '%s' part cannot be embedded by this route: an image, audio or video part "
                    "needs the multimodal projector, which the embeddings route does not run",
                    type.c_str()), "input")};
            }
            auto t = part.find("text");
            if (t == part.end()) continue;
            if (!t->is_string()) return bad_input_shape();
            text += t->get<std::string>();
        }
        ids = tok.encode(text, /*add_special=*/true);
        return std::nullopt;
    }
    return bad_input_shape();
}

}  // namespace

std::optional<HttpResult> prepare_embeddings(const Context& ctx, const json& body, bool oai,
                                             PreparedEmbeddings& out) {
    // The refusals in llama.cpp server's own order (tools/server/
    // server-context.cpp, handle_embeddings_impl): the mode, then the pooling,
    // then the body -- so a unit that cannot embed says so whatever the request
    // looks like, and both messages are its strings.
    if (ctx.cfg == nullptr || !ctx.cfg->embedding)
        return HttpResult{501, error_body(
            "This server does not support embeddings. Start it with `--embeddings`",
            "not_supported_error", "not_supported")};
    if (!body.is_object()) return HttpResult{400, invalid_request("request body must be a JSON object")};

    // `content` downgrades the answer to llama.cpp's own shape, so the pooling
    // refusal is decided by the ROUTE's shape, as upstream decides it by
    // res_type before it looks at the body.
    bool oai_shape = oai;
    if (oai_shape && ctx.backend->status().pooling == "none")
        return HttpResult{400, invalid_request(
            "Pooling type 'none' is not OAI compatible. Please use a different pooling type",
            "pooling")};

    json prompt;
    if (body.contains("input")) {
        prompt = body["input"];
    } else if (body.contains("content")) {
        oai_shape = false;   // "content" is not OpenAI's field
        prompt    = body["content"];
    } else {
        return HttpResult{400, invalid_request("\"input\" or \"content\" must be provided", "input")};
    }

    bool base64 = false;
    if (body.contains("encoding_format")) {
        const json& f = body["encoding_format"];
        // A value that is not a string is the same 400: llama.cpp server reads
        // it into a std::string and lets the type error surface as a 500
        if (!f.is_string() || (f.get<std::string>() != "base64" && f.get<std::string>() != "float"))
            return HttpResult{400, invalid_request(
                "The format to return the embeddings in. Can be either float or base64",
                "encoding_format")};
        base64 = f.get<std::string>() == "base64";
    }
    if (base64 && !oai_shape)
        return HttpResult{400, invalid_request(
            "encoding_format \"base64\" is supported on /v1/embeddings only",
            "encoding_format")};

    // OpenAI's `dimensions` asks for a shortened vector (a Matryoshka model's
    // prefix). Neither this route nor llama.cpp server's reads the field
    // (handle_embeddings_impl has no `dimensions`), so a client that asked for
    // 8 would be answered the artifact's full width with a 200 -- a vector of a
    // size it did not ask for, stored as if it were the size it did. The rule
    // this tree applies to a field that would change the result is a refusal by
    // name, not a silent drop: the width asked for is served only when it is
    // the width this unit has. A JSON null is the field absent -- what a client
    // that builds the body from typed values sends for "not set" -- and a value
    // that is not an integer is a type error with its own text.
    if (body.contains("dimensions") && !body["dimensions"].is_null()) {
        const json& d      = body["dimensions"];
        const int   n_embd = ctx.backend->status().n_embd;
        if (!d.is_number_integer())
            return HttpResult{400, invalid_request(
                log::format("dimensions must be an integer: the width of the vector in floats (this unit "
                            "serves %d, or omit the field)", n_embd), "dimensions")};
        if (n_embd <= 0 ||
            (d.is_number_unsigned()
                 ? d.get<unsigned long long>() != static_cast<unsigned long long>(n_embd)
                 : d.get<std::int64_t>() != static_cast<std::int64_t>(n_embd)))
            return HttpResult{400, invalid_request(log::format(
                "dimensions asks for a vector this unit does not serve: it answers %d floats and "
                "truncates nothing, so send %d or omit the field",
                n_embd, n_embd), "dimensions")};
    }

    // arcint's lanes (DESIGN.md §4.2): the `model` field picks one, as on the
    // generation routes. Resolved after the shape refusals above, which are
    // llama.cpp server's order, and before the tokenisation, which is the work.
    const std::string requested = body.contains("model") && body["model"].is_string()
                                      ? body["model"].get<std::string>() : std::string();
    int lane = -1;
    if (auto err = resolve_lane(ctx, requested, lane)) return err;

    // The input shapes: one entry a string, an array with no integer in it one
    // entry an element, and an array with an integer in it ONE entry of token
    // ids -- llama.cpp server's dispatch, its helper's rule included.
    Tokenizer&                  tok = ctx.backend->tokenizer();
    std::vector<std::vector<int>> prompts;
    if (prompt.is_array() && !array_has_numbers(prompt)) {
        prompts.reserve(prompt.size());
        for (const json& p : prompt) {
            std::vector<int> ids;
            if (auto err = tokenize_embedding_input(tok, p, ids)) return err;
            prompts.push_back(std::move(ids));
        }
    } else {
        std::vector<int> ids;
        if (auto err = tokenize_embedding_input(tok, prompt, ids)) return err;
        prompts.push_back(std::move(ids));
    }
    if (prompts.empty())
        return HttpResult{400, invalid_request("\"input\" must not be empty", "input")};
    for (const std::vector<int>& ids : prompts) {
        // necessary for a vocabulary that adds no BOS: an empty input has
        // nothing to pool
        if (ids.empty())
            return HttpResult{400, invalid_request("Input content cannot be empty", "input")};
    }

    // The norm: --embd-normalize, which a request may override per call
    // (llama.cpp server's own extension to the OpenAI shape). -1 (none) is the
    // floor: common_embd_normalize takes -1 as "no norm" and every n >= 0 as a
    // p-norm, so a value below -1 would reach the p-norm with a negative
    // exponent. Refused here rather than computed.
    int normalize = ctx.cfg->embd_normalize;
    if (body.contains("embd_normalize")) {
        const json& n = body["embd_normalize"];
        if (!n.is_number_integer())
            return HttpResult{400, invalid_request("embd_normalize must be an integer",
                                                   "embd_normalize")};
        // read as a 64-bit signed value, so a JSON number outside a 32-bit int
        // is refused by the range check below instead of wrapping into one
        long long v = 0;
        if (n.is_number_unsigned()) {
            const auto u = n.get<unsigned long long>();
            v = u > static_cast<unsigned long long>(std::numeric_limits<long long>::max())
                    ? std::numeric_limits<long long>::max()
                    : static_cast<long long>(u);
        } else {
            v = static_cast<long long>(n.get<std::int64_t>());
        }
        if (v < -1)
            return HttpResult{400, invalid_request(
                "embd_normalize must be -1 (no norm) or >= 0 (the p-norm): -1 is the floor",
                "embd_normalize")};
        if (v > std::numeric_limits<int>::max())
            return HttpResult{400, invalid_request(
                "embd_normalize is the norm's p as a 32-bit integer: this value is past that range",
                "embd_normalize")};
        normalize = static_cast<int>(v);
    }

    PreparedEmbeddings prep;
    prep.request_id  = out.request_id;  // inherited: the local replaces `out`
    prep.input.prompts   = std::move(prompts);
    prep.input.normalize = normalize;
    prep.oai      = oai_shape;
    prep.base64   = base64;
    prep.lane     = lane;
    // The name the answer carries: the lane that served it, else the served
    // name -- the house rule of the generation routes, where the `model` field
    // selects and the answer names what served. llama.cpp server echoes the
    // request's own field here (server-common.cpp,
    // format_embeddings_response_oaicompat); echoing a name this unit does not
    // serve would answer with a model it does not have
    // (docs/embedding-service.md, the deviations).
    prep.model    = lane >= 0 ? ctx.lanes[static_cast<size_t>(lane)].name
                              : ctx.backend->status().served_id;
    out = std::move(prep);
    return std::nullopt;
}

// ------------------------------------------------------------- non-streaming
// A generation's exceptions as an answer: the backend's InputError (the
// request's own content: an image it cannot read, too many or too large
// images, a prompt over the lane with its image tokens) is the client's 400,
// anything else a 500. Without this an exception thrown while a streamed body
// runs would leave httplib's worker and end the process.
static std::optional<HttpResult> guarded(std::string_view rid, const std::function<void()>& run) {
    try {
        run();
    } catch (const ContextOverflowError& e) {
        log::warn("req", "refused: prompt %d tokens with its images, lane %d%s", e.prompt_tokens,
                  e.n_ctx, rid_suffix(rid).c_str());
        return HttpResult{400, context_overflow(e.prompt_tokens, e.n_ctx)};
    } catch (const InputError& e) {
        log::warn("req", "refused: %s%s", e.what(), rid_suffix(rid).c_str());
        return HttpResult{400, invalid_request(e.what(), "messages")};
    } catch (const std::exception& e) {
        log::error("req", "generation failed: %s%s", e.what(), rid_suffix(rid).c_str());
        return HttpResult{500, error_body(e.what(), "internal_error")};
    }
    return std::nullopt;
}

HttpResult run_chat(const Context& ctx, const PreparedChat& prep, int slot) {
    GenerationStats stats;
    std::string     raw;
    std::vector<std::pair<std::string, int>> pieces;
    FinishReason reason = FinishReason::Stop;
    if (auto err = guarded(prep.request_id, [&] {
            reason = drive(*ctx.backend, prep.input, slot,
                           [](std::string_view, int, const std::string&) { return true; }, stats, raw, &pieces);
        })) {
        // ARCINT_RAW_TRACE: the turn threw; its partial text and the message.
        // Nothing of it runs unset, and nothing of it may replace the error.
        if (raw_trace_on()) {
            try {
                const std::string message = err->body.value("error", json::object()).value("message", "");
                raw_trace_error(prep, "chat", false, raw, message.c_str());
            } catch (...) {
            }
        }
        return *err;
    }
    log_stats(slot, stats, reason, prep.request_id);
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);

    // A non-streamed request commits its status before its body is built, so
    // an abort is still answerable: a stop signal is a 503 an alive client
    // reads, and a gone client gets no body at all (nothing to deliver). Never
    // a 200 with finish_reason "abort": that is no OpenAI reason, and a
    // half-buffered tool call would come back as raw content.
    if (reason == FinishReason::Abort) {
        // ARCINT_RAW_TRACE: the aborted turn's text, unsplit and unparsed
        if (raw_trace_on()) raw_trace_write(raw_trace_record(prep, "chat", false, finish_reason_name(reason), raw));
        if (stats.abort_cause == AbortCause::ClientGone)
            return HttpResult{200, json::object(), true};
        return HttpResult{503, error_body("the server is stopping; the request was cancelled "
                                         "at its last token or batch boundary", "server_error",
                                         "server_stopping")};
    }

    // When the artifact's tags are single special tokens the split is decided
    // by those ids; the same (piece, id) sequence the streaming path feeds to
    // its streamer goes here too, so the two cannot disagree. Without any id,
    // the text split is exactly today's behaviour. The shared extraction keeps
    // the Responses resource on the same bytes.
    ChatGeneration gen;
    gen.keep_parse_input = raw_trace_on();
    finish_chat_generation(prep, pieces, raw, gen, reason);
    if (raw_trace_on()) {
        // ARCINT_RAW_TRACE: what the model wrote next to what the split and the
        // parse made of it (the pieces above, concatenated, are `raw`)
        RawTraceRecord r = raw_trace_record(prep, "chat", false, finish_reason_name(reason), raw);
        r.reasoning      = gen.reasoning;
        r.tool_parse     = prep.parse_tool_calls;
        r.parsed_input   = prep.parse_tool_calls ? &gen.parse_input : nullptr;
        r.calls          = &gen.calls;
        r.content        = gen.content;
        raw_trace_write(r);
    }
    const std::string& content = gen.content;
    const std::vector<ToolCall>& calls = gen.calls;

    json message = {{"role", "assistant"}};
    if (!gen.reasoning.empty()) {
        message["reasoning_content"] = gen.reasoning;
        // Whether the think block's closer was seen before the turn ended.
        // The split computes it but the client could not see it, which made an
        // empty answer that closed the block indistinguishable from the defect
        // (a turn-ending token winning a step while the block was still open).
        message["reasoning_closed"] = gen.reasoning_closed;
    }
    if (calls.empty()) {
        message["content"] = content;
    } else {
        message["content"] =
            text::trim(content).empty() ? json(nullptr) : json(content);
        message["tool_calls"] = tool_calls_json(calls, /*with_index=*/false);
    }

    // --tool-call-cut item: a turn that ends inside a call, or on any finish
    // but a natural stop, names the finish: a cut call never reads as a served
    // "tool_calls", and a length turn with complete calls only is no longer
    // masked. Text mode keeps the base's rule byte for byte.
    const char* finish = !prep.tool_call_cut_item
                             ? (calls.empty() ? finish_reason_name(reason) : "tool_calls")
                             : (calls.empty() || reason != FinishReason::Stop || gen.any_incomplete)
                                   ? finish_reason_name(reason)
                                   : "tool_calls";

    json body = {{"id", prep.id},
                 {"object", "chat.completion"},
                 {"created", prep.created},
                 {"model", prep.model},
                 {"choices", json::array({{{"index", 0},
                                           {"message", std::move(message)},
                                           {"finish_reason", finish}}})},
                 {"usage", usage_json(stats)}};
    // loop-guard: present only when the ladder moved, so a request without the
    // switch has the response body it always had.
    if (loop_guard_moved(stats)) body["loop_guard"] = loop_guard_json(stats);
    if (dory_named(stats)) body["dory"] = dory_json(stats);
    // arcint.timings: the per-response timing object, only when the request
    // asked. llama-server's field name at the top level; absent keeps the body
    // byte-identical.
    if (prep.req.timings) body["timings"] = timings_json(stats);
    return HttpResult{200, std::move(body)};
}

HttpResult run_completion(const Context& ctx, const PreparedCompletion& prep, int slot) {
    GenerationStats stats;
    std::string     raw;
    FinishReason reason = FinishReason::Stop;
    if (auto err = guarded(prep.request_id, [&] {
            reason = drive(*ctx.backend, prep.input, slot,
                           [](std::string_view, int, const std::string&) { return true; }, stats, raw);
        }))
        return *err;
    log_stats(slot, stats, reason, prep.request_id);
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);

    // As the chat path: a stop signal is a 503, a gone client gets no body.
    if (reason == FinishReason::Abort) {
        if (stats.abort_cause == AbortCause::ClientGone)
            return HttpResult{200, json::object(), true};
        return HttpResult{503, error_body("the server is stopping; the request was cancelled "
                                         "at its last token or batch boundary", "server_error",
                                         "server_stopping")};
    }

    const std::string text = prep.req.echo ? prep.req.prompt + raw : raw;

    json body = {{"id", prep.id},
                 {"object", "text_completion"},
                 {"created", prep.created},
                 {"model", prep.model},
                 {"choices", json::array({{{"index", 0},
                                           {"text", text},
                                           {"logprobs", nullptr},
                                           {"finish_reason", finish_reason_name(reason)}}})},
                 {"usage", usage_json(stats)}};
    if (loop_guard_moved(stats)) body["loop_guard"] = loop_guard_json(stats);
    if (dory_named(stats)) body["dory"] = dory_json(stats);
    // arcint.timings, as on the chat route: the same object, the same flag.
    if (prep.req.timings) body["timings"] = timings_json(stats);
    return HttpResult{200, std::move(body)};
}

// --------------------------------------------------------- speech synthesis
SpeechResult run_speech(const Context& ctx, const PreparedSpeech& prep, int slot) {
    GenerationStats stats;
    std::string     wav;
    std::string     err;
    bool ok = false;
    try {
        ok = ctx.backend->generate_speech(prep.input, slot, wav, err, stats);
    } catch (const ContextOverflowError& e) {
        log::warn(log::format("slot %d", slot),
                  "speech refused: the text and the reference take %d of %d cells%s",
                  e.prompt_tokens, e.n_ctx, rid_suffix(prep.request_id).c_str());
        return SpeechResult{400, {}, context_overflow(e.prompt_tokens, e.n_ctx)};
    }
    if (!ok) {
        // Everything a client can get wrong was refused in prepare_speech, so
        // a failure here is the server's: a profile file that vanished, a
        // pipeline that refused the input, a decode error.
        log::error(log::format("slot %d", slot), "speech '%s': %s%s", prep.input.voice.c_str(),
                   err.c_str(), rid_suffix(prep.request_id).c_str());
        return SpeechResult{500, {}, error_body(err, "internal_error")};
    }
    log::info(log::format("slot %d", slot), "speech '%s': %d frames, %zu bytes WAV in %.2f s%s",
              prep.input.voice.c_str(), stats.completion_tokens, wav.size(), stats.decode_seconds,
              rid_suffix(prep.request_id).c_str());
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);
    return SpeechResult{200, std::move(wav), json::object()};
}

// --------------------------------------------------------------- embeddings
HttpResult run_embeddings(const Context& ctx, const PreparedEmbeddings& prep, int slot) {
    GenerationStats           stats;
    std::vector<EmbeddingRow> rows;
    std::string               error;
    try {
        if (!ctx.backend->embed(prep.input, slot, rows, error, stats)) {
            // The backend's own faults are here: a decode that did not run, a
            // pooling the context does not produce a row for. What the client
            // made too long is thrown, not returned (ContextOverflowError for
            // the lane, InputError for the micro-batch), and the two catches
            // below answer it with a 400; `rows` is then discarded, not served.
            log::error(log::format("slot %d", slot), "embeddings: %s%s", error.c_str(),
                       rid_suffix(prep.request_id).c_str());
            return HttpResult{500, error_body(error, "internal_error")};
        }
    } catch (const ContextOverflowError& e) {
        log::warn(log::format("slot %d", slot), "embeddings refused: an input of %d tokens, lane %d%s",
                  e.prompt_tokens, e.n_ctx, rid_suffix(prep.request_id).c_str());
        return HttpResult{400, embeddings_over_context(e.prompt_tokens, e.n_ctx)};
    } catch (const InputError& e) {
        // the request's own content, refused inside the backend: an input the
        // micro-batch of a mean/cls-pooled context cannot hold, or one a model
        // with non-causal attention cannot chunk
        log::warn(log::format("slot %d", slot), "embeddings refused: %s%s", e.what(),
                  rid_suffix(prep.request_id).c_str());
        return HttpResult{400, invalid_request(e.what(), "input")};
    } catch (const std::exception& e) {
        log::error(log::format("slot %d", slot), "embeddings failed: %s%s", e.what(),
                   rid_suffix(prep.request_id).c_str());
        return HttpResult{500, error_body(e.what(), "internal_error")};
    }
    if (rows.size() != prep.input.prompts.size()) {
        // one row an input, in order, is the contract the indexes below assert
        log::error(log::format("slot %d", slot), "embeddings: the backend answered %zu rows for %zu inputs%s",
                   rows.size(), prep.input.prompts.size(), rid_suffix(prep.request_id).c_str());
        return HttpResult{500, error_body("the backend answered a different number of vectors than "
                                          "the request had inputs", "internal_error")};
    }

    // The answer, ported from llama.cpp server's
    // format_embeddings_response_oaicompat (tools/server/server-common.cpp) and
    // server_task_result_embd::to_json (tools/server/server-task.cpp): the same
    // keys, one item an input in the request's order, usage.prompt_tokens the
    // SUM of the per-input token counts, and a base64 item carrying its own
    // encoding_format. The base64 arm encodes the float32 buffer as it sits in
    // memory, so it decodes to the same floats bit for bit.
    json data = json::array();
    int  n_tokens = 0;
    int  index    = 0;
    for (const EmbeddingRow& row : rows) {
        n_tokens += row.n_tokens;
        if (!prep.oai) {
            // llama.cpp's own shape: the rows as the pooling produced them (one
            // vector for a pooled context, one a token for pooling none)
            data.push_back({{"index", index++}, {"embedding", row.vectors}});
            continue;
        }
        if (row.vectors.empty()) {
            log::error(log::format("slot %d", slot), "embeddings: input %d produced no vector%s",
                       index, rid_suffix(prep.request_id).c_str());
            return HttpResult{500, error_body("the backend produced no vector for an input",
                                              "internal_error")};
        }
        if (prep.base64) {
            const std::vector<float>& v = row.vectors[0];
            const std::string_view bytes(reinterpret_cast<const char*>(v.data()),
                                         v.size() * sizeof(float));
            data.push_back({{"embedding", text::base64_encode(bytes)},
                            {"index", index++},
                            {"object", "embedding"},
                            {"encoding_format", "base64"}});
        } else {
            data.push_back({{"embedding", row.vectors[0]},
                            {"index", index++},
                            {"object", "embedding"}});
        }
    }

    log::info(log::format("slot %d", slot), "embeddings: %zu input%s, %d tokens, %.2f s%s",
              rows.size(), rows.size() == 1 ? "" : "s", stats.prompt_tokens, stats.prefill_seconds,
              rid_suffix(prep.request_id).c_str());
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);

    if (!prep.oai) return HttpResult{200, std::move(data)};   // a bare array, as llama.cpp answers it
    json body = {{"model", prep.model},
                 {"object", "list"},
                 {"usage", {{"prompt_tokens", n_tokens}, {"total_tokens", n_tokens}}},
                 {"data", std::move(data)}};
    return HttpResult{200, std::move(body)};
}

// ----------------------------------------------------------------- streaming
void stream_chat(const Context& ctx, const PreparedChat& prep, int slot,
                 const SseWriter& write) {
    const std::string& model = prep.model;
    auto               chunk = [&](json choices, json extra = json::object()) {
        json c = {{"id", prep.id},
                                {"object", "chat.completion.chunk"},
                                {"created", prep.created},
                                {"model", model},
                                {"choices", std::move(choices)}};
        for (auto& [k, v] : extra.items()) c[k] = v;
        return c;
    };

    if (!sse_send(write, chunk(json::array({{{"index", 0},
                                             {"delta", {{"role", "assistant"}}},
                                             {"finish_reason", nullptr}}})))) {
        return;
    }

    utf8::Streamer      utf8_stream;
    std::string         raw;
    size_t              streamed = 0;  // bytes of tool-free content already sent
    bool                gone     = false;
    const std::string kToolOpen(tool_call_open(prep.dialect));
    // Reasoning goes out as reasoning_content deltas until the think block
    // closes; from there `content` accumulates the answer and the tool-call
    // logic below sees only that.
    ReasoningStreamer   reasoning(prep.think_start(), prep.dialect, prep.think_ids.open_close_ids);
    std::string         content;       // the answer part of the output so far
    // Reasoning has its own hold-back stream: a multi-byte code point must not
    // be split across two SSE chunks (DESIGN §3.7), and reasoning and content
    // are separate streams, so each carries its own pending state. The content
    // path above already does this with `utf8_stream`; the reasoning path did
    // not, which is how a torn code point reached the client as replacement
    // characters.
    utf8::Streamer      reasoning_stream;
    bool                had_reasoning = false;
    // ARCINT_RAW_TRACE: the reasoning is kept only for the trace's line
    const bool          tracing = raw_trace_on();
    std::string         traced_reasoning;
    // force_nonempty_content (core/chat.h): the reasoning text is kept only when
    // the trigger is on, to go out once as content if the block never closes.
    const bool          force_content = force_nonempty_content_requested(prep.req.chat_template_kwargs);
    std::string         forced_reasoning;
    auto send_reasoning = [&](const std::string& safe) {
        had_reasoning = true;
        return sse_send(write, chunk(json::array({{{"index", 0},
                                                   {"delta", {{"reasoning_content", safe}}},
                                                   {"finish_reason", nullptr}}})));
    };
    auto emit_reasoning = [&](std::string_view bytes) {
        const std::string safe = reasoning_stream.push(bytes);
        if (safe.empty()) return true;
        return send_reasoning(safe);
    };
    // Emits whatever the reasoning streamer is still holding. Called when the
    // think block closes (before any content of that step) and at end of
    // stream, so a held code point is flushed into the reasoning stream in
    // order rather than leaking into content or being dropped.
    auto flush_reasoning = [&]() -> bool {
        const std::string held = reasoning_stream.flush();
        if (held.empty()) return true;
        return send_reasoning(held);
    };

    auto emit_content = [&](std::string_view bytes) {
        const std::string safe = utf8_stream.push(bytes);
        if (safe.empty()) return true;
        return sse_send(write, chunk(json::array({{{"index", 0},
                                                   {"delta", {{"content", safe}}},
                                                   {"finish_reason", nullptr}}})));
    };

    GenerationStats stats;
    FinishReason reason = FinishReason::Stop;
    if (auto err = guarded(prep.request_id, [&] { reason = drive(
        *ctx.backend, prep.input, slot,
        [&](std::string_view piece, int token_id, const std::string&) -> bool {
            const ReasoningStreamer::Step step = reasoning.push(piece, token_id);
            if (tracing) traced_reasoning += step.reasoning;
            if (force_content) forced_reasoning += step.reasoning;
            if (!emit_reasoning(step.reasoning)) {
                gone = true;
                return false;
            }
            if (!step.content.empty()) {
                // The think block closed in this step: flush the reasoning
                // streamer's held bytes before any content goes out, keeping
                // reasoning-then-content order intact.
                if (!flush_reasoning()) {
                    gone = true;
                    return false;
                }
            }
            if (step.content.empty()) return true;
            content += step.content;
            const std::string& accumulated = content;
            if (!prep.parse_tool_calls) {
                if (!emit_content(step.content)) {
                    gone = true;
                    return false;
                }
                return true;
            }

            // Tool-call syntax must not leak into content deltas. Everything up
            // to the first marker streams as usual; from the marker on the text
            // is buffered and comes back as a tool_calls delta at the end. The
            // partial-suffix hold-back is what stops "<tool" going out on its
            // own when the marker straddles two pieces. Where a dialect frames a
            // call in block markers, the hold starts at that frame, not at the
            // marker inside it: the split writes a call block's header to this
            // stream whole, and a header is framing, never an answer.
            // Scan only the unexamined tail plus enough overlap for a marker
            // that straddles the boundary. Rescanning from zero on every token
            // is quadratic, and this path runs at 262k context.
            const size_t overlap  = tool_call_scan_overlap(prep.dialect, kToolOpen);
            const size_t scan_from = streamed >= overlap + 1 ? streamed - overlap : 0;
            const size_t marker   = tool_call_hold_point(accumulated, scan_from, prep.dialect,
                                                         kToolOpen);
            const size_t hold     = tool_call_partial_hold(accumulated, prep.dialect, kToolOpen);
            const size_t safe_end =
                marker != std::string_view::npos
                    ? marker
                    : (hold == std::string_view::npos
                           ? accumulated.size()
                           : accumulated.size() - hold);
            if (safe_end > streamed) {
                const std::string_view pending =
                    std::string_view(accumulated).substr(streamed, safe_end - streamed);
                streamed = safe_end;
                if (!emit_content(pending)) {
                    gone = true;
                    return false;
                }
            }
            return true;
        },
        stats, raw, nullptr); })) {
        // ARCINT_RAW_TRACE: the turn threw; its partial text, the split so far
        // and the message. Nothing of it may replace the error frame.
        if (tracing) {
            try {
                RawTraceRecord r = raw_trace_record(prep, "chat", true, "error", raw);
                r.reasoning      = traced_reasoning;
                r.content        = content;
                r.error          = err->body.value("error", json::object()).value("message", "");
                if (r.error.empty()) r.error = "error";
                raw_trace_write(r);
            } catch (...) {
            }
        }
        // the 200 and the first chunk are out: the error goes in the stream
        sse_send(write, err->body);
        write("data: [DONE]\n\n");
        return;
    }

    log_stats(slot, stats, reason, prep.request_id);
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);
    // An aborted request sends nothing more: a gone client's write would fail
    // anyway, and a buffered tool call must not come back as raw content after
    // the turn was cancelled (DESIGN §3.7; the stop signal too).
    if (gone || reason == FinishReason::Abort) {
        if (tracing) {
            RawTraceRecord r = raw_trace_record(prep, "chat", true, finish_reason_name(reason), raw);
            r.reasoning      = traced_reasoning;
            r.content        = content;
            raw_trace_write(r);
        }
        return;
    }
    // The turn's text is complete here: the split's last bytes and the parse
    // are computed first (both pure), so the trace's line is written before
    // any send can fail, then everything goes out in the order it always did.
    const ReasoningStreamer::Step last = reasoning.flush();
    if (!last.content.empty()) content += last.content;
    if (force_content) forced_reasoning += last.reasoning;
    // force_nonempty_content, streaming (vLLM finalize_generation): the block
    // never closed and the answer is blank, so the whole reasoning text becomes
    // the answer. A block that closed with a blank answer is not promoted here
    // (the reference promotes that case in the non-streaming path only). The
    // promoted text is sent as it is and is not tool-parsed, as in the
    // reference's stream (finalize_generation appends it to the delta's content
    // and runs no tool parser): call markup the model wrote inside a thinking
    // block that was cut stays text and is never a tool_calls delta (operator,
    // 2026-11-11). The content of such a turn is blank, so there is no call in
    // it either and the turn has no tool parse at all.
    const bool promoted = force_content && reasoning.in_reasoning() &&
                          promote_reasoning_to_content(prep.req.chat_template_kwargs,
                                                       forced_reasoning, content);
    if (promoted) {
        log::debug("req", "force_nonempty_content: %zu streamed reasoning bytes become the content%s",
                   forced_reasoning.size(), rid_suffix(prep.request_id).c_str());
    }
    const bool         parse_calls = prep.parse_tool_calls && !promoted;
    const std::string& final_text  = promoted ? forced_reasoning : content;
    ToolCallParse parsed;
    if (parse_calls) {
        // The Harmony dialect's call closer is an end-of-generation token (`<|call|>` is in the
        // artifact's EOG list), so a turn that stopped at the call boundary is a whole call, not a
        // cut: that is eog_call_stop. Every other finish, and every other dialect, keeps the rule
        // above (a turn cut on budget, cancel or guard reads as a cut call).
        const ParseEnd end = !prep.tool_call_cut_item
                                 ? ParseEnd::text
                                 : reason == FinishReason::Stop
                                       ? (prep.dialect.harmony() ? ParseEnd::eog_call_stop
                                                                 : ParseEnd::cut_call_stop)
                                       : ParseEnd::cut_call;
        parsed = parse_tool_calls(content, prep.dialect, &prep.schemas, end);
        // ids unique across turns (core/toolcall.h): after the history's call_N
        number_calls(parsed.calls, next_call_index(prep.req));
        if (!parsed.calls.empty() && parsed.calls.back().incomplete) {
            const ToolCall& cut = parsed.calls.back();
            log::warn("tools", "%s block cut at the turn's end (finish %s): an incomplete call to %s, "
                               "%zu argument bytes%s",
                      std::string(tool_call_open(prep.dialect)).c_str(), finish_reason_name(reason),
                      cut.name.c_str(), cut.arguments.size(), rid_suffix(prep.request_id).c_str());
        } else if (parsed.truncated) {
            log::warn("tools", "%s; returned as raw content%s",
                      tool_call_reject_message(parsed, prep.dialect).c_str(),
                      rid_suffix(prep.request_id).c_str());
        }
    }
    if (tracing) {
        RawTraceRecord r = raw_trace_record(prep, "chat", true, finish_reason_name(reason), raw);
        r.reasoning      = traced_reasoning + last.reasoning;
        r.tool_parse     = parse_calls;
        r.parsed_input   = parse_calls ? &content : nullptr;
        r.calls          = &parsed.calls;
        r.content        = parse_calls ? parsed.content : final_text;
        raw_trace_write(r);
    }
    if (!emit_reasoning(last.reasoning)) return;
    if (!flush_reasoning()) return;
    if (!last.content.empty() && !prep.parse_tool_calls && !emit_content(last.content)) return;
    if (promoted && !emit_content(forced_reasoning)) return;

    std::vector<ToolCall> calls;
    if (parse_calls) {
        calls = std::move(parsed.calls);
        if (parsed.content.size() > streamed) {
            if (!emit_content(std::string_view(parsed.content).substr(streamed))) return;
        }
    }

    const std::string tail = utf8_stream.flush();
    if (!tail.empty()) {
        if (!sse_send(write, chunk(json::array({{{"index", 0},
                                                 {"delta", {{"content", tail}}},
                                                 {"finish_reason", nullptr}}})))) {
            return;
        }
    }

    if (!calls.empty()) {
        if (!sse_send(write, chunk(json::array({{{"index", 0},
                                                 {"delta",
                                                  {{"tool_calls",
                                                    tool_calls_json(calls, /*with_index=*/true)}}},
                                                 {"finish_reason", nullptr}}})))) {
            return;
        }
    }

    // --tool-call-cut item: a cut call or a non-stop finish names the finish;
    // text mode keeps the base's rule.
    const bool cut_last = !calls.empty() && calls.back().incomplete;
    const char* finish = !prep.tool_call_cut_item
                             ? (calls.empty() ? finish_reason_name(reason) : "tool_calls")
                             : (calls.empty() || reason != FinishReason::Stop || cut_last)
                                   ? finish_reason_name(reason)
                                   : "tool_calls";
    // Review B6: the non-streaming message carries reasoning_closed, and the
    // production clients stream; the final chunk carries it too, on the same
    // condition (reasoning was non-empty). A stream client can then tell a
    // closed-block empty answer from a mid-block stop.
    json final_delta = json::object();
    if (had_reasoning)
        final_delta["reasoning_closed"] = !reasoning.in_reasoning();
    json final_extra = json::object();
    if (loop_guard_moved(stats)) final_extra["loop_guard"] = loop_guard_json(stats);
    if (dory_named(stats)) final_extra["dory"] = dory_json(stats);
    // arcint.timings: with usage opted in, the object rides the usage chunk, so
    // the last data frame carries both (llama-server's shape); without usage
    // there is no such chunk, so it rides the finish chunk.
    if (prep.req.timings && !prep.req.stream_include_usage)
        final_extra["timings"] = timings_json(stats);
    if (!sse_send(write, chunk(json::array({{{"index", 0},
                                             {"delta", final_delta},
                                             {"finish_reason", finish}}}), final_extra))) {
        return;
    }

    if (prep.req.stream_include_usage) {
        json usage_extra = {{"usage", usage_json(stats)}};
        if (prep.req.timings) usage_extra["timings"] = timings_json(stats);
        if (!sse_send(write, chunk(json::array(), usage_extra))) return;
    }
    write("data: [DONE]\n\n");
}

void stream_completion(const Context& ctx, const PreparedCompletion& prep, int slot,
                       const SseWriter& write) {
    const std::string& model = prep.model;
    auto               chunk = [&](json choices, json extra = json::object()) {
        json c = {{"id", prep.id},
                                {"object", "text_completion"},
                                {"created", prep.created},
                                {"model", model},
                                {"choices", std::move(choices)}};
        for (auto& [k, v] : extra.items()) c[k] = v;
        return c;
    };

    utf8::Streamer utf8_stream;
    bool           gone = false;

    if (prep.req.echo && !prep.req.prompt.empty()) {
        if (!sse_send(write, chunk(json::array({{{"index", 0},
                                                 {"text", prep.req.prompt},
                                                 {"logprobs", nullptr},
                                                 {"finish_reason", nullptr}}})))) {
            return;
        }
    }

    GenerationStats stats;
    std::string     raw;
    FinishReason reason = FinishReason::Stop;
    if (auto err = guarded(prep.request_id, [&] { reason = drive(
        *ctx.backend, prep.input, slot,
        [&](std::string_view piece, int, const std::string&) -> bool {
            const std::string safe = utf8_stream.push(piece);
            if (safe.empty()) return true;
            if (!sse_send(write, chunk(json::array({{{"index", 0},
                                                     {"text", safe},
                                                     {"logprobs", nullptr},
                                                     {"finish_reason", nullptr}}})))) {
                gone = true;
                return false;
            }
            return true;
        },
        stats, raw, nullptr); })) {
        // the 200 and the first chunk are out: the error goes in the stream
        sse_send(write, err->body);
        write("data: [DONE]\n\n");
        return;
    }

    log_stats(slot, stats, reason, prep.request_id);
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);
    // As the chat path: an aborted request sends nothing more.
    if (gone || reason == FinishReason::Abort) return;

    const std::string tail = utf8_stream.flush();
    if (!tail.empty()) {
        if (!sse_send(write, chunk(json::array({{{"index", 0},
                                                 {"text", tail},
                                                 {"logprobs", nullptr},
                                                 {"finish_reason", nullptr}}})))) {
            return;
        }
    }

    json final_extra = json::object();
    if (loop_guard_moved(stats)) final_extra["loop_guard"] = loop_guard_json(stats);
    if (dory_named(stats)) final_extra["dory"] = dory_json(stats);
    // arcint.timings: with usage opted in, the object rides the usage chunk as
    // on the chat route; without usage there is no such chunk, so it rides the
    // finish chunk.
    if (prep.req.timings && !prep.req.stream_include_usage)
        final_extra["timings"] = timings_json(stats);
    if (!sse_send(write, chunk(json::array({{{"index", 0},
                                             {"text", ""},
                                             {"logprobs", nullptr},
                                             {"finish_reason", finish_reason_name(reason)}}}), final_extra))) {
        return;
    }

    if (prep.req.stream_include_usage) {
        json usage_extra = {{"usage", usage_json(stats)}};
        if (prep.req.timings) usage_extra["timings"] = timings_json(stats);
        if (!sse_send(write, chunk(json::array(), usage_extra))) return;
    }
    write("data: [DONE]\n\n");
}

}  // namespace lgc::api
