#include "api/responses_stream.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "api/error.h"
#include "api/generate.h"
#include "api/raw_trace.h"
#include "api/metrics.h"
#include "api/request_id.h"
#include "api/responses_state.h"
#include "core/markers.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "util/log.h"
#include "util/text.h"
#include "util/utf8.h"

// The event mapping of docs/campaigns/feyntalk.md "Event mapping (point 3)".
// The reasoning/text split is the chat route's: the same ReasoningStreamer over
// the same (piece, id) sequence, with the same UTF-8 hold-back per stream, so a
// streaming client and a non-streaming one cannot disagree.
namespace lgc::api {
namespace {

using json = nlohmann::json;

// A response snapshot for response.created / in_progress / the terminal events.
json snapshot(const ResponseRequest& req, const PreparedChat& prep, const char* status,
              const json& output, const json& usage, const json& error, const json& incomplete,
              bool completed_at) {
    ResponseParts parts;
    parts.status            = status;
    parts.output            = output;
    parts.usage             = usage;
    parts.error             = error;
    parts.incomplete_details = incomplete;
    parts.completed         = completed_at;
    return response_resource(req, prep, parts);
}

// One streamed turn. The writer owns the sequence counter and the item state;
// the caller owns the generation.
class Stream final {
public:
    Stream(const PreparedResponse& prep, const SseWriter& write)
        : resp_(prep), req_(prep.req), prep_(prep.chat), write_(write) {}

    // true when every write succeeded; false once the client is gone.
    bool run(const Context& ctx, int slot);

private:
    bool send(json body) {
        if (gone_) return false;
        body["sequence_number"] = ++sequence_;
        const std::string type = body["type"].get<std::string>();
        std::string frame = "event: ";
        frame += type;
        frame += "\ndata: ";
        frame += dump_json(body);
        frame += "\n\n";
        if (!write_(frame)) {
            gone_ = true;
            return false;
        }
        return true;
    }
    bool done_frame() {
        if (gone_) return false;
        if (!write_("data: [DONE]\n\n")) {
            gone_ = true;
            return false;
        }
        return true;
    }

    int alloc_index() { return next_index_++; }

    // ---- reasoning item
    bool ensure_reasoning() {
        if (reasoning_open_) return true;
        json item = {{"type", "reasoning"},
                     {"id", next_id("rs")},
                     {"status", "in_progress"},
                     {"summary", json::array()},
                     {"content", json::array({{{"type", "reasoning_text"}, {"text", ""}}})}};
        reasoning_id_    = item["id"].get<std::string>();
        reasoning_index_ = alloc_index();
        output_.push_back(item);
        reasoning_open_ = true;
        if (!send(json{{"type", "response.output_item.added"},
                       {"output_index", reasoning_index_},
                       {"item", item}}))
            return false;
        return send(json{{"type", "response.content_part.added"},
                         {"item_id", reasoning_id_},
                         {"output_index", reasoning_index_},
                         {"content_index", 0},
                         {"part", json{{"type", "reasoning_text"}, {"text", ""}}}});
    }

    bool close_reasoning(const char* status) {
        if (!reasoning_open_) return true;
        json item = output_[reasoning_index_];
        item["status"]      = status;
        item["content"][0]["text"] = reasoning_text_;
        output_[reasoning_index_]  = item;
        reasoning_open_            = false;
        if (!send(json{{"type", "response.reasoning.done"},
                       {"item_id", reasoning_id_},
                       {"output_index", reasoning_index_},
                       {"content_index", 0},
                       {"text", reasoning_text_}}))
            return false;
        if (!send(json{{"type", "response.content_part.done"},
                       {"item_id", reasoning_id_},
                       {"output_index", reasoning_index_},
                       {"content_index", 0},
                       {"part", json{{"type", "reasoning_text"}, {"text", reasoning_text_}}}}))
            return false;
        return send(json{{"type", "response.output_item.done"},
                         {"output_index", reasoning_index_},
                         {"item", item}});
    }

    bool emit_reasoning(std::string_view bytes) {
        const std::string safe = reasoning_utf8_.push(bytes);
        if (safe.empty()) return true;
        if (!ensure_reasoning()) return false;
        reasoning_text_ += safe;
        return send(json{{"type", "response.reasoning.delta"},
                         {"item_id", reasoning_id_},
                         {"output_index", reasoning_index_},
                         {"content_index", 0},
                         {"delta", safe}});
    }
    bool flush_reasoning() {
        const std::string held = reasoning_utf8_.flush();
        if (held.empty()) return true;
        return emit_reasoning(held);
    }

    // ---- message item
    bool ensure_message() {
        if (message_open_) return true;
        json item = {{"type", "message"},
                     {"id", next_id("msg")},
                     {"role", "assistant"},
                     {"status", "in_progress"},
                     {"content", json::array({{{"type", "output_text"},
                                               {"annotations", json::array()},
                                               {"text", ""}}})}};
        message_id_    = item["id"].get<std::string>();
        message_index_ = alloc_index();
        output_.push_back(item);
        message_open_ = true;
        if (!send(json{{"type", "response.output_item.added"},
                       {"output_index", message_index_},
                       {"item", item}}))
            return false;
        return send(json{{"type", "response.content_part.added"},
                         {"item_id", message_id_},
                         {"output_index", message_index_},
                         {"content_index", 0},
                         {"part", json{{"type", "output_text"},
                                       {"annotations", json::array()},
                                       {"text", ""}}}});
    }

    bool close_message(const char* status) {
        if (!message_open_) return true;
        json item = output_[message_index_];
        item["status"]      = status;
        item["content"][0]["text"] = message_text_;
        output_[message_index_]    = item;
        message_open_              = false;
        if (!send(json{{"type", "response.output_text.done"},
                       {"item_id", message_id_},
                       {"output_index", message_index_},
                       {"content_index", 0},
                       {"text", message_text_}}))
            return false;
        if (!send(json{{"type", "response.content_part.done"},
                       {"item_id", message_id_},
                       {"output_index", message_index_},
                       {"content_index", 0},
                       {"part", json{{"type", "output_text"},
                                     {"annotations", json::array()},
                                     {"text", message_text_}}}}))
            return false;
        return send(json{{"type", "response.output_item.done"},
                         {"output_index", message_index_},
                         {"item", item}});
    }

    bool emit_content(std::string_view bytes) {
        const std::string safe = content_utf8_.push(bytes);
        if (safe.empty()) return true;
        if (!ensure_message()) return false;
        message_text_ += safe;
        return send(json{{"type", "response.output_text.delta"},
                         {"item_id", message_id_},
                         {"output_index", message_index_},
                         {"content_index", 0},
                         {"delta", safe}});
    }

    // ---- function_call items, emitted at the turn's end: arcint parses only
    // the finished call, so the argument stream has one delta (the whole JSON).
    // With per_call, the status argument is the terminal one and goes to the
    // last item only: every earlier call is completed (--tool-call-cut item).
    bool emit_calls(const std::vector<ToolCall>& calls, const char* last_status, bool per_call = false) {
        for (size_t i = 0; i < calls.size(); ++i) {
            const ToolCall& c = calls[i];
            const char*     st = per_call && i + 1 < calls.size() ? "completed" : last_status;
            const std::string call_id = c.id.empty() ? log::format("call_%zu", i) : c.id;
            json item = {{"type", "function_call"},
                         {"id", next_id("fc")},
                         {"call_id", call_id},
                         {"name", c.name},
                         {"arguments", ""},
                         {"status", "in_progress"}};
            const int  index = alloc_index();
            const std::string item_id = item["id"].get<std::string>();
            output_.push_back(item);
            // The spec needs the name at added time, before any arguments.
            if (!send(json{{"type", "response.output_item.added"},
                           {"output_index", index},
                           {"item", item}}))
                return false;
            if (!send(json{{"type", "response.function_call_arguments.delta"},
                           {"item_id", item_id},
                           {"output_index", index},
                           {"delta", c.arguments}}))
                return false;
            if (!send(json{{"type", "response.function_call_arguments.done"},
                           {"item_id", item_id},
                           {"output_index", index},
                           {"arguments", c.arguments}}))
                return false;
            item["arguments"] = c.arguments;
            item["status"]    = st;
            output_[index]    = item;
            if (!send(json{{"type", "response.output_item.done"},
                           {"output_index", index},
                           {"item", item}}))
                return false;
        }
        return true;
    }

    json usage_of(const GenerationStats& stats) const {
        return json{{"input_tokens", stats.prompt_tokens},
                    {"output_tokens", stats.completion_tokens},
                    {"total_tokens", stats.prompt_tokens + stats.completion_tokens},
                    {"input_tokens_details", {{"cached_tokens", stats.cache_hit_tokens}}},
                    // R7: counted from the split where it is id-exact; 0 where
                    // the split is textual (a piece can carry opener, reasoning
                    // and closer at once, so its count would not be a token
                    // count). reasoning_tokens_ is filled only when the
                    // artifact's tags are ids.
                    {"output_tokens_details", {{"reasoning_tokens", reasoning_tokens_}}}};
    }

    // Mark every still-open item incomplete in a terminal snapshot (the spec's
    // "an incomplete item MUST be the last item" is served by closing them with
    // their done events, so this only catches an abort that wrote nothing more).
    void mark_open_incomplete() {
        for (json& item : output_) {
            if (item["status"].get<std::string>() == "in_progress") item["status"] = "incomplete";
        }
    }

    bool failed(const char* status, const std::string& message, const std::string& code,
                bool error_event) {
        // A continuation the server answers as failed is a broken chain: evict
        // the referenced entry (docs/campaigns/feyntalk.md State).
        if (resp_.req.has_previous_response_id)
            evict_continuation(*ctx_, resp_.req.previous_response_id);
        mark_open_incomplete();
        if (error_event && !send(json{{"type", "error"},
                                      {"error", json{{"type", "server_error"},
                                                     {"code", code},
                                                     {"message", message},
                                                     {"param", nullptr}}}}))
            return false;
        if (!send(json{{"type", "response.failed"},
                       {"response", snapshot(req_, prep_, status, output_, nullptr,
                                             json{{"code", code}, {"message", message}}, nullptr,
                                             false)}}))
            return false;
        return done_frame();
    }

    // ---------------------------------------------------------- W6b events
    bool send_span(const char* span, const char* phase, int token_index, json detail) {
        return send(json{{"type", "arcint:span"}, {"v", 1}, {"span", span},
                         {"phase", phase}, {"token_index", token_index},
                         {"detail", std::move(detail)}});
    }

    // The sampler appends to the turn's vector at its own counter increments
    // and on this same thread; the writer drains it at the emit that follows,
    // so the event carries the index the token takes. Nothing is copied or
    // polled; null outside token mode.
    bool drain_sampler_spans() {
        const auto& events = prep_.input.sampler.span_events;
        if (!events) return true;
        for (const SamplerSpanEvent& e : *events) {
            json detail = json::object();
            if (e.span == "loop_guard") {
                detail["rung"]  = e.rung;
                detail["match"] = e.match;
            } else {
                detail["forced"] = e.forced;
                detail["budget"] = e.budget;
            }
            if (!send_span(e.span.c_str(), "event", e.token_index, std::move(detail))) return false;
        }
        events->clear();
        return true;
    }

    bool send_token(int index, int token_id, bool reasoning, const ReasoningStreamer::Step& step) {
        json b = {{"type", "arcint:token"}, {"v", 1}, {"response_id", prep_.id},
                  {"token_index", index}, {"token_id", token_id},
                  {"field", reasoning ? "reasoning" : "text"}};
        // Item ids only when an item is already open (D2: nullable). The
        // first reasoning token opens its item in the shadow path below, so its
        // event carries none.
        if (reasoning) {
            if (reasoning_open_) {
                b["item_id"]       = reasoning_id_;
                b["output_index"]  = reasoning_index_;
                b["content_index"] = 0;
            }
        } else if (!tool_span_open_ && message_open_) {
            b["item_id"]       = message_id_;
            b["output_index"]  = message_index_;
            b["content_index"] = 0;
        }
        (void)step;
        return send(std::move(b));
    }

    bool update_spans(std::string_view piece, int token_id, int index, bool was_reasoning,
                      bool is_reasoning, std::string_view content) {
        // The frame is followed token by token: `piece` and the retained tail
        // `tool_scan_` carry every byte a span decision reads, so the held-back
        // content of the turn is not needed here.
        (void)content;
        // thinking: the template's opener is a start at index 0; a model's own
        // opener starts at its token; the closer's token ends it.
        if (prep_.think_open && index == 0 && !thinking_started_) {
            if (!send_span("thinking", "start", 0, json{{"preopened", true}})) return false;
            thinking_started_ = true;
            thinking_span_open_ = true;
        } else if (!thinking_started_ && is_reasoning) {
            if (!send_span("thinking", "start", index, json{{"preopened", false}})) return false;
            thinking_started_ = true;
            thinking_span_open_ = true;
        }
        if (thinking_span_open_ && was_reasoning && !reasoning_.in_reasoning()) {
            if (!send_span("thinking", "end", index, json{{"closed", true}})) return false;
            thinking_span_open_ = false;
        }
        if (!prep_.parse_tool_calls || is_reasoning) return true;
        // tool calls: the opener's id, or the token whose piece completed the
        // opener text (the text-form fallback); the closer likewise. The
        // gateway parses inside the span, never hunting markers.
        auto in_ids = [&](const std::vector<int>& ids) {
            return token_id >= 0 && std::find(ids.begin(), ids.end(), token_id) != ids.end();
        };
        // One append per piece, one or two markers read on the tail: a dialect
        // whose closer has a second spelling (Harmony's call marker next to the
        // block closer) keeps the tail at the longer marker's reach.
        auto scan = [&](const std::string& marker, const std::string* second = nullptr) {
            tool_scan_ += std::string(piece);
            size_t keep = marker.size() + 8;
            if (second != nullptr) keep = std::max(keep, second->size() + 8);
            if (tool_scan_.size() > keep) tool_scan_.erase(0, tool_scan_.size() - keep);
            if (tool_scan_.find(marker) != std::string::npos) return true;
            return second != nullptr && tool_scan_.find(*second) != std::string::npos;
        };
        // Harmony's frame, followed token by token. A block opener or a channel
        // marker alone is not a call: the final and the analysis channels frame
        // the same way. What decides is the recipient, in either of the two
        // orders the model writes it - the channel named "functions", or a
        // " to=functions." after any channel. A content marker or a closer ends
        // the block with no recipient, so the frame is dropped and the block
        // stays what it was: an answer or a thought.
        const bool hm = !tool_channel_ids_.empty();
        int hm_begin_at = index;   // where the span opens when the header names a recipient
        if (hm && !tool_span_open_) {
            if (in_ids(tool_message_ids_) || in_ids(tool_close_ids_)) {
                hm_frame_ = HmFrame::None;
                hm_header_.clear();
                hm_header_at_.clear();
            } else if (in_ids(tool_channel_ids_) || in_ids(tool_start_ids_)) {
                hm_frame_ = in_ids(tool_channel_ids_) ? HmFrame::Channel : HmFrame::Lead;
                hm_header_.clear();
                hm_header_at_.clear();
            } else if (hm_frame_ != HmFrame::None && !piece.empty()) {
                // The header is text, and it arrives cut wherever the model cut
                // it: the recipient prefix is read on what the frame has
                // accumulated since its marker, never on one piece. Each piece
                // remembers the index it came in at, so the span can open at
                // the piece the prefix begins in.
                if (hm_header_.size() + piece.size() <= kHmHeaderMax) {
                    hm_header_at_.emplace_back(hm_header_.size(), index);
                    hm_header_ += std::string(piece);
                } else {   // no block header is this long: not a call frame
                    hm_frame_ = HmFrame::None;
                    hm_header_.clear();
                    hm_header_at_.clear();
                }
            }
        }
        // a recipient named in the text the frame has collected so far
        bool hm_recipient = false;
        if (hm && !tool_span_open_ && hm_frame_ != HmFrame::None) {
            const std::string_view header(hm_header_);
            size_t at = header.find(hm_functions_text_);
            if (at == std::string_view::npos) at = header.find(markers::kHarmonyFunctions);
            if (at == std::string_view::npos && hm_frame_ == HmFrame::Channel) {
                // the channel itself named "functions": the recipient is the
                // channel word, at the head of what the frame collected
                size_t w = 0;
                while (w < header.size() &&
                       (header[w] == ' ' || header[w] == '\n' || header[w] == '\t')) ++w;
                if (header.substr(w).rfind("functions", 0) == 0) at = w;
            }
            if (at != std::string_view::npos) {
                hm_recipient = true;
                for (const auto& [off, idx] : hm_header_at_)
                    if (off <= at) hm_begin_at = idx;
            }
        }
        if (!tool_span_open_) {
            const bool by_text = scan(tool_open_text_);
            // For a dialect whose call is one opener token, that token is the
            // span's begin, as it always was. For Harmony the opener begins
            // every block, so only a named recipient opens a call - and it
            // opens at the piece the recipient prefix begins in, so the span
            // text carries the whole header.
            const bool begin = hm ? hm_recipient
                                  : (in_ids(tool_open_ids_) || by_text);
            if (begin) {
                if (!send_span("tool_call", "start", hm ? hm_begin_at : index,
                               json{{"call_index", tool_call_index_}}))
                    return false;
                tool_span_open_ = true;
                hm_frame_       = HmFrame::None;
                hm_header_.clear();
                hm_header_at_.clear();
                tool_scan_.clear();
            }
        } else if (in_ids(tool_close_ids_) ||
                   scan(tool_close_text_, hm_call_text_.empty() ? nullptr : &hm_call_text_)) {
            if (!send_span("tool_call", "end", index, json{{"call_index", tool_call_index_}}))
                return false;
            tool_span_open_ = false;
            hm_frame_       = HmFrame::None;
            ++tool_call_index_;
            tool_scan_.clear();
        }
        return true;
    }

    // Turn end: a block that never closed ends `closed:false`; an unterminated
    // call ends `truncated:true`. Any sampler event that fired at the last
    // boundary is drained first, so nothing is left in the vector.
    bool close_spans() {
        if (!token_mode_) return true;
        if (!drain_sampler_spans()) return false;
        const int at = last_token_index_ < 0 ? 0 : last_token_index_;
        if (thinking_span_open_) {
            if (!send_span("thinking", "end", at, json{{"closed", false}})) return false;
            thinking_span_open_ = false;
        }
        if (tool_span_open_) {
            if (!send_span("tool_call", "end", at, json{{"truncated", true}})) return false;
            tool_span_open_ = false;
        }
        return true;
    }

    bool terminal(const GenerationStats& stats, FinishReason reason) {
        const bool completed = reason == FinishReason::Stop && !cut_last_;
        const char* item_status_now = completed ? "completed" : "incomplete";
        const char* reasoning_status = item_status_now;
        // The open item closes and is the last item (spec §Items).
        if (!close_reasoning(reasoning_status)) return false;
        if (!close_message(item_status_now)) return false;

        // Review F2: the counters go out whenever one moved, not only on a
        // loop-guard abort — parity with the chat route's loop_guard object.
        if (loop_guard_moved(stats)) {
            json counters = loop_guard_json(stats);
            counters["type"]        = "arcint:loop_guard";
            counters["v"]           = 1;
            counters["response_id"] = prep_.id;
            if (!send(counters)) return false;
        }

        // feyntalk W3.4: the context guard's own event, after the loop-guard one
        // and before the terminal event. Emitted whenever the guard is
        // configured for the request (reserve > 0), so a client sees the
        // arithmetic even on a turn where it did not fire; graded by the API,
        // not the sampler, because n_ctx and the prompt/completion counts live
        // here.
        if (prep_.input.sampler.think_ctx_reserve > 0) {
            const int n_ctx = lane_n_ctx(*ctx_, prep_.lane);
            const int used  = stats.prompt_tokens + stats.completion_tokens;
            json context = {{"type", "arcint:context"}, {"v", 1},
                            {"response_id", prep_.id},
                            {"used", used},
                            {"n_ctx", n_ctx},
                            {"remaining", std::max(0, n_ctx - used)},
                            {"forced_close", stats.loop_context_closes > 0}};
            if (stats.loop_context_closes > 0)
                context["token_index"] = stats.loop_context_token_index;
            if (!send(context)) return false;
        }

        // feyntalk W3.5: the fit pass's numbers, when this turn dropped replayed
        // reasoning to fit the context. Same fields as the non-streamed
        // arcint.truncated object, plus the extension envelope.
        if (prep_.truncation.blocks_dropped > 0) {
            json truncated = truncation_json(prep_.truncation);
            truncated["type"]        = "arcint:truncated";
            truncated["v"]           = 1;
            truncated["response_id"] = prep_.id;
            if (!send(truncated)) return false;
        }

        // A cancel is a named arcint event before the terminal incomplete (the
        // spec has no cancelled state; incomplete(cancelled) is the nearest).
        if (reason == FinishReason::Abort && stats.abort_cause == AbortCause::Cancelled) {
            json cancelled = {{"type", "arcint:response.cancelled"}, {"v", 1},
                              {"response_id", prep_.id}};
            if (!send(cancelled)) return false;
        }
        json incomplete = nullptr;
        if (!completed) {
            incomplete = json{{"reason", reason == FinishReason::Length ? "max_output_tokens"
                                        : reason == FinishReason::Loop ? "loop_guard_abort"
                                        : reason == FinishReason::Abort ? "cancelled"
                                        : reason == FinishReason::Stop ? "tool_call_unterminated"
                                                                      : "incomplete"}};
        }
        const char* type  = completed ? "response.completed" : "response.incomplete";
        const char* status = completed ? "completed" : "incomplete";
        json resource = snapshot(req_, prep_, status, output_, usage_of(stats), nullptr,
                                 incomplete, completed);
        // arcint.timings: the terminal resource carries the same object the
        // non-streamed body does, only when the request asked.
        if (req_.timings) {
            if (!resource.contains("arcint") || !resource["arcint"].is_object())
                resource["arcint"] = json::object();
            resource["arcint"]["timings"] = timings_json(stats);
        }
        // --llama-dory-max-loops: the count the request ran at, on the same extension object
        if (dory_named(stats)) {
            if (!resource.contains("arcint") || !resource["arcint"].is_object())
                resource["arcint"] = json::object();
            resource["arcint"]["dory"] = dory_json(stats);
        }
        // arcint.return_output_ids: the turn's ids and whether they are stored, on
        // the terminal resource only, and only when the request sent the field
        OutputIds out = output_ids_of(pieces_);
#if ARCINT_OUTIDS_RED == 11
        out = OutputIds{};   // red case 11 (M-k): the stream path stores no ids
#endif
        const bool stored = will_remember(*ctx_, resp_) && out.complete;
        json ext = resource.contains("arcint") && resource["arcint"].is_object() ? resource["arcint"]
                                                                                 : json::object();
        if (req_.has_session) {
            ext["v"]       = 1;
            ext["session"] = req_.session;
        }
        if (req_.has_priority) {
            ext["v"]        = 1;
            ext["priority"] = req_.priority;
        }
#if ARCINT_OUTIDS_RED == 10
        add_output_ids(ext, req_, out, stored, /*with_array=*/false);   // red case 10 (M-j)
#else
        add_output_ids(ext, req_, out, stored, /*with_array=*/true);
#endif
        if (!ext.empty()) resource["arcint"] = std::move(ext);
        if (!send(json{{"type", type}, {"response", resource}})) return false;
        // store=true retains the turn; store=false and an entries=0 store keep
        // nothing. A failed turn is not stored (the failed() path).
        remember(*ctx_, resp_, resource, slot_, out);
        return done_frame();
    }

    const PreparedResponse& resp_;
    const ResponseRequest&  req_;
    const PreparedChat&     prep_;
    const SseWriter&      write_;

    int  sequence_ = 0;
    bool gone_     = false;
    // --tool-call-cut item: the turn ended inside a named call block, so the
    // last item is incomplete and the response is incomplete whatever the
    // finish said (a stop inside a call is an unterminated call).
    bool cut_last_ = false;
    const Context* ctx_ = nullptr;
    int            slot_ = -1;

    json output_     = json::array();
    // docs/campaigns/feyntalk.md "Stored output_ids" (on tag qfndev-history): every segment drive hands out, for the turn's ids
    std::vector<std::pair<std::string, int>> pieces_;
    int  next_index_ = 0;

    // reasoning
    ReasoningStreamer reasoning_{false};
    utf8::Streamer    reasoning_utf8_;
    bool              reasoning_open_  = false;
    std::string       reasoning_id_;
    int               reasoning_index_ = -1;
    std::string       reasoning_text_;
    int               reasoning_tokens_ = 0;   // R7, id-split only
    // ARCINT_RAW_TRACE: on for this turn, and the split's reasoning for its line
    bool              tracing_ = false;
    std::string       traced_reasoning_;
    // force_nonempty_content: the split's raw reasoning bytes, kept only when the
    // trigger is on and the turn is not in token mode (see run())
    bool              force_content_ = false;
    std::string       forced_reasoning_;

    // content
    utf8::Streamer content_utf8_;
    bool           message_open_  = false;
    std::string    message_id_;
    int            message_index_ = -1;
    std::string    content_;       // the answer part so far (tool-call scan)
    std::string    message_text_;  // bytes emitted as output_text
    size_t         streamed_ = 0;  // bytes of the answer already sent

    // feyntalk W6b (docs/campaigns/feyntalk.md D2/D3): token mode's event
    // state. Inert when token_mode_ is false: no event is built, no span is
    // tracked, and the shadow path below is byte-identical.
    bool token_mode_ = false;
    int  token_index_ = 0;        // 0-based accepted output stream
    int  last_token_index_ = -1;
    bool thinking_span_open_ = false;
    bool thinking_started_ = false;
    bool tool_span_open_ = false;
    int  tool_call_index_ = 0;
    std::string tool_scan_;       // content tail, text-form markers only
    std::vector<int> tool_open_ids_;
    std::vector<int> tool_close_ids_;
    std::string tool_open_text_;
    std::string tool_close_text_;
    // Harmony's frame, read from the vocabulary. Its call has no opener token of
    // its own: the block's channel names the recipient, and the same channel
    // marker frames the blocks that are not calls. So the span opens only when
    // the frame says a recipient - in either order the model writes one. Every
    // field here stays empty/false for the other dialects, which keep the rule
    // they had.
    std::vector<int> tool_channel_ids_;   // id of the channel marker
    std::vector<int> tool_message_ids_;   // id of the content marker
    std::vector<int> tool_start_ids_;     // id of the block opener
    std::vector<int> tool_call_ids_;      // id of the marker a call block ends on
    std::string      hm_call_text_;       // the same marker, for a vocabulary that spells it
    std::string      hm_functions_text_;  // the recipient prefix a call's header carries
    // The open frame's header text, and where each piece of it came in: the
    // byte offset in the text and the token index of the piece.
    static constexpr size_t kHmHeaderMax = 1024;
    std::string                        hm_header_;
    std::vector<std::pair<size_t, int>> hm_header_at_;
    enum class HmFrame : uint8_t { None, Lead, Channel };
    HmFrame hm_frame_ = HmFrame::None;    // how far the open frame has come
};

bool Stream::run(const Context& ctx, int slot) {
    ctx_  = &ctx;
    slot_ = slot;
    // The spec's opening: the full resource in progress, then the same snapshot
    // as response.in_progress, before any item exists.
    const json created = snapshot(req_, prep_, "in_progress", json::array(), nullptr,
                                  nullptr, nullptr, false);
    if (!send(json{{"type", "response.created"}, {"response", created}})) return false;
    if (!send(json{{"type", "response.in_progress"}, {"response", created}})) return false;

    tracing_ = raw_trace_on();
    // Not in token mode: its arcint:token events are the gateway's record of the
    // turn, and promoted text has no token behind it.
    force_content_ = !req_.token_mode && force_nonempty_content_requested(prep_.req.chat_template_kwargs);
    // The chat route's streamer, over the same (piece, id) sequence.
    reasoning_ = ReasoningStreamer(prep_.think_start(), prep_.dialect,
                                   prep_.think_ids.open_close_ids);
    // W6b: token mode's spans read the same ids the streamer and the parser
    // use; the off path leaves every field false/empty.
    token_mode_ = req_.token_mode;
    if (prep_.parse_tool_calls) {
        const std::string_view open  = tool_call_open(prep_.dialect);
        const std::string_view close = tool_call_close(prep_.dialect);
        tool_open_text_  = std::string(open);
        tool_close_text_ = std::string(close);
        if (token_mode_) {
            tool_open_ids_  = ctx.backend->tokenizer().special_ids(open);
            tool_close_ids_ = ctx.backend->tokenizer().special_ids(close);
            // Read from the vocabulary, never assumed: an empty fill leaves the
            // text rule alone, which is the rule every dialect had before.
            if (prep_.dialect.harmony()) {
                tool_channel_ids_ = ctx.backend->tokenizer().special_ids(markers::kHarmonyChannel);
                tool_message_ids_ = ctx.backend->tokenizer().special_ids(markers::kHarmonyMessage);
                tool_start_ids_   = tool_open_ids_;
                // The artifact's call block ends on the call marker, not on the
                // block closer: the vocabulary carries it as a control token of
                // its own and the block closer never appears between the
                // arguments and it. It closes a call span exactly as the block
                // closer does, and it is the token the material's frame names
                // as an end id (core/renderer_material.cpp).
                tool_call_ids_ = ctx.backend->tokenizer().special_ids(markers::kHarmonyCall);
                tool_close_ids_.insert(tool_close_ids_.end(),
                                       tool_call_ids_.begin(), tool_call_ids_.end());
                hm_call_text_      = std::string(markers::kHarmonyCall);
                hm_functions_text_ = " " + std::string(markers::kHarmonyFunctions);
            }
        }
    }
    const bool by_ids = std::any_of(prep_.think_ids.open_close_ids.begin(),
                                    prep_.think_ids.open_close_ids.end(),
                                    [](const std::pair<int, int>& p) {
                                        return p.first >= 0 || p.second >= 0;
                                    });

    const std::string kToolOpen(tool_call_open(prep_.dialect));

    GenerationStats stats;
    std::string     raw;
    FinishReason    reason = FinishReason::Stop;
    try {
        reason = drive(*ctx.backend, prep_.input, slot,
                       [&](std::string_view piece, int token_id, const std::string&) -> bool {
                           const bool was_reasoning   = reasoning_.in_reasoning();
                           const bool opener_field    = reasoning_.field_for(token_id) ==
                                                        TokenField::Reasoning;
                           const ReasoningStreamer::Step step = reasoning_.push(piece, token_id);
                           // D2: the token's side. The id/state says it, the
                           // streamer's own step catches a text-spelled opener;
                           // the closer is reasoning by `was_reasoning`.
                           const bool is_reasoning = opener_field || !step.reasoning.empty() ||
                                                     (!was_reasoning && reasoning_.in_reasoning());
                           if (token_mode_) {
                               // Sampler events belong to the token this emit
                               // produced: the decision preceded it.
                               if (!drain_sampler_spans()) return false;
                               // One event per token: the callback that carries
                               // the token id. A held or split tail carries -1
                               // (the stop matcher and the stub's UTF-8 split),
                               // and is part of the token already announced.
                               // Qualifier (W6 D3 edge c): a stop-string hold puts
                               // the id on the token's LAST part, so on the engine
                               // path the event can follow some of that token's
                               // bytes; the token is announced once, and the
                               // turn-end shadow == decode(tokens) equality is
                               // unaffected.
                               if (token_id >= 0) {
                                   const int index = token_index_;
                                   if (!update_spans(piece, token_id, index, was_reasoning,
                                                     is_reasoning, step.content))
                                       return false;
                                   if (!send_token(index, token_id, is_reasoning, step)) return false;
                                   last_token_index_ = index;
                                   ++token_index_;
                               }
                           }
                           // R7: one reasoning token per accepted output token
                           // whose piece produced reasoning text; only the
                           // id-based split can say that exactly.
                           if (by_ids && token_id >= 0 && !step.reasoning.empty())
                               ++reasoning_tokens_;
                           if (tracing_) traced_reasoning_ += step.reasoning;
                           if (force_content_) forced_reasoning_ += step.reasoning;
                           if (!emit_reasoning(step.reasoning)) return false;
                           if (!step.content.empty()) {
                               // The block closed in this step: the reasoning
                               // streamer's held bytes go out before content.
                               if (!flush_reasoning()) return false;
                               if (reasoning_open_ && !close_reasoning("completed")) return false;
                           } else if (reasoning_.closed() && reasoning_open_) {
                               // A closer token alone closed the block; the
                               // answer begins in a later piece.
                               if (!flush_reasoning()) return false;
                               if (!close_reasoning("completed")) return false;
                           }
                           if (step.content.empty()) return true;
                           content_ += step.content;
                           if (!prep_.parse_tool_calls) return emit_content(step.content);

                           // Tool-call syntax must not leak into output_text.
                           // Same hold-back as stream_chat, so a marker
                           // straddling two pieces never goes out, and a call
                           // block's own framing never goes out either.
                           const size_t overlap  = tool_call_scan_overlap(prep_.dialect, kToolOpen);
                           const size_t scan_from = streamed_ >= overlap + 1 ? streamed_ - overlap : 0;
                           const size_t marker =
                               tool_call_hold_point(content_, scan_from, prep_.dialect,
                                                    tool_open_text_);
                           const size_t hold =
                               tool_call_partial_hold(content_, prep_.dialect, tool_open_text_);
                           const size_t safe_end =
                               marker != std::string::npos
                                   ? marker
                                   : (hold == std::string::npos
                                          ? content_.size()
                                          : content_.size() - hold);
                           if (safe_end > streamed_) {
                               const std::string_view pending =
                                   std::string_view(content_).substr(streamed_, safe_end - streamed_);
                               streamed_ = safe_end;
                               if (!emit_content(pending)) return false;
                           }
                           return true;
                       },
                       stats, raw, &pieces_);
    } catch (const std::exception& e) {
        if (tracing_) {   // ARCINT_RAW_TRACE: the turn threw; its partial text, the split so far, the message
            try {
                RawTraceRecord r = raw_trace_record(prep_, "responses", true, "error", raw);
                r.token_mode     = token_mode_;
                r.reasoning      = traced_reasoning_;
                r.content        = content_;
                r.error          = e.what();
                raw_trace_write(r);
            } catch (...) {
                // a trace failure must not escape this catch or replace the failed event
            }
        }
        log::error("req", "responses stream failed: %s%s", e.what(),
                   rid_suffix(prep_.request_id).c_str());
        // Two spec MUSTs meet here: an in-stream error is followed by failed,
        // and an open item is last and incomplete. The item is closed first so
        // the client sees both.
        if (!close_reasoning("incomplete")) return false;
        if (!close_message("incomplete")) return false;
        return failed("failed", e.what(), "internal_error", /*error_event=*/true);
    }

    log_stats(slot, stats, reason, prep_.request_id);
    if (ctx.metrics != nullptr) ctx.metrics->observe_generation(stats);
    auto trace = [&](bool parsed_now, const std::string& parse_input, const std::vector<ToolCall>* calls,
                     const std::string& content) {
        if (!tracing_) return;
        RawTraceRecord r = raw_trace_record(prep_, "responses", true, finish_reason_name(reason), raw);
        r.token_mode     = token_mode_;
        r.reasoning      = traced_reasoning_;
        r.tool_parse     = parsed_now;
        r.parsed_input   = parsed_now ? &parse_input : nullptr;
        r.calls          = calls;
        r.content        = content;
        raw_trace_write(r);
    };
    if (gone_ || (reason == FinishReason::Abort && stats.abort_cause != AbortCause::Cancelled))
        trace(false, content_, nullptr, content_);   // unsplit tail, unparsed
    if (gone_) return false;

    if (reason == FinishReason::Abort) {
        // ClientGone: nobody is there to receive a terminal event (the write
        // failed, or the probe saw the close). StopSignal: the process is
        // stopping; delivery is best-effort.
        if (stats.abort_cause == AbortCause::ClientGone) return false;
        if (stats.abort_cause == AbortCause::Cancelled) {
            // A cancel by id reaches the end-of-turn parse below, as the
            // non-stream path parses: the two paths answer the same items.
        } else {
            return failed("failed", "the server is stopping; the request was cancelled at its last "
                                    "token or batch boundary", "server_stopping",
                          /*error_event=*/false);
        }
    }

    // The split's last bytes and the parse first (both pure), so the trace's
    // line is written before any send can fail; the sends keep their order.
    ReasoningStreamer::Step last = reasoning_.flush();
    if (!last.content.empty()) content_ += last.content;
    if (force_content_) forced_reasoning_ += last.reasoning;
    // force_nonempty_content (core/chat.h), as the chat stream does it: the block
    // never closed and the answer is blank, so the reasoning text becomes the
    // answer item's text, as it is: the promoted text is not tool-parsed (the
    // reference's stream runs no tool parser on it), so call markup inside a
    // block that was cut stays text and is never a function_call item.
    const bool promoted = force_content_ && reasoning_.in_reasoning() &&
                          promote_reasoning_to_content(prep_.req.chat_template_kwargs,
                                                       forced_reasoning_, content_);
    if (promoted) {
        log::debug("req", "force_nonempty_content: %zu streamed reasoning bytes become the output_text%s",
                   forced_reasoning_.size(), rid_suffix(prep_.request_id).c_str());
    }
    const bool         parse_calls = prep_.parse_tool_calls && !promoted;
    const std::string& final_text  = promoted ? forced_reasoning_ : content_;
    ToolCallParse parsed;
    if (parse_calls) {
        // The Harmony dialect's closer is an end-of-generation token, so a stop at the call
        // boundary is a whole call (eog_call_stop); every other finish keeps the cut rule. The
        // same choice sits in handlers.cpp's answer path and generate.cpp's non-stream path.
        const ParseEnd end = !prep_.tool_call_cut_item
                                 ? ParseEnd::text
                                 : reason == FinishReason::Stop
                                       ? (prep_.dialect.harmony() ? ParseEnd::eog_call_stop
                                                                 : ParseEnd::cut_call_stop)
                                       : ParseEnd::cut_call;
        parsed = parse_tool_calls(content_, prep_.dialect, &prep_.schemas, end);
        // ids unique across turns (core/toolcall.h): after the history's call_N
        number_calls(parsed.calls, next_call_index(prep_.req));
        if (!parsed.calls.empty() && parsed.calls.back().incomplete) {
            const ToolCall& cut = parsed.calls.back();
            log::warn("tools", "%s block cut at the turn's end (finish %s): an incomplete call to %s, "
                               "%zu argument bytes%s",
                      std::string(tool_call_open(prep_.dialect)).c_str(), finish_reason_name(reason),
                      cut.name.c_str(), cut.arguments.size(),
                      rid_suffix(prep_.request_id).c_str());
        } else if (parsed.truncated) {
            log::warn("tools", "%s; returned as raw content%s",
                      tool_call_reject_message(parsed, prep_.dialect).c_str(),
                      rid_suffix(prep_.request_id).c_str());
        }
    }
    if (tracing_) traced_reasoning_ += last.reasoning;
    trace(parse_calls, final_text, &parsed.calls, parse_calls ? parsed.content : final_text);
    if (!emit_reasoning(last.reasoning)) return false;
    if (!flush_reasoning()) return false;
    if (!last.content.empty() && !prep_.parse_tool_calls && !emit_content(last.content)) return false;
    // The reasoning item closes before the answer item is added, as on the
    // closed-block path (a block that closes mid-stream closes its item first).
    if (promoted && !close_reasoning(reason == FinishReason::Stop ? "completed" : "incomplete"))
        return false;
    if (promoted && !emit_content(forced_reasoning_)) return false;

    std::vector<ToolCall> calls;
    if (parse_calls) {
        calls = std::move(parsed.calls);
        if (parsed.content.size() > streamed_) {
            if (!emit_content(std::string_view(parsed.content).substr(streamed_))) return false;
        }
    }

    const std::string tail = content_utf8_.flush();
    if (!tail.empty() && !emit_content(tail)) return false;

    // The answer item closes before the call items are added (the campaign's
    // event order: content end, then the parsed call). Under --tool-call-cut
    // item the terminal status is the last output item's only: a call after
    // the message leaves the message completed, and a cut call is incomplete
    // whatever the finish said. Text mode keeps the base's one status.
    const bool        item_mode = prep_.tool_call_cut_item;
    cut_last_ = item_mode && !calls.empty() && calls.back().incomplete;
    const char* item_status_now =
        reason == FinishReason::Stop && !cut_last_ ? "completed" : "incomplete";
    if (!close_message(item_mode && !calls.empty() ? "completed" : item_status_now)) return false;
    if (!emit_calls(calls, item_status_now, item_mode)) return false;
    // A Harmony call block's closer is an end-of-generation token: the backend
    // stops on it and never hands the stream a piece for it, so the block's last
    // token is missing from the token stream. A stop inside a call block is the
    // whole call (the parse above reads it as eog_call_stop), so the stream says
    // the same: the closer's own token event, and the span ends on it. Without
    // the vocabulary's id for the marker there is no token to announce, and the
    // span ends truncated as before. The parse decides: a block the turn's own
    // parser did not read as a whole call gets no closer the backend never
    // produced, and its span stays what it was.
    const bool whole_call = !calls.empty() && !calls.back().incomplete;
    if (token_mode_ && tool_span_open_ && !tool_call_ids_.empty() &&
        reason == FinishReason::Stop && whole_call) {
        const int index = token_index_;
        if (!send_token(index, tool_call_ids_.front(), false, ReasoningStreamer::Step{}))
            return false;
        last_token_index_ = index;
        ++token_index_;
        if (!send_span("tool_call", "end", index, json{{"call_index", tool_call_index_}}))
            return false;
        tool_span_open_ = false;
        hm_frame_       = HmFrame::None;
        ++tool_call_index_;
    }
    if (!close_spans()) return false;

    return terminal(stats, reason);
}

}  // namespace

void stream_response(const Context& ctx, const PreparedResponse& prep, int slot,
                     const SseWriter& write) {
    Stream stream(prep, write);
    stream.run(ctx, slot);
}

}  // namespace lgc::api
