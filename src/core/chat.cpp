#include "core/chat.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <set>
#include <fstream>
#include <sstream>

#include <minja/chat-template.hpp>

#include "core/reasoning.h"
#include "core/toolcall.h"
#include "core/markers.h"
#include "util/log.h"
#include "util/text.h"

namespace lgc {
namespace {

// "0.45" -> 0.45: the whole string a finite decimal number (no name, no trailing text)
bool effort_number(std::string_view s, double& out) {
    if (s.empty() || s.size() > 32) return false;
    const std::string t(s);
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || errno != 0 || !std::isfinite(v)) return false;
    if (t.find_first_of("xXpPnNiI") != std::string::npos) return false;   // hex, nan, inf
    out = v;
    return true;
}

using json = nlohmann::json;

bool known_role(const std::string& r) {
    return r == "system" || r == "developer" || r == "user" || r == "assistant" || r == "tool";
}

// OpenAI allows `content` to be either a string or an array of typed parts.
// 1.2.0 takes the `image_url` part when a multimodal projector is loaded
// (docs/milestone-1.2.0.md); its marker joins the text in place, and the part
// is recorded in `images` so the backend can read the bytes. Every other type
// is still a hard error rather than a silent drop.
std::optional<std::string> read_content(const json& v, std::string& out,
                                        std::vector<ImagePart>& images, size_t index) {
    if (v.is_null()) {
        out.clear();
        return std::nullopt;
    }
    if (v.is_string()) {
        out = v.get<std::string>();
        return std::nullopt;
    }
    if (!v.is_array()) {
        return log::format("messages[%zu].content must be a string, an array, or null", index);
    }

    std::string joined;
    for (const json& part : v) {
        if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) {
            return log::format("messages[%zu].content parts must be typed objects", index);
        }
        const std::string type = part["type"].get<std::string>();
        if (type == "image_url") {
            if (!part.contains("image_url") || !part["image_url"].is_object() ||
                !part["image_url"].contains("url") || !part["image_url"]["url"].is_string()) {
                return log::format("messages[%zu].content: image_url part needs image_url.url", index);
            }
            ImagePart img;
            img.url = part["image_url"]["url"].get<std::string>();
            images.push_back(std::move(img));
            joined += kMediaMarker;
            continue;
        }
        if (type != "text") {
            return log::format(
                "messages[%zu].content: part type '%s' is not supported (text and image_url "
                "are; audio input belongs to the transcription route)",
                index, type.c_str());
        }
        if (!part.contains("text") || !part["text"].is_string()) {
            return log::format("messages[%zu].content: text part is missing 'text'", index);
        }
        joined += part["text"].get<std::string>();
    }
    out = std::move(joined);
    return std::nullopt;
}

std::optional<std::string> read_tool_calls(const json& v, std::vector<ToolCall>& out,
                                           size_t index) {
    if (!v.is_array()) return log::format("messages[%zu].tool_calls must be an array", index);

    for (const json& c : v) {
        if (!c.is_object() || !c.contains("function") || !c["function"].is_object()) {
            return log::format("messages[%zu].tool_calls entries need a 'function' object", index);
        }
        ToolCall call;
        if (c.contains("id") && c["id"].is_string()) call.id = c["id"].get<std::string>();

        const json& fn = c["function"];
        if (!fn.contains("name") || !fn["name"].is_string()) {
            return log::format("messages[%zu].tool_calls: function.name is required", index);
        }
        call.name = fn["name"].get<std::string>();
        if (fn.contains("arguments")) {
            const json& a = fn["arguments"];
            call.arguments = a.is_string() ? a.get<std::string>() : a.dump();
        } else {
            call.arguments = "{}";
        }
        out.push_back(std::move(call));
    }
    return std::nullopt;
}

std::optional<std::string> read_stop(const json& v, SamplerOverrides& s) {
    if (v.is_null()) return std::nullopt;

    std::vector<std::string> stop;
    if (v.is_string()) {
        stop.push_back(v.get<std::string>());
    } else if (v.is_array()) {
        for (const json& e : v) {
            if (!e.is_string()) return "stop entries must be strings";
            stop.push_back(e.get<std::string>());
        }
    } else {
        return "stop must be a string or an array of strings";
    }

    // An empty stop string matches everywhere and would end every generation
    // before the first token.
    for (const std::string& e : stop) {
        if (e.empty()) return "stop entries must not be empty";
    }
    s.stop = std::move(stop);
    return std::nullopt;
}

// Reads the sampler fields shared by both endpoints.
std::optional<std::string> read_sampler(const json& b, SamplerOverrides& s) {
    auto num = [&](const char* key, std::optional<float>& dst) -> std::optional<std::string> {
        if (!b.contains(key) || b[key].is_null()) return std::nullopt;
        if (!b[key].is_number()) return log::format("%s must be a number", key);
        dst = b[key].get<float>();
        return std::nullopt;
    };
    // Read as int64 and range-check before narrowing: get<int>() on a value
    // that does not fit wraps silently, and a client that asked for 2^33 tokens
    // would quietly get four.
    auto integer = [&](const char* key, std::optional<int>& dst) -> std::optional<std::string> {
        if (!b.contains(key) || b[key].is_null()) return std::nullopt;
        if (!b[key].is_number_integer()) return log::format("%s must be an integer", key);
        const int64_t v = b[key].get<int64_t>();
        if (v < INT32_MIN || v > INT32_MAX) {
            return log::format("%s is out of range: %lld", key, static_cast<long long>(v));
        }
        dst = static_cast<int>(v);
        return std::nullopt;
    };

    if (auto e = num("temperature", s.temperature)) return e;
    if (auto e = num("top_p", s.top_p)) return e;
    if (auto e = num("min_p", s.min_p)) return e;
    if (auto e = num("repetition_penalty", s.repetition_penalty)) return e;
    if (auto e = num("presence_penalty", s.presence_penalty)) return e;
    if (auto e = num("frequency_penalty", s.frequency_penalty)) return e;
    if (auto e = integer("top_k", s.top_k)) return e;
    if (auto e = integer("max_tokens", s.max_tokens)) return e;
    // OpenAI's newer name for the same field; explicit max_tokens wins.
    if (!s.max_tokens) {
        if (auto e = integer("max_completion_tokens", s.max_tokens)) return e;
    }

    // llama.cpp's older name for the token budget. -1 is llama.cpp's default
    // ("unset") and leaves max_tokens alone; 0 means evaluate the prompt only
    // and has no arcint equivalent, so it is refused. Explicit max_tokens wins.
    if (!b.contains("n_predict") || b["n_predict"].is_null()) {
    } else if (!b["n_predict"].is_number_integer()) {
        return "n_predict must be an integer";
    } else {
        const int64_t v = b["n_predict"].get<int64_t>();
        if (v == -1) {
            // unset, as llama.cpp reads it
        } else if (v < 1) {
            const char* why = request_field_refusal_reason("n_predict");
            return log::format("n_predict is not served: %s",
                               why != nullptr ? why : "n_predict 0 is not served");
        } else if (v > INT32_MAX) {
            return "n_predict is out of range";
        } else if (!s.max_tokens) {
            s.max_tokens = static_cast<int>(v);
        }
    }

    if (b.contains("seed") && !b["seed"].is_null()) {
        if (!b["seed"].is_number_integer()) return "seed must be an integer";
        s.seed = static_cast<uint64_t>(b["seed"].get<int64_t>());
    }
    if (b.contains("ignore_eos") && !b["ignore_eos"].is_null()) {
        if (!b["ignore_eos"].is_boolean()) return "ignore_eos must be a boolean";
        s.ignore_eos = b["ignore_eos"].get<bool>();
    }
    // clean-turns: while a think block is open, the turn-ending token is not a
    // legal next token. Non-standard, so it is named; a request that sends
    // neither keeps the operator's setting.
    if (b.contains("think_eog_mask") && !b["think_eog_mask"].is_null()) {
        if (!b["think_eog_mask"].is_boolean()) return "think_eog_mask must be a boolean";
        s.think_eog_mask = b["think_eog_mask"].get<bool>();
    }
    // clean-turns step 2: constrain the tool-call form to the declared schemas.
    // Non-standard, so it is named; a request that sends neither keeps the
    // operator's setting. A no-op when the request declared no tools.
    if (b.contains("tool_grammar") && !b["tool_grammar"].is_null()) {
        if (!b["tool_grammar"].is_boolean()) return "tool_grammar must be a boolean";
        s.tool_grammar = b["tool_grammar"].get<bool>();
    }
    // The thinking budget for this request; 0 turns the operator's off for it.
    if (auto e = integer("think_budget", s.think_budget)) return e;
    // loop-guard: the request's own rung, overriding the operator's flag for
    // this request only. Non-standard, so it is named; absent keeps the flag.
    if (b.contains("loop_guard") && !b["loop_guard"].is_null()) {
        if (!b["loop_guard"].is_string())
            return "loop_guard must be one of off, detect, nudge, slap, door, ladder, ladder-nodoor";
        const std::string name = b["loop_guard"].get<std::string>();
        const auto mode = loop_guard_parse(name);
        if (!mode) return log::format("loop_guard must be off|detect|nudge|slap|door|ladder|ladder-nodoor, got '%s'", name.c_str());
        s.loop_guard = *mode;
    }
    // llava: the answer row after the think block, for an A/B in one process.
    // Absent keeps the operator's setting; a named field wins for this request.
    if (auto e = num("answer_temperature", s.answer_temperature)) return e;
    if (auto e = num("answer_top_p", s.answer_top_p)) return e;
    if (auto e = num("answer_min_p", s.answer_min_p)) return e;
    if (auto e = num("answer_presence_penalty", s.answer_presence_penalty)) return e;
    if (auto e = num("answer_frequency_penalty", s.answer_frequency_penalty)) return e;
    if (auto e = integer("answer_top_k", s.answer_top_k)) return e;
    if (b.contains("stop")) {
        if (auto e = read_stop(b["stop"], s)) return e;
    }
    if (b.contains("stop_token_ids") && !b["stop_token_ids"].is_null()) {
        if (!b["stop_token_ids"].is_array()) return "stop_token_ids must be an array";
        std::vector<int> ids;
        for (const json& e : b["stop_token_ids"]) {
            if (!e.is_number_integer()) return "stop_token_ids entries must be integers";
            const int64_t v = e.get<int64_t>();
            if (v < INT32_MIN || v > INT32_MAX) return "stop_token_ids entries are out of range";
            ids.push_back(static_cast<int>(v));
        }
        s.stop_token_ids = std::move(ids);
    }

    if (b.contains("n") && !b["n"].is_null()) {
        if (!b["n"].is_number_integer() || b["n"].get<int64_t>() != 1) {
            // No n > 1 in v1: one slot serves one sequence, and fanning out
            // silently would misreport usage.
            return "n must be 1 (multiple choices per request are not supported)";
        }
    }

    return std::nullopt;
}

std::optional<std::string> read_stream(const json& b, bool& stream, bool& include_usage) {
    if (b.contains("stream") && !b["stream"].is_null()) {
        if (!b["stream"].is_boolean()) return "stream must be a boolean";
        stream = b["stream"].get<bool>();
    }
    if (b.contains("stream_options") && !b["stream_options"].is_null()) {
        const json& so = b["stream_options"];
        if (!so.is_object()) return "stream_options must be an object";
        if (so.contains("include_usage") && !so["include_usage"].is_null()) {
            if (!so["include_usage"].is_boolean()) {
                return "stream_options.include_usage must be a boolean";
            }
            include_usage = so["include_usage"].get<bool>();
        }
    }
    return std::nullopt;
}

// llama.cpp server's cache_prompt. True (the default) lets a request reuse
// the lane's KV; false evaluates its prompt in full. A typed non-boolean is
// refused rather than read as either.
std::optional<std::string> read_cache_prompt(const json& b, bool& cache_prompt) {
    if (!b.contains("cache_prompt") || b["cache_prompt"].is_null()) return std::nullopt;
    if (!b["cache_prompt"].is_boolean()) return "cache_prompt must be a boolean";
    cache_prompt = b["cache_prompt"].get<bool>();
    return std::nullopt;
}

// The arcint extension namespace, shared by the chat and completions routes.
// The one field both serve is `timings`; anything else is refused by name
// rather than accepted and dropped. `v` is optional on these routes (the
// Responses surface requires it); absent keeps today's body exactly.
std::optional<std::string> read_arcint(const json& body, bool& timings) {
    if (!body.contains("arcint") || body["arcint"].is_null()) return std::nullopt;
    const json& a = body["arcint"];
    if (!a.is_object()) return "arcint must be an object";
    for (auto it = a.begin(); it != a.end(); ++it) {
        if (it.key() == "timings") {
            if (!it.value().is_boolean()) return "arcint.timings must be a boolean";
            timings = it.value().get<bool>();
            continue;
        }
        if (it.key() == "v") {
            if (!it.value().is_number_integer() || it.value().get<int64_t>() != 1)
                return "arcint.v must be 1 when it is sent";
            continue;
        }
        return log::format("arcint.%s is not served in this build", it.key().c_str());
    }
    return std::nullopt;
}

// The fields benchmark clients send that this build does not serve and that
// would change the result if dropped. The tree's pattern for an unsupported
// option is a refusal by name (n > 1, `speed`, unknown `arcint.*`), not a
// silent drop. Values at the field's own default change nothing and are
// accepted. Fields this build does serve (seed, ignore_eos, stop,
// stop_token_ids, top_k/top_p/min_p/temperature, penalties, max_tokens,
// n_predict >= 1, echo) are read elsewhere and are not in this list.
//
// Every refusal's reason comes from request_field_refusals() below; the same
// rows are listed in the release notes.

bool is_positive_int(const json& v) { return v.is_number_integer() && v.get<int64_t>() > 0; }
bool is_nonempty_string(const json& v) { return v.is_string() && !v.get<std::string>().empty(); }
bool is_nonempty_array(const json& v) { return v.is_array() && !v.empty(); }
bool is_nonempty_object(const json& v) { return v.is_object() && !v.empty(); }
bool is_true(const json& v) { return v.is_boolean() && v.get<bool>(); }
bool is_false(const json& v) { return v.is_boolean() && !v.get<bool>(); }
bool any_present(const json&) { return true; }
bool nonempty_array_or_string(const json& v) {
    return (v.is_array() && !v.empty()) || (is_nonempty_string(v));
}
bool logit_bias_present(const json& v) {
    return (v.is_object() && !v.empty()) || (v.is_array() && !v.empty());
}
bool not_text_response_format(const json& v) {
    return !(v.is_object() && v.value("type", std::string()) == "text");
}
bool sigma_not_minus_one(const json& v) { return !v.is_number() || v.get<double>() != -1.0; }
bool n_predict_refused(const json& v) {
    if (!v.is_number_integer()) return true;
    const int64_t n = v.get<int64_t>();
    return n == 0 || n < -1;
}
bool logprobs_asks(const json& v) { return is_true(v) || is_positive_int(v); }
bool best_of_not_one(const json& v) { return !v.is_number_integer() || v.get<int64_t>() != 1; }
bool truncate_not_minus_one(const json& v) {
    return !(v.is_number_integer() && v.get<int64_t>() == -1);
}
bool float_not_one(const json& v) { return !v.is_number() || v.get<double>() != 1.0; }
bool float_not_zero(const json& v) { return !v.is_number() || v.get<double>() != 0.0; }
bool int_not_zero(const json& v) { return !v.is_number_integer() || v.get<int64_t>() != 0; }

// One warning per accepted-and-ignored field per process, naming the field: a
// client that sends the field on every request does not fill the log.
void warn_ignored_field_once(const char* field, const char* why) {
    static std::mutex mu;
    static std::set<std::string> seen;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (!seen.insert(field).second) return;
    }
    log::warn("request", "%s is accepted and ignored: %s (this warning is printed once per process)",
              field, why != nullptr ? why : "this build does not serve it");
}

std::optional<std::string> read_result_changing_fields(const json& b) {
    struct Rule {
        const char* field;
        bool (*trips)(const json&);
    };
    static const Rule kRules[] = {
        {"min_tokens", is_positive_int},
        {"cache_salt", is_nonempty_string},
        {"n_probs", is_positive_int},
        {"logprobs", logprobs_asks},
        {"min_keep", is_positive_int},
        {"top_logprobs", is_positive_int},
        {"prompt_logprobs", any_present},
        {"samplers", nonempty_array_or_string},
        {"return_tokens", is_true},
        {"return_progress", is_true},
        {"timings_per_token", is_true},
        {"response_fields", nonempty_array_or_string},
        {"logit_bias", logit_bias_present},
        {"grammar", is_nonempty_string},
        {"json_schema", is_nonempty_object},
        {"response_format", not_text_response_format},
        {"best_of", best_of_not_one},
        {"use_beam_search", is_true},
        {"bad_words", is_nonempty_array},
        {"allowed_token_ids", is_nonempty_array},
        {"truncate_prompt_tokens", truncate_not_minus_one},
        {"typical_p", float_not_one},
        {"mirostat", int_not_zero},
        {"dynatemp_range", float_not_zero},
        {"dynatemp_exponent", float_not_one},
        {"xtc_probability", float_not_zero},
        {"tfs_z", float_not_one},
        {"top_n_sigma", sigma_not_minus_one},
        {"n_predict", n_predict_refused},
        {"dry_multiplier", float_not_zero},
        {"include_stop_str_in_output", is_true},
        {"skip_special_tokens", is_false},
        {"spaces_between_special_tokens", is_false},
        {"chat_format", any_present},
    };
    for (const Rule& r : kRules) {
        if (!b.contains(r.field) || b[r.field].is_null()) continue;
        if (!r.trips(b[r.field])) continue;
        const char* why = request_field_refusal_reason(r.field);
        if (!request_field_refused(r.field)) {
            warn_ignored_field_once(r.field, why);
            continue;
        }
        return log::format("%s is not served: %s", r.field,
                           why != nullptr ? why : "this build does not serve it");
    }
    return std::nullopt;
}

}  // namespace

// One list, two readers: read_result_changing_fields() and the n_predict
// check take every refusal's reason from here; the same rows are listed in the
// release notes. A field's value at its own default is accepted.
const RequestFieldRefusal kRequestFieldRefusals[] = {
    {"min_tokens", "this build cannot force a minimum length; use max_tokens or stop", true},
    {"cache_salt", "this build has no salted KV cache; an unsalted reuse would cross tenants", true},
    {"n_probs", "this build returns no token probabilities; send 0 or omit it", false},
    {"logprobs", "this build returns no token probabilities; send 0/false or omit it", false},
    {"min_keep", "min_keep is a sampler floor for the candidate list; this build serves one sampler row and cannot honour it", false},
    {"top_logprobs", "this build returns no token probabilities; send 0 or null", false},
    {"prompt_logprobs", "this build returns no prompt logprobs", true},
    {"samplers", "the sampler order is the operator's; send no order or omit it", false},
    {"return_tokens", "this build writes no raw token ids in the response", false},
    {"return_progress", "this build emits no prompt-processing progress events", false},
    {"timings_per_token", "this build reports timings once per request, not per token", false},
    {"response_fields", "this build writes a fixed response body", false},
    {"logit_bias", "logit_bias changes the distribution; it is not applied here", true},
    {"grammar", "request-time grammars are not served; --tool-grammar is the operator's switch", true},
    {"json_schema", "request-time grammars are not served; --tool-grammar is the operator's switch", true},
    {"response_format", "JSON mode is not enforced; the answer is the model's own text (--tool-grammar constrains tool calls only)", false},
    {"best_of", "one slot serves one sequence; only 1 is accepted", true},
    {"use_beam_search", "beam search is not served; one sequence, one sampler", true},
    {"bad_words", "bad_words would change the distribution; it is not applied here", true},
    {"allowed_token_ids", "allowed_token_ids would change the distribution; it is not applied here", true},
    {"truncate_prompt_tokens", "prompt truncation is not served; only -1 (no truncation) is accepted", true},
    {"n_predict", "n_predict 0 would evaluate the prompt only; only -1 (unset) and >= 1 are accepted; use max_tokens for a token budget", true},
    {"typical_p", "the served sampler has no typical sampling; use top_p", false},
    {"mirostat", "mirostat sampling is not served; the served sampler is one row", false},
    {"dynatemp_range", "dynamic temperature is not served", false},
    {"dynatemp_exponent", "dynamic temperature is not served", false},
    {"xtc_probability", "XTC sampling is not served", false},
    {"tfs_z", "tail-free sampling is not served", false},
    {"top_n_sigma", "sigma-based truncation is not served", false},
    {"dry_multiplier", "DRY repetition breaking is not served (loop_guard is the served one)", false},
    {"include_stop_str_in_output", "the stop string is never echoed into the text", true},
    {"skip_special_tokens", "special tokens are decoded out; false would ask for text this build cannot produce", true},
    {"spaces_between_special_tokens", "special tokens are decoded out, so the spacing switch changes nothing this build writes", false},
    {"chat_format", "the chat template is the model's, chosen by the operator; a request cannot replace it", true},
};

const RequestFieldRefusal* request_field_refusals() { return kRequestFieldRefusals; }

size_t request_field_refusal_count() {
    return sizeof(kRequestFieldRefusals) / sizeof(kRequestFieldRefusals[0]);
}

bool request_field_refused(const char* field) {
    if (field == nullptr) return false;
    for (const RequestFieldRefusal& r : kRequestFieldRefusals)
        if (std::string_view(r.field) == field) return r.refused;
    return false;
}

const char* request_field_refusal_reason(const char* field) {
    if (field == nullptr) return nullptr;
    for (const RequestFieldRefusal& r : kRequestFieldRefusals)
        if (std::string_view(r.field) == field) return r.reason;
    return nullptr;
}

std::optional<std::string> parse_chat_request(const nlohmann::ordered_json& wire, ChatRequest& out) {
    if (!wire.is_object()) return "request body must be a JSON object";
    // The field readers below read values, not key order, and take
    // nlohmann::json. This one sorted view of the arrived body serves them;
    // reading each of them from `wire` would copy the whole body per call. The
    // order is kept where it reaches a template: the tool objects are read from
    // `wire` itself (below).
    const json body = wire;

    ChatRequest req;
    if (auto e = read_result_changing_fields(body)) return e;
    if (auto e = read_cache_prompt(body, req.cache_prompt)) return e;
    if (body.contains("model") && body["model"].is_string()) {
        req.model = body["model"].get<std::string>();
    }

    if (!body.contains("messages") || !body["messages"].is_array()) {
        return "messages is required and must be an array";
    }
    if (body["messages"].empty()) return "messages must not be empty";

    size_t index = 0;
    for (const json& m : body["messages"]) {
        if (!m.is_object()) return log::format("messages[%zu] must be an object", index);

        ChatMessage msg;
        if (!m.contains("role") || !m["role"].is_string()) {
            return log::format("messages[%zu].role is required", index);
        }
        msg.role = m["role"].get<std::string>();
        if (!known_role(msg.role)) {
            return log::format("messages[%zu].role '%s' is not a known role", index,
                               msg.role.c_str());
        }

        if (m.contains("content")) {
            if (auto e = read_content(m["content"], msg.content, msg.images, index)) return e;
        }
        if (m.contains("name") && m["name"].is_string()) {
            msg.name = m["name"].get<std::string>();
        }
        if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
            msg.tool_call_id = m["tool_call_id"].get<std::string>();
        }
        if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
            if (auto e = read_tool_calls(m["tool_calls"], msg.tool_calls, index)) return e;
        }
        // OpenAI-compatible clients replay a past assistant turn's reasoning as
        // reasoning_content; it reaches the template as the same field and the
        // template decides what to show (docs/campaigns/feyntalk.md open
        // question 2, operator decision 2026-10-31).
        if (m.contains("reasoning_content") && !m["reasoning_content"].is_null()) {
            if (!m["reasoning_content"].is_string())
                return log::format("messages[%zu].reasoning_content must be a string", index);
            msg.reasoning = m["reasoning_content"].get<std::string>();
        }

        if (msg.role == "tool" && msg.tool_call_id.empty()) {
            return log::format("messages[%zu]: a tool message needs tool_call_id", index);
        }
        // A tool that returns an empty string must still be replayable; forcing
        // the client to invent content would change what the model sees.
        if (msg.content.empty() && msg.tool_calls.empty() && msg.role != "assistant" &&
            msg.role != "tool") {
            return log::format("messages[%zu]: content must not be empty for role '%s'", index,
                               msg.role.c_str());
        }

        req.messages.push_back(std::move(msg));
        ++index;
    }

    // The tool objects are read from the arrived document, not the sorted view:
    // their key order is what the template renders (§3.7's own source of
    // truth), and a client that wrote `name` before `description` (or its
    // schema's keys in its own order) must see that order in the prompt.
    if (wire.contains("tools") && !wire["tools"].is_null()) {
        if (!wire["tools"].is_array()) return "tools must be an array";
        size_t ti = 0;
        for (const nlohmann::ordered_json& t : wire["tools"]) {
            if (!t.is_object()) return log::format("tools[%zu] must be an object", ti);
            if (t.contains("type") && t["type"].is_string() &&
                t["type"].get<std::string>() != "function") {
                return log::format("tools[%zu].type must be 'function'", ti);
            }
            if (!t.contains("function") || !t["function"].is_object()) {
                return log::format("tools[%zu].function is required", ti);
            }
            const nlohmann::ordered_json& fn = t["function"];
            if (!fn.contains("name") || !fn["name"].is_string()) {
                return log::format("tools[%zu].function.name is required", ti);
            }

            ToolSpec spec;
            spec.name = fn["name"].get<std::string>();
            if (fn.contains("description") && fn["description"].is_string()) {
                spec.description = fn["description"].get<std::string>();
            }
            // The grammar and the schema readers take the sorted field view (a
            // nlohmann::json), unchanged from before; the object above is what
            // the template dumps, in the client's key order.
            spec.parameters = fn.contains("parameters") ? json(fn["parameters"]) : json::object();
            spec.tool_json = t;
            req.tools.push_back(std::move(spec));
            ++ti;
        }
    }

    if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
        const json& tc = body["tool_choice"];
        if (tc.is_string()) {
            req.tool_choice = tc.get<std::string>();
            if (req.tool_choice != "auto" && req.tool_choice != "none" &&
                req.tool_choice != "required") {
                return "tool_choice must be 'auto', 'none', 'required', or a function object";
            }
        } else if (tc.is_object()) {
            // {"type":"function","function":{"name":"f"}} forces one named tool.
            // Collapsing it to a bare "required" would drop which one.
            req.tool_choice = "required";
            if (tc.contains("function") && tc["function"].is_object() &&
                tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                req.tool_choice_function = tc["function"]["name"].get<std::string>();
            } else {
                return "tool_choice object must carry function.name";
            }
        } else {
            return "tool_choice must be a string or an object";
        }
    }

    if (body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()) {
        if (!body["parallel_tool_calls"].is_boolean()) return "parallel_tool_calls must be a boolean";
        req.parallel_tool_calls = body["parallel_tool_calls"].get<bool>();
    }

    if (auto e = read_stream(body, req.stream, req.stream_include_usage)) return e;
    if (auto e = read_sampler(body, req.sampler)) return e;

    // The arcint extension namespace, as on /v1/responses. The one field the
    // chat route serves is `timings`; anything else is refused by name rather
    // than accepted and dropped. `v` is optional here (the Responses surface
    // requires it); absent keeps today's body exactly.
    if (auto e = read_arcint(body, req.timings)) return e;

    // OpenAI's own switch. "none"/"off" turn thinking off and every other
    // level on, minimal included (OpenAI's lowest level, not a switch; the
    // /v1/responses route reads it the same way, operator 2026-11-04); a client
    // that also sends chat_template_kwargs.enable_thinking has said it more
    // precisely and wins below. The level itself is kept: template_context
    // hands it to the template (Qwen3.8's reads reasoning_effort).
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        const json& e = body["reasoning_effort"];
        // Inkling's template takes a number in [0, 0.99] as well as a name
        // (chat_template.jinja, emit_thinking_effort): the number reaches the
        // template through the passthrough object unchanged, which is what a
        // chat_template_kwargs.reasoning_effort number does too.
        if (e.is_number()) {
            const double num = e.get<double>();
            if (!(num >= 0.0 && num <= 0.99)) return "reasoning_effort must be in [0, 0.99]";
            req.has_enable_thinking = true;
            req.enable_thinking     = num > 0.0;
            req.chat_template_kwargs["reasoning_effort"] = num;
            req.reasoning_effort_typed_number             = true;
        } else {
            if (!e.is_string()) return "reasoning_effort must be a string or a number in [0, 0.99]";
            const std::string level = e.get<std::string>();
            req.has_enable_thinking = true;
            req.enable_thinking     = level != "none" && level != "off";
            req.reasoning_effort    = level;
            // A number sent as a JSON string ("0.45": pi's thinkingLevelMap values are strings) is
            // kept as the string here, as in 1.7.0 for every template: a template with its own effort
            // map (Inkling's) gets the number in template_context and its range is checked there
            // (check_strict_reasoning_effort); another template ignores a level it does not name.
        }
    }
    if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
        const json& kw = body["chat_template_kwargs"];
        if (!kw.is_object()) return "chat_template_kwargs must be an object";
        // llama-server's dialect: chat_template_kwargs is a passthrough to the
        // template, so its keys are template-specific and an unknown key is not
        // refused. Every key reaches extra_context unchanged; the two switches
        // arcint reads itself are type-checked here. A null value reads as
        // absent, as it always did.
        for (auto it = kw.begin(); it != kw.end(); ++it) {
            if (it.key() == "enable_thinking") {
                if (it.value().is_null()) continue;
                if (!it.value().is_boolean())
                    return "chat_template_kwargs.enable_thinking must be a boolean";
                req.enable_thinking     = it.value().get<bool>();
                req.has_enable_thinking = true;
            } else if (it.key() == "preserve_thinking") {
                if (it.value().is_null()) continue;
                if (!it.value().is_boolean())
                    return "chat_template_kwargs.preserve_thinking must be a boolean";
                req.preserve_thinking     = it.value().get<bool>();
                req.has_preserve_thinking = true;
            } else if (it.key() == "num_loops") {
                // Dory 2.0 per-request explicit loop override; a null reads as absent. Only a JSON
                // integer is a count here (a bool, string or float is refused at prepare, not a
                // silent fallback). The range is validated against the unit's max_loops there.
                if (it.value().is_null()) continue;
                req.has_num_loops    = true;
                req.num_loops_is_int = it.value().is_number_integer() && !it.value().is_boolean();
                if (req.num_loops_is_int) req.num_loops_value = it.value().get<int64_t>();
            }
        }
        json passthrough = json::object();
        for (auto it = kw.begin(); it != kw.end(); ++it)
            if (!it.value().is_null()) passthrough[it.key()] = it.value();
        // a typed numeric reasoning_effort (above) already sits in the kwargs object: the client's
        // own object replaces it only where it names reasoning_effort itself (1.8.0 review S1)
        if (passthrough.contains("reasoning_effort")) req.reasoning_effort_typed_number = false;
        if (req.chat_template_kwargs.is_object() && req.chat_template_kwargs.contains("reasoning_effort") &&
            !passthrough.contains("reasoning_effort"))
            passthrough["reasoning_effort"] = req.chat_template_kwargs["reasoning_effort"];
        req.chat_template_kwargs = std::move(passthrough);
        // One construction, one reserved-key list: the keys minja's context
        // sets itself are refused by name (a client must not override the
        // engine's messages, tools or generation prompt).
        std::string ctx_error;
        (void)template_context(req, ctx_error);
        if (!ctx_error.empty()) return ctx_error;
    }
    // Dory 2.0 per-request loop override: vLLM's extra_body spelling lands as the body's
    // vllm_xargs {num_loops: N}; chat_template_kwargs.num_loops also carries it. The
    // template kwargs value was read above; the top-level vllm_xargs object is read here,
    // and a non-null num_loops wins only when chat_template_kwargs did not name one.
    if (!req.has_num_loops && body.contains("vllm_xargs") && !body["vllm_xargs"].is_null()) {
        const json& xa = body["vllm_xargs"];
        if (!xa.is_object()) return "vllm_xargs must be an object";
        const auto it = xa.find("num_loops");
        if (it != xa.end() && !it->is_null()) {
            req.has_num_loops    = true;
            req.num_loops_is_int = it->is_number_integer() && !it->is_boolean();
            if (req.num_loops_is_int) req.num_loops_value = it->get<int64_t>();
        }
    }

    out = std::move(req);
    return std::nullopt;
}

std::optional<std::string> parse_completion_request(const json& body, CompletionRequest& out) {
    if (!body.is_object()) return "request body must be a JSON object";

    CompletionRequest req;
    if (auto e = read_result_changing_fields(body)) return e;
    if (auto e = read_cache_prompt(body, req.cache_prompt)) return e;
    if (auto e = read_arcint(body, req.timings)) return e;
    if (body.contains("model") && body["model"].is_string()) {
        req.model = body["model"].get<std::string>();
    }

    if (!body.contains("prompt")) return "prompt is required";
    const json& p = body["prompt"];
    if (p.is_string()) {
        req.prompt = p.get<std::string>();
    } else if (p.is_array() && !p.empty() && p[0].is_number_integer()) {
        // The OpenAI token-id form: one sequence of ids, fed as given. Added
        // for the KLD gate's replay of the reference capture's token windows
        // (CompletionRequest::prompt_ids); a batch of id arrays is still not
        // v1.
        for (const json& t : p) {
            if (!t.is_number_integer() || t.get<int64_t>() < 0) {
                return "a token-id prompt must be an array of non-negative integers";
            }
            req.prompt_ids.push_back(t.get<int>());
        }
    } else if (p.is_array()) {
        // A single-element array of strings is the common client shape.
        // Batches are not v1 (one slot, one sequence).
        if (p.size() != 1 || !p[0].is_string()) {
            return "prompt must be a string, a one-element array of strings, or an array of token ids";
        }
        req.prompt = p[0].get<std::string>();
    } else {
        return "prompt must be a string, a one-element array of strings, or an array of token ids";
    }

    if (body.contains("echo") && !body["echo"].is_null()) {
        if (!body["echo"].is_boolean()) return "echo must be a boolean";
        req.echo = body["echo"].get<bool>();
    }
    if (req.echo && !req.prompt_ids.empty()) {
        return "echo needs a text prompt (a token-id prompt has no text to echo)";
    }

    if (auto e = read_stream(body, req.stream, req.stream_include_usage)) return e;
    if (auto e = read_sampler(body, req.sampler)) return e;

    out = std::move(req);
    return std::nullopt;
}

std::optional<std::string> parse_speech_request(const json& body, SpeechRequest& out) {
    if (!body.is_object()) return "request body must be a JSON object";

    SpeechRequest req;
    if (body.contains("model") && body["model"].is_string()) {
        req.model = body["model"].get<std::string>();
    }

    // OpenAI's `input` is the spoken text.
    if (!body.contains("input") || !body["input"].is_string()) return "input must be a string";
    req.text = body["input"].get<std::string>();
    if (req.text.find_first_not_of(" \t\r\n") == std::string::npos)
        return "input must not be empty (nothing to synthesize)";

    // `voice` picks a server-side enrolled profile (D5); whether it exists is
    // prepare_speech's check, where the server's list is available.
    if (!body.contains("voice") || !body["voice"].is_string()) return "voice must be a string";
    req.voice = body["voice"].get<std::string>();
    if (req.voice.empty()) return "voice must not be empty (it names an enrolled voice)";

    if (body.contains("response_format") && !body["response_format"].is_null()) {
        if (!body["response_format"].is_string()) return "response_format must be a string";
        req.response_format = body["response_format"].get<std::string>();
    }
    if (req.response_format != "wav") {
        return log::format("response_format '%s' is not served: WAV is the only audio container "
                           "(mtmd_helper_gen_audio_outtype WAV)",
                           req.response_format.c_str());
    }

    // OpenAI's `speed` is a playback rate the server does not implement: the
    // model synthesizes at its own sample rate. Accepting it and ignoring it
    // would be the silent divergence DESIGN §3.6 forbids, so anything but 1 is
    // a refusal and it is not carried into the sampler.
    if (body.contains("speed") && !body["speed"].is_null()) {
        if (!body["speed"].is_number()) return "speed must be a number";
        const double speed = body["speed"].get<double>();
        if (speed != 1.0)
            return log::format("speed %.3f is not supported: arcint synthesizes at the model's own "
                               "sample rate (the 1.0 playback rate)",
                               speed);
    }

    if (auto e = read_sampler(body, req.sampler)) return e;

    out = std::move(req);
    return std::nullopt;
}

ToolSchemas tool_schemas(const std::vector<ToolSpec>& tools) {
    ToolSchemas schemas;
    for (const ToolSpec& t : tools) {
        ParamTypes types;
        if (t.parameters.is_object() && t.parameters.contains("properties") &&
            t.parameters["properties"].is_object()) {
            for (const auto& [key, spec] : t.parameters["properties"].items()) {
                if (spec.is_object() && spec.contains("type") && spec["type"].is_string()) {
                    types[key] = spec["type"].get<std::string>();
                }
            }
        }
        schemas[t.name] = std::move(types);
    }
    return schemas;
}

json tool_call_arguments_for_template(const std::string& arguments, bool template_wants_object) {
    if (!template_wants_object) return json(arguments);
    json parsed = json::parse(arguments, nullptr, /*allow_exceptions=*/false);
    if (parsed.is_object()) return parsed;
    return json(arguments);
}

bool is_inkling_template(std::string_view template_src) {
    return template_src.find(markers::kInkMessageUser) != std::string_view::npos &&
           template_src.find(markers::kInkContentImage) != std::string_view::npos;
}

bool is_harmony_template(std::string_view template_src) {
    // A Harmony template writes the turn header and the channel opener, and at
    // least one channel name in its own text; the channel name alone is not
    // enough (a template that renders the word in a sentence is not Harmony's
    // framing).
    return template_src.find(markers::kHarmonyStart) != std::string_view::npos &&
           template_src.find(markers::kHarmonyChannel) != std::string_view::npos &&
           (template_src.find(markers::kHarmonyChannelAnalysis) != std::string_view::npos ||
            template_src.find(markers::kHarmonyChannelFinal) != std::string_view::npos);
}

bool is_muse_glimmer_template(std::string_view template_src) {
    // A Muse Glimmer template writes the turn header, content marker, message
    // closer and ATEM tool-call wrapper. Requiring all four keeps it disjoint
    // from Harmony (which carries a channel marker and no message closer or
    // ATEM wrapper) and from plain text templates.
    return template_src.find(markers::kMuseStart) != std::string_view::npos &&
           template_src.find(markers::kMuseMessage) != std::string_view::npos &&
           template_src.find(markers::kMuseEom) != std::string_view::npos &&
           template_src.find(markers::kAtemCallsOpen) != std::string_view::npos;
}

bool is_dory2_template(std::string_view template_src) {
    // Dory 2.0-4B's template (and Dory1.0-4B's, byte-identical): ChatML framing,
    // the plain think pair, and both of the template's own switches. The two
    // switch names together are the family's signature (Qwen's coder template
    // reads preserve_thinking; no other template in this tree reads both).
    return template_src.find(markers::kTurnStart) != std::string_view::npos &&
           template_src.find(markers::kTurnEnd) != std::string_view::npos &&
           template_src.find(markers::kThinkOpen) != std::string_view::npos &&
           template_src.find(markers::kThinkClose) != std::string_view::npos &&
           template_src.find("medium_effort") != std::string_view::npos &&
           template_src.find("truncate_history_thinking") != std::string_view::npos;
}

std::string chat_template_text(const char* embedded) { return embedded ? embedded : ""; }

ChatDialect dialect_from_template(std::string_view template_src, ChatDialect fallback) {
    if (is_inkling_template(template_src)) return ChatDialect(ChatDialect::Inkling);
    // Harmony is decided by the template ahead of the neutral/Qwen rule: a model
    // the admission table names, and any other unit whose template is Harmony's,
    // speaks it; the table's answer is only the fallback.
    if (is_harmony_template(template_src)) return ChatDialect(ChatDialect::Harmony);
    if (is_muse_glimmer_template(template_src)) return ChatDialect(ChatDialect::MuseGlimmer);
    // Dory 2.0-4B's template (Dory1.0-4B's too: byte-identical): its own dialect,
    // which adds the medium_effort mapping and the bracketed call form on top of
    // the Qwen think pair and XML form the template itself teaches.
    if (is_dory2_template(template_src)) return ChatDialect(ChatDialect::Dory2);
    // The "runs" tier's neutral default becomes Qwen only when the template carries the
    // Qwen call form; a family whose identity is Qwen keeps it (an unmeasured size).
    if (fallback.neutral() &&
        template_src.find(tool_call_open(ChatDialect(ChatDialect::Qwen))) != std::string_view::npos)
        return ChatDialect(ChatDialect::Qwen);
    return fallback;
}

bool reserved_template_context_key(std::string_view key) {
    // The names minja's chat-template context sets before it merges
    // extra_context (third_party/minja/chat-template.hpp, ChatTemplate::apply):
    // messages and add_generation_prompt from Context::make, bos_token and
    // eos_token, strftime_now when the clock is wired, tools when the request
    // declared any. A passthrough key that names one would override the
    // engine's own value.
    static constexpr std::string_view kReserved[] = {
        // The keys minja sets on the render context itself (chat-template.hpp,
        // apply()): the engine's own values, never the client's.
        "messages", "add_generation_prompt", "bos_token", "eos_token", "strftime_now", "tools",
        // The builtins (minja.hpp, Context::builtins()). extra_context is set on
        // a child of that context, so a key naming one shadows the builtin and
        // a template that calls it throws.
        "==", "count", "default", "dictsort", "e", "equalto", "escape", "float", "in",
        "indent", "int", "items", "join", "joiner", "last", "length", "list", "lower", "map",
        "namespace", "raise_exception", "range", "reject", "rejectattr", "replace", "safe", "select",
        "selectattr", "sort", "string", "tojson", "trim", "unique", "upper",
    };
    for (std::string_view r : kReserved)
        if (key == r) return true;
    return false;
}

namespace {
// Whether a template quotes `tok` as a token ('xhigh' or "xhigh"): what taking a
// level looks like in a template's source. A mention inside a sentence (Qwen3.8's
// refusal text "Supported types are xhigh (default), ...") is not one.
bool template_quotes(std::string_view src, std::string_view tok) {
    for (const char q : {'\'', '"'}) {
        const std::string t = std::string(1, q) + std::string(tok) + q;
        if (src.find(t) != std::string_view::npos) return true;
    }
    return false;
}

// The level a client's reasoning_effort reaches the template at, or empty for
// none (operator, 2026-11-04: the GGUF's template is the contract). Only a
// template that reads the variable gets one; the parse-time call, which has no
// template source, gets none. The client's level passes through when the
// template takes it (the real Qwen3.8 template quotes 'high' and maps it to
// xhigh itself); only what the template cannot take is rewritten: minimal is
// OpenAI's lowest level (low), high goes to a template whose top level is
// xhigh, xhigh to one that does not name it (OpenAI's high). A template that
// quotes no list gets low/medium/high as sent. none/off and unknown levels pass
// none, so the template's own default applies.
bool reasoning_effort_is_off(std::string_view level) { return level == "none" || level == "off"; }
bool reasoning_effort_level_known(std::string_view level) {
    return reasoning_effort_is_off(level) || level == "minimal" || level == "low" ||
           level == "medium" || level == "high" || level == "xhigh";
}

std::string template_reasoning_effort(std::string_view level, std::string_view src) {
    if (src.find("reasoning_effort") == std::string_view::npos) return {};
    if (is_inkling_template(src)) {
        // Inkling's effort_map takes all seven names, minimal and max included,
        // and each has its own value (0.1 vs 0.2): pass the name verbatim, no
        // nearest-level rewrite. none is its 0.0, not an off switch.
        for (const char* l : {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
            if (level == l && template_quotes(src, l)) return std::string(l);
        // "off" is the switch other clients send for no reasoning: Inkling's
        // name for it is none (0.0); without this it fell to the default 0.9
        if (level == "off" && template_quotes(src, "none")) return "none";
        return {};
    }
    const std::string_view l = level == "minimal" ? std::string_view("low") : level;
    if (l != "low" && l != "medium" && l != "high" && l != "xhigh") return {};
    if (template_quotes(src, l)) return std::string(l);
    if (l == "high" && template_quotes(src, "xhigh")) return "xhigh";
    if (l == "xhigh") return "high";
    return std::string(l);
}
}  // namespace

std::optional<std::string> load_chat_template_file(const std::string& path, std::string& text) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec))
        return "--chat-template-file " + path + ": not a readable file";
    std::ifstream in(path, std::ios::binary);
    if (!in) return "--chat-template-file " + path + ": cannot be opened";
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) return "--chat-template-file " + path + ": read failed";
    const std::string body = ss.str();
    if (body.find_first_not_of(" \t\r\n") == std::string::npos)
        return "--chat-template-file " + path + ": the file is empty";
    // Parsed the way the backend will (no bos/eos text: the parse does not need
    // them), so a syntax error fails before a model load, not after it.
    try {
        minja::chat_template probe(body, "", "");
    } catch (const std::exception& e) {
        return "--chat-template-file " + path + ": the template does not parse: " + e.what();
    }
    text = body;
    return std::nullopt;
}

std::vector<std::string> template_reasoning_effort_levels(std::string_view template_src) {
    std::vector<std::string> out;
    if (template_src.find("reasoning_effort") == std::string_view::npos) return out;
    if (is_inkling_template(template_src)) {
        for (const char* l : {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
            if (template_quotes(template_src, l)) out.emplace_back(l);
        return out;
    }
    for (const char* l : {"low", "medium", "high", "xhigh"})
        if (template_quotes(template_src, l)) out.emplace_back(l);
    return out;
}

namespace {
bool effort_ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

std::string effort_lower(std::string_view w) {
    std::string out(w);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// Whether the branch an `if` tag opens (the tag ends after `from`) raises: a
// raise_exception before that branch's own endif, else or elif. A guard whose branch
// only sets a default does not close the set.
bool guard_branch_raises(std::string_view src, size_t from) {
    size_t i = src.find("%}", from);
    if (i == std::string_view::npos) return false;
    i += 2;
    int depth = 0;
    for (;;) {
        const size_t t = src.find("{%", i);
        const std::string_view text = src.substr(i, t == std::string_view::npos ? std::string_view::npos : t - i);
        if (text.find("raise_exception") != std::string_view::npos) return true;
        if (t == std::string_view::npos) return false;
        size_t k = t + 2;
        while (k < src.size() && (src[k] == '-' || src[k] == '+' || std::isspace(static_cast<unsigned char>(src[k]))))
            ++k;
        size_t e = k;
        while (e < src.size() && std::isalpha(static_cast<unsigned char>(src[e]))) ++e;
        const std::string_view kw  = src.substr(k, e - k);
        const size_t           end = src.find("%}", e);
        if (end == std::string_view::npos) return false;
        if (kw == "if") {
            ++depth;
        } else if (kw == "endif") {
            if (depth == 0) return false;
            --depth;
        } else if ((kw == "else" || kw == "elif") && depth == 0) {
            return false;
        } else if (src.substr(e, end - e).find("raise_exception") != std::string_view::npos) {
            return true;   // {% set x = raise_exception(...) %}
        }
        i = end + 2;
    }
}

// The ladder a level outside a closed set is placed on; -1 for a word not on it.
int reasoning_effort_rank(std::string_view w) {
    if (w == "minimal") return 0;
    if (w == "low") return 1;
    if (w == "medium") return 2;
    if (w == "high") return 3;
    if (w == "xhigh") return 4;
    if (w == "max" || w == "ultra") return 5;
    return -1;
}
}  // namespace

std::vector<std::string> template_reasoning_effort_set(std::string_view src) {
    std::vector<std::string> out;
    if (is_inkling_template(src)) return out;
    if (is_muse_glimmer_template(src) && src.find("reasoning_effort") != std::string_view::npos &&
        src.find("raise_exception") != std::string_view::npos) {
        for (const char* l : {"low", "medium", "high", "xhigh"})
            if (template_quotes(src, l)) out.emplace_back(l);
        if (!out.empty()) return out;
    }
    static constexpr std::string_view kGuard = "reasoning_effort not in (";
    for (size_t at = src.find(kGuard); at != std::string_view::npos; at = src.find(kGuard, at + 1)) {
        // resolved_reasoning_effort (Qwen3.8's) is the template's own value after its own mapping
        if (at > 0 && effort_ident_char(src[at - 1])) continue;
        const size_t open  = at + kGuard.size();
        const size_t close = src.find(')', open);
        if (close == std::string_view::npos) break;
        if (!guard_branch_raises(src, close)) continue;   // a default, not a refusal
        const std::string_view list = src.substr(open, close - open);
        for (size_t i = 0; i < list.size(); ++i) {
            const char q = list[i];
            if (q != '\'' && q != '"') continue;
            const size_t end = list.find(q, i + 1);
            if (end == std::string_view::npos) break;
            out.emplace_back(list.substr(i + 1, end - i - 1));
            i = end;
        }
        if (!out.empty()) return out;
    }
    return out;
}

bool reasoning_effort_off_alias(std::string_view level) {
    const std::string w = effort_lower(level);
    return w == "none" || w == "off" || w == "false" || w == "0" || w == "disabled";
}

bool reasoning_effort_passes_unchanged(std::string_view level, const std::vector<std::string>& set) {
    return reasoning_effort_off_alias(level) && std::find(set.begin(), set.end(), "off") == set.end();
}

std::string map_reasoning_effort_to_set(std::string_view level, const std::vector<std::string>& set) {
    const auto has = [&](std::string_view l) { return std::find(set.begin(), set.end(), l) != set.end(); };
    if (has(level)) return std::string(level);
    const std::string folded = effort_lower(level);
    if (has(folded)) return folded;
    if (reasoning_effort_off_alias(folded)) return has("off") ? std::string("off") : std::string();
    const int r = reasoning_effort_rank(folded);
    if (r < 0) return {};
    std::string best;
    int         best_d = 0, best_r = -1;
    for (const std::string& m : set) {
        const int mr = reasoning_effort_rank(m);
        if (mr < 0) continue;
        const int d = mr > r ? mr - r : r - mr;
        if (best_r < 0 || d < best_d || (d == best_d && mr > best_r)) {
            best   = m;
            best_d = d;
            best_r = mr;
        }
    }
    return best;
}

std::string reasoning_effort_set_text(const std::vector<std::string>& set) {
    std::string out;
    for (const std::string& l : set) out += (out.empty() ? "" : ", ") + l;
    return out;
}

std::optional<std::string> check_strict_reasoning_effort(const ChatRequest& req,
                                                         const std::vector<std::string>& levels) {
    const auto has = [&](std::string_view l) {
        return std::find(levels.begin(), levels.end(), l) != levels.end();
    };
    const auto known = [&](const std::string& v) {
        if (double n = 0.0; effort_number(v, n)) return n >= 0.0 && n <= 0.99;   // "0.45"
        return v == "off" ? has("none") : has(v);
    };
    const auto refuse = [&](const std::string& v) {
        std::string allowed;
        for (const std::string& l : levels) allowed += (allowed.empty() ? "\"" : ", \"") + l + "\"";
        return "reasoning_effort \"" + v + "\" is not one this model takes: one of " + allowed +
               (has("none") ? ", \"off\" (= \"none\")" : "") + ", or a number in [0, 0.99]";
    };
    if (req.chat_template_kwargs.is_object()) {
        const auto it = req.chat_template_kwargs.find("reasoning_effort");
        if (it != req.chat_template_kwargs.end() && !it->is_null()) {   // the explicit kwarg wins
            if (it->is_number()) {
                const double n = it->get<double>();
                if (!(n >= 0.0 && n <= 0.99)) return std::string("reasoning_effort must be in [0, 0.99]");
                return std::nullopt;
            }
            if (!it->is_string()) return std::string("reasoning_effort must be a string or a number in [0, 0.99]");
            const std::string v = it->get<std::string>();
            if (!known(v)) return refuse(v);
            return std::nullopt;
        }
    }
    if (!req.reasoning_effort.empty() && !known(req.reasoning_effort)) return refuse(req.reasoning_effort);
    return std::nullopt;
}

EffectiveEffort effective_reasoning_effort(const ChatRequest& req) {
    EffectiveEffort e;
    if (req.chat_template_kwargs.is_object()) {
        const auto it = req.chat_template_kwargs.find("reasoning_effort");
        if (it != req.chat_template_kwargs.end()) {   // the explicit kwarg wins over the typed field
            e.present   = true;
            e.is_string = it->is_string();
            if (e.is_string) e.level = it->get<std::string>();
            return e;
        }
    }
    if (!req.reasoning_effort.empty()) {
        e.present = true;
        e.level   = req.reasoning_effort;
    }
    return e;
}

bool client_enable_thinking_true(const ChatRequest& req) {
    if (!req.chat_template_kwargs.is_object()) return false;
    const auto it = req.chat_template_kwargs.find("enable_thinking");
    return it != req.chat_template_kwargs.end() && it->is_boolean() && it->get<bool>();
}

nlohmann::json template_context(const ChatRequest& req, std::string& error,
                                std::string_view template_src) {
    error.clear();
    nlohmann::json extra = nlohmann::json::object();
    if (req.chat_template_kwargs.is_object()) {
        for (auto it = req.chat_template_kwargs.begin(); it != req.chat_template_kwargs.end(); ++it) {
            if (reserved_template_context_key(it.key())) {
                if (error.empty())
                    error = "chat_template_kwargs." + it.key() +
                            " is reserved by the template context (the engine sets it); remove it";
                continue;
            }
            log::debug("req", "chat_template_kwargs.%s reaches the template context",
                       it.key().c_str());
            extra[it.key()] = it.value();
        }
    }
    const bool inkling = is_inkling_template(template_src);
    if (inkling && extra.contains("reasoning_effort") && extra["reasoning_effort"] == "off")
        extra["reasoning_effort"] = "none";
    if (double n = 0.0; inkling && extra.contains("reasoning_effort") && extra["reasoning_effort"].is_string() &&
                        effort_number(extra["reasoning_effort"].get<std::string>(), n))
        extra["reasoning_effort"] = n;
    if (req.has_enable_thinking) extra["enable_thinking"] = req.enable_thinking;
    if (req.has_preserve_thinking) extra["preserve_thinking"] = req.preserve_thinking;
    // The explicit kwarg wins (it is already in extra), as enable_thinking does:
    // effective_reasoning_effort is the one place that decides it.
    if (const EffectiveEffort eff = effective_reasoning_effort(req);
        eff.present && !req.chat_template_kwargs.contains("reasoning_effort")) {
        if (double n = 0.0; inkling && effort_number(eff.level, n)) {   // "0.45": Inkling takes the number
            extra["reasoning_effort"] = n;
            return extra;
        }
        const std::string level = template_reasoning_effort(eff.level, template_src);
        if (!level.empty()) {
            log::debug("req", "reasoning_effort %s reaches the template context as %s",
                       eff.level.c_str(), level.c_str());
            extra["reasoning_effort"] = level;
        }
    }
    // A template that guards reasoning_effort with a closed set (Qwen4's: xhigh, high,
    // low, off) raises on any other name, and on a level beside enable_thinking=false.
    // enable_thinking=false wins: no level. Otherwise the level (the kwarg's or the typed
    // one, effective_reasoning_effort) goes to the set's nearest one, and a level that maps
    // to off goes with enable_thinking=false, unless the client's own enable_thinking=true
    // says otherwise (then no level: the template's default, as on Qwen3.8). An off word
    // against a set without off passes as before this mapping existed; a word with no
    // level in the set passes none (prepare_chat has answered it with a 400 naming the
    // set). A non-string kwarg passes unchanged, as before.
    if (const std::vector<std::string> set = template_reasoning_effort_set(template_src); !set.empty()) {
        const EffectiveEffort eff = effective_reasoning_effort(req);
        if (req.has_enable_thinking && !req.enable_thinking) {
            extra.erase("reasoning_effort");
        } else if (eff.present && eff.is_string && !reasoning_effort_passes_unchanged(eff.level, set)) {
            const std::string level = map_reasoning_effort_to_set(eff.level, set);
            extra.erase("reasoning_effort");
            if (level == "off") {
                if (!client_enable_thinking_true(req)) {
                    extra["reasoning_effort"] = level;
                    extra["enable_thinking"]  = false;
                }
            } else if (!level.empty()) {
                extra["reasoning_effort"] = level;
            }
        }
    }
    // Inkling's template ignores enable_thinking and reads only reasoning_effort,
    // with 0.9 for an absent one: a client that switched thinking off and named
    // no level gets none (0.0), the template's own off. The card's caveat holds:
    // none is the template's lowest setting, not a guarantee of no reasoning.
    if (inkling && !extra.contains("reasoning_effort") && req.has_enable_thinking && !req.enable_thinking)
        extra["reasoning_effort"] = "none";
    // Muse Glimmer's template also ignores enable_thinking, defaults to 'xhigh',
    // and raises on any reasoning_effort outside {low, medium, high, xhigh}. An
    // explicit off/none or enable_thinking=false maps to its lowest level ('low')
    // instead of raising or falling back to xhigh.
    if (is_muse_glimmer_template(template_src) && template_quotes(template_src, "low")) {
        if (extra.contains("reasoning_effort") && extra["reasoning_effort"].is_string() &&
            reasoning_effort_off_alias(extra["reasoning_effort"].get<std::string>()))
            extra["reasoning_effort"] = "low";
        if (!extra.contains("reasoning_effort") && req.has_enable_thinking && !req.enable_thinking)
            extra["reasoning_effort"] = "low";
    }
    // Dory 2.0/Dory1.0's template reads enable_thinking and medium_effort (never
    // reasoning_effort). Map the effective level onto the template's three modes:
    // off -> enable_thinking=false, medium_effort=false; minimal/low/medium ->
    // thinking on with medium_effort=true (the template's own efficient suffix
    // "\n\n{reasoning effort: efficient}" on the last user turn); high/xhigh ->
    // thinking on, medium_effort=false. An explicit chat_template_kwargs value
    // wins over the map; preserve_thinking is the inverse of the template's
    // truncate_history_thinking.
    if (is_dory2_template(template_src)) {
        if (req.has_preserve_thinking && !extra.contains("truncate_history_thinking"))
            extra["truncate_history_thinking"] = !req.preserve_thinking;
        const EffectiveEffort eff = effective_reasoning_effort(req);
        if (eff.present && eff.is_string) {
            const std::string lvl = effort_lower(eff.level);
            if (reasoning_effort_off_alias(lvl)) {
                if (!client_enable_thinking_true(req) && !extra.contains("enable_thinking"))
                    extra["enable_thinking"] = false;
                if (!extra.contains("medium_effort")) extra["medium_effort"] = false;
            } else if (reasoning_effort_rank(lvl) >= 0) {
                if (!(req.has_enable_thinking && !req.enable_thinking) && !extra.contains("enable_thinking"))
                    extra["enable_thinking"] = true;
                if (!extra.contains("medium_effort"))
                    extra["medium_effort"] =
                        !(req.has_enable_thinking && !req.enable_thinking) &&
                        (lvl == "minimal" || lvl == "low" || lvl == "medium");
            }
        } else if (req.has_enable_thinking && !req.enable_thinking && !extra.contains("medium_effort")) {
            extra["medium_effort"] = false;
        }
    }
    return extra;
}

std::string render_chatml_stub(const ChatRequest& req) {
    std::string out;

    if (!req.tools.empty()) {
        json declared = json::array();
        for (const ToolSpec& t : req.tools) {
            declared.push_back({{"type", "function"},
                                {"function",
                                 {{"name", t.name},
                                  {"description", t.description},
                                  {"parameters", t.parameters}}}});
        }
        out += markers::kTurnStart;
        out += "system\n# Tools\n";
        out += declared.dump();
        out += markers::kTurnEnd;
        out += "\n";
    }

    // The Qwen3-family rule the stub mirrors so the replay path is tested: an
    // assistant turn AFTER the last user message keeps its reasoning block; an
    // earlier turn does not -- unless preserve_thinking is set, when every
    // assistant turn keeps it (the coder template's own rule, so a steering
    // message does not drop the running tool loop's thinking). The tags come
    // from the shared table, never spelled here.
    size_t last_user = req.messages.size();
    for (size_t i = 0; i < req.messages.size(); ++i)
        if (req.messages[i].role == "user") last_user = i;

    for (size_t i = 0; i < req.messages.size(); ++i) {
        const ChatMessage& m = req.messages[i];
        out += markers::kTurnStart;
        out += m.role == "developer" ? "system" : m.role;
        out += "\n";
        const bool replay_reasoning = m.role == "assistant" && !m.reasoning.empty() &&
                                      (req.preserve_thinking || i > last_user);
        if (replay_reasoning) {
            const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
            if (!pairs.empty()) {
                out += pairs[0].first;
                out += "\n";
                out += text::trim(m.reasoning);
                out += "\n";
                out += pairs[0].second;
                out += "\n\n";
            }
        }
        out += m.content;
        for (const ToolCall& c : m.tool_calls) {
            // The parser's own tags: this renderer emits exactly the
            // bytes core/toolcall.cpp finds, so there is one spelling
            // (W6g review 3).
            const ToolCallTags& tags = tool_call_tags();
            out += "\n";
            out += tags.open;
            out += "\n";
            out += json{{"name", c.name}, {"arguments", c.arguments}}.dump();
            out += "\n";
            out += tags.close;
        }
        out += markers::kTurnEnd;
        out += "\n";
    }

    out += markers::kTurnStart;
    out += "assistant\n";
    if (!req.enable_thinking) {
        out += markers::kThinkOpen;
        out += "\n\n";
        out += markers::kThinkClose;
        out += "\n\n";
    }
    return out;
}

std::optional<std::string> parse_template_kwarg_default(std::string_view kv, std::string& key,
                                                        json& value) {
    const size_t eq = kv.find('=');
    if (eq == std::string_view::npos) return std::string("--chat-template-kwarg needs key=value");
    const std::string k(kv.substr(0, eq));
    if (k.empty()) return std::string("--chat-template-kwarg needs a non-empty key before '='");
    // The same list a request's chat_template_kwargs is held to: the keys
    // minja's context sets itself (and the builtins a key would shadow).
    if (reserved_template_context_key(k))
        return "--chat-template-kwarg " + k +
               " is reserved by the template context (the engine sets it); remove it";
    const std::string text(kv.substr(eq + 1));
    json v = json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (v.is_discarded()) v = text;   // not JSON: the bare text is a string
    if (v.is_null())
        return "--chat-template-kwarg " + k + "=null: a null reads as absent, so it is not a default";
    if (k == "preserve_thinking" && !v.is_boolean())
        return std::string("--chat-template-kwarg preserve_thinking needs true or false");
    // The trigger reads the JSON boolean only (force_nonempty_content_requested),
    // so a default of 1, "yes" or "True" would be accepted and never fire.
    if (k == "force_nonempty_content" && !v.is_boolean())
        return std::string("--chat-template-kwarg force_nonempty_content needs true or false "
                           "(the JSON booleans; 1, yes and True do not trigger it)");
    if (k == "reasoning_effort") {
        if (v.is_number()) {
            const double num = v.get<double>();
            if (!(num >= 0.0 && num <= 0.99))
                return std::string("--chat-template-kwarg reasoning_effort needs a number in [0, 0.99]");
        } else if (!(v.is_string() && reasoning_effort_level_known(v.get<std::string>()))) {
            return std::string("--chat-template-kwarg reasoning_effort needs one of none, off, minimal, "
                               "low, medium, high, xhigh, or a number in [0, 0.99]");
        }
    }
    key   = k;
    value = std::move(v);
    return std::nullopt;
}

void apply_template_kwarg_defaults(ChatRequest& req,
                                   const std::vector<std::pair<std::string, std::string>>& defaults) {
    for (const auto& [k, text] : defaults) {
        // enable_thinking has its own typed default (Config::think_default)
        if (k == "enable_thinking") continue;
        const json v = json::parse(text, nullptr, /*allow_exceptions=*/false);
        if (v.is_discarded() || v.is_null()) continue;   // parse_template_kwarg_default never lets one in
        if (k == "preserve_thinking") {
            if (!req.has_preserve_thinking && v.is_boolean()) {
                req.preserve_thinking     = v.get<bool>();
                req.has_preserve_thinking = true;
                log::debug("req", "chat_template_kwargs.%s: the unit default applies", k.c_str());
            }
            continue;
        }
        if (k == "reasoning_effort") {
            // The request states its level by the top-level reasoning_effort, the
            // Responses reasoning.effort (both land in req.reasoning_effort) or
            // chat_template_kwargs.reasoning_effort: any of the three wins. The
            // default is a level a request would have sent, so it takes the same
            // road: the typed field, which template_context maps for the template,
            // and the thinking switch when nothing else has set it (none/off turn
            // thinking off, every other level on, as a request's top-level level does).
            if (!req.reasoning_effort.empty() || req.chat_template_kwargs.contains(k)) continue;
            if (!v.is_string()) continue;   // parse_template_kwarg_default never lets one in
            req.reasoning_effort = v.get<std::string>();
            if (!req.has_enable_thinking) {
                req.has_enable_thinking = true;
                req.enable_thinking     = !reasoning_effort_is_off(req.reasoning_effort);
            }
            log::debug("req", "chat_template_kwargs.%s: the unit default applies", k.c_str());
            continue;
        }
        if (!req.chat_template_kwargs.is_object()) req.chat_template_kwargs = json::object();
        if (req.chat_template_kwargs.contains(k)) continue;   // the request's value wins
        req.chat_template_kwargs[k] = v;
        log::debug("req", "chat_template_kwargs.%s: the unit default applies", k.c_str());
    }
}

bool force_nonempty_content_requested(const json& chat_template_kwargs) {
    if (!chat_template_kwargs.is_object()) return false;
    const auto it = chat_template_kwargs.find("force_nonempty_content");
    return it != chat_template_kwargs.end() && it->is_boolean() && it->get<bool>();
}

bool text_is_blank(std::string_view text) {
    // the ASCII part of Python's str.strip() set (the reference's blank test)
    for (const char c : text)
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\v' && c != '\f') return false;
    return true;
}

bool promote_reasoning_to_content(const json& chat_template_kwargs, std::string_view reasoning,
                                  std::string_view content) {
    if (!force_nonempty_content_requested(chat_template_kwargs)) return false;
    // blank reasoning (empty or whitespace only) is nothing to promote: the
    // non-streaming split strips edge newlines, the streams send what streamed;
    // all three paths take this one test (cells: force_content_*blank_reasoning*,
    // *_only_reasoning_is_not_promoted)
    if (text_is_blank(reasoning)) return false;
    return text_is_blank(content);
}

}  // namespace lgc
