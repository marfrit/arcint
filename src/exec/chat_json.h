#pragma once

// A chat request as the JSON a Jinja chat template reads (messages and
// tools), shared by every executor that renders the artifact's own template.

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

#include "core/chat.h"

namespace lgc {

// The function name a tool result answers: a call with its tool_call_id in the
// nearest assistant turn before it (scanning back from `index`). Within that turn
// the results pair with the calls by position: the k-th result carrying the id
// after the turn answers the k-th call carrying it (two calls both `call_0`, two
// results: the first result is the first call's, the second the second's). A
// result past the turn's last such call takes the first. Null when no earlier
// assistant turn carries the id.
inline const std::string* tool_result_call_name(const ChatRequest& req, size_t index) {
    const std::string& id = req.messages[index].tool_call_id;
    if (id.empty()) return nullptr;
    for (size_t i = index; i-- > 0;) {
        const ChatMessage& prev = req.messages[i];
        if (prev.role != "assistant") continue;
        std::vector<const std::string*> names;
        for (const ToolCall& c : prev.tool_calls)
            if (c.id == id) names.push_back(&c.name);
        if (names.empty()) continue;
        size_t k = 0;   // results with this id between the turn and this one
        for (size_t j = i + 1; j < index; ++j)
            if (req.messages[j].role == "tool" && req.messages[j].tool_call_id == id) ++k;
        return k < names.size() ? names[k] : names.front();
    }
    return nullptr;
}

// `name_tool_results` (ChatDialect::names_tool_results, Inkling): a tool result the
// client sent without a `name` gets the name of the call it answers, so the template
// does not resolve it over the whole history. A client's own `name` is kept.
// `thinking_field` (ChatDialect::replays_reasoning_as_thinking, Harmony): the reasoning
// of an assistant turn also reaches the template under `thinking`, which is the key its
// own template reads, and a turn that carries calls loses its `content` - that template
// raises on a call turn holding both. Upstream's gpt-oss parser makes the same two moves
// on the same condition (common/parsers/gpt-oss.cpp:7-16 at the pin).
// No default: every call site states it (a site that dropped it would render Inkling's
// repeated ids merged again, or Harmony's reasoning vanishing, and the tests could not
// see it).
inline nlohmann::json chat_messages_json(const ChatRequest& req, bool object_arguments,
                                         bool name_tool_results, bool thinking_field) {
    nlohmann::json out = nlohmann::json::array();
    for (size_t index = 0; index < req.messages.size(); ++index) {
        const ChatMessage& m = req.messages[index];
        nlohmann::json msg{{"role", m.role}, {"content", m.content}};
        if (!m.name.empty()) msg["name"] = m.name;
        else if (name_tool_results && m.role == "tool")
            if (const std::string* n = tool_result_call_name(req, index); n != nullptr && !n->empty()) msg["name"] = *n;
        if (!m.tool_call_id.empty()) msg["tool_call_id"] = m.tool_call_id;
        // The template's own field: it decides what to show (Qwen3 keeps it for
        // turns after the last user message, drops it earlier; a template that
        // does not reference reasoning_content ignores it).
        if (!m.reasoning.empty()) msg["reasoning_content"] = m.reasoning;
        if (!m.tool_calls.empty()) {
            nlohmann::json calls = nlohmann::json::array();
            for (const ToolCall& c : m.tool_calls) {
                calls.push_back({{"id", c.id},
                                 {"type", "function"},
                                 {"function",
                                  {{"name", c.name},
                                   {"arguments", tool_call_arguments_for_template(c.arguments, object_arguments)}}}});
            }
            msg["tool_calls"] = std::move(calls);
            if (m.content.empty()) msg["content"] = nullptr;
        }
        // The Harmony turn shape, on upstream's condition: a reasoning string turns the
        // OpenAI-style key into the one its template reads, and only a call turn loses
        // its content. Last, after the null write above, so a dropped key stays dropped.
        // A call turn with no reasoning keeps its content (a visible preamble the
        // template renders as its analysis block), as upstream does.
        if (thinking_field && !m.reasoning.empty()) {
            msg["thinking"] = m.reasoning;
            if (!m.tool_calls.empty()) msg.erase("content");
        }
        out.push_back(std::move(msg));
    }
    return out;
}

// The tools block as the template reads it. A tool spec parsed from a request
// carries the tool object as the client sent it, key order included (a
// template that dumps the spec, Qwen4's `tool | tojson`, writes it as sent;
// transformers' render of the same request writes the same order). A spec
// built in code has no order to keep: the block then spells the fields in the
// sorted order nlohmann::json gives them, byte-identical to the block before
// this distinction existed. minja's ordered map and its `tojson` (sort_keys
// false by default) keep the order through the dump.
inline nlohmann::ordered_json chat_tools_json(const ChatRequest& req) {
    if (req.tools.empty()) return nlohmann::ordered_json();
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const ToolSpec& t : req.tools) {
        if (!t.tool_json.is_object()) {
            out.push_back(nlohmann::ordered_json(nlohmann::json{
                {"type", "function"},
                {"function", {{"name", t.name},
                               {"description", t.description},
                               {"parameters", t.parameters}}}}));
            continue;
        }
        if (t.tool_json.contains("type")) {
            out.push_back(t.tool_json);
            continue;
        }
        // A request may leave `type` out (a template needs it, so arcint writes
        // it): the object's own keys keep their order behind it.
        nlohmann::ordered_json tool = {{"type", "function"}};
        for (auto it = t.tool_json.begin(); it != t.tool_json.end(); ++it)
            tool[it.key()] = it.value();
        out.push_back(std::move(tool));
    }
    return out;
}

}  // namespace lgc
