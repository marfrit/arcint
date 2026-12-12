#include "core/renderer_material.h"

#include "core/markers.h"
#include "util/canonical_json.h"
#include "util/utf8.h"

namespace lgc {

nlohmann::json assemble_renderer_material(const RendererMaterialParts& parts,
                                           std::string* why) {
    try {
        // The hash covers the five hashable parts; `model` is volatile (a
        // served name changes without changing what the renderer must agree on).
        const nlohmann::json core = {{"decode", parts.decode},
                                     {"encode", parts.encode},
                                     {"chat_template", parts.chat_template},
                                     {"special_tokens", parts.special_tokens},
                                     {"parser", parts.parser}};
        return nlohmann::json{{"schema", "feyntalk-render/1"},
                              {"hash", canonical_sha256(core)},
                              {"model", parts.model},
                              {"decode", parts.decode},
                              {"encode", parts.encode},
                              {"chat_template", parts.chat_template},
                              {"special_tokens", parts.special_tokens},
                              {"parser", parts.parser}};
    } catch (const std::exception& e) {
        // Non-UTF-8 string text (a raw-byte vocabulary), a float, a value the
        // canonical form refuses: no material this load, one reason for the
        // caller's warn line.
        if (why != nullptr) *why = e.what();
        return nlohmann::json();
    } catch (...) {
        if (why != nullptr) *why = "unknown error";
        return nlohmann::json();
    }
}

CallMaterial build_call_material(ChatDialect dialect, const ToolCallTags& tags,
                                 const MarkerIds& ids_of) {
    auto ids = [&](std::string_view tag) {
        nlohmann::json out = nlohmann::json::array();
        for (int id : ids_of(tag)) out.push_back(id);
        return out;
    };
    CallMaterial out;
    if (dialect.harmony()) {
        // The frame's markers are the table's (core/markers.h): the channel and
        // the content opener are the ids the token stream reads for its own
        // split, and the header, reply-type and closer markers are their
        // siblings. Harmony's reply type is optional in a block, so an empty
        // constrain set is a shape the contract keeps legal.
        nlohmann::json open      = ids(markers::kHarmonyStart);
        nlohmann::json channel   = ids(markers::kHarmonyChannel);
        nlohmann::json message   = ids(markers::kHarmonyMessage);
        nlohmann::json constrain = ids(markers::kHarmonyConstrain);
        nlohmann::json end       = ids(markers::kHarmonyEnd);
        // The artifact's call block ends on the call marker rather than on the
        // block closer: its vocabulary carries the marker as a control token of
        // its own and the block closer never appears between the arguments and
        // it. A renderer reads the frame's end ids to know where a block stops,
        // and the engine's token stream announces that token as the block's
        // last one, so it belongs in the same set.
        for (int id : ids_of(markers::kHarmonyCall)) end.push_back(id);
        // A frame is worth saying only where the vocabulary spells the markers
        // as tokens. A template identified as Harmony whose vocabulary answers
        // none of them spells the framing as text: there is no block to frame,
        // so the rows below stay the tag rows rather than an empty frame a
        // renderer would have to refuse.
        if (!open.empty() || !channel.empty() || !message.empty() || !constrain.empty() || !end.empty()) {
            // The recipient prefix is text a call's header carries before the
            // name (" to=functions.NAME"); the marker table spells the prefix
            // itself, without the space the header writes before it.
            const std::string functions_text = " " + std::string(markers::kHarmonyFunctions);
            out.special_tokens = {
                {"frame",
                 {{"open_ids", open},
                  {"channel_ids", channel},
                  {"message_ids", message},
                  {"constrain_ids", constrain},
                  {"end_ids", end},
                  {"functions_text", functions_text}}},
                // The call row a renderer reads first: a Harmony call opens on
                // the block header and ends on the closer. The name is never in
                // a tag, so the text fields are empty and unused at this form.
                {"tool_call",
                 {{"open_ids", std::move(open)},
                  {"close_ids", std::move(end)},
                  {"open_text", ""},
                  {"close_text", ""},
                  {"fn_open", ""},
                  {"fn_close", ""},
                  {"param_open", ""},
                  {"param_end", ""}}}};
            out.tool_calls = "harmony/1";
            return out;
        }
    }
    out.special_tokens = {{"tool_call", {{"open_ids", ids(tags.open)},
                                         {"close_ids", ids(tags.close)},
                                         {"open_text", std::string(tags.open)},
                                         {"close_text", std::string(tags.close)},
                                         {"fn_open", std::string(tags.fn_open)},
                                         {"fn_close", std::string(tags.fn_close)},
                                         {"param_open", std::string(tags.param_open)},
                                         {"param_end", std::string(tags.param_end)}}}};
    out.tool_calls = "qwen3-coder/1";
    return out;
}

bool renderer_text_utf8_ok(int count, const std::function<std::string_view(int)>& text_of,
                           std::string_view template_text) {
    for (int i = 0; i < count; ++i) {
        const std::string_view text = text_of(i);
        if (!text.empty() && !utf8::is_valid(text)) return false;
    }
    return utf8::is_valid(template_text);
}

}  // namespace lgc
