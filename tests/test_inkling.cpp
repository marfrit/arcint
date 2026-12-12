#include "api/handlers.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "exec/backend.h"
#include "exec/chat_json.h"
#include "harness.h"

#include <string>
#include <utility>
#include <vector>

// minja declares `using json = nlohmann::ordered_json` at global scope, which
// clashes with `using nlohmann::json`; this file keeps to ordered_json, as
// test_chat_render.cpp does.
#include <minja/chat-template.hpp>

using namespace lgc;

namespace {

// The artifact's own template, as shipped for Inkling 2 Mini (the GGUF carries
// it too). Embedded so the render is tested without a model load; the golden
// below was produced from this same text by mainline llama.cpp's
// common_chat_templates_apply (2026-11-22, CPU only), then by arcint's minja.
constexpr const char* kInklingTemplate = R"JINJA({%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}

{%- macro emit_thinking_effort() -%}
    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    {%- if eff is string -%}
        {%- set key = eff | trim -%}
        {%- if key not in effort_map -%}
            {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}
        {%- endif -%}
        {%- set num = effort_map[key] -%}
    {%- else -%}
        {%- set num = eff | float -%}
    {%- endif -%}
    {%- if num < 0.0 or num > 0.99 -%}
        {{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}
    {%- endif -%}
    {{- "<|message_system|><|content_text|>Thinking effort level: " -}}
    {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
    {{- "<|end_message|>" -}}
{%- endmacro -%}

{%- if tools -%}
    {%- set tool_state = namespace(specs=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set spec = {
            "description": (fn.description if fn.description is defined and fn.description else ""),
            "name": fn.name,
            "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}),
            "type": (tool.type if tool.type is defined and tool.type else "function"),
        } -%}
        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    {%- endfor -%}
    {{- "<|message_system|>tool_declare<|content_xml|>" -}}
    {{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}
    {{- "<|end_message|>" -}}
{%- endif -%}

{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
    {%- if message.role not in role_token -%}
        {{- raise_exception("Unknown message role: " ~ message.role) -}}
    {%- endif -%}
    {%- if not state.effort_emitted and message.role != "system" -%}
        {{- emit_thinking_effort() -}}
        {%- set state.effort_emitted = true -%}
    {%- endif -%}

    {%- set header = namespace(text=role_token[message.role]) -%}
    {%- if message.role == "tool" -%}
        {%- if message.name is defined and message.name -%}
            {%- set header.text = header.text ~ message.name -%}
        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
            {%- for prev in messages -%}
                {%- if prev.role == "assistant" and prev.tool_calls -%}
                    {%- for tc in prev.tool_calls -%}
                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
                            {%- set header.text = header.text ~ tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- elif message.role == "assistant" and message.name is defined and message.name -%}
        {%- set header.text = header.text ~ message.name -%}
    {%- endif -%}
    {%- set rtok = header.text -%}
    {%- set rendered -%}

    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
        {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
    {%- endif -%}

    {%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}
        {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part is string -%}
                {{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}
            {%- elif part.type is not defined or part.type in ("text", "input_text") -%}
                {%- set text_part = (part.text if part.text is defined and part.text is string else "") -%}
                {{- rtok ~ "<|content_text|>" ~ text_part ~ "<|end_message|>" -}}
            {%- elif part.type in ("image", "input_image", "image_url") -%}
                {%- if message.role not in ("user", "tool") -%}
                    {{- raise_exception("Image content is only supported for user and tool messages") -}}
                {%- endif -%}
                {{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
            {%- elif part.type in ("audio", "input_audio", "audio_url") -%}
                {{- raise_exception("Inkling 2 does not accept audio input") -}}
            {%- else -%}
                {{- raise_exception("Unsupported content part type: " ~ part.type) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" and message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {%- set fn = tc.function -%}
            {%- if fn.name is not defined or fn.name is not string -%}
                {{- raise_exception("tool call function name must be a string") -}}
            {%- endif -%}
            {%- if message.name is defined and message.name and message.name != fn.name -%}
                {{- raise_exception("assistant name " ~ message.name ~ " does not match its tool call " ~ fn.name) -}}
            {%- endif -%}
            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
            {%- if args is string -%}
                {{- raise_exception("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream") -}}
            {%- endif -%}
            {%- if args is not mapping -%}
                {{- raise_exception("tool call arguments must be an object") -}}
            {%- endif -%}
            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
            {{- '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":' -}}
            {{- "{" -}}
            {%- for key, value in args | dictsort(case_sensitive=true) -%}
                {{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}
                {%- if not loop.last -%},{%- endif -%}
            {%- endfor -%}
            {{- "}}<|end_message|>" -}}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" -%}
        {{- "<|content_model_end_sampling|>" -}}
    {%- endif -%}
    {%- endset -%}
    {%- if message.role == "assistant" -%}
        {%- generation -%}{{- rendered -}}{%- endgeneration -%}
    {%- else -%}
        {{- rendered -}}
    {%- endif -%}
{%- endfor -%}

{%- if not state.effort_emitted -%}
    {{- emit_thinking_effort() -}}
{%- endif -%}
)JINJA";

nlohmann::ordered_json message_of(const char* role, const char* content) {
    return nlohmann::ordered_json{{"role", role}, {"content", content}};
}

// The same three steps the llama backend takes: a request's messages and tools
// as the template's JSON (chat_json.h), the template's context (template_context),
// and minja with polyfills off. `name_tool_results` is chat_messages_json's third
// argument: the dialect's (render) or false, the render before 1.8.3 (render_unnamed).
// Its fourth is the thinking key, Harmony's alone (ChatDialect::replays_reasoning_as_thinking):
// false for Inkling, so no turn here moves a reasoning string anywhere.
std::string render_with(const ChatRequest& req, bool name_tool_results) {
    std::string      err;
    nlohmann::json   ctx = template_context(req, err, kInklingTemplate);
    CHECK(err.empty());
    minja::chat_template tmpl(kInklingTemplate, "", "");
    minja::chat_template_inputs in;
    const ChatDialect d(ChatDialect::Inkling);
    in.messages              = chat_messages_json(req, d.replays_arguments_as_object(), name_tool_results,
                                                 d.replays_reasoning_as_thinking());
    in.add_generation_prompt = true;
    const nlohmann::json tools = chat_tools_json(req);
    if (!tools.is_null()) in.tools = nlohmann::ordered_json(tools);
    if (!ctx.empty()) in.extra_context = nlohmann::ordered_json(ctx);
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    return tmpl.apply(in, opts);
}

std::string render(const ChatRequest& req) {
    return render_with(req, ChatDialect(ChatDialect::Inkling).names_tool_results());
}

std::string render_unnamed(const ChatRequest& req) { return render_with(req, false); }

ChatRequest conversation(const char* effort, bool numeric = false) {
    ChatRequest req;
    req.model = "inkling2-mini";
    req.messages.push_back({"system", "You are concise.", {}, {}, {}, {}, {}});
    req.messages.push_back({"user", "Weather in Berlin?", {}, {}, {}, {}, {}});
    ChatMessage assistant;
    assistant.role             = "assistant";
    assistant.reasoning        = "Need the current weather.";
    assistant.tool_calls       = {{"call_1", "get_weather", R"({"city":"Berlin","units":{"temp":"c"}})"}};
    req.messages.push_back(assistant);
    req.messages.push_back({"tool", "12 C", {}, "", "call_1", {}, {}});
    req.messages.push_back({"user", "Thanks", {}, {}, {}, {}, {}});
    req.tools.push_back({"get_weather", "Current weather for a city",
                         nlohmann::json::parse(R"({"type":"object","properties":{"city":{"type":"string"},)"
                                               R"("units":{"type":"object","properties":{"temp":{"type":"string"}}}},)"
                                               R"("required":["city"]})")});
    if (numeric) {
        nlohmann::json body = {{"model", "inkling2-mini"},
                               {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                               {"reasoning_effort", 0.7}};
        CHECK(!parse_chat_request(body, req).has_value());
        req.messages = conversation(nullptr).messages;
        req.tools    = conversation(nullptr).tools;
    } else if (effort != nullptr) {
        nlohmann::json body = {{"model", "inkling2-mini"},
                               {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                               {"reasoning_effort", effort}};
        CHECK(!parse_chat_request(body, req).has_value());
        req.messages = conversation(nullptr).messages;
        req.tools    = conversation(nullptr).tools;
    }
    return req;
}

std::string script(std::string_view role, std::string_view kind, std::string_view body) {
    return std::string(markers::kInkMessageModel) + std::string(kind) + std::string(body) +
           std::string(markers::kInkEndMessage);
}

}  // namespace

// render_system_user_assistant_call_tool_user
// Mutation: remove the minja `separators` handling (tojson writes ", " and ": ")
// and the golden differs; remove `dictsort(case_sensitive=true)` and render throws.
TEST(inkling_render_system_user_assistant_call_tool_user) {
    const std::string got = render(conversation("medium"));
    const std::string expected =
        "<|message_system|>tool_declare<|content_xml|>"
        R"([{"description":"Current weather for a city","name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"units":{"properties":{"temp":{"type":"string"}},"type":"object"}},"required":["city"],"type":"object"},"type":"function"}])"
        "<|end_message|>"
        "<|message_system|><|content_text|>You are concise.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
        "<|message_user|><|content_text|>Weather in Berlin?<|end_message|>"
        "<|message_model|><|content_thinking|>Need the current weather.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>"
        R"({"name":"get_weather","args":{"city":"Berlin","units":{"temp":"c"}}})"
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_tool|>get_weather<|content_text|>12 C<|end_message|>"
        "<|message_user|><|content_text|>Thanks<|end_message|>";
    CHECK_EQ(got, expected);
}

// is_inkling_template / dialect_from_template
// Mutation: drop the kInkContentImage test and the Inkling template stops being
// detected (the fallback Qwen dialect is returned).
TEST(inkling_template_detection_decides_the_dialect) {
    CHECK(is_inkling_template(kInklingTemplate));
    CHECK(!is_inkling_template("{%- if enable_thinking is defined -%}x{%- endif -%}"));
    CHECK(dialect_from_template(kInklingTemplate, ChatDialect::Gemma4).inkling());
    CHECK(dialect_from_template("plain", ChatDialect::Gemma4).gemma4());
}

// split_reasoning on the model's framing
// Mutation: remove the Inkling branch and the content keeps the framing markers.
TEST(inkling_reasoning_split_strips_the_framing) {
    const std::string raw = script("<", markers::kInkContentThink, "plan") +
                            script("<", markers::kInkContentText, "answer");
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Inkling);
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("plan"));
    CHECK_EQ(s.content, std::string("answer"));
}

// The token-id path: the closer is one special token (Inkling 2 Mini's
// <|end_message|>, tokenizer_config.json) and the header is another
// (<|message_model|>); text from ordinary tokens cannot close the block.
// Mutation: drop the `token_id == close_id_` test in Thinking and the closer
// stays in reasoning.
TEST(inkling_reasoning_split_by_token_ids) {
    const std::vector<std::pair<std::string, int>> pieces = {
        {std::string(markers::kInkMessageModel), 200001},
        {std::string(markers::kInkContentThink), 200008},
        {"plan.", 10},
        {std::string(markers::kInkEndMessage), 200010},
        {std::string(markers::kInkMessageModel), 200001},
        {std::string(markers::kInkContentText), 200004},
        {"answer.", 11},
        {std::string(markers::kInkEndMessage), 200010},
        {std::string(markers::kInkModelEnd), 200006},
    };
    const ReasoningSplit s = split_reasoning_tokens(pieces, ThinkStart::Undecided, ChatDialect::Inkling,
                                                    {{-1, 200010}});
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("plan."));
    CHECK_EQ(s.content, std::string("answer."));
}

// The model-end marker (the EOG token <|content_model_end_sampling|>) is not
// answer text.
// Mutation: remove the kInkModelEnd cut in the Answer stage and it appears in
// the content.
TEST(inkling_model_end_marker_is_stripped) {
    const std::string raw = script("<", markers::kInkContentText, "answer") +
                            std::string(markers::kInkModelEnd);
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Inkling);
    CHECK_EQ(s.content, std::string("answer"));
}

// tool-call parsing: one call with nested JSON arguments, and two calls in one
// turn
// Mutation: skip the balanced-brace scan and the nested object's inner `}` ends
// the block early (truncated, no call).
TEST(inkling_tool_calls_nested_arguments_and_two_calls) {
    const std::string t = std::string(markers::kInkMessageModel) + "search" +
                          std::string(markers::kInkContentToolJson) +
                          R"({"name":"search","args":{"query":"a}b{c","nested":{"x":[1,{"y":2}]}}})" +
                          std::string(markers::kInkEndMessage) +
                          std::string(markers::kInkMessageModel) + "lookup" +
                          std::string(markers::kInkContentToolJson) +
                          R"({"name":"lookup","args":{"id":7}})" +
                          std::string(markers::kInkEndMessage);
    const ToolCallParse p = parse_tool_calls(t, ChatDialect::Inkling);
    CHECK(!p.truncated);
    CHECK_EQ(p.calls.size(), 2u);
    CHECK_EQ(p.calls[0].name, std::string("search"));
    CHECK_EQ(p.calls[0].arguments, nlohmann::json::parse(R"({"query":"a}b{c","nested":{"x":[1,{"y":2}]}})").dump());
    CHECK_EQ(p.calls[1].name, std::string("lookup"));
    CHECK_EQ(p.calls[1].arguments, std::string(R"({"id":7})"));
    CHECK_EQ(p.calls[0].id, std::string("call_0"));
    CHECK_EQ(p.calls[1].id, std::string("call_1"));
    CHECK(p.content.empty());
}

// A block without its closer, a name mismatch and bad JSON are kept in the
// content, not turned into a call.
// Mutation: treat a missing <|end_message|> as a call and `truncated` stays
// false with one call.
TEST(inkling_tool_call_malformed_is_kept_and_truncated) {
    const std::string open = std::string(markers::kInkMessageModel) + "search" +
                             std::string(markers::kInkContentToolJson) +
                             R"({"name":"search","args":{"q":1}})";
    for (const std::string& t : {open,
                                 std::string(markers::kInkMessageModel) + "other" +
                                     std::string(markers::kInkContentToolJson) +
                                     R"({"name":"search","args":{"q":1}})" +
                                     std::string(markers::kInkEndMessage),
                                 std::string(markers::kInkMessageModel) + "search" +
                                     std::string(markers::kInkContentToolJson) +
                                     R"({"name":"search","args":{"q":}})" +
                                     std::string(markers::kInkEndMessage)}) {
        const ToolCallParse p = parse_tool_calls(t, ChatDialect::Inkling);
        CHECK(p.truncated);
        CHECK(p.calls.empty());
        CHECK_EQ(p.content, t);
    }
}

// T1f (DESIGN.md §3.7): Inkling's form cut at the turn's end. The name is the
// header's, complete once the call marker is generated; the arguments are the
// raw bytes of the "args" value from its first byte to the cut, trailing
// whitespace trimmed ("" before "args":). A cut is the text ending at the call
// marker, inside the object, or after the closed object on a proper prefix of
// the block closer. A closed block's rejects stay today's. Red case
// (ARCINT_TOOLCUT_RED): 1 the cut branch skipped.
TEST(inkling_toolcut_cut_call_takes_the_header_name) {
    const std::string mm(markers::kInkMessageModel), tj(markers::kInkContentToolJson), em(markers::kInkEndMessage);
    auto cut = [](const std::string& t) { return parse_tool_calls(t, ChatDialect::Inkling, nullptr, ParseEnd::cut_call); };
    struct Row {
        std::string tail;
        std::string args;
        bool        whole;
    };
    const std::vector<Row> rows = {
        {"", "", false},
        {R"({"name":"read_fi)", "", false},
        {R"({"name":"read_file","args":{"path":"a)", R"({"path":"a)", false},
        {R"({"name":"read_file","args":{"path":"a"}})", R"({"path":"a"})", true},
        {std::string(R"({"name":"read_file","args":{"path":"a"}})") + em.substr(0, 4), R"({"path":"a"})", true},
    };
    for (const Row& row : rows) {
        const ToolCallParse p = cut("Sure. " + mm + "read_file" + tj + row.tail);
        CHECK(p.truncated);
        CHECK_EQ(p.content, std::string("Sure. "));
        CHECK_EQ(p.calls.size(), 1u);
        if (p.calls.size() != 1u) continue;
        CHECK_EQ(p.calls[0].name, std::string("read_file"));
        CHECK_EQ(p.calls[0].id, std::string("call_0"));
        CHECK(p.calls[0].incomplete);
        CHECK_EQ(p.calls[0].arguments, row.args);
        CHECK_EQ(nlohmann::json::accept(p.calls[0].arguments), row.whole);
    }
    // a cut inside the header (no call marker yet): text
    for (const std::string& t : {"Sure. " + mm + "read_fi", "Sure. " + mm + "read_file" + tj.substr(0, 5)}) {
        const ToolCallParse p = cut(t);
        CHECK(p.calls.empty());
        CHECK_EQ(p.content, t);
    }
    // a closed block's rejects: today's text and reason
    for (const std::string& t : {mm + "other" + tj + R"({"name":"search","args":{"q":1}})" + em,
                                 mm + "search" + tj + R"({"name":"search","args":{"q":}})" + em,
                                 mm + "search" + tj + R"({"name":"search","args":{"q":1}})" + "xx"}) {
        const ToolCallParse today = parse_tool_calls(t, ChatDialect::Inkling);
        const ToolCallParse p     = cut(t);
        CHECK(p.truncated);
        CHECK(p.calls.empty());
        CHECK_EQ(p.content, t);
        CHECK_EQ(p.reject_reason, today.reject_reason);
        CHECK(!p.reject_reason.empty());
    }
}

// T1g (DESIGN.md §3.7): without a cut, every mode parses as today (a tripwire)
TEST(inkling_toolcut_parse_without_a_cut_is_the_same_in_every_mode) {
    const std::string mm(markers::kInkMessageModel), tj(markers::kInkContentToolJson), em(markers::kInkEndMessage);
    const std::vector<std::string> texts = {
        "a plain answer",
        "Sure. " + mm + "search" + tj + R"({"name":"search","args":{"query":"a}b{c"}})" + em,
        mm + "a" + tj + R"({"name":"a","args":{}})" + em + mm + "b" + tj + R"({"name":"b","args":{"id":7}})" + em,
        mm + "other" + tj + R"({"name":"search","args":{"q":1}})" + em,
    };
    for (const std::string& text : texts) {
        const ToolCallParse base = parse_tool_calls(text, ChatDialect::Inkling, nullptr, ParseEnd::text);
        for (ParseEnd end : {ParseEnd::cut_call, ParseEnd::cut_call_stop}) {
            const ToolCallParse r = parse_tool_calls(text, ChatDialect::Inkling, nullptr, end);
            CHECK_EQ(r.content, base.content);
            CHECK_EQ(r.truncated, base.truncated);
            CHECK_EQ(r.reject_reason, base.reject_reason);
            CHECK_EQ(r.calls.size(), base.calls.size());
            for (size_t i = 0; i < r.calls.size() && i < base.calls.size(); ++i) {
                CHECK_EQ(r.calls[i].name, base.calls[i].name);
                CHECK_EQ(r.calls[i].arguments, base.calls[i].arguments);
                CHECK_EQ(r.calls[i].incomplete, base.calls[i].incomplete);
            }
        }
    }
}

// reasoning_effort as a number in [0, 0.99] and as each of the seven names
// Mutation: map minimal -> low as the Qwen branch does and the line reads 0.2,
// not 0.1; reject numbers at parse and the request is a 400.
TEST(inkling_reasoning_effort_number_and_names) {
    const char* expected[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99", "0.99"};
    const char* names[]    = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    for (size_t i = 0; i < 7; ++i) {
        const std::string got = render(conversation(names[i]));
        CHECK(got.find(std::string("<|content_text|>Thinking effort level: ") + expected[i] +
                       "<|end_message|>") != std::string::npos);
    }
    const std::string num = render(conversation(nullptr, true));
    CHECK(num.find("<|content_text|>Thinking effort level: 0.7<|end_message|>") != std::string::npos);
    // out of range is refused at parse
    nlohmann::json bad = {{"model", "inkling2-mini"},
                          {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                          {"reasoning_effort", 1.0}};
    ChatRequest req;
    CHECK(parse_chat_request(bad, req).has_value());
}

// reasoning_effort robustness for a template with its own effort map (1.8.0).
// Mutation: drop both the "off" -> "none" line in template_reasoning_effort and
// the enable_thinking=false fallback in template_context (either alone still
// yields none: the parser turns "off" into enable_thinking=false) and the "off"
// render falls to the template's default 0.9, as it did before 1.8.0.
TEST(inkling_reasoning_effort_off_is_none) {
    const std::string off  = render(conversation("off"));
    const std::string none = render(conversation("none"));
    const std::string dflt = render(conversation(nullptr));
    CHECK(off == none);
    CHECK(off != dflt);
}

// Mutation: drop the enable_thinking=false fallback in template_context and the
// render is the template default's (0.9), not none's.
TEST(inkling_enable_thinking_false_without_effort_is_none) {
    ChatRequest req = conversation(nullptr);
    nlohmann::json body = {{"model", "inkling2-mini"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"chat_template_kwargs", {{"enable_thinking", false}}}};
    ChatRequest parsed;
    CHECK(!parse_chat_request(body, parsed).has_value());
    CHECK(parsed.has_enable_thinking && !parsed.enable_thinking);
    req.has_enable_thinking = parsed.has_enable_thinking;
    req.enable_thinking     = parsed.enable_thinking;
    req.chat_template_kwargs = parsed.chat_template_kwargs;
    CHECK(render(req) == render(conversation("none")));
    // thinking left on and no level: the template's own default stays
    ChatRequest on = conversation(nullptr);
    on.has_enable_thinking = true;
    on.enable_thinking     = true;
    CHECK(render(on) == render(conversation(nullptr)));
}

// Mutation: make `known` accept every name and "turbo" passes; drop the range
// check and 1.5 passes.
TEST(inkling_strict_effort_refuses_unknown_names_with_the_list) {
    const std::vector<std::string> levels = template_reasoning_effort_levels(kInklingTemplate);
    CHECK(levels.size() == 7);
    for (const char* ok : {"none", "minimal", "low", "medium", "high", "xhigh", "max", "off"})
        CHECK(!check_strict_reasoning_effort(conversation(ok), levels).has_value());
    CHECK(!check_strict_reasoning_effort(conversation(nullptr), levels).has_value());
    CHECK(!check_strict_reasoning_effort(conversation(nullptr, true), levels).has_value());   // 0.7
    const auto bad = check_strict_reasoning_effort(conversation("turbo"), levels);
    CHECK(bad.has_value());
    CHECK(bad->find("\"turbo\"") != std::string::npos);
    CHECK(bad->find("\"none\", \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"max\"") != std::string::npos);
    ChatRequest kw = conversation(nullptr);
    kw.chat_template_kwargs = {{"reasoning_effort", 1.5}};
    CHECK(check_strict_reasoning_effort(kw, levels).has_value());
    kw.chat_template_kwargs = {{"reasoning_effort", "fast"}};
    CHECK(check_strict_reasoning_effort(kw, levels).has_value());
    kw.chat_template_kwargs = {{"reasoning_effort", "off"}};
    CHECK(!check_strict_reasoning_effort(kw, levels).has_value());
    CHECK(render(kw) == render(conversation("none")));   // the kwarg's "off" is mapped too
}

// pi sends its thinkingLevelMap values as JSON strings: "0.7" is the number 0.7.
// Mutation: drop the numeric-string branch in template_context and "0.7" renders
// as the template default (0.9), not as 0.7; drop it in the strict check and
// "0.45" is refused.
TEST(inkling_reasoning_effort_numeric_string_is_the_number) {
    CHECK(render(conversation("0.7")) == render(conversation(nullptr, true)));   // 0.7 as a number
    CHECK(render(conversation("0.7")) != render(conversation(nullptr)));
    const std::vector<std::string> levels = template_reasoning_effort_levels(kInklingTemplate);
    CHECK(!check_strict_reasoning_effort(conversation("0.45"), levels).has_value());
    CHECK(!check_strict_reasoning_effort(conversation("0"), levels).has_value());
    for (const char* bad : {"1.5", "-0.1", "0x1p-2", "nan", "0.5abc"}) {
        nlohmann::json body = {{"model", "inkling2-mini"},
                               {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                               {"reasoning_effort", bad}};
        ChatRequest req;
        // kept as a string at parse (1.7.0's behaviour for every template); the strict check refuses
        // an out-of-range number and a name the template does not take alike
        CHECK(!parse_chat_request(body, req).has_value());
        CHECK(check_strict_reasoning_effort(req, levels).has_value());
    }
    // a template without its own effort map keeps ignoring a level it does not name
    ChatRequest q = conversation("0.45");
    std::string e;
    const nlohmann::json ctx = template_context(q, e, "{%- if reasoning_effort == 'low' -%}l{%- endif -%}");
    CHECK(!ctx.contains("reasoning_effort"));
}

// A request that names no effort is the template's own default (0.9), a thinking turn.
// Mutation: put Inkling back among the dialects that do not think by default and the
// chat route sets enable_thinking=false, which renders as none (0).
TEST(inkling_thinks_by_default) {
    CHECK(ChatDialect(ChatDialect::Inkling).thinks_by_default());
    CHECK(!ChatDialect(ChatDialect::Gemma4).thinks_by_default());
}

// 1.8.0 review S1: a typed numeric reasoning_effort survives a chat_template_kwargs object that
// does not name it. Mutation: let the client's object replace the kwargs whole and the render
// falls to the template default (0.9).
TEST(inkling_numeric_effort_survives_other_kwargs) {
    nlohmann::json body = {{"model", "inkling2-mini"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"reasoning_effort", 0.7},
                           {"chat_template_kwargs", {{"preserve_thinking", true}}}};
    ChatRequest parsed;
    CHECK(!parse_chat_request(body, parsed).has_value());
    CHECK(parsed.chat_template_kwargs.contains("reasoning_effort"));
    CHECK(parsed.chat_template_kwargs.contains("preserve_thinking"));
    ChatRequest req = conversation(nullptr);
    req.chat_template_kwargs = parsed.chat_template_kwargs;
    req.chat_template_kwargs.erase("preserve_thinking");
    CHECK(render(req) == render(conversation(nullptr, true)));   // 0.7, the numeric conversation
    // the client's own reasoning_effort in the object wins over the typed field
    nlohmann::json body2 = body;
    body2["chat_template_kwargs"] = {{"reasoning_effort", "low"}};
    ChatRequest p2;
    CHECK(!parse_chat_request(body2, p2).has_value());
    CHECK(p2.chat_template_kwargs["reasoning_effort"] == "low");
}

// Tool call ids unique across turns (1.8.2), at the render. The template finds a
// tool result's name by tool_call_id over ALL messages and appends every match
// to the tool header, so two turns that both minted call_0 render the first
// result as "readbash": the earlier prompt text changes between turns and the
// lane's prefix misses. Each turn here is answered as the routes do: the model
// output parsed, then numbered after the history (core/toolcall.h).
// Mutation: next_call_index returning 0 (1.8.1's numbering) fails the id checks;
// before 1.8.3 named the results from our side (the test below), both headers
// also read <|message_tool|>readbash.
TEST(inkling_render_two_turn_tool_ids_do_not_merge_names) {
    auto model_call = [](const char* name) {
        return std::string(markers::kInkMessageModel) + name + std::string(markers::kInkContentToolJson) +
               "{\"name\":\"" + name + "\",\"args\":{}}" + std::string(markers::kInkEndMessage);
    };
    ChatRequest req;
    req.model = "inkling2-mini";
    req.messages.push_back({"user", "Read it, then run it.", {}, {}, {}, {}, {}});
    req.tools.push_back({"read", "Read a file", nlohmann::json::parse(R"({"type":"object","properties":{}})")});
    req.tools.push_back({"bash", "Run a command", nlohmann::json::parse(R"({"type":"object","properties":{}})")});
    for (const char* name : {"read", "bash"}) {
        ToolCallParse p = parse_tool_calls(model_call(name), ChatDialect::Inkling);
        CHECK_EQ(p.calls.size(), 1u);
        if (p.calls.size() != 1) return;
        number_calls(p.calls, next_call_index(req));
        ChatMessage assistant;
        assistant.role       = "assistant";
        assistant.tool_calls = p.calls;
        req.messages.push_back(assistant);
        req.messages.push_back({"tool", "ok", {}, "", p.calls[0].id, {}, {}});
    }
    CHECK_EQ(req.messages[1].tool_calls[0].id, std::string("call_0"));
    CHECK_EQ(req.messages[3].tool_calls[0].id, std::string("call_1"));
    const std::string got = render(req);
    const std::string read_hdr = std::string("<|message_tool|>read<|content_text|>ok");
    const std::string bash_hdr = std::string("<|message_tool|>bash<|content_text|>ok");
    CHECK(got.find(read_hdr) != std::string::npos);
    CHECK(got.find(bash_hdr) != std::string::npos);
    CHECK(got.find("<|message_tool|>readbash") == std::string::npos);
    // the turn-one render up to and including the first result is what turn two
    // renders too: the first result's header did not change under the new call
    ChatRequest after_one = req;
    after_one.messages.resize(3);
    const std::string one = render(after_one);
    CHECK(!one.empty() && got.compare(0, one.size(), one) == 0);
    // with unique ids the named render is byte-identical to 1.8.2's (no names): a
    // conversation begun on 1.8.2 keeps its cache across the update. The red is the
    // repeated-id history below, where the same two renders differ.
    CHECK_EQ(got, render_unnamed(req));
    CHECK_EQ(one, render_unnamed(after_one));
}

// The same two turns with every call id `call_0`, as a proxy that rewrites ids per
// turn sends them (1.8.3). The template appends the name of EVERY call whose id
// matches a nameless result, over all messages, so the ids alone render the first
// result as "readbash" and turn two rewrites turn one's text. arcint names each
// result from the call it answers (the nearest earlier assistant turn with its id,
// ChatDialect::names_tool_results); the template takes a `name` and looks nothing up.
// Red, on every run: the same history without the names (the render before 1.8.3,
// chat_messages_json's third argument false) must merge, or this history tests nothing.
TEST(inkling_render_repeated_tool_ids_do_not_merge_names) {
    ChatRequest req;
    req.model = "inkling2-mini";
    req.messages.push_back({"user", "Read it, then run it.", {}, {}, {}, {}, {}});
    req.tools.push_back({"read", "Read a file", nlohmann::json::parse(R"({"type":"object","properties":{}})")});
    req.tools.push_back({"bash", "Run a command", nlohmann::json::parse(R"({"type":"object","properties":{}})")});
    for (const char* name : {"read", "bash"}) {
        ChatMessage assistant;
        assistant.role       = "assistant";
        assistant.tool_calls = {{"call_0", name, "{}"}};
        req.messages.push_back(assistant);
        req.messages.push_back({"tool", "ok", {}, "", "call_0", {}, {}});
    }
    const std::string read_hdr = "<|message_tool|>read<|content_text|>ok";
    const std::string bash_hdr = "<|message_tool|>bash<|content_text|>ok";

    // the template's input: each result carries its own call's name, other dialects none
    const nlohmann::json msgs = chat_messages_json(req, true, true, false);
    CHECK_EQ(msgs[2].value("name", std::string()), std::string("read"));
    CHECK_EQ(msgs[4].value("name", std::string()), std::string("bash"));
    CHECK(!chat_messages_json(req, true, false, false)[2].contains("name"));
    CHECK(!ChatDialect(ChatDialect::Qwen).names_tool_results());
    CHECK(!ChatDialect(ChatDialect::Gemma4).names_tool_results());

    const std::string got = render(req);
    CHECK(got.find(read_hdr) != std::string::npos);
    CHECK(got.find(bash_hdr) != std::string::npos);
    CHECK(got.find("<|message_tool|>readbash") == std::string::npos);
    ChatRequest after_one = req;
    after_one.messages.resize(3);
    const std::string one = render(after_one);
    CHECK(one.find(read_hdr) != std::string::npos);
    CHECK(!one.empty() && got.compare(0, one.size(), one) == 0);

    // a client's own name is kept, not replaced by the call's
    ChatRequest named = req;
    named.messages[2].name = "reader";
    CHECK(render(named).find("<|message_tool|>reader<|content_text|>ok") != std::string::npos);

    // red: without the names the template merges both calls into both headers
    const std::string red     = render_unnamed(req);
    const std::string red_one = render_unnamed(after_one);
    CHECK(red.find("<|message_tool|>readbash<|content_text|>ok") != std::string::npos);
    CHECK(red.compare(0, red_one.size(), red_one) != 0);
    CHECK(red != got);
}

// Two calls in ONE assistant turn with the same id (a proxy that numbers each turn's
// calls from call_0 and then rewrites a collision, or one that does not), answered by
// two results: the k-th result after the turn is the k-th call's (chat_json.h).
// A rule that gives every result the first call's name fails the second name check.
TEST(inkling_render_duplicate_ids_in_one_turn_pair_by_position) {
    ChatRequest req;
    req.model = "inkling2-mini";
    req.messages.push_back({"user", "Read it and run it.", {}, {}, {}, {}, {}});
    req.tools.push_back({"read", "Read a file", nlohmann::json::parse(R"({"type":"object","properties":{}})")});
    req.tools.push_back({"bash", "Run a command", nlohmann::json::parse(R"({"type":"object","properties":{}})")});
    ChatMessage assistant;
    assistant.role       = "assistant";
    assistant.tool_calls = {{"call_0", "read", "{}"}, {"call_0", "bash", "{}"}};
    req.messages.push_back(assistant);
    req.messages.push_back({"tool", "text", {}, "", "call_0", {}, {}});
    req.messages.push_back({"tool", "done", {}, "", "call_0", {}, {}});
    const nlohmann::json msgs = chat_messages_json(req, true, true, false);
    CHECK_EQ(msgs[2].value("name", std::string()), std::string("read"));
    CHECK_EQ(msgs[3].value("name", std::string()), std::string("bash"));
    const std::string got = render(req);
    CHECK(got.find("<|message_tool|>read<|content_text|>text") != std::string::npos);
    CHECK(got.find("<|message_tool|>bash<|content_text|>done") != std::string::npos);
    CHECK(got.find("readbash") == std::string::npos);
    // a third result past the turn's two calls takes the first call's name
    req.messages.push_back({"tool", "again", {}, "", "call_0", {}, {}});
    CHECK_EQ(chat_messages_json(req, true, true, false)[4].value("name", std::string()), std::string("read"));
    // red, on every run: unnamed, the template gives both results both names
    CHECK(render_unnamed(req).find("<|message_tool|>readbash<|content_text|>text") != std::string::npos);
}

// The start state of an Inkling 2 Mini turn. The template writes no generation
// prompt: every rendered prompt ends on the last message's <|end_message|>,
// and the model writes its own header and block kind (a thinking block, a text
// block, a call block). So the turn starts undecided under every effort, and
// the bare-opener rule (a prompt ending on the opener with no line break is
// inside the block, the Qwen4-35B-A3B layout) does not reach it: the Inkling
// opener is the header plus <|content_thinking|>, which this template never
// writes after the last message. A raw prompt that does end on that opener
// (the completions route, a client's own prefill) is inside the block, as for
// every other dialect. Mutation: make prompt_ends_inside_think_block true for
// the Inkling dialect and the three rendered cases fail; give the template a
// generation prompt that writes the opener and the same three fail.
TEST(inkling_generation_prompt_start_state) {
    const ChatDialect d(ChatDialect::Inkling);
    const std::string end(markers::kInkEndMessage);
    ChatRequest on = conversation(nullptr);
    on.has_enable_thinking = true;
    on.enable_thinking     = true;
    ChatRequest off = conversation(nullptr);
    off.has_enable_thinking = true;
    off.enable_thinking     = false;
    const std::pair<const char*, ChatRequest> cases[] = {
        {"thinking on, no effort", on},
        {"enable_thinking=false (none)", off},
        {"the template default (0.9)", conversation(nullptr)},
        {"effort low", conversation("low")},
    };
    for (const auto& [name, req] : cases) {
        (void) name;
        const std::string p = render(req);
        CHECK(p.ends_with(end));
        CHECK(!p.ends_with(std::string(markers::kInkThinkOpen)));
        CHECK(!api::prompt_ends_inside_think_block(p, d));
        CHECK(!api::prompt_ends_after_think_block(p, d));
    }
    CHECK(render(off).find("Thinking effort level: 0<|end_message|>") != std::string::npos);
    const std::string raw = render(off) + std::string(markers::kInkThinkOpen);
    CHECK(api::prompt_ends_inside_think_block(raw, d));
    CHECK(api::prompt_ends_inside_think_block(raw + "\n", d));
}

namespace {

// Inkling 2 Mini's framing as single tokens (the ids are this stub's); the
// opener is two of them, so the think pair's opener is text and its closer is
// <|end_message|>'s id, as the backend builds it (build_think_ids).
constexpr int kInkHeaderId = 200001;
constexpr int kInkThinkId  = 200002;
constexpr int kInkTextId   = 200003;
constexpr int kInkEndId    = 200004;
constexpr int kInkEogId    = 200005;

using InkScript = std::vector<std::pair<std::string, int>>;

class InklingBackend final : public Backend {
public:
    explicit InklingBackend(InkScript script) : script_(std::move(script)) {
        status_.id          = "inkling2-mini";
        status_.served_id   = "inkling2-mini";
        status_.n_ctx_train = kStubNCtxTrain;
        status_.loaded      = true;
        status_.stub        = true;
        status_.n_ctx       = 8192;
        status_.dialect     = dialect_from_template(kInklingTemplate, ChatDialect(ChatDialect::Qwen));
    }
    const ModelStatus& status() const override { return status_; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest& req) const override {
        rendered_ = render(req);
        return rendered_;
    }
    ThinkBlockIds think_block_ids(ChatDialect) const override {
        ThinkBlockIds ids;
        ids.open_close_ids = {{-1, kInkEndId}};
        ids.close_ids      = {kInkEndId};
        ids.open_tags      = {std::string(markers::kInkThinkOpen)};
        ids.close_tags     = {std::string(markers::kInkEndMessage)};
        ids.eog            = {kInkEogId};
        return ids;
    }
    FinishReason generate(const GenerationInput& in, int, const TokenCallback& on_piece,
                          GenerationStats& stats) override {
        think_open_ = in.think_open;
        for (const auto& [piece, id] : script_) {
            ++stats.completion_tokens;
            if (on_piece(piece, id) != Control::Continue) return FinishReason::Stop;
        }
        return FinishReason::Stop;
    }
    const std::string& rendered() const { return rendered_; }
    bool               think_open() const { return think_open_; }

private:
    struct Tok final : public Tokenizer {
        std::vector<int> encode(std::string_view) override { return {}; }
        std::string      decode(const std::vector<int>&) override { return {}; }
        std::string      decode_one(int) override { return {}; }
        int              eos_id() const override { return kInkEogId; }
    } tok_;
    InkScript           script_;
    ModelStatus         status_;
    mutable std::string rendered_;
    bool                think_open_ = true;
};

struct InkOut {
    std::string reasoning, content;
    bool        think_open = true, backend_think_open = true;
};

InkOut ink_run(const InkScript& script, bool thinking, bool stream) {
    Config         cfg;
    InklingBackend backend(script);
    api::SlotPool  slots{1};
    api::Context   ctx;
    cfg.stub    = true;
    ctx.cfg     = &cfg;
    ctx.backend = &backend;
    ctx.slots   = &slots;
    nlohmann::json body = {
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}})},
        {"chat_template_kwargs", {{"enable_thinking", thinking}}}};
    api::PreparedChat prep;
    InkOut            o;
    const auto        err = api::prepare_chat(ctx, body, prep);
    CHECK(!err.has_value());
    if (err.has_value()) return o;
    CHECK(backend.rendered().ends_with(std::string(markers::kInkEndMessage)));
    o.think_open = prep.think_open;
    if (!stream) {
        const api::HttpResult r = api::run_chat(ctx, prep, 0);
        CHECK_EQ(r.status, 200);
        if (r.status != 200) return o;
        const nlohmann::json& msg = r.body["choices"][0]["message"];
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string())
            o.reasoning = msg["reasoning_content"].get<std::string>();
        if (msg["content"].is_string()) o.content = msg["content"].get<std::string>();
    } else {
        api::stream_chat(ctx, prep, 0, [&](std::string_view frame) {
            if (frame.rfind("data: ", 0) != 0) return true;
            std::string payload(frame.substr(6));
            while (!payload.empty() && payload.back() == '\n') payload.pop_back();
            if (payload == "[DONE]") return true;
            const nlohmann::json j = nlohmann::json::parse(payload);
            if (!j.contains("choices")) return true;
            for (const nlohmann::json& c : j["choices"]) {
                if (!c.contains("delta")) continue;
                const nlohmann::json& dl = c["delta"];
                if (dl.contains("reasoning_content")) o.reasoning += dl["reasoning_content"].get<std::string>();
                if (dl.contains("content") && dl["content"].is_string()) o.content += dl["content"].get<std::string>();
            }
            return true;
        });
    }
    o.backend_think_open = backend.think_open();
    return o;
}

// A thinking-off turn: the model writes a text block only.
InkScript ink_text_script() {
    return {{std::string(markers::kInkMessageModel), kInkHeaderId},
            {std::string(markers::kInkContentText), kInkTextId},
            {"Paris.", 1000},
            {std::string(markers::kInkEndMessage), kInkEndId}};
}

// A thinking turn: a thinking block, then the text block.
InkScript ink_think_script() {
    return {{std::string(markers::kInkMessageModel), kInkHeaderId},
            {std::string(markers::kInkContentThink), kInkThinkId},
            {"The capital of France.", 1001},
            {std::string(markers::kInkEndMessage), kInkEndId},
            {std::string(markers::kInkMessageModel), kInkHeaderId},
            {std::string(markers::kInkContentText), kInkTextId},
            {"Paris.", 1000},
            {std::string(markers::kInkEndMessage), kInkEndId}};
}

}  // namespace

// The reply through prepare_chat on the Inkling template, non-streamed and
// streamed: the start state the backend gets is undecided with thinking on and
// off, a thinking-off reply (a text block) lands in content with no reasoning,
// and a thinking reply splits at the block's end. Mutation: as above (the
// Inkling prompt read as inside the block) and think_open turns true on every
// row here.
TEST(inkling_reply_split_thinking_on_and_off) {
    for (const bool stream : {false, true}) {
        const InkOut off = ink_run(ink_text_script(), false, stream);
        CHECK(!off.think_open);
        CHECK(!off.backend_think_open);
        CHECK_EQ(off.content, std::string("Paris."));
        CHECK(off.reasoning.empty());
        const InkOut on = ink_run(ink_think_script(), true, stream);
        CHECK(!on.think_open);
        CHECK(!on.backend_think_open);
        CHECK_EQ(on.reasoning, std::string("The capital of France."));
        CHECK_EQ(on.content, std::string("Paris."));
    }
}
