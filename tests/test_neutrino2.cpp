// Neutrino-2 (TQ #460): the serving layer of Fermion Research's Inkling-2-Mini
// compression - GGUF architecture 'inkling2_loop' with 'inkling2_loop.fv51 =
// true' (contrib/llama.cpp 0616/0617). The dialect served is Inkling's own:
// the artifact's chat_template.jinja writes the same <|message_*|> /
// <|content_*|> framing, the same tool_declare block, the same call form and
// the same token ids as Inkling 2 Mini's template (core/markers.h encodes
// that vocabulary - kInkContentThink IS <|content_thinking|>, kInkModelEnd IS
// <|content_model_end_sampling|>, the file's eos), so the template probe, the
// reasoning split, the tool-call parser and the grammar are all shared. This
// file pins the Neutrino-2 terms the shared path must not paper over:
//
//   - the template's own bytes: the identity injection ("You are Neutrino-2,
//     an AI assistant by Fermion Research." - prepended to a system turn that
//     does not name Neutrino, alone when there is no system turn at all), the
//     developer role, the effort message at the model's own effort_map values
//     (0.45 at medium, not Inkling 2 Mini's 0.7), the suppress tail, the
//     raises (unknown role, unknown effort, audio input, string arguments);
//   - the thinking budget the reference server scales by effort (core/
//     neutrino2.h, the model card: 0 at none, 2048 at low, 4096 at medium,
//     12288 at high) and the three sources' precedence;
//   - the loop core's KV sizing: 48 execution layers for the bundled file's
//     24 blocks x core [6, 18) x 3 passes (the pin's expansion, contrib/
//     llama.cpp 0137), 40 windowed + 8 full slots, and the 131,072-token
//     cache that fits a 24 GB card beside the ~4.86 GB of weights
//     (docs/neutrino2-fv51-spec.md);
//   - the load contract: a build whose layers are not the file's geometry is
//     a refusal, never a quiet unlooped serve.
//
// The render goldens were produced from the embedded template text by arcint's
// own minja through the same harness a request render takes (chat_messages_json
// + template_context + minja with polyfills off, as tests/test_inkling.cpp
// does) and hand-checked against the template's logic. The token ids are the
// artifact tokenizer's (added_tokens in tokenizer.json): 200001 message_model,
// 200004 content_text, 200006 content_model_end_sampling (the file's eos),
// 200008 content_thinking, 200010 end_message.
#include "api/handlers.h"
#include "core/admission.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/neutrino2.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "core/toolgrammar.h"
#include "exec/chat_json.h"
#include "harness.h"

#include <nlohmann/json.hpp>

// minja declares `using json = nlohmann::ordered_json` at global scope, which
// clashes with `using nlohmann::json`; this file keeps to ordered_json, as
// test_inkling.cpp does.
#include <minja/chat-template.hpp>

#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace lgc;

namespace {

// The artifact's own template, as shipped for Neutrino-2 (the GGUF carries
// it too: chat_template, embedded by the converter from the same file).
constexpr const char* kNeutrino2Template = R"NEUTRINO({%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.45, "high": 0.8, "xhigh": 0.95, "max": 0.95} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "developer": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- set default_identity = "You are Neutrino-2, an AI assistant by Fermion Research." -%}
{%- set disable_think = (enable_thinking is defined and enable_thinking is sameas false) -%}
{%- set suppress_thinking = disable_think or (reasoning_effort is defined and reasoning_effort is not none and ((reasoning_effort is string and (reasoning_effort | trim | lower) == "none") or (reasoning_effort is number and (reasoning_effort | float) == 0.0))) -%}

{%- macro emit_thinking_effort() -%}
    {%- if disable_think -%}
        {%- set num = 0.0 -%}
    {%- else -%}
        {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.45 -%}
        {%- if eff is string -%}
            {%- set key = eff | trim | lower -%}
            {%- if key not in effort_map -%}
                {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}
            {%- endif -%}
            {%- set num = effort_map[key] -%}
        {%- else -%}
            {%- set num = eff | float -%}
        {%- endif -%}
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

{%- set has_sys = namespace(v=false) -%}
{%- for message in messages -%}
    {%- if message.role in ("system", "developer") -%}
        {%- set has_sys.v = true -%}
    {%- endif -%}
{%- endfor -%}
{%- if not has_sys.v -%}
    {{- "<|message_system|><|content_text|>" ~ default_identity ~ "<|end_message|>" -}}
{%- endif -%}

{%- set state = namespace(effort_emitted=false, sys_id_done=false) -%}
{%- for message in messages -%}
    {%- if message.role not in role_token -%}
        {{- raise_exception("Unknown message role: " ~ message.role) -}}
    {%- endif -%}
    {%- if not state.effort_emitted and message.role not in ("system", "developer") -%}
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
        {%- if message.role in ("system", "developer") and not state.sys_id_done -%}
            {%- set state.sys_id_done = true -%}
            {%- set c_trim = message.content | trim -%}
            {%- set c_low = c_trim | lower -%}
            {%- if not c_trim -%}
                {{- rtok ~ "<|content_text|>" ~ default_identity ~ "<|end_message|>" -}}
            {%- elif "neutrino" not in c_low -%}
                {{- rtok ~ "<|content_text|>" ~ default_identity ~ "\n\n" ~ message.content ~ "<|end_message|>" -}}
            {%- else -%}
                {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
            {%- endif -%}
        {%- else -%}
            {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
        {%- endif -%}
    {%- elif message.content -%}
        {%- if message.role in ("system", "developer") and not state.sys_id_done -%}
            {%- set state.sys_id_done = true -%}
            {%- set joined = namespace(t="") -%}
            {%- for part in message.content -%}
                {%- if part is string -%}
                    {%- set joined.t = joined.t ~ part -%}
                {%- elif part.text is defined and part.text is string -%}
                    {%- set joined.t = joined.t ~ part.text -%}
                {%- endif -%}
            {%- endfor -%}
            {%- set j_low = joined.t | trim | lower -%}
            {%- if "neutrino" not in j_low -%}
                {{- rtok ~ "<|content_text|>" ~ default_identity ~ "<|end_message|>" -}}
            {%- endif -%}
        {%- endif -%}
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
                {{- raise_exception("Neutrino-2 does not accept audio input") -}}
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
{%- if (add_generation_prompt is not defined or add_generation_prompt) and suppress_thinking and (not messages or messages[-1].role != "assistant") -%}
    {{- "<|message_model|><|content_text|>" -}}
{%- endif -%}
)NEUTRINO";

// The same steps the llama backend takes: a request's messages and tools as
// the template's JSON (chat_json.h), the template's context
// (template_context), and minja with polyfills off - as test_inkling.cpp's
// harness. `name_tool_results` is chat_messages_json's third argument: the
// dialect's (render) or false (render_unnamed).
std::string render_with(const ChatRequest& req, bool name_tool_results) {
    std::string    err;
    nlohmann::json ctx = template_context(req, err, kNeutrino2Template);
    CHECK(err.empty());
    minja::chat_template tmpl(kNeutrino2Template, "", "");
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

// A two-turn conversation with tools, an assistant replay carrying reasoning
// and a call, and the tool result - as test_inkling.cpp's, at Neutrino-2's
// values. `effort` null leaves the request silent (the template's own 0.45).
ChatRequest conversation(const char* effort, bool numeric = false) {
    ChatRequest req;
    req.model = "neutrino-2";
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
        nlohmann::json body = {{"model", "neutrino-2"},
                               {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                               {"reasoning_effort", 0.45}};
        CHECK(!parse_chat_request(body, req).has_value());
        req.messages = conversation(nullptr).messages;
        req.tools    = conversation(nullptr).tools;
    } else if (effort != nullptr) {
        nlohmann::json body = {{"model", "neutrino-2"},
                               {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                               {"reasoning_effort", effort}};
        CHECK(!parse_chat_request(body, req).has_value());
        req.messages = conversation(nullptr).messages;
        req.tools    = conversation(nullptr).tools;
    }
    return req;
}

// A one-message request, the render goldens' base.
ChatRequest single(const char* role, const char* content) {
    ChatRequest req;
    req.model    = "neutrino-2";
    req.messages = {{role, content, {}, {}, {}, {}, {}}};
    return req;
}

// The model's framing, one block per script() call - as test_inkling.cpp's.
std::string script(std::string_view role, std::string_view kind, std::string_view body) {
    return std::string(role) + std::string(kind) + std::string(body) + std::string(markers::kInkEndMessage);
}

}  // namespace

// ------------------------------------------------------------- template bytes

// The default render: no effort named, the template's own 0.45; the system
// turn does not name Neutrino, so the identity is prepended.
// Mutation: drop the identity injection and the system turn renders alone.
TEST(neutrino2_render_default_system_user) {
    const std::string got = render(single("user", "Weather in Berlin?"));
    // no system turn at all: the identity block stands alone
    CHECK(got.find("<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion Research."
                   "<|end_message|>") == 0);
    const std::string effort_and_user =
        "<|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>"
        "<|message_user|><|content_text|>Weather in Berlin?<|end_message|>";
    CHECK(got.find(effort_and_user) != std::string::npos);
    CHECK(got.find("<|message_model|>") == std::string::npos);   // no generation tail unless suppressed

    ChatRequest req = single("user", "Weather in Berlin?");
    req.messages.insert(req.messages.begin(), {"system", "You are a concise helper.", {}, {}, {}, {}, {}});
    const std::string with_sys = render(req);
    CHECK(with_sys.find("<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion "
                        "Research.\n\nYou are a concise helper.<|end_message|>") == 0);
}

// A system turn that names Neutrino keeps its own text: the identity is not
// prepended a second time.
// Mutation: drop the "neutrino" check and the identity precedes it.
TEST(neutrino2_render_system_naming_neutrino_is_kept) {
    const std::string got = render(single("system", "You are Neutrino, a terse assistant."));
    CHECK(got.find("<|message_system|><|content_text|>You are Neutrino, a terse assistant.<|end_message|>") == 0);
    CHECK(got.find("Fermion Research") == std::string::npos);
    // an empty system turn takes the identity alone
    const std::string empty = render(single("system", ""));
    CHECK(empty.find("<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion "
                     "Research.<|end_message|>") == 0);
}

// The developer role: the system framing, the identity injection, and the
// effort message after it (a developer turn is no reason to emit early).
// Mutation: drop "developer" from the role_token dict and the render raises.
TEST(neutrino2_render_developer_role) {
    const std::string got = render(single("developer", "Be terse."));
    CHECK(got.find("<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion "
                   "Research.\n\nBe terse.<|end_message|>") == 0);
    CHECK(got.find("Thinking effort level: 0.45") != std::string::npos);
    ChatRequest req;
    req.model    = "neutrino-2";
    req.messages = {{"developer", "Be terse.", {}, {}, {}, {}, {}},
                    {"user", "hi", {}, {}, {}, {}, {}}};
    const std::string two = render(req);
    // the effort message comes after the developer block, before the user turn
    CHECK(two.find("Be terse.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.45"
                   "<|end_message|><|message_user|><|content_text|>hi<|end_message|>") != std::string::npos);
}

// The effort message at the model's own effort_map values - none 0, minimal
// 0.1, low 0.2, medium 0.45, high 0.8, xhigh 0.95, max 0.95 - and "none" (or
// a number 0) suppresses the answer channel: the prompt ends in the open text
// block. Inkling 2 Mini's map (0.7/0.9/0.99) is a different artifact's; these
// are Neutrino-2's.
// Mutation: read Inkling 2 Mini's values and every golden here differs.
TEST(neutrino2_render_effort_names_and_numbers) {
    const char* names[]    = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    const char* expected[] = {"0", "0.1", "0.2", "0.45", "0.8", "0.95", "0.95"};
    for (size_t i = 0; i < 7; ++i) {
        const std::string got = render(conversation(names[i]));
        CHECK(got.find(std::string("<|content_text|>Thinking effort level: ") + expected[i] +
                       "<|end_message|>") != std::string::npos);
        if (i == 0) {   // none: the suppress tail opens the answer channel
            CHECK(got.find("<|message_user|><|content_text|>Thanks<|end_message|><|message_model|>"
                           "<|content_text|>") != std::string::npos);
        } else {
            CHECK(got.find("<|message_model|><|content_text|>") == std::string::npos);
        }
    }
    // a numeric effort renders as its number
    const std::string num = render(conversation(nullptr, true));
    CHECK(num.find("<|content_text|>Thinking effort level: 0.45<|end_message|>") != std::string::npos);
    // out of range is refused at parse, as everywhere
    nlohmann::json bad = {{"model", "neutrino-2"},
                          {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                          {"reasoning_effort", 1.0}};
    ChatRequest req;
    CHECK(parse_chat_request(bad, req).has_value());
}

// enable_thinking=false reaches the template (template_context passes it for
// every dialect) and the template's disable_think branch suppresses like
// "none" - with or without an effort named. Inkling 2 Mini's template ignores
// the flag; Neutrino-2's reads it, and arcint's "off" mapping agrees.
// Mutation: stop passing enable_thinking for Inkling-dialect templates and the
// first render falls to the template's default 0.45.
TEST(neutrino2_render_enable_thinking_false_suppresses) {
    nlohmann::json body = {{"model", "neutrino-2"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"chat_template_kwargs", {{"enable_thinking", false}}}};
    ChatRequest off;
    CHECK(!parse_chat_request(body, off).has_value());
    CHECK(off.has_enable_thinking && !off.enable_thinking);
    const std::string got = render(off);
    CHECK(got.find("<|content_text|>Thinking effort level: 0<|end_message|>") != std::string::npos);
    CHECK(got.find("<|message_model|><|content_text|>") != std::string::npos);
    // the flag with a named level: the template's own precedence suppresses
    // anyway (disable_think wins over the effort)
    ChatRequest both = off;
    both.chat_template_kwargs = {{"enable_thinking", false}, {"reasoning_effort", "high"}};
    const std::string both_got = render(both);
    CHECK(both_got.find("<|content_text|>Thinking effort level: 0<|end_message|>") != std::string::npos);
    // thinking left on and no level: the template's own default stays
    ChatRequest on = single("user", "hi");
    on.has_enable_thinking = true;
    on.enable_thinking     = true;
    CHECK(render(on).find("Thinking effort level: 0.45") != std::string::npos);
}

// The full conversation at Neutrino-2's bytes: the tool_declare block with
// sorted keys, the identity + system turn, the effort message, the assistant
// replay (thinking block, call, model_end_sampling), the named tool result.
// Mutation: drop dictsort(case_sensitive=true) and the args render raises;
// drop the identity and the system turn renders bare.
TEST(neutrino2_render_full_conversation) {
    const std::string got = render(conversation("medium"));
    const std::string expected =
        "<|message_system|>tool_declare<|content_xml|>"
        R"([{"description":"Current weather for a city","name":"get_weather","parameters":{"properties":{"city":{"type":"string"},"units":{"properties":{"temp":{"type":"string"}},"type":"object"}},"required":["city"],"type":"object"},"type":"function"}])"
        "<|end_message|>"
        "<|message_system|><|content_text|>You are Neutrino-2, an AI assistant by Fermion "
        "Research.\n\nYou are concise.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>"
        "<|message_user|><|content_text|>Weather in Berlin?<|end_message|>"
        "<|message_model|><|content_thinking|>Need the current weather.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>"
        R"({"name":"get_weather","args":{"city":"Berlin","units":{"temp":"c"}}})"
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_tool|>get_weather<|content_text|>12 C<|end_message|>"
        "<|message_user|><|content_text|>Thanks<|end_message|>";
    CHECK_EQ(got, expected);
    // the unnamed render: the template's own tool_call_id lookup names the
    // result the same way (arcint's name_tool_results agrees, not replaces)
    const std::string unnamed = render_unnamed(conversation(nullptr));
    CHECK(unnamed.find("<|message_tool|>get_weather<|content_text|>12 C<|end_message|>") != std::string::npos);
}

// The suppress tail's three conditions, the template's own: effort none (or
// enable_thinking false), add_generation_prompt, and the last turn not the
// model's. Each arm below flips one; the tail appears exactly when all three
// hold, and a continuation ends on the model_end_sampling marker.
// Mutation: drop the last-turn condition and a continuation after an assistant
// turn gets a second open block.
TEST(neutrino2_render_suppress_tail_conditions) {
    auto render_agp = [](const ChatRequest& req, bool agp) {
        std::string    err;
        nlohmann::json ctx = template_context(req, err, kNeutrino2Template);
        CHECK(err.empty());
        minja::chat_template tmpl(kNeutrino2Template, "", "");
        minja::chat_template_inputs in;
        const ChatDialect d(ChatDialect::Inkling);
        in.messages              = chat_messages_json(req, d.replays_arguments_as_object(), true, false);
        in.add_generation_prompt = agp;
        if (!ctx.empty()) in.extra_context = nlohmann::ordered_json(ctx);
        minja::chat_template_options opts;
        opts.apply_polyfills = false;
        return tmpl.apply(in, opts);
    };
    ChatRequest req;
    req.model = "neutrino-2";
    req.messages.push_back({"user", "hi", {}, {}, {}, {}, {}});
    nlohmann::json body = {{"model", "neutrino-2"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"reasoning_effort", "none"}};
    ChatRequest none;
    CHECK(!parse_chat_request(body, none).has_value());
    // effort none + agp + last user: the tail opens the answer channel
    CHECK(render_agp(none, true).find("<|message_user|><|content_text|>hi<|end_message|><|message_model|>"
                                      "<|content_text|>") != std::string::npos);
    // agp false: no tail, the render ends on the user turn
    const std::string no_agp = render_agp(none, false);
    CHECK(no_agp.find("<|message_model|>") == std::string::npos);
    // the last turn the model's: no tail even with agp - the render ends on
    // the marker
    ChatRequest cont = none;
    cont.messages.push_back({"assistant", "Hello!", {}, {}, {}, {}, {}});
    const std::string got = render_agp(cont, true);
    CHECK(got.find("<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>") !=
          std::string::npos);
    CHECK(got.find("<|content_model_end_sampling|>") + std::string("<|content_model_end_sampling|>").size() ==
          got.size());
}

// The template's raises, at its own words: an unknown role, an unknown effort,
// an out-of-range effort, audio input, and string tool-call arguments (the
// template requires a parsed object - "canonicalize upstream"; the engine's
// chat_json passes objects). The effort raises ride the kwargs object: the
// engine's parser and template_context filter a typed field first (an unknown
// level maps to no level, a number is range-checked), so the template's own
// raise is only reachable on the client's raw path - which is exactly where it
// must hold.
// Mutation: soften any raise and the render answers with a prompt the model
// was not trained on.
TEST(neutrino2_render_raises) {
    ChatRequest role;
    role.model    = "neutrino-2";
    role.messages = {{"oracle", "hi", {}, {}, {}, {}, {}}};
    bool threw = false;
    try {
        render(role);
    } catch (const std::exception& e) {
        threw = std::string(e.what()).find("Unknown message role: oracle") != std::string::npos;
    }
    CHECK(threw);

    threw = false;
    try {
        ChatRequest bogus = conversation(nullptr);
        bogus.chat_template_kwargs["reasoning_effort"] = "bogus";
        render(bogus);
    } catch (const std::exception& e) {
        threw = std::string(e.what()).find("Unknown reasoning_effort: bogus") != std::string::npos;
    }
    CHECK(threw);

    // A number past the range reaches the template through the same raw path:
    // the engine's parser refuses it on the typed field, the kwargs object does not
    threw = false;
    try {
        ChatRequest wide = conversation(nullptr);
        wide.chat_template_kwargs["reasoning_effort"] = 1.5;
        render(wide);
    } catch (const std::exception& e) {
        threw =
            std::string(e.what()).find("reasoning_effort must be in [0.0, 0.99]") != std::string::npos;
    }
    CHECK(threw);

    // audio: the parser refuses it before the template (text and image_url
    // parts only, core/chat.cpp), and the template itself raises its own
    // refusal when a list part reaches it raw
    {
        nlohmann::json user;
        user["role"] = "user";
        nlohmann::json part;
        part["type"] = "audio";
        part["data"] = "x";
        user["content"] = nlohmann::json::array();
        user["content"].push_back(part);
        nlohmann::json body;
        body["model"]    = "neutrino-2";
        body["messages"] = nlohmann::json::array();
        body["messages"].push_back(user);
        ChatRequest parsed;
        const auto err = parse_chat_request(body, parsed);
        CHECK(err.has_value());
        CHECK(err->find("audio") != std::string::npos);
    }
    {
        minja::chat_template tmpl(kNeutrino2Template, "", "");
        minja::chat_template_inputs in;
        nlohmann::ordered_json part;
        part["type"] = "audio";
        part["data"] = "x";
        nlohmann::ordered_json user;
        user["role"] = "user";
        user["content"] = nlohmann::ordered_json::array();
        user["content"].push_back(part);
        in.messages = nlohmann::ordered_json::array();
        in.messages.push_back(user);
        minja::chat_template_options opts;
        opts.apply_polyfills = false;
        bool threw = false;
        try {
            tmpl.apply(in, opts);
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("Neutrino-2 does not accept audio input") != std::string::npos;
        }
        CHECK(threw);
    }

    // string arguments reach the template raw only when the caller bypasses
    // chat_json's object form; the template refuses them
    threw = false;
    try {
        minja::chat_template tmpl(kNeutrino2Template, "", "");
        minja::chat_template_inputs in;
        nlohmann::ordered_json user;
        user["role"]    = "user";
        user["content"] = "hi";
        nlohmann::ordered_json fn;
        fn["name"]      = "get_weather";
        fn["arguments"] = "{\"city\":\"Berlin\"}";
        nlohmann::ordered_json call;
        call["id"]       = "c0";
        call["type"]     = "function";
        call["function"] = fn;
        nlohmann::ordered_json assistant;
        assistant["role"]       = "assistant";
        assistant["content"]    = "";
        assistant["tool_calls"] = nlohmann::ordered_json::array();
        assistant["tool_calls"].push_back(call);
        in.messages = nlohmann::ordered_json::array();
        in.messages.push_back(user);
        in.messages.push_back(assistant);
        minja::chat_template_options opts;
        opts.apply_polyfills = false;
        tmpl.apply(in, opts);
    } catch (const std::exception& e) {
        threw = std::string(e.what()).find("tool call arguments must be a parsed object") != std::string::npos;
    }
    CHECK(threw);
}

// The template is Inkling's for the probe: the markers, the dialect and the
// strict effort set all follow it - the seven names the template quotes, "off"
// folding to "none", numbers in [0, 0.99], and an unknown name refused with
// the list before the render.
// Mutation: drop a name from the effort_map dict and the strict list loses it.
TEST(neutrino2_template_detection_and_effort_set) {
    CHECK(is_inkling_template(kNeutrino2Template));
    CHECK(dialect_from_template(kNeutrino2Template, ChatDialect::Gemma4).inkling());
    const std::vector<std::string> levels = template_reasoning_effort_levels(kNeutrino2Template);
    CHECK(levels.size() == 7);
    for (const char* ok : {"none", "minimal", "low", "medium", "high", "xhigh", "max", "off"})
        CHECK(!check_strict_reasoning_effort(conversation(ok), levels).has_value());
    CHECK(!check_strict_reasoning_effort(conversation(nullptr), levels).has_value());
    const auto bad = check_strict_reasoning_effort(conversation("turbo"), levels);
    CHECK(bad.has_value());
    CHECK(bad->find("\"turbo\"") != std::string::npos);
    CHECK(bad->find("\"none\", \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"max\"") !=
          std::string::npos);
    ChatRequest kw = conversation(nullptr);
    kw.chat_template_kwargs = {{"reasoning_effort", 1.5}};
    CHECK(check_strict_reasoning_effort(kw, levels).has_value());
    kw.chat_template_kwargs = {{"reasoning_effort", "off"}};
    CHECK(!check_strict_reasoning_effort(kw, levels).has_value());
    CHECK(render(kw) == render(conversation("none")));   // the kwarg's "off" is mapped too
}

// ------------------------------------------------------- reasoning / calls

// The model's framing through the shared Inkling split: a thinking block, the
// answer, the model_end marker (the eos) - reasoning and content split clean.
// Mutation: drop the Inkling branch and the content keeps the framing.
TEST(neutrino2_reasoning_split_strips_the_framing) {
    const std::string raw = script(markers::kInkMessageModel, markers::kInkContentThink, "plan") +
                            script(markers::kInkMessageModel, markers::kInkContentText, "answer") +
                            std::string(markers::kInkModelEnd);
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Inkling);
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("plan"));
    CHECK_EQ(s.content, std::string("answer"));
}

// The token-id path at the artifact's own ids (tokenizer.json added_tokens):
// the closer <|end_message|> (200010) and the header <|message_model|>
// (200001) are special tokens; ordinary text cannot close the block.
// Mutation: drop the token_id == close_id_ test and the closer stays in
// reasoning.
TEST(neutrino2_reasoning_split_by_token_ids) {
    const std::vector<std::pair<std::string, int>> pieces = {
        {std::string(markers::kInkMessageModel), 200001},
        {std::string(markers::kInkContentThink), 200008},
        {"plan.", 10},
        {std::string(markers::kInkEndMessage), 200010},
        {std::string(markers::kInkMessageModel), 200001},
        {std::string(markers::kInkContentText), 200004},
        {"answer.", 11},
        {std::string(markers::kInkEndMessage), 200010},
        {std::string(markers::kInkModelEnd), 200006},   // the file's eos
    };
    const ReasoningSplit s = split_reasoning_tokens(pieces, ThinkStart::Undecided, ChatDialect::Inkling,
                                                    {{-1, 200010}});
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("plan."));
    CHECK_EQ(s.content, std::string("answer."));
}

// The call form the template writes is the call form the parser reads: the
// rendered block round-trips through parse_tool_calls at the Inkling dialect -
// name, nested arguments, and the header/JSON agreement the parser requires.
// Mutation: change the template's call spelling and the parse rejects it.
TEST(neutrino2_tool_call_round_trips_through_the_parser) {
    const std::string rendered = render(conversation("medium"));
    const std::string call     = "<|message_model|>get_weather<|content_invoke_tool_json|>"
                                R"({"name":"get_weather","args":{"city":"Berlin","units":{"temp":"c"}}})"
                                "<|end_message|>";
    CHECK(rendered.find(call) != std::string::npos);   // the template wrote exactly this
    const ToolCallParse p = parse_tool_calls(call, ChatDialect::Inkling);
    CHECK(!p.truncated);
    CHECK(p.reject_reason.empty());
    CHECK_EQ(p.calls.size(), 1u);
    CHECK_EQ(p.calls[0].name, std::string("get_weather"));
    CHECK_EQ(p.calls[0].arguments, std::string(R"({"city":"Berlin","units":{"temp":"c"}})"));
    CHECK(p.content.empty());
    // a header that disagrees with the JSON name is the parser's reject
    const ToolCallParse mismatch = parse_tool_calls(
        std::string("<|message_model|>other<|content_invoke_tool_json|>") +
            R"({"name":"get_weather","args":{}})" + std::string("<|end_message|>"),
        ChatDialect::Inkling);
    CHECK(!mismatch.reject_reason.empty());
}

// The grammar names the declared tools and its trigger is mainline's; the
// rendered call's prefix is the grammar's own open rule, so a call the
// template's form writes is a call the grammar enforces. (The GBNF on
// llama.cpp's grammar engine is test_inkling_grammar.cpp's - the same
// generate_inkling_tool_grammar, byte for byte, for this dialect.)
// Mutation: rename a tool in the grammar and the rule loses it.
TEST(neutrino2_grammar_matches_the_rendered_call) {
    ToolSpec t;
    t.name       = "get_weather";
    t.parameters = nlohmann::json::parse(R"({"type":"object","properties":{"city":{"type":"string"}}})");
    const std::string g = generate_inkling_tool_grammar({t});
    CHECK(g.find("root ::= ink-call") != std::string::npos);
    CHECK(g.find("\"get_weather\" ink-name-ws \"<|content_invoke_tool_json|>{\\\"name\\\":\\\"get_weather\\\",\\\"args\\\":\"") !=
          std::string::npos);
    CHECK_EQ(inkling_tool_grammar_trigger_pattern(), std::string("<\\|message_model\\|>\\s*([^<\\s])"));
    // the trigger matches the rendered header
    const std::regex trig(inkling_tool_grammar_trigger_pattern());
    CHECK(std::regex_search("<|message_model|>get_weather", trig));
    CHECK(!std::regex_search("<|message_model|>", trig));   // nothing after the header: no trigger
    // and the template's rendered call opens exactly where the grammar's rule does
    const std::string rendered = render(conversation("medium"));
    const std::string open     = "<|message_model|>get_weather<|content_invoke_tool_json|>"
                                R"({"name":"get_weather","args":)";
    CHECK(rendered.find(open) != std::string::npos);
}

// ------------------------------------------------------------- KV sizing

// The bundled file's geometry: 24 physical blocks, core [6, 18), 3 passes -
// the pin's expansion (prelude and coda once, the core once per pass) gives
// 48 execution layers, one KV slot each. A pass count below 2 is one pass.
// Mutation: read the expansion as block_count * passes and 3 passes give 72.
TEST(neutrino2_kv_layers_formula) {
    CHECK_EQ(lgc::neutrino2_kv_layers(24, 6, 18, 3), 48);   // the bundled file
    CHECK_EQ(lgc::neutrino2_kv_layers(24, 6, 18, 1), 24);
    CHECK_EQ(lgc::neutrino2_kv_layers(24, 6, 18, 0), 24);   // an absent key is the engine's 1
    CHECK_EQ(lgc::neutrino2_kv_layers(24, 6, 18, -2), 24);
    CHECK_EQ(lgc::neutrino2_kv_layers(24, 0, 0, 3), 24);    // an empty core runs once
    CHECK_EQ(lgc::neutrino2_kv_layers(24, -2, 26, 3), 72);  // a core past the blocks clamps to all of them
    CHECK_EQ(lgc::neutrino2_kv_layers(0, 6, 18, 3), 0);     // no blocks: no size, a refusal upstream
    CHECK_EQ(lgc::neutrino2_kv_layers(-1, 6, 18, 3), 0);
}

// The sliding-window pattern the file declares - the globals at 5, 11, 17, 23,
// every other physical layer local - splits the 48 execution layers into 40
// windowed and 8 full at 3 passes (the core's two globals count thrice, the
// prelude's and coda's once). One pass: 20 + 4.
// Mutation: count a core layer once and the globals lose their passes.
TEST(neutrino2_attention_split) {
    // the bundled file's pattern, as the GGUF declares it
    std::vector<bool> pattern(24, true);
    for (int g : {5, 11, 17, 23}) pattern[g] = false;
    const auto split = lgc::neutrino2_attention_split(pattern, 6, 18, 3);
    CHECK_EQ(split.swa, 40);
    CHECK_EQ(split.full, 8);
    const auto one = lgc::neutrino2_attention_split(pattern, 6, 18, 1);
    CHECK_EQ(one.swa, 20);
    CHECK_EQ(one.full, 4);
    // an empty or unread pattern is no split, never a guess
    const auto none = lgc::neutrino2_attention_split({}, 6, 18, 3);
    CHECK_EQ(none.swa, 0);
    CHECK_EQ(none.full, 0);
}

// libllama renders a boolean array as "[true, true, ..., false]" (llama-impl.cpp,
// gguf_kv_to_str); the parser reads the flags and nothing else.
// Mutation: read the first token only and the split collapses.
TEST(neutrino2_swa_pattern_parse) {
    std::string meta = "[";
    for (int i = 0; i < 24; ++i) {
        if (i) meta += ", ";
        meta += (i == 5 || i == 11 || i == 17 || i == 23) ? "false" : "true";
    }
    meta += "]";
    const std::vector<bool> pattern = lgc::neutrino2_parse_swa_pattern(meta);
    CHECK_EQ(pattern.size(), 24u);
    int globals = 0;
    for (size_t i = 0; i < pattern.size(); ++i)
        if (!pattern[i]) ++globals;
    CHECK_EQ(globals, 4);
    CHECK(lgc::neutrino2_parse_swa_pattern("").empty());
    CHECK(lgc::neutrino2_parse_swa_pattern("not an array").empty());
    CHECK(lgc::neutrino2_parse_swa_pattern("[true, bogus, false]").size() == 2u);   // tokens only
}

// The load contract: the layers libllama built must be the file's geometry -
// 48 KV for 24 blocks x core [6, 18) x 3 passes, 24 physical - or the start
// is refused. A loop geometry that did not take effect would serve the
// unrolled model at the wrong KV, without saying so in any line.
// Mutation: compare only the physical count and a 24-KV build passes.
TEST(neutrino2_check_loaded_rules) {
    CHECK(lgc::neutrino2_check_loaded(24, 6, 18, 3, 48, 24).empty());
    // the bare file: no loop keys, one pass, 24 KV for 24 blocks
    CHECK(lgc::neutrino2_check_loaded(24, 0, 0, 0, 24, 24).empty());
    CHECK(lgc::neutrino2_check_loaded(24, 6, 18, 1, 24, 24).empty());
    // physical blocks not the file's
    const auto bad_phys = lgc::neutrino2_check_loaded(24, 6, 18, 3, 48, 48);
    CHECK(!bad_phys.empty());
    CHECK(bad_phys.find("physical") != std::string::npos);
    // KV layers not the expansion's: the unlooped serve
    const auto bad_kv = lgc::neutrino2_check_loaded(24, 6, 18, 3, 24, 24);
    CHECK(!bad_kv.empty());
    CHECK(bad_kv.find("48") != std::string::npos);
    CHECK(!lgc::neutrino2_check_loaded(0, 6, 18, 3, 0, 0).empty());
}

// The 131,072-token claim on a 24 GB card: 8 full-attention layers at f16 are
// 4 GiB, the 40 windowed layers about 0.24 GiB at window 1024 plus a 512-token
// ubatch, against the ~4.86 GB of weights (the GGUF's own size) - the cache
// fits; the full-size SWA cache alone (8 head x 128 dim x 2 x 2 bytes x 131,072
// x 40) is exactly 20 GiB and with the weights would not.
// Mutation: size every layer at n_ctx and the "fits" assertion fails.
TEST(neutrino2_kv_bytes_fit_131k_on_24gb) {
    constexpr long long n_ctx    = 131072;
    constexpr long long window   = 1024;
    constexpr long long ubatch   = 512;
    constexpr long long weights  = 4863615296LL;   // the GGUF's size on disk
    constexpr long long card     = 24LL * 1024 * 1024 * 1024;
    const long long full = lgc::neutrino2_kv_bytes(8, 0, n_ctx, 0, 8, 128, 2, 2);
    CHECK_EQ(full, 8LL * n_ctx * 8 * 128 * 4);            // 4 GiB exactly
    const long long win = lgc::neutrino2_kv_bytes(0, 40, n_ctx, window + ubatch, 8, 128, 2, 2);
    CHECK_EQ(win, 40LL * (window + ubatch) * 8 * 128 * 4);
    const long long total = full + win;
    CHECK(total < card - weights);                        // weights + cache inside the card
    const long long full_size_swa = lgc::neutrino2_kv_bytes(0, 40, n_ctx, n_ctx, 8, 128, 2, 2);
    CHECK(full_size_swa >= 20LL * 1024 * 1024 * 1024);    // 20 GiB at the full size
    CHECK(full_size_swa + weights > card);                // ... and no fit beside the weights
}

// ------------------------------------------------------ thinking budget

// The reference server's effort-scaled budget (the model card: "up to 4,096 at
// medium, 2,048 at low, 12,288 at high, 0 at none, scaled by effort"), folded
// onto the template's seven names and its 0.0-0.99 numbers. The template's
// own effort_map boundaries are the map's: low 0.2, medium 0.45, high 0.8.
// Mutation: read Inkling 2 Mini's map values and the numeric folds disagree.
TEST(neutrino2_thinking_budget_map) {
    CHECK_EQ(lgc::neutrino2_thinking_budget(false, ""), kNeutrino2ThinkBudgetDefault);   // 4096, the template's 0.45
    for (const char* off : {"none", "off", "false", "0", "disabled", "NONE", " off "})
        CHECK_EQ(lgc::neutrino2_thinking_budget(true, off), 0);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "minimal"), 2048);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "low"), 2048);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "Medium"), 4096);   // folded as the template folds
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "medium"), 4096);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "high"), 12288);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "xhigh"), 12288);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "max"), 12288);
    // numbers, by the template's own map: 0.1/0.2 low, 0.45 medium, 0.8/0.95 high
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0"), 0);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0.0"), 0);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0.1"), 2048);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0.2"), 2048);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0.45"), 4096);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0.8"), 12288);
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "0.95"), 12288);
    // an unknown name is the default tier: the strict check refuses it with a
    // 400 before rendering, so the map never serves one
    CHECK_EQ(lgc::neutrino2_thinking_budget(true, "bogus"), kNeutrino2ThinkBudgetDefault);
}

// The three sources' precedence: the request's own think_budget (set, 0
// included) wins, then the unit's --think-budget, then the effort map, then
// off. The caller (api/handlers.cpp) derives the request's budget the same
// way for every Neutrino-2 request and nothing else.
// Mutation: let the unit's flag override the request's 0 and an explicit off
// comes back on.
TEST(neutrino2_request_budget_precedence) {
    // the request's, 0 included
    CHECK_EQ(lgc::neutrino2_request_thinking_budget(true, 0, 8192, true, "high"), 0);
    CHECK_EQ(lgc::neutrino2_request_thinking_budget(true, 999, 8192, true, "low"), 999);
    // the unit's --think-budget
    CHECK_EQ(lgc::neutrino2_request_thinking_budget(false, 0, 8192, true, "high"), 8192);
    // the effort map
    CHECK_EQ(lgc::neutrino2_request_thinking_budget(false, 0, 0, true, "medium"), 4096);
    CHECK_EQ(lgc::neutrino2_request_thinking_budget(false, 0, 0, false, ""), kNeutrino2ThinkBudgetDefault);
    // the unit's 0 is the switch off, not a budget
    CHECK_EQ(lgc::neutrino2_request_thinking_budget(false, 0, 0, true, "high"), 12288);
}

// The budget the reference serves at each effort the template names, end to
// end through the parse: the request's effort reaches effective_reasoning_
// effort, the map folds it, and the number is the card's.
TEST(neutrino2_budget_through_the_request_parse) {
    struct Row { const char* effort; bool numeric; int budget; };
    const Row rows[] = {{"none", false, 0}, {"low", false, 2048}, {"medium", false, 4096},
                        {"high", false, 12288}, {nullptr, true, 4096}};   // the template's own 0.45
    for (const Row& r : rows) {
        ChatRequest req;
        if (r.numeric) {
            nlohmann::json body = {{"model", "neutrino-2"},
                                   {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                                   {"reasoning_effort", 0.45}};
            CHECK(!parse_chat_request(body, req).has_value());
        } else {
            req = conversation(r.effort);
        }
        const EffectiveEffort eff = effective_reasoning_effort(req);
        std::string level = eff.is_string ? eff.level : std::to_string(
            req.chat_template_kwargs.contains("reasoning_effort") ? req.chat_template_kwargs.at("reasoning_effort").get<double>() : 0.0);
        CHECK_EQ(lgc::neutrino2_request_thinking_budget(false, 0, 0, eff.present, level), r.budget);
    }
}

// Admission: the fv51 flag is what separates a Neutrino-2 file from an Inkling
// 2 Mini file with the same physical geometry; the dialect is Inkling's; the
// tier is "runs" until the card window measures it (TQ #461).
// Mutation: match on the geometry alone and Inkling 2 Mini's "optimized for"
// row is promised to an unmeasured FV51 file.
TEST(neutrino2_admission) {
    const ModelGeometry n2{24, 2304, 24, 8, 128, 200058, true};
    const ModelGeometry inkling{24, 2304, 24, 8, 128, 200058, false};
    const Admission a = admit_model("inkling2_loop", n2, false);
    CHECK(a.model == AdmittedModel::Neutrino2);
    CHECK(a.tier == AdmissionTier::Runs);
    CHECK(dialect_of(AdmittedModel::Neutrino2) == ChatDialect::Inkling);
    // the uncompressed file keeps its own identity and tier
    const Admission b = admit_model("inkling2_loop", inkling, false);
    CHECK(b.model == AdmittedModel::Inkling2Mini);
    CHECK(b.tier == AdmissionTier::Optimized);
    // an fv51 file at a near-miss geometry takes no identity at all
    const ModelGeometry near_miss{23, 2304, 24, 8, 128, 200058, true};
    const Admission c = admit_model("inkling2_loop", near_miss, false);
    CHECK(c.model == AdmittedModel::None);
    CHECK(c.tier == AdmissionTier::Runs);
    // and the runs tier's refusals read the dialect: a template-named Inkling
    // unit keeps its dialect for the parse, the grammar stays refused
    CHECK(!runs_may_use_tool_grammar(AdmissionTier::Runs));
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect::Inkling));
}
