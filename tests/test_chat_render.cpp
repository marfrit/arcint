#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "exec/chat_json.h"
#include "harness.h"

#include <exception>
#include <fstream>
#include <sstream>
#include <string>

// minja declares `using json = nlohmann::ordered_json` at global scope, which
// clashes with the unit files' `using nlohmann::json`; the render case lives
// here, in its own translation unit, for that reason.
#include <minja/chat-template.hpp>

using namespace lgc;

namespace {
// Qwen3.8's effort line and its refusal, reduced to the fragment that matters,
// plus one output so the render shows the resolved level.
constexpr const char* kQwen38Fragment =
    "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
    "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}"
    "{{- raise_exception('bad effort') }}{%- endif %}"
    "effort={{ resolved_reasoning_effort }}";

nlohmann::json effort_context(const char* level) {
    nlohmann::json body = {{"model", "qwen3.8-27b"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"reasoning_effort", level}};
    ChatRequest req;
    CHECK(!parse_chat_request(body, req).has_value());
    std::string err;
    nlohmann::json ctx = template_context(req, err, kQwen38Fragment);
    CHECK(err.empty());
    return ctx;
}
}  // namespace

// The consumer's path without a model: the context template_context builds,
// rendered by minja (vendored, header-only) the way the llama render_chat does
// (apply_polyfills off), through a Qwen3.8-style fragment that raises on any
// level outside xhigh/medium/low. The negative arm shows the fragment can fail:
// the client's raw "high" raises, so the mapping is what makes it render.
TEST(reasoning_effort_renders_through_a_qwen38_style_template) {
    minja::chat_template tmpl(kQwen38Fragment, "", "");
    auto render = [&](const nlohmann::json& extra) {
        minja::chat_template_inputs in;
        in.messages              = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
        in.add_generation_prompt = true;
        if (!extra.empty()) in.extra_context = extra;
        minja::chat_template_options opts;
        opts.apply_polyfills = false;
        return tmpl.apply(in, opts);
    };
    CHECK_EQ(render(nlohmann::json::object()), std::string("effort=xhigh"));   // the default

    CHECK_EQ(render(effort_context("medium")), std::string("effort=medium"));
    CHECK_EQ(render(effort_context("high")), std::string("effort=xhigh"));
    CHECK_EQ(render(effort_context("low")), std::string("effort=low"));

    bool raw_high_raises = false;
    try {
        (void)render(nlohmann::json{{"reasoning_effort", "high"}});
    } catch (const std::exception&) {
        raw_high_raises = true;
    }
    CHECK(raw_high_raises);
}

// The real Qwen3.8 template maps "high" to "xhigh" itself, so the client's
// level passes through unchanged and the template translates it.
TEST(reasoning_effort_high_passes_through_a_template_that_maps_it) {
    constexpr const char* kMapsHigh =
        "{%- set r = reasoning_effort|default('xhigh') %}"
        "{%- if r == 'high' %}{%- set r = 'xhigh' %}{%- endif %}"
        "{%- if r not in ('xhigh', 'medium', 'low') %}{{- raise_exception('bad effort') }}{%- endif %}"
        "effort={{ r }}";
    nlohmann::json body = {{"model", "qwen3.8-27b"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"reasoning_effort", "high"}};
    ChatRequest req;
    CHECK(!parse_chat_request(body, req).has_value());
    std::string err;
    const nlohmann::json ctx = template_context(req, err, kMapsHigh);
    CHECK(err.empty());
    CHECK_EQ(ctx.value("reasoning_effort", nlohmann::json()), nlohmann::json("high"));
    minja::chat_template tmpl(kMapsHigh, "", "");
    minja::chat_template_inputs in;
    in.messages              = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
    in.add_generation_prompt = true;
    in.extra_context         = ctx;
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    CHECK_EQ(tmpl.apply(in, opts), std::string("effort=xhigh"));
}

// A template that declares its tools the way Granite 4.2's does,
// `value | tojson(ensure_ascii=False)`: the keyword is accepted (vendored minja,
// third_party/minja/PATCHES.md), non-ASCII text is written as it is, and the
// render with tools no longer throws. Synthetic fragment, same form.
TEST(tojson_takes_the_ensure_ascii_keyword) {
    minja::chat_template tmpl(
        "{%- for tool in tools -%}{{ '\\n' ~ (tool | tojson(ensure_ascii=False)) }}{%- endfor -%}", "", "");
    minja::chat_template_inputs in;
    in.messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
    in.tools    = nlohmann::ordered_json::parse(R"([{"name":"wetter","description":"Temperatur in M\u00fcnchen"}])");
    in.add_generation_prompt = true;
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    std::string out;
    try {
        out = tmpl.apply(in, opts);
    } catch (const std::exception& e) {
        CHECK_EQ(std::string(e.what()), std::string(""));   // a throw is a failure, not an abort
    }
    CHECK(out.find("\"name\": \"wetter\"") != std::string::npos);
    CHECK(out.find("M\xc3\xbcnchen") != std::string::npos);   // not escaped
}

// Gemma 4's template shape, reduced: a macro that wraps string values in a
// delimiter built by concatenation, dictsort over a mapping, a namespace, and a
// reasoning field read with .get(). The delimiter is a placeholder here, not
// the model's marker.
TEST(gemma_style_template_shapes_render) {
    minja::chat_template tmpl(
        "{%- macro fmt(v) -%}{%- if v is string -%}{{- '<q>' + v + '<q>' -}}{%- elif v is mapping -%}"
        "{{- '{' -}}{%- for k, x in v | dictsort -%}{{- k -}}:{{- fmt(x) -}}{%- if not loop.last %},{% endif -%}"
        "{%- endfor -%}{{- '}' -}}{%- else -%}{{- v -}}{%- endif -%}{%- endmacro -%}"
        "{%- set ns = namespace(n=0) -%}"
        "{%- for m in messages -%}{%- set ns.n = ns.n + 1 -%}{{- m['role'] ~ ':' -}}"
        "{{- m.get('reasoning_content') or '-' -}}{{- fmt({'b': 2, 'a': 'x'}) -}};{%- endfor -%}{{ ns.n }}",
        "", "");
    minja::chat_template_inputs in;
    in.messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
    in.add_generation_prompt = true;
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    CHECK_EQ(tmpl.apply(in, opts), std::string("user:-{a:<q>x<q>,b:2};1"));
}

// Gemma 4's template renders a mapping in its own form and a string by stripping
// braces, and minja's capability probe accepts a string: the dialect's rule is
// what keeps the replayed call in the model's syntax. Synthetic template, same
// branch: the first arm reads the arguments as a mapping.
TEST(gemma4_replays_tool_call_arguments_as_an_object) {
    minja::chat_template tmpl(
        "{%- for m in messages -%}{%- for tc in m.tool_calls or [] -%}"
        "{%- if tc.function.arguments is mapping -%}OBJ:{{ tc.function.arguments.city }}"
        "{%- else -%}STR:{{ tc.function.arguments }}{%- endif -%}{%- endfor -%}{%- endfor -%}",
        "", "");
    ChatRequest req;
    ChatMessage a;
    a.role = "assistant";
    ToolCall c;
    c.id        = "call_0";
    c.name      = "f";
    c.arguments = R"({"city":"Kassel"})";
    a.tool_calls.push_back(c);
    req.messages.push_back(a);
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    auto render = [&](ChatDialect d) {
        minja::chat_template_inputs in;
        in.messages = chat_messages_json(req, tmpl.original_caps().requires_object_arguments ||
                                                  d.replays_arguments_as_object(),
                                         d.names_tool_results(), d.replays_reasoning_as_thinking());
        return tmpl.apply(in, opts);
    };
    CHECK(!tmpl.original_caps().requires_object_arguments);   // the probe alone would pass a string
    CHECK_EQ(render(ChatDialect::Gemma4), std::string("OBJ:Kassel"));
    CHECK_EQ(render(ChatDialect::Qwen), std::string("STR:{\"city\":\"Kassel\"}"));
    CHECK_EQ(render(ChatDialect::Extended), std::string("STR:{\"city\":\"Kassel\"}"));
}

// Dory1.0-4B's template (read from the GGUF, not committed): ChatML framing, an assistant turn replayed
// with its calls as `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
// from `tool_call.arguments|items` (so the arguments must reach it as an object), and a generation prompt
// that ends inside an open think block when thinking is on (the template's default) and carries an empty
// pair when it is off. This is its shape reduced to those branches. The Qwen dialect renders it through
// minja's own capability probe, with no parser or dialect change.
TEST(dory_template_shape_renders_under_the_qwen_dialect) {
    const std::string start(markers::kTurnStart), end(markers::kTurnEnd);
    const std::string open(markers::kThinkOpen), close(markers::kThinkClose);
    const std::string src =
        "{%- for message in messages -%}{%- if message.tool_calls is defined and message.tool_calls | length > 0 -%}"
        "{{- '" + start + R"(assistant\n' -}})"
        "{%- for tool_call in message.tool_calls -%}"
        "{%- if tool_call.function is defined -%}{%- set tool_call = tool_call.function -%}{%- endif -%}"
        R"({{- '<tool_call>\n<function=' ~ tool_call.name ~ '>\n' -}})"
        "{%- if tool_call.arguments is defined -%}{%- for args_name, args_value in tool_call.arguments|items -%}"
        R"({{- '<parameter=' ~ args_name ~ '>\n' ~ args_value | string ~ '\n</parameter>\n' -}})"
        R"({%- endfor -%}{%- endif -%}{{- '</function>\n</tool_call>\n' -}}{%- endfor -%}{{- ')" + end + R"(\n' -}})"
        "{%- endif -%}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{%- set enable_thinking = enable_thinking if enable_thinking is defined else True -%}"
        "{%- if enable_thinking -%}{{- '" + start + "assistant\\n" + open + R"(\n' -}})"
        "{%- else -%}{{- '" + start + "assistant\\n" + open + close + "' -}}{%- endif -%}{%- endif -%}";
    minja::chat_template tmpl(src, "", "");
    ChatRequest req;
    ChatMessage a;
    a.role = "assistant";
    ToolCall c;
    c.id        = "call_0";
    c.name      = "get_weather";
    c.arguments = R"({"city":"Kassel"})";
    a.tool_calls.push_back(c);
    req.messages.push_back(a);
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    const ChatDialect d = ChatDialect::Qwen;
    // `|items` on a string fails, so the probe finds the template wants an object, and the Qwen dialect
    // (which does not force one) still replays it as one
    CHECK(tmpl.original_caps().requires_object_arguments);
    CHECK(!d.replays_arguments_as_object());
    minja::chat_template_inputs in;
    in.messages = chat_messages_json(req, tmpl.original_caps().requires_object_arguments || d.replays_arguments_as_object(),
                                     d.names_tool_results(), d.replays_reasoning_as_thinking());
    in.add_generation_prompt = true;
    CHECK_EQ(tmpl.apply(in, opts),
             start + "assistant\n<tool_call>\n<function=get_weather>\n<parameter=city>\nKassel\n</parameter>\n"
             "</function>\n</tool_call>\n" + end + "\n" + start + "assistant\n" + open + "\n");
    // thinking off: the empty pair, which the Qwen dialect's think splitter reads as an empty block
    in.extra_context = nlohmann::ordered_json{{"enable_thinking", false}};
    CHECK(tmpl.apply(in, opts).find(start + "assistant\n" + open + close) != std::string::npos);
    CHECK(d.thinks_by_default());   // an unset request is the thinking branch, as this template defaults
}

// ---- GPT-OSS Harmony: the round trip through the artifact's own template ----
//
// kHarmonyTemplate below is the GGUF's `tokenizer.chat_template` metadata, byte for byte:
// 16,738 bytes, sha256 a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146,
// read from the metadata region of openai/gpt-oss-20b's MXFP4 GGUF as ggml-org publishes
// it (not from a blog). It is embedded the way tests/test_inkling.cpp embeds Inkling's,
// because the round trip's render cannot be tested otherwise: a unit case loads no model.
// The text is the artifact's own data, framing markers included; it is quoted, and the
// assertions below never restate it - they build their expected strings from
// src/core/markers.h, so this file adds no marker of its own.
constexpr const char* kHarmonyTemplate = R"HM({#-
  In addition to the normal inputs of `messages` and `tools`, this template also accepts the
  following kwargs:
  - "builtin_tools": A list, can contain "browser" and/or "python".
  - "model_identity": A string that optionally describes the model identity.
  - "reasoning_effort": A string that describes the reasoning effort, defaults to "medium".
 #}

{#- Tool Definition Rendering ============================================== #}
{%- macro render_typescript_type(param_spec, required_params, is_nullable=false) -%}
    {%- if param_spec.type == "array" -%}
        {%- if param_spec['items'] -%}
            {%- if param_spec['items']['type'] == "string" -%}
                {{- "string[]" }}
            {%- elif param_spec['items']['type'] == "number" -%}
                {{- "number[]" }}
            {%- elif param_spec['items']['type'] == "integer" -%}
                {{- "number[]" }}
            {%- elif param_spec['items']['type'] == "boolean" -%}
                {{- "boolean[]" }}
            {%- else -%}
                {%- set inner_type = render_typescript_type(param_spec['items'], required_params) -%}
                {%- if inner_type == "object | object" or inner_type|length > 50 -%}
                    {{- "any[]" }}
                {%- else -%}
                    {{- inner_type + "[]" }}
                {%- endif -%}
            {%- endif -%}
            {%- if param_spec.nullable -%}
                {{- " | null" }}
            {%- endif -%}
        {%- else -%}
            {{- "any[]" }}
            {%- if param_spec.nullable -%}
                {{- " | null" }}
            {%- endif -%}
        {%- endif -%}
    {%- elif param_spec.type is defined and param_spec.type is iterable and param_spec.type is not string and param_spec.type is not mapping and param_spec.type[0] is defined -%}
        {#- Handle array of types like ["object", "object"] from Union[dict, list] #}
        {%- if param_spec.type | length > 1 -%}
            {{- param_spec.type | join(" | ") }}
        {%- else -%}
            {{- param_spec.type[0] }}
        {%- endif -%}
    {%- elif param_spec.oneOf -%}
        {#- Handle oneOf schemas - check for complex unions and fallback to any #}
        {%- set has_object_variants = false -%}
        {%- for variant in param_spec.oneOf -%}
            {%- if variant.type == "object" -%}
                {%- set has_object_variants = true -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if has_object_variants and param_spec.oneOf|length > 1 -%}
            {{- "any" }}
        {%- else -%}
            {%- for variant in param_spec.oneOf -%}
                {{- render_typescript_type(variant, required_params) -}}
                {%- if variant.description %}
                    {{- "// " + variant.description }}
                {%- endif -%}
                {%- if variant.default is defined %}
                    {{ "// default: " + variant.default|tojson }}
                {%- endif -%}
                {%- if not loop.last %}
                    {{- " | " }}
                {% endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- elif param_spec.type == "string" -%}
        {%- if param_spec.enum -%}
            {{- '"' + param_spec.enum|join('" | "') + '"' -}}
        {%- else -%}
            {{- "string" }}
            {%- if param_spec.nullable %}
                {{- " | null" }}
            {%- endif -%}
        {%- endif -%}
    {%- elif param_spec.type == "number" -%}
        {{- "number" }}
    {%- elif param_spec.type == "integer" -%}
        {{- "number" }}
    {%- elif param_spec.type == "boolean" -%}
        {{- "boolean" }}

    {%- elif param_spec.type == "object" -%}
        {%- if param_spec.properties -%}
            {{- "{\n" }}
            {%- for prop_name, prop_spec in param_spec.properties.items() -%}
                {{- prop_name -}}
                {%- if prop_name not in (param_spec.required or []) -%}
                    {{- "?" }}
                {%- endif -%}
                {{- ": " }}
                {{ render_typescript_type(prop_spec, param_spec.required or []) }}
                {%- if not loop.last -%}
                    {{-", " }}
                {%- endif -%}
            {%- endfor -%}
            {{- "}" }}
        {%- else -%}
            {{- "object" }}
        {%- endif -%}
    {%- else -%}
        {{- "any" }}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_tool_namespace(namespace_name, tools) -%}
    {{- "## " + namespace_name + "\n\n" }}
    {{- "namespace " + namespace_name + " {\n\n" }}
    {%- for tool in tools %}
        {%- set tool = tool.function %}
        {{- "// " + tool.description + "\n" }}
        {{- "type "+ tool.name + " = " }}
        {%- if tool.parameters and tool.parameters.properties %}
            {{- "(_: {\n" }}
            {%- for param_name, param_spec in tool.parameters.properties.items() %}
                {%- if param_spec.description %}
                    {{- "// " + param_spec.description + "\n" }}
                {%- endif %}
                {{- param_name }}
                {%- if param_name not in (tool.parameters.required or []) -%}
                    {{- "?" }}
                {%- endif -%}
                {{- ": " }}
                {{- render_typescript_type(param_spec, tool.parameters.required or []) }}
                {%- if param_spec.default is defined -%}
                    {%- if param_spec.enum %}
                        {{- ", // default: " + param_spec.default }}
                    {%- elif param_spec.oneOf %}
                        {{- "// default: " + param_spec.default }}
                    {%- else %}
                        {{- ", // default: " + param_spec.default|tojson }}
                    {%- endif -%}
                {%- endif -%}
                {%- if not loop.last %}
                    {{- ",\n" }}
                {%- else %}
                    {{- ",\n" }}
                {%- endif -%}
            {%- endfor %}
            {{- "}) => any;\n\n" }}
        {%- else -%}
            {{- "() => any;\n\n" }}
        {%- endif -%}
    {%- endfor %}
    {{- "} // namespace " + namespace_name }}
{%- endmacro -%}

{%- macro render_builtin_tools(browser_tool, python_tool) -%}
    {%- if browser_tool %}
        {{- "## browser\n\n" }}
        {{- "// Tool for browsing.\n" }}
        {{- "// The `cursor` appears in brackets before each browsing display: `[{cursor}]`.\n" }}
        {{- "// Cite information from the tool using the following format:\n" }}
        {{- "// `【{cursor}†L{line_start}(-L{line_end})?】`, for example: `【6†L9-L11】` or `【8†L3】`.\n" }}
        {{- "// Do not quote more than 10 words directly from the tool output.\n" }}
        {{- "// sources=web (default: web)\n" }}
        {{- "namespace browser {\n\n" }}
        {{- "// Searches for information related to `query` and displays `topn` results.\n" }}
        {{- "type search = (_: {\n" }}
        {{- "query: string,\n" }}
        {{- "topn?: number, // default: 10\n" }}
        {{- "source?: string,\n" }}
        {{- "}) => any;\n\n" }}
        {{- "// Opens the link `id` from the page indicated by `cursor` starting at line number `loc`, showing `num_lines` lines.\n" }}
        {{- "// Valid link ids are displayed with the formatting: `【{id}†.*】`.\n" }}
        {{- "// If `cursor` is not provided, the most recent page is implied.\n" }}
        {{- "// If `id` is a string, it is treated as a fully qualified URL associated with `source`.\n" }}
        {{- "// If `loc` is not provided, the viewport will be positioned at the beginning of the document or centered on the most relevant passage, if available.\n" }}
        {{- "// Use this function without `id` to scroll to a new location of an opened page.\n" }}
        {{- "type open = (_: {\n" }}
        {{- "id?: number | string, // default: -1\n" }}
        {{- "cursor?: number, // default: -1\n" }}
        {{- "loc?: number, // default: -1\n" }}
        {{- "num_lines?: number, // default: -1\n" }}
        {{- "view_source?: boolean, // default: false\n" }}
        {{- "source?: string,\n" }}
        {{- "}) => any;\n\n" }}
        {{- "// Finds exact matches of `pattern` in the current page, or the page given by `cursor`.\n" }}
        {{- "type find = (_: {\n" }}
        {{- "pattern: string,\n" }}
        {{- "cursor?: number, // default: -1\n" }}
        {{- "}) => any;\n\n" }}
        {{- "} // namespace browser\n\n" }}
    {%- endif -%}

    {%- if python_tool %}
        {{- "## python\n\n" }}
        {{- "Use this tool to execute Python code in your chain of thought. The code will not be shown to the user. This tool should be used for internal reasoning, but not for code that is intended to be visible to the user (e.g. when creating plots, tables, or files).\n\n" }}
        {{- "When you send a message containing Python code to python, it will be executed in a stateful Jupyter notebook environment. python will respond with the output of the execution or time out after 120.0 seconds. The drive at '/mnt/data' can be used to save and persist user files. Internet access for this session is UNKNOWN. Depends on the cluster.\n\n" }}
    {%- endif -%}
{%- endmacro -%}

{#- System Message Construction ============================================ #}
{%- macro build_system_message() -%}
    {%- if model_identity is not defined %}
        {%- set model_identity = "You are ChatGPT, a large language model trained by OpenAI." %}
    {%- endif %}
    {{- model_identity + "\n" }}
    {{- "Knowledge cutoff: 2024-06\n" }}
    {{- "Current date: " + strftime_now("%Y-%m-%d") + "\n\n" }}
    {%- if reasoning_effort is not defined %}
        {%- set reasoning_effort = "medium" %}
    {%- endif %}
    {{- "Reasoning: " + reasoning_effort + "\n\n" }}
    {%- if builtin_tools %}
        {{- "# Tools\n\n" }}
        {%- set available_builtin_tools = namespace(browser=false, python=false) %}
        {%- for tool in builtin_tools %}
            {%- if tool == "browser" %}
                {%- set available_builtin_tools.browser = true %}
            {%- elif tool == "python" %}
                {%- set available_builtin_tools.python = true %}
            {%- endif %}
        {%- endfor %}
        {{- render_builtin_tools(available_builtin_tools.browser, available_builtin_tools.python) }}
    {%- endif -%}
    {{- "# Valid channels: analysis, commentary, final. Channel must be included for every message." }}
    {%- if tools -%}
        {{- "\nCalls to these tools must go to the commentary channel: 'functions'." }}
    {%- endif -%}
{%- endmacro -%}

{#- Main Template Logic ================================================= #}
{#- Set defaults #}

{#- Render system message #}
{{- "<|start|>system<|message|>" }}
{{- build_system_message() }}
{{- "<|end|>" }}

{#- Extract developer message #}
{%- if messages[0].role == "developer" or messages[0].role == "system" %}
    {%- set developer_message = messages[0].content %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set developer_message = "" %}
    {%- set loop_messages = messages %}
{%- endif %}

{#- Render developer message #}
{%- if developer_message or tools %}
    {{- "<|start|>developer<|message|>" }}
    {%- if developer_message %}
        {{- "# Instructions\n\n" }}
        {{- developer_message }}
        {{- "\n\n" }}
    {%- endif %}
    {%- if tools -%}
        {{- "# Tools\n\n" }}
        {{- render_tool_namespace("functions", tools) }}
    {%- endif -%}
    {{- "<|end|>" }}
{%- endif %}

{#- Render messages #}
{%- set last_tool_call = namespace(name=none) %}
{%- for message in loop_messages -%}
    {#- At this point only assistant/user/tool messages should remain #}
    {%- if message.role == 'assistant' -%}
        {#- Checks to ensure the messages are being passed in the format we expect #}
        {%- if "content" in message %}
            {%- if "<|channel|>analysis<|message|>" in message.content or "<|channel|>final<|message|>" in message.content %}
                {{- raise_exception("You have passed a message containing <|channel|> tags in the content field. Instead of doing this, you should pass analysis messages (the string between '<|message|>' and '<|end|>') in the 'thinking' field, and final messages (the string between '<|message|>' and '<|end|>') in the 'content' field.") }}
            {%- endif %}
        {%- endif %}
        {%- if "thinking" in message %}
            {%- if "<|channel|>analysis<|message|>" in message.thinking or "<|channel|>final<|message|>" in message.thinking %}
                {{- raise_exception("You have passed a message containing <|channel|> tags in the thinking field. Instead of doing this, you should pass analysis messages (the string between '<|message|>' and '<|end|>') in the 'thinking' field, and final messages (the string between '<|message|>' and '<|end|>') in the 'content' field.") }}
            {%- endif %}
        {%- endif %}
        {%- if "tool_calls" in message %}
            {#- We need very careful handling here - we want to drop the tool call analysis message if the model #}
            {#- has output a later <|final|> message, but otherwise we want to retain it. This is the only case #}
            {#- when we render CoT/analysis messages in inference. #}
            {%- set future_final_message = namespace(found=false) %}
            {%- for future_message in loop_messages[loop.index:] %}
                {%- if future_message.role == 'assistant' and "tool_calls" not in future_message %}
                    {%- set future_final_message.found = true %}
                {%- endif %}
            {%- endfor %}
            {#- We assume max 1 tool call per message, and so we infer the tool call name #}
            {#- in "tool" messages from the most recent assistant tool call name #}
            {%- set tool_call = message.tool_calls[0] %}
            {%- if tool_call.function %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {%- if message.content and message.thinking %}
                {{- raise_exception("Cannot pass both content and thinking in an assistant message with tool calls! Put the analysis message in one or the other, but not both.") }}
            {%- elif message.content and not future_final_message.found %}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.content + "<|end|>" }}
            {%- elif message.thinking and not future_final_message.found %}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>" }}
            {%- endif %}
            {{- "<|start|>assistant to=" }}
            {{- "functions." + tool_call.name + "<|channel|>commentary " }}
            {{- (tool_call.content_type if tool_call.content_type is defined else "json") + "<|message|>" }}
            {{- tool_call.arguments|tojson }}
            {{- "<|call|>" }}
            {%- set last_tool_call.name = tool_call.name %}
        {%- elif loop.last and not add_generation_prompt %}
            {#- Only render the CoT if the final turn is an assistant turn and add_generation_prompt is false #}
            {#- This is a situation that should only occur in training, never in inference. #}
            {%- if "thinking" in message %}
                {{- "<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>" }}
            {%- endif %}
            {#- <|return|> indicates the end of generation, but <|end|> does not #}
            {#- <|return|> should never be an input to the model, but we include it as the final token #}
            {#- when training, so the model learns to emit it. #}
            {{- "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|return|>" }}
        {%- else %}
            {#- CoT is dropped during all previous turns, so we never render it for inference #}
            {{- "<|start|>assistant<|channel|>final<|message|>" + message.content + "<|end|>" }}
            {%- set last_tool_call.name = none %}
        {%- endif %}
    {%- elif message.role == 'tool' -%}
        {%- if last_tool_call.name is none %}
            {{- raise_exception("Message has tool role, but there was no previous assistant message with a tool call!") }}
        {%- endif %}
        {{- "<|start|>functions." + last_tool_call.name }}
        {{- " to=assistant<|channel|>commentary<|message|>" + message.content|tojson + "<|end|>" }}
    {%- elif message.role == 'user' -%}
        {{- "<|start|>user<|message|>" + message.content + "<|end|>" }}
    {%- endif -%}
{%- endfor -%}

{#- Generation prompt #}
{%- if add_generation_prompt -%}
<|start|>assistant
{%- endif -%})HM";

namespace {

// The vocabulary's call and return tokens. arcint parses neither (a call block ends on the
// closer, the turn on end-of-generation), so they have no entry in the marker table; built
// from parts here, as that file's rule asks.
std::string hcall()   { return std::string("<") + "|cal" + "l|>"; }
std::string hreturn() { return std::string("<") + "|ret" + "urn|>"; }

const minja::chat_template& harmony_tmpl() {
    static const minja::chat_template tmpl(kHarmonyTemplate, "", "");
    return tmpl;
}

// The three blocks a replayed call turn is, as strings of the marker table plus the role,
// channel and recipient words the artifact's template writes around them.
std::string hm_analysis(std::string_view body) {
    return std::string(markers::kHarmonyStart) + "assistant" + std::string(markers::kHarmonyChannel) +
           std::string(markers::kHarmonyChannelAnalysis) + std::string(markers::kHarmonyMessage) +
           std::string(body) + std::string(markers::kHarmonyEnd);
}
std::string hm_call(std::string_view args) {
    return std::string(markers::kHarmonyStart) + "assistant " + std::string(markers::kHarmonyFunctions) +
           "get_weather" + std::string(markers::kHarmonyChannel) + "commentary json" +
           std::string(markers::kHarmonyMessage) + std::string(args) + hcall();
}
std::string hm_tool(std::string_view body) {
    return std::string(markers::kHarmonyStart) + "functions.get_weather to=assistant" +
           std::string(markers::kHarmonyChannel) + "commentary" + std::string(markers::kHarmonyMessage) +
           std::string(body) + std::string(markers::kHarmonyEnd);
}
std::string hm_final(std::string_view body) {
    return std::string(markers::kHarmonyStart) + "assistant" + std::string(markers::kHarmonyChannel) +
           std::string(markers::kHarmonyChannelFinal) + std::string(markers::kHarmonyMessage) + std::string(body);
}

// A call turn as the API replays it: the question, one assistant turn that thought, said
// something and called, and that call's result. `with_reasoning`/`with_content` build the
// two arms the dialect's rule turns on.
ChatRequest harmony_call_turn(bool with_reasoning = true, bool with_content = true) {
    ChatRequest req;
    req.model = "gpt-oss-20b";
    ChatMessage u;
    u.role    = "user";
    u.content = "Weather in Berlin?";
    req.messages.push_back(u);
    ChatMessage a;
    a.role = "assistant";
    if (with_content) a.content = "Let me check.";
    if (with_reasoning) a.reasoning = "The user wants Berlin. Call get_weather.";
    a.tool_calls = {{"call_1", "get_weather", R"({"city":"Berlin"})"}};
    req.messages.push_back(a);
    ChatMessage t;
    t.role         = "tool";
    t.content      = "7C and sunny";
    t.tool_call_id = "call_1";
    req.messages.push_back(t);
    req.tools.push_back({"get_weather", "Current weather in a city",
                         nlohmann::json::parse(
                             R"({"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]})")});
    return req;
}

// The llama backend's render_chat for this dialect (exec/backend_llama.cpp): the dialect
// from the template, the message JSON with the dialect's three answers, the tools, the
// context, minja with polyfills off. `messages_override` is the arm that hands the template
// a JSON no dialect produces.
// `propagate_errors` is for the cells whose assertion is the template's own refusal: the
// render is then left to throw, as it does in the backend. The others report a refusal as a
// failed check, so a regression in the turn shape shows up as one case and not as an abort.
std::string render_harmony(const ChatRequest& req, bool thinking_field, bool add_generation_prompt = true,
                           const nlohmann::json& messages_override = nlohmann::json(),
                           bool propagate_errors = false) {
    std::string            err;
    const nlohmann::json   ctx = template_context(req, err, kHarmonyTemplate);
    CHECK(err.empty());
    const ChatDialect      d = dialect_from_template(kHarmonyTemplate, ChatDialect(ChatDialect::Neutral));
    const bool             object_arguments =
        harmony_tmpl().original_caps().requires_object_arguments || d.replays_arguments_as_object();
    minja::chat_template_inputs in;
    in.messages = messages_override.is_null()
                      ? nlohmann::ordered_json(chat_messages_json(req, object_arguments, d.names_tool_results(), thinking_field))
                      : nlohmann::ordered_json(messages_override);
    in.add_generation_prompt = add_generation_prompt;
    const nlohmann::json tools = chat_tools_json(req);
    if (!tools.is_null()) in.tools = nlohmann::ordered_json(tools);
    if (!ctx.empty()) in.extra_context = nlohmann::ordered_json(ctx);
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    // The template raises on a turn shape it refuses (both cells below). Reported, not
    // propagated: a helper that let it out would end the run instead of failing a case.
    try {
        return harmony_tmpl().apply(in, opts);
    } catch (const std::exception& e) {
        if (propagate_errors) throw;
        t::fail(__FILE__, __LINE__, std::string("the Harmony template rejected the render: ") + e.what());
        return std::string();
    }
}
}  // namespace

// The artifact the dialect was named for: the probe reads it as Harmony, its own capability
// probe wants the call's arguments as an object, and the round trip renders the call, its
// result and the turn's thinking. The tool result goes to the commentary channel with the
// name inferred from the call before it - not the final channel, and not from a `name`
// field. The format document says the last one in prose; these bytes say otherwise, so
// the assertions here are the measurement.
TEST(harmony_round_trip_renders_the_call_its_result_and_the_thinking) {
    CHECK(dialect_from_template(kHarmonyTemplate, ChatDialect(ChatDialect::Neutral)) == ChatDialect::Harmony);
    // Measured on the artifact's bytes: the template's `arguments|tojson` renders an object,
    // and a string arrives double-escaped, so the probe demands the object. The Harmony
    // dialect adds no answer of its own here (its replays_arguments_as_object is false):
    // the template decides, as it does for every other dialect at this call site.
    CHECK(harmony_tmpl().original_caps().requires_object_arguments);
    CHECK(harmony_tmpl().original_caps().supports_tool_calls);
    CHECK(harmony_tmpl().original_caps().supports_tool_responses);
    CHECK(!harmony_tmpl().original_caps().supports_parallel_tool_calls);
    CHECK(!ChatDialect(ChatDialect::Harmony).replays_arguments_as_object());
    CHECK(!ChatDialect(ChatDialect::Harmony).names_tool_results());

    const std::string got = render_harmony(harmony_call_turn(), /*thinking_field=*/true);
    CHECK(!got.empty());   // a refused render reports that before it reports the blocks
    const size_t      an  = got.find(hm_analysis("The user wants Berlin. Call get_weather."));
    const size_t      cl  = got.find(hm_call(R"({"city": "Berlin"})"));
    const size_t      tr  = got.find(hm_tool("\"7C and sunny\""));
    CHECK(an != std::string::npos);
    CHECK(cl != std::string::npos);
    CHECK(tr != std::string::npos);
    CHECK(an < cl && cl < tr);   // thought, then called, then got the result back
    // the erased content of the call turn never reaches the prompt
    CHECK(got.find("Let me check.") == std::string::npos);
    // the generation prompt is the bare header, and the training-only return token is not
    // in an inference render; the reply type rides the channel without its marker
    const std::string tail = std::string(markers::kHarmonyStart) + "assistant";
    CHECK_EQ(got.size() >= tail.size() ? got.substr(got.size() - tail.size()) : got, tail);
    CHECK(got.find(hreturn()) == std::string::npos);
    CHECK(got.find(std::string(markers::kHarmonyConstrain)) == std::string::npos);
    // a tool body is JSON-encoded into the block, whatever its text: the template's own
    // `content|tojson`, so a JSON result reaches the model as one quoted string
    ChatRequest js = harmony_call_turn();
    js.messages[2].content = R"({"temp_c":7})";
    CHECK(render_harmony(js, true).find(hm_tool(nlohmann::json(js.messages[2].content).dump())) != std::string::npos);
}

// The message JSON the quirk produces: on a call turn the reasoning is copied to the key
// the template reads and `content` is gone; the OpenAI key stays, because upstream copies
// rather than moves. A call turn with no reasoning keeps its content (the template renders
// it as the analysis block, as upstream's condition leaves it), and an answer turn keeps
// both. No other dialect gets the key at all.
TEST(harmony_message_json_carries_thinking_and_drops_content_on_a_call_turn) {
    const nlohmann::json msgs = chat_messages_json(harmony_call_turn(), /*object_arguments=*/true,
                                                  /*name_tool_results=*/false, /*thinking_field=*/true);
    CHECK_EQ(msgs[1].value("thinking", std::string()), std::string("The user wants Berlin. Call get_weather."));
    CHECK(!msgs[1].contains("content"));
    CHECK(msgs[1].contains("reasoning_content"));
    CHECK(msgs[1].contains("tool_calls"));
    CHECK(!msgs[2].contains("name"));   // the result's function comes from the call, not from us
    CHECK(msgs[2].contains("tool_call_id"));

    const nlohmann::json no_thought = chat_messages_json(harmony_call_turn(false, true), true, false, true);
    CHECK(!no_thought[1].contains("thinking"));
    CHECK_EQ(no_thought[1].value("content", std::string()), std::string("Let me check."));

    ChatRequest answered;
    answered.model = "gpt-oss-20b";
    ChatMessage a;
    a.role      = "assistant";
    a.content   = "It is 7C and sunny.";
    a.reasoning = "Answer with the result.";
    answered.messages.push_back(a);
    const nlohmann::json one = chat_messages_json(answered, true, false, true);
    CHECK_EQ(one[0].value("thinking", std::string()), std::string("Answer with the result."));
    CHECK_EQ(one[0].value("content", std::string()), std::string("It is 7C and sunny."));

    CHECK(ChatDialect(ChatDialect::Harmony).replays_reasoning_as_thinking());
    for (const ChatDialect d : {ChatDialect::Qwen, ChatDialect::Extended, ChatDialect::Gemma4, ChatDialect::Inkling,
                                ChatDialect::Neutral}) {
        CHECK(!d.replays_reasoning_as_thinking());
        const nlohmann::json m = chat_messages_json(harmony_call_turn(), true, d.names_tool_results(),
                                                   d.replays_reasoning_as_thinking());
        CHECK(!m[1].contains("thinking"));
        CHECK(m[1].contains("content"));
    }
}

// Both halves of the quirk are the template's own demand. A thinking copy without the
// content erasure does not merely look wrong, it fails the render: the artifact raises.
// And without the copy the reasoning never reaches the model at all - the key it reads is
// `thinking`, not `reasoning_content` - while the turn's visible text is replayed in its
// place as the analysis. That is the render before this change, kept as the negative arm.
TEST(harmony_thinking_and_content_together_fail_the_render) {
    const ChatRequest   req = harmony_call_turn();
    nlohmann::json      both = chat_messages_json(req, true, false, true);
    both[1]["content"] = "Let me check.";
    bool threw = false;
    try {
        (void)render_harmony(req, true, true, both, /*propagate_errors=*/true);
    } catch (const std::exception& e) {
        threw = true;
        CHECK(std::string(e.what()).find("Cannot pass both content and thinking") != std::string::npos);
    }
    CHECK(threw);

    const std::string before = render_harmony(req, /*thinking_field=*/false);
    CHECK(before.find(hm_analysis("Let me check.")) != std::string::npos);
    CHECK(before.find("The user wants Berlin") == std::string::npos);
    CHECK(before.find(hm_call(R"({"city": "Berlin"})")) != std::string::npos);
}

// A call the model has already answered: the template keeps the call and its result and
// drops the analysis (its own branch, "CoT is dropped during all previous turns"), so
// setting `thinking` on a replayed turn leaks nothing into an older part of the prompt.
TEST(harmony_replay_drops_the_analysis_once_the_call_is_answered) {
    ChatRequest   req = harmony_call_turn();
    ChatMessage   f;
    f.role      = "assistant";
    f.content   = "It is 7C and sunny in Berlin.";
    f.reasoning = "Report the temperature.";
    req.messages.push_back(f);
    const std::string got = render_harmony(req, true);
    CHECK(got.find(hm_call(R"({"city": "Berlin"})")) != std::string::npos);
    CHECK(got.find(hm_tool("\"7C and sunny\"")) != std::string::npos);
    CHECK(got.find(hm_final("It is 7C and sunny in Berlin.") + std::string(markers::kHarmonyEnd)) != std::string::npos);
    CHECK(got.find("The user wants Berlin") == std::string::npos);
    CHECK(got.find("Report the temperature") == std::string::npos);
}

// The turn the template renders without a generation prompt (a continuation, and the
// training shape): the thinking first, then the answer, closed by the return token. Not a
// serving path here, pinned because the turn's end-of-generation question turns on these
// same two tokens: one closes a replayed turn, the other never appears in a prompt the
// engine sends.
TEST(harmony_replay_of_a_final_turn_without_a_generation_prompt) {
    ChatRequest req;
    req.model = "gpt-oss-20b";
    ChatMessage a;
    a.role      = "assistant";
    a.content   = "It is 7C and sunny.";
    a.reasoning = "Answer with the result.";
    req.messages.push_back(a);
    const std::string got = render_harmony(req, true, /*add_generation_prompt=*/false);
    CHECK(got.find(hm_analysis("Answer with the result.")) != std::string::npos);
    CHECK(got.find(hm_final("It is 7C and sunny.") + hreturn()) != std::string::npos);
}

// A tool result whose id matches no earlier call: the template refuses it rather than
// guessing whose it is, which is why the result's name is not ours to invent for this
// dialect (ChatDialect::names_tool_results, and the same answer for a client that sends a
// name: the template never reads one).
TEST(harmony_template_refuses_an_unmatched_tool_result) {
    ChatRequest req;
    req.model = "gpt-oss-20b";
    ChatMessage u;
    u.role    = "user";
    u.content = "Run it.";
    req.messages.push_back(u);
    ChatMessage t;
    t.role         = "tool";
    t.content      = "done";
    t.tool_call_id = "call_9";
    t.name         = "read";
    req.messages.push_back(t);
    bool threw = false;
    try {
        (void)render_harmony(req, true, true, nlohmann::json(), /*propagate_errors=*/true);
    } catch (const std::exception& e) {
        threw = true;
        CHECK(std::string(e.what()).find("no previous assistant message with a tool call") != std::string::npos);
    }
    CHECK(threw);
}

// ---- Dory 2.0-4B: the artifact's own template, the medium_effort map and the bracketed call ----
//
// The template is the GGUF's `tokenizer.chat_template` metadata, extracted
// unchanged into third_party/model-templates/dory2-4b/chat_template.jinja
// (10,152 bytes, sha256 82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc;
// third_party/ is vendored as shipped, outside test_markers.cpp's scan). The
// expected strings below are Python Jinja2 3.1.6's renders of that file, set up
// as transformers' apply_chat_template sets it up (trim_blocks, lstrip_blocks,
// loopcontrols, tojson with ensure_ascii=False), on the messages
// chat_messages_json and chat_tools_json build here.
#include <core/reasoning.h>
#include <core/toolcall.h>

#include <core/reasoning.h>
#include <core/toolcall.h>

namespace {

std::string dory2_template() {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/third_party/model-templates/dory2-4b/chat_template.jinja");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// The llama backend's render_chat for Dory 2.0 (exec/backend_llama.cpp): the
// dialect from the template, the arguments as an object (the dialect's rule and
// the template's probe), the context, minja with polyfills off.
std::string render_dory2(const ChatRequest& req, bool add_generation_prompt = true) {
    const std::string    src = dory2_template();
    CHECK(!src.empty());
    std::string          err;
    const nlohmann::json ctx = template_context(req, err, src);
    CHECK(err.empty());
    minja::chat_template tmpl(src, "", "");
    const ChatDialect    d = dialect_from_template(src, ChatDialect(ChatDialect::Neutral));
    CHECK(d == ChatDialect::Dory2);
    const bool object_arguments = tmpl.original_caps().requires_object_arguments || d.replays_arguments_as_object();
    minja::chat_template_inputs in;
    in.messages = nlohmann::ordered_json(
        chat_messages_json(req, object_arguments, d.names_tool_results(), d.replays_reasoning_as_thinking()));
    in.add_generation_prompt = add_generation_prompt;
    const nlohmann::ordered_json tools = chat_tools_json(req);
    if (!tools.is_null()) in.tools = tools;
    if (!ctx.empty()) in.extra_context = nlohmann::ordered_json(ctx);
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    try {
        return tmpl.apply(in, opts);
    } catch (const std::exception& e) {
        t::fail(__FILE__, __LINE__, std::string("the Dory2 template rejected the render: ") + e.what());
        return std::string();
    }
}

// Expected text for the Dory 2.0 renders, with its markers built from the table
// (core/markers.h): the ChatML turn framing, the think pair and the tool
// response pair. `@S@` turn start, `@E@` turn end, `@T@` think open,
// `@/T@` think close, `@RO@` / `@RC@` tool response open/close.
std::string dory_expand(std::string s) {
    const std::pair<const char*, std::string_view> subs[] = {
        {"@S@", markers::kTurnStart}, {"@E@", markers::kTurnEnd},
        {"@T@", markers::kThinkOpen}, {"@/T@", markers::kThinkClose},
        {"@RO@", markers::kDory2ToolResponseOpen}, {"@RC@", markers::kDory2ToolResponseClose}};
    for (const auto& [from, to] : subs) {
        const std::string f(from);
        for (size_t at = s.find(f); at != std::string::npos; at = s.find(f, at + to.size()))
            s.replace(at, f.size(), to);
    }
    return s;
}
ChatMessage cmsg(const char* role, const char* content) {
    ChatMessage m;
    m.role    = role;
    m.content = content;
    return m;
}

}  // namespace

TEST(dory2_template_probe_reads_the_artifact_and_its_dialect) {
    const std::string src = dory2_template();
    CHECK_EQ(src.size(), size_t(10152));
    CHECK(is_dory2_template(src));
    CHECK(dialect_from_template(src, ChatDialect(ChatDialect::Neutral)) == ChatDialect::Dory2);
    CHECK(dialect_from_template(src, ChatDialect(ChatDialect::Qwen)) == ChatDialect::Dory2);
    CHECK(ChatDialect(ChatDialect::Dory2).dory2());
    CHECK(ChatDialect(ChatDialect::Dory2).thinks_by_default());            // the template defaults enable_thinking True
    CHECK(ChatDialect(ChatDialect::Dory2).replays_arguments_as_object());  // `arguments|items` iterates a mapping
    CHECK(!ChatDialect(ChatDialect::Dory2).names_tool_results());          // the template reads no name for a result
    CHECK(!ChatDialect(ChatDialect::Dory2).replays_reasoning_as_thinking());
    // the template's own capability probe agrees on the arguments object
    minja::chat_template tmpl(src, "", "");
    CHECK(tmpl.original_caps().requires_object_arguments);
    // a plain template is still not Dory 2.0 (red: a guess would name the dialect)
    CHECK(!is_dory2_template("a template with no switches"));
}

TEST(dory2_template_system_user_and_thinking_prompt) {
    // no system message: the template still writes the empty system turn (it sets
    // system_message to "" and tests `is defined`), then the user turn, then the
    // generation prompt opens the think block with its layout.
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "Hi"));
        CHECK_EQ(render_dory2(req),
                 dory_expand("@S@system\n@E@\n@S@user\nHi@E@\n@S@assistant\n@T@\n"));
    }
    // system message fills the same turn
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("system", "SYS"));
        req.messages.push_back(cmsg("user", "HI"));
        CHECK_EQ(render_dory2(req),
                 dory_expand("@S@system\nSYS@E@\n@S@user\nHI@E@\n@S@assistant\n@T@\n"));
    }
}

TEST(dory2_template_thinking_off_closes_the_bare_pair_without_layout) {
    ChatRequest req;
    req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
    req.messages.push_back(cmsg("user", "HI"));
    req.chat_template_kwargs["enable_thinking"] = false;
    // the template's off prompt is the bare pair with no trailing newline, so the
    // lead rule (core/reasoning.cpp) sees a closed block at the prompt's end.
    CHECK_EQ(render_dory2(req),
             dory_expand("@S@system\n@E@\n@S@user\nHI@E@\n@S@assistant\n@T@@/T@"));
}

TEST(dory2_template_truncates_history_thinking_and_preserve_thinking_keeps_it) {
    ChatRequest req;
    req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
    req.messages.push_back(cmsg("user", "q1"));
    ChatMessage a;
    a.role      = "assistant";
    a.content   = "ANS";
    a.reasoning = "TH";
    req.messages.push_back(a);
    req.messages.push_back(cmsg("user", "q2"));
    // the template's default truncate_history_thinking=True: the earlier turn keeps
    // only the answer after the think closer
    CHECK_EQ(render_dory2(req),
             dory_expand("@S@system\n@E@\n@S@user\nq1@E@\n@S@assistant\n@T@@/T@ANS@E@\n"
                         "@S@user\nq2@E@\n@S@assistant\n@T@\n"));
    // the template's own kwarg keeps it, with no layout between the closer and the answer
    {
        ChatRequest keep = req;
        keep.chat_template_kwargs["truncate_history_thinking"] = false;
        CHECK_EQ(render_dory2(keep),
                 dory_expand("@S@system\n@E@\n@S@user\nq1@E@\n@S@assistant\n@T@\nTH@/T@ANS@E@\n"
                             "@S@user\nq2@E@\n@S@assistant\n@T@\n"));
    }
    // arcint's fleet switch preserve_thinking=true translates to truncate_history_thinking=false
    {
        ChatRequest keep = req;
        keep.has_preserve_thinking = true;
        keep.preserve_thinking     = true;
        CHECK_EQ(render_dory2(keep),
                 dory_expand("@S@system\n@E@\n@S@user\nq1@E@\n@S@assistant\n@T@\nTH@/T@ANS@E@\n"
                             "@S@user\nq2@E@\n@S@assistant\n@T@\n"));
    }
    // an explicit truncate_history_thinking=false wins over preserve_thinking=false
    {
        ChatRequest keep = req;
        keep.has_preserve_thinking                 = true;
        keep.preserve_thinking                     = false;
        keep.chat_template_kwargs["truncate_history_thinking"] = false;
        CHECK(render_dory2(keep).find(dory_expand("@T@\nTH@/T@ANS")) != std::string::npos);
    }
}

TEST(dory2_template_medium_effort_maps_from_reasoning_effort_and_kwarg) {
    // reasoning_effort medium: thinking on + medium_effort=true; only the LAST user
    // message carries the template's efficient suffix (loop.index0 == last_user_idx)
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "first"));
        req.messages.push_back(cmsg("assistant", "ok"));
        req.messages.push_back(cmsg("user", "last"));
        req.reasoning_effort                 = "medium";
        req.has_enable_thinking              = true;
        req.enable_thinking                  = true;
        CHECK_EQ(render_dory2(req),
                 dory_expand("@S@system\n@E@\n@S@user\nfirst@E@\n@S@assistant\n@T@@/T@ok@E@\n"
                             "@S@user\nlast\n\n{reasoning effort: efficient}@E@\n@S@assistant\n@T@\n"));
    }
    // the direct kwarg does the same (template's own variable)
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "last"));
        req.chat_template_kwargs["medium_effort"] = true;
        CHECK(render_dory2(req).find(dory_expand("@S@user\nlast\n\n{reasoning effort: efficient}@E@\n")) !=
              std::string::npos);
    }
    // high/xhigh: thinking on, NO efficient suffix
    for (const char* lvl : {"high", "xhigh"}) {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "last"));
        req.reasoning_effort = lvl;
        req.has_enable_thinking = true;
        req.enable_thinking     = true;
        const std::string got = render_dory2(req);
        CHECK(got.find("{reasoning effort: efficient}") == std::string::npos);
        CHECK(got.find(dory_expand("@S@assistant\n@T@\n")) != std::string::npos);
    }
    // minimal/low: the template's shorter mode (medium_effort=true), thinking on
    for (const char* lvl : {"minimal", "low"}) {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "last"));
        req.reasoning_effort = lvl;
        req.has_enable_thinking = true;
        req.enable_thinking     = true;
        CHECK(render_dory2(req).find("{reasoning effort: efficient}") != std::string::npos);
    }
    // off/none: thinking off, no suffix
    for (const char* lvl : {"none", "off"}) {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "last"));
        req.reasoning_effort = lvl;
        req.has_enable_thinking = true;
        req.enable_thinking     = false;
        const std::string got = render_dory2(req);
        CHECK(got.find("{reasoning effort: efficient}") == std::string::npos);
        CHECK(got.find(dory_expand("@S@assistant\n@T@@/T@")) != std::string::npos);
    }
    // an explicit kwarg wins over the map: medium_effort=false beside reasoning_effort=medium
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "last"));
        req.reasoning_effort                 = "medium";
        req.has_enable_thinking              = true;
        req.enable_thinking                  = true;
        req.chat_template_kwargs["medium_effort"] = false;
        CHECK(render_dory2(req).find("{reasoning effort: efficient}") == std::string::npos);
    }
    // and medium_effort=true beside reasoning_effort=high
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "last"));
        req.reasoning_effort                 = "high";
        req.has_enable_thinking              = true;
        req.enable_thinking                  = true;
        req.chat_template_kwargs["medium_effort"] = true;
        CHECK(render_dory2(req).find("{reasoning effort: efficient}") != std::string::npos);
    }
    // a Qwen template is untouched: no medium_effort kwarg ever reaches its context
    {
        ChatRequest req;
        req.model            = "qwen3.8-27b";
        req.reasoning_effort = "medium";
        std::string err;
        const nlohmann::json ctx = template_context(req, err, kQwen38Fragment);
        CHECK(err.empty());
        CHECK(!ctx.contains("medium_effort"));
        CHECK_EQ(ctx.value("reasoning_effort", std::string()), std::string("medium"));
    }
}

TEST(dory2_template_tool_call_replay_and_tool_results) {
    // one call: reasoning + preamble in a think block, the content concatenated (the
    // template emits no newline between the closer and content), the XML call block
    // from an OBJECT's items, then a tool result in one user turn
    ChatMessage t = cmsg("tool", "7C sunny");
    t.tool_call_id = "call_0";
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "Weather?"));
        ChatMessage a;
        a.role      = "assistant";
        a.content   = "Let me check.";
        a.reasoning = "The user wants weather.";
        a.tool_calls = {{"call_0", "get_weather", R"({"city":"Kassel"})"}};
        req.messages.push_back(a);
        req.messages.push_back(t);
        const std::string want = dory_expand(
            "@S@system\n@E@\n@S@user\nWeather?@E@\n"
            "@S@assistant\n@T@\nThe user wants weather.@/T@Let me check.\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nKassel\n</parameter>\n</function>\n</tool_call>\n"
            "@E@\n@S@user\n@RO@\n7C sunny\n@RC@\n@E@\n@S@assistant\n@T@\n");
        CHECK_EQ(render_dory2(req), want);
    }
    // multiple calls in one turn, a number and an empty object, and two results grouped
    // in ONE user turn with consecutive tool-response blocks
    {
        ChatRequest req;
        req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
        req.messages.push_back(cmsg("user", "Two calls"));
        ChatMessage a;
        a.role       = "assistant";
        a.tool_calls = {{"call_0", "get_weather", R"({"city":"A","days":3})"},
                        {"call_1", "ping", "{}"}};
        req.messages.push_back(a);
        ChatMessage r1 = cmsg("tool", "one");
        r1.tool_call_id = "call_0";
        ChatMessage r2 = cmsg("tool", "two");
        r2.tool_call_id = "call_1";
        req.messages.push_back(r1);
        req.messages.push_back(r2);
        const std::string want = dory_expand(
            "@S@system\n@E@\n@S@user\nTwo calls@E@\n"
            "@S@assistant\n@T@@/T@\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nA\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
            "</function>\n</tool_call>\n"
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n"
            "@E@\n@S@user\n@RO@\none\n@RC@\n@RO@\ntwo\n@RC@\n@E@\n@S@assistant\n@T@\n");
        CHECK_EQ(render_dory2(req), want);
    }
}

TEST(dory2_template_renders_the_tools_block_and_the_xml_instruction) {
    ChatRequest req;
    req.model = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
    req.messages.push_back(cmsg("system", "SYS"));
    req.messages.push_back(cmsg("user", "Hi"));
    ToolSpec t;
    t.name        = "get_weather";
    t.description = "Current weather in a city";
    t.parameters  = nlohmann::json::parse(
        R"({"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]})");
    req.tools.push_back(t);
    const std::string got = render_dory2(req);
    // the tools block hangs off the system turn, with the XML call instruction the
    // template teaches (its example uses the `<tool_call>`/`<function=` tags)
    const std::string head = dory_expand(
        "@S@system\nSYS\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        "<function>\n<name>get_weather</name>\n<description>Current weather in a city</description>\n"
        "<parameters>\n<parameter>\n<name>city</name>\n<type>string</type>\n<description>City name</description>\n"
        "</parameter>\n<required>[\"city\"]</required>\n</parameters>\n</function>\n</tools>\n\n");
    CHECK(got.rfind(head, 0) == 0);
    CHECK(got.find("<tool_call>\n<function=example_function_name>\n") != std::string::npos);
    CHECK(got.find(std::string(markers::kDory2ToolResponseOpen)) == std::string::npos);
    CHECK(got.find(std::string(markers::kDory2ToolResponseClose)) == std::string::npos);
    const std::string tail = dory_expand("@S@user\nHi@E@\n@S@assistant\n@T@\n");
    CHECK(got.size() > tail.size() && got.substr(got.size() - tail.size()) == tail);
}
