#include "api/handlers.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/toolcall.h"
#include "exec/backend.h"
#include "exec/chat_json.h"
#include "harness.h"

#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// minja declares `using json = nlohmann::ordered_json` at global scope, which
// clashes with `using nlohmann::json`; this file keeps to ordered_json, as
// test_inkling.cpp does.
#include <minja/chat-template.hpp>

using namespace lgc;

namespace {

// The artifact's own template: the chat_template of unsloth/Qwen4-35B-A3B-GGUF
// (revision 85a51187, UD-Q4_K_M), Apache-2.0, extracted from the GGUF unchanged
// into third_party/model-templates/qwen4-35b-a3b/chat_template.jinja
// (third_party: vendored as shipped, outside test_markers.cpp's scan). The expected strings
// below are Python Jinja2 3.1.6's renders of that file, set up as transformers'
// apply_chat_template sets it up (ImmutableSandboxedEnvironment, trim_blocks,
// lstrip_blocks, loopcontrols, the generation tag, tojson with
// ensure_ascii=False), on the same messages and tools chat_messages_json and
// chat_tools_json build here (tools with sorted keys: nlohmann::json).
std::string qwen4_template() {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/third_party/model-templates/qwen4-35b-a3b/chat_template.jinja");
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// The llama backend's render_chat (exec/backend_llama.cpp): the dialect from the
// template, object arguments when the template's caps or the dialect ask for them,
// the template context, minja with polyfills off.
std::string render(const ChatRequest& req, const std::string& src = qwen4_template()) {
    CHECK(!src.empty());
    std::string          err;
    const nlohmann::json ctx = template_context(req, err, src);
    CHECK(err.empty());
    minja::chat_template tmpl(src, "", "");
    const ChatDialect    d = dialect_from_template(src, ChatDialect(ChatDialect::Qwen));
    const bool object_arguments = tmpl.original_caps().requires_object_arguments || d.replays_arguments_as_object();
    minja::chat_template_inputs in;
    in.messages              = chat_messages_json(req, object_arguments, d.names_tool_results(),
                                                 d.replays_reasoning_as_thinking());
    in.add_generation_prompt = true;
    const nlohmann::ordered_json tools = chat_tools_json(req);
    if (!tools.is_null()) in.tools = tools;
    if (!ctx.empty()) in.extra_context = nlohmann::ordered_json(ctx);
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    try {
        return tmpl.apply(in, opts);
    } catch (const std::exception& e) {
        return std::string("THROW: ") + e.what();
    }
}

std::string render_inline(const std::string& src) {
    try {
        auto root = minja::Parser::parse(src, {});
        auto ctx  = minja::Context::make(minja::Value::object());
        return root->render(ctx);
    } catch (const std::exception& e) {
        return std::string("THROW: ") + e.what();
    }
}

// The expected texts spell the chat markers as @S@ / @E@ (turn start / end) and
// @T@ / @/T@ (think pair): markers are built from parts (core/markers.h,
// test_markers.cpp's rule).
std::string expand(std::string s) {
    const std::pair<const char*, std::string_view> subs[] = {
        {"@S@", markers::kTurnStart}, {"@E@", markers::kTurnEnd},
        {"@/T@", markers::kThinkClose}, {"@T@", markers::kThinkOpen}};
    for (const auto& [from, to] : subs) {
        const std::string f(from);
        for (size_t at = s.find(f); at != std::string::npos; at = s.find(f, at + to.size()))
            s.replace(at, f.size(), to);
    }
    return s;
}

}  // namespace

// The census window's 400 (Qwen4-35B-A3B, 1.8.4): every chat request threw
// `Value is not callable: null` at `order.pending | sort(attribute='position')`.
// Mutation: drop minja's `sort` builtin and all three renders throw that.
TEST(qwen4_template_plain_user_message) {
    ChatRequest req;
    req.model = "qwen4-35b-a3b";
    req.messages.push_back({"user", "What is the capital of France?", {}, {}, {}, {}, {}});
    CHECK_EQ(render(req),
             expand("@S@system\nReasoning effort is set to high.@E@\n"
                         "@S@user\nWhat is the capital of France?@E@\n"
                         "@S@assistant\n@T@"));
}

TEST(qwen4_template_multi_turn_with_reasoning) {
    ChatRequest req;
    req.model = "qwen4-35b-a3b";
    req.messages.push_back({"system", "You are concise.", {}, {}, {}, {}, {}});
    req.messages.push_back({"user", "What is the capital of France?", {}, {}, {}, {}, {}});
    ChatMessage assistant;
    assistant.role      = "assistant";
    assistant.content   = "Paris.";
    assistant.reasoning = "The user asks for France's capital.";
    req.messages.push_back(assistant);
    req.messages.push_back({"user", "And of Germany?", {}, {}, {}, {}, {}});
    CHECK_EQ(render(req),
             expand("@S@system\nReasoning effort is set to high.@E@\n"
                         "@S@system\nYou are concise.@E@\n"
                         "@S@user\nWhat is the capital of France?@E@\n"
                         "@S@assistant\n@T@The user asks for France's capital.@/T@Paris.@E@\n"
                         "@S@user\nAnd of Germany?@E@\n"
                         "@S@assistant\n@T@"));
}

// Two calls answered out of order: the template sorts the run by the calls'
// positions (the sort this case exists for), so call_1's result comes first.
TEST(qwen4_template_tool_calls_and_results_reordered) {
    ChatRequest req;
    req.model = "qwen4-35b-a3b";
    req.messages.push_back({"user", "Weather in Berlin and Paris?", {}, {}, {}, {}, {}});
    ChatMessage assistant;
    assistant.role       = "assistant";
    assistant.reasoning  = "Two cities, two calls.";
    assistant.tool_calls = {{"call_1", "get_weather", R"({"city":"Berlin"})"},
                            {"call_2", "get_weather", R"({"city":"Paris"})"}};
    req.messages.push_back(assistant);
    req.messages.push_back({"tool", "9 C", {}, "", "call_2", {}, {}});
    req.messages.push_back({"tool", "12 C", {}, "", "call_1", {}, {}});
    req.tools.push_back({"get_weather", "Current weather for a city",
                         nlohmann::json::parse(R"({"type":"object","properties":{"city":{"type":"string"}},)"
                                               R"("required":["city"]})"),
                         {}});
    CHECK_EQ(render(req),
             expand(
                 "@S@system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to "
                 "assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML "
                 "tags:\n<tools>\n"
                 R"({"function": {"description": "Current weather for a city", "name": "get_weather", "parameters": )"
                 R"({"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"})"
                 "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-"
                 "name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>@E@\n"
                 "@S@user\nWeather in Berlin and Paris?@E@\n"
                 "@S@assistant\n@T@Two cities, two calls.@/T@"
                 "<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n</tool_call>"
                 "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
                 "@E@\n"
                 "@S@tool\n12 C\n@E@\n"
                 "@S@tool\n9 C\n@E@\n"
                 "@S@assistant\n@T@"));
}

// A tool spec's key order as the client sent it: `name` before `description`
// inside `function`, and the schema's own `type`, `required`, `properties`
// order. The render dumps the tool spec as the request carried it, which is
// what transformers' render of the same request writes (its `tojson` keeps
// dict order). Mutation: parse the body with nlohmann::json, or spell the tool
// block in code, and the keys come out sorted (`description` before `name`,
// `properties` before `type`), unlike the Python render.
TEST(qwen4_template_tool_keys_keep_client_order) {
    // The body as a client writes it: the tool object's keys in its own order.
    const nlohmann::ordered_json body = nlohmann::ordered_json::parse(R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Weather in Berlin?"}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {"type": "object", "required": ["city"],
                           "properties": {"city": {"type": "string"}}}}}]
    })");
    ChatRequest req;
    CHECK(!parse_chat_request(body, req).has_value());
    CHECK_EQ(render(req),
             expand("@S@system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to "
                    "assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML "
                    "tags:\n<tools>\n"
                    R"({"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}})"
                    "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-"
                    "name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>@E@\n"
                    "@S@user\nWeather in Berlin?@E@\n"
                    "@S@assistant\n@T@"));
}

// The template's caps probe renders through the same filter: with it the
// template is seen to take tool calls with object arguments (the case above
// depends on it: string arguments make the template raise).
TEST(qwen4_template_caps_object_arguments) {
    minja::chat_template tmpl(qwen4_template(), "", "");
    CHECK(tmpl.original_caps().supports_tool_calls);
    CHECK(tmpl.original_caps().requires_object_arguments);
    CHECK(tmpl.original_caps().supports_tool_responses);
}

// The filter itself against Jinja2 3.1.6 (do_sort): stable, case-insensitive by
// default, reverse keeps equal items in order, dotted and comma attributes, list
// indices. Mutation: std::sort for std::stable_sort can reorder the equal keys;
// dropping the lowercasing turns `A,a,b,C` into `A,C,a,b`.
TEST(minja_sort_filter_matches_jinja2) {
    CHECK_EQ(render_inline("{{ [3, 1, 2] | sort | join(',') }}"), std::string("1,2,3"));
    CHECK_EQ(render_inline("{{ ['b', 'A', 'a', 'C'] | sort | join(',') }}"), std::string("A,a,b,C"));
    CHECK_EQ(render_inline("{{ ['b', 'A', 'a', 'C'] | sort(case_sensitive=true) | join(',') }}"), std::string("A,C,a,b"));
    CHECK_EQ(render_inline("{{ ['b', 'A', 'a', 'C'] | sort(reverse=true) | join(',') }}"), std::string("C,b,A,a"));
    CHECK_EQ(render_inline("{%- for x in [{'p': 2, 'n': 'a'}, {'p': 1, 'n': 'b'}, {'p': 2, 'n': 'c'}] | sort(attribute='p') -%}"
                           "{{ x.n }}{%- endfor -%}"),
             std::string("bac"));
    CHECK_EQ(render_inline("{%- for x in [{'p': 2, 'n': 'a'}, {'p': 1, 'n': 'b'}, {'p': 2, 'n': 'c'}] | sort(attribute='p', "
                           "reverse=true) -%}{{ x.n }}{%- endfor -%}"),
             std::string("acb"));
    CHECK_EQ(render_inline("{%- for x in [{'k': {'v': 2}, 'n': 'x'}, {'k': {'v': 1}, 'n': 'y'}] | sort(attribute='k.v') -%}"
                           "{{ x.n }}{%- endfor -%}"),
             std::string("yx"));
    CHECK_EQ(render_inline("{%- for x in [{'a': 1, 'b': 2, 'n': 'x'}, {'a': 1, 'b': 1, 'n': 'y'}, {'a': 0, 'b': 9, 'n': 'z'}]"
                           " | sort(attribute='a,b') -%}{{ x.n }}{%- endfor -%}"),
             std::string("zyx"));
    CHECK_EQ(render_inline("{%- for x in [[2, 'x'], [1, 'y']] | sort(attribute='0') -%}{{ x[1] }}{%- endfor -%}"),
             std::string("yx"));
    CHECK_EQ(render_inline("{{ [] | sort | length }}"), std::string("0"));
}

namespace {
bool throws_with(const std::string& src, const std::string& what) {
    const std::string got = render_inline(src);
    return got.rfind("THROW: ", 0) == 0 && got.find(what) != std::string::npos;
}
}  // namespace

// Where the filter departs from Jinja2 3.1.6 (third_party/minja/PATCHES.md), pinned so a
// change to any of them is deliberate. Each throws (a render error, never a silent order)
// except the case fold, which is ASCII only. Jinja2's output is named per case.
TEST(minja_sort_filter_pinned_divergences) {
    // Jinja2: [0, True, 2] (bool is an int there); minja's bool is not a number.
    CHECK(throws_with("{{ [true, 0, 2] | sort }}", "Cannot compare values"));
    // Jinja2: 'abc' and 'ab' (it sorts a string's characters, a dict's keys).
    CHECK(throws_with("{{ 'cba' | sort | join }}", "sort: value is not a list"));
    CHECK(throws_with("{{ {'b': 1, 'a': 2} | sort | join }}", "sort: value is not a list"));
    // Jinja2: [[1], [2]] (lists compare element-wise).
    CHECK(throws_with("{{ [[2], [1]] | sort }}", "Cannot compare values"));
    // Jinja2: 1,2 (an attribute missing on every item is Undefined, and they compare equal).
    CHECK(throws_with("{{ [{'a': 1}, {'a': 2}] | sort(attribute='x') }}", "Undefined value or reference"));
    // Non-ASCII: Jinja2 folds with str.lower, here bytes outside ASCII stay as they are.
    // Jinja2: \u00e9\u00c9 (equal keys, input order); here \u00c9 sorts before \u00e9 by bytes.
    CHECK_EQ(render_inline("{{ ['\u00e9', '\u00c9'] | sort | join }}"), std::string("\u00c9\u00e9"));
    // Where they agree: lowercase non-ASCII after ASCII. Jinja2: E,f,Z,\u00e9.
    CHECK_EQ(render_inline("{{ ['\u00e9', 'E', 'f', 'Z'] | sort | join(',') }}"), std::string("E,f,Z,\u00e9"));
}

// ---- the answer's split on the real template ---------------------------------
//
// The generation prompt ends in the opener with no line break after it (the
// cases above), so the model writes only the closer. Measured on the 1.9.0
// package: `content` carried the whole block and the closer ("... Answer:
// Paris.@/T@Paris" in this file's spelling), no
// `reasoning_content`; a tool-call turn parsed its call and still put the
// reasoning and the closer into `content`. The start-state rule asked for the
// opener plus a line break, the Qwen3.x layout. Every case below renders the
// prompt through the vendored template and runs prepare_chat with the
// non-streamed and the streamed route on the same scripted pieces.

namespace {

// The think and call tags as single tokens (the ids are this stub's; the
// with_ids=false arm spells every tag as text, so the split's text rule decides).
constexpr int kOpenId      = 248068;
constexpr int kCloseId     = 248069;
constexpr int kCallOpenId  = 248058;
constexpr int kCallCloseId = 248059;
constexpr int kEogId       = 248046;

using Script = std::vector<std::pair<std::string, int>>;

class Qwen4Backend final : public Backend {
public:
    Qwen4Backend(Script script, bool with_ids, std::string src = qwen4_template())
        : script_(std::move(script)), with_ids_(with_ids), src_(std::move(src)) {
        status_.id          = "qwen4-35b-a3b";
        status_.served_id   = "qwen4-35b-a3b";
        status_.n_ctx_train = kStubNCtxTrain;
        status_.loaded      = true;
        status_.stub        = true;
        status_.n_ctx       = 8192;
        status_.dialect     = dialect_from_template(qwen4_template(), ChatDialect(ChatDialect::Qwen));
    }
    const ModelStatus& status() const override { return status_; }
    Tokenizer&         tokenizer() override { return tok_; }
    // the llama backend's two effort keys, from the same scans (exec/backend_llama.cpp template_caps)
    nlohmann::json template_caps() const override {
        return nlohmann::json{{"reasoning_effort_levels", template_reasoning_effort_levels(src_)},
                              {"reasoning_effort_set", template_reasoning_effort_set(src_)}};
    }
    std::string        render_chat(const ChatRequest& req) const override {
        rendered_ = render(req, src_);
        return rendered_;
    }
    ThinkBlockIds think_block_ids(ChatDialect) const override {
        ThinkBlockIds ids;
        if (with_ids_) {
            ids.open_close_ids = {{kOpenId, kCloseId}};
            ids.open_ids       = {kOpenId};
            ids.close_ids      = {kCloseId};
        } else {
            ids.open_close_ids = {{-1, -1}};
        }
        ids.open_tags  = {std::string(markers::kThinkOpen)};
        ids.close_tags = {std::string(markers::kThinkClose)};
        ids.eog        = {kEogId};
        return ids;
    }
    FinishReason generate(const GenerationInput&, int, const TokenCallback& on_piece, GenerationStats& stats) override {
        for (const auto& [piece, id] : script_) {
            ++stats.completion_tokens;
            if (on_piece(piece, id) != Control::Continue) return FinishReason::Stop;
        }
        return FinishReason::Stop;
    }
    const std::string& rendered() const { return rendered_; }

private:
    struct Tok final : public Tokenizer {
        std::vector<int> encode(std::string_view) override { return {}; }
        std::string      decode(const std::vector<int>&) override { return {}; }
        std::string      decode_one(int) override { return {}; }
        int              eos_id() const override { return kEogId; }
    } tok_;
    Script              script_;
    bool                with_ids_;
    std::string         src_;
    ModelStatus         status_;
    mutable std::string rendered_;
};

nlohmann::json weather_tools() {
    return nlohmann::json::array(
        {{{"type", "function"},
          {"function",
           {{"name", "get_weather"},
            {"description", "Current weather for a city"},
            {"parameters",
             {{"type", "object"},
              {"properties", {{"city", {{"type", "string"}}}}},
              {"required", nlohmann::json::array({"city"})}}}}}}});
}

nlohmann::json q4_body(bool thinking, bool tools) {
    nlohmann::json b = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}})},
                        {"chat_template_kwargs", {{"enable_thinking", thinking}}}};
    if (tools) b["tools"] = weather_tools();
    return b;
}

struct Q4Out {
    std::string    reasoning, content;
    bool           content_null = false;
    nlohmann::json calls        = nlohmann::json::array();
    bool           think_open   = false;
};

Q4Out q4_run(const Script& script, bool with_ids, bool thinking, bool tools, bool stream) {
    Config        cfg;
    Qwen4Backend  backend(script, with_ids);
    api::SlotPool slots{1};
    api::Context  ctx;
    cfg.stub    = true;
    ctx.cfg     = &cfg;
    ctx.backend = &backend;
    ctx.slots   = &slots;
    api::PreparedChat prep;
    Q4Out             o;
    const auto        err = api::prepare_chat(ctx, q4_body(thinking, tools), prep);
    CHECK(!err.has_value());
    if (err.has_value()) return o;
    CHECK(backend.rendered().rfind("THROW: ", 0) != 0);
    o.think_open = prep.think_open;
    if (!stream) {
        const api::HttpResult r = api::run_chat(ctx, prep, 0);
        CHECK_EQ(r.status, 200);
        if (r.status != 200) return o;
        const nlohmann::json& msg = r.body["choices"][0]["message"];
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string())
            o.reasoning = msg["reasoning_content"].get<std::string>();
        if (msg["content"].is_string()) o.content = msg["content"].get<std::string>();
        o.content_null = msg["content"].is_null();
        if (msg.contains("tool_calls")) o.calls = msg["tool_calls"];
        return o;
    }
    api::stream_chat(ctx, prep, 0, [&](std::string_view frame) {
        if (frame.rfind("data: ", 0) != 0) return true;
        std::string payload(frame.substr(6));
        while (!payload.empty() && payload.back() == '\n') payload.pop_back();
        if (payload == "[DONE]") return true;
        const nlohmann::json j = nlohmann::json::parse(payload);
        if (!j.contains("choices")) return true;
        for (const nlohmann::json& c : j["choices"]) {
            if (!c.contains("delta")) continue;
            const nlohmann::json& d = c["delta"];
            if (d.contains("reasoning_content")) o.reasoning += d["reasoning_content"].get<std::string>();
            if (d.contains("content") && d["content"].is_string()) o.content += d["content"].get<std::string>();
            if (d.contains("tool_calls"))
                for (const nlohmann::json& tc : d["tool_calls"]) o.calls.push_back(tc);
        }
        return true;
    });
    return o;
}

std::string close_tag() { return std::string(markers::kThinkClose); }

// The measured reply: the block's text, the closer, the answer.
Script paris_script(bool with_ids) {
    const std::string c = close_tag();
    Script s = {{"The user asks: capital of France.", 1000}, {" Answer: Paris.", 1001}};
    if (with_ids) s.emplace_back(c, kCloseId);
    else {
        s.emplace_back(c.substr(0, 4), 30);   // a closer spelled across two pieces
        s.emplace_back(c.substr(4), 31);
    }
    s.emplace_back("Paris", 1002);
    return s;
}

Script tool_script(bool with_ids) {
    const ToolCallTags& t = tool_call_tags();
    Script s = {{"I'll use the tool.", 1000}, {close_tag(), with_ids ? kCloseId : 32}};
    s.emplace_back(std::string(t.open), with_ids ? kCallOpenId : 40);
    s.emplace_back("\n" + std::string(t.fn_open) + "get_weather>\n" + std::string(t.param_open) + "city>\nHamburg\n" +
                       std::string(t.param_end) + "\n" + std::string(t.fn_close) + "\n",
                   300);
    s.emplace_back(std::string(t.close), with_ids ? kCallCloseId : 41);
    return s;
}

}  // namespace

TEST(qwen4_template_prompt_start_state) {
    ChatRequest req;
    req.model = "qwen4-35b-a3b";
    req.messages.push_back({"user", "What is the capital of France?", {}, {}, {}, {}, {}});
    const ChatDialect q = dialect_from_template(qwen4_template(), ChatDialect(ChatDialect::Qwen));
    CHECK(q.kind == ChatDialect::Qwen);
    // thinking on (the template's default): the prompt ends in the bare opener
    const std::string on = render(req);
    CHECK(api::prompt_ends_inside_think_block(on, q));
    CHECK(!api::prompt_ends_after_think_block(on, q));
    // thinking off: an empty block, closed by the template
    req.enable_thinking     = false;
    req.has_enable_thinking = true;
    const std::string off   = render(req);
    CHECK(!api::prompt_ends_inside_think_block(off, q));
    CHECK(api::prompt_ends_after_think_block(off, q));
    // the Qwen3.x layout (opener, line break) is unchanged, and the Gemma table
    // still ignores the Qwen opener
    CHECK(api::prompt_ends_inside_think_block(std::string("x") + std::string(markers::kThinkOpen) + "\n", q));
    CHECK(!api::prompt_ends_inside_think_block(std::string("x") + std::string(markers::kThinkOpen),
                                               ChatDialect(ChatDialect::Gemma4)));
}

TEST(qwen4_template_plain_reply_splits_reasoning_from_content) {
    for (const bool with_ids : {true, false}) {
        for (const bool stream : {false, true}) {
            const Q4Out o = q4_run(paris_script(with_ids), with_ids, /*thinking=*/true, /*tools=*/false, stream);
            CHECK(o.think_open);
            CHECK_EQ(o.reasoning, std::string("The user asks: capital of France. Answer: Paris."));
            CHECK_EQ(o.content, std::string("Paris"));
        }
    }
}

TEST(qwen4_template_tool_call_turn_keeps_reasoning_out_of_content) {
    for (const bool with_ids : {true, false}) {
        for (const bool stream : {false, true}) {
            const Q4Out o = q4_run(tool_script(with_ids), with_ids, /*thinking=*/true, /*tools=*/true, stream);
            CHECK(o.think_open);
            CHECK_EQ(o.reasoning, std::string("I'll use the tool."));
            CHECK_EQ(o.content, std::string());
            if (!stream) CHECK(o.content_null);
            CHECK_EQ(o.calls.size(), 1u);
            if (o.calls.size() != 1u) continue;
            CHECK_EQ(o.calls[0]["function"]["name"].get<std::string>(), std::string("get_weather"));
            if (!stream) {
                CHECK_EQ(nlohmann::json::parse(o.calls[0]["function"]["arguments"].get<std::string>())["city"]
                             .get<std::string>(),
                         std::string("Hamburg"));
            }
        }
    }
}

TEST(qwen4_template_thinking_off_reply_is_content) {
    // the template closed the block: the answer is content, nothing is reasoning
    for (const bool stream : {false, true}) {
        const Q4Out o = q4_run({{"Paris", 1002}}, true, /*thinking=*/false, /*tools=*/false, stream);
        CHECK(!o.think_open);
        CHECK_EQ(o.reasoning, std::string());
        CHECK_EQ(o.content, std::string("Paris"));
    }
}

// ---- preserve_thinking: what goes back into the prompt -----------------------
//
// The template replays an earlier turn's reasoning_content with
// preserve_thinking=true (its default) and drops it for turns before the last
// user message with false, keeping an empty block. Expected texts: Python
// Jinja2 3.1.6, set up as at the top of this file, on the same messages.

namespace {
ChatRequest preserve_plain(bool preserve) {
    ChatRequest req;
    req.model = "qwen4-35b-a3b";
    req.messages.push_back({"user", "What is the capital of France?", {}, {}, {}, {}, {}});
    ChatMessage a;
    a.role      = "assistant";
    a.content   = "Paris.";
    a.reasoning = "The user asks for France's capital.";
    req.messages.push_back(a);
    req.messages.push_back({"user", "And of Germany?", {}, {}, {}, {}, {}});
    req.preserve_thinking     = preserve;
    req.has_preserve_thinking = true;
    return req;
}

ChatRequest preserve_tools(bool preserve, bool loop_open) {
    ChatRequest req;
    req.model = "qwen4-35b-a3b";
    req.messages.push_back({"user", "Weather in Hamburg?", {}, {}, {}, {}, {}});
    ChatMessage call;
    call.role       = "assistant";
    call.reasoning  = "I'll use the tool.";
    call.tool_calls = {{"call_0", "get_weather", R"({"city":"Hamburg"})"}};
    req.messages.push_back(call);
    req.messages.push_back({"tool", "4 C", {}, "", "call_0", {}, {}});
    if (!loop_open) {
        ChatMessage a;
        a.role      = "assistant";
        a.content   = "It is 4 C.";
        a.reasoning = "The tool answered.";
        req.messages.push_back(a);
        req.messages.push_back({"user", "And tomorrow?", {}, {}, {}, {}, {}});
    }
    req.tools.push_back({"get_weather", "Current weather for a city",
                         nlohmann::json::parse(R"({"type":"object","properties":{"city":{"type":"string"}},)"
                                               R"("required":["city"]})"),
                         {}});
    req.preserve_thinking     = preserve;
    req.has_preserve_thinking = true;
    return req;
}

std::string tools_system() {
    return "@S@system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to "
           "assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML "
           "tags:\n<tools>\n"
           R"({"function": {"description": "Current weather for a city", "name": "get_weather", "parameters": )"
           R"({"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"})"
           "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-"
           "name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>@E@\n";
}

std::string hamburg_call() {
    return "<tool_call>\n<function=get_weather>\n<parameter=city>\nHamburg\n</parameter>\n</function>\n</tool_call>";
}
}  // namespace

TEST(qwen4_template_preserve_thinking_plain_history) {
    CHECK_EQ(render(preserve_plain(true)),
             expand("@S@system\nReasoning effort is set to high.@E@\n"
                    "@S@user\nWhat is the capital of France?@E@\n"
                    "@S@assistant\n@T@The user asks for France's capital.@/T@Paris.@E@\n"
                    "@S@user\nAnd of Germany?@E@\n"
                    "@S@assistant\n@T@"));
    CHECK_EQ(render(preserve_plain(false)),
             expand("@S@system\nReasoning effort is set to high.@E@\n"
                    "@S@user\nWhat is the capital of France?@E@\n"
                    "@S@assistant\n@T@@/T@Paris.@E@\n"
                    "@S@user\nAnd of Germany?@E@\n"
                    "@S@assistant\n@T@"));
}

TEST(qwen4_template_preserve_thinking_tool_history) {
    CHECK_EQ(render(preserve_tools(true, false)),
             expand(tools_system() + "@S@user\nWeather in Hamburg?@E@\n"
                    "@S@assistant\n@T@I'll use the tool.@/T@" + hamburg_call() + "@E@\n"
                    "@S@tool\n4 C\n@E@\n"
                    "@S@assistant\n@T@The tool answered.@/T@It is 4 C.@E@\n"
                    "@S@user\nAnd tomorrow?@E@\n"
                    "@S@assistant\n@T@"));
    CHECK_EQ(render(preserve_tools(false, false)),
             expand(tools_system() + "@S@user\nWeather in Hamburg?@E@\n"
                    "@S@assistant\n@T@@/T@" + hamburg_call() + "@E@\n"
                    "@S@tool\n4 C\n@E@\n"
                    "@S@assistant\n@T@@/T@It is 4 C.@E@\n"
                    "@S@user\nAnd tomorrow?@E@\n"
                    "@S@assistant\n@T@"));
    // the loop in progress: the call turn follows the last user message, so its
    // reasoning stays with either setting
    const std::string loop = expand(tools_system() + "@S@user\nWeather in Hamburg?@E@\n"
                                    "@S@assistant\n@T@I'll use the tool.@/T@" + hamburg_call() + "@E@\n"
                                    "@S@tool\n4 C\n@E@\n"
                                    "@S@assistant\n@T@");
    CHECK_EQ(render(preserve_tools(true, true)), loop);
    CHECK_EQ(render(preserve_tools(false, true)), loop);
}

// ---- reasoning_effort outside the template's set -----------------------------
//
// The template takes xhigh, high, low and off and raises on any other name
// ("Supported efforts are xhigh, high, low and off"). Measured on the 1.9.1 unit:
// pi sends reasoning_effort "medium" and the answer was that exception as a 400.
// A name outside the set goes to the nearest level the template takes; a word
// with no nearest level is a 400 naming the set; enable_thinking=false wins.

namespace {
std::string render_body(const nlohmann::json& body, const std::string& src = qwen4_template()) {
    ChatRequest req;
    CHECK(!parse_chat_request(body, req).has_value());
    return render(req, src);
}

nlohmann::json effort_body(const nlohmann::json& effort, bool as_kwarg) {
    nlohmann::json b = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Hi"}}})}};
    if (as_kwarg) b["chat_template_kwargs"] = {{"reasoning_effort", effort}};
    else b["reasoning_effort"] = effort;
    return b;
}

std::string effort_line(const std::string& level) { return "Reasoning effort is set to " + level + "."; }

struct Prepared {
    int         status = 200;
    std::string message, rendered;
};

Prepared q4_prepare(const nlohmann::json& body, const std::string& src = qwen4_template()) {
    Config        cfg;
    Qwen4Backend  backend(paris_script(true), true, src);
    api::SlotPool slots{1};
    api::Context  ctx;
    cfg.stub    = true;
    ctx.cfg     = &cfg;
    ctx.backend = &backend;
    ctx.slots   = &slots;
    api::PreparedChat prep;
    Prepared          out;
    if (const auto err = api::prepare_chat(ctx, body, prep)) {
        out.status = err->status;
        if (err->body.contains("error")) out.message = err->body["error"].value("message", std::string());
        return out;
    }
    out.rendered = backend.rendered();
    return out;
}
}  // namespace

// The set is read from the template's own guard, in its order.
TEST(qwen4_template_reasoning_effort_set_from_the_guard) {
    const std::vector<std::string> set = template_reasoning_effort_set(qwen4_template());
    CHECK((set == std::vector<std::string>{"xhigh", "high", "low", "off"}));
    CHECK_EQ(reasoning_effort_set_text(set), std::string("xhigh, high, low, off"));
}

// medium -> high, minimal -> low, max|ultra -> xhigh; the set's own names pass
// as sent; typed and chat_template_kwargs alike. Mutation: return the level
// unmapped from map_reasoning_effort_to_set and medium/minimal/max throw again.
TEST(qwen4_template_reasoning_effort_maps_to_the_nearest_level) {
    const std::pair<const char*, const char*> cases[] = {
        {"medium", "high"}, {"minimal", "low"}, {"max", "xhigh"}, {"ultra", "xhigh"},
        {"low", "low"},     {"high", "high"},   {"xhigh", "xhigh"}};
    for (const bool kwarg : {false, true}) {
        for (const auto& [sent, got] : cases) {
            const std::string r = render_body(effort_body(sent, kwarg));
            CHECK(r.rfind("THROW: ", 0) != 0);
            CHECK(r.find(effort_line(got)) != std::string::npos);
        }
    }
}

// none|off|false|0|disabled are the template's off: an empty think block, no
// conflict with the enable_thinking the parse derived from the word.
TEST(qwen4_template_reasoning_effort_off_words) {
    const ChatDialect q = dialect_from_template(qwen4_template(), ChatDialect(ChatDialect::Qwen));
    for (const bool kwarg : {false, true}) {
        for (const char* w : {"none", "off", "false", "0", "disabled"}) {
            const std::string r = render_body(effort_body(w, kwarg));
            CHECK(r.rfind("THROW: ", 0) != 0);
            CHECK(r.find(effort_line("off")) != std::string::npos);
            CHECK(api::prompt_ends_after_think_block(r, q));
        }
    }
}

// enable_thinking=false wins over any level, a mapped one included (the template
// itself raises on enable_thinking=false with a level other than off).
TEST(qwen4_template_enable_thinking_false_wins_over_the_effort) {
    for (const char* l : {"medium", "high", "xhigh", "turbo"}) {
        nlohmann::json b = effort_body(l, false);
        b["chat_template_kwargs"] = {{"enable_thinking", false}};
        const std::string r = render_body(b);
        CHECK(r.rfind("THROW: ", 0) != 0);
        CHECK(r.find(effort_line("off")) != std::string::npos);
        const Prepared p = q4_prepare(b);   // no 400 either: thinking off needs no level
        CHECK_EQ(p.status, 200);
        CHECK(p.rendered.find(effort_line("off")) != std::string::npos);
    }
}

// Through prepare_chat (the route's own path): medium renders at high; a word
// with no nearest level, typed or as the kwarg, and a number, are a 400 naming
// the set instead of the template's exception.
TEST(qwen4_template_reasoning_effort_route_maps_or_refuses_with_the_set) {
    for (const bool kwarg : {false, true}) {
        const Prepared ok = q4_prepare(effort_body("medium", kwarg));
        CHECK_EQ(ok.status, 200);
        CHECK(ok.rendered.find(effort_line("high")) != std::string::npos);
        const Prepared bad = q4_prepare(effort_body("turbo", kwarg));
        CHECK_EQ(bad.status, 400);
        CHECK(bad.message.find("'turbo'") != std::string::npos);
        CHECK(bad.message.find("xhigh, high, low, off") != std::string::npos);
        CHECK(bad.message.find("Unexpected reasoning effort") == std::string::npos);
    }
    const Prepared num = q4_prepare(effort_body(0.5, true));
    CHECK_EQ(num.status, 400);
    CHECK(num.message.find("xhigh, high, low, off") != std::string::npos);
    CHECK(num.message.rfind("chat_template_kwargs.reasoning_effort ", 0) == 0);
    // a typed number: the refusal names the field the client sent
    const Prepared typed = q4_prepare(effort_body(0.5, false));
    CHECK_EQ(typed.status, 400);
    CHECK(typed.message.rfind("reasoning_effort ", 0) == 0);
}

// The effort words in any case: Medium -> high, HIGH -> high, None/OFF -> off;
// an unknown word in capitals is still the 400.
TEST(qwen4_template_reasoning_effort_folds_case) {
    const std::pair<const char*, const char*> cases[] = {
        {"Medium", "high"}, {"HIGH", "high"}, {"Minimal", "low"}, {"XHigh", "xhigh"}, {"None", "off"}, {"OFF", "off"}};
    for (const bool kwarg : {false, true}) {
        for (const auto& [sent, got] : cases) {
            const Prepared p = q4_prepare(effort_body(sent, kwarg));
            CHECK_EQ(p.status, 200);
            CHECK(p.rendered.rfind("THROW: ", 0) != 0);
            CHECK(p.rendered.find(effort_line(got)) != std::string::npos);
        }
        CHECK_EQ(q4_prepare(effort_body("TURBO", kwarg)).status, 400);
    }
}

// The client's own enable_thinking=true wins over an off word, as on Qwen3.8:
// thinking stays on at the template's default level, no 400, no throw.
TEST(qwen4_template_enable_thinking_true_wins_over_an_off_word) {
    for (const bool kwarg : {false, true}) {
        for (const char* w : {"none", "off", "false", "disabled", "Off"}) {
            nlohmann::json b = effort_body(w, kwarg);
            b["chat_template_kwargs"]["enable_thinking"] = true;
            const Prepared p = q4_prepare(b);
            CHECK_EQ(p.status, 200);
            CHECK(p.rendered.rfind("THROW: ", 0) != 0);
            CHECK(p.rendered.find(effort_line("high")) != std::string::npos);
            const std::string r = render_body(b);
            CHECK(r.find(effort_line("high")) != std::string::npos);
        }
    }
}

// A set without off (the same template, its guard without 'off'): the off words
// are neither mapped nor refused. The typed none/off are thinking off (no level,
// the template's own off); false/disabled pass no level, as before the mapping.
// The other levels still map.
TEST(qwen4_template_set_without_off_passes_off_words_unchanged) {
    std::string src = qwen4_template();
    const std::string from = "('xhigh', 'high', 'low', 'off')";
    const size_t      at   = src.find(from);
    CHECK(at != std::string::npos);
    if (at == std::string::npos) return;
    src.replace(at, from.size(), "('xhigh', 'high', 'low')");
    CHECK((template_reasoning_effort_set(src) == std::vector<std::string>{"xhigh", "high", "low"}));
    for (const char* w : {"none", "off"}) {
        const Prepared p = q4_prepare(effort_body(w, false), src);
        CHECK_EQ(p.status, 200);
        CHECK(p.rendered.find(effort_line("off")) != std::string::npos);
    }
    for (const char* w : {"false", "disabled"}) {
        const Prepared p = q4_prepare(effort_body(w, false), src);
        CHECK_EQ(p.status, 200);
        CHECK(p.rendered.rfind("THROW: ", 0) != 0);
        CHECK(p.rendered.find(effort_line("high")) != std::string::npos);
    }
    const Prepared m = q4_prepare(effort_body("medium", false), src);
    CHECK_EQ(m.status, 200);
    CHECK(m.rendered.find(effort_line("high")) != std::string::npos);
}
