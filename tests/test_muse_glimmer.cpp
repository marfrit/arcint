#include "api/handlers.h"
#include "core/admission.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "exec/chat_json.h"
#include "harness.h"

#include <minja/chat-template.hpp>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace lgc;

// Muse Glimmer's dialect (recipient-framed blocks + ATEM XML tool calls),
// admission, template probe, minja `sameas` / `unique(case_sensitive=)`,
// reasoning split (text and token-id paths), and ATEM tool-call parsing.
// All markers come from core/markers.h so this file never spells one literally.
namespace {

constexpr int kEomId = 200007;

std::string mg_block(std::string_view recipient, std::string_view body, bool repeat_header = true,
                     bool eot = false) {
    std::string s;
    if (repeat_header) {
        s += markers::kMuseStart;
        s += "assistant";
    }
    s += " ";
    s += markers::kMuseTo;
    s += recipient;
    s += markers::kMuseMessage;
    s += body;
    s += eot ? markers::kMuseEot : markers::kMuseEom;
    return s;
}

std::string atem_call(std::string_view fn, const std::vector<std::pair<std::string, std::string>>& params) {
    std::string s;
    s += markers::kAtemCallsOpen;
    s += "\n";
    s += markers::kAtemInvokeOpen;
    s += " name=\"";
    s += fn;
    s += "\">\n";
    for (const auto& [k, v] : params) {
        s += markers::kAtemParamOpen;
        s += " name=\"";
        s += k;
        s += "\">";
        s += v;
        s += markers::kAtemParamClose;
        s += "\n";
    }
    s += markers::kAtemInvokeClose;
    s += "\n";
    s += markers::kAtemCallsClose;
    return s;
}

std::string muse_template() {
    std::string src;
    src += "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}";
    src += "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}";
    src += "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}";
    src += "{{- raise_exception('Unsupported reasoning_effort') -}}";
    src += "{%- endif -%}";
    src += "{%- macro render_atem(tc) -%}";
    src += "{%- if tc.function.arguments is not mapping -%}";
    src += "{{- raise_exception('arguments must be mapping') -}}";
    src += "{%- endif -%}";
    src += "{{- '";
    src += markers::kAtemCallsOpen;
    src += "\\n";
    src += markers::kAtemInvokeOpen;
    src += " name=\"' ~ tc.function.name ~ '\">\\n' -}}";
    src += "{%- for k, v in tc.function.arguments.items() -%}";
    src += "{{- '";
    src += markers::kAtemParamOpen;
    src += " name=\"' ~ k ~ '\">' ~ (v | string) ~ '";
    src += markers::kAtemParamClose;
    src += "\\n' -}}";
    src += "{%- endfor -%}";
    src += "{{- '";
    src += markers::kAtemInvokeClose;
    src += "\\n";
    src += markers::kAtemCallsClose;
    src += "' -}}";
    src += "{%- endmacro -%}";
    src += "{{- '";
    src += markers::kMuseStart;
    src += "system";
    src += markers::kMuseMessage;
    src += "Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '";
    src += markers::kMuseEot;
    src += "' -}}";
    src += "{%- if tools -%}";
    src += "{%- set names = namespace(v=[]) -%}";
    src += "{%- for t in tools -%}";
    src += "{%- set d = (t.function if t.function is defined else t).defer_loading -%}";
    src += "{%- if d is not sameas false -%}{%- set names.v = names.v + [(t.function if t.function is defined else t).name] -%}{%- endif -%}";
    src += "{%- endfor -%}";
    src += "{%- for n in names.v | unique(case_sensitive=true) | sort(case_sensitive=true) -%}[{{ n }}]{%- endfor -%}";
    src += "{%- endif -%}";
    src += "{%- for message in messages -%}";
    src += "{%- if message.role == 'user' -%}";
    src += "{{- '";
    src += markers::kMuseStart;
    src += "user";
    src += markers::kMuseMessage;
    src += "' ~ message.content ~ '";
    src += markers::kMuseEot;
    src += "' -}}";
    src += "{%- elif message.role == 'tool' -%}";
    src += "{{- '";
    src += markers::kMuseStart;
    src += "tool ' ~ message.name ~ '";
    src += markers::kMuseMessage;
    src += "' ~ message.content ~ '";
    src += markers::kMuseEot;
    src += "' -}}";
    src += "{%- elif message.role == 'assistant' -%}";
    src += "{%- if message.reasoning_content -%}";
    src += "{{- '";
    src += markers::kMuseStart;
    src += "assistant ";
    src += markers::kMuseToSelf;
    src += markers::kMuseMessage;
    src += "' ~ message.reasoning_content ~ '";
    src += markers::kMuseEom;
    src += "' -}}";
    src += "{%- endif -%}";
    src += "{%- if message.tool_calls -%}";
    src += "{%- for tc in message.tool_calls -%}";
    src += "{{- '";
    src += markers::kMuseStart;
    src += "assistant ";
    src += markers::kMuseTo;
    src += "' ~ tc.function.name ~ '";
    src += markers::kMuseMessage;
    src += "' ~ render_atem(tc) ~ ('";
    src += markers::kMuseEot;
    src += "' if loop.last else '";
    src += markers::kMuseEom;
    src += "') -}}";
    src += "{%- endfor -%}";
    src += "{%- else -%}";
    src += "{{- '";
    src += markers::kMuseStart;
    src += "assistant ";
    src += markers::kMuseTo;
    src += "user";
    src += markers::kMuseMessage;
    src += "' ~ (message.content or '') ~ '";
    src += markers::kMuseEot;
    src += "' -}}";
    src += "{%- endif -%}";
    src += "{%- endif -%}";
    src += "{%- endfor -%}";
    src += "{%- if add_generation_prompt -%}{{- '";
    src += markers::kMuseStart;
    src += "assistant' -}}{%- endif -%}";
    return src;
}

std::string render_inline(const std::string& src) {
    auto root = minja::Parser::parse(src, {});
    auto ctx  = minja::Context::make(minja::Value::object());
    return root->render(ctx);
}

}  // namespace

TEST(muse_glimmer_admission_and_predicates) {
    const Admission a = admit_model("muse-glimmer", ModelGeometry{}, false);
    CHECK(a.model == AdmittedModel::MuseGlimmer);
    CHECK(a.tier == AdmissionTier::Runs);
    const ChatDialect d = dialect_of(a.model);
    CHECK(d == ChatDialect::MuseGlimmer);
    CHECK(d.muse_glimmer());
    CHECK(!d.harmony());
    CHECK(!d.inkling());
    CHECK(!d.gemma4());
    CHECK(!d.neutral());
    CHECK(d.thinks_by_default());
    CHECK(d.replays_arguments_as_object());
    CHECK(d.names_tool_results());
    CHECK(!d.replays_reasoning_as_thinking());
    CHECK(!runs_builds_renderer(a.tier, d));
    CHECK(!runs_may_use_tool_grammar(a.tier));
    // Underscore spelling is not libllama's architecture string.
    CHECK(admit_model("muse_glimmer", ModelGeometry{}, false).model == AdmittedModel::None);
}

TEST(muse_glimmer_template_probe_and_effort_set) {
    const std::string src = muse_template();
    CHECK(is_muse_glimmer_template(src));
    CHECK(!is_harmony_template(src));
    CHECK(!is_inkling_template(src));
    CHECK(dialect_from_template(src, ChatDialect(ChatDialect::Neutral)) == ChatDialect::MuseGlimmer);
    CHECK(dialect_from_template(src, ChatDialect(ChatDialect::Qwen)) == ChatDialect::MuseGlimmer);
    CHECK(!is_muse_glimmer_template("plain template"));
    CHECK(!is_muse_glimmer_template(std::string(markers::kMuseStart) + std::string(markers::kMuseMessage)));

    const auto levels = template_reasoning_effort_levels(src);
    CHECK_EQ(levels.size(), size_t(4));
    CHECK_EQ(levels[0], std::string("low"));
    CHECK_EQ(levels[3], std::string("xhigh"));
    const auto set = template_reasoning_effort_set(src);
    CHECK_EQ(set.size(), size_t(4));
    CHECK_EQ(map_reasoning_effort_to_set("minimal", set), std::string("low"));
    CHECK_EQ(map_reasoning_effort_to_set("max", set), std::string("xhigh"));

    // enable_thinking=false or off/none maps to 'low' instead of raising or falling back to xhigh.
    ChatRequest off_req;
    off_req.has_enable_thinking = true;
    off_req.enable_thinking     = false;
    std::string err;
    const nlohmann::json ctx_off = template_context(off_req, err, src);
    CHECK(err.empty());
    CHECK_EQ(ctx_off.value("reasoning_effort", std::string()), std::string("low"));

    ChatRequest kw_off;
    kw_off.chat_template_kwargs = nlohmann::json{{"reasoning_effort", "off"}};
    const nlohmann::json ctx_kw = template_context(kw_off, err, src);
    CHECK(err.empty());
    CHECK_EQ(ctx_kw.value("reasoning_effort", std::string()), std::string("low"));

    ChatRequest max_req;
    max_req.reasoning_effort = "max";
    const nlohmann::json ctx_max = template_context(max_req, err, src);
    CHECK(err.empty());
    CHECK_EQ(ctx_max.value("reasoning_effort", std::string()), std::string("xhigh"));
}

TEST(muse_glimmer_minja_sameas_and_unique_case_sensitive) {
    CHECK_EQ(render_inline("{{ false is sameas false }}"), std::string("True"));
    CHECK_EQ(render_inline("{{ false is not sameas false }}"), std::string("False"));
    CHECK_EQ(render_inline("{{ 0 is sameas false }}"), std::string("False"));
    CHECK_EQ(render_inline("{{ none is sameas false }}"), std::string("False"));
    CHECK_EQ(render_inline("{{ none is not sameas false }}"), std::string("True"));
    CHECK_EQ(render_inline("{{ ['A', 'a', 'B', 'A'] | unique(case_sensitive=true) | join(',') }}"),
             std::string("A,a,B"));
    CHECK_EQ(render_inline("{{ ['A', 'a', 'B', 'b'] | unique(case_sensitive=false) | join(',') }}"),
             std::string("A,B"));
    CHECK_EQ(render_inline("{{ '<|x|> <image>' | replace('<|', '< |') | replace('<image>', '< image>') }}"),
             std::string("< |x|> < image>"));

    // Full template render through minja with object tool-call arguments and named tool results.
    const std::string src = muse_template();
    minja::chat_template tmpl(src, "", "");
    CHECK(tmpl.original_caps().supports_tools);
    CHECK(tmpl.original_caps().supports_tool_calls);
    CHECK(tmpl.original_caps().requires_object_arguments);
    CHECK(tmpl.original_caps().supports_parallel_tool_calls);
    CHECK(tmpl.original_caps().supports_tool_responses);
    ChatRequest req;
    req.messages.push_back({"user", "Weather in Berlin?", {}, {}, {}, {}, {}});
    ChatMessage asst;
    asst.role       = "assistant";
    asst.reasoning  = "Check Berlin.";
    asst.tool_calls = {{"call_0", "get_weather", R"({"city":"Berlin"})"}};
    req.messages.push_back(asst);
    req.messages.push_back({"tool", "21 C", {}, "", "call_0", {}, {}});
    req.tools.push_back({"get_weather", "Weather lookup",
                         nlohmann::json::parse(R"({"type":"object","properties":{"city":{"type":"string"}}})"), {}});
    req.tools.push_back({"Get_Weather", "Case variant",
                         nlohmann::json::parse(R"({"type":"object","properties":{"city":{"type":"string"}}})"), {}});
    const ChatDialect d = dialect_from_template(src, ChatDialect(ChatDialect::Neutral));
    minja::chat_template_inputs in;
    in.messages = chat_messages_json(req, d.replays_arguments_as_object(), d.names_tool_results(),
                                     d.replays_reasoning_as_thinking());
    in.tools                 = chat_tools_json(req);
    in.add_generation_prompt = true;
    minja::chat_template_options opts;
    opts.apply_polyfills = false;
    const std::string rendered = tmpl.apply(in, opts);
    CHECK(rendered.find("Reasoning strength: 512") != std::string::npos);
    CHECK(rendered.find("[Get_Weather][get_weather]") != std::string::npos);
    CHECK(rendered.find(std::string(markers::kMuseToSelf) + std::string(markers::kMuseMessage) + "Check Berlin.") !=
          std::string::npos);
    CHECK(rendered.find(std::string(markers::kAtemInvokeOpen) + " name=\"get_weather\">") != std::string::npos);
    CHECK(rendered.find(std::string(markers::kMuseStart) + "tool get_weather" + std::string(markers::kMuseMessage) +
                        "21 C") != std::string::npos);
    CHECK(!api::prompt_ends_inside_think_block(rendered, d));
    CHECK(!api::prompt_ends_after_think_block(rendered, d));
}

TEST(muse_glimmer_reasoning_split_and_streaming_parity) {
    const std::string turn = mg_block("self", "Think carefully.", false, false) +
                             mg_block("user", "The answer is 42.", true, true);
    const ReasoningSplit whole = split_reasoning(turn, ThinkStart::Undecided, ChatDialect::MuseGlimmer);
    CHECK(whole.closed);
    CHECK_EQ(whole.reasoning, std::string("Think carefully."));
    CHECK_EQ(whole.content, std::string("The answer is 42."));

    // Byte-by-byte streaming must match the whole-text split exactly.
    ReasoningStreamer st(ThinkStart::Undecided, ChatDialect::MuseGlimmer);
    std::string r_acc, c_acc;
    for (size_t i = 0; i < turn.size(); ++i) {
        const auto step = st.push(std::string_view(turn).substr(i, 1));
        r_acc += step.reasoning;
        c_acc += step.content;
    }
    const auto tail = st.flush();
    r_acc += tail.reasoning;
    c_acc += tail.content;
    CHECK(st.closed());
    CHECK_EQ(r_acc, whole.reasoning);
    CHECK_EQ(c_acc, whole.content);
}

TEST(muse_glimmer_reasoning_token_id_protects_literal_eom) {
    const std::vector<std::pair<int, int>> ids = {{-1, kEomId}};
    std::vector<std::pair<std::string, int>> pieces = {
        {" to", 10},
        {"=self", 11},
        {std::string(markers::kMuseMessage), 200023},
        {"Literal ", 12},
        {std::string(markers::kMuseEom), 99},   // ordinary token spelling the closer -> stays reasoning!
        {" still thinking.", 13},
        {std::string(markers::kMuseEom), kEomId},   // real control token -> closes block!
        {std::string(markers::kMuseStart), 200022},
        {"assistant", 14},
        {" to=user", 15},
        {std::string(markers::kMuseMessage), 200023},
        {"Final ", 16},
        {std::string(markers::kMuseEom), 99},   // literal text inside content stays content!
        {" answer.", 17},
    };
    const ReasoningSplit s = split_reasoning_tokens(pieces, ThinkStart::Undecided, ChatDialect::MuseGlimmer, ids);
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, "Literal " + std::string(markers::kMuseEom) + " still thinking.");
    CHECK_EQ(s.content, "Final " + std::string(markers::kMuseEom) + " answer.");
}

TEST(muse_glimmer_plain_unframed_and_unclosed_reasoning) {
    // Unframed text (even starting with "to ") streams straight through as content.
    const ReasoningSplit plain = split_reasoning("to be or not to be", ThinkStart::Undecided, ChatDialect::MuseGlimmer);
    CHECK(!plain.closed);
    CHECK(plain.reasoning.empty());
    CHECK_EQ(plain.content, std::string("to be or not to be"));

    // Unclosed reasoning block stays reasoning.
    const std::string cut = " " + std::string(markers::kMuseToSelf) + std::string(markers::kMuseMessage) + "half thought";
    const ReasoningSplit open = split_reasoning(cut, ThinkStart::Undecided, ChatDialect::MuseGlimmer);
    CHECK(!open.closed);
    CHECK_EQ(open.reasoning, std::string("half thought"));
    CHECK(open.content.empty());
}

TEST(muse_glimmer_commentary_and_parallel_atem_tool_calls) {
    const std::string call1 = atem_call("get_weather", {{"city", "Berlin"}, {"days", "3"}, {"units", "  metric \n"}});
    const std::string call2 = atem_call("ns.lookup", {{"query", "a & b"}, {"flags", R"(["x","y"])"},
                                                      {"opts", R"({"k":1})"}, {"verbose", "true"}, {"opt", "null"}});
    const std::string turn = mg_block("self", "Need weather and lookup.", false, false) +
                             mg_block("commentary", "Checking both now.", true, false) +
                             mg_block("get_weather", call1, true, false) +
                             mg_block("ns.lookup", call2, true, true);
    const ReasoningSplit s = split_reasoning(turn, ThinkStart::Undecided, ChatDialect::MuseGlimmer);
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("Need weather and lookup."));

    ToolSchemas schemas = {
        {"get_weather", {{"city", "string"}, {"days", "integer"}, {"units", "string"}}},
        {"ns.lookup", {{"query", "string"}, {"flags", "array"}, {"opts", "object"},
                       {"verbose", "boolean"}, {"opt", "integer"}}},
    };
    const ToolCallParse p = parse_tool_calls(s.content, ChatDialect::MuseGlimmer, &schemas);
    CHECK(!p.truncated);
    CHECK_EQ(p.content, std::string("Checking both now."));
    CHECK_EQ(p.calls.size(), size_t(2));
    CHECK_EQ(p.calls[0].name, std::string("get_weather"));
    const auto a0 = nlohmann::json::parse(p.calls[0].arguments);
    CHECK_EQ(a0["city"].get<std::string>(), std::string("Berlin"));
    CHECK_EQ(a0["days"].get<int>(), 3);
    // Spaces and trailing newline in ATEM string parameter values are NOT stripped.
    CHECK_EQ(a0["units"].get<std::string>(), std::string("  metric \n"));

    CHECK_EQ(p.calls[1].name, std::string("ns.lookup"));
    const auto a1 = nlohmann::json::parse(p.calls[1].arguments);
    CHECK_EQ(a1["query"].get<std::string>(), std::string("a & b"));
    CHECK(a1["flags"].is_array() && a1["flags"].size() == 2);
    CHECK(a1["opts"].is_object() && a1["opts"]["k"] == 1);
    CHECK(a1["verbose"].is_boolean() && a1["verbose"].get<bool>());
    CHECK(a1["opt"].is_null());
}

TEST(muse_glimmer_atem_xml_unescape_isolation_and_cut) {
    // Attribute entity unescaping + single-quoted attribute.
    const std::string escaped =
        std::string(markers::kAtemCallsOpen) + "\n" + std::string(markers::kAtemInvokeOpen) +
        " name='a&amp;b'>\n" + std::string(markers::kAtemParamOpen) + " name=\"k&lt;1&gt;\">val" +
        std::string(markers::kAtemParamClose) + "\n" +
        std::string(markers::kAtemInvokeClose) + "\n" + std::string(markers::kAtemCallsClose);
    const ToolCallParse pe = parse_tool_calls(escaped, ChatDialect::MuseGlimmer);
    CHECK_EQ(pe.calls.size(), size_t(1));
    CHECK_EQ(pe.calls[0].name, std::string("a&b"));
    CHECK_EQ(nlohmann::json::parse(pe.calls[0].arguments)["k<1>"].get<std::string>(), std::string("val"));

    // Cross-dialect isolation: ATEM not parsed by Qwen/Harmony/Neutral; Qwen not parsed by MuseGlimmer.
    CHECK(parse_tool_calls(escaped, ChatDialect::Qwen).calls.empty());
    CHECK(parse_tool_calls(escaped, ChatDialect::Harmony).calls.empty());
    CHECK(parse_tool_calls(escaped, ChatDialect::Neutral).calls.empty());
    const std::string qwen = std::string(tool_call_tags().open) + R"({"name":"f","arguments":{}})" +
                             std::string(tool_call_tags().close);
    CHECK(parse_tool_calls(qwen, ChatDialect::MuseGlimmer).calls.empty());

    // Stream hold-back helpers use ATEM opener/closer.
    CHECK_EQ(std::string(tool_call_open(ChatDialect::MuseGlimmer)), std::string(markers::kAtemCallsOpen));
    CHECK_EQ(std::string(tool_call_close(ChatDialect::MuseGlimmer)), std::string(markers::kAtemCallsClose));
    const std::string pref = "hello " + std::string(markers::kAtemCallsOpen).substr(0, 8);
    CHECK_EQ(tool_call_partial_hold(pref, ChatDialect::MuseGlimmer, tool_call_open(ChatDialect::MuseGlimmer)),
             size_t(8));

    // Cut handling: text keeps raw, cut_call emits incomplete call, cut_call_stop completes closed invoke.
    const std::string cut_mid =
        "pre " + std::string(markers::kAtemCallsOpen) + "\n" + std::string(markers::kAtemInvokeOpen) +
        " name=\"write_file\">\n" + std::string(markers::kAtemParamOpen) + " name=\"path\">a.txt" +
        std::string(markers::kAtemParamClose) + "\n" + std::string(markers::kAtemParamOpen) +
        " name=\"body\">hello world";
    const ToolCallParse pt = parse_tool_calls(cut_mid, ChatDialect::MuseGlimmer, nullptr, ParseEnd::text);
    CHECK(pt.truncated);
    CHECK(pt.calls.empty());
    CHECK_EQ(pt.content, cut_mid);

    const ToolCallParse pc = parse_tool_calls(cut_mid, ChatDialect::MuseGlimmer, nullptr, ParseEnd::cut_call);
    CHECK(pc.truncated);
    CHECK_EQ(pc.content, std::string("pre "));
    CHECK_EQ(pc.calls.size(), size_t(1));
    CHECK(pc.calls[0].incomplete);
    CHECK_EQ(pc.calls[0].name, std::string("write_file"));
    CHECK_EQ(pc.calls[0].arguments, std::string(R"({"path":"a.txt","body":"hello world)"));

    const std::string cut_wrapper =
        std::string(markers::kAtemCallsOpen) + "\n" + std::string(markers::kAtemInvokeOpen) +
        " name=\"ping\">\n" + std::string(markers::kAtemParamOpen) + " name=\"x\">1" +
        std::string(markers::kAtemParamClose) + "\n" + std::string(markers::kAtemInvokeClose);
    const ToolCallParse ps = parse_tool_calls(cut_wrapper, ChatDialect::MuseGlimmer, nullptr, ParseEnd::cut_call_stop);
    CHECK(!ps.truncated);
    CHECK_EQ(ps.calls.size(), size_t(1));
    CHECK(!ps.calls[0].incomplete);
    CHECK_EQ(ps.calls[0].name, std::string("ping"));
}
