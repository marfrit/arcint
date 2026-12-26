#include "core/toolcall.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "harness.h"

#include <nlohmann/json.hpp>

using namespace lgc;
using nlohmann::json;

TEST(toolcall_plain_text_survives_untouched) {
    const std::string text = "no tags here, just <angle> brackets";
    const auto        r    = parse_qwen_tool_calls(text);
    CHECK_EQ(r.content, text);
    CHECK(r.calls.empty());
    CHECK(!r.truncated);
}

TEST(toolcall_json_form) {
    const auto r = parse_qwen_tool_calls(
        "sure\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Kassel\"}}\n"
        "</tool_call>");

    CHECK_EQ(r.calls.size(), 1u);
    CHECK_EQ(r.calls[0].name, std::string("get_weather"));
    CHECK_EQ(r.calls[0].id, std::string("call_0"));
    CHECK_EQ(json::parse(r.calls[0].arguments)["city"].get<std::string>(), std::string("Kassel"));
    CHECK_EQ(r.content, std::string("sure\n"));
}

TEST(toolcall_json_form_with_string_arguments) {
    const auto r = parse_qwen_tool_calls(
        "<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call>");
    CHECK_EQ(r.calls.size(), 1u);
    CHECK_EQ(r.calls[0].arguments, std::string("{\"a\": 1}"));
}

TEST(toolcall_xml_form) {
    const auto r = parse_qwen_tool_calls(
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\nsrc/main.cpp\n</parameter>\n"
        "<parameter=line>\n42\n</parameter>\n"
        "</function>\n"
        "</tool_call>");

    CHECK_EQ(r.calls.size(), 1u);
    CHECK_EQ(r.calls[0].name, std::string("edit_file"));

    const json args = json::parse(r.calls[0].arguments);
    CHECK_EQ(args["path"].get<std::string>(), std::string("src/main.cpp"));
    // Without a declared schema every value stays a string: that is what the
    // wire format actually says.
    CHECK(args["line"].is_string());
    CHECK_EQ(args["line"].get<std::string>(), std::string("42"));
}

TEST(toolcall_xml_form_coerces_with_schema) {
    ToolSchemas schemas;
    schemas["edit_file"] = {{"line", "integer"}, {"dry_run", "boolean"}, {"tags", "array"}};

    const auto r = parse_qwen_tool_calls(
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=line>\n42\n</parameter>\n"
        "<parameter=dry_run>\ntrue\n</parameter>\n"
        "<parameter=tags>\n[\"a\",\"b\"]\n</parameter>\n"
        "</function>\n"
        "</tool_call>",
        &schemas);

    const json args = json::parse(r.calls[0].arguments);
    CHECK_EQ(args["line"].get<int>(), 42);
    CHECK_EQ(args["dry_run"].get<bool>(), true);
    CHECK(args["tags"].is_array());
    CHECK_EQ(args["tags"].size(), 2u);
}

TEST(toolcall_coercion_falls_back_to_string) {
    ToolSchemas schemas;
    schemas["f"] = {{"n", "integer"}};

    const auto r = parse_qwen_tool_calls(
        "<tool_call>\n<function=f>\n<parameter=n>\nnot-a-number\n</parameter>\n</function>\n"
        "</tool_call>",
        &schemas);

    const json args = json::parse(r.calls[0].arguments);
    CHECK(args["n"].is_string());
}

TEST(toolcall_multi_line_value_keeps_inner_newlines) {
    const auto r = parse_qwen_tool_calls(
        "<tool_call>\n<function=write>\n<parameter=body>\nline1\nline2\n</parameter>\n"
        "</function>\n</tool_call>");
    const json args = json::parse(r.calls[0].arguments);
    CHECK_EQ(args["body"].get<std::string>(), std::string("line1\nline2"));
}

TEST(toolcall_multiple_blocks_get_sequential_ids) {
    const auto r = parse_qwen_tool_calls(
        "a<tool_call>{\"name\":\"one\"}</tool_call>b<tool_call>{\"name\":\"two\"}</tool_call>c");

    CHECK_EQ(r.calls.size(), 2u);
    CHECK_EQ(r.calls[0].id, std::string("call_0"));
    CHECK_EQ(r.calls[1].id, std::string("call_1"));
    CHECK_EQ(r.calls[0].arguments, std::string("{}"));
    CHECK_EQ(r.content, std::string("abc"));
}

TEST(toolcall_unterminated_block_is_returned_verbatim) {
    const std::string text = "text before <tool_call>\n{\"name\": \"f\"";
    const auto        r    = parse_qwen_tool_calls(text);

    CHECK(r.truncated);
    CHECK(r.calls.empty());
    CHECK_EQ(r.content, text);
}

TEST(toolcall_unparseable_body_is_kept_in_content) {
    const std::string text = "<tool_call>\nnot json, not xml\n</tool_call>";
    const auto        r    = parse_qwen_tool_calls(text);

    CHECK(r.calls.empty());
    CHECK_EQ(r.content, text);
}

TEST(toolcall_content_is_the_exact_concatenation_of_the_gaps) {
    // The streaming path sends the text before the first block and later sends
    // parsed content as a plain suffix, which only works if content is the
    // untrimmed concatenation of the non-block segments.
    const std::string text = "  before  <tool_call>{\"name\":\"f\"}</tool_call>  after  ";
    const auto        r    = parse_qwen_tool_calls(text);
    CHECK_EQ(r.content, std::string("  before    after  "));
    CHECK_EQ(r.content.rfind("  before  ", 0), 0u);
}

// The call form Dory1.0-4B's template teaches (its own instruction text, example names kept): the Qwen
// coder's function/parameter blocks inside one tool_call pair, with a multi-line value. The Qwen dialect's
// parser takes it as it is, so the model needs no parser change.
TEST(toolcall_dory_template_example_parses_under_the_qwen_dialect) {
    const std::string text =
        "I will call it.\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n</function>\n</tool_call>";
    const auto r = parse_tool_calls(text, ChatDialect::Qwen);
    CHECK_EQ(r.calls.size(), 1u);
    CHECK_EQ(r.calls[0].name, std::string("example_function_name"));
    const json args = json::parse(r.calls[0].arguments);
    CHECK_EQ(args["example_parameter_1"].get<std::string>(), std::string("value_1"));
    CHECK_EQ(args["example_parameter_2"].get<std::string>(),
             std::string("This is the value for the second parameter\nthat can span\nmultiple lines"));
    CHECK_EQ(r.content, std::string("I will call it.\n"));
}

// `<` inside a value is data, not markup: a comparison, an inequality, markup
// and a value that ends in `<`. Only the parameter closer ends a value.
TEST(toolcall_values_keep_angle_brackets) {
    const std::string sql = "SELECT * FROM lines WHERE amount < 0.01 AND qty <> 0";
    const auto        r   = parse_qwen_tool_calls(
        "<tool_call>\n<function=run_query>\n<parameter=sql>\n" + sql + "\n</parameter>\n"
        "<parameter=html>\n<b>x</b>\n</parameter>\n<parameter=tail>\na <\n</parameter>\n</function>\n</tool_call>");
    CHECK_EQ(r.calls.size(), 1u);
    if (r.calls.size() != 1) return;
    const json args = json::parse(r.calls[0].arguments);
    CHECK_EQ(args["sql"].get<std::string>(), sql);
    CHECK_EQ(args["html"].get<std::string>(), std::string("<b>x</b>"));
    CHECK_EQ(args["tail"].get<std::string>(), std::string("a <"));
    CHECK_EQ(r.content, std::string(""));
    // the JSON form carries the same value
    const auto j = parse_qwen_tool_calls("<tool_call>\n{\"name\": \"run_query\", \"arguments\": {\"sql\": \"" + sql +
                                         "\"}}\n</tool_call>");
    CHECK_EQ(j.calls.size(), 1u);
    if (j.calls.size() == 1) CHECK_EQ(json::parse(j.calls[0].arguments)["sql"].get<std::string>(), sql);
}

// ---------------------------------------------- ids unique across turns (1.8.2)
// The parser numbers a turn's calls from call_0; the routes renumber them after
// the highest call_N in the request's history (next_call_index, number_calls).
namespace {

ToolCall named_call(const char* id) { return ToolCall{id, "read_file", "{}"}; }

ChatMessage tool_result(const char* id) {
    ChatMessage m;
    m.role         = "tool";
    m.tool_call_id = id;
    m.content      = "x";
    return m;
}

// user, an assistant turn calling call_0 and call_1, both results
ChatRequest two_call_history() {
    ChatRequest req;
    ChatMessage user;
    user.role    = "user";
    user.content = "read both";
    req.messages.push_back(user);
    ChatMessage a;
    a.role       = "assistant";
    a.tool_calls = {named_call("call_0"), named_call("call_1")};
    req.messages.push_back(a);
    req.messages.push_back(tool_result("call_0"));
    req.messages.push_back(tool_result("call_1"));
    return req;
}

std::vector<std::string> ids_of(const std::vector<ToolCall>& calls) {
    std::vector<std::string> out;
    for (const ToolCall& c : calls) out.push_back(c.id);
    return out;
}

const char* kTwoCalls =
    "<tool_call>{\"name\": \"read_file\", \"arguments\": {}}</tool_call>"
    "<tool_call>{\"name\": \"bash\", \"arguments\": {}}</tool_call>";

}  // namespace

// Mutation: next_call_index returning 0 (the 1.8.1 numbering) and the new calls
// are call_0, call_1 again.
TEST(toolcall_ids_follow_the_history) {
    const ChatRequest req = two_call_history();
    CHECK_EQ(next_call_index(req), 2u);
    ToolCallParse p = parse_qwen_tool_calls(kTwoCalls);
    CHECK(ids_of(p.calls) == (std::vector<std::string>{"call_0", "call_1"}));   // the parser's own
    number_calls(p.calls, next_call_index(req));
    CHECK(ids_of(p.calls) == (std::vector<std::string>{"call_2", "call_3"}));
    CHECK_EQ(p.calls[0].name, std::string("read_file"));   // only the ids move
    CHECK_EQ(p.calls[1].name, std::string("bash"));
}

TEST(toolcall_ids_without_history_start_at_zero) {
    ChatRequest req;
    ChatMessage user;
    user.role    = "user";
    user.content = "hi";
    req.messages.push_back(user);
    CHECK_EQ(next_call_index(req), 0u);
    CHECK_EQ(next_call_index(ChatRequest{}), 0u);
    ToolCallParse p = parse_qwen_tool_calls(kTwoCalls);
    number_calls(p.calls, next_call_index(req));
    CHECK(ids_of(p.calls) == (std::vector<std::string>{"call_0", "call_1"}));
}

// Only call_<decimal digits> counts; anything else is the client's own id.
TEST(toolcall_ids_ignore_foreign_ids) {
    ChatRequest req;
    ChatMessage a;
    a.role       = "assistant";
    a.tool_calls = {named_call("toolu_abc"), named_call("call_abc"), named_call("call_"),
                    named_call("call_-1"), named_call("call_+4"), named_call("call_ 3"),
                    named_call("call_3x"), named_call("Call_9"), named_call("xcall_9"),
                    named_call(""), named_call("call_99999999999999999999999999"),
                    named_call("call_18446744073709551615")};
    req.messages.push_back(a);
    req.messages.push_back(tool_result("toolu_abc"));
    CHECK_EQ(next_call_index(req), 0u);
    // a call_N among them still sets the offset
    req.messages[0].tool_calls.push_back(named_call("call_4"));
    CHECK_EQ(next_call_index(req), 5u);
}

// The highest N wins wherever it appears: out of order, in a later turn, or
// only as a tool message's tool_call_id (its call turn dropped by the client).
TEST(toolcall_ids_take_the_highest_anywhere) {
    ChatRequest req = two_call_history();
    ChatMessage a;
    a.role       = "assistant";
    a.tool_calls = {named_call("call_7"), named_call("call_5")};
    req.messages.push_back(a);
    CHECK_EQ(next_call_index(req), 8u);
    req.messages.push_back(tool_result("call_12"));
    CHECK_EQ(next_call_index(req), 13u);
    CHECK_EQ(next_call_index(req), 13u);   // deterministic: a pure function of the request
}

// --tool-call-cut item (DESIGN.md §3.7): parse_tool_calls with
// ParseEnd::cut_call turns a block that runs to the end of the text and whose
// function name is complete into the last call, incomplete, its arguments the
// generated prefix (the raw bytes for the JSON form, a synthesized prefix in
// generation order for the XML form); without a complete name the block stays
// content, as with ParseEnd::text. Red cases (ARCINT_TOOLCUT_RED): 1 the cut
// branch skipped, 2 a call minted from an incomplete name, 3 the closing brace
// always appended, 4 the brace not appended at the function closer, 11 the
// natural-stop rule skipped.
namespace {
std::string tc_open() { return std::string(tool_call_tags().open); }
std::string tc_close() { return std::string(tool_call_tags().close); }
ToolCallParse cut_parse(const std::string& text, const ToolSchemas* schemas = nullptr) {
    return parse_tool_calls(text, ChatDialect::Qwen, schemas, ParseEnd::cut_call);
}
std::string xml_param(const std::string& key, const std::string& value) {
    const ToolCallTags& t = tool_call_tags();
    return std::string(t.param_open) + key + ">\n" + value + "\n" + std::string(t.param_end) + "\n";
}
void check_same_parse(const ToolCallParse& a, const ToolCallParse& b) {
    CHECK_EQ(a.content, b.content);
    CHECK_EQ(a.truncated, b.truncated);
    CHECK_EQ(a.reject_reason, b.reject_reason);
    CHECK_EQ(a.calls.size(), b.calls.size());
    for (size_t i = 0; i < a.calls.size() && i < b.calls.size(); ++i) {
        CHECK_EQ(a.calls[i].id, b.calls[i].id);
        CHECK_EQ(a.calls[i].name, b.calls[i].name);
        CHECK_EQ(a.calls[i].arguments, b.calls[i].arguments);
        CHECK_EQ(a.calls[i].incomplete, b.calls[i].incomplete);
    }
}
}  // namespace

// T1a: the JSON form cut inside its arguments, after a complete call
TEST(toolcut_qwen_json_cut_in_the_arguments_is_the_last_call_incomplete) {
    const std::string done = tc_open() + "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n" + tc_close();
    const std::string text = "pre " + done + "mid " + tc_open() +
                             "\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"b.py\", \"content\": \"x = ";
    const ToolCallParse r = cut_parse(text);
    CHECK(r.truncated);
    CHECK_EQ(r.content, std::string("pre mid "));
    CHECK_EQ(r.calls.size(), 2u);
    if (r.calls.size() == 2u) {
        CHECK_EQ(r.calls[0].id, std::string("call_0"));
        CHECK_EQ(r.calls[0].name, std::string("read_file"));
        CHECK_EQ(r.calls[0].arguments, std::string("{\"path\":\"a\"}"));
        CHECK(!r.calls[0].incomplete);
        CHECK_EQ(r.calls[1].id, std::string("call_1"));
        CHECK_EQ(r.calls[1].name, std::string("write_file"));
        CHECK(r.calls[1].incomplete);
        // the raw bytes of the value from its first byte to the cut, trailing whitespace trimmed
        CHECK_EQ(r.calls[1].arguments, std::string("{\"path\": \"b.py\", \"content\": \"x ="));
        CHECK(!json::accept(r.calls[1].arguments));
    }
    // the twin of toolcall_unterminated_block_is_returned_verbatim: the name is
    // closed and no byte of the arguments was generated
    const ToolCallParse n = cut_parse("text before " + tc_open() + "\n{\"name\": \"f\"");
    CHECK(n.truncated);
    CHECK_EQ(n.content, std::string("text before "));
    CHECK_EQ(n.calls.size(), 1u);
    if (n.calls.size() == 1u) {
        CHECK_EQ(n.calls[0].name, std::string("f"));
        CHECK_EQ(n.calls[0].arguments, std::string(""));
        CHECK(n.calls[0].incomplete);
    }
    // the key of the arguments written, its value not yet
    const ToolCallParse k = cut_parse(tc_open() + "{\"name\": \"f\", \"argu");
    CHECK_EQ(k.calls.size(), 1u);
    if (k.calls.size() == 1u) CHECK_EQ(k.calls[0].arguments, std::string(""));
    // the arguments generated in full, the block's closer not: whole JSON, still incomplete
    const ToolCallParse w = cut_parse(tc_open() + "\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n" + tc_close().substr(0, 5));
    CHECK_EQ(w.content, std::string(""));
    CHECK_EQ(w.calls.size(), 1u);
    if (w.calls.size() == 1u) {
        CHECK(w.calls[0].incomplete);
        CHECK_EQ(w.calls[0].arguments, std::string("{\"a\": 1}"));
        CHECK(json::accept(w.calls[0].arguments));
    }
}

// T1b: no complete function name, no call: the text is today's
TEST(toolcut_qwen_without_a_complete_name_stays_text) {
    const ToolCallTags& t = tool_call_tags();
    const std::vector<std::string> tails = {"",
                                            "\n",
                                            "\n{\"na",
                                            "\n{\"name\": \"read_fi",
                                            "\n{\"arguments\": {}, \"name\": \"f\"",
                                            "\n" + std::string(t.fn_open),
                                            "\n" + std::string(t.fn_open) + "run_q"};
    for (const std::string& tail : tails) {
        const std::string text = "Let me.\n" + tc_open() + tail;
        for (ParseEnd end : {ParseEnd::cut_call, ParseEnd::cut_call_stop}) {
            const ToolCallParse r = parse_tool_calls(text, ChatDialect::Qwen, nullptr, end);
            CHECK(r.truncated);
            CHECK(r.calls.empty());
            CHECK_EQ(r.content, text);
        }
    }
}

// T1c: the XML form cut inside its parameters: the complete ones coerced, in
// generation order, the cut one a JSON string prefix without its closing quote
// (string or undeclared types) or omitted (other types), no closing brace
TEST(toolcut_qwen_xml_cut_parameters_in_generation_order) {
    const ToolCallTags& t = tool_call_tags();
    ToolSchemas schemas;
    schemas["write_file"] = {{"path", "string"}, {"content", "string"}, {"mode", "integer"}};
    const std::string head = tc_open() + "\n" + std::string(t.fn_open) + "write_file>\n";
    const std::string po(t.param_open);
    struct Row {
        std::string tail;
        std::string args;
    };
    const std::vector<Row> rows = {
        {xml_param("path", "a.py") + po + "content>\nx = ", "{\"path\":\"a.py\",\"content\":\"x = "},
        {xml_param("path", "a.py") + po + "mode>\n4", "{\"path\":\"a.py\""},
        {xml_param("mode", "4") + xml_param("path", "a.py") + po + "content>\nab", "{\"mode\":4,\"path\":\"a.py\",\"content\":\"ab"},
        {xml_param("path", "a.py") + po + "content>\ncaf\xc3", "{\"path\":\"a.py\",\"content\":\"caf"},
        {po + "content>\nx = \"a\"\\\nb", "{\"content\":\"x = \\\"a\\\"\\\\\\nb"},
        {xml_param("path", "a.py") + po + "cont", "{\"path\":\"a.py\""},
        {xml_param("path", "a.py") + po + "content>\n", "{\"path\":\"a.py\",\"content\":\""},
        {"", "{"},
    };
    for (const Row& row : rows) {
        const ToolCallParse r = cut_parse("ok\n" + head + row.tail, &schemas);
        CHECK(r.truncated);
        CHECK_EQ(r.content, std::string("ok\n"));
        CHECK_EQ(r.calls.size(), 1u);
        if (r.calls.size() != 1u) continue;
        CHECK_EQ(r.calls[0].name, std::string("write_file"));
        CHECK(r.calls[0].incomplete);
        CHECK_EQ(r.calls[0].arguments, row.args);
        CHECK(!json::accept(r.calls[0].arguments));
    }
    // without schemas every parameter is a string
    const ToolCallParse u = cut_parse(head + xml_param("path", "a.py") + po + "mode>\n4");
    CHECK_EQ(u.calls.size(), 1u);
    if (u.calls.size() == 1u) CHECK_EQ(u.calls[0].arguments, std::string("{\"path\":\"a.py\",\"mode\":\"4"));
}

// T1e: what the model wrote after a function name it had already completed is
// the turn's prose, not the call's arguments. The call keeps its name and its
// incomplete mark; its arguments hold the bytes of the parameters only (the
// prefix of an object that no parameter ever filled is "{").
TEST(toolcut_qwen_prose_after_the_opener_is_content_not_arguments) {
    const ToolCallTags& t   = tool_call_tags();
    const std::string   head = "Let me.\n" + tc_open() + "\n" + std::string(t.fn_open) + "read_file>\n";
    // nothing but prose was generated: it is the answer, and the call carries
    // none of it
    const ToolCallParse r = cut_parse(head + "I will read the file now.\n");
    CHECK(r.truncated);
    CHECK_EQ(r.content, std::string("Let me.\nI will read the file now."));
    CHECK_EQ(r.calls.size(), 1u);
    if (r.calls.size() == 1u) {
        CHECK_EQ(r.calls[0].name, std::string("read_file"));
        CHECK(r.calls[0].incomplete);
        CHECK_EQ(r.calls[0].arguments, std::string("{"));
        CHECK(r.calls[0].arguments.find("read the file") == std::string::npos);
    }
    // the same at a natural stop whose function block never closed
    const ToolCallParse s = parse_tool_calls(head + "I will read the file now.\n", ChatDialect::Qwen, nullptr,
                                             ParseEnd::cut_call_stop);
    CHECK_EQ(s.content, std::string("Let me.\nI will read the file now."));
    CHECK_EQ(s.calls.size(), 1u);
    if (s.calls.size() == 1u) CHECK(s.calls[0].incomplete);
    // prose before and after a complete parameter: both runs are content, the
    // parameter alone is the arguments
    const ToolCallParse p = cut_parse(head + "Reading it.\n" + xml_param("path", "a.py") + " then the cut");
    CHECK_EQ(p.content, std::string("Let me.\nReading it. then the cut"));
    CHECK_EQ(p.calls.size(), 1u);
    if (p.calls.size() == 1u) {
        CHECK_EQ(p.calls[0].arguments, std::string("{\"path\":\"a.py\""));
        CHECK(p.calls[0].arguments.find("Reading it") == std::string::npos);
    }
    // a part of a parameter or of the function closer is markup being
    // generated, not prose: it goes nowhere, and the block reads as it does
    // with nothing generated at all (T1c's last row)
    for (const char* partial : {"<paramet", "</funct", "<par"}) {
        const ToolCallParse m = cut_parse(head + partial);
        CHECK_EQ(m.content, std::string("Let me.\n"));
        CHECK_EQ(m.calls.size(), 1u);
        if (m.calls.size() == 1u) CHECK_EQ(m.calls[0].arguments, std::string("{"));
    }
}

// T1d: the function closer generated, the wrapper's closer not. Cut by the
// budget: an incomplete call whose arguments are closed and equal the complete
// call's as an object. At a natural stop: the complete call, today's bytes.
TEST(toolcut_qwen_xml_function_closer_closes_the_arguments) {
    const ToolCallTags& t = tool_call_tags();
    ToolSchemas schemas;
    schemas["write_file"] = {{"path", "string"}, {"mode", "integer"}};
    const std::string text = "ok\n" + tc_open() + "\n" + std::string(t.fn_open) + "write_file>\n" +
                             xml_param("path", "a.py") + xml_param("mode", "4") + std::string(t.fn_close) + "\n";
    const ToolCallParse whole = parse_tool_calls(text + tc_close(), ChatDialect::Qwen, &schemas);
    CHECK_EQ(whole.calls.size(), 1u);
    if (whole.calls.size() != 1u) return;
    CHECK_EQ(whole.calls[0].arguments, std::string("{\"mode\":4,\"path\":\"a.py\"}"));
    const ToolCallParse c = cut_parse(text, &schemas);
    CHECK(c.truncated);
    CHECK_EQ(c.content, std::string("ok\n"));
    CHECK_EQ(c.calls.size(), 1u);
    if (c.calls.size() == 1u) {
        CHECK(c.calls[0].incomplete);
        CHECK_EQ(c.calls[0].arguments, std::string("{\"path\":\"a.py\",\"mode\":4}"));
        CHECK(json::accept(c.calls[0].arguments));
        if (json::accept(c.calls[0].arguments))
            CHECK(json::parse(c.calls[0].arguments) == json::parse(whole.calls[0].arguments));
    }
    const ToolCallParse s = parse_tool_calls(text, ChatDialect::Qwen, &schemas, ParseEnd::cut_call_stop);
    CHECK(!s.truncated);   // a whole call: no block is left unterminated
    CHECK_EQ(s.content, std::string("ok\n"));
    CHECK_EQ(s.calls.size(), 1u);
    if (s.calls.size() == 1u) {
        CHECK(!s.calls[0].incomplete);
        CHECK_EQ(s.calls[0].arguments, whole.calls[0].arguments);
    }
}

// T1h: the closer of the cut block is markup, not data. Any non-empty prefix
// of the wrapper's closer at the end of the turn drops from the generated
// bytes the same way the exact closer bounds a closed block's body.
TEST(toolcut_qwen_any_prefix_of_the_closer_is_cut_markup) {
    const std::string json_head = tc_open() + "\n{\"name\": \"f\", \"arguments\": {\"path\": \"a";
    const std::string want = "{\"path\": \"a";
    for (size_t n = 1; n < tc_close().size(); ++n) {
        const ToolCallParse r = cut_parse(json_head + tc_close().substr(0, n));
        CHECK(r.truncated);
        CHECK_EQ(r.content, std::string(""));
        CHECK_EQ(r.calls.size(), 1u);
        if (r.calls.size() != 1u) continue;
        CHECK_EQ(r.calls[0].arguments, want);
        CHECK(r.calls[0].incomplete);
    }
    // the XML form too: a complete parameter, then the cut markup
    const ToolCallTags& t = tool_call_tags();
    const std::string xml_head =
        tc_open() + "\n" + std::string(t.fn_open) + "f>\n" + xml_param("path", "a.py");
    for (size_t n = 1; n < tc_close().size(); ++n) {
        const ToolCallParse r = cut_parse(xml_head + tc_close().substr(0, n));
        CHECK_EQ(r.calls.size(), 1u);
        if (r.calls.size() != 1u) continue;
        CHECK_EQ(r.calls[0].arguments, std::string("{\"path\":\"a.py\""));
    }
    // a real '<' that starts no tag is the model's byte and stays
    const ToolCallParse lt = cut_parse(json_head + " < ");
    CHECK_EQ(lt.calls.size(), 1u);
    if (lt.calls.size() == 1u) CHECK_EQ(lt.calls[0].arguments, std::string("{\"path\": \"a <"));
}

// T1i: Gemma 4's vocabulary holds both Qwen tag spellings and '<' starts both
// of its own markers: a turn that ends on '<' is ambiguous about which block
// was closing, so the block stays content there, as it does today.
TEST(toolcut_gemma_a_bare_angle_bracket_stays_content) {
    const std::string text = "sure\n" + std::string(markers::kGemmaToolOpen) + "call:f{\"path\": \"a\"<";
    for (ParseEnd end : {ParseEnd::cut_call, ParseEnd::cut_call_stop}) {
        const ToolCallParse r = parse_tool_calls(text, ChatDialect::Gemma4, nullptr, end);
        CHECK(r.truncated);
        CHECK(r.calls.empty());
        CHECK_EQ(r.content, text);
    }
    // bytes that can only be the start of Qwen's closer are cut markup even in
    // the Gemma form: the name and the value stop before them
    const ToolCallParse c = parse_tool_calls(std::string(markers::kGemmaToolOpen) + "call:f{\"path\": \"a<to",
                                             ChatDialect::Gemma4, nullptr, ParseEnd::cut_call);
    CHECK_EQ(c.calls.size(), 1u);
    if (c.calls.size() == 1u) {
        CHECK(c.calls[0].incomplete);
        CHECK_EQ(c.calls[0].name, std::string("f"));
    }
}

// T1g: a text without a cut parses the same in every mode (a tripwire)
TEST(toolcut_qwen_parse_without_a_cut_is_the_same_in_every_mode) {
    const ToolCallTags& t = tool_call_tags();
    ToolSchemas schemas;
    schemas["write_file"] = {{"path", "string"}, {"mode", "integer"}};
    const std::string json_call = tc_open() + "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n" + tc_close();
    const std::string xml_call = tc_open() + "\n" + std::string(t.fn_open) + "write_file>\n" + xml_param("path", "a.py") +
                                 xml_param("mode", "4") + std::string(t.fn_close) + "\n" + tc_close();
    const std::vector<std::string> texts = {
        "no tags here, just <angle> brackets",
        "sure\n" + json_call,
        "a" + json_call + "b" + xml_call + "c",
        tc_open() + "\nnot json, not xml\n" + tc_close() + " after",
        tc_open() + "{\"name\":\"one\"}" + tc_close(),
    };
    for (const std::string& text : texts) {
        const ToolCallParse base = parse_tool_calls(text, ChatDialect::Qwen, &schemas, ParseEnd::text);
        for (ParseEnd end : {ParseEnd::cut_call, ParseEnd::cut_call_stop})
            check_same_parse(parse_tool_calls(text, ChatDialect::Qwen, &schemas, end), base);
    }
}

// --- The dialect dispatch (Harmony) ------------------------------------------
//
// Each dialect reads its own form and nothing else: the dispatch reaches the
// Harmony parser for Harmony and stays on the old forms for every other
// dialect, so a Qwen model cannot pick up Harmony framing and a Harmony model
// cannot be answered by Qwen's tags. The fixture is assembled from the marker
// table, as every test fixture is.
namespace {

std::string harmony_call_turn() {
    using namespace lgc::markers;
    return std::string(kHarmonyStart) + "assistant" + std::string(kHarmonyChannel) + "commentary" +
           " " + std::string(kHarmonyFunctions) + "get_weather" + " " + std::string(kHarmonyConstrain) +
           "json" + std::string(kHarmonyMessage) + "{\"city\":\"Berlin\"}" + std::string(kHarmonyEnd);
}

}  // namespace

TEST(toolcall_harmony_framing_is_no_call_under_the_other_dialects) {
    const std::string turn = harmony_call_turn();
    const lgc::ToolSchemas schemas = {{"get_weather", {{"city", "string"}}}};
    for (const ChatDialect::Kind kind : {ChatDialect::Qwen, ChatDialect::Extended, ChatDialect::Gemma4,
                                         ChatDialect::Inkling, ChatDialect::Neutral}) {
        const ToolCallParse p = parse_tool_calls(turn, ChatDialect(kind), &schemas);
        CHECK_EQ(p.calls.size(), 0u);
        CHECK(!p.truncated);
        CHECK_EQ(p.content, turn);   // the model's text, byte for byte
    }
    // ...and the same bytes are one call under Harmony.
    const ToolCallParse h = parse_tool_calls(turn, ChatDialect::Harmony, &schemas);
    CHECK_EQ(h.calls.size(), 1u);
    CHECK_EQ(h.calls[0].name, std::string("get_weather"));
    CHECK(!h.truncated);
}

TEST(toolcall_qwen_form_is_no_call_under_harmony) {
    const std::string qwen = "sure\n<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": 1}}</tool_call>";
    const ToolCallParse p = parse_tool_calls(qwen, ChatDialect::Harmony);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK_EQ(p.content, qwen);
    const ToolCallParse q = parse_tool_calls(qwen, ChatDialect::Qwen);
    CHECK_EQ(q.calls.size(), 1u);
}

TEST(toolcall_harmony_anchor_and_closer) {
    using namespace lgc::markers;
    CHECK_EQ(std::string(tool_call_open(ChatDialect::Harmony)), std::string(kHarmonyFunctions));
    CHECK_EQ(std::string(tool_call_close(ChatDialect::Harmony)), std::string(kHarmonyEnd));
    // The other dialects keep their own pair: nothing here moved for them.
    CHECK_EQ(std::string(tool_call_open(ChatDialect::Qwen)), std::string(tool_call_tags().open));
    CHECK_EQ(std::string(tool_call_close(ChatDialect::Extended)), std::string(tool_call_tags().close));
    CHECK_EQ(std::string(tool_call_open(ChatDialect::Gemma4)), std::string(lgc::markers::kGemmaToolOpen));
    CHECK_EQ(std::string(tool_call_close(ChatDialect::Neutral)), std::string());
}

// --- --tool-call-cut in the Harmony form (DESIGN-190, the 1.9.1 rule) --------
//
// A Harmony call block that runs to the end of the turn is cut markup around the
// arguments object exactly like the other dialects' blocks: `ParseEnd::text`
// keeps today's reject with the turn's bytes verbatim, item mode emits the call
// incomplete, its `arguments` the object bytes the model generated. Nothing here
// copies the pre-1.9.1 scan: the object bounds come from the same balanced walk.
namespace {

std::string hturn(const std::string& name, const std::string& body) {
    using namespace lgc::markers;
    return std::string(kHarmonyStart) + "assistant" + std::string(kHarmonyChannel) + "commentary " +
           std::string(kHarmonyFunctions) + name + " " + std::string(kHarmonyMessage) + body;
}

ToolCallParse hcut(const std::string& text, const ToolSchemas* schemas = nullptr) {
    return parse_tool_calls(text, ChatDialect::Harmony, schemas, ParseEnd::cut_call);
}

}  // namespace

TEST(toolcut_harmony_cut_mid_object_keeps_the_earlier_calls) {
    using namespace lgc::markers;
    const ToolSchemas schemas = {{"get_weather", {{"city", "string"}}}, {"lookup", {{"q", "string"}}}};
    const std::string done = hturn("get_weather", "{\"city\":\"Berlin\"}") + std::string(kHarmonyEnd);
    const std::string text = "We need.\n" + done + hturn("lookup", "{\"q\":\"Ber");
    const ToolCallParse text_mode = parse_tool_calls(text, ChatDialect::Harmony, &schemas);
    CHECK(text_mode.truncated);
    CHECK_EQ(text_mode.calls.size(), 1u);
    CHECK(text_mode.reject_reason.find("never closes") != std::string::npos);
    CHECK(text_mode.content.find("{\"q\":\"Ber") != std::string::npos);   // the verbatim tail
    const ToolCallParse r = hcut(text, &schemas);
    CHECK(r.truncated);
    CHECK(r.reject_reason.empty());
    CHECK_EQ(r.content, std::string("We need.\n"));
    CHECK_EQ(r.calls.size(), 2u);
    if (r.calls.size() == 2u) {
        CHECK(!r.calls[0].incomplete);
        CHECK_EQ(r.calls[0].name, std::string("get_weather"));
        CHECK_EQ(r.calls[0].arguments, std::string("{\"city\":\"Berlin\"}"));
        CHECK(r.calls[1].incomplete);
        CHECK_EQ(r.calls[1].name, std::string("lookup"));
        CHECK_EQ(r.calls[1].arguments, std::string("{\"q\":\"Ber"));
        CHECK(!json::accept(r.calls[1].arguments));
    }
    // an open string at the cut is the same call: the raw prefix, no quoting added
    const ToolCallParse s = hcut("x " + hturn("lookup", "{\"q\":\"Ber"));
    CHECK_EQ(s.calls.size(), 1u);
    if (s.calls.size() == 1u) {
        CHECK_EQ(s.calls[0].arguments, std::string("{\"q\":\"Ber"));
        CHECK(s.calls[0].incomplete);
    }
}

TEST(toolcut_harmony_turn_cut_after_a_whole_object_is_still_the_call) {
    const ToolSchemas schemas = {{"get_weather", {{"city", "string"}}}};
    const std::string text = "We need.\n" + hturn("get_weather", "{\"city\":\"Berlin\"}");
    // text mode: a whole call, the inherited rule - losing a finished call is worse
    const ToolCallParse t = parse_tool_calls(text, ChatDialect::Harmony, &schemas);
    CHECK(!t.truncated);
    CHECK_EQ(t.calls.size(), 1u);
    if (t.calls.size() == 1u) CHECK(!t.calls[0].incomplete);
    // item mode: the block never reached its closer, so the call is incomplete
    const ToolCallParse r = hcut(text, &schemas);
    CHECK(r.truncated);
    CHECK_EQ(r.content, std::string("We need.\n"));
    CHECK_EQ(r.calls.size(), 1u);
    if (r.calls.size() == 1u) {
        CHECK(r.calls[0].incomplete);
        CHECK_EQ(r.calls[0].arguments, std::string("{\"city\":\"Berlin\"}"));
        CHECK(json::accept(r.calls[0].arguments));
    }
}

TEST(toolcut_harmony_a_closer_prefix_at_the_end_is_cut_markup) {
    using namespace lgc::markers;
    const ToolSchemas schemas = {{"get_weather", {{"city", "string"}}}};
    const std::string head = "We need.\n" + hturn("get_weather", "{\"city\":\"Berlin\"}");
    for (const std::string_view close : {markers::kHarmonyEnd, markers::kHarmonyCall})
        for (size_t n = 1; n < close.size(); ++n) {
            const std::string text = head + std::string(close.substr(0, n));
            // text mode keeps today's reject: unknown trailing bytes after the object
            const ToolCallParse t = parse_tool_calls(text, ChatDialect::Harmony, &schemas);
            CHECK(t.truncated);
            CHECK_EQ(t.calls.size(), 0u);
            CHECK(t.reject_reason.find("after the arguments object") != std::string::npos);
            // item mode: the object is whole, the bytes are the block's own cut markup
            const ToolCallParse r = hcut(text, &schemas);
            CHECK(r.truncated);
            CHECK_EQ(r.content, std::string("We need.\n"));
            CHECK_EQ(r.calls.size(), 1u);
            if (r.calls.size() == 1u) {
                CHECK(r.calls[0].incomplete);
                CHECK_EQ(r.calls[0].arguments, std::string("{\"city\":\"Berlin\"}"));
            }
        }
}

// ---- Dory 2.0 tool calls: the bracketed kDory2ToolCalls name kDory2Args form ----
//
// The template teaches the Qwen3-Coder XML form (above, parsed the same way under
// ChatDialect::Dory2); the vocabulary also carries kDory2ToolCalls as one special
// token (id 9), so a model may call in the bracketed form
// kDory2ToolCallsNAMEkDory2Args{...}. Both forms are parsed under Dory2, in text
// order, and a turn may mix them. Markers come from core/markers.h.
namespace {

ChatDialect dory2_d() { return ChatDialect(ChatDialect::Dory2); }
std::string d2_open() { return std::string(markers::kDory2ToolCalls); }
std::string d2_args() { return std::string(markers::kDory2Args); }

}  // namespace

TEST(toolcall_dory2_bracketed_single_call) {
    const std::string text =
        "I will look it up.\n" + d2_open() + "get_weather" + d2_args() + "{\"city\": \"Kassel\"}";
    const auto r = parse_tool_calls(text, dory2_d());
    CHECK_EQ(r.calls.size(), 1u);
    if (r.calls.size() != 1u) return;
    CHECK_EQ(r.calls[0].name, std::string("get_weather"));
    CHECK_EQ(r.calls[0].id, std::string("call_0"));
    CHECK_EQ(json::parse(r.calls[0].arguments)["city"].get<std::string>(), std::string("Kassel"));
    CHECK_EQ(r.content, std::string("I will look it up.\n"));
    CHECK(!r.truncated);
    // spaces around the name and before the object are layout, not the name
    const auto sp = parse_tool_calls(d2_open() + "  run_query \n" + d2_args() + "  {\"sql\":\"x\"}\n", dory2_d());
    CHECK_EQ(sp.calls.size(), 1u);
    if (sp.calls.size() == 1u) {
        CHECK_EQ(sp.calls[0].name, std::string("run_query"));
        CHECK_EQ(json::parse(sp.calls[0].arguments)["sql"].get<std::string>(), std::string("x"));
    }
}

TEST(toolcall_dory2_bracketed_multi_calls_and_mixed_xml) {
    // two bracketed calls back to back, no separator; then a bracketed and an XML
    const std::string multi =
        d2_open() + "f" + d2_args() + "{\"a\":1}" +
        d2_open() + "g" + d2_args() + "{\"b\":2}";
    const auto r = parse_tool_calls(multi, dory2_d());
    CHECK_EQ(r.calls.size(), 2u);
    if (r.calls.size() == 2u) {
        CHECK_EQ(r.calls[0].id, std::string("call_0"));
        CHECK_EQ(r.calls[1].id, std::string("call_1"));
        CHECK_EQ(r.calls[0].name, std::string("f"));
        CHECK_EQ(r.calls[1].name, std::string("g"));
    }
    CHECK_EQ(r.content, std::string(""));

    const std::string xml = std::string(tool_call_tags().open) + "\n<function=h>\n</function>\n" +
                            std::string(tool_call_tags().close);
    const std::string mixed = "pre " + d2_open() + "f" + d2_args() + "{\"a\":1}" + " mid " + xml + " post";
    const auto m = parse_tool_calls(mixed, dory2_d());
    CHECK_EQ(m.calls.size(), 2u);
    if (m.calls.size() == 2u) {
        CHECK_EQ(m.calls[0].name, std::string("f"));
        CHECK_EQ(m.calls[1].name, std::string("h"));
    }
    CHECK_EQ(m.content, std::string("pre  mid  post"));
}

TEST(toolcall_dory2_bracketed_malformed_blocks_stay_content) {
    // no args marker at all: truncated, the raw block back in the content
    {
        const std::string text = "hi " + d2_open() + "get_weather";
        const auto r = parse_tool_calls(text, dory2_d());
        CHECK(r.truncated);
        CHECK(r.calls.empty());
        CHECK_EQ(r.content, text);
        CHECK(!r.reject_reason.empty());
    }
    // no name
    {
        const std::string text = d2_open() + d2_args() + "{\"a\":1}";
        const auto r = parse_tool_calls(text, dory2_d());
        CHECK(r.truncated);
        CHECK(r.calls.empty());
        CHECK_EQ(r.content, text);
        CHECK(r.reject_reason.find("names no function") != std::string::npos);
    }
    // arguments not an object (array)
    {
        const std::string text = d2_open() + "f" + d2_args() + "[1,2]";
        const auto r = parse_tool_calls(text, dory2_d());
        CHECK(r.truncated);
        CHECK(r.calls.empty());
        CHECK_EQ(r.content, text);
        CHECK(r.reject_reason.find("open with no '{'") != std::string::npos);
    }
    // a second opener before the first one's args marker does not lend its args to it
    {
        const std::string text = d2_open() + "bad" + d2_open() + "f" + d2_args() + "{\"a\":1}";
        const auto r = parse_tool_calls(text, dory2_d());
        CHECK(r.truncated);
        CHECK(r.calls.empty());
        CHECK_EQ(r.content, text);
    }
    // malformed JSON: the offset names the failing byte (a raw TAB inside a string)
    {
        const std::string head = d2_open() + "f" + d2_args() + "{\"a\":\"";
        const std::string text = head + "\t" + "\"}";
        const auto r = parse_tool_calls(text, dory2_d());
        CHECK(r.truncated);
        CHECK(r.calls.empty());
        CHECK(r.reject_reason.rfind("JSON parse error: ", 0) == 0);
        CHECK(r.reject_offset != std::string::npos && r.reject_offset < text.size() && text[r.reject_offset] == '\t');
    }
    // an unclosed object in text mode is raw content with the reason; in item mode
    // the call is minted incomplete with the generated prefix
    {
        const std::string text = d2_open() + "f" + d2_args() + "{\"city\":\"Kas";
        const auto raw = parse_tool_calls(text, dory2_d(), nullptr, ParseEnd::text);
        CHECK(raw.truncated);
        CHECK(raw.calls.empty());
        CHECK_EQ(raw.content, text);
        CHECK(raw.reject_reason.find("never closes") != std::string::npos);
        const auto cut = parse_tool_calls(text, dory2_d(), nullptr, ParseEnd::cut_call);
        CHECK(cut.truncated);
        CHECK_EQ(cut.calls.size(), 1u);
        if (cut.calls.size() == 1u) {
            CHECK(cut.calls[0].incomplete);
            CHECK_EQ(cut.calls[0].name, std::string("f"));
            CHECK_EQ(cut.calls[0].arguments, std::string("{\"city\":\"Kas"));
        }
        CHECK_EQ(cut.content, std::string(""));
    }
    // a turn stop right after a complete object is a whole call, never incomplete
    {
        const std::string text = d2_open() + "f" + d2_args() + "{\"a\":1}";
        const auto stop = parse_tool_calls(text, dory2_d(), nullptr, ParseEnd::cut_call_stop);
        CHECK(!stop.truncated);
        CHECK_EQ(stop.calls.size(), 1u);
        if (stop.calls.size() == 1u) CHECK(!stop.calls[0].incomplete);
    }
    // cut before the args marker: name complete (partial args marker at the tail
    // is markup being generated), call minted incomplete
    {
        const std::string text = d2_open() + "get_we" + d2_args().substr(0, 4);
        const auto cut = parse_tool_calls(text, dory2_d(), nullptr, ParseEnd::cut_call);
        CHECK(cut.truncated);
        CHECK_EQ(cut.calls.size(), 1u);
        if (cut.calls.size() == 1u) {
            CHECK(cut.calls[0].incomplete);
            CHECK_EQ(cut.calls[0].name, std::string("get_we"));
            CHECK(cut.calls[0].arguments.empty());
        }
        // with no name at all it stays content
        const std::string empty = d2_open() + d2_args().substr(0, 4);
        const auto none = parse_tool_calls(empty, dory2_d(), nullptr, ParseEnd::cut_call);
        CHECK(none.calls.empty());
        CHECK_EQ(none.content, empty);
    }
}

TEST(toolcall_dory2_bracketed_streaming_hold_points) {
    // the streaming hold-back must stop at the bracketed opener too: a client must
    // not see the call's framing in content deltas, and a split opener is held
    const std::string open = std::string(tool_call_open(dory2_d()));
    CHECK_EQ(open, std::string(tool_call_tags().open));
    CHECK_EQ(std::string(tool_call_close(dory2_d())), std::string(tool_call_tags().close));
    CHECK_EQ(tool_call_scan_overlap(dory2_d(), open), std::size_t(11));   // max(11,12) - 1
    const std::string before = "answer text then " + d2_open() + "f" + d2_args() + "{\"a\":1}";
    const size_t h = tool_call_hold_point(before, 0, dory2_d(), open);
    CHECK_EQ(h, before.find(d2_open()));
    // earliest of the two markers wins
    const std::string xmlfirst = std::string(tool_call_tags().open) + "\n<function=f>";
    CHECK_EQ(tool_call_hold_point(xmlfirst, 0, dory2_d(), open), size_t(0));
    const std::string bracketfirst = d2_open() + "f" + d2_args() + "{}" + std::string(tool_call_tags().open);
    CHECK_EQ(tool_call_hold_point(bracketfirst, 0, dory2_d(), open), size_t(0));
    // partial tails of either marker are held; ordinary text is not
    CHECK_EQ(tool_call_partial_hold("hello " + d2_open().substr(0, 5), dory2_d(), open), size_t(5));
    CHECK_EQ(tool_call_partial_hold("hello " + open.substr(0, 4), dory2_d(), open), size_t(4));
    CHECK_EQ(tool_call_partial_hold("ordinary answer", dory2_d(), open), size_t(0));
    // an HTML tag that is not a marker tail is sent as it is
    CHECK_EQ(tool_call_partial_hold("use <b>bold</b>", dory2_d(), open), size_t(0));
}
