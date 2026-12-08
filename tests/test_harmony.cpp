#include "api/handlers.h"
#include "config.h"
#include "core/admission.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "exec/backend.h"
#include "harness.h"

#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace lgc;

// GPT-OSS's Harmony dialect. Device-free: no model, no vocabulary. The load-time half is
// the template probe, the architecture row and the dialect's own answers; the split is the
// framed-block machine of the reasoning package. The call parser (toolcall) and the served
// round trip are later packages and have no cell here. The template and the answer text
// below are assembled from the marker table, so this file does not spell a marker itself.
namespace {

// The single-token id of the closer in the o200k vocabulary. Only its identity matters to
// these cells: the id path decides a block by that id and never looks at the text.
constexpr int kEndId = 200003;

// One channel block, as the model writes it: [the turn header] the channel marker, the
// channel name, what rides on it (a recipient, a reply type), the content marker, the body,
// the closer. `repeat_header` is false for the first block, whose header the prompt already
// wrote and whose channel marker the model opens the answer with.
std::string hm_block(std::string_view channel, std::string_view body, std::string_view on_channel = {},
                     bool repeat_header = true) {
    std::string s;
    if (repeat_header) {
        s += markers::kHarmonyStart;
        s += "assistant";
    }
    s += markers::kHarmonyChannel;
    s += channel;
    s += on_channel;
    s += markers::kHarmonyMessage;
    s += body;
    s += markers::kHarmonyEnd;
    return s;
}
std::string hm_analysis(std::string_view body, bool repeat_header = true) {
    return hm_block(markers::kHarmonyChannelAnalysis, body, {}, repeat_header);
}
std::string hm_final(std::string_view body) {
    return hm_block(markers::kHarmonyChannelFinal, body);
}

// A template in Harmony's shape: a turn header, the channel opener with an
// analysis or final name, a content opener and the closer. The GGUF's own
// template (the artifact) writes exactly this framing; it is not shipped here.
std::string harmony_template(std::string_view channel) {
    std::string src = "{%- for message in messages -%}";
    src += std::string(markers::kHarmonyStart);
    src += "{{ message.role }}";
    src += std::string(markers::kHarmonyChannel);
    src += std::string(channel);
    src += std::string(markers::kHarmonyMessage);
    src += "{{ message.content }}";
    src += std::string(markers::kHarmonyEnd);
    src += "{%- endfor -%}";
    return src;
}

}  // namespace

TEST(harmony_template_probes_harmony) {
    for (const std::string_view channel : {markers::kHarmonyChannelAnalysis, markers::kHarmonyChannelFinal}) {
        const std::string src = harmony_template(channel);
        CHECK(is_harmony_template(src));
        // The template decides the dialect on a "runs" unit the table does not name...
        CHECK(dialect_from_template(src, ChatDialect(ChatDialect::Neutral)) == ChatDialect::Harmony);
        // ...and the served template wins over a named model's table answer.
        CHECK(dialect_from_template(src, ChatDialect::Gemma4).harmony());
        CHECK(dialect_from_template(src, ChatDialect::Qwen).harmony());
    }
}

TEST(harmony_probe_needs_the_header_the_channel_and_a_channel_name) {
    // The channel opener alone is not Harmony's framing: a template that renders
    // the word in a sentence stays whatever the table said.
    std::string channel_only = "{%- if x -%}";
    channel_only += std::string(markers::kHarmonyChannel);
    channel_only += "commentary";
    channel_only += "{%- endif -%}";
    CHECK(!is_harmony_template(channel_only));
    CHECK(dialect_from_template(channel_only, ChatDialect(ChatDialect::Neutral)).neutral());

    // Header and channel opener but neither channel name: no framing.
    std::string no_name = std::string(markers::kHarmonyStart) + "assistant" +
                          std::string(markers::kHarmonyChannel) + "commentary" +
                          std::string(markers::kHarmonyMessage);
    CHECK(!is_harmony_template(no_name));
    CHECK(dialect_from_template(no_name, ChatDialect(ChatDialect::Neutral)).neutral());

    CHECK(!is_harmony_template("plain"));
    CHECK(!is_harmony_template(""));
}

TEST(harmony_probe_leaves_the_other_templates_alone) {
    // The Qwen call form is not Harmony: a neutral fallback still becomes Qwen,
    // and a Qwen-family table answer still keeps Qwen.
    const std::string qwen_form = std::string(tool_call_open(ChatDialect(ChatDialect::Qwen)));
    CHECK(!is_harmony_template(qwen_form));
    CHECK(dialect_from_template(qwen_form, ChatDialect(ChatDialect::Neutral)) == ChatDialect::Qwen);
    CHECK(dialect_from_template(qwen_form, ChatDialect(ChatDialect::Qwen)).kind == ChatDialect::Qwen);
    CHECK(dialect_from_template("plain", ChatDialect(ChatDialect::Neutral)).kind == ChatDialect::Neutral);
    CHECK(dialect_from_template("plain", ChatDialect(ChatDialect::Qwen)).kind == ChatDialect::Qwen);
}

TEST(harmony_arch_gpt_oss_is_the_harmony_dialect_at_runs) {
    // The architecture alone names it, whatever the geometry says: there is no
    // measured row in the table. D3: identity and dialect; the tier is not
    // raised and --tool-grammar stays refused on a "runs" unit. The renderer
    // material is the dialect's question, not the tier's (core/admission.cpp).
    for (const ModelGeometry& g : {ModelGeometry{}, ModelGeometry{1, 1, 1, 1, 1, 1}}) {
        const Admission d = admit_model("gpt-oss", g, false);
        CHECK(d.model == AdmittedModel::GptOss);
        CHECK(d.tier == AdmissionTier::Runs);
        CHECK(dialect_of(d.model) == ChatDialect::Harmony);
    }
    CHECK(std::string(admission_tier_name(AdmissionTier::Runs)) == "runs");
    const Admission oss = admit_model("gpt-oss", ModelGeometry{}, false);
    CHECK(runs_builds_renderer(oss.tier, dialect_of(oss.model)));   // the material describes its framing
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Neutral)));   // token mode off there
    CHECK(!runs_may_use_tool_grammar(AdmissionTier::Runs));

    // An unmeasured size of another family and an unknown architecture stay as
    // they were: the row is gpt-oss's alone.
    CHECK(admit_model("gpt-ossx", ModelGeometry{}, false).model == AdmittedModel::None);
    CHECK(dialect_of(AdmittedModel::None).neutral());
}

TEST(harmony_dialect_predicates) {
    const ChatDialect h(ChatDialect::Harmony);
    CHECK(h.harmony());
    CHECK(!h.neutral());
    CHECK(!h.extended());
    CHECK(!h.gemma4());
    CHECK(!h.inkling());
    // No enable flag: the generation prompt is the assistant header and the model
    // opens the analysis channel itself, so an unset request is a thinking turn.
    CHECK(h.thinks_by_default());
    // The template's capability probe reports requires_object_arguments false; the
    // dialect adds nothing to it.
    CHECK(!h.replays_arguments_as_object());
    // The result name is the template's own job there, not the Inkling defect's.
    CHECK(!h.names_tool_results());
    // The `tag_set` the renderer material carries reads the dialect's two family
    // flags: extended answers "extended", Harmony "harmony", the rest "qwen".
    CHECK(h.harmony() && !h.extended());
    CHECK(!ChatDialect(ChatDialect::Neutral).harmony());   // a neutral model never claims harmony
    CHECK(ChatDialect(ChatDialect::Extended).extended() && !ChatDialect(ChatDialect::Extended).harmony());
    CHECK(!ChatDialect(ChatDialect::Qwen).extended() && !ChatDialect(ChatDialect::Qwen).harmony());
}

TEST(harmony_row_is_the_architecture_libllama_reports) {
    // The row matches the string the load sees and /props prints; another spelling
    // is not the model.
    CHECK(admit_model("gpt-oss", ModelGeometry{}, false).model == AdmittedModel::GptOss);
    CHECK(admit_model("gptoss", ModelGeometry{}, false).model == AdmittedModel::None);
    CHECK(admit_model("openai-moe", ModelGeometry{}, false).model == AdmittedModel::None);
}

// The split (the reasoning package): the channel policy, the closer as one token and the
// same text spelled from ordinary tokens. The whole-text entry and the piece-driven one run
// the same machine, so the two cells below are the contract for both paths.

TEST(harmony_analysis_block_is_reasoning) {
    // The model opens its own analysis channel after the prompt's assistant header: the body
    // is reasoning, the framing is gone, and the block is closed by its closer.
    const std::string raw = hm_analysis("We need to call a function.", false);
    const ReasoningSplit  s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("We need to call a function."));
    CHECK(s.content.empty());
    CHECK(s.reasoning.find(markers::kHarmonyChannel) == std::string::npos);
}

TEST(harmony_final_block_is_content) {
    // The turn's terminal answer rides the `final` channel: content, framing stripped, and
    // none of it in the reasoning.
    const std::string turn = hm_analysis("Think first.", false) + hm_final("Berlin, 21 degrees.");
    const ReasoningSplit   s = split_reasoning(turn, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK(s.closed);
    CHECK_EQ(s.reasoning, std::string("Think first."));
    CHECK_EQ(s.content, std::string("Berlin, 21 degrees."));
    // A `final` block alone (the model skipped the analysis channel) is content with no reasoning.
    // `closed` reports the reasoning block, as in every other dialect: with none opened, none closes.
    const ReasoningSplit t = split_reasoning(hm_final("Short."), ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(t.content, std::string("Short."));
    CHECK(t.reasoning.empty());
    CHECK(!t.closed);
}

TEST(harmony_commentary_without_recipient_is_content) {
    // A recipient-less commentary block is a visible message, not reasoning (upstream
    // gpt-oss.cpp:86, the preamble).
    const std::string raw
        = hm_block(markers::kHarmonyChannelCommentary, "Let me look that up.", {}, false);
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(s.content, std::string("Let me look that up."));
    CHECK(s.reasoning.empty());
    CHECK(!s.closed);
}

TEST(harmony_commentary_with_another_recipient_is_content) {
    // Any other ` to=` is an unsolicited message: content too (upstream gpt-oss.cpp:90), never
    // a reasoning block even when its name is the analysis one.
    const std::string raw
        = hm_block(markers::kHarmonyChannelCommentary, "Written to the user.", " to=assistant");
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(s.content, std::string("Written to the user."));
    CHECK(s.reasoning.empty());

    const std::string named
        = hm_block(markers::kHarmonyChannelAnalysis, "With a recipient.", " to=someone");
    const ReasoningSplit t = split_reasoning(named, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(t.content, std::string("With a recipient."));
    CHECK(t.reasoning.empty());
}

TEST(harmony_call_block_stays_whole_for_the_parser) {
    // The issue's own bytes. The analysis body is reasoning; the call block stays exactly as
    // the model wrote it, header and closer included, so the tool-call parser can own it.
    const std::string analysis = hm_analysis("We need to call function.", false);
    const std::string call
        = hm_block(markers::kHarmonyChannelCommentary, R"({"city":"Berlin"})",
                   " " + std::string(markers::kHarmonyFunctions) + "get_weather "
                   + std::string(markers::kHarmonyConstrain) + "json");
    const ReasoningSplit s = split_reasoning(analysis + call, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(s.reasoning, std::string("We need to call function."));
    CHECK_EQ(s.content, call);
    CHECK(s.content.find(std::string(markers::kHarmonyFunctions)) != std::string::npos);
    CHECK(s.content.find(markers::kHarmonyChannelAnalysis) == std::string::npos);

    // The fixture's cut-off form: no closer after the arguments. The block is still whole.
    const std::string open_call = call.substr(0, call.size() - std::string(markers::kHarmonyEnd).size());
    const ReasoningSplit t = split_reasoning(analysis + open_call, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(t.reasoning, std::string("We need to call function."));
    CHECK_EQ(t.content, open_call);
}

TEST(harmony_call_on_the_analysis_channel_stays_whole) {
    // The model also rides a call on the analysis channel. The parser takes the block, so
    // it is left whole rather than emptied into the reasoning.
    const std::string raw = hm_block(markers::kHarmonyChannelAnalysis, R"({"city":"Berlin"})",
                                     " " + std::string(markers::kHarmonyFunctions) + "get_weather", false);
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(s.content, raw);
    CHECK(s.reasoning.empty());
}

TEST(harmony_answer_without_any_framing_is_content) {
    // A reply that opens no channel is an answer, not a block that never closed.
    const std::string plain = "Nothing to think about here.";
    const ReasoningSplit s = split_reasoning(plain, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(s.content, plain);
    CHECK(s.reasoning.empty());
    CHECK(!s.closed);
}

TEST(harmony_cut_off_analysis_block_stays_reasoning) {
    // A length stop inside the block: all of it is reasoning and there is no answer.
    const std::string raw = std::string(markers::kHarmonyChannel)
                            + std::string(markers::kHarmonyChannelAnalysis)
                            + std::string(markers::kHarmonyMessage) + "reasoning that runs out";
    const ReasoningSplit s = split_reasoning(raw, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(s.reasoning, std::string("reasoning that runs out"));
    CHECK(s.content.empty());
    CHECK(!s.closed);
}

TEST(harmony_streamed_pieces_split_where_the_id_path_agrees) {
    // The same turn, cut into pieces at marker-straddling byte boundaries: once with the
    // closer as the single vocabulary token it is, once with the closer spelled from ordinary
    // tokens (id -1). The whole-text split is the reference.
    const std::string turn = hm_analysis("Think first.", false) + hm_final("Berlin, 21 degrees.");
    const ReasoningSplit ref = split_reasoning(turn, ThinkStart::Undecided, ChatDialect::Harmony);
    CHECK_EQ(ref.reasoning, std::string("Think first."));

    const std::vector<std::pair<std::string, int>> by_id{
        {std::string(markers::kHarmonyChannel) + "ana", -1},
        {"lysis" + std::string(markers::kHarmonyMessage) + "Think fir", -1},
        {"st.", -1},
        {std::string(markers::kHarmonyEnd), kEndId},   // the one-token closer
        {std::string(markers::kHarmonyStart) + "assist", -1},
        {"ant" + std::string(markers::kHarmonyChannel) + "fin", -1},
        {"al" + std::string(markers::kHarmonyMessage) + "Berlin, 21 d", -1},
        {"egrees.", -1},
        {std::string(markers::kHarmonyEnd), kEndId},
    };
    const ReasoningSplit a = split_reasoning_tokens(by_id, ThinkStart::Undecided,
                                                   ChatDialect::Harmony, {{-1, kEndId}});
    CHECK(a.closed);
    CHECK_EQ(a.reasoning, ref.reasoning);
    CHECK_EQ(a.content, ref.content);

    // The closer spelled from ordinary tokens stays inside the block: it is content the model
    // wrote, not the token that ends the turn. The real closer token still ends it.
    const std::string end(markers::kHarmonyEnd);
    const std::string spelled_lead = std::string(markers::kHarmonyChannel)
                                     + std::string(markers::kHarmonyChannelAnalysis)
                                     + std::string(markers::kHarmonyMessage) + "Think first.";
    const std::vector<std::pair<std::string, int>> spelled{
        {spelled_lead + end.substr(0, 4), -1},   // the closer's text, no id: ordinary tokens
        {end.substr(4) + " and then more reasoning", -1},
        {end, kEndId},
        {std::string(markers::kHarmonyStart) + "assistant" + std::string(markers::kHarmonyChannel)
             + std::string(markers::kHarmonyChannelFinal) + std::string(markers::kHarmonyMessage)
             + "Answer.", -1},
        {end, kEndId},
    };
    const ReasoningSplit b = split_reasoning_tokens(spelled, ThinkStart::Undecided,
                                                    ChatDialect::Harmony, {{-1, kEndId}});
    CHECK(b.closed);
    CHECK_EQ(b.reasoning, spelled_lead.substr(std::string(markers::kHarmonyChannel).size()
                                             + std::string(markers::kHarmonyChannelAnalysis).size()
                                             + std::string(markers::kHarmonyMessage).size())
                           + end + " and then more reasoning");
    CHECK_EQ(b.content, std::string("Answer."));
}

TEST(harmony_streaming_one_byte_at_a_time_matches_the_whole_text) {
    // One implementation, so the two paths cannot disagree: the turn fed one byte per piece
    // (every marker straddles a boundary) gives the whole text's split.
    const std::string turn = hm_analysis("Think first.", false) + hm_final("Berlin, 21 degrees.");
    const ReasoningSplit ref = split_reasoning(turn, ThinkStart::Undecided, ChatDialect::Harmony);
    std::vector<std::pair<std::string, int>> pieces;
    for (char c : turn) pieces.emplace_back(std::string(1, c), -1);
    const ReasoningSplit s = split_reasoning_tokens(pieces, ThinkStart::Undecided,
                                                   ChatDialect::Harmony, {});
    CHECK_EQ(s.reasoning, ref.reasoning);
    CHECK_EQ(s.content, ref.content);
    CHECK_EQ(s.closed, ref.closed);
    CHECK_EQ(s.reasoning, std::string("Think first."));
    CHECK_EQ(s.content, std::string("Berlin, 21 degrees."));
}
#include "util/text.h"
#include <nlohmann/json.hpp>
using nlohmann::json;


// --- The call parser ---------------------------------------------------------
//
// The fixtures below are the issue's own bytes, assembled from the marker table:
// a call block is `<|start|>assistant<|channel|>commentary to=functions.<name>
// [<|constrain|><type>]<|message|><json>` in the channel order and the same block
// with the recipient moved behind the role in the header order
// (common/parsers/gpt-oss.cpp:117, :121). Both reach one ToolCall.
namespace {

std::string hstart(std::string_view role = "assistant") {
    return std::string(markers::kHarmonyStart) + std::string(role);
}
std::string hchan(std::string_view channel) {
    return std::string(markers::kHarmonyChannel) + std::string(channel);
}
std::string hto(std::string_view fn) {
    return " " + std::string(markers::kHarmonyFunctions) + std::string(fn);
}
std::string htype(std::string_view type) {
    return " " + std::string(markers::kHarmonyConstrain) + std::string(type);
}
std::string hbox() { return std::string(markers::kHarmonyMessage); }
std::string hend() { return std::string(markers::kHarmonyEnd); }

bool ends_with(const std::string& s, std::string_view tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// The turn the issue reports: an analysis block, closed, then the call on the
// commentary channel. The call is the last thing the model wrote, so the turn is
// cut where its arguments end: no closer follows the object.
std::string issue_turn() {
    return hchan(markers::kHarmonyChannelAnalysis) + hbox() + "We need to call function." + hend() +
           hstart() + hchan("commentary") + hto("get_weather") + htype("json") + hbox() +
           "{\"city\":\"Berlin\"}";
}

ToolSchemas weather_and_lookup() {
    return {{"get_weather", {{"city", "string"}}}, {"lookup", {{"q", "string"}}}};
}

// Every marker this dialect's framing is made of.
std::vector<std::string_view> all_markers() {
    return {markers::kHarmonyStart, markers::kHarmonyChannel, markers::kHarmonyMessage,
            markers::kHarmonyEnd, markers::kHarmonyConstrain, markers::kHarmonyFunctions};
}

void check_no_framing_in(const std::string& content) {
    for (const std::string_view m : all_markers()) CHECK(content.find(m) == std::string::npos);
}

}  // namespace

TEST(harmony_issue_bytes_are_one_call) {
    const ToolSchemas schemas = weather_and_lookup();
    const ToolCallParse p = parse_tool_calls(issue_turn(), ChatDialect::Harmony, &schemas);

    CHECK(!p.truncated);
    CHECK(p.reject_reason.empty());
    CHECK_EQ(p.calls.size(), 1u);
    if (p.calls.size() == 1) {
        CHECK_EQ(p.calls[0].name, std::string("get_weather"));
        CHECK_EQ(p.calls[0].id, std::string("call_0"));
        CHECK_EQ(p.calls[0].arguments, std::string("{\"city\":\"Berlin\"}"));
    }
    // The analysis block is the split's, not this parser's: what is left of it
    // here is its text, with none of the framing.
    CHECK_EQ(p.content, std::string("We need to call function."));
    check_no_framing_in(p.content);
}

TEST(harmony_call_ended_by_the_eog_reads_whole) {
    // The served defect: the model writes the call block's object and then `<|call|>`,
    // which is in the artifact's EOG list, so generation stops at the call boundary and
    // the closer token is never part of the text. The parse must read that as a whole
    // call (the closer ended the turn), and finish_reason then follows the calls, not the
    // cut rule. A turn cut on budget keeps the cut reading (the object's own text ends
    // inside the block, the turn did not stop at the call boundary).
    std::string t = hstart() + hto("get_weather") + htype("json") + hchan("commentary") + hbox() +
                    R"({"city":"Berlin"})";
    const ToolSchemas schemas = weather_and_lookup();
    const ToolCallParse stop = parse_tool_calls(t, ChatDialect::Harmony, &schemas, ParseEnd::eog_call_stop);
    CHECK(stop.calls.size() == 1u);
    if (stop.calls.size() == 1) {
        CHECK_EQ(stop.calls[0].name, std::string("get_weather"));
        CHECK_EQ(stop.calls[0].arguments, std::string(R"({"city":"Berlin"})"));
        CHECK(!stop.calls[0].incomplete);
    }
    CHECK(!stop.truncated);
    // the same bytes on any other finish stay a cut call
    for (ParseEnd end : {ParseEnd::cut_call, ParseEnd::cut_call_stop}) {
        const ToolCallParse cut = parse_tool_calls(t, ChatDialect::Harmony, &schemas, end);
        CHECK(cut.calls.size() == 1u);
        if (cut.calls.size() == 1) CHECK(cut.calls[0].incomplete);
        CHECK(cut.truncated);
    }
    // a partial closer in the text is the turn stopping inside the marker: still a cut
    const std::string partial = t + std::string(markers::kHarmonyCall).substr(0, 3);
    const ToolCallParse p2 = parse_tool_calls(partial, ChatDialect::Harmony, &schemas, ParseEnd::eog_call_stop);
    CHECK(p2.calls.size() == 1u);
    if (p2.calls.size() == 1) CHECK(p2.calls[0].incomplete);
}

TEST(harmony_two_calls_in_one_turn) {
    // Several calls are several blocks, in order, each closed: the first in the
    // channel order, the second in the header order.
    std::string t = hstart() + hchan("commentary") + hto("get_weather") + htype("json") + hbox() +
                    "{\"city\":\"Berlin\"}" + hend();
    t += hstart() + hto("lookup") + hchan(markers::kHarmonyChannelAnalysis) + hbox() +
         "{\"q\":\"tz\"}" + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const ToolCallParse p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);

    CHECK(!p.truncated);
    CHECK_EQ(p.calls.size(), 2u);
    if (p.calls.size() == 2) {
        CHECK_EQ(p.calls[0].name, std::string("get_weather"));
        CHECK_EQ(p.calls[0].arguments, std::string("{\"city\":\"Berlin\"}"));
        CHECK_EQ(p.calls[1].name, std::string("lookup"));
        CHECK_EQ(p.calls[1].arguments, std::string("{\"q\":\"tz\"}"));
        CHECK_EQ(p.calls[0].id, std::string("call_0"));
        CHECK_EQ(p.calls[1].id, std::string("call_1"));
    }
    CHECK_EQ(p.content, std::string(""));
}

TEST(harmony_recipient_in_the_header_order_parses) {
    // The order the model reaches for when the generation prompt already opened
    // the header: recipient first, channel after it. A call on the analysis
    // channel counts too - the recipient, not the channel, says "call" (D2).
    const std::string t = hstart() + hto("lookup") + hchan(markers::kHarmonyChannelAnalysis) + hbox() +
                          "{\"q\":\"Berlin\"}" + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK_EQ(p.calls.size(), 1u);
    CHECK_EQ(p.calls[0].name, std::string("lookup"));
    CHECK(!p.truncated);
    check_no_framing_in(p.content);
    // Without the schema table the name is nobody's: the caller decides, and the
    // declared set is what makes an unknown function a reject.
    const auto open = parse_tool_calls(t, ChatDialect::Harmony, nullptr);
    CHECK_EQ(open.calls.size(), 1u);
    CHECK(!open.truncated);
}

TEST(harmony_recipient_without_a_name_is_rejected) {
    const std::string t = hstart() + hchan("commentary") +
                          std::string(markers::kHarmonyFunctions) + htype("json") + hbox() +
                          "{\"a\":1}" + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK(p.truncated);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK(p.reject_reason.find("no function") != std::string::npos);
}

TEST(harmony_commentary_reply_is_content_not_a_call) {
    // A recipient-less commentary is the model's visible message (upstream
    // gpt-oss.cpp:86, the `preamble` rule) and its text stays content.
    const std::string t = hstart() + hchan("commentary") + hbox() + "Let me check." + hend() +
                          hstart() + hchan(markers::kHarmonyChannelFinal) + hbox() + "Done." + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK(!p.truncated);
    CHECK(p.content.find("Let me check.") != std::string::npos);
    CHECK(p.content.find("Done.") != std::string::npos);
    check_no_framing_in(p.content);
}

TEST(harmony_stray_commentary_carries_no_recipient_into_content) {
    // What gpt-oss-20b writes before a real channel: `<|channel|>commentary`
    // with a ` to=assistant` recipient (gpt-oss.cpp:76). It is framing, so it is
    // skipped, and no part of it - not even the recipient - reaches the client.
    // Upstream's own recipient word for it, cut from the table's prefix so this
    // file spells no marker: the stray channel points at the assistant, not at a
    // function, so nothing here is a call.
    const std::string to = " " + std::string(markers::kHarmonyFunctions).substr(0, 3);
    const std::string t = hchan("commentary") + to + "assistant" +
                          hchan(markers::kHarmonyChannelFinal) + hbox() + "The answer is 42." + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK(!p.truncated);
    CHECK_EQ(p.content, std::string("The answer is 42."));
}

TEST(harmony_constrain_on_the_final_channel_is_no_call) {
    // `<|constrain|><type>` says the reply's format. On the answer channel it
    // rides a message, not a call: the object that follows is the answer.
    const std::string t = hstart() + hchan(markers::kHarmonyChannelFinal) + htype("json") + hbox() +
                          "{\"answer\":42}" + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK(!p.truncated);
    CHECK_EQ(p.content, std::string("{\"answer\":42}"));
}

TEST(harmony_unknown_function_is_a_reject) {
    // The name comes from `to=`, so a function nobody declared cannot be bound
    // to a schema: reject, never synthesize (the Inkling rule, toolcall.cpp
    // :431-439). The calls already parsed stay emitted.
    const std::string t = hstart() + hchan("commentary") + hto("get_weather") + hbox() +
                          "{\"city\":\"Berlin\"}" + hend() +
                          hstart() + hchan("commentary") + hto("get_forecast") + hbox() +
                          "{\"city\":\"Berlin\"}" + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK(p.truncated);
    CHECK_EQ(p.calls.size(), 1u);   // the declared one, before the unknown
    CHECK(p.reject_reason.find("get_forecast") != std::string::npos);
    CHECK(p.reject_reason.find("unknown function") != std::string::npos);
    CHECK(p.reject_offset != std::string::npos);
    // The rejected block stays visible, framing and all, so the turn can be read.
    CHECK(p.content.find(markers::kHarmonyFunctions) != std::string::npos);
    const std::string line = tool_call_reject_message(p, ChatDialect::Harmony);
    CHECK(line.find("get_forecast") != std::string::npos);
    CHECK(line.find(std::string(markers::kHarmonyFunctions)) != std::string::npos);
}

TEST(harmony_turn_cut_mid_object_keeps_the_earlier_calls) {
    // A turn stopped at length in the middle of the arguments: the whole call
    // stays emitted, the half object stays in content, and the log names the
    // shape of the failure.
    const std::string t = hstart() + hchan("commentary") + hto("get_weather") + hbox() +
                          "{\"city\":\"Berlin\"}" + hend() +
                          hstart() + hchan("commentary") + hto("lookup") + hbox() +
                          "{\"q\":\"Ber";
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK_EQ(p.calls.size(), 1u);
    CHECK_EQ(p.calls[0].name, std::string("get_weather"));
    CHECK(p.truncated);
    CHECK(!p.reject_reason.empty());
    CHECK(p.content.find("{\"q\":\"Ber") != std::string::npos);
    CHECK(p.content.find(markers::kHarmonyChannel) != std::string::npos);   // the verbatim tail
}

TEST(harmony_unclosed_object_at_the_end_of_the_turn_is_rejected) {
    const std::string t = hstart() + hchan("commentary") + hto("get_weather") + htype("json") + hbox() +
                          "{\"city\":\"Berlin";
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK(p.truncated);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK(p.reject_reason.find("never closes") != std::string::npos);
    CHECK(p.content == t);   // nothing parsed: the turn's bytes stay as they came
}

TEST(harmony_body_without_a_message_marker_is_rejected) {
    // A recipient with no `<|message|>` at all: the arguments never open, so the
    // block cannot be bounded and its bytes stay visible.
    const std::string t = hstart() + hchan("commentary") + hto("get_weather") + "{\"city\":\"Berlin\"}";
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK(p.truncated);
    CHECK_EQ(p.calls.size(), 0u);
    CHECK(!p.reject_reason.empty());
}

TEST(harmony_arguments_keep_a_marker_inside_a_string) {
    // A brace or a closer inside a string value is text: the walk is
    // string-balanced, so the object ends where its own quoting says.
    const std::string args = "{\"q\":\"to=functions.x { \\\"inner\\\": 1 }\"}";
    const std::string t    = hstart() + hchan("commentary") + hto("lookup") + hbox() + args + hend();
    const ToolSchemas schemas = weather_and_lookup();
    const auto        p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
    CHECK(!p.truncated);
    CHECK_EQ(p.calls.size(), 1u);
    if (p.calls.size() == 1) {
        CHECK_EQ(json::parse(p.calls[0].arguments)["q"].get<std::string>(),
                 std::string("to=functions.x { \"inner\": 1 }"));
    }
    check_no_framing_in(p.content);
}

TEST(harmony_call_anchor_never_streams_and_never_in_pieces) {
    // The streaming hold-back (tool_call_hold_point, used by handlers.cpp and
    // responses_stream.cpp) is generic over tool_call_open(dialect). Replay it
    // piecewise over a call turn and no piece of the anchor may reach the client:
    // the streamed text is what the client watched, and the remainder comes back
    // as a tool_calls delta. A Harmony call block is framed on both sides of the
    // anchor, so the hold-back stops at the block's lead - what the client
    // watched is the turn before the block, with no marker bytes in it at all.
    const std::string anchor(tool_call_open(ChatDialect::Harmony));
    CHECK_EQ(anchor, std::string(markers::kHarmonyFunctions));
    CHECK_EQ(std::string(tool_call_close(ChatDialect::Harmony)), std::string(markers::kHarmonyEnd));
    const ToolSchemas schemas = weather_and_lookup();

    for (const std::string& turn : {issue_turn(),
                                   hstart() + hto("lookup") + hchan(markers::kHarmonyChannelAnalysis) +
                                       hbox() + "{\"q\":\"x\"}" + hend()}) {
        CHECK_EQ(tool_call_hold_point(turn, 0, ChatDialect::Harmony, tool_call_open(ChatDialect::Harmony)),
                 turn.find(markers::kHarmonyStart));   // the call's block, not the analysis channel ahead of it
        for (size_t piece = 1; piece <= turn.size(); ++piece) {
            std::string accumulated, emitted;
            size_t      streamed = 0;
            for (size_t off = 0; off < turn.size(); off += piece) {
                accumulated += turn.substr(off, piece);
                const size_t scan_from = streamed >= anchor.size() ? streamed - anchor.size() + 1 : 0;
                const size_t marker    = tool_call_hold_point(accumulated, scan_from, ChatDialect::Harmony, tool_call_open(ChatDialect::Harmony));
                const size_t safe_end =
                    marker != std::string::npos
                        ? marker
                        : accumulated.size() - tool_call_partial_hold(accumulated, ChatDialect::Harmony, tool_call_open(ChatDialect::Harmony));
                if (safe_end > streamed) {
                    emitted += accumulated.substr(streamed, safe_end - streamed);
                    streamed = safe_end;
                }
                CHECK(emitted.find(anchor) == std::string::npos);
                for (size_t k = 1; k < anchor.size(); ++k) CHECK(!ends_with(emitted, anchor.substr(0, k)));
            }
            // The hold-back stops exactly at the block's lead: what streamed is the
            // turn's text before that block, and the parsed turn answers with
            // the call and no framing in its content.
            CHECK_EQ(emitted, turn.substr(0, tool_call_hold_point(turn, 0, ChatDialect::Harmony, tool_call_open(ChatDialect::Harmony))));
            const ToolCallParse p = parse_tool_calls(turn, ChatDialect::Harmony, &schemas);
            CHECK_EQ(p.calls.size(), 1u);
            CHECK(!p.truncated);
            check_no_framing_in(p.content);
        }
    }
}

TEST(harmony_hold_point_names_the_call_block_and_no_other) {
    // The two seam functions the streamed routes call. Everything here is the
    // content stream a client watches, so a block that is not a call must not
    // hold a byte of it back, and a call must be held from its lead.
    auto hp = [](std::string_view t, size_t from) {
        return tool_call_hold_point(t, from, ChatDialect::Harmony, tool_call_open(ChatDialect::Harmony));
    };
    auto ph = [](std::string_view t) { return tool_call_partial_hold(t, ChatDialect::Harmony, tool_call_open(ChatDialect::Harmony)); };
    const size_t npos = std::string_view::npos;

    // reasoning and an answer, framing and all: no call, nothing held
    CHECK_EQ(hp(hchan(markers::kHarmonyChannelAnalysis) + hbox() + "weigh it" + hend(), 0), npos);
    CHECK_EQ(hp(hchan(markers::kHarmonyChannelFinal) + hbox() + "It is raining." + hend(), 0), npos);
    // a recipient named after a content marker is inside a block's body, not a header
    CHECK_EQ(hp(hchan(markers::kHarmonyChannelFinal) + hbox() + "use to=functions.f next" + hend(), 0),
             std::string(hchan(markers::kHarmonyChannelFinal) + hbox() + "use ").size());

    // the channel-first header: the hold stops at `<|start|>`, ahead of the channel
    // marker and ahead of the recipient inside the header
    const std::string cf = "Sure. " + hstart() + hchan("commentary") + hto("f") + htype("json") + hbox() +
                           "{\"a\":1}" + hend();
    CHECK_EQ(hp(cf, 0), std::string("Sure. ").size());
    // the recipient-first header, same rule
    const std::string rf = "Sure. " + hstart() + hto("f") + hchan("commentary") + hbox() + "{\"a\":1}" + hend();
    CHECK_EQ(hp(rf, 0), std::string("Sure. ").size());
    // and a scan that starts behind an already-held call still names the next one
    CHECK_EQ(hp(cf + "Then " + hstart() + hchan("commentary") + hto("g") + hbox() + "{\"b\":2}",
                cf.size()),
             std::string(cf + "Then ").size());

    // The split hands a header over whole, so a held tail is the ordinary case:
    // an undecided channel marker (no body, no closer behind it) is held from its
    // lead, and once the body opens the tail is the answer's text again.
    CHECK_EQ(ph(hstart() + hchan("commentary")), (hstart() + hchan("commentary")).size());
    // a header whose recipient has only just started is undecided too: all of it
    // is held, and the hold point would have caught it a piece earlier anyway
    CHECK_EQ(ph(hstart() + hchan("commentary") + hto("f")), (hstart() + hchan("commentary") + hto("f")).size());
    // the body opened: the block is a message, so only the generic tail rule is
    // left, which holds the trailing `t` that could still grow into `to=`
    CHECK_EQ(ph(hstart() + hchan("commentary") + hbox() + "plain text"), 1u);
    CHECK_EQ(ph("half a mark<|chan"), std::string("<|chan").size());
    // a closer spelled in two parts is framing of the block, not the last letters
    // of the answer: the first half stays back until the next piece decides it
    CHECK_EQ(ph("Done<|en"), std::string("<|en").size());
    CHECK_EQ(ph("Done<|end|>"), 0u);
    // a whole turn of answer text holds nothing
    CHECK_EQ(ph(hchan(markers::kHarmonyChannelFinal) + hbox() + "It is raining." + hend()), 0u);

    // No other dialect's rule moved: both functions are that dialect's old scan,
    // exactly, on the same inputs.
    for (ChatDialect d : {ChatDialect::Neutral, ChatDialect::Inkling, ChatDialect::Extended,
                          ChatDialect::Qwen, ChatDialect::Gemma4}) {
        if (d.harmony()) continue;
        const std::string_view op = tool_call_open(d);
        for (const std::string& t :
             {cf, rf, std::string("plain answer"), std::string("ends with hal<|chan"),
              std::string("a to=functions.b call in text"), std::string("<tool_cal")}) {
            for (size_t from : {size_t{0}, size_t{3}, t.size()}) {
                CHECK_EQ(tool_call_hold_point(t, from, d, op), t.find(op, from));
                CHECK_EQ(tool_call_partial_hold(t, d, op), text::partial_stop_suffix(t, op));
            }
        }
    }
}

// The bytes the artifact's own chat template writes for a call block, read out of
// gpt-oss-20b-MXFP4.gguf (`tokenizer.chat_template`, measured-here): the recipient sits in
// the block header ahead of the channel, the reply type is a bare word with no
// `<|constrain|>` in front of it, and the arguments object ends on the call marker, not on
// the block closer. Upstream's grammar says the same (`constraint` makes the marker
// optional, common/parsers/gpt-oss.cpp:74-75). A turn in this shape is a whole call: the
// parser names it, keeps no framing in the content and reports no reject.
TEST(harmony_artifact_template_bytes_are_a_call_not_a_reject) {
    const ToolSchemas schemas = weather_and_lookup();
    const std::string call(hstart() + hto("get_weather") +
                           hchan(markers::kHarmonyChannelCommentary) + " json" + hbox() +
                           "{\"city\": \"Berlin\"}" + std::string(markers::kHarmonyCall));
    const std::string swapped = hstart() + hchan(markers::kHarmonyChannelCommentary) +
                                hto("get_weather") + " json" + hbox() +
                                "{\"city\": \"Berlin\"}" + std::string(markers::kHarmonyCall);
    for (const std::string& t : {call, swapped}) {
        const ToolCallParse p = parse_tool_calls(t, ChatDialect::Harmony, &schemas);
        CHECK_EQ(p.calls.size(), 1u);
        CHECK(!p.truncated);
        CHECK(p.reject_reason.empty());
        if (!p.calls.empty()) {
            CHECK_EQ(p.calls[0].name, std::string("get_weather"));
            CHECK_EQ(p.calls[0].arguments, std::string("{\"city\":\"Berlin\"}"));
        }
        check_no_framing_in(p.content);
        CHECK(p.content.empty());   // the whole turn was the call
    }
    // A call turn the model ended on the marker, with a further block behind it: the call is
    // still whole, and what follows is read on its own.
    const std::string more = call + hstart() + hchan(markers::kHarmonyChannelFinal) + hbox() +
                             "later";
    const ToolCallParse p = parse_tool_calls(more, ChatDialect::Harmony, &schemas);
    CHECK_EQ(p.calls.size(), 1u);
    CHECK(p.reject_reason.empty());
    CHECK_EQ(p.content, std::string("later"));
}

// The same marker is framing while the stream runs: half of it arrives, the tail waits.
TEST(harmony_artifact_call_marker_is_held_in_the_stream) {
    const std::string_view op = tool_call_open(ChatDialect::Harmony);
    auto ph = [&](std::string_view t) { return tool_call_partial_hold(t, ChatDialect::Harmony, op); };
    const std::string body = hstart() + hto("get_weather") +
                             hchan(markers::kHarmonyChannelCommentary) + " json" + hbox() +
                             "{\"city\": \"Berlin\"}";
    CHECK_EQ(ph(body + "<|ca"), std::string("<|ca").size());
    CHECK_EQ(ph(body + std::string(markers::kHarmonyCall)), 0u);
    // the marker ends the block: a recipient that follows it belongs to a later block, so the
    // hold point stops at the call's own lead, not at the next channel
    const std::string turn = body + std::string(markers::kHarmonyCall) + hstart() +
                             hchan(markers::kHarmonyChannelFinal);
    CHECK_EQ(tool_call_hold_point(turn, 0, ChatDialect::Harmony, op),
             turn.find(markers::kHarmonyStart));
}

// --- The "runs" tier's answer for a unit that speaks Harmony -------------------------------
//
// The decision (operator 07.12.2026): the "runs" tier builds no renderer material because a
// unit it cannot name parses no tool calls. That reason is the dialect's, not the tier's: the
// routes key the call parse on the dialect (api/handlers.cpp), so a "runs" unit whose served
// template frames calls in a form the parser reads is parsed on every tier already, and its
// material describes bytes the unit really writes. The exception is keyed on the dialect and
// never on a model name; the tests below are the whole contract, in one place. Everything else
// the tier refuses stays: --tool-grammar refused, no tier raised, the neutral unit's answer.

namespace {

// A stub backend carrying what the load's admission decision puts in ModelStatus: the dialect
// the served template's probe answered and the tier's name. No device, no vocabulary.
class DialectUnit final : public Backend {
public:
    DialectUnit(ChatDialect d, std::vector<std::pair<std::string, int>> script)
        : script_(std::move(script)) {
        status_.id             = "stub";
        status_.served_id      = "stub";
        status_.n_ctx_train    = kStubNCtxTrain;
        status_.loaded         = true;
        status_.stub           = true;
        status_.n_ctx          = 4096;
        status_.admission_tier = "runs";
        status_.dialect        = d;
    }
    const ModelStatus& status() const override { return status_; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest&) const override { return "prompt"; }
    FinishReason       generate(const GenerationInput&, int, const TokenCallback& on_piece,
                                GenerationStats& stats) override {
        for (const auto& [piece, id] : script_) {
            ++stats.completion_tokens;
            if (on_piece(piece, id) != Control::Continue) return FinishReason::Stop;
        }
        return FinishReason::Stop;
    }

private:
    struct Tok final : public Tokenizer {
        std::vector<int> encode(std::string_view) override { return {}; }
        std::string      decode(const std::vector<int>&) override { return {}; }
        std::string      decode_one(int) override { return {}; }
        int              eos_id() const override { return 0; }
    } tok_;
    std::vector<std::pair<std::string, int>> script_;
    ModelStatus                              status_;
};

json runs_unit_request() {
    return json{{"model", "stub"},
                {"messages", json::array({{{"role", "user"}, {"content", "weather in Berlin?"}}})},
                {"tools", json::array({json{{"type", "function"},
                                            {"function", json{{"name", "get_weather"},
                                                              {"parameters", json{{"type", "object"},
                                                                                  {"properties",
                                                                                   json{{"city", json{{"type", "string"}}}}}}}}}}})},
                {"max_tokens", 64}};
}

// The turn the artifact's own template writes (the cell above takes its bytes out of the GGUF):
// the analysis block the prompt opened, then the call in the header order, closed on the call
// marker. Split into the pieces a stream delivers: the block, then the call.
std::vector<std::pair<std::string, int>> artifact_call_turn() {
    return {{hchan(markers::kHarmonyChannelAnalysis) + hbox() + "We need to call function." + hend(), -1},
            {hstart() + hto("get_weather") + hchan(markers::kHarmonyChannelCommentary) + " json" + hbox() +
                 "{\"city\": \"Berlin\"}" + std::string(markers::kHarmonyCall),
             -1}};
}

std::string turn_text(const std::vector<std::pair<std::string, int>>& t) {
    std::string s;
    for (const auto& [piece, id] : t) s += piece;
    return s;
}

// the served answer of a "runs" unit of dialect `d` for that turn
json runs_unit_answer(ChatDialect d) {
    DialectUnit   backend(d, artifact_call_turn());
    Config        cfg;
    cfg.stub    = true;
    api::SlotPool slots(1);
    api::Context  ctx{&cfg, &backend, &slots};
    api::PreparedChat prep;
    CHECK(!api::prepare_chat(ctx, runs_unit_request(), prep).has_value());
    const api::HttpResult r = api::run_chat(ctx, prep, 0);
    CHECK_EQ(r.status, 200);
    return r.body["choices"][0]["message"];
}

}  // namespace

TEST(runs_a_harmony_unit_builds_the_material_of_its_template) {
    // The decision, keyed on the dialect: the Harmony unit builds, the neutral one it would
    // otherwise fall back to does not, and every other dialect keeps today's answer.
    CHECK(runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Harmony)));
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Neutral)));
    for (ChatDialect d : {ChatDialect::Qwen, ChatDialect::Extended, ChatDialect::Gemma4,
                          ChatDialect::Inkling}) {
        if (d.harmony()) continue;
        CHECK(!runs_builds_renderer(AdmissionTier::Runs, d));
    }
    // The key is the dialect, so what brings a unit to it is the template's probe, not the
    // table's row: an architecture the table does not name, whose template is Harmony's, builds.
    CHECK(runs_builds_renderer(
        AdmissionTier::Runs,
        dialect_from_template(harmony_template(markers::kHarmonyChannelFinal), ChatDialect(ChatDialect::Neutral))));
    // A promise tier's answer never reads the dialect.
    for (ChatDialect d : {ChatDialect::Neutral, ChatDialect::Qwen, ChatDialect::Harmony}) {
        CHECK(runs_builds_renderer(AdmissionTier::Verified, d));
        CHECK(runs_builds_renderer(AdmissionTier::Optimized, d));
    }
    // gpt-oss's own row: the architecture names the dialect, the dialect answers the material,
    // the tier is not raised and the grammar stays refused.
    const Admission g = admit_model("gpt-oss", ModelGeometry{}, false);
    CHECK(g.tier == AdmissionTier::Runs);
    CHECK(runs_builds_renderer(g.tier, dialect_of(g.model)));
    CHECK(!runs_may_use_tool_grammar(g.tier));
}

TEST(runs_start_warning_of_a_harmony_unit_says_what_the_unit_does) {
    // The line the load prints reads the same decision, so it cannot claim a thing the load
    // did not do. The neutral unit's line is today's, byte for byte.
    const std::string neutral = runs_start_warning(AdmissionTier::Runs, 3, 17, 4, 2, ChatDialect(ChatDialect::Neutral));
    CHECK(neutral.find("3 downgrade key") != std::string::npos);
    CHECK(neutral.find("17 placement") != std::string::npos);
    CHECK(neutral.find("4 prompt / 2 token") != std::string::npos);
    CHECK(neutral.find("token mode off") != std::string::npos);
    CHECK(neutral.find("--tool-grammar refused") != std::string::npos);
    // The Harmony unit: the material is built, so the line must not say it is off. The rest of
    // the tier's refusals are still in it.
    const std::string harmony = runs_start_warning(AdmissionTier::Runs, 3, 17, 4, 2, ChatDialect(ChatDialect::Harmony));
    CHECK(harmony.find("token mode off") == std::string::npos);
    CHECK(harmony.find("material") != std::string::npos);
    CHECK(harmony.find("--tool-grammar refused") != std::string::npos);
    CHECK(harmony.find("tier runs (no promise)") != std::string::npos);
    CHECK(runs_start_warning(AdmissionTier::Verified, 0, 0, 0, 0, ChatDialect(ChatDialect::Harmony)).empty());
}

TEST(runs_harmony_unit_answers_the_artifact_bytes_with_parsed_tool_calls) {
    // The route, not only the parser: a "runs" unit whose dialect is Harmony answers the
    // artifact's call turn with the call in `tool_calls`, the arguments parsed, the analysis
    // block in `reasoning_content`, and no framing byte in `content`.
    const json msg = runs_unit_answer(ChatDialect(ChatDialect::Harmony));
    CHECK(msg.contains("tool_calls"));
    if (!msg.contains("tool_calls")) return;
    CHECK_EQ(msg["tool_calls"].size(), static_cast<size_t>(1));
    if (msg["tool_calls"].size() != 1) return;
    CHECK_EQ(msg["tool_calls"][0]["function"]["name"].get<std::string>(), std::string("get_weather"));
    CHECK_EQ(msg["tool_calls"][0]["function"]["arguments"].get<std::string>(),
             std::string("{\"city\":\"Berlin\"}"));
    CHECK(msg.contains("content"));
    // The analysis block the prompt opened comes back as reasoning, not as content.
    CHECK(msg.contains("reasoning_content"));
    if (msg.contains("reasoning_content"))
        CHECK_EQ(msg["reasoning_content"].get<std::string>(), std::string("We need to call function."));
    // The call is the whole turn: what is left to say as content is nothing, and the handler
    // answers an empty content as null when the turn carries calls. No framing byte survives.
    CHECK(msg["content"].is_null() || msg["content"].is_string());
    const std::string content = msg["content"].is_string() ? msg["content"].get<std::string>() : std::string();
    CHECK(content.empty());
    check_no_framing_in(content);
}

TEST(runs_neutral_unit_answer_is_unchanged) {
    // The regression cell: the same bytes on a "runs" unit of the neutral dialect are still the
    // raw answer, no call parsed, nothing eaten. This is the shipped behaviour the goldens hold.
    const json msg = runs_unit_answer(ChatDialect(ChatDialect::Neutral));
    CHECK(!msg.contains("tool_calls"));
    CHECK_EQ(msg["content"].get<std::string>(), turn_text(artifact_call_turn()));
    CHECK(!msg.contains("reasoning_content"));
}

TEST(harmony_every_answer_path_reads_the_eog_ended_call_as_whole) {
    // A fourth answer path would silently regress the served reading: the three that exist
    // (streamed sync handler, non-stream generate, streamed Responses) each pick the parse end
    // for a Harmony stop. Checked on the sources, as the other tripwires in this tree, because
    // the call site needs a served turn to reach.
    struct Site {
        const char* file;
        const char* pick;
    };
    static const Site kSites[] = {
        {"src/api/handlers.cpp",        "(prep.dialect.harmony()?ParseEnd::eog_call_stop"},
        {"src/api/generate.cpp",        "(prep.dialect.harmony()?ParseEnd::eog_call_stop"},
        {"src/api/responses_stream.cpp", "(prep_.dialect.harmony()?ParseEnd::eog_call_stop"},
    };
    for (const Site& site : kSites) {
        std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/" + site.file);
        CHECK(in.good());
        std::stringstream ss;
        ss << in.rdbuf();
        std::string nows;
        for (char c : ss.str())
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') nows += c;
        CHECK(nows.find(site.pick) != std::string::npos);
        // and the plain rule stays behind it: each site still ends on cut_call for every
        // other finish (the Harmony pick is the only branch that reaches eog_call_stop)
        CHECK(nows.find(":ParseEnd::cut_call_stop)") != std::string::npos);
        CHECK(nows.find(":ParseEnd::cut_call;") != std::string::npos);
    }
}
