#include "core/admission.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/reasoning.h"
#include "core/toolcall.h"
#include "harness.h"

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
    // measured row in the table. D3: identity and dialect, the tier is not
    // upgraded (token mode and --tool-grammar stay off on a "runs" unit).
    for (const ModelGeometry& g : {ModelGeometry{}, ModelGeometry{1, 1, 1, 1, 1, 1}}) {
        const Admission d = admit_model("gpt-oss", g, false);
        CHECK(d.model == AdmittedModel::GptOss);
        CHECK(d.tier == AdmissionTier::Runs);
        CHECK(dialect_of(d.model) == ChatDialect::Harmony);
    }
    CHECK(std::string(admission_tier_name(AdmissionTier::Runs)) == "runs");
    CHECK(!runs_builds_renderer(AdmissionTier::Runs));   // token mode off, no renderer material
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
