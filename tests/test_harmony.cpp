#include "core/admission.h"
#include "core/chat.h"
#include "core/dialect.h"
#include "core/markers.h"
#include "core/toolcall.h"
#include "harness.h"

#include <string>

using namespace lgc;

// GPT-OSS's Harmony dialect, the load-time half: the template probe, the
// architecture row and the dialect's own answers. Device-free: no model, no
// vocabulary. The split and the call parser are later packages and have no cell
// here. The template text below is assembled from the marker table, so this
// file does not spell a marker itself.
namespace {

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
