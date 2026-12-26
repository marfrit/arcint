#include "core/admission.h"
#include "core/chat.h"
#include "core/toolcall.h"
#include "harness.h"

#include <fstream>
#include <sstream>
#include <string>

using namespace lgc;

// The admission tiers (operator 2026-11-23): the measured sizes keep their identity and tier,
// an unmeasured size of a family and every architecture not in the table are "runs". The pure
// decision and the "runs" rules, with no model.
namespace {
ModelGeometry gemma4_e4b() { return {42, 2560, 8, 2, 512, 262144}; }
ModelGeometry granite_8b() { return {40, 4096, 32, 8, 0, 100352}; }
ModelGeometry mistral24b() { return {40, 5120, 32, 8, 128, 131072}; }
ModelGeometry llama2_7b() { return {32, 4096, 32, 32, 0, 32000}; }
// Dory1.0-4B: the PHYSICAL block count (72), not the 112 or 192 libllama executes at 2 or 4 loops
ModelGeometry dory_4b() { return {72, 2560, 16, 4, 256, 131072}; }
// Inkling 2 Mini: the PHYSICAL block count (24), not the cache slots its three loop passes execute
ModelGeometry inkling2_mini() { return {24, 2304, 24, 8, 128, 200058}; }
// Nanbeige 4.3 3B: the PHYSICAL block count (22), not the 44 cache slots its two loop passes execute
ModelGeometry nanbeige_43_3b() { return {22, 3072, 48, 8, 128, 166144}; }
// Neutrino-2: Inkling 2 Mini's physical geometry with the fv51 flag (contrib/llama.cpp 0616)
ModelGeometry neutrino2() { return {24, 2304, 24, 8, 128, 200058, true}; }
// the measured qwen sizes (`code`: files' metadata)
ModelGeometry qwen35_agent() { return {64, 5120, 24, 4, 256, 248320}; }
// as libllama reports the file: 41 blocks minus the MTP layer
ModelGeometry qwen35moe_coder() { return {40, 2048, 16, 2, 256, 248320}; }
ModelGeometry qwen4exp_flash() { return {48, 2560, 24, 2, 256, 248320}; }
// as the served file reads: no key_length key (head_dim 0)
ModelGeometry qwen2vl_7b() { return {28, 3584, 28, 4, 0, 152064}; }

Admission a(std::string_view arch, const ModelGeometry& g, bool tts = false) { return admit_model(arch, g, tts); }
}  // namespace

TEST(admission_optimized_for_identities) {
    CHECK(a("inkling2_loop", inkling2_mini()).model == AdmittedModel::Inkling2Mini);
    CHECK(a("inkling2_loop", inkling2_mini()).tier == AdmissionTier::Optimized);
    CHECK(a("qwen35", qwen35_agent()).model == AdmittedModel::Qwen35);
    CHECK(a("qwen35", qwen35_agent()).tier == AdmissionTier::Optimized);
    CHECK(a("qwen4exp", qwen4exp_flash()).model == AdmittedModel::Qwen4Exp);
    CHECK(a("qwen4exp", qwen4exp_flash()).tier == AdmissionTier::Optimized);
    CHECK(std::string(admission_tier_name(AdmissionTier::Optimized)) == "optimized for");
}

TEST(admission_verified_identities) {
    for (auto [arch, g] : {std::pair<std::string_view, ModelGeometry>{"dory", dory_4b()},
                           {"llama", llama2_7b()},
                           {"qwen35moe", qwen35moe_coder()},
                           {"qwen2vl", qwen2vl_7b()}}) {
        const Admission d = a(arch, g);
        CHECK(d.tier == AdmissionTier::Verified);
        CHECK(std::string(admission_tier_name(AdmissionTier::Verified)) == "verified");
    }
    CHECK(a("qwen35moe", qwen35moe_coder()).model == AdmittedModel::Qwen35Moe);
    CHECK(a("qwen2vl", qwen2vl_7b()).model == AdmittedModel::Qwen2Vl);
    CHECK(a("qwen3tts", ModelGeometry{}, true).tier == AdmissionTier::Verified);
    CHECK(a("qwen3tts", ModelGeometry{}, true).model == AdmittedModel::Qwen3Tts);
    // no --tts: the audio backbone is refused, not loaded as a language model
    CHECK(!tts_backbone_refusal("qwen3tts", false).empty());
    CHECK(tts_backbone_refusal("qwen3tts", true).empty());
    CHECK(tts_backbone_refusal("qwen35", false).empty());
}

TEST(admission_the_measured_only_promises_are_runs) {
    CHECK(a("gemma4", gemma4_e4b()).model == AdmittedModel::Gemma4E4B);
    CHECK(a("gemma4", gemma4_e4b()).tier == AdmissionTier::Runs);
    CHECK(a("granite", granite_8b()).model == AdmittedModel::Granite8B);
    CHECK(a("granite", granite_8b()).tier == AdmissionTier::Runs);
    CHECK(a("llama", mistral24b()).model == AdmittedModel::MistralSmall24B);
    CHECK(a("llama", mistral24b()).tier == AdmissionTier::Runs);
    CHECK(std::string(admission_tier_name(AdmissionTier::Runs)) == "runs");
}

TEST(admission_gpt_oss_keeps_identity_at_runs) {
    // D3: the architecture alone names it (no measured size row), and the tier is not
    // upgraded: token mode and --tool-grammar stay off.
    const Admission d = a("gpt-oss", ModelGeometry{});
    CHECK(d.model == AdmittedModel::GptOss);
    CHECK(d.tier == AdmissionTier::Runs);
}

TEST(admission_every_unmeasured_qwen_size_is_runs_but_keeps_its_identity) {
    ModelGeometry g = qwen35_agent();
    g.n_layer = 32;
    CHECK(a("qwen35", g).model == AdmittedModel::Qwen35);
    CHECK(a("qwen35", g).tier == AdmissionTier::Runs);
    g = qwen35moe_coder();
    g.n_layer = 32;   // an unmeasured size (the coder reports 40)
    CHECK(a("qwen35moe", g).model == AdmittedModel::Qwen35Moe);
    CHECK(a("qwen35moe", g).tier == AdmissionTier::Runs);
    g = qwen4exp_flash();
    g.n_embd = 2048;
    CHECK(a("qwen4exp", g).model == AdmittedModel::Qwen4Exp);
    CHECK(a("qwen4exp", g).tier == AdmissionTier::Runs);
    g = qwen2vl_7b();
    g.n_layer = 24;   // a smaller Qwen2-VL
    CHECK(a("qwen2vl", g).model == AdmittedModel::Qwen2Vl);
    CHECK(a("qwen2vl", g).tier == AdmissionTier::Runs);
}

TEST(admission_a_near_miss_keeps_the_family_and_is_runs_not_refused) {
    // the hard refusal is gone: a near miss of a measured family is "runs", still identified
    for (int field = 0; field < 6; ++field) {
        ModelGeometry g = gemma4_e4b();
        switch (field) {
            case 0: g.n_layer = 35; break;
            case 1: g.n_embd = 1536; break;
            case 2: g.n_head = 16; break;
            case 3: g.n_head_kv = 4; break;
            case 4: g.head_dim = 256; break;
            default: g.n_vocab = 256000; break;
        }
        const Admission d = a("gemma4", g);
        CHECK(d.model == AdmittedModel::None);   // another Gemma 4 size has no identity
        CHECK(d.tier == AdmissionTier::Runs);
    }
    ModelGeometry wrong = mistral24b();
    wrong.head_dim = 0;
    CHECK(a("llama", wrong).model == AdmittedModel::None);
    CHECK(a("llama", wrong).tier == AdmissionTier::Runs);
    for (int executed : {72 + 40, 72 + 120, 72 + 80}) {
        ModelGeometry g = dory_4b();
        g.n_layer = executed;   // llama_model_n_layer's executed count, not the physical blocks
        CHECK(a("dory", g).model == AdmittedModel::None);
        CHECK(a("dory", g).tier == AdmissionTier::Runs);
    }
    CHECK(a("inkling2", inkling2_mini()).tier == AdmissionTier::Runs);   // the loop-less arch
}

// The looped edition of the 27B dense agent (`qwen35_loop`, the loop series 0414-0422): the same
// family, the same widths, the same chat dialect, and the same tier as the plain file when the
// geometry matches (operator 06.12.2026: admit it under the same tier). Before this, the arch string
// was not in the table at all, so a looped file took AdmittedModel::None and the NEUTRAL dialect:
// the model family's tool calls parsed as plain text on a served looped file.
//
// The layer count of a looped file is its CACHE-SLOT space, not the blocks the weights have: the
// shipped 27B is 64 physical blocks (24 prelude + 16 core + 24 coda, core_start 24 core_end 40) and
// reserves 8 passes of 16 core rows, so llama_model_n_layer answers 64 + 7 x 16 = 176 (`code`:
// 0415's n_slot = n_phys + (reserved - 1) * n_core and n_layer_all = n_slot + n_nextn, against
// SPEC-looped-27b.md's layer map). The identity of a model cannot depend on a memory knob - a
// reserve lowered to save VRAM would move a served file out of its tier and its dialect - so the
// backend hands admission the PHYSICAL count, the same choice dory and inkling2_loop already make
// (contrib/llama.cpp 0108), and 64 here means blocks, not rows.
TEST(admission_the_looped_27b_is_the_27b_agent) {
    const ModelGeometry looped = qwen35_agent();   // 64 physical blocks, the shipped file
    CHECK(a("qwen35_loop", looped).model == AdmittedModel::Qwen35);
    CHECK(a("qwen35_loop", looped).tier == AdmissionTier::Optimized);
    // and the same promise the plain file has: same identity, same dialect
    CHECK(a("qwen35", looped).tier == a("qwen35_loop", looped).tier);
    CHECK(dialect_of(a("qwen35_loop", looped).model) == ChatDialect::Qwen);
    CHECK(!dialect_of(a("qwen35_loop", looped).model).neutral());
}

TEST(admission_a_looped_file_is_not_matched_on_its_slot_space) {
    // the executed counts of the shipped file's reserve (SPEC: max_passes 8, core 16). A geometry
    // built on the slot space is not this artifact's block count, and admitting it would make the
    // tier depend on LLAMA_QWEN35_LOOP_PASSES: 176 rows at the default reserve, 112 at 4 passes.
    for (int rows : {176, 112, 80, 352}) {
        ModelGeometry g = qwen35_agent();
        g.n_layer       = rows;
        CHECK(a("qwen35_loop", g).model == AdmittedModel::Qwen35);   // the family is still named
        CHECK(a("qwen35_loop", g).tier == AdmissionTier::Runs);      // but this is not its blocks
    }
}

// Nanbeige 4.3 3B (`nanbeige`, the pin's looped trunk, contrib/llama.cpp 0618): 22 physical
// blocks at 2 loops; the backend hands admission llama_model_n_layer_physical (22), the same
// choice dory, inkling2_loop and qwen35_loop make - the executed count (44) is the KV space,
// not the identity (core/nanbeige.h). No card row yet: the tier is not upgraded (TQ #470).
TEST(admission_nanbeige_43_3b_is_named_at_runs) {
    const ModelGeometry g = nanbeige_43_3b();   // 22 physical blocks, the shipped file
    CHECK(a("nanbeige", g).model == AdmittedModel::Nanbeige43_3B);
    CHECK(a("nanbeige", g).tier == AdmissionTier::Runs);
    CHECK(dialect_of(a("nanbeige", g).model) == ChatDialect::Qwen);
    // the executed count is not the identity: a geometry on the slot space (44) is not this file
    ModelGeometry slot_space = nanbeige_43_3b();
    slot_space.n_layer = 44;
    CHECK(a("nanbeige", slot_space).model != AdmittedModel::Nanbeige43_3B);
    // and a near miss is not admitted on the arch string alone
    ModelGeometry wrong = nanbeige_43_3b();
    wrong.n_embd = 2560;
    CHECK(a("nanbeige", wrong).model != AdmittedModel::Nanbeige43_3B);
}

// Neutrino-2 (`inkling2_loop` with `inkling2_loop.fv51 = true`, TQ #460): Fermion Research's
// compression of Inkling-2-Mini at the same physical geometry - 24 blocks, 2304 wide, 24/8 heads,
// key length 128, 200,058 unpadded tokens - so the fv51 flag is what tells the two files apart
// (core/admission.cpp). The dialect is Inkling's (the bundled template writes the identical
// framing, core/neutrino2.h); the backend hands admission llama_model_n_layer_physical, as for
// Inkling. No card row yet: the tier is "runs" until the B60 window measures it (TQ #461).
TEST(admission_neutrino2_is_named_at_runs) {
    const ModelGeometry g = neutrino2();   // the shipped file's geometry, fv51 set
    CHECK(a("inkling2_loop", g).model == AdmittedModel::Neutrino2);
    CHECK(a("inkling2_loop", g).tier == AdmissionTier::Runs);
    CHECK(dialect_of(a("inkling2_loop", g).model) == ChatDialect::Inkling);
    // the uncompressed file at the same geometry keeps its own identity and tier: an fv51 file is
    // never admitted as the model it compresses, whose "optimized for" row measured another path
    ModelGeometry uncompressed = neutrino2();
    uncompressed.fv51          = false;
    CHECK(a("inkling2_loop", uncompressed).model == AdmittedModel::Inkling2Mini);
    CHECK(a("inkling2_loop", uncompressed).tier == AdmissionTier::Optimized);
    // an fv51 file at a near-miss geometry takes no identity at all: "runs", neutral, the
    // template probe deciding the dialect
    ModelGeometry near_miss = neutrino2();
    near_miss.n_layer       = 23;
    CHECK(a("inkling2_loop", near_miss).model == AdmittedModel::None);
    CHECK(a("inkling2_loop", near_miss).tier == AdmissionTier::Runs);
    // and the executed count is not the identity: a geometry on the 48-slot space is not this file
    ModelGeometry slot_space = neutrino2();
    slot_space.n_layer       = 48;
    CHECK(a("inkling2_loop", slot_space).model != AdmittedModel::Neutrino2);
}

// The accessor is the fix: a call site that reads the plain count silently serves the shipped file
// as an unknown size, so the branch has to name the looped arch next to dory and inkling2_loop
// (and nanbeige, TQ #470: its 44 executed layers are the KV space, the 22 blocks the weights).
TEST(the_backend_admits_a_looped_file_on_physical_blocks) {
    std::ifstream in(std::string(ARCINT_SOURCE_DIR) + "/src/exec/backend_llama.cpp");
    CHECK(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    std::string nows;
    for (char c : ss.str())
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') nows += c;
    CHECK(nows.find("(a==\"dory\"||dory2_arch(a)||a==\"inkling2_loop\"||a==\"qwen35_loop\"||a==\"nanbeige\")?llama_model_n_layer_physical(model_)") !=
          std::string::npos);
}

TEST(admission_a_looped_file_of_another_size_keeps_no_promise) {
    for (int field = 0; field < 5; ++field) {
        ModelGeometry g = qwen35_agent();
        switch (field) {
            case 0: g.n_embd = 2560; break;      // a looped Flash-Next-sized file
            case 1: g.n_head = 16; break;
            case 2: g.n_head_kv = 2; break;
            case 3: g.head_dim = 128; break;
            default: g.n_vocab = 152064; break;
        }
        const Admission d = a("qwen35_loop", g);
        CHECK(d.model == AdmittedModel::Qwen35);   // the family is named by the arch
        CHECK(d.tier == AdmissionTier::Runs);       // but it is not the measured size
    }
    // blocks the weights do not have are not the measured size, whichever count they came from
    ModelGeometry wide = qwen35_agent();
    wide.n_layer = 92;
    CHECK(a("qwen35_loop", wide).tier == AdmissionTier::Runs);
    // a looped file with no rows named is not a geometry match either
    ModelGeometry blank = qwen35_agent();
    blank.n_layer = 0;
    CHECK(a("qwen35_loop", blank).tier == AdmissionTier::Runs);
}

TEST(admission_the_looped_editions_of_other_families_are_not_touched_here) {
    // the looped Flash-Next file is the sibling package's arch (its loader is 0409-0413, its
    // admission is not this item): it stays without an identity until that package says otherwise
    CHECK(a("qwen4exp_loop", qwen4exp_flash()).model == AdmittedModel::None);
    CHECK(a("qwen4exp_loop", qwen4exp_flash()).tier == AdmissionTier::Runs);
}

TEST(admission_any_unknown_architecture_is_runs) {
    const ModelGeometry none{};
    for (const char* arch : {"mamba", "qwen3", "gemma3", "granitehybrid", "granitemoe", "whisper"}) {
        const Admission d = a(arch, none);
        CHECK(d.model == AdmittedModel::None);
        CHECK(d.tier == AdmissionTier::Runs);
    }
}

TEST(admission_dialects_and_the_runs_neutral_default) {
    CHECK(dialect_of(AdmittedModel::Gemma4E4B) == ChatDialect::Gemma4);
    CHECK(dialect_of(AdmittedModel::MistralSmall24B) == ChatDialect::Extended);
    CHECK(dialect_of(AdmittedModel::Granite8B) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Dory1_0_4B) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Dory1_0_4B).thinks_by_default());
    CHECK(!dialect_of(AdmittedModel::Dory1_0_4B).replays_arguments_as_object());
    // Dory 2.0's own dialect: the same think pair, a template that reads medium_effort and
    // a bracketed kDory2ToolCalls/kDory2Args form next to the template's Qwen3-Coder XML one
    CHECK(dialect_of(AdmittedModel::Dory2_0_4B) == ChatDialect::Dory2);
    CHECK(dialect_of(AdmittedModel::Dory2_0_4B).dory2());
    CHECK(dialect_of(AdmittedModel::Dory2_0_4B).thinks_by_default());
    CHECK(dialect_of(AdmittedModel::Dory2_0_4B).replays_arguments_as_object());
    CHECK(!dialect_of(AdmittedModel::Dory2_0_4B).names_tool_results());
    CHECK(!dialect_of(AdmittedModel::Dory2_0_4B).replays_reasoning_as_thinking());
    CHECK(dialect_of(AdmittedModel::Qwen35) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Qwen35Moe) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Qwen4Exp) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Qwen2Vl) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Llama2_7B) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::Qwen3Tts) == ChatDialect::Qwen);
    CHECK(dialect_of(AdmittedModel::GptOss) == ChatDialect::Harmony);   // its template agrees; the table also names it
    CHECK(dialect_of(AdmittedModel::GptOss).harmony());
    CHECK(dialect_of(AdmittedModel::None) == ChatDialect::Neutral);
    CHECK(dialect_of(AdmittedModel::None).neutral());
}

TEST(runs_the_neutral_dialect_becomes_qwen_only_from_the_template) {
    const std::string qwen_open = std::string(tool_call_open(ChatDialect(ChatDialect::Qwen)));
    const std::string plain     = "a template with no call form";
    CHECK(dialect_from_template(qwen_open, ChatDialect(ChatDialect::Neutral)) == ChatDialect::Qwen);
    CHECK(dialect_from_template(plain, ChatDialect(ChatDialect::Neutral)) == ChatDialect::Neutral);   // red: a guess would make it Qwen
    // a family that is Qwen by identity keeps it even without the form in this template
    CHECK(dialect_from_template(plain, ChatDialect(ChatDialect::Qwen)) == ChatDialect::Qwen);
}

TEST(runs_builds_no_renderer_material_and_no_token_mode) {
    // The tier's answer, for a dialect the template does not name: no material, no token mode.
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Neutral)));
    CHECK(runs_builds_renderer(AdmissionTier::Verified, ChatDialect(ChatDialect::Neutral)));    // red: a "runs" build would advertise Qwen parser rows
    CHECK(runs_builds_renderer(AdmissionTier::Optimized, ChatDialect(ChatDialect::Neutral)));
    // The exception is the DIALECT's, not the model name's: a runs unit that speaks Harmony
    // builds the material of the framing its template carries. One line, core/admission.cpp.
    CHECK(runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Harmony)));        // red before the exception
    // Every other dialect keeps the tier's answer (a Qwen runs unit builds nothing today, and
    // Extended/Gemma4/Inkling are refused their parser rows by the branch after this one).
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Qwen)));
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Extended)));
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Gemma4)));
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Inkling)));
    CHECK(!runs_builds_renderer(AdmissionTier::Runs, ChatDialect(ChatDialect::Dory2)));
    // Above the tier the dialect does not decide anything: every dialect builds.
    CHECK(runs_builds_renderer(AdmissionTier::Verified, ChatDialect(ChatDialect::Harmony)));
    CHECK(runs_builds_renderer(AdmissionTier::Optimized, ChatDialect(ChatDialect::Neutral)));
}

TEST(runs_parses_no_tool_calls_and_refuses_the_grammar) {
    const std::string text = "an answer that writes the Qwen call form";
    const ToolCallParse p = parse_tool_calls(text, ChatDialect(ChatDialect::Neutral));
    CHECK(p.calls.empty());
    CHECK(p.content == text);   // no tag is eaten, unlike the Qwen parser (the red case)
    CHECK(!runs_may_use_tool_grammar(AdmissionTier::Runs));
    CHECK(runs_may_use_tool_grammar(AdmissionTier::Verified));
    CHECK(runs_may_use_tool_grammar(AdmissionTier::Optimized));
}

TEST(runs_a_chat_route_without_a_template_names_completions) {
    const std::string no = runs_no_chat_template_refusal();
    CHECK(no.find("no chat template") != std::string::npos);
    CHECK(no.find("/v1/completions") != std::string::npos);
    CHECK(no.find("ChatML") == std::string::npos);   // red: a guess would never be named as served
}

TEST(runs_the_start_warning_counts_the_downgrades_and_splits) {
    const std::string w = runs_start_warning(AdmissionTier::Runs, 3, 17, 4, 2, ChatDialect(ChatDialect::Neutral));
    CHECK(w.find("3 downgrade key") != std::string::npos);
    CHECK(w.find("17 placement") != std::string::npos);
    CHECK(w.find("4 prompt / 2 token") != std::string::npos);
    CHECK(w.find("token mode off") != std::string::npos);
    CHECK(w.find("--tool-grammar refused") != std::string::npos);
    // The served line's bytes are the contract: the neutral unit's warning is what it was
    // before the dialect entered the decision, unchanged.
    CHECK(w == "admission: tier runs (no promise): 3 downgrade key(s), 17 placement(s) on the CPU-side path, "
               "graph splits 4 prompt / 2 token; renderer material and token mode off; the known dialect is kept "
               "for a table-named model and the neutral one otherwise, which parses no tool calls unless the "
               "template carries the Qwen form; --tool-grammar refused; a chat route without a template answers 400");
    CHECK(runs_start_warning(AdmissionTier::Verified, 0, 0, 0, 0, ChatDialect(ChatDialect::Neutral)).empty());   // red: a promise tier warns nothing
}

TEST(checkpoints_the_flag_is_refused_where_nothing_can_be_snapshotted) {
    CHECK(!checkpoints_refusal(true, false, "gemma4").empty());
    CHECK(checkpoints_refusal(true, false, "gemma4").find("gemma4") != std::string::npos);
    CHECK(checkpoints_refusal(true, true, "qwen35moe").empty());
}

TEST(checkpoints_the_default_is_not_a_request) {
    CHECK(checkpoints_refusal(false, false, "llama").empty());
    CHECK(checkpoints_refusal(false, true, "qwen35").empty());
}
