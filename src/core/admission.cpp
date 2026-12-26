#include "core/admission.h"

#include <string>

namespace lgc {
namespace {

bool is_mistral_small_24b(std::string_view arch, const ModelGeometry& g) {
    return arch == "llama" && g.n_layer == 40 && g.n_embd == 5120 && g.n_head == 32 && g.n_head_kv == 8 &&
           g.head_dim == 128 && g.n_vocab == 131072;
}

bool is_llama2_7b(std::string_view arch, const ModelGeometry& g) {
    return arch == "llama" && g.n_layer == 32 && g.n_embd == 4096 && g.n_head == 32 && g.n_head_kv == 32 &&
           g.n_vocab == 32000;
}

// Gemma 4 E4B (the 4-billion-effective-parameter edition): 42 layers, 2560
// wide, 8 query heads over 2 KV heads, a global-attention key length of 512,
// 262,144 tokens (`code`: the GGUF's metadata). The other Gemma 4 sizes are "runs".
bool is_gemma4_e4b(std::string_view arch, const ModelGeometry& g) {
    return arch == "gemma4" && g.n_layer == 42 && g.n_embd == 2560 && g.n_head == 8 && g.n_head_kv == 2 &&
           g.head_dim == 512 && g.n_vocab == 262144;
}

// Granite 4.2 8B, the dense edition: 40 layers, 4096 wide, 32 query heads over
// 8 KV heads, 100,352 tokens (`code`: the GGUF's metadata; the file carries no
// key length, it is the 4096 / 32 = 128 of the head split). The 'granite'
// architecture also covers other sizes, which are "runs".
bool is_granite_8b(std::string_view arch, const ModelGeometry& g) {
    return arch == "granite" && g.n_layer == 40 && g.n_embd == 4096 && g.n_head == 32 && g.n_head_kv == 8 &&
           g.n_vocab == 100352;
}

// Dory1.0-4B (NVIDIA's looped nGPT, `dory`): 72 PHYSICAL blocks (16 input, 40 recurrent,
// 16 output), 2560 wide, 16 query heads over 4 KV heads, key length 256, 131,072 tokens
// (`code`: the GGUF's metadata). `llama_model_n_layer` reports the executed count (112 at
// 2 loops, 192 at 4), so the backend passes llama_model_n_layer_physical here. The loop
// count is not part of the identity: 1 to 4 run over the same weights (core/dory.h).
bool is_dory_4b(std::string_view arch, const ModelGeometry& g) {
    return arch == "dory" && g.n_layer == 72 && g.n_embd == 2560 && g.n_head == 16 && g.n_head_kv == 4 &&
           g.head_dim == 256 && g.n_vocab == 131072;
}

// Dory 2.0 4B ('dory2', NVIDIA's looped hybrid GDP + NoPE attention + ReLU2 model): 52 PHYSICAL
// blocks (14 input, 24 recurrent, 14 output), pattern M*- (M GDP, * attention, - MLP), 3072 wide,
// 24 query heads over 8 KV heads, key length 128, 131,072 tokens (`code`: the GGUF's metadata).
// `llama_model_n_layer` reports the executed count (52 at 1 loop, 76 at 2, 100 at 3, 124 at 4), so
// the backend passes llama_model_n_layer_physical here. The loop count is not part of the identity:
// 1 to 4 run over the same weights (core/dory.h; contrib/llama.cpp patch 0615).
bool is_dory2_4b(std::string_view arch, const ModelGeometry& g) {
    return arch == "dory2" && g.n_layer == 52 && g.n_embd == 3072 && g.n_head == 24 && g.n_head_kv == 8 &&
           g.head_dim == 128 && g.n_vocab == 131072;
}

// Inkling 2 Mini (Thinking Machines, `inkling2_loop`): 24 PHYSICAL blocks, 2304 wide, 24 query heads
// over 8 KV heads, key length 128, 200,058 tokens (`code`: the GGUF's metadata; the vocabulary is the
// unpadded count llama_vocab_n_tokens reports, the file pads its embedding rows to 201,024). The core
// blocks 6-17 run three times through cache slots, so, as for Dory, the backend passes the physical count.
bool is_inkling2_mini(std::string_view arch, const ModelGeometry& g) {
    return arch == "inkling2_loop" && g.n_layer == 24 && g.n_embd == 2304 && g.n_head == 24 && g.n_head_kv == 8 &&
           g.head_dim == 128 && g.n_vocab == 200058;
}

// Neutrino-2 (Fermion Research's compression of Inkling-2-Mini, `inkling2_loop`
// with `inkling2_loop.fv51 = true`): the same physical geometry as Inkling 2
// Mini - 24 blocks, 2304 wide, 24 query heads over 8 KV heads, key length 128,
// 200,058 unpadded tokens (`code`: the GGUF's metadata) - so the fv51 flag is
// what tells the two files apart (the converter writes it, contrib/llama.cpp
// 0616; the pin reads it back, 0617). The backend passes
// llama_model_n_layer_physical, as for Inkling. No card row yet: the tier is
// "runs" until the B60 window measures it (TQ #461).
bool is_neutrino2(std::string_view arch, const ModelGeometry& g) {
    return arch == "inkling2_loop" && g.fv51 && g.n_layer == 24 && g.n_embd == 2304 && g.n_head == 24 &&
           g.n_head_kv == 8 && g.head_dim == 128 && g.n_vocab == 200058;
}

// Nanbeige 4.3 3B ('nanbeige', the pin's looped trunk, contrib/llama.cpp 0618): 22 PHYSICAL
// blocks, 3072 wide, 48 query heads over 8 KV heads, key length 128, 166,144 tokens (`code`: the
// GGUF's header). The trunk runs num_loops passes (2 in the shipped file) over the same weights,
// one KV slot per pass, so llama_model_n_layer reports the executed count (44 at 2 loops) and the
// backend passes llama_model_n_layer_physical (22) here, as for Dory and Inkling. The loop count
// is not part of the identity: the passes run over the same weights (core/nanbeige.h). No card
// row yet: the B60/B70 real-weight evaluation is owed (TQ #470, review).
bool is_nanbeige_43_3b(std::string_view arch, const ModelGeometry& g) {
    return arch == "nanbeige" && g.n_layer == 22 && g.n_embd == 3072 && g.n_head == 48 && g.n_head_kv == 8 &&
           g.head_dim == 128 && g.n_vocab == 166144;
}

// The measured sizes of the families admitted at any size today (`code`: the files' metadata;
// the tier decision 2026-11-23 keeps only these at "optimized for" or "verified", every other
// size becomes "runs").
bool is_qwen35_agent(std::string_view arch, const ModelGeometry& g) {
    return arch == "qwen35" && g.n_layer == 64 && g.n_embd == 5120 && g.n_head == 24 && g.n_head_kv == 4 &&
           g.head_dim == 256 && g.n_vocab == 248320;   // Qwen3.8-27B, the dense agent
}

// The looped edition of that same agent (`qwen35_loop`: Qwen3.8-27B-Loop, the loop series 0414-0422) —
// the same weights read by the same trunk, the same widths, the same dialect, admitted under the same
// tier (operator 06.12.2026). The count it is matched on is the PHYSICAL block count, 64 as for the
// plain file: what the loop adds is a cache-slot space — the shipped file is 64 blocks with a 16-block
// core (prelude 0..23, core 24..39, coda 40..63) and a reserve of 8 passes, so its row space is
// 64 + 7 x 16 = 176 and the engine's plain count answers that (`code`: 0415's n_slot = n_phys +
// (reserved - 1) * n_core, then n_layer_all = n_slot + n_nextn) — and the reserve is a memory knob the
// operator may lower. An identity that moved with it would move the dialect and the tier with it, so
// the count here has to be the one the weights have: the backend passes llama_model_n_layer_physical,
// as it does for dory and inkling2_loop. What makes the file the measured artifact is the arch name —
// which only a GGUF with a valid loop schema gets, the loader refusing one without it — plus the widths
// and the vocabulary of is_qwen35_agent.
bool is_qwen35_loop_agent(std::string_view arch, const ModelGeometry& g) {
    return arch == "qwen35_loop" && g.n_layer == 64 && g.n_embd == 5120 && g.n_head == 24 &&
           g.n_head_kv == 4 && g.head_dim == 256 && g.n_vocab == 248320;
}

bool is_qwen35moe_coder(std::string_view arch, const ModelGeometry& g) {
    return arch == "qwen35moe" && g.n_layer == 40 && g.n_embd == 2048 && g.n_head == 16 && g.n_head_kv == 2 &&
           g.head_dim == 256 && g.n_vocab == 248320;   // Qwen3.6-27B-A3B, the coder. llama_model_n_layer is
                                                        // block_count minus the MTP (nextn) layers: the
                                                        // file's 41 blocks report 40, as the agent's 65 report 64
}

bool is_qwen4exp_flash(std::string_view arch, const ModelGeometry& g) {
    return arch == "qwen4exp" && g.n_layer == 48 && g.n_embd == 2560 && g.n_head == 24 && g.n_head_kv == 2 &&
           g.head_dim == 256 && g.n_vocab == 248320;   // Qwen3.8-Flash-Next
}

bool is_qwen2vl_7b(std::string_view arch, const ModelGeometry& g) {
    // the file carries no qwen2vl.attention.key_length, so head_dim reads 0 (absent); 3584 / 28 = 128
    return arch == "qwen2vl" && g.n_layer == 28 && g.n_embd == 3584 && g.n_head == 28 && g.n_head_kv == 4 &&
           (g.head_dim == 0 || g.head_dim == 128) && g.n_vocab == 152064;   // Qwen2.5-VL-7B: verified (the C1/C2 gate)
}

}  // namespace

std::string checkpoints_refusal(bool asked, bool can_snapshot, std::string_view arch) {
    if (!asked || can_snapshot) return {};
    return "--llama-checkpoints: a '" + std::string(arch) +
           "' model has no recurrent memory to snapshot (its attention cache trims); drop the flag or pass 0";
}

Admission admit_model(std::string_view arch, const ModelGeometry& g, bool tts) {
    if (tts && arch == "qwen3tts") return {AdmittedModel::Qwen3Tts, AdmissionTier::Verified};
    if (arch == "qwen35")
        return {AdmittedModel::Qwen35, is_qwen35_agent(arch, g) ? AdmissionTier::Optimized : AdmissionTier::Runs};
    // The looped edition of the measured agent is the same model family, so the same identity (and so the
    // same chat dialect) and the same tier. At T = 1 it is the plain file's trunk bit for bit (0414, 0415);
    // what a pass count above 1 is worth is the loop branch's acceptance measurement, not this table.
    if (arch == "qwen35_loop")
        return {AdmittedModel::Qwen35, is_qwen35_loop_agent(arch, g) ? AdmissionTier::Optimized : AdmissionTier::Runs};
    if (arch == "qwen35moe")
        return {AdmittedModel::Qwen35Moe, is_qwen35moe_coder(arch, g) ? AdmissionTier::Verified : AdmissionTier::Runs};
    if (arch == "qwen4exp")
        return {AdmittedModel::Qwen4Exp, is_qwen4exp_flash(arch, g) ? AdmissionTier::Optimized : AdmissionTier::Runs};
    if (arch == "qwen2vl")
        return {AdmittedModel::Qwen2Vl, is_qwen2vl_7b(arch, g) ? AdmissionTier::Verified : AdmissionTier::Runs};
    if (is_mistral_small_24b(arch, g)) return {AdmittedModel::MistralSmall24B, AdmissionTier::Runs};
    if (is_llama2_7b(arch, g)) return {AdmittedModel::Llama2_7B, AdmissionTier::Verified};
    if (is_gemma4_e4b(arch, g)) return {AdmittedModel::Gemma4E4B, AdmissionTier::Runs};
    if (is_granite_8b(arch, g)) return {AdmittedModel::Granite8B, AdmissionTier::Runs};
    if (is_dory_4b(arch, g)) return {AdmittedModel::Dory1_0_4B, AdmissionTier::Verified};
    if (is_dory2_4b(arch, g)) return {AdmittedModel::Dory2_0_4B, AdmissionTier::Runs};
    // Neutrino-2 before Inkling 2 Mini: the fv51 flag is what separates the two
    // files (the same physical geometry), and an fv51 file is never admitted as
    // the uncompressed model it compresses - the FV51 path is not the one
    // Inkling 2 Mini's "optimized for" row measured. A near-miss geometry on
    // an fv51 file takes no identity at all: "runs", neutral, the template probe
    // deciding the dialect.
    if (arch == "inkling2_loop" && g.fv51)
        return is_neutrino2(arch, g) ? Admission{AdmittedModel::Neutrino2, AdmissionTier::Runs}
                                     : Admission{AdmittedModel::None, AdmissionTier::Runs};
    if (is_inkling2_mini(arch, g)) return {AdmittedModel::Inkling2Mini, AdmissionTier::Optimized};
    if (is_nanbeige_43_3b(arch, g)) return {AdmittedModel::Nanbeige43_3B, AdmissionTier::Runs};
    // GPT-OSS: the architecture alone names it. No measured size, so no geometry row and the
    // "runs" tier: the Harmony dialect is set, token mode and --tool-grammar stay off.
    if (arch == "gpt-oss") return {AdmittedModel::GptOss, AdmissionTier::Runs};
    // Muse Glimmer: the architecture alone names it at tier "runs" (no measured size row yet);
    // the MuseGlimmer dialect handles recipient-framed reasoning and ATEM tool-call parsing.
    if (arch == "muse-glimmer") return {AdmittedModel::MuseGlimmer, AdmissionTier::Runs};
    // Anything libllama loads that the memory guard passed: no identity, neutral dialect.
    return {AdmittedModel::None, AdmissionTier::Runs};
}

const char* admission_tier_name(AdmissionTier t) {
    switch (t) {
        case AdmissionTier::Optimized: return "optimized for";
        case AdmissionTier::Verified: return "verified";
        default: return "runs";
    }
}

std::string tts_backbone_refusal(std::string_view arch, bool tts) {
    if (arch == "qwen3tts" && !tts)
        return "qwen3tts is an audio-generation backbone, not a language model: start with --tts for the speech routes";
    return {};
}

ChatDialect dialect_of(AdmittedModel m) {
    switch (m) {
        case AdmittedModel::MistralSmall24B: return ChatDialect::Extended;
        case AdmittedModel::Gemma4E4B: return ChatDialect::Gemma4;
        // Dory1.0-4B: ChatML framing, the plain think pair (the generation prompt ends inside the open
        // block when thinking is on, the template's default) and the Qwen coder's function/parameter
        // call form (`code`: the GGUF's template text; tests/test_chat_render.cpp, test_toolcall.cpp)
        case AdmittedModel::Dory1_0_4B: return ChatDialect::Qwen;
        // Dory 2.0-4B (Dory1.0-4B's template is byte-identical): ChatML framing, the plain think
        // pair, the template's enable_thinking/medium_effort switches, the Qwen coder call form
        // and the bracketed `kDory2ToolCalls/kDory2Args{...}` form (`code`: the GGUF's template and
        // token table; core/dialect.h, tests/test_chat_render.cpp)
        case AdmittedModel::Dory2_0_4B: return ChatDialect::Dory2;
        // Nanbeige 4.3 3B: the tree's default dialect for a family without its own (Qwen); the runs
        // tier parses no tool calls, and the file's template probe wins where it disagrees.
        case AdmittedModel::Nanbeige43_3B: return ChatDialect::Qwen;
        // Inkling 2 Mini: its own message-block framing and JSON calls (core/dialect.h)
        case AdmittedModel::Inkling2Mini: return ChatDialect::Inkling;
        // Neutrino-2: the same framing and call form as Inkling 2 Mini - its
        // bundled template writes the identical <|message_*|> / <|content_*|>
        // markers and call shape (core/neutrino2.h) - so the same dialect, and
        // the template probe agrees and wins where it disagrees.
        case AdmittedModel::Neutrino2: return ChatDialect::Inkling;
        // GPT-OSS: Harmony's framing; the template probe agrees and wins where it disagrees
        case AdmittedModel::GptOss: return ChatDialect::Harmony;
        // Muse Glimmer: recipient-framed reasoning and ATEM XML tool calls
        case AdmittedModel::MuseGlimmer: return ChatDialect::MuseGlimmer;
        case AdmittedModel::None: return ChatDialect::Neutral;
        default: return ChatDialect::Qwen;
    }
}

// The "runs" tier's material answer, in ONE line because it is ONE decision: the tier builds
// no material because a unit it cannot name parses no tool calls, and that reason is the
// DIALECT's, not the tier's -- the routes key the call parse on the dialect (api/handlers.cpp),
// so a runs unit whose served template frames calls in a form the parser reads is parsed on
// every tier already and its material describes bytes the unit really writes. Keyed on the
// dialect, never on a model name: an override is a flip here and nowhere else. It raises no
// tier and opens nothing else: --tool-grammar stays refused (runs_may_use_tool_grammar) and a
// unit with no template at all stays on the 400 path (exec/backend_llama.cpp).
bool runs_builds_renderer(AdmissionTier t, ChatDialect d) { return t != AdmissionTier::Runs || d.harmony(); }

bool runs_may_use_tool_grammar(AdmissionTier t) { return t != AdmissionTier::Runs; }

std::string runs_no_chat_template_refusal() { return "no chat template: use /v1/completions"; }

std::string runs_start_warning(AdmissionTier t, int downgrade_keys, uint64_t downgrade_occurrences,
                              int splits_pp, int splits_tg, ChatDialect d) {
    if (t != AdmissionTier::Runs) return {};
    // The line reads the decision above rather than repeating it, so it cannot claim a thing
    // the load did not do. A unit that builds keeps today's text byte for byte.
    const std::string material =
        runs_builds_renderer(t, d)
            ? "renderer material is built for the dialect's call framing, so token mode is ready"
            : "renderer material and token mode off; the known dialect is kept "
              "for a table-named model and the neutral one otherwise, which parses no tool calls unless the "
              "template carries the Qwen form";
    return "admission: tier runs (no promise): " + std::to_string(downgrade_keys) + " downgrade key(s), " +
           std::to_string(downgrade_occurrences) + " placement(s) on the CPU-side path, graph splits " +
           std::to_string(splits_pp) + " prompt / " + std::to_string(splits_tg) + " token; " + material +
           "; --tool-grammar refused; a chat route without a template answers 400";
}

}  // namespace lgc
