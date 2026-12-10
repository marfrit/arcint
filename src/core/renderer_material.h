#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/dialect.h"
#include "core/toolcall.h"

// feyntalk W6a (docs/campaigns/feyntalk.md, D4): the renderer material the
// gateway consumes. The backend reads its artifact once at load and fills the
// parts; this assembler adds the schema version and the canonical hash over the
// five hashable parts. `model` is volatile (names) and is excluded from the
// hash. Nothing here is in the generation path.
namespace lgc {

struct RendererMaterialParts {
    nlohmann::json model;           // served_id, canonical_id, quant, arch
    nlohmann::json decode;          // pieces_b64[id] == decode_one(id), eos, eog_ids
    nlohmann::json encode;          // raw tokens, merges, token_types, pre, add_bos, special_text
    nlohmann::json chat_template;   // text, source
    nlohmann::json special_tokens;  // think ids, tool-call ids and texts
    nlohmann::json parser;          // parser hints
};

// The vocabulary lookup a material's marker ids come from: the backend's
// Tokenizer::special_ids, never an id table written down twice. The token
// stream reads its own channel and message ids through the same function and
// the same marker constants (core/markers.h), so what the renderer is told to
// suppress and what the stream suppresses cannot drift apart.
using MarkerIds = std::function<std::vector<int>(std::string_view)>;

// What a material says about tool calls: the `special_tokens` rows (`tool_call`
// here, plus `frame` for a dialect whose tokens frame blocks) and the
// `parser.tool_calls` value that shape names. A dialect without a block frame
// keeps the tag rows and "qwen3-coder/1"; Harmony's calls are named by the
// header's recipient, not by a tag group, so its rows carry the frame and the
// "harmony/1" form.
struct CallMaterial {
    nlohmann::json special_tokens;   // tool_call, and frame when the tokens frame blocks
    std::string    tool_calls;       // the parser.tool_calls value this shape names
};

CallMaterial build_call_material(ChatDialect dialect, const ToolCallTags& tags,
                                 const MarkerIds& ids_of);

// {schema, hash, model, decode, encode, chat_template, special_tokens, parser}
// Never throws (W6a review, finding 2): the canonical hash admits valid UTF-8
// only, and a raw-byte vocabulary's token text is not valid UTF-8. An optional
// feature must not abort a unit's load or throw in the endpoint, so a part the
// hash cannot encode returns a null json and sets `why`.
nlohmann::json assemble_renderer_material(const RendererMaterialParts& parts,
                                           std::string* why = nullptr);

// W6 follow-up 2: the cheap pre-flight at load. The canonical hash and the
// served body's dump admit valid UTF-8 only; a vocabulary or template whose
// text is not valid UTF-8 cannot serve the material. Checking it here keeps
// `/props` accurate from the first second instead of until the first GET. The
// caller supplies one string view per id (the vocabulary's text) and the
// template text; no copy.
bool renderer_text_utf8_ok(int count, const std::function<std::string_view(int)>& text_of,
                           std::string_view template_text);

}  // namespace lgc
