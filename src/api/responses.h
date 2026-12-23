#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "api/generate.h"
#include "api/handlers.h"
#include "core/chat.h"

// The Open Responses request surface (docs/campaigns/feyntalk.md W1): body →
// ResponseRequest (the mapped ChatRequest plus the spec fields the resource must
// echo), then ResponseRequest → PreparedChat through the one prepare_from_chat,
// then the non-streamed ResponseResource. The chat and completions routes are
// untouched by this module.
namespace lgc::api {

struct ResponseRequest {
    // The mapped chat request: messages (instructions as a leading system
    // message), flat tools, tool_choice, parallel_tool_calls, the sampler and
    // the thinking switch.
    ChatRequest chat;

    std::string instructions;               // echoed; "" when absent
    bool        has_instructions = false;

    nlohmann::json tools       = nlohmann::json::array();  // flat FunctionTool shape, echoed
    nlohmann::json tool_choice = "auto";                    // spec shape, echoed
    std::string    truncation  = "disabled";
    nlohmann::json text        = {{"format", {{"type", "text"}}}};
    // {effort, summary:null} when the request sent reasoning, otherwise null.
    nlohmann::json reasoning   = nullptr;
    nlohmann::json metadata    = nullptr;
    bool           store       = true;
    bool           background  = false;
    std::string    service_tier = "default";
    std::string    safety_identifier;
    bool           has_safety_identifier = false;
    std::string    prompt_cache_key;
    bool           has_prompt_cache_key = false;
    int            max_output_tokens = 0;  // 0: not sent (the resource carries null)
    int            max_tool_calls    = 0;  // 0: not sent (always null in W1)
    std::string    previous_response_id;
    bool           has_previous_response_id = false;
    int            arcint_v = 1;
    // feyntalk W6a (docs/campaigns/feyntalk.md, D1/D4): token mode in the
    // arcint object. The gateway renders the prompt; the two hashes are
    // required and are checked before the slot. `input_ids` supplies exact
    // token ids directly, bypassing template rendering and tokenization.
    bool           token_mode = false;
    std::string    renderer_hash;         // "sha256:…" of the served material
    std::string    render_prompt_sha256;  // "sha256:…" of the gateway's render
    std::vector<int> input_ids;           // explicit prompt token ids (arcint.input_ids)
    // arcint.session / arcint.priority ("interactive" | "background"):
    // session groups responses for snapshot management; background priority
    // preserves the active slot's KV/checkpoints and prefers non-interactive
    // slots & background-first store eviction.
    std::string    session;
    bool           has_session = false;
    std::string    priority    = "interactive";
    bool           has_priority = false;
    // arcint.timings: the per-response timing object on the resource. Absent
    // keeps the resource byte-identical.
    bool           timings = false;
    // arcint.return_output_ids: sent (true or false), the terminal resource
    // carries arcint.output_ids_stored; true adds arcint.output_ids. Not sent
    // keeps every resource byte-identical.
    bool           has_return_output_ids = false;
    bool           return_output_ids     = false;
    // Reasoning items of the input: accepted, kept for the store (W3), never
    // rendered into the prompt — parity with /v1/chat/completions, which has no
    // reasoning replay.
    std::vector<nlohmann::json> reasoning_items;
};

// Everything a response request can get wrong becomes here, before a byte is
// committed, in the spec's error envelope: type `invalid_request`, code
// `unsupported_parameter` with the field path for a refused field, code
// `invalid_request` for a malformed body.
std::optional<HttpResult> parse_response_request(const nlohmann::json& body, ResponseRequest& out);

struct PreparedResponse {
    ResponseRequest req;
    PreparedChat    chat;   // the one prepare_from_chat result; id = resp-N
    // A continuation's slot affinity (docs/campaigns/feyntalk.md State): the
    // slot the referenced response ran on, tried non-blockingly before the
    // lane's ordinary acquire. -1: no affinity.
    int affinity_slot = -1;
    // True when arcint.priority == "background": prefer non-interactive slots
    // on multi-slot units and preserve existing slot KV on single-slot units.
    bool background_priority = false;
};

// Maps a parsed request onto prepare_from_chat, then numbers the response.
// previous_response_id is refused here in W1: no store exists yet, and the
// spec's answer for an unknown id is 400 previous_response_not_found (W3
// replaces the refusal with the lookup).
//
// `evict_on_error` gates the chain-eviction rule: a continuation the server
// answers 4xx evicts the entry it referenced, so a retry cannot silently
// continue from a state it treated as broken. The Responses generation route
// keeps that (true, the default). The /tokenize count path passes false: it is
// not a turn, and learning whether the next turn fits must not destroy the
// chain when it does not.
std::optional<HttpResult> prepare_response(const Context& ctx, ResponseRequest req,
                                           PreparedResponse& out, bool evict_on_error = true);

// A turn's output ids (docs/campaigns/feyntalk.md "Stored output_ids" (on tag qfndev-history)): the id of every segment
// drive handed out, in order, and the segments' text. `complete` only when every
// segment carried an id >= 0; a turn with a part of a piece (id -1) keeps no ids
// and no text.
struct OutputIds {
    std::vector<int> ids;
    std::string      text;
    bool             complete = false;
};
OutputIds output_ids_of(const std::vector<std::pair<std::string, int>>& segments);

// arcint.return_output_ids on a terminal resource's arcint object `ext`: only
// when the request sent the field, "v": 1 and "output_ids_stored": `stored`;
// with the field true and `with_array`, "output_ids" (the ids, or null when they
// are not complete).
void add_output_ids(nlohmann::json& ext, const ResponseRequest& req, const OutputIds& out,
                    bool stored, bool with_array);

// The complete ResponseResource for a finished turn: every required key of the
// 2026-04-24 OpenAPI document, output items (message, reasoning,
// function_call) and usage. `gen` carries the shared reasoning/tool-call split.
nlohmann::json response_resource(const ResponseRequest& req, const PreparedChat& prep,
                                 const ChatGeneration& gen, const OutputIds* out_ids = nullptr,
                                 bool out_ids_stored = false);

// The resource's variable half, shared by the non-streamed builder above and the
// SSE writer's snapshots: every other key is the request/preparation echo and is
// filled once, here.
struct ResponseParts {
    std::string    status            = "completed";
    nlohmann::json incomplete_details = nullptr;
    nlohmann::json output            = nlohmann::json::array();
    nlohmann::json usage             = nullptr;   // null while in_progress
    nlohmann::json error             = nullptr;
    bool           completed         = true;      // completed_at: set for completed only
    // The arcint extension object (loop-guard counters), present only when the
    // ladder moved (review F2); null keeps the resource's standard keys only.
    nlohmann::json arcint_ext        = nullptr;
};
nlohmann::json response_resource(const ResponseRequest& req, const PreparedChat& prep,
                                 const ResponseParts& parts);

// One non-streamed turn: drive the prepared input exactly as run_chat does,
// then build the resource. A stop signal is a 503 envelope, a gone client no
// body (HttpResult::gone). Generation exceptions are the spec's 500/400.
HttpResult run_response(const Context& ctx, PreparedResponse& prep, int slot);

// The admission refusal (review F1): the spec maps a busy service to 429
// too_many_requests/all_lanes_busy, while the chat route keeps its 503. The
// chat body's diagnostics — `slots` and, under named lanes, `lanes` — are
// copied into the 429 body, so a client can still tell why and retry.
HttpResult responses_busy(const HttpResult& chat_refusal);

}  // namespace lgc::api
