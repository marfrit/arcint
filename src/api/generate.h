#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "api/handlers.h"
#include "core/reasoning.h"
#include "core/stop.h"
#include "core/toolcall.h"
#include "exec/backend.h"

// The generation half shared by the chat, completions and Responses routes
// (docs/campaigns/feyntalk.md W1). Stop scanning, the reasoning split, tool-call
// parsing, the slot lines and the stats-to-JSON helpers live here once, so the
// Responses route cannot disagree with the chat route about any of them.
namespace lgc::api {

// Identifiers and timestamps. Deterministic rather than random: greedy output
// must be reproducible byte for byte (DESIGN §3.4), and a random id would break
// that in the response envelope even when every generated token matched.
std::string next_id(const char* prefix);
int64_t     now_seconds();

// The chat-shaped usage object (OpenAI's field names, so SDKs that model
// completion_tokens_details keep parsing).
nlohmann::json usage_json(const GenerationStats& stats);

// The per-response timing object, llama-server's names and meaning
// (prompt_n/prompt_ms, predicted_n/predicted_ms, cache_n, draft_n,
// draft_accepted). Sent only when the request sets arcint.timings, so an
// absent flag keeps every response body byte-identical.
nlohmann::json timings_json(const GenerationStats& stats);

// Whether the loop-guard ladder moved; the decode line and the response body
// carry the counters on this one condition. An eighth counter is added here,
// once.
bool loop_guard_moved(const GenerationStats& stats);

// --llama-dory-max-loops: the loop count the request ran at and whether a change of count made the
// slot's prompt be prefilled again. Present in a response on this one condition (the flag is on, so
// the backend named a count), as loop_guard is present when it moved: with the flag off no body
// changes. {"loops": N, "reprefill": bool}.
bool           dory_named(const GenerationStats& stats);
nlohmann::json dory_json(const GenerationStats& stats);

// feyntalk W3.5: the `truncation: "auto"` fit pass's numbers, once, for the
// non-streamed `arcint.truncated` object and the stream's arcint:truncated
// event: blocks dropped, tokens freed, prompt tokens before/after and the
// reserve the fit rule left for generation.
nlohmann::json truncation_json(const TruncationReport& truncation);

void log_slot_line(int slot, const char* phase, int tokens, double seconds, double rate,
                   const std::string& suffix = {});
// The per-request prefill/decode summary. `rid` is the request's X-Request-Id:
// the two slot lines and the abort line are matched to a caller's log line by
// it, so it rides on all three.
void log_stats(int slot, const GenerationStats& stats, FinishReason reason, std::string_view rid);

// `emit` receives the new piece, its token id and the full text accumulated so
// far (the piece is already appended). Returning false means the client is gone.
// `pieces`, when given, receives the same (text, id) segments the reasoning
// split reads, so text and id-based splits cannot disagree.
using EmitFn = std::function<bool(std::string_view piece, int token_id, const std::string& accumulated)>;

FinishReason drive(Backend& backend, const GenerationInput& in, int slot, const EmitFn& emit,
                   GenerationStats& stats, std::string& raw,
                   std::vector<std::pair<std::string, int>>* pieces = nullptr);

// What one non-streamed chat turn produced, after the shared stop scan and the
// reasoning/tool-call split. run_chat and the Responses resource builder both
// read this, so their content, reasoning and calls are the same bytes.
struct ChatGeneration {
    GenerationStats             stats;
    FinishReason                reason = FinishReason::Stop;
    std::string                 reasoning;
    bool                        reasoning_closed = false;  // the think block's closer was seen
    std::string                 content;
    std::vector<ToolCall>       calls;
    // --tool-call-cut item: the turn ended inside a call whose function name
    // was complete, so the last entry of `calls` is that cut call and carries
    // `incomplete`. False on every other turn and under `text`.
    bool                        any_incomplete = false;
    // Tokens that produced reasoning text (review R7). Exact where the split is
    // by tag ids (a token id is one accepted output token); 0 where the split is
    // textual, because a piece may carry an opener, reasoning and a closer at
    // once and the piece count is then not a token count.
    int                         reasoning_tokens = 0;
    // ARCINT_RAW_TRACE: keep the text handed to the tool-call parser (the
    // split's content) in parse_input. Off by default: nothing is copied.
    bool                        keep_parse_input = false;
    std::string                 parse_input;
};

// The split the non-streaming chat path has always used: token ids when the
// artifact spells a tag as one special token, the text split otherwise, then
// the Qwen tool-call parse when the request declared tools. `reason` is the
// turn's finish: under --tool-call-cut item it decides whether the turn's last
// block is a cut call, and a natural stop may still complete an XML call whose
// function closer was generated.
void finish_chat_generation(const PreparedChat& prep,
                            const std::vector<std::pair<std::string, int>>& pieces,
                            const std::string& raw, ChatGeneration& out, FinishReason reason);

}  // namespace lgc::api
