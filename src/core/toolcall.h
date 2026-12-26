#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "core/dialect.h"

// DESIGN.md §3.7: the models' native tool-call output is parsed server-side
// into OpenAI-shaped `tool_calls`. arcint parses, never executes.
//
// Two wire forms are handled, because the target set spans both:
//
//   <tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>   (Qwen chat)
//
//   <tool_call>                                                   (Qwen coder, Dory 2.0)
//   <function=f>
//   <parameter=a>
//   1
//   </parameter>
//   </function>
//   </tool_call>
//
//   kDory2ToolCalls/kDory2Args{"a": 1}                                 (Dory 2.0 bracketed form)
//
//   to=functions.NAME[ <|constrain|>json]<|message|>{"a": 1}<|end|>   (Harmony)
//
// Callers must not invoke the parser at all when the request declared no
// tools: a parser that eats tags on tool-less requests makes the content
// silently vanish, which the fleet's proxy learned the expensive way.
namespace lgc {

struct ChatRequest;

struct ToolCall {
    // Deterministic ("call_N") rather than random, so the same request gives
    // the same ids. The parser numbers a turn's calls from call_0; a route that
    // answers a request renumbers them after its history (number_calls below),
    // so ids stay unique across the turns of a conversation.
    std::string id;
    std::string name;
    std::string arguments;  // compact JSON object, as OpenAI defines the field
    // --tool-call-cut item (DESIGN.md §3.7): the call's block ran to the end of the
    // turn's text after its function name was complete. Only the last call of a
    // parse can be incomplete; its `arguments` are the generated prefix and are
    // valid JSON only when they were generated in full.
    bool        incomplete = false;
};

// tool name -> (parameter name -> JSON type from the declared schema).
using ParamTypes  = std::map<std::string, std::string>;
using ToolSchemas = std::map<std::string, ParamTypes>;

struct ToolCallParse {
    // The text with the parsed blocks removed, untrimmed: it is exactly the
    // concatenation of the segments outside the <tool_call> blocks, so a
    // streaming caller that already sent the text before the first block can
    // send the remainder as a plain suffix.
    std::string content;
    std::vector<ToolCall> calls;

    // An opening <tool_call> was never closed. The unterminated remainder is
    // left in `content` verbatim rather than dropped.
    bool truncated = false;

    // Why a block was returned as raw content, for the log line
    // (tool_call_reject_message). Set by the Inkling and Harmony parsers, whose
    // `truncated` covers several different rejects of a block that may well be
    // terminated: no `{` after the call marker, an object that never closes
    // (unbalanced braces or an unclosed string), a JSON parse error (its
    // message), a name / args mismatch or a name no schema declares, no block
    // closer right after the object. `reject_offset` is the byte of the failure
    // counted from the block's header. Empty / npos for the other dialects,
    // whose only reject is a missing closer.
    std::string reject_reason;
    size_t      reject_offset = std::string::npos;
};

// The log line's text for a parse with `truncated` set, without the
// "returned as raw content" tail the callers add: the Qwen and Gemma forms
// keep "unterminated <opener> block"; a parse that names its reason says
// "<opener> block rejected: <reason> (at byte N of the block)".
std::string tool_call_reject_message(const ToolCallParse& parsed, ChatDialect dialect);

// How a parse treats a block that runs to the end of the text (DESIGN.md §3.7).
//   text           the block is returned as content (`truncated`), as always.
//   cut_call       the turn ended on its budget, the loop guard or a cancel: a
//                  block whose function name is complete is the last call,
//                  `incomplete`, its arguments the generated prefix; without a
//                  complete name the block is content, as with `text`.
//   cut_call_stop  the turn ended on a natural stop: as cut_call, except that an
//                  XML-form block whose function closer was generated is a
//                  complete call with today's arguments (only the wrapper's
//                  closer is missing).
//   eog_call_stop  the dialect's own call closer is an end-of-generation token
//                  (Harmony's `<|call|>`): a turn that stopped with the arguments
//                  object whole and no closer bytes left is a complete call, not
//                  a cut. A partial closer at the end of the text is still a cut
//                  (the turn stopped inside the marker), and every other finish
//                  reads as cut_call_stop.
enum class ParseEnd { text, cut_call, cut_call_stop, eog_call_stop };

// `schemas` is optional. When present, the XML form's string parameter values
// are coerced to the declared JSON types; without it every value stays a
// string, which is the true reading of the wire format.
ToolCallParse parse_qwen_tool_calls(std::string_view text, const ToolSchemas* schemas = nullptr,
                                    ParseEnd end = ParseEnd::text);

// Gemma 4's form (ChatDialect::Gemma4): its own tool-call marker pair around
// the word call, a colon, the function name and a brace-delimited list of
// key:value pairs. A string value sits between two string delimiters (single
// special tokens, core/markers.h), a number, a boolean or null stands bare, and
// an object or an array nests in the same form. Keys are bare words (a key in
// the string delimiter is read too). Where `schemas` declares a parameter a
// string, a bare value is kept as the string it was written as.
// Dispatches on the dialect: Gemma4 takes the form above, every other dialect
// the Qwen forms, Inkling its own; `end` as in parse_qwen_tool_calls.
ToolCallParse parse_tool_calls(std::string_view text, ChatDialect dialect, const ToolSchemas* schemas = nullptr,
                               ParseEnd end = ParseEnd::text);

// Dory 2.0's call forms (ChatDialect::Dory2): the template's Qwen3-Coder XML
// (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`,
// and the Qwen JSON body) plus the vocabulary's bracketed alternative
// `kDory2ToolCalls/kDory2Args{...}` (core/markers.h: kDory2ToolCalls/kDory2Args;
// `kDory2ToolCalls` is one special token in the file's vocabulary, id 9). A turn
// may mix both; blocks are read in text order, the bracket call's arguments are
// the JSON object after kDory2Args. Bracketed blocks have no wrapper closer: the
// object's closing brace is the call's end, and a turn stop or budget cut
// inside the object emits the call incomplete (ParseEnd) or the block as raw
// content (ParseEnd::text), per the rule in parse_tool_calls.
ToolCallParse parse_dory2_tool_calls(std::string_view text, const ToolSchemas* schemas = nullptr,
                                     ParseEnd end = ParseEnd::text);

// Tool call ids unique across turns. A template may look a tool result's
// function name up by its tool_call_id over the whole history (Inkling 2 Mini's
// does, and concatenates every match): two turns that both minted call_0 then
// render a header naming both functions, which rewrites earlier prompt text and
// defeats the lane's prefix reuse. The rule, one for every route that emits
// ids: a response's calls are numbered after the highest call_N already in the
// request's history (assistant tool_calls ids and tool messages' tool_call_id;
// the Responses route maps its function_call / function_call_output call_ids
// onto these fields). An id not of the form call_<decimal digits> is ignored
// for the offset. Deterministic: the same request gives the same ids.
//
// next_call_index: 0 for a history without any call_N id, else max(N) + 1.
size_t next_call_index(const ChatRequest& req);
// Sets calls[i].id = "call_{base + i}".
void number_calls(std::vector<ToolCall>& calls, size_t base);

// The marker that starts / ends a call in this dialect: the streaming callers
// hold the text back from the opener on, and need it spelled once, from here.
// Harmony's call has no opener token of its own: both of its orders carry the
// recipient, so the anchor is `to=functions.` (the channel on its own is a
// visible message, not a call) and the closer is the block's `<|end|>`.
std::string_view tool_call_open(ChatDialect dialect);
std::string_view tool_call_close(ChatDialect dialect);

// Where that marker stops a stream. `tool_call_open` says which text first
// identifies a call; this says which byte of the streamed text a client must
// not see, because a dialect that frames its calls with block markers writes
// the call's header into the content stream and the header belongs to the
// frame, not to the answer. npos when the text holds no call begin.
// scan_from is the caller's resume point (the overlap of a marker straddling
// two pieces is already in the text before it). `opener` is the marker the
// caller searches for: the request's own, so a route that was handed one keeps
// holding back exactly what it held back before this existed.
std::size_t tool_call_hold_point(std::string_view text, std::size_t scan_from, ChatDialect dialect,
                                 std::string_view opener);
// How many trailing bytes of a stream tail to keep back: enough for a marker
// that is only partly there, plus - for Harmony - the block's own framing, so a
// header that is not yet decided and a closer spelled in text stay unseen. A
// stream that never writes a call header holds nothing extra.
std::size_t tool_call_partial_hold(std::string_view text, ChatDialect dialect,
                                   std::string_view opener);
// How many bytes of an already-streamed tail the caller must re-scan: the
// longest opener marker this dialect holds back, minus one (the overlap of a
// marker straddling the boundary). Dory 2.0 has two (the template's
// `<tool_call>` and the vocabulary's `kDory2ToolCalls`, the longer one).
std::size_t tool_call_scan_overlap(ChatDialect dialect, std::string_view opener);

// The coder's call tags, written once here so the parser and the grammar
// (clean-turns step 2) cannot drift. The open/close are single special tokens
// on the coder vocabulary (measured); the inner tags are spelled as text.
struct ToolCallTags {
    std::string_view open;      // the tool-call opener
    std::string_view close;     // the tool-call closer
    std::string_view fn_open;   // the function opener prefix
    std::string_view fn_close;  // the function closer
    std::string_view param_open; // the parameter opener prefix
    std::string_view param_end;  // the parameter closer
};
const ToolCallTags& tool_call_tags();

}  // namespace lgc
