#pragma once
#include <string_view>

namespace lgc {

// The chat-template markers this engine parses or renders, in one place and
// assembled from parts. No source file spells one out: a marker typed as one
// string literal in a parser or a renderer is a defect class of its own (a
// test asserting it, a fixture carrying it, a comment teaching the next
// reader). tests/test_markers.cpp scans src/, tests/ and docs/ for a literal.
//
// Parts, not a full literal: "<" "thi" "nk" ">" compiles to the same bytes,
// while the source text never contains the marker. Keep this property when
// adding one.
namespace markers {

// The Qwen pair the split, the sampler's think mask and the stub template use.
inline constexpr std::string_view kThinkOpen  = "<" "thi" "nk" ">";
inline constexpr std::string_view kThinkClose = "</" "thi" "nk" ">";

// The Mistral-family pairs, honoured only under ModelStatus::dialect.
inline constexpr std::string_view kThinkOpenAngle  = "<" "think" "ing" ">";
inline constexpr std::string_view kThinkCloseAngle = "</" "think" "ing" ">";
inline constexpr std::string_view kThinkOpenSquare  = "[" "THINK" "]";
inline constexpr std::string_view kThinkCloseSquare = "[" "/THINK" "]";

// Gemma 4's reasoning channel, honoured only under ChatDialect::Gemma4. The
// opener is the channel-start marker, the word thought and a newline; the
// closer is the channel-end marker. Both markers are single special tokens in
// the vocabulary (`code`: the GGUF's token table), the word and the newline
// are ordinary text.
inline constexpr std::string_view kGemmaThoughtOpen  = "<" "|chan" "nel>" "thought" "\n";
inline constexpr std::string_view kGemmaThoughtClose = "<chan" "nel|>";

// Gemma 4's tool-call pair, and the delimiter its call form wraps a string
// value in: the call is the opener, the word call, a colon, the function name,
// a brace-delimited list of key:value pairs, and the closer.
inline constexpr std::string_view kGemmaToolOpen  = "<" "|tool" "_call>";
inline constexpr std::string_view kGemmaToolClose = "<tool" "_call|>";
inline constexpr std::string_view kGemmaStrDelim  = "<" "|\"" "|>";


// Inkling 2 Mini's message framing. Every block of a turn is a header, a
// content marker, the body and the shared closer; the assistant turn is one
// block per reasoning/text/tool-call part. `...Model` is the assistant header,
// `...Think` the reasoning content marker (its opener is that header and this
// marker together), `...Text` the answer marker, `...ToolJson` the call
// marker, and `...End` closes every block. `...ModelEnd` is the vocabulary's
// end-of-generation token.
inline constexpr std::string_view kInkMessageModel  = "<" "|message_" "model" "|>";
inline constexpr std::string_view kInkMessageUser   = "<" "|message_" "user" "|>";
inline constexpr std::string_view kInkMessageSystem = "<" "|message_" "system" "|>";
inline constexpr std::string_view kInkMessageTool   = "<" "|message_" "tool" "|>";
inline constexpr std::string_view kInkContentThink  = "<" "|content_" "thinking" "|>";
// The reasoning block's opener: the assistant header and the content marker in
// one string, because a model output spells both before its reasoning.
inline constexpr std::string_view kInkThinkOpen = "<" "|message_" "model|><|content_" "thinking" "|>";
inline constexpr std::string_view kInkContentText   = "<" "|content_" "text" "|>";
inline constexpr std::string_view kInkContentImage  = "<" "|content_" "image" "|>";
inline constexpr std::string_view kInkContentToolJson = "<" "|content_" "invoke_tool_json" "|>";
inline constexpr std::string_view kInkEndMessage    = "<" "|end_" "message" "|>";
inline constexpr std::string_view kInkModelEnd      = "<" "|content_" "model_end_sampling" "|>";

// GPT-OSS Harmony's message-block framing. A turn is a header marker (the role
// name follows it), a channel marker opening a named channel, an optional
// recipient on the channel, a reply-type marker, a content marker opening the
// body, the body, and the closer. The channel names are plain text between the
// channel and content markers. `kHarmonyFunctions` is the recipient prefix a
// call rides on (the calling side, `to=functions.` and then the name);
// `kHarmonyConstrain` precedes a reply type. The analysis opener the reasoning
// split keys on is the channel marker, the analysis name and the content
// marker in one string; the call parser anchors on the recipient prefix and
// the channel marker and closes a block on the closer (both later packages,
// reusing these names so this table stays single).
inline constexpr std::string_view kHarmonyStart     = "<" "|star" "t|>";
inline constexpr std::string_view kHarmonyChannel   = "<" "|chan" "nel|>";
inline constexpr std::string_view kHarmonyMessage   = "<" "|mes" "sage|>";
inline constexpr std::string_view kHarmonyEnd       = "<" "|en" "d|>";
inline constexpr std::string_view kHarmonyConstrain = "<" "|cons" "train|>";
inline constexpr std::string_view kHarmonyChannelAnalysis   = "analy" "sis";
inline constexpr std::string_view kHarmonyChannelFinal      = "fin" "al";
// The visible-message channel, and what a call rides in on. The split needs it to know a
// channel name that is still arriving token by token, before its content marker shows up.
inline constexpr std::string_view kHarmonyChannelCommentary = "comm" "entary";
// The recipient prefix a call block carries in its header, before the function name.
inline constexpr std::string_view kHarmonyFunctions = "to=func" "tions.";
// What a finished call block ends on. The artifact's own chat template closes the
// arguments object with this marker rather than with the block closer, and its
// vocabulary carries it as a control token (`<|call|>`, id 200012 of the 201088
// tokens read out of gpt-oss-20b-MXFP4.gguf); the block closer never appears
// between the object and it. Assembled from parts like the rest of this table.
inline constexpr std::string_view kHarmonyCall = "<" "|call" "|>";
// The analysis opener the reasoning split keys on: the channel marker, the analysis
// name and the content marker in one string (the channel a reasoning block always
// opens on, with no recipient or reply type between). Assembled from the parts above.
inline constexpr std::string_view kHarmonyAnalysisOpen =
    "<" "|chan" "nel|>" "analy" "sis" "<" "|mes" "sage|>";

// Muse Glimmer's message-block framing and ATEM XML tool-call tags. An assistant
// turn opens on the generation prompt's header and writes one or more framed
// blocks, each naming a recipient (`self` for private reasoning, `commentary` or
// `user` for visible text, or a tool name), followed by the content marker, the
// body, and the message closer (or the turn closer on the final block). Tool
// calls live inside the ATEM wrapper with invoke and parameter elements.
inline constexpr std::string_view kMuseStart       = "<" "|star" "t|>";
inline constexpr std::string_view kMuseMessage     = "<" "|mes" "sage|>";
inline constexpr std::string_view kMuseEom         = "<" "|eo" "m|>";
inline constexpr std::string_view kMuseEot         = "<" "|eo" "t|>";
inline constexpr std::string_view kMuseTo          = "to" "=";
inline constexpr std::string_view kMuseToSelf      = "to=se" "lf";
inline constexpr std::string_view kMuseSelfOpen    = "to=se" "lf" "<" "|mes" "sage|>";
inline constexpr std::string_view kAtemCallsOpen   = "<atem:func" "tion_calls>";
inline constexpr std::string_view kAtemCallsClose  = "</atem:func" "tion_calls>";
inline constexpr std::string_view kAtemInvokeOpen  = "<atem:inv" "oke";
inline constexpr std::string_view kAtemInvokeClose = "</atem:inv" "oke>";
inline constexpr std::string_view kAtemParamOpen   = "<atem:para" "meter";
inline constexpr std::string_view kAtemParamClose  = "</atem:para" "meter>";

// ChatML's turn framing: the start-of-turn and end-of-turn markers.
inline constexpr std::string_view kTurnStart = "<" "|im_" "start" "|>";
inline constexpr std::string_view kTurnEnd   = "<" "|im_" "end" "|>";

// Dory 2.0's ChatML framing and its bracketed alternative call form. The turn
// markers are nTurnStart / kTurnEnd; the same file teaches Qwen3-Coder's XML
// call (kOpen/kClose above, from core/toolcall.cpp's table) and its own
// `kDory2ToolCalls` / `kDory2Args` form (the Mistral family's spelling, which the
// vocabulary carries as one special token each: `kDory2ToolCalls` is id 9 of the
// 131,072 tokens read out of Dory2.0-4B-BF16.gguf; `kDory2Args` is ordinary text
// there, not one token). Built from parts like the rest of this table.
inline constexpr std::string_view kDory2ToolCalls = "[" "TOOL_" "CALLS]";
inline constexpr std::string_view kDory2Args      = "[" "ARGS" "]";
inline constexpr std::string_view kDory2ToolResponseOpen  = "<" "tool_" "response>";
inline constexpr std::string_view kDory2ToolResponseClose = "</" "tool_" "response>";

}  // namespace markers
}  // namespace lgc
