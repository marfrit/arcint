#pragma once

namespace lgc {

// Which chat dialect a loaded model speaks: the think-block tags its reasoning
// is split on and the form its tool calls are parsed from. A model never
// changes dialect, so the backend sets it once at load (ModelStatus::dialect)
// and every request carries it (Prepared::dialect).
//
//   Qwen      the Qwen think pair; the Qwen tool-call forms (the default, and
//             every model admitted before Gemma 4)
//   Extended  the Qwen pair plus the angle- and square-bracket pairs of the
//             Mistral family; tool calls are Qwen's (not parsed on that family)
//   Gemma4    Gemma 4's thought channel and its own tool-call form
//   Inkling   Inkling 2 Mini's message-block framing: a reasoning block, one
//             or more answer blocks and tool-call blocks, all closed by the
//             same marker; tool calls are its own JSON form
//   Harmony      GPT-OSS's message-block framing: a header, a named channel
//                (analysis, commentary or final), an optional recipient and
//                reply type, a content marker and a closer; a tool call rides a
//                recipient on the channel.
//   MuseGlimmer  Muse Glimmer's message-block framing: recipient headers
//                (`to=self` for reasoning, `to=commentary`/`to=user` for text,
//                `to=<tool>` for calls) delimited by a content marker and a
//                message closer, with ATEM XML tool-call blocks.
//   Dory2        Dory 2.0's ChatML framing: the plain Qwen think pair, the
//                template's enable_thinking/medium_effort switches (core/chat.cpp
//                maps reasoning_effort onto both), the template's Qwen3-Coder XML
//                call form (`<tool_call><function=...>`) AND the bracketed
//                `kDory2ToolCalls/kDory2Args{...}` form the vocabulary carries
//                (`kDory2ToolCalls` is one special token, id 9).
//   Neutral      the "runs" tier's default: think blocks are split only by the
//                vocabulary's single-token tag ids (no text scan), no tool-call
//                parsing. The Qwen dialect replaces it only when the template
//                carries the Qwen call form (core/chat.cpp).
//
// The constructor from bool (true = Extended, false = Qwen) is explicit: a
// bool is not a dialect by accident.
struct ChatDialect {
    enum Kind : unsigned char { Qwen, Extended, Gemma4, Inkling, Harmony, MuseGlimmer, Dory2, Neutral };
    Kind kind = Qwen;

    constexpr ChatDialect() = default;
    constexpr ChatDialect(Kind k) : kind(k) {}
    constexpr explicit ChatDialect(bool extended) : kind(extended ? Extended : Qwen) {}

    constexpr bool extended() const { return kind == Extended; }
    constexpr bool gemma4() const { return kind == Gemma4; }
    constexpr bool inkling() const { return kind == Inkling; }
    constexpr bool harmony() const { return kind == Harmony; }
    constexpr bool muse_glimmer() const { return kind == MuseGlimmer; }
    constexpr bool dory2() const { return kind == Dory2; }
    constexpr bool neutral() const { return kind == Neutral; }
    // Assistant tool calls are replayed into the template with their arguments as
    // an object, whatever the template's capability probe says. Gemma 4's template
    // renders an object in its own key:value form and a JSON string by stripping
    // the outer braces, so the probe (which accepts a string) would have the model
    // see its earlier calls in a syntax it never writes.
    // What the model's template does with a request that says nothing about
    // thinking: the Qwen templates (Granite's too) think; Gemma 4's reads
    // `enable_thinking | default(false)`. Inkling's template takes a reasoning
    // effort, not an enable flag, and leaves the answer's channel to the effort. An unset request is resolved to this
    // before the render, the sampler row and the answer-row switch read it, so
    // the three cannot disagree.
    // Inkling's template reads only reasoning_effort and thinks at 0.9 when a request names none:
    // an unset request is a thinking turn there (1.8.0; false here made arcint set enable_thinking=false,
    // which the effort mapping then rendered as none).
    // Harmony has no enable flag either: its generation prompt is the assistant
    // header and the model opens the analysis channel itself, so an unset
    // request is a thinking turn. `kind != Gemma4` covers it.
    constexpr bool thinks_by_default() const { return kind != Gemma4; }
    // Harmony is not in the object replay: its template's capability probe
    // reports requires_object_arguments false, and the backend's OR leaves the
    // answer at the probe's, so adding it here would be a guess. Muse Glimmer's
    // template explicitly raises unless tool_call.function.arguments is a mapping.
    // Dory 2.0's template iterates `tool_call.arguments|items`, so the arguments
    // must reach it as a mapping even if the probe did not see the branch.
    constexpr bool replays_arguments_as_object() const {
        return kind == Gemma4 || kind == Inkling || kind == MuseGlimmer || kind == Dory2;
    }
    // A tool result is rendered with its function's name from our side: Inkling's template
    // looks a nameless result's tool_call_id up over ALL messages and appends every match
    // to the header, so a history whose ids repeat (a proxy that rewrites them per turn)
    // renders "readbash" and changes earlier prompt text between turns. Muse Glimmer's
    // template also scans all messages when `name` is absent. With a `name` on
    // the result the template takes that name and does no lookup (exec/chat_json.h).
    constexpr bool names_tool_results() const { return kind == Inkling || kind == MuseGlimmer; }
    // Harmony needs no name: its template takes the function from the call before the
    // result and raises on a result with no call (read off the artifact's bytes, and
    // tests/test_chat_render.cpp keeps both).
    // A replayed assistant turn carries its reasoning under `thinking`, and a call
    // turn drops its content. Not a preference about key names: the Harmony
    // artifact's own template reads `message.thinking` and never `reasoning_content`
    // (its assistant branch renders the analysis block from `thinking`), and it
    // raises on a call turn that has both content and thinking
    // ("Cannot pass both content and thinking in an assistant message with tool
    // calls!"). No other template this tree renders against reads the key - the Inkling,
    // Qwen and Gemma texts in the render cases do not - so the copy is Harmony's alone.
    // Upstream makes the same two moves on the same condition (a string
    // reasoning_content, then a non-empty tool_calls array) before it renders:
    // common/parsers/gpt-oss.cpp:7-16 at the pin.
    constexpr bool replays_reasoning_as_thinking() const { return kind == Harmony; }
    friend constexpr bool operator==(ChatDialect a, ChatDialect b) { return a.kind == b.kind; }
    friend constexpr bool operator!=(ChatDialect a, ChatDialect b) { return a.kind != b.kind; }
};

}  // namespace lgc
