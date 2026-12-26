#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sampling.h"
#include "core/toolcall.h"

namespace lgc {

struct ToolSpec {
    std::string    name;
    std::string    description;
    nlohmann::json parameters;  // JSON Schema object, as declared by the client
    // The tool object as the request carried it, key order included: a template
    // that dumps the spec (Qwen4's `tool | tojson`) writes what the client
    // sent, as transformers' render of the same request does. Null when the
    // spec was built from the fields above in code (the Responses route,
    // tests); the tools block then falls back to them.
    nlohmann::ordered_json tool_json;
};

// One media part of a message, as the OpenAI `image_url` part carries it: a
// `data:` URI (base64) or a local file path. The bytes are read in the
// backend, where the multimodal projector decides how to preprocess them
// (docs/milestone-1.2.0.md §3). More media types (audio input) are the
// transcription route's, not the chat's.
struct ImagePart {
    std::string url;
};

struct ChatMessage {
    std::string           role;
    std::string           content;   // text, with one media marker per image part
    std::vector<ImagePart> images;   // in marker order, across the whole request
    std::string           name;          // function name, for role == "tool"
    std::string           tool_call_id;  // for role == "tool"
    std::vector<ToolCall> tool_calls;    // assistant turns replayed back to us
    // The assistant turn's reasoning (Open Responses reasoning items, or the
    // chat route's reasoning_content). Rendered only through the template's own
    // logic as `reasoning_content`; arcint applies no policy of its own
    // (docs/campaigns/feyntalk.md open question 2, operator decision 2026-10-31).
    std::string           reasoning;
};

struct ChatRequest {
    std::string              model;
    std::vector<ChatMessage> messages;
    std::vector<ToolSpec>    tools;
    std::string              tool_choice = "auto";

    // Set when tool_choice named one function explicitly; empty otherwise.
    std::string tool_choice_function;

    // OpenAI's parallel_tool_calls (default true). Read for the tool-call
    // grammar only (clean-turns step 2): false admits exactly one call.
    bool parallel_tool_calls = true;

    bool stream = false;

    // llama.cpp server's cache_prompt (default true). False: this request's
    // prompt is evaluated in full, no prefix reuse and no checkpoint resume.
    bool cache_prompt = true;

    // stream_options.include_usage. Defaults on: DESIGN.md §3.7 requires usage
    // in the final chunk, so opting out is the client's explicit choice.
    bool stream_include_usage = true;

    // arcint.timings: the request asks for the per-response timing object
    // (prompt_n/prompt_ms, predicted_n/predicted_ms, cache_n, draft_n,
    // draft_accepted) on the response. Absent keeps the body byte-identical.
    bool timings = false;

    // chat_template_kwargs.enable_thinking — the fleet standard switch (§4).
    bool enable_thinking     = true;
    bool has_enable_thinking = false;
    // chat_template_kwargs.preserve_thinking — the coder template replays an
    // assistant turn's thinking only after the last user query unless this is
    // true; a steering message moves that boundary and would otherwise drop
    // the running tool loop's thinking (measured in UAT: a 10.6 % cache hit).
    bool preserve_thinking     = false;
    bool has_preserve_thinking = false;
    // OpenAI's top-level reasoning_effort, as the client sent it (empty when it
    // sent none). template_context hands it to a template that reads the
    // `reasoning_effort` variable, rewritten only where the template cannot take it.
    std::string reasoning_effort;
    // The client sent the top-level reasoning_effort as a number (it sits in
    // chat_template_kwargs.reasoning_effort): a refusal names the field it sent.
    bool reasoning_effort_typed_number = false;
    // The raw chat_template_kwargs object, passed through to the template (the
    // llama-server dialect: the keys are template-specific and a client may
    // send ones a given template ignores). `enable_thinking` and
    // `preserve_thinking` are type-checked above; every other key reaches
    // extra_context unchanged. Empty for a request that sent none, which keeps
    // the render byte-identical to before this field existed.
    nlohmann::json chat_template_kwargs = nlohmann::json::object();
    // --llama-dory-max-loops on dory2: per-request explicit loop override from
    // `extra_body.vllm_xargs.num_loops` (OpenAI client's extra_body lands as
    // the body's vllm_xargs: {num_loops: N}; the README documents the vLLM
    // extra_body spelling) or `chat_template_kwargs.num_loops`. JSON integer
    // only; the range is validated against the unit's max_loops in prepare.
    bool          has_num_loops      = false;
    bool          num_loops_is_int   = false;
    long long     num_loops_value    = 0;

    SamplerOverrides sampler;
};

struct CompletionRequest {
    std::string      model;
    std::string      prompt;
    // A token-id prompt (`prompt: [760, 6511, ...]`, the OpenAI array form),
    // fed to the model as given, never re-tokenised. FULL-DEPTH (2026-09-13):
    // the KLD gate replays the reference capture's own token windows
    // (tools/kld_served.py), and a text round-trip through the tokenizer
    // cannot promise the same ids at a window boundary. One sequence, as
    // before; batches stay refused.
    std::vector<int> prompt_ids;
    bool             stream = false;
    bool             echo   = false;
    bool             stream_include_usage = true;
    // llama.cpp server's cache_prompt (default true); false evaluates the
    // prompt in full for this request only.
    bool             cache_prompt = true;
    // arcint.timings: the per-response timing object, as on the chat route.
    bool             timings = false;
    SamplerOverrides sampler;
};

// One /v1/audio/speech body: OpenAI's shape (docs/speech-service.md). `voice`
// must be an enrolled name; the API-level refusal of any reference-audio field
// and the availability/unknown-voice checks live in prepare_speech (handlers),
// so this parser stays a body validator. `response_format` admits only "wav"
// today; a non-1 `speed` is refused rather than silently ignored (the served
// rate is the model's own).
struct SpeechRequest {
    std::string      model;
    std::string      text;                    // OpenAI's `input`
    std::string      voice;
    std::string      response_format = "wav";
    SamplerOverrides sampler;
};

// Both return an error message on rejection and leave the output untouched.
// One request field that this build does not serve at a non-default value, and
// what the server does with it. `refused` rows answer HTTP 400 with the reason:
// a silently ignored value would change the answer the client expects (a
// grammar, a token ban, a prompt truncation). The other rows are accepted and
// ignored, with one warning per field per process naming the field and the
// reason: the answer is the model's own text either way (sampler shaping,
// probability and progress reports, JSON mode, which is not enforced). The
// code reads this table, the release notes list the same rows, and there is
// no second copy of the strings. Default-valued fields are not in it.
struct RequestFieldRefusal {
    const char* field;
    const char* reason;
    bool        refused;
};
const RequestFieldRefusal* request_field_refusals();
size_t                     request_field_refusal_count();
// nullptr when the field is not in the table (or is accepted at its default)
const char* request_field_refusal_reason(const char* field);
// True for a row that answers 400; false for an accepted-and-ignored row or a
// field outside the table.
bool request_field_refused(const char* field);

// `body` is the request document with the keys in the order the client sent
// them (nlohmann::ordered_json): the tool objects reach the template in that
// order. A caller holding a nlohmann::json (a body already parsed into the
// sorted type) converts at the call and loses only the order.
std::optional<std::string> parse_chat_request(const nlohmann::ordered_json& body,
                                             ChatRequest& out);
std::optional<std::string> parse_completion_request(const nlohmann::json& body,
                                                    CompletionRequest& out);
std::optional<std::string> parse_speech_request(const nlohmann::json& body,
                                                SpeechRequest& out);

// Parameter types from the declared tool schemas, for coercing the coder
// model's XML tool-call values (see core/toolcall.h).
ToolSchemas tool_schemas(const std::vector<ToolSpec>& tools);

// The media marker libmtmd replaces with the encoded media chunk
// (mtmd_default_marker(), mtmd.cpp). The renderer puts one into a message's
// content at each image part, so the model's own chat template carries it and
// mtmd_tokenize() finds it (`docs/milestone-1.2.0.md §3`).
inline constexpr const char* kMediaMarker = "<__media__>";

// --chat-template-file PATH: reads the template text verbatim (llama.cpp's
// read_file; no trimming) and checks that it can serve: the file exists and is
// readable, is not empty or blank, and the vendored minja parses it. Returns the
// error message (it names the path), or nullopt with `text` set. No fallback to
// any other template: a unit that asked for a file does not start without it.
// What it cannot check is a template that parses but renders wrongly for the
// model; that needs the GGUF. Enforced by test_template_file.cpp's chat_template_file_* cases.
// A GGUF's embedded template pointer may be null (a "runs" model with no template); the text
// a model carries is then the empty string, which builds the template object safely.
std::string chat_template_text(const char* embedded);

std::optional<std::string> load_chat_template_file(const std::string& path, std::string& text);

// The names a chat_template_kwargs key must not take, because the vendored
// minja already owns them in the template context:
//   - the six keys apply() sets before it merges extra_context
//     (third_party/minja/chat-template.hpp): messages, add_generation_prompt,
//     bos_token, eos_token, strftime_now, tools;
//   - the 31 builtins Context::builtins() installs (third_party/minja/
//     minja.hpp), on a parent context, so a same-named key on the child
//     shadows them: ==, count, default, dictsort, e, equalto, escape, in,
//     indent, int, items, join, joiner, last, length, list, lower, map,
//     namespace, raise_exception, range, reject, rejectattr, safe, select,
//     selectattr, string, tojson, trim, unique, upper.
// A key that names one would let a client override the engine's value or break
// a template that calls the builtin, so it is refused by name.
bool reserved_template_context_key(std::string_view key);

// Template detection, as mainline's is_inkling_template does
// (common/parsers/inkling.cpp, 0003-chat-implement-inkling-parser-32381.patch):
// the Inkling templates are the ones that write a user message header and an
// image content marker. A loaded model's dialect is decided by this pure
// function from its template text, so a unit whose admission table does not
// know the model yet still speaks its chat form.
bool is_inkling_template(std::string_view template_src);
// GPT-OSS's Harmony framing: the templates that write the turn header marker,
// the channel marker and an analysis or final channel name. Same shape and same
// purpose as the Inkling probe: the template text decides the dialect for a unit
// the admission table does not name, and the served template wins over the table.
bool is_harmony_template(std::string_view template_src);
// Muse Glimmer's framing: the templates that write the turn header marker, the
// content marker, the message closer and the ATEM function-call wrapper.
bool is_muse_glimmer_template(std::string_view template_src);
// Dory 2.0 (and Dory1.0-4B, whose template is byte-identical): ChatML framing,
// the plain think pair, and the template's own medium_effort /
// truncate_history_thinking switches (both templates carry them).
bool is_dory2_template(std::string_view template_src);
ChatDialect dialect_from_template(std::string_view template_src, ChatDialect fallback);

// The `extra_context` a request produces: the typed switches
// (enable_thinking, preserve_thinking) plus every non-reserved
// chat_template_kwargs key, unchanged. Empty when the request set neither, so
// a render stays byte-identical to before the passthrough existed. `error`
// names the first reserved key found; the caller refuses with a 400.
// Pure: the one construction the llama render_chat and the unit test share.
//
// `template_src` is the model's chat template text. With it, a top-level
// reasoning_effort reaches a template that reads the variable as
// `reasoning_effort`: the client's level when the template quotes it, else the
// nearest it takes (minimal -> low, high -> xhigh, xhigh -> high), unless
// chat_template_kwargs sets the key itself; a null kwarg reads as absent and
// does not suppress the level. Without a source (the parse-time reserved-key
// check) no level is mapped. none/off and unknown levels pass no level.
// A template with a closed set (template_reasoning_effort_set, Qwen4's) gets the
// set's nearest level instead, for the kwarg too (map_reasoning_effort_to_set), no
// level beside enable_thinking=false, and off with enable_thinking=false.
// Enforced by test_chat.cpp's and test_chat_render.cpp's reasoning_effort_* cases.
// The template maps `medium_effort` for Dory 2.0/Dory1.0 (is_dory2_template):
// reasoning_effort off/none -> enable_thinking=false + medium_effort=false;
// minimal/low/medium -> thinking on + medium_effort=true (the template appends
// "\n\n{reasoning effort: efficient}" to the last user message); high/xhigh ->
// thinking on + medium_effort=false. Explicit chat_template_kwargs win; and
// preserve_thinking translates to truncate_history_thinking=!preserve_thinking.
nlohmann::json template_context(const ChatRequest& req, std::string& error,
                                std::string_view template_src = {});

// The reasoning effort a request is rendered with, as the client (or the unit's default, which
// apply_template_kwarg_defaults has put into the request) stated it, before the template maps it:
// chat_template_kwargs.reasoning_effort when the key is there, else the typed reasoning_effort, else
// none. template_context follows this same decision, and --llama-dory-max-loops takes its loop count
// from it, so the template and the count read the same source. (The template may receive a mapped name,
// template_reasoning_effort, while the count comes from the unmapped one; each mapped pair has the same
// count.) A typed empty string and a kwarg null read as not present. `is_string` is false for a
// kwarg that is not a string (the template gets it unchanged; the loop count refuses it).
struct EffectiveEffort {
    bool        present   = false;
    bool        is_string = true;
    std::string level;
};
EffectiveEffort effective_reasoning_effort(const ChatRequest& req);

// --chat-template-kwarg KEY=VALUE for a key other than enable_thinking: the
// unit default of one chat_template_kwargs key. VALUE is JSON when it parses as
// JSON (true, false, a number, a quoted string, an object or array) and the
// bare text as a string otherwise; `null` is refused (a null reads as absent
// everywhere else, so a default of null would mean nothing). A reserved name
// (reserved_template_context_key) is refused, and preserve_thinking must be a
// boolean, as in a request. Returns the error message, or nullopt with `key` and
// `value` set. Enforced by test_config.cpp's config_chat_template_kwarg_* cases.
std::optional<std::string> parse_template_kwarg_default(std::string_view kv, std::string& key,
                                                        nlohmann::json& value);

// Adds each configured default (key, JSON text) the request does not carry in
// its own chat_template_kwargs; the request's value always wins, an explicit
// false included, and a null in the request was dropped at parse time so it
// reads as absent. preserve_thinking lands in its typed field, the rest in the
// passthrough object. reasoning_effort is the exception: it is a level, so it
// lands in the typed ChatRequest::reasoning_effort (which template_context maps
// for the template, as it does a request's own) unless the request stated one by
// the top-level field, the Responses reasoning.effort or its kwargs. It also
// sets the thinking switch when no one else has, for every level: none/off turn
// thinking off, any other level turns it on (on a template that does not think by
// default, a non-off unit level makes every silent request a thinking turn, as a
// request's top-level reasoning_effort or Responses reasoning.effort does; a level
// a request sends inside chat_template_kwargs sets no switch). Enforced by test_chat.cpp's chat_template_kwarg_default_*.
void apply_template_kwarg_defaults(ChatRequest& req,
                                   const std::vector<std::pair<std::string, std::string>>& defaults);

// force_nonempty_content (NVIDIA's Dory1.0-4B model card tells agents to send
// chat_template_kwargs.force_nonempty_content=true; its chat template ignores
// the name, `measured-here`, so the server acts on it, as vLLM's Nemotron-V3
// reasoning parser does: `code`, vllm/parser/nemotron_v3.py
// _should_force_content / extract_reasoning, abstract_parser.py
// finalize_generation, main 1479deb0392f).
//
// The trigger is the effective kwarg (the request's, else the unit default of
// --chat-template-kwarg) being the JSON boolean true; the string "true" and the
// number 1 do not trigger (the reference tests `is True`).
bool force_nonempty_content_requested(const nlohmann::json& chat_template_kwargs);

// true when `text` is empty or only ASCII whitespace (space, \t \n \r \v \f): the
// ASCII part of Python's str.strip() set, the reference's blank test. A non-ASCII
// space (U+00A0, U+3000) counts as text here; a recorded difference (DESIGN 3.7).
bool text_is_blank(std::string_view text);

// The one decision all three response paths use (non-streaming, chat stream,
// Responses stream): true when the kwarg is set, the reasoning is not blank and
// the content is blank (text_is_blank). Then the answer is the reasoning text.
// Pure. Deviation from the reference: it also swaps when the reasoning is blank
// (content=None, reasoning=whitespace); there is nothing to promote then, so this
// does not. Enforced by test_force_content.cpp.
bool promote_reasoning_to_content(const nlohmann::json& chat_template_kwargs,
                                  std::string_view reasoning, std::string_view content);

// The levels of low/medium/high/xhigh a chat template takes for the
// reasoning_effort variable: the ones it quotes as a token, and only when it
// reads the variable at all (empty otherwise). /props publishes them.
std::vector<std::string> template_reasoning_effort_levels(std::string_view template_src);

// The closed set a chat template guards its reasoning_effort variable with: the
// quoted names of `reasoning_effort not in (...)`, in the template's order, when the
// guard is written on the client's variable itself and its branch raises (Qwen4's:
// xhigh, high, low, off; a guard that only sets a default closes nothing). Empty for a template without such a guard, for one
// that guards a value it resolved first (Qwen3.8's resolved_reasoning_effort, after
// its own high -> xhigh step) and for Inkling's (its own map, check_strict_...).
std::vector<std::string> template_reasoning_effort_set(std::string_view template_src);

// The member of a closed `set` a client's reasoning_effort goes to (case folded): the
// level itself when the set has it; else none|off|false|0|disabled -> off; else the nearest member
// on the ladder minimal < low < medium < high < xhigh < max|ultra, a tie going up
// (for Qwen4's set: minimal -> low, medium -> high, max|ultra -> xhigh). Empty when the
// word is on neither list or the set has no level for it: the caller answers 400.
std::string map_reasoning_effort_to_set(std::string_view level, const std::vector<std::string>& set);

// none|off|false|0|disabled, in any case: the words a client means "no reasoning" by.
bool reasoning_effort_off_alias(std::string_view level);

// An off word against a set without off: neither mapped nor refused, it reaches the
// template as it did before the closed-set mapping (the typed none/off as no level).
bool reasoning_effort_passes_unchanged(std::string_view level, const std::vector<std::string>& set);

// The client's own chat_template_kwargs.enable_thinking is true (not one arcint derived).
bool client_enable_thinking_true(const ChatRequest& req);

// "xhigh, high, low, off": the set as a refusal or a log line names it.
std::string reasoning_effort_set_text(const std::vector<std::string>& set);

// For a template with its own effort map (Inkling's raises on a name it does not
// know, and ignores enable_thinking): the request's reasoning_effort, typed or as
// chat_template_kwargs.reasoning_effort, must be one of `levels`, "off" (taken as
// "none"), a number in [0, 0.99], or absent. The refusal names the allowed set;
// the caller answers it with a 400 instead of the template's raise_exception.
std::optional<std::string> check_strict_reasoning_effort(const ChatRequest& req,
                                                         const std::vector<std::string>& levels);

// M0 stub prompt rendering.
//
// This is NOT the model's chat template. DESIGN.md §3.7 makes the artifact the
// single source of truth for the template, and M1 replaces this with the jinja
// template shipped in the IR directory. Until then the stub backend needs some
// deterministic rendering to count tokens against, and ChatML is the family's
// shape. Never let this run against a real model.
std::string render_chatml_stub(const ChatRequest& req);
// The wire format carries a tool call's arguments as a JSON *string* (OpenAI
// does, and so does every client that follows it). Some templates iterate the
// arguments as a mapping -- Qwen3.6's does `tool_call.arguments|items` -- and
// fail on a string with "Can only get item pairs from a mapping". Handing the
// template what its contract asks for is input normalisation, not a polyfill:
// when the template requires an object and the string parses as one, the
// object goes in; anything else stays the string it was.
nlohmann::json tool_call_arguments_for_template(const std::string& arguments,
                                                bool template_wants_object);


}  // namespace lgc
