#include "api/error.h"
#include "api/renderer.h"
#include "api/responses.h"
#include "api/responses_state.h"
#include "api/responses_stream.h"

#include "core/chat.h"
#include "core/markers.h"
#include "core/renderer_material.h"
#include "core/toolcall.h"
#include "util/canonical_json.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "harness.h"
#include "exec/backend.h"

// Open Responses, W1 (docs/campaigns/feyntalk.md): the request mapping — every
// input item type, the flat tool shape, the tool_choice forms, the refusals
// with their spec error envelope, the sampler/instructions/thinking mapping —
// and the complete non-streamed ResponseResource (every required key of the
// 2026-04-24 OpenAPI document, its output items and usage). Red first: the
// cases were written and run against a skeleton that refused every request and
// returned an empty resource; they failed, then the mapping made them pass.
namespace {

using namespace lgc;
using lgc::api::Context;
using lgc::api::PreparedChat;
using lgc::api::PreparedResponse;
using lgc::api::ResponseRequest;
using lgc::api::SlotPool;
using json = nlohmann::json;

// A device-free fixture: the stub backend, one lane, the chat route's Config.
struct Fixture {
    Config                  cfg;
    std::unique_ptr<Backend> backend;
    SlotPool                slots{1};
    Context                 ctx;

    json                 renderer_material_owned;   // W6a: a synthetic bundle for the hash cases
    explicit Fixture(int n_ctx = 4096, const json& renderer_material = {})
        : renderer_material_owned(renderer_material) {
        backend = make_stub_backend(n_ctx, 0, {}, {}, {}, 1, renderer_material_owned);
        cfg.stub = true;
        ctx.cfg  = &cfg;
        ctx.backend = backend.get();
        ctx.slots   = &slots;
    }
};

json parse_ok(const json& body, ResponseRequest& out) {
    auto err = api::parse_response_request(body, out);
    CHECK(!err.has_value());
    return err ? err->body : json::object();
}

// The refused field: the envelope's code, param and type.
void check_refusal(const json& body, const std::string& code, const std::string& param,
                   const char* where) {
    ResponseRequest out;
    auto            err = api::parse_response_request(body, out);
    if (!err.has_value()) {
        t::fail(__FILE__, __LINE__, std::string(where) + ": expected a refusal, parsed instead");
        return;
    }
    CHECK_EQ(err->status, 400);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), code);
    if (param.empty()) CHECK(e["param"].is_null());
    else CHECK_EQ(e["param"].get<std::string>(), param);
    CHECK_EQ(e["type"].get<std::string>(), std::string("invalid_request"));
}

json base() { return json{{"model", "stub"}, {"input", "hi"}}; }

}  // namespace

// ------------------------------------------------------------ request mapping
TEST(responses_maps_a_plain_string_input) {
    ResponseRequest r;
    parse_ok(base(), r);
    CHECK_EQ(r.chat.model, std::string("stub"));
    CHECK_EQ(r.chat.messages.size(), 1u);
    if (r.chat.messages.empty()) return;
    CHECK_EQ(r.chat.messages[0].role, std::string("user"));
    CHECK_EQ(r.chat.messages[0].content, std::string("hi"));
    CHECK(r.chat.tool_choice == "auto");
    // The spec defaults the resource echoes, not the chat request's.
    CHECK(r.store);
    CHECK(!r.background);
    CHECK_EQ(r.truncation, std::string("disabled"));
    CHECK_EQ(r.service_tier, std::string("default"));
    CHECK(r.tools.empty());
}

TEST(responses_maps_a_message_item_without_type) {
    // Found by the live-client test: a real pi client (openai-responses) sends
    // {"role":"user","content":"..."} without `type`. The OpenAPI document
    // requires type but defaults every message item to "message", and clients
    // rely on that default. A role makes it a message; neither stays a 400.
    json body = base();
    body["input"] = json::array({
        {{"role", "user"}, {"content", "hello"}},
        {{"role", "assistant"}, {"content", "earlier answer"}},
    });
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 2u);
    if (r.chat.messages.size() < 2) return;
    CHECK_EQ(r.chat.messages[0].role, std::string("user"));
    CHECK_EQ(r.chat.messages[0].content, std::string("hello"));
    CHECK_EQ(r.chat.messages[1].role, std::string("assistant"));

    json none = base();
    none["input"] = json::array({json{{"content", "no role, no type"}}});
    check_refusal(none, "invalid_request", "input", "an item with no type and no role");
}

TEST(responses_maps_every_message_part_type) {
    json body = base();
    body["input"] = json::array({
        {{"type", "message"},
         {"role", "user"},
         {"content", json::array({{{"type", "input_text"}, {"text", "a"}},
                                  {{"type", "output_text"}, {"text", "b"}},
                                  {{"type", "text"}, {"text", "c"}}})}},
        {{"type", "message"}, {"role", "system"}, {"content", "sys"}},
        {{"type", "message"}, {"role", "developer"}, {"content", "dev"}},
        {{"type", "message"},
         {"role", "assistant"},
         {"content", json::array({{{"type", "output_text"}, {"text", "ans"}}})},
         {"phase", "commentary"}},   // R2: accepted, ignored by the template
    });
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 4u);
    if (r.chat.messages.size() < 4) return;
    // Parts are concatenated with a newline between them (code: the chat path).
    CHECK_EQ(r.chat.messages[0].content, std::string("a\nb\nc"));
    CHECK_EQ(r.chat.messages[1].role, std::string("system"));
    CHECK_EQ(r.chat.messages[2].role, std::string("developer"));
    CHECK_EQ(r.chat.messages[3].role, std::string("assistant"));
    CHECK_EQ(r.chat.messages[3].content, std::string("ans"));
}

TEST(responses_maps_an_image_part_and_refuses_the_other_modalities) {
    json body = base();
    body["input"] = json::array({
        {{"type", "message"},
         {"role", "user"},
         {"content", json::array({{{"type", "input_text"}, {"text", "look "}},
                                  {{"type", "input_image"},
                                   {"image_url", "data:image/png;base64,AAAA"},
                                   {"detail", "auto"}},
                                  {{"type", "input_text"}, {"text", " at it"}}})}},
    });
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 1u);
    if (r.chat.messages.empty()) return;
    CHECK_EQ(r.chat.messages[0].images.size(), size_t(1));
    CHECK_EQ(r.chat.messages[0].images[0].url, std::string("data:image/png;base64,AAAA"));

    for (const char* type : {"input_file", "input_video"}) {
        json b = base();
        b["input"] = json::array({
            {{"type", "message"},
             {"role", "user"},
             {"content", json::array({{{"type", type}}})}},
        });
        check_refusal(b, "unsupported_parameter", "input", type);
    }
}

TEST(responses_maps_function_call_items_to_the_replay_shape) {
    json body = base();
    body["input"] = json::array({
        {{"type", "function_call"},
         {"call_id", "call_7"}, {"name", "read_file"},
         {"arguments", "{\"path\":\"a.txt\"}"}},
        {{"type", "function_call_output"}, {"call_id", "call_7"}, {"output", "alpha"}},
    });
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 2u);
    if (r.chat.messages.size() < 2) return;
    CHECK_EQ(r.chat.messages[0].role, std::string("assistant"));
    CHECK_EQ(r.chat.messages[0].tool_calls.size(), size_t(1));
    if (r.chat.messages[0].tool_calls.empty()) return;
    CHECK_EQ(r.chat.messages[0].tool_calls[0].id, std::string("call_7"));
    CHECK_EQ(r.chat.messages[0].tool_calls[0].name, std::string("read_file"));
    CHECK_EQ(r.chat.messages[0].tool_calls[0].arguments, std::string("{\"path\":\"a.txt\"}"));
    CHECK_EQ(r.chat.messages[1].role, std::string("tool"));
    CHECK_EQ(r.chat.messages[1].tool_call_id, std::string("call_7"));
    CHECK_EQ(r.chat.messages[1].content, std::string("alpha"));

    // Array output: input_text parts joined with a newline; an image part is
    // refused rather than silently dropped.
    json array_output = body;
    array_output["input"][1]["output"] = json::array({
        {{"type", "input_text"}, {"text", "one"}},
        {{"type", "input_text"}, {"text", "two"}},
    });
    ResponseRequest r2;
    parse_ok(array_output, r2);
    CHECK_EQ(r2.chat.messages.size(), 2u);
    if (r2.chat.messages.size() < 2) return;
    CHECK_EQ(r2.chat.messages[1].content, std::string("one\ntwo"));

    json image_output = body;
    image_output["input"][1]["output"] = json::array({
        {{"type", "input_text"}, {"text", "one"}},
        {{"type", "input_image"}, {"image_url", "data:image/png;base64,AAAA"}},
    });
    check_refusal(image_output, "unsupported_parameter", "input", "function_call_output image");
}

TEST(responses_accepts_reasoning_items_without_rendering_them) {
    json body = base();
    body["input"] = json::array({
        {{"type", "reasoning"}, {"summary", json::array()}, {"content", nullptr}},
        {{"type", "message"}, {"role", "user"}, {"content", "go on"}},
    });
    ResponseRequest r;
    parse_ok(body, r);
    // Kept for the store (W3), not rendered into the prompt: parity with the
    // chat route, which replays no reasoning either.
    CHECK_EQ(r.reasoning_items.size(), size_t(1));
    CHECK_EQ(r.chat.messages.size(), 1u);
    if (r.chat.messages.empty()) return;
    CHECK_EQ(r.chat.messages[0].content, std::string("go on"));
}

TEST(responses_refuses_item_reference_and_compaction) {
    for (const char* type : {"item_reference", "compaction"}) {
        json body = base();
        body["input"] = json::array({{{"type", type}}});
        check_refusal(body, "unsupported_parameter", "input", type);
    }
}

TEST(responses_refuses_the_unbuilt_request_fields) {
    auto refuse = [](const char* key, const json& value, const char* param) {
        json body = base();
        body[key] = value;
        check_refusal(body, "unsupported_parameter", param, key);
    };
    refuse("max_tool_calls", 4, "max_tool_calls");
    refuse("background", true, "background");
    refuse("service_tier", "flex", "service_tier");
    refuse("top_logprobs", 3, "top_logprobs");
    {
        json body = base();
        body["text"] = {{"format", {{"type", "json_object"}}}};
        check_refusal(body, "unsupported_parameter", "text.format", "json_object");
    }
    {
        json body = base();
        body["tool_choice"] = {{"type", "allowed_tools"},
                               {"tools", json::array({{{"type", "function"}, {"name", "f"}}})}};
        check_refusal(body, "unsupported_parameter", "tool_choice", "allowed_tools");
    }
    {
        json body = base();
        body["arcint"] = {{"v", 2}};
        check_refusal(body, "unsupported_parameter", "arcint.v", "unknown arcint.v");
    }
    {
        json body = base();
        body["arcint"] = {{"v", 1}, {"spans", true}};
        check_refusal(body, "unsupported_parameter", "arcint.spans", "arcint beyond v");
    }
    {
        json body = base();
        body["max_output_tokens"] = 8;
        check_refusal(body, "invalid_request", "max_output_tokens", "max_output_tokens < 16");
    }
    {
        json body = base();
        body["whatever"] = 1;
        check_refusal(body, "invalid_request", "whatever", "unknown top-level field");
    }
}

TEST(responses_accepts_include_and_ignores_it) {
    // Found by the live leg: pi and other OpenAI-compatible clients send
    // include: ["reasoning.encrypted_content"] on every reasoning request. A
    // 400 would lock the client out; the entries are accepted and ignored —
    // arcint serves neither encrypted reasoning nor output logprobs, and
    // nothing extra appears in the output.
    json body = base();
    body["include"] = json::array({"reasoning.encrypted_content", "message.output_text.logprobs"});
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 1u);

    // Any string entry is accepted (the enum may grow); only a non-string entry
    // is a 400.
    json other = base();
    other["include"] = json::array({"some.future.value"});
    ResponseRequest r2;
    parse_ok(other, r2);
    json bad = base();
    bad["include"] = json::array({7});
    check_refusal(bad, "invalid_request", "include", "a non-string include entry");

    // Nothing extra in the output: the resource has no include key and the
    // required-key set is unchanged.
    Fixture fx;
    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r2), prep).has_value());
    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult res = api::run_response(fx.ctx, prep, lease.index());
    CHECK_EQ(res.status, 200);
    if (res.status != 200) return;
    CHECK(!res.body.contains("include"));
}

TEST(responses_accepts_stream_and_obfuscation_options) {
    json body = base();
    body["stream"] = true;
    body["stream_options"] = {{"include_obfuscation", false}};
    ResponseRequest r;
    parse_ok(body, r);
    CHECK(r.chat.stream);
    // The non-stream form and an absent stream are the JSON body.
    ResponseRequest r2;
    parse_ok(base(), r2);
    CHECK(!r2.chat.stream);
}

// ---------------------------------------------------------- field mapping
TEST(responses_maps_instructions_tools_and_tool_choice) {
    json body = base();
    body["instructions"] = "be terse";
    body["tools"] = json::array({
        {{"type", "function"},
         {"name", "read_file"},
         {"description", "read a file"},
         {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}},
         {"strict", true}},   // accepted and ignored
    });
    body["tool_choice"] = {{"type", "function"}, {"name", "read_file"}};
    body["parallel_tool_calls"] = false;

    ResponseRequest r;
    parse_ok(body, r);
    CHECK(r.has_instructions);
    CHECK_EQ(r.instructions, std::string("be terse"));
    CHECK_EQ(r.chat.messages.size(), 2u);   // instructions as a leading system turn
    if (r.chat.messages.size() < 2) return;
    CHECK_EQ(r.chat.messages[0].role, std::string("system"));
    CHECK_EQ(r.chat.messages[0].content, std::string("be terse"));
    CHECK_EQ(r.chat.messages[1].role, std::string("user"));
    CHECK_EQ(r.chat.tools.size(), size_t(1));
    if (r.chat.tools.empty() || r.tools.empty()) return;
    CHECK_EQ(r.chat.tools[0].name, std::string("read_file"));
    CHECK_EQ(r.chat.tools[0].description, std::string("read a file"));
    CHECK_EQ(r.chat.tool_choice, std::string("required"));
    CHECK_EQ(r.chat.tool_choice_function, std::string("read_file"));
    CHECK(!r.chat.parallel_tool_calls);
    // The resource echoes the flat spec shape, not the chat shape.
    CHECK_EQ(r.tools[0]["type"].get<std::string>(), std::string("function"));
    CHECK_EQ(r.tools[0]["name"].get<std::string>(), std::string("read_file"));
    CHECK_EQ(r.tool_choice["type"].get<std::string>(), std::string("function"));
    CHECK_EQ(r.tool_choice["name"].get<std::string>(), std::string("read_file"));

    json by_name = body;
    by_name["tool_choice"] = "required";
    ResponseRequest r2;
    parse_ok(by_name, r2);
    CHECK_EQ(r2.chat.tool_choice, std::string("required"));
    CHECK_EQ(r2.tool_choice.get<std::string>(), std::string("required"));
}

TEST(responses_maps_the_sampler_and_the_thinking_switch) {
    json body = base();
    body["temperature"]   = 0.5;
    body["top_p"]         = 0.9;
    body["presence_penalty"]  = -0.1;
    body["frequency_penalty"] = 0.2;
    body["max_output_tokens"] = 64;
    body["reasoning"] = {{"effort", "none"}};

    ResponseRequest r;
    parse_ok(body, r);
    CHECK(r.chat.sampler.temperature.has_value());
    if (r.chat.sampler.temperature) CHECK_NEAR(*r.chat.sampler.temperature, 0.5, 1e-6);
    CHECK(r.chat.sampler.top_p.has_value());
    if (r.chat.sampler.top_p) CHECK_NEAR(*r.chat.sampler.top_p, 0.9, 1e-6);
    CHECK(r.chat.sampler.presence_penalty.has_value());
    CHECK(r.chat.sampler.frequency_penalty.has_value());
    CHECK_EQ(r.chat.sampler.max_tokens.value_or(-1), 64);
    CHECK(r.chat.has_enable_thinking);
    CHECK(!r.chat.enable_thinking);   // effort "none" is the fleet's think-off switch
    CHECK_EQ(r.max_output_tokens, 64);
    CHECK(r.reasoning.is_object());
    if (!r.reasoning.is_object()) return;
    CHECK(r.reasoning["effort"].get<std::string>() == "none");
    CHECK(r.reasoning["summary"].is_null());   // no summary is produced (1.3.x)

    json high = base();
    high["reasoning"] = {{"effort", "high"}, {"summary", "auto"}};
    ResponseRequest r2;
    parse_ok(high, r2);
    CHECK(r2.chat.enable_thinking);
    CHECK_EQ(r2.reasoning["effort"].get<std::string>(), std::string("high"));
    CHECK(r2.reasoning["summary"].is_null());
}

// reasoning.effort is the Responses spelling of the chat route's
// reasoning_effort: the level reaches the template through the same mapping
// (core/chat.cpp template_context), so a Qwen3.8 template asked "medium" does
// not render its default xhigh, and a low/medium/high template never gets
// "xhigh". The thinking switch keeps its derivation ("none" off, else on).
TEST(responses_reasoning_effort_reaches_the_template_context) {
    constexpr const char* kXhigh =
        "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}";
    constexpr const char* kPlain = "Reasoning: {{ reasoning_effort|default('medium') }}";
    const auto ctx_for = [](const char* effort, const char* tmpl) {
        json body         = base();
        body["reasoning"] = {{"effort", effort}};
        ResponseRequest r;
        parse_ok(body, r);
        std::string err;
        const json  ctx = template_context(r.chat, err, tmpl);
        CHECK(err.empty());
        return ctx;
    };
    const json medium = ctx_for("medium", kXhigh);
    CHECK_EQ(medium.value("reasoning_effort", json()), json("medium"));
    CHECK_EQ(medium.value("enable_thinking", json()), json(true));
    CHECK_EQ(ctx_for("high", kXhigh).value("reasoning_effort", json()), json("xhigh"));
    CHECK_EQ(ctx_for("high", kPlain).value("reasoning_effort", json()), json("high"));
    CHECK_EQ(ctx_for("xhigh", kPlain).value("reasoning_effort", json()), json("high"));
    const json none = ctx_for("none", kXhigh);
    CHECK(!none.contains("reasoning_effort"));
    CHECK_EQ(none.value("enable_thinking", json()), json(false));
}

TEST(responses_accepts_text_format_text_and_verbosity) {
    json body = base();
    body["text"] = {{"format", {{"type", "text"}}}, {"verbosity", "low"}};
    ResponseRequest r;
    parse_ok(body, r);
    CHECK(r.text.is_object() && r.text["format"].is_object());
    if (!(r.text.is_object() && r.text["format"].is_object())) return;
    CHECK_EQ(r.text["format"]["type"].get<std::string>(), std::string("text"));
    CHECK(r.text.contains("verbosity") && r.text["verbosity"].is_string());
    if (!(r.text.contains("verbosity") && r.text["verbosity"].is_string())) return;
    CHECK_EQ(r.text["verbosity"].get<std::string>(), std::string("low"));

    json absent = base();
    absent.erase("text");
    ResponseRequest r2;
    parse_ok(absent, r2);
    CHECK(r2.text.is_object() && r2.text["format"].is_object());
    if (!(r2.text.is_object() && r2.text["format"].is_object())) return;
    CHECK_EQ(r2.text["format"]["type"].get<std::string>(), std::string("text"));
}

TEST(responses_refuses_a_previous_response_id_until_the_store_exists) {
    json body = base();
    body["previous_response_id"] = "resp-1";
    Fixture fx;
    ResponseRequest r;
    parse_ok(body, r);
    PreparedResponse prep;
    auto err = api::prepare_response(fx.ctx, std::move(r), prep);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    CHECK(err->body["error"]["code"].is_string());
    if (!err->body["error"]["code"].is_string()) return;
    CHECK_EQ(err->body["error"]["code"].get<std::string>(), std::string("previous_response_not_found"));
    CHECK_EQ(err->body["error"]["param"].get<std::string>(), std::string("previous_response_id"));
}

TEST(responses_overflow_uses_the_spec_envelope_with_the_numbers) {
    // §3.8 stays a hard 400; the Responses surface spells it with the spec's
    // type and carries prompt_tokens/n_ctx at the top level (campaign Errors).
    Fixture fx(16);
    ResponseRequest r;
    parse_ok({{"model", "stub"},
              {"input", "one two three four five six seven eight nine ten eleven twelve "
                        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"}},
             r);
    PreparedResponse prep;
    auto err = api::prepare_response(fx.ctx, std::move(r), prep);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    const json& b = err->body;
    CHECK_EQ(b["error"]["type"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(b["error"]["code"].get<std::string>(), std::string("context_length_exceeded"));
    CHECK_EQ(b["error"]["param"].get<std::string>(), std::string("input"));
    CHECK(b["prompt_tokens"].is_number_integer());
    CHECK_EQ(b["n_ctx"].get<int>(), 16);
}

// --------------------------------------------------------------- resource
TEST(responses_resource_carries_every_required_key) {
    // The 2026-04-24 OpenAPI ResponseResource.required array, frozen here: a
    // resource missing one of these is not a response a spec client can parse.
    static const char* const kRequired[] = {
        "id", "object", "created_at", "completed_at", "status", "incomplete_details",
        "model", "previous_response_id", "instructions", "output", "error", "tools",
        "tool_choice", "truncation", "parallel_tool_calls", "text", "top_p",
        "presence_penalty", "frequency_penalty", "top_logprobs", "temperature",
        "reasoning", "usage", "max_output_tokens", "max_tool_calls", "store",
        "background", "service_tier", "metadata", "safety_identifier", "prompt_cache_key"};

    Fixture fx;
    ResponseRequest r;
    parse_ok(base(), r);
    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK(prep.chat.id.rfind("resp-", 0) == 0);

    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult res = api::run_response(fx.ctx, prep, lease.index());
    CHECK_EQ(res.status, 200);
    if (res.status != 200) return;
    const json& body = res.body;
    for (const char* key : kRequired) CHECK(body.contains(key));
    CHECK_EQ(body["object"].get<std::string>(), std::string("response"));
    CHECK_EQ(body["status"].get<std::string>(), std::string("completed"));
    CHECK(body["completed_at"].is_number_integer());
    CHECK(body["incomplete_details"].is_null());
    CHECK(body["previous_response_id"].is_null());
    CHECK(body["instructions"].is_null());
    CHECK(body["error"].is_null());
    CHECK_EQ(body["tool_choice"].get<std::string>(), std::string("auto"));
    CHECK_EQ(body["truncation"].get<std::string>(), std::string("disabled"));
    CHECK(body["parallel_tool_calls"].get<bool>());
    CHECK_EQ(body["text"]["format"]["type"].get<std::string>(), std::string("text"));
    CHECK(body["reasoning"].is_null());
    CHECK(body["max_output_tokens"].is_null());
    CHECK(body["max_tool_calls"].is_null());
    CHECK(body["store"].get<bool>());
    CHECK(!body["background"].get<bool>());
    CHECK_EQ(body["service_tier"].get<std::string>(), std::string("default"));
    CHECK(body["metadata"].is_null());
    CHECK(body["safety_identifier"].is_null());
    CHECK(body["prompt_cache_key"].is_null());
    CHECK_EQ(body["top_logprobs"].get<int>(), 0);
    CHECK_EQ(body["model"].get<std::string>(), std::string("stub"));
    // F2: the arcint extension key is present only when a loop-guard counter
    // moved; this stub turn moved none.
    CHECK(!body.contains("arcint"));

    // The message item and the usage block.
    CHECK_EQ(body["output"].size(), size_t(1));
    const json& item = body["output"][0];
    CHECK_EQ(item["type"].get<std::string>(), std::string("message"));
    CHECK_EQ(item["role"].get<std::string>(), std::string("assistant"));
    CHECK_EQ(item["status"].get<std::string>(), std::string("completed"));
    CHECK_EQ(item["content"][0]["type"].get<std::string>(), std::string("output_text"));
    CHECK(!item["content"][0]["text"].get<std::string>().empty());
    CHECK(item["content"][0]["annotations"].is_array());
    const json& usage = body["usage"];
    CHECK(usage["input_tokens"].get<int>() > 0);
    CHECK_EQ(usage["total_tokens"].get<int>(),
             usage["input_tokens"].get<int>() + usage["output_tokens"].get<int>());
    CHECK_EQ(usage["input_tokens_details"]["cached_tokens"].get<int>(), 0);
    CHECK_EQ(usage["output_tokens_details"]["reasoning_tokens"].get<int>(), 0);
}

TEST(responses_resource_emits_reasoning_and_function_call_items) {
    // A hand-built generation, because the stub emits no reasoning block and
    // this resource shape must not depend on one.
    ResponseRequest req;
    PreparedChat    prep;
    prep.id      = "resp-1";
    prep.created = 100;
    prep.model   = "stub";

    api::ChatGeneration gen;
    gen.reasoning        = "weigh the options";
    gen.reasoning_closed = true;
    gen.content          = "final answer";

    const json body = api::response_resource(req, prep, gen);
    CHECK_EQ(body["output"].size(), size_t(2));
    if (body["output"].size() < 2) return;
    CHECK_EQ(body["output"][0]["type"].get<std::string>(), std::string("reasoning"));
    CHECK(body["output"][0]["summary"].is_array());
    CHECK_EQ(body["output"][0]["content"][0]["type"].get<std::string>(), std::string("reasoning_text"));
    CHECK_EQ(body["output"][0]["content"][0]["text"].get<std::string>(), std::string("weigh the options"));
    CHECK_EQ(body["output"][1]["type"].get<std::string>(), std::string("message"));

    // Length: incomplete, the reason is the token budget, and the open item is
    // the last one and marked incomplete (spec §Items).
    api::ChatGeneration cut = gen;
    cut.reason              = FinishReason::Length;
    const json incomplete = api::response_resource(req, prep, cut);
    CHECK_EQ(incomplete["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(incomplete["incomplete_details"]["reason"].get<std::string>(),
             std::string("max_output_tokens"));
    CHECK(incomplete["completed_at"].is_null());
    CHECK_EQ(incomplete["output"].size(), size_t(2));
    if (incomplete["output"].size() < 2) return;
    // The reasoning block closed before the budget ran out, so that item stays
    // completed; only the open item (the message) is the last and incomplete.
    CHECK_EQ(incomplete["output"][0]["status"].get<std::string>(), std::string("completed"));
    CHECK_EQ(incomplete["output"].back()["status"].get<std::string>(), std::string("incomplete"));

    // A budget cut inside the reasoning block: the reasoning item is the only
    // output item, is last, and is incomplete (spec §Items).
    api::ChatGeneration open = gen;
    open.reasoning_closed   = false;
    open.content            = "";
    open.reason             = FinishReason::Length;
    const json open_body = api::response_resource(req, prep, open);
    CHECK_EQ(open_body["output"].size(), size_t(1));
    if (open_body["output"].empty()) return;
    CHECK_EQ(open_body["output"][0]["type"].get<std::string>(), std::string("reasoning"));
    CHECK_EQ(open_body["output"][0]["status"].get<std::string>(), std::string("incomplete"));

    api::ChatGeneration loop = gen;
    loop.reason              = FinishReason::Loop;
    const json guarded = api::response_resource(req, prep, loop);
    CHECK_EQ(guarded["incomplete_details"]["reason"].get<std::string>(),
             std::string("loop_guard_abort"));
}

TEST(responses_a_tool_turn_returns_a_function_call_item) {
    Fixture fx;
    json body = base();
    body["input"] = "call the tool";
    body["tools"] = json::array({
        {{"type", "function"}, {"name", "read_file"},
         {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}}},
    });
    ResponseRequest r;
    parse_ok(body, r);
    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());

    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult res = api::run_response(fx.ctx, prep, lease.index());
    CHECK_EQ(res.status, 200);
    if (res.status != 200) return;
    const json& out = res.body["output"];
    bool saw_call = false;
    for (const json& item : out) {
        if (item["type"].get<std::string>() != "function_call") continue;
        saw_call = true;
        CHECK_EQ(item["name"].get<std::string>(), std::string("read_file"));
        CHECK(!item["call_id"].get<std::string>().empty());
        CHECK(item["arguments"].is_string());
        CHECK_EQ(item["status"].get<std::string>(), std::string("completed"));
    }
    CHECK(saw_call);
    CHECK_EQ(res.body["tools"][0]["name"].get<std::string>(), std::string("read_file"));
    CHECK_EQ(res.body["tools"][0]["type"].get<std::string>(), std::string("function"));
}

// -------------------------------------------------------------- error shape
TEST(responses_error_uses_the_spec_spellings) {
    const json e = api::responses_error("nope", "invalid_request", "unsupported_parameter",
                                        "stream");
    CHECK_EQ(e["error"]["type"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(e["error"]["code"].get<std::string>(), std::string("unsupported_parameter"));
    CHECK_EQ(e["error"]["param"].get<std::string>(), std::string("stream"));
    CHECK_EQ(e["error"]["message"].get<std::string>(), std::string("nope"));
    // The chat envelope keeps its own type spelling.
    const json chat = api::error_body("nope", "internal_error");
    CHECK_EQ(chat["error"]["type"].get<std::string>(), std::string("internal_error"));
}

// ------------------------------------------------------------ SSE writer (W2)
namespace {

// Frames as (event name, body, [DONE] seen). The `event:` line is checked to be
// the body's type by the callers; a frame without one is an error.
struct Sse {
    std::vector<std::pair<std::string, json>> events;
    bool done = false;
};

Sse parse_sse(const std::vector<std::string>& raw) {
    Sse out;
    for (const std::string& frame : raw) {
        if (frame == "data: [DONE]\n\n") {
            out.done = true;
            continue;
        }
        if (frame.rfind("event: ", 0) != 0) {
            t::fail(__FILE__, __LINE__, "SSE frame without an event: line: " + frame);
            continue;
        }
        const size_t nl = frame.find('\n');
        const std::string name = frame.substr(7, nl - 7);
        const size_t data = frame.find("data: ", nl);
        if (data == std::string::npos) {
            t::fail(__FILE__, __LINE__, "SSE frame without data: " + frame);
            continue;
        }
        std::string payload = frame.substr(data + 6);
        while (!payload.empty() && payload.back() == '\n') payload.pop_back();
        out.events.emplace_back(name, json::parse(payload));
    }
    return out;
}

// The sequence numbers are 1..N with no gap, and every event's `event:` line is
// its body's `type`.
void check_framing(const Sse& s) {
    for (size_t i = 0; i < s.events.size(); ++i) {
        const auto& [name, body] = s.events[i];
        CHECK_EQ(name, body["type"].get<std::string>());
        CHECK_EQ(body["sequence_number"].get<int>(), static_cast<int>(i + 1));
    }
}

std::string think_close_tag() { return std::string("</") + "thi" + "nk" + ">"; }

// A programmable backend: exact pieces (and ids) in, one FinishReason out. It
// checks the stop flag as the stub and the llama backend do, and turns a failed
// write into Abort/ClientGone.
class PiecesBackend final : public Backend {
public:
    PiecesBackend() {
        tok_.special    = &special;
        st_.id          = "stub";
        st_.served_id   = "stub";
        st_.loaded      = true;
        st_.stub        = true;
        st_.n_ctx       = 4096;
        st_.n_ctx_train = 262144;
    }

    std::vector<std::pair<std::string, int>> pieces;
    // The vocabulary's answers for the markers a dialect spells as control
    // tokens: the ids Tokenizer::special_ids gives back, empty for every tag
    // not named here (the interface's default).
    std::map<std::string, std::vector<int>> special;
    ThinkBlockIds   ids;                  // for the think-state/split cases
    bool            seen_think_open = false;
    int             delay_ms       = 0;   // lets a cancel arrive mid-decode
    FinishReason    reason         = FinishReason::Stop;
    bool            input_error    = false;   // generate() throws an InputError, the route's 400
    bool            throw_after    = false;
    size_t          throw_at       = 0;
    size_t          cancel_at      = SIZE_MAX;   // a cancel by id before this piece (deterministic)
    GenerationStats counters{};

    const ModelStatus& status() const override { return st_; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest& req) const override {
        return render_chatml_stub(req);   // the stub's own template path
    }
    ThinkBlockIds think_block_ids(ChatDialect) const override { return ids; }

    FinishReason generate(const GenerationInput& in, int, const TokenCallback& on_piece,
                          GenerationStats& stats) override {
        if (input_error) throw InputError("tool_grammar: the request's tools are not valid");
        stats.prompt_tokens = 4;
        seen_think_open = in.think_open;
        if (in.stop != nullptr && in.stop->load(std::memory_order_relaxed)) {
            stats.abort_cause = AbortCause::StopSignal;
            return FinishReason::Abort;
        }
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (throw_after && i == throw_at) throw std::runtime_error("backend exploded");
            if (i == cancel_at) {
                stats.abort_cause = AbortCause::Cancelled;
                return FinishReason::Abort;
            }
            if (in.cancel && in.cancel->load(std::memory_order_relaxed)) {
                stats.abort_cause = AbortCause::Cancelled;
                return FinishReason::Abort;
            }
            if (delay_ms > 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            const Control c = on_piece(pieces[i].first, pieces[i].second);
            ++stats.completion_tokens;
            if (c == Control::Cancel) {
                stats.abort_cause = AbortCause::ClientGone;
                return FinishReason::Abort;
            }
            if (c == Control::Stop) return FinishReason::Stop;
        }
        stats.loop_detections = counters.loop_detections;
        stats.loop_nudges     = counters.loop_nudges;
        stats.loop_slaps      = counters.loop_slaps;
        stats.loop_aborts     = counters.loop_aborts;
        stats.loop_self_closes = counters.loop_self_closes;
        stats.loop_door_masked = counters.loop_door_masked;
        stats.loop_door_eog_masked = counters.loop_door_eog_masked;
        stats.loop_context_closes    = counters.loop_context_closes;
        stats.loop_context_no_closer = counters.loop_context_no_closer;
        stats.loop_context_token_index = counters.loop_context_token_index;
        return reason;
    }

private:
    struct Tok final : public Tokenizer {
        const std::map<std::string, std::vector<int>>* special = nullptr;
        std::vector<int> special_ids(std::string_view tag) override {
            if (special == nullptr) return {};
            const auto it = special->find(std::string(tag));
            return it == special->end() ? std::vector<int>() : it->second;
        }
        std::vector<int> encode(std::string_view text) override {
            return std::vector<int>(text.begin(), text.end());
        }
        std::string decode(const std::vector<int>& ids) override {
            return std::string(ids.begin(), ids.end());
        }
        std::string decode_one(int id) override { return std::string(1, static_cast<char>(id)); }
        int         eos_id() const override { return 0; }
    } tok_;
    ModelStatus st_;
};

// A prepared turn built by hand: the stream tests control exactly what the
// backend emits, so they do not depend on the stub's fixed reply.
struct StreamFixture {
    Config       cfg;
    PiecesBackend backend;
    SlotPool     slots{1};
    Context      ctx;
    ResponseRequest req;
    PreparedResponse prep;

    explicit StreamFixture(bool think_open = false, bool by_ids = false, bool tools = false) {
        cfg.stub   = true;
        ctx.cfg    = &cfg;
        ctx.backend = &backend;
        ctx.slots   = &slots;
        prep.req         = req;
        prep.chat.id      = "resp-test";
        prep.chat.created = 1;
        prep.chat.model   = "stub";
        prep.chat.input.sampler.temperature = 0.0f;
        prep.chat.think_open = think_open;
        if (by_ids) prep.chat.think_ids.open_close_ids = {{248068, 248069}};
        if (tools) {
            prep.chat.parse_tool_calls = true;
            prep.chat.schemas = tool_schemas({{"read_file", "", json::object()}});
        }
    }

    std::vector<std::string> run(int fail_at = -1) {
        std::vector<std::string> raw;
        const int slot = 0;
        api::stream_response(ctx, prep, slot, [&](std::string_view frame) {
            if (fail_at >= 0 && static_cast<int>(raw.size()) == fail_at) return false;
            raw.emplace_back(frame);
            return true;
        });
        return raw;
    }
};

}  // namespace

TEST(responses_sse_plain_turn_has_the_lifecycle_and_framing) {
    StreamFixture fx;
    fx.backend.pieces = {{"Hello", 1}, {" world", 2}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    CHECK(s.done);
    // created, in_progress, item added, part added, two deltas, text done,
    // part done, item done, completed.
    CHECK_EQ(s.events.size(), size_t(10));
    if (s.events.size() < 10) return;
    const std::vector<std::string> types = {"response.created", "response.in_progress",
        "response.output_item.added", "response.content_part.added",
        "response.output_text.delta", "response.output_text.delta",
        "response.output_text.done", "response.content_part.done",
        "response.output_item.done", "response.completed"};
    for (size_t i = 0; i < types.size() && i < s.events.size(); ++i) {
        CHECK_EQ(s.events[i].first, types[i]);
    }
    // The opening snapshots are in_progress with no output and no usage.
    CHECK_EQ(s.events[0].second["response"]["status"].get<std::string>(), std::string("in_progress"));
    CHECK(s.events[0].second["response"]["output"].is_array());
    CHECK(s.events[0].second["response"]["output"].empty());
    CHECK(s.events[0].second["response"]["usage"].is_null());
    // The terminal resource carries the full answer and the usage block.
    const json& term = s.events.back().second["response"];
    CHECK_EQ(term["status"].get<std::string>(), std::string("completed"));
    if (term["output"].empty()) return;
    CHECK_EQ(term["output"][0]["content"][0]["text"].get<std::string>(), std::string("Hello world"));
    CHECK_EQ(term["usage"]["output_tokens"].get<int>(), 2);
    CHECK_EQ(term["usage"]["output_tokens_details"]["reasoning_tokens"].get<int>(), 0);
}

TEST(responses_sse_reasoning_closes_before_the_message) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"So", 1}, {" far", 2}, {think_close_tag(), 3}, {"OK", 4}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    // The first reasoning event opens its item; the reasoning deltas precede
    // any output_text delta.
    size_t first_reasoning_delta = s.events.size(), first_text_delta = s.events.size();
    bool saw_reasoning_done = false, message_after_reasoning = false;
    for (size_t i = 0; i < s.events.size(); ++i) {
        const std::string& t = s.events[i].first;
        if (t == "response.reasoning.delta" && first_reasoning_delta == s.events.size())
            first_reasoning_delta = i;
        if (t == "response.output_text.delta" && first_text_delta == s.events.size())
            first_text_delta = i;
        if (t == "response.reasoning.done") saw_reasoning_done = true;
        if (t == "response.output_item.added" && saw_reasoning_done &&
            s.events[i].second["item"]["type"].get<std::string>() == "message")
            message_after_reasoning = true;
    }
    CHECK(first_reasoning_delta < first_text_delta);
    CHECK(saw_reasoning_done);
    CHECK(message_after_reasoning);
    const json& term = s.events.back().second["response"];
    CHECK_EQ(term["output"].size(), size_t(2));
    if (term["output"].size() < 2) return;
    CHECK_EQ(term["output"][0]["type"].get<std::string>(), std::string("reasoning"));
    CHECK_EQ(term["output"][0]["content"][0]["text"].get<std::string>(), std::string("So far"));
    CHECK_EQ(term["output"][1]["content"][0]["text"].get<std::string>(), std::string("OK"));
}

TEST(responses_sse_function_call_name_before_arguments) {
    StreamFixture fx(false, false, /*tools=*/true);
    // The marker is built from parts: a literal one cuts an agent session's
    // own turns in front of it (the Voldemort rule).
    const std::string call = "Sure\n" "<" "tool" "_call" ">" "\n{\"name\": \"read_file\", \"arguments\": "
                             "{\"path\": \"a\"}}\n" "</" "tool" "_call" ">";
    fx.backend.pieces = {{"Sure", 1}, {"\n", 2}, {"<tool", 3}, {"_call", 4}, {">", 5},
                         {"\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool", 6},
                         {"_call>", 7}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    // The call item is added with name and call_id before the argument delta.
    int added = -1, delta = -1, done_args = -1, item_done = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        const std::string& t = s.events[i].first;
        if (t == "response.output_item.added" &&
            s.events[i].second["item"]["type"].get<std::string>() == "function_call" &&
            added < 0) {
            added = static_cast<int>(i);
            CHECK_EQ(s.events[i].second["item"]["name"].get<std::string>(), std::string("read_file"));
            CHECK(!s.events[i].second["item"]["call_id"].get<std::string>().empty());
            CHECK_EQ(s.events[i].second["item"]["arguments"].get<std::string>(), std::string(""));
        }
        if (t == "response.function_call_arguments.delta" && delta < 0)
            delta = static_cast<int>(i);
        if (t == "response.function_call_arguments.done") done_args = static_cast<int>(i);
        if (t == "response.output_item.done" &&
            s.events[i].second["item"]["type"].get<std::string>() == "function_call")
            item_done = static_cast<int>(i);
    }
    CHECK(added >= 0);
    CHECK(added < delta);
    CHECK(delta < done_args);
    CHECK(done_args < item_done);
    if (s.events.back().second["response"]["output"].size() < 2) return;
    CHECK(s.events.back().second["response"]["output"][1]["type"] == json("function_call"));
    CHECK_EQ(s.events.back().second["response"]["status"].get<std::string>(), std::string("completed"));
}

TEST(responses_sse_length_is_incomplete_and_the_open_item_is_last) {
    StreamFixture fx;
    fx.backend.pieces = {{"cut", 1}};
    fx.backend.reason = FinishReason::Length;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    CHECK(s.done);
    CHECK_EQ(s.events.back().first, std::string("response.incomplete"));
    const json& term = s.events.back().second["response"];
    CHECK_EQ(term["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(term["incomplete_details"]["reason"].get<std::string>(), std::string("max_output_tokens"));
    if (term["output"].empty()) return;
    CHECK_EQ(term["output"].back()["status"].get<std::string>(), std::string("incomplete"));
}

TEST(responses_sse_loop_emits_the_counters_then_incomplete) {
    StreamFixture fx;
    fx.backend.pieces = {{"x", 1}};
    fx.backend.reason = FinishReason::Loop;
    fx.backend.counters.loop_detections = 3;
    fx.backend.counters.loop_nudges     = 2;
    fx.backend.counters.loop_slaps      = 1;
    fx.backend.counters.loop_aborts     = 1;
    fx.backend.counters.loop_self_closes = 1;
    fx.backend.counters.loop_door_masked = 4;
    fx.backend.counters.loop_door_eog_masked = 5;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    // The loop-guard event is before the terminal incomplete, and carries v and
    // the seven counters.
    int guard = -1, terminal = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        if (s.events[i].first == "arcint:loop_guard") guard = static_cast<int>(i);
        if (s.events[i].first == "response.incomplete") terminal = static_cast<int>(i);
    }
    CHECK(guard >= 0);
    if (guard < 0) return;
    CHECK(guard < terminal);
    const json& g = s.events[guard].second;
    CHECK_EQ(g["v"].get<int>(), 1);
    for (const char* k : {"detections", "nudges", "slaps", "aborts", "self_closes",
                          "door_masked", "door_eog_masked"})
        CHECK(g.contains(k));
    if (guard < 0) return;
    CHECK_EQ(s.events.back().second["response"]["incomplete_details"]["reason"].get<std::string>(),
             std::string("loop_guard_abort"));
}

TEST(responses_sse_exception_is_error_then_failed) {
    StreamFixture fx;
    fx.backend.pieces     = {{"partial", 1}, {"more", 2}};
    fx.backend.throw_after = true;
    fx.backend.throw_at    = 1;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    CHECK(s.done);
    // An open item closes incomplete first, then the error event, then failed.
    int error = -1, failed_i = -1, item_done = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        const std::string& t = s.events[i].first;
        if (t == "error" && error < 0) error = static_cast<int>(i);
        if (t == "response.output_item.done" && item_done < 0) item_done = static_cast<int>(i);
        if (t == "response.failed") failed_i = static_cast<int>(i);
    }
    CHECK(item_done >= 0);
    CHECK(item_done < error);
    CHECK(error < failed_i);
    const json& err = s.events[error].second["error"];
    CHECK_EQ(err["type"].get<std::string>(), std::string("server_error"));
    CHECK_EQ(err["code"].get<std::string>(), std::string("internal_error"));
    const json& term = s.events.back().second["response"];
    CHECK_EQ(term["status"].get<std::string>(), std::string("failed"));
    CHECK_EQ(term["error"]["code"].get<std::string>(), std::string("internal_error"));
    if (term["output"].empty()) return;
    CHECK_EQ(term["output"].back()["status"].get<std::string>(), std::string("incomplete"));
}

TEST(responses_sse_stop_signal_fails_with_server_stopping) {
    StreamFixture fx;
    std::atomic<bool> stop{true};
    fx.ctx.stop_flag      = &stop;
    fx.prep.chat.input.stop = &stop;   // the route's finish_prepare sets this
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    CHECK(s.done);
    CHECK_EQ(s.events.back().first, std::string("response.failed"));
    CHECK_EQ(s.events.back().second["response"]["status"].get<std::string>(), std::string("failed"));
    CHECK_EQ(s.events.back().second["response"]["error"]["code"].get<std::string>(),
             std::string("server_stopping"));
}

TEST(responses_sse_client_gone_ends_the_stream_silently) {
    StreamFixture fx;
    fx.backend.pieces = {{"Hello", 1}, {" world", 2}, {" again", 3}};
    // The sink fails at the fourth frame (the content-part added), as a closed
    // socket's write does.
    const std::vector<std::string> raw = fx.run(/*fail_at=*/3);
    const Sse s = parse_sse(raw);
    check_framing(s);
    CHECK(!s.done);
    CHECK_EQ(s.events.size(), size_t(3));   // created, in_progress, item added
    for (const auto& [name, body] : s.events) {
        CHECK(name != "response.completed" && name != "response.failed" &&
              name != "response.incomplete");
    }
}

TEST(responses_sse_counts_reasoning_tokens_where_the_split_is_by_ids) {
    StreamFixture fx(/*think_open=*/true, /*by_ids=*/true);
    // Two reasoning tokens, the closer's id, then one answer token.
    fx.backend.pieces = {{"a", 10}, {"b", 11}, {think_close_tag(), 248069}, {"c", 12}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    if (term["output"].size() < 2) return;
    CHECK_EQ(term["output"][0]["type"].get<std::string>(), std::string("reasoning"));
    CHECK_EQ(term["output"][0]["content"][0]["text"].get<std::string>(), std::string("ab"));
    CHECK_EQ(term["output"][1]["content"][0]["text"].get<std::string>(), std::string("c"));
    // R7: the id split counts the two reasoning pieces; 0 only for text splits.
    CHECK_EQ(term["usage"]["output_tokens_details"]["reasoning_tokens"].get<int>(), 2);
}

TEST(responses_non_stream_counts_reasoning_tokens_from_the_split) {
    // The same id-split pieces through the non-streamed builder: R7 applies to
    // both paths, not only the stream.
    StreamFixture fx(/*think_open=*/true, /*by_ids=*/true);
    fx.backend.pieces = {{"a", 10}, {"b", 11}, {think_close_tag(), 248069}, {"c", 12}};
    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult r = api::run_response(fx.ctx, fx.prep, lease.index());
    CHECK_EQ(r.status, 200);
    if (r.status != 200) return;
    CHECK_EQ(r.body["usage"]["output_tokens_details"]["reasoning_tokens"].get<int>(), 2);
    if (r.body["output"].empty()) return;
    CHECK_EQ(r.body["output"][0]["content"][0]["text"].get<std::string>(), std::string("ab"));
}

TEST(responses_busy_refusal_keeps_the_slots_diagnostics) {
    // Review F1: the 429 carries the chat 503's slots (and lanes) numbers.
    Fixture fx;
    const auto held = fx.slots.acquire_for(0);
    CHECK_EQ(held.index(), 0);
    api::SlotPool::Lease lease;
    int slot = -1;
    auto err = api::acquire_slot(fx.ctx, -1, lease, slot);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 503);
    CHECK(err->body.contains("slots"));
    const api::HttpResult busy = api::responses_busy(*err);
    CHECK_EQ(busy.status, 429);
    CHECK_EQ(busy.body["error"]["type"].get<std::string>(), std::string("too_many_requests"));
    CHECK_EQ(busy.body["error"]["code"].get<std::string>(), std::string("all_lanes_busy"));
    CHECK(busy.body.contains("slots"));
    if (!busy.body.contains("slots")) return;
    CHECK_EQ(busy.body["slots"]["total"].get<int>(), 1);
    CHECK_EQ(busy.body["slots"]["free"].get<int>(), 0);
}

// ------------------------------------------------------- state (W3)
namespace {

std::shared_ptr<api::StoredResponse> stored_entry(const std::string& id, int lane,
                                                  const std::string& prompt = "p") {
    auto e       = std::make_shared<api::StoredResponse>();
    e->id        = id;
    e->lane      = lane;
    e->status    = "completed";
    e->prompt    = prompt;
    e->prompt_ids.assign(prompt.begin(), prompt.end());
    e->prefix_hash = api::sha256_hex(prompt);
    e->output_items = json::array({json{{"type", "message"}, {"id", "msg-1"}, {"role", "assistant"},
                                        {"status", "completed"},
                                        {"content", json::array({{{"type", "output_text"},
                                                                  {"text", "ok"}}})}}});
    return e;
}

// A hand-built store for the W3 cases that do not need a server.
api::ResponseStore::Limits limits(int entries, uint64_t bytes = 1ull << 20, int64_t ttl = 600) {
    api::ResponseStore::Limits l;
    l.entries = entries;
    l.bytes   = bytes;
    l.ttl_s   = ttl;
    return l;
}

}  // namespace

TEST(responses_store_lru_and_bytes_limits_per_lane) {
    api::ResponseStore store(limits(2));
    store.put(stored_entry("a", 0));
    store.put(stored_entry("b", 0));
    store.put(stored_entry("c", 0));   // 3 entries, limit 2: `a` (LRU) goes
    CHECK_EQ(store.entries(), 2);
    CHECK(store.get("a", 0) == nullptr);
    CHECK(store.get("b", 0) != nullptr);
    CHECK(store.get("c", 0) != nullptr);

    // The byte limit binds first when the entries fit: two ~950-byte entries
    // under a 1000-byte limit leave one, and the older one is evicted.
    api::ResponseStore small(limits(32, 1000));
    std::string        text(100, 'x');
    small.put(stored_entry("a", 0, text));
    small.put(stored_entry("b", 0, text));
    CHECK_EQ(small.entries(), 1);
    CHECK(small.get("a", 0) == nullptr);
    CHECK(small.get("b", 0) != nullptr);
    CHECK(small.bytes() > 0);
}

TEST(responses_store_ttl_sweeps_expired_entries) {
    api::ResponseStore store(limits(32, 1ull << 20, /*ttl=*/10));
    store.put(stored_entry("a", 0));
    const int64_t now = static_cast<int64_t>(std::time(nullptr));
    store.sweep(now + 5);
    CHECK(store.get("a", 0) != nullptr);
    store.sweep(now + 11);
    CHECK_EQ(store.entries(), 0);
}

TEST(responses_store_lane_scoped_and_entries_zero) {
    api::ResponseStore store(limits(32));
    store.put(stored_entry("a", 0));
    CHECK(store.get("a", 1) == nullptr);   // wrong lane: not found
    CHECK(store.get("a", 0) != nullptr);

    // Review R4: --responses-store-entries 0 retains nothing.
    api::ResponseStore off(limits(0));
    off.put(stored_entry("a", 0));
    CHECK_EQ(off.entries(), 0);
    CHECK(off.get("a", 0) == nullptr);
}

TEST(responses_slot_try_acquire_is_non_blocking) {
    SlotPool pool(2);
    const auto first = pool.try_acquire(0);
    CHECK_EQ(first.index(), 0);
    const auto busy = pool.try_acquire(0);
    CHECK_EQ(busy.index(), -1);   // taken: refused, not waited for
    const auto other = pool.try_acquire(1);
    CHECK_EQ(other.index(), 1);
}

TEST(responses_a_two_turn_continuation_rebuilds_and_echoes) {
    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});

    // Turn 1: a tool turn, so the stored assistant turn carries a function_call.
    json b1 = {{"model", "stub"}, {"input", "read it"}, {"max_output_tokens", 256},
               {"tools", json::array({{{"type", "function"}, {"name", "read_file"},
                                       {"parameters", {{"type", "object"},
                                                       {"properties", {{"path", {{"type", "string"}}}}}}}}})}};
    ResponseRequest r1;
    parse_ok(b1, r1);
    PreparedResponse p1;
    CHECK(!api::prepare_response(fx.ctx, std::move(r1), p1).has_value());
    const api::HttpResult res1 = api::run_response(fx.ctx, p1, 0);
    CHECK_EQ(res1.status, 200);
    if (res1.status != 200) return;
    const std::string id = res1.body["id"].get<std::string>();
    std::string call_id;
    for (const json& item : res1.body["output"])
        if (item["type"].get<std::string>() == "function_call")
            call_id = item["call_id"].get<std::string>();
    CHECK(!call_id.empty());
    CHECK(fx.ctx.responses->get(id, -1) != nullptr);

    // Turn 2: previous_response_id plus the function_call_output.
    json b2 = {{"model", "stub"}, {"previous_response_id", id}, {"max_output_tokens", 256},
               {"tools", json::array({{{"type", "function"}, {"name", "read_file"},
                                       {"parameters", {{"type", "object"},
                                                       {"properties", {{"path", {{"type", "string"}}}}}}}}})},
               {"input", json::array({{{"type", "function_call_output"},
                                       {"call_id", call_id}, {"output", "alpha"}}})}};
    ResponseRequest r2;
    parse_ok(b2, r2);
    PreparedResponse p2;
    const auto err = api::prepare_response(fx.ctx, std::move(r2), p2);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    // Stored input messages (1 user) + the stored assistant turn + the new
    // tool output. W6g: the output's message item and its function_call item
    // are ONE assistant run, so the continuation rebuilds ONE assistant
    // ChatMessage carrying the text and the call (its own turn), exactly the
    // shape a full-history request maps to.
    CHECK_EQ(p2.chat.req.messages.size(), 3u);
    if (p2.chat.req.messages.size() < 3) return;
    CHECK_EQ(p2.chat.req.messages[1].role, std::string("assistant"));
    CHECK_EQ(p2.chat.req.messages[1].tool_calls.size(), size_t(1));
    // Guard the index: a regression that splits the run must fail the CHECKs
    // above, not read past the vector.
    if (p2.chat.req.messages[1].tool_calls.empty()) return;
    CHECK_EQ(p2.chat.req.messages[1].tool_calls[0].id, call_id);
    CHECK_EQ(p2.chat.req.messages[2].role, std::string("tool"));
    CHECK_EQ(p2.chat.req.messages[2].tool_call_id, call_id);
    CHECK_EQ(p2.chat.req.messages[2].content, std::string("alpha"));
    CHECK(p2.affinity_slot >= 0);

    const api::HttpResult res2 = api::run_response(fx.ctx, p2, 0);
    CHECK_EQ(res2.status, 200);
    if (res2.status != 200) return;
    CHECK_EQ(res2.body["previous_response_id"].get<std::string>(), id);
}

TEST(responses_store_false_keeps_nothing) {
    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    json b1 = base();
    b1["store"] = false;
    ResponseRequest r1;
    parse_ok(b1, r1);
    PreparedResponse p1;
    CHECK(!api::prepare_response(fx.ctx, std::move(r1), p1).has_value());
    const api::HttpResult res1 = api::run_response(fx.ctx, p1, 0);
    CHECK_EQ(res1.status, 200);
    const std::string id = res1.body["id"].get<std::string>();
    CHECK(fx.ctx.responses->get(id, -1) == nullptr);

    json b2 = base();
    b2["previous_response_id"] = id;
    ResponseRequest r2;
    parse_ok(b2, r2);
    PreparedResponse p2;
    auto err = api::prepare_response(fx.ctx, std::move(r2), p2);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->body["error"]["code"].get<std::string>(), std::string("previous_response_not_found"));
}

TEST(responses_continuation_prefix_mismatch_is_not_found) {
    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    auto e = stored_entry("resp-x", -1, "a prompt this server no longer renders");
    e->prefix_hash = std::string(64, '0');   // a hash the current render never yields
    fx.ctx.responses->put(e);

    json b = base();
    b["previous_response_id"] = "resp-x";
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    auto err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->body["error"]["code"].get<std::string>(), std::string("previous_response_not_found"));
    CHECK(fx.ctx.responses->get("resp-x", -1) == nullptr);   // a 400 evicts the chain
}

TEST(responses_r4_entries_zero_refuses_every_continuation) {
    // Review R4: entries=0 disables retention, so a continuation always answers
    // previous_response_not_found even though the store exists.
    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{0, 1ull << 20, 600});
    json b = base();
    b["previous_response_id"] = "resp-anything";
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    auto err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->body["error"]["code"].get<std::string>(), std::string("previous_response_not_found"));
}

TEST(responses_store_limits_are_per_lane) {
    api::ResponseStore store(limits(1));
    store.put(stored_entry("a", 0));
    store.put(stored_entry("b", 1));   // another lane: its own one-entry budget
    CHECK_EQ(store.entries(), 2);
    CHECK(store.get("a", 0) != nullptr);
    CHECK(store.get("b", 1) != nullptr);
}

TEST(responses_slot_affinity_tries_the_stored_slot_then_falls_back) {
    Fixture fx;
    auto other = fx.slots.try_acquire(0);
    CHECK_EQ(other.index(), 0);   // the affinity slot is taken
    api::SlotPool::Lease lease;
    int slot = -1;
    auto err = api::acquire_slot(fx.ctx, -1, lease, slot, /*affinity=*/0);
    CHECK(err.has_value());   // falls back to the ordinary acquire, which is busy
    if (err.has_value()) CHECK_EQ(err->status, 503);
    other = api::SlotPool::Lease();   // release

    // Free again: the affinity look now wins without the fallback.
    api::SlotPool::Lease lease2;
    int slot2 = -1;
    CHECK(!api::acquire_slot(fx.ctx, -1, lease2, slot2, /*affinity=*/0).has_value());
    CHECK_EQ(slot2, 0);
}

TEST(responses_bogus_previous_id_is_not_found) {
    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    json b = base();
    b["previous_response_id"] = "resp-never";
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    auto err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->body["error"]["code"].get<std::string>(), std::string("previous_response_not_found"));
}

TEST(responses_a_failed_continuation_evicts_the_entry) {
    StreamFixture fx;   // PiecesBackend: it can throw on demand
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    fx.backend.pieces = {{"ok", 1}, {" done", 2}};
    json b1 = base();
    ResponseRequest r1;
    parse_ok(b1, r1);
    PreparedResponse p1;
    CHECK(!api::prepare_response(fx.ctx, std::move(r1), p1).has_value());
    const api::HttpResult res1 = api::run_response(fx.ctx, p1, 0);
    CHECK_EQ(res1.status, 200);
    if (res1.status != 200) return;
    const std::string id = res1.body["id"].get<std::string>();
    CHECK(fx.ctx.responses->get(id, -1) != nullptr);

    // Turn 2 continues and the engine throws: the server answered 500, so the
    // state it continued from is broken and must not be reused.
    fx.backend.throw_after = true;
    fx.backend.throw_at    = 0;
    json b2 = base();
    b2["previous_response_id"] = id;
    ResponseRequest r2;
    parse_ok(b2, r2);
    PreparedResponse p2;
    auto err = api::prepare_response(fx.ctx, std::move(r2), p2);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    const api::HttpResult res2 = api::run_response(fx.ctx, p2, 0);
    CHECK_EQ(res2.status, 500);
    CHECK(fx.ctx.responses->get(id, -1) == nullptr);
}

// ------------------------------------------------------- F2 (W2 review)
TEST(responses_stream_sends_loop_guard_when_any_counter_moved) {
    StreamFixture fx;
    fx.backend.pieces = {{"x", 1}};
    fx.backend.counters.loop_detections = 1;   // moved, but the turn ended Stop
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    bool guard = false;
    CHECK_EQ(s.events.back().first, std::string("response.completed"));
    for (size_t i = 0; i < s.events.size(); ++i) {
        if (s.events[i].first == "arcint:loop_guard") {
            guard = true;
            CHECK_EQ(s.events[i].second["detections"].get<int>(), 1);
        }
    }
    CHECK(guard);   // parity with the chat route's loop_guard object
}

// feyntalk W3.4: the context guard's event. The stream names the arithmetic
// and, when the guard fired, the forced close with the emitted-token index, in
// the same index space as arcint:token.
TEST(responses_sse_context_event_reports_the_guard) {
    StreamFixture fx;
    fx.backend.pieces = {{"a", 1}, {"b", 2}};
    fx.backend.counters.loop_context_closes    = 1;
    fx.backend.counters.loop_context_token_index = 7;
    fx.prep.chat.input.sampler.think_ctx_reserve = 64;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    int context = -1, terminal = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        if (s.events[i].first == "arcint:context") context = static_cast<int>(i);
        if (s.events[i].first == "response.completed") terminal = static_cast<int>(i);
    }
    CHECK(context >= 0);
    if (context < 0) return;
    CHECK(context < terminal);
    const json& c = s.events[context].second;
    CHECK_EQ(c["v"].get<int>(), 1);
    CHECK_EQ(c["used"].get<int>(), 6);       // 4 prompt + 2 pieces
    CHECK_EQ(c["n_ctx"].get<int>(), 4096);
    CHECK_EQ(c["remaining"].get<int>(), 4090);
    CHECK(c["forced_close"].get<bool>());
    CHECK_EQ(c["token_index"].get<int>(), 7);
}

TEST(responses_non_stream_resource_carries_arcint_loop_guard_when_moved) {
    StreamFixture fx;
    fx.backend.pieces = {{"x", 1}};
    fx.backend.counters.loop_nudges = 2;
    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult r = api::run_response(fx.ctx, fx.prep, lease.index());
    CHECK_EQ(r.status, 200);
    if (r.status != 200) return;
    CHECK(r.body.contains("arcint"));
    if (!r.body.contains("arcint")) return;
    CHECK_EQ(r.body["arcint"]["loop_guard"]["nudges"].get<int>(), 2);
}

// ------------------------------------------------ instructions (W3.1)
namespace {

// Turn 1 with `instructions`, stored on the stub; returns the response id.
std::string stored_with_instructions(Fixture& fx, const std::string& instructions) {
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    json b = {{"model", "stub"}, {"input", "first"}, {"instructions", instructions},
              {"max_output_tokens", 256}};
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    const api::HttpResult res = api::run_response(fx.ctx, p, 0);
    CHECK_EQ(res.status, 200);
    return res.status == 200 ? res.body["id"].get<std::string>() : std::string();
}

}  // namespace

TEST(responses_continuation_resending_the_same_instructions_keeps_one_head) {
    // OpenAI-compatible clients send their full system prompt as `instructions`
    // on every turn. Resending the same text must not duplicate it: the stored
    // head is replaced by the identical message, so the shared prefix bytes (and
    // the slot-affinity prefix hash) stay the same.
    Fixture fx;
    const std::string id = stored_with_instructions(fx, "be terse");
    CHECK(!id.empty());
    if (id.empty()) return;

    json b = {{"model", "stub"}, {"previous_response_id", id}, {"instructions", "be terse"},
              {"input", "second"}, {"max_output_tokens", 256}};
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    const auto err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    int systems = 0;
    for (const ChatMessage& m : p.chat.req.messages) if (m.role == "system") ++systems;
    CHECK_EQ(systems, 1);   // the head, once
    CHECK_EQ(p.chat.req.messages[0].role, std::string("system"));
    CHECK_EQ(p.chat.req.messages[0].content, std::string("be terse"));
    // The rendered head+stored half is still the stored prompt's bytes: the
    // current renderer reproduces the stored prefix (checked in prepare) and the
    // head is the same message in the same position.
    CHECK_EQ(fx.ctx.responses->get(id, -1)->prefix_hash,
             api::sha256_hex(fx.backend->render_chat(fx.ctx.responses->get(id, -1)->chat)));
}

TEST(responses_continuation_changed_instructions_replace_the_head) {
    // A new system prompt replaces the stored head in place (first), never
    // appended after the assistant turn: Qwen-family templates reject a system
    // message that is not first.
    Fixture fx;
    const std::string id = stored_with_instructions(fx, "be terse");
    CHECK(!id.empty());
    if (id.empty()) return;

    json b = {{"model", "stub"}, {"previous_response_id", id}, {"instructions", "be verbose"},
              {"input", "second"}, {"max_output_tokens", 256}};
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    const auto err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    CHECK_EQ(p.chat.req.messages[0].role, std::string("system"));
    CHECK_EQ(p.chat.req.messages[0].content, std::string("be verbose"));
    int systems = 0;
    for (const ChatMessage& m : p.chat.req.messages) if (m.role == "system") ++systems;
    CHECK_EQ(systems, 1);
    CHECK(p.chat.req.messages[1].content != std::string("be terse"));
}

TEST(responses_continuation_without_instructions_keeps_the_stored_head) {
    // No instructions on the new request means "no new guidance", not "drop the
    // stored system prompt": the stored head stays first, and no system message
    // is added.
    Fixture fx;
    const std::string id = stored_with_instructions(fx, "be terse");
    CHECK(!id.empty());
    if (id.empty()) return;

    json b = {{"model", "stub"}, {"previous_response_id", id}, {"input", "second"},
              {"max_output_tokens", 256}};
    ResponseRequest r;
    parse_ok(b, r);
    PreparedResponse p;
    const auto err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    CHECK_EQ(p.chat.req.messages[0].role, std::string("system"));
    CHECK_EQ(p.chat.req.messages[0].content, std::string("be terse"));
    int systems = 0;
    for (const ChatMessage& m : p.chat.req.messages) if (m.role == "system") ++systems;
    CHECK_EQ(systems, 1);
}

// ---------------------------------------------------- cancel by id (W4)
TEST(responses_in_flight_registry_registers_and_removes) {
    api::ResponseStore store(api::ResponseStore::Limits{32, 1ull << 20, 600});
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    auto entry = std::make_shared<api::InFlightResponse>();
    entry->id     = "resp-flight";
    entry->lane   = 0;
    entry->cancel = cancel;
    entry->prep   = std::make_shared<api::PreparedResponse>();
    store.begin_in_flight(entry);

    const auto found = store.find_in_flight("resp-flight");
    CHECK(found != nullptr);
    if (!found) return;
    CHECK_EQ(found->lane, 0);
    found->cancel->store(true, std::memory_order_relaxed);
    CHECK(cancel->load(std::memory_order_relaxed));
    CHECK(store.find_in_flight("resp-other") == nullptr);

    // store=false registers while in flight and removes at the end: the
    // registry is not the store.
    CHECK_EQ(store.entries(), 0);
    store.end_in_flight("resp-flight");
    CHECK(store.find_in_flight("resp-flight") == nullptr);
}

TEST(responses_stream_cancel_emits_cancelled_then_incomplete) {
    StreamFixture fx;
    fx.backend.pieces   = {{"one", 1}, {" two", 2}, {" three", 3}, {" four", 4},
                           {" five", 5}, {" six", 6}};
    fx.backend.delay_ms = 15;
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    fx.prep.chat.input.cancel = cancel;
    fx.prep.chat.input.peer_alive = [cancel] {
        return !cancel->load(std::memory_order_relaxed);
    };

    std::vector<std::string> raw;
    api::stream_response(fx.ctx, fx.prep, 0, [&](std::string_view frame) {
        raw.emplace_back(frame);
        // The client asks to cancel after the first answer delta.
        if (std::string_view(frame).find("\"response.output_text.delta\"") != std::string_view::npos)
            cancel->store(true, std::memory_order_relaxed);
        return true;
    });
    const Sse s = parse_sse(raw);
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    CHECK(s.done);
    int cancelled = -1, terminal = -1, item_done = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        const std::string& t = s.events[i].first;
        if (t == "arcint:response.cancelled" && cancelled < 0) cancelled = static_cast<int>(i);
        if (t == "response.incomplete") terminal = static_cast<int>(i);
        if (t == "response.output_item.done") item_done = static_cast<int>(i);
    }
    CHECK(cancelled >= 0);
    if (cancelled < 0) return;
    CHECK_EQ(s.events[cancelled].second["v"].get<int>(), 1);
    CHECK(item_done < cancelled);   // the open item closes before the terminal
    CHECK(cancelled < terminal);
    CHECK_EQ(s.events[terminal].second["response"]["status"].get<std::string>(),
             std::string("incomplete"));
    CHECK_EQ(s.events[terminal].second["response"]["incomplete_details"]["reason"].get<std::string>(),
             std::string("cancelled"));
    CHECK_EQ(s.events[terminal].second["response"]["output"].back()["status"].get<std::string>(),
             std::string("incomplete"));
}

TEST(responses_non_stream_cancel_returns_the_incomplete_resource) {
    StreamFixture fx;
    fx.backend.pieces   = {{"one", 1}, {" two", 2}, {" three", 3}, {" four", 4}};
    fx.backend.delay_ms = 30;
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    fx.prep.chat.input.cancel = cancel;
    fx.prep.chat.input.peer_alive = [cancel] {
        return !cancel->load(std::memory_order_relaxed);
    };

    api::HttpResult result;
    std::thread run([&] { result = api::run_response(fx.ctx, fx.prep, 0); });
    std::this_thread::sleep_for(std::chrono::milliseconds(70));
    cancel->store(true, std::memory_order_relaxed);
    run.join();

    CHECK_EQ(result.status, 200);
    if (result.status != 200) return;
    CHECK_EQ(result.body["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(result.body["incomplete_details"]["reason"].get<std::string>(), std::string("cancelled"));
    CHECK_EQ(result.body["output"].back()["status"].get<std::string>(), std::string("incomplete"));
}

TEST(responses_stub_cancel_is_named_and_aborts_at_the_prefill_boundary) {
    // The stub proof: make_stub_backend(..., prefill_ubatches=4), the cancel
    // flag set before the run. The backend sees it at its first ubatch boundary
    // (the same check the real backend makes), names the cause Cancelled, and
    // the turn returns the incomplete resource.
    auto backend = make_stub_backend(4096, 0, {}, {}, {}, /*prefill_ubatches=*/4);
    SlotPool slots(1);
    Config   cfg;
    cfg.stub = true;
    Context ctx;
    ctx.cfg = &cfg;
    ctx.backend = backend.get();
    ctx.slots   = &slots;
    ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});

    PreparedResponse prep;
    prep.req         = ResponseRequest{};
    prep.chat.id     = "resp-cancel";
    prep.chat.model  = "stub";
    prep.chat.input.prompt = "a prompt a prefill holds";
    auto cancel = std::make_shared<std::atomic<bool>>(true);
    prep.chat.input.cancel = cancel;
    prep.chat.input.peer_alive = [cancel] {
        return !cancel->load(std::memory_order_relaxed);
    };
    prep.affinity_slot = -1;

    const auto lease = slots.acquire_for(0);
    const api::HttpResult r = api::run_response(ctx, prep, lease.index());
    CHECK_EQ(r.status, 200);
    if (r.status != 200) return;
    CHECK(r.body.is_object() && r.body.contains("status"));
    if (!(r.body.is_object() && r.body.contains("status"))) return;
    CHECK_EQ(r.body["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(r.body["incomplete_details"]["reason"].get<std::string>(), std::string("cancelled"));
    // Nothing decoded: the abort was at the first prefill boundary, not after
    // the whole prompt had been forwarded.
    CHECK_EQ(r.body["usage"]["output_tokens"].get<int>(), 0);
}

// ------------------------- reasoning replay (docs/campaigns/feyntalk.md W3.2)
namespace {

// A device-free context whose backend renders the stub template but emits a
// chosen piece sequence, so the replay path and the generation split are the
// real ones.
struct ReplayFixture {
    Config        cfg;
    PiecesBackend backend;
    SlotPool      slots{1};
    Context       ctx;

    explicit ReplayFixture(bool with_store = true) {
        cfg.stub    = true;
        ctx.cfg     = &cfg;
        ctx.backend = &backend;
        ctx.slots   = &slots;
        if (with_store)
            ctx.responses = std::make_shared<api::ResponseStore>(
                api::ResponseStore::Limits{32, 1ull << 20, 600});
    }

    std::string prepare_run(const json& body) {
        ResponseRequest r;
        parse_ok(body, r);
        PreparedResponse p;
        CHECK(!api::prepare_response(ctx, std::move(r), p).has_value());
        const api::HttpResult res = api::run_response(ctx, p, 0);
        CHECK_EQ(res.status, 200);
        return res.status == 200 ? res.body["id"].get<std::string>() : std::string();
    }
};

std::string open_tag() {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    return pairs.empty() ? std::string() : pairs[0].first;
}
std::string close_tag() {
    const auto& pairs = think_tag_pairs(ChatDialect::Qwen);
    return pairs.empty() ? std::string() : pairs[0].second;
}

json reasoning_item(const std::string& text) {
    return {{"type", "reasoning"},
            {"summary", json::array()},
            {"content", json::array({{{"type", "reasoning_text"}, {"text", text}}})}};
}

}  // namespace

TEST(responses_pairs_reasoning_items_with_the_next_assistant_item) {
    // The pairing rule: a reasoning item (or several in a row, their
    // reasoning_text parts joined with a newline) belongs to the NEXT assistant
    // item — an assistant message or a function_call. Any other item in between
    // drops the pending reasoning; about the last user message the template then
    // decides what to show. W6g: a message item and the function_calls that
    // follow it are ONE assistant run, so the first call joins the message (it
    // does not open a second turn), while a reasoning item restarts the run and
    // the next call opens a new turn carrying it.
    json body = base();
    body["input"] = json::array({
        reasoning_item("r-one"),
        {{"type", "message"}, {"role", "assistant"}, {"content", "one"}},
        {{"type", "function_call"}, {"call_id", "c1"}, {"name", "f"}, {"arguments", "{}"}},
        reasoning_item("r-two-a"),
        reasoning_item("r-two-b"),
        {{"type", "function_call"}, {"call_id", "c2"}, {"name", "f"}, {"arguments", "{}"}},
        reasoning_item("r-orphan"),
        {{"type", "message"}, {"role", "user"}, {"content", "u"}},
        {{"type", "message"}, {"role", "assistant"}, {"content", "last"}},
    });
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 4u);
    if (r.chat.messages.size() < 4) return;
    CHECK_EQ(r.chat.messages[0].role, std::string("assistant"));
    CHECK_EQ(r.chat.messages[0].content, std::string("one"));
    CHECK_EQ(r.chat.messages[0].reasoning, std::string("r-one"));
    CHECK_EQ(r.chat.messages[0].tool_calls.size(), size_t(1));   // c1 joined the message
    // Guard the index: a regression that splits the run must fail the CHECK
    // above, not read past the vector.
    if (r.chat.messages[0].tool_calls.empty()) return;
    CHECK_EQ(r.chat.messages[0].tool_calls[0].id, std::string("c1"));
    CHECK_EQ(r.chat.messages[1].role, std::string("assistant"));
    CHECK_EQ(r.chat.messages[1].reasoning, std::string("r-two-a\nr-two-b"));
    CHECK_EQ(r.chat.messages[1].tool_calls.size(), size_t(1));
    if (r.chat.messages[1].tool_calls.empty()) return;   // guard the index
    CHECK_EQ(r.chat.messages[1].tool_calls[0].id, std::string("c2"));
    CHECK_EQ(r.chat.messages[2].role, std::string("user"));
    CHECK_EQ(r.chat.messages[3].reasoning, std::string(""));   // orphan dropped at the user
}

TEST(responses_continuation_renders_the_stored_reasoning_like_full_history) {
    // A tool loop has no new user turn between the assistant turn and the tool
    // output, so the stored assistant turn sits AFTER the last user message and
    // the Qwen3 template shows its reasoning block. A continuation must render
    // that block exactly as a full-history client request does (pi replays the
    // reasoning item of every past assistant turn), so the prefix can match.
    ReplayFixture fx;
    fx.backend.pieces = {{open_tag(), 1}, {"WHY", 2}, {close_tag(), 3}, {"ANSWER", 4}};

    json b1 = {{"model", "stub"}, {"input", "question"}, {"max_output_tokens", 256}};
    const std::string id = fx.prepare_run(b1);
    CHECK(!id.empty());
    if (id.empty()) return;
    const auto stored = fx.ctx.responses->get(id, -1);
    CHECK(stored != nullptr);
    if (!stored) return;
    bool saw_reasoning_item = false;
    for (const json& item : stored->output_items)
        if (item["type"].get<std::string>() == "reasoning") saw_reasoning_item = true;
    CHECK(saw_reasoning_item);

    // Turn 2a: a continuation whose new input is a tool output (no new user).
    json b2 = {{"model", "stub"}, {"previous_response_id", id},
               {"input", json::array({{{"type", "function_call_output"},
                                       {"call_id", "call_x"}, {"output", "tool-result"}}})},
               {"max_output_tokens", 256}};
    ResponseRequest r2;
    parse_ok(b2, r2);
    PreparedResponse p2;
    CHECK(!api::prepare_response(fx.ctx, std::move(r2), p2).has_value());
    const std::string cont_prompt = p2.chat.input.prompt;
    CHECK(cont_prompt.find("WHY") != std::string::npos);   // after the last user message

    // Turn 2b: the same history as a full-history Responses request.
    json b3 = {{"model", "stub"},
               {"input", json::array({
                    {{"type", "message"}, {"role", "user"}, {"content", "question"}},
                    reasoning_item("WHY"),
                    {{"type", "message"}, {"role", "assistant"}, {"content", "ANSWER"}},
                    {{"type", "function_call_output"}, {"call_id", "call_x"},
                     {"output", "tool-result"}}})},
               {"max_output_tokens", 256}};
    ResponseRequest r3;
    parse_ok(b3, r3);
    PreparedResponse p3;
    CHECK(!api::prepare_response(fx.ctx, std::move(r3), p3).has_value());
    CHECK_EQ(cont_prompt, p3.chat.input.prompt);

    // The chat route's full-history form renders the same prompt.
    json chat = {{"model", "stub"},
                 {"messages", json::array({
                      {{"role", "user"}, {"content", "question"}},
                      {{"role", "assistant"}, {"content", "ANSWER"},
                       {"reasoning_content", "WHY"}},
                      {{"role", "tool"}, {"tool_call_id", "call_x"},
                       {"content", "tool-result"}}})},
                 {"max_tokens", 256}};
    ChatRequest creq;
    CHECK(!parse_chat_request(chat, creq).has_value());
    PreparedChat cp;
    CHECK(!api::prepare_from_chat(fx.ctx, std::move(creq), cp).has_value());
    CHECK_EQ(cp.input.prompt, cont_prompt);
}

TEST(responses_think_state_stays_keyed_to_the_generation_start) {
    // Engine-maintainer point: a replayed, closed reasoning block inside the
    // PROMPT must not make the new generation look "inside a think block". The
    // open state is the generation prompt's own opener; the split of the new
    // answer (opener id, reasoning, closer id, answer) must be right, with and
    // without thinking enabled.
    for (const bool thinking : {true, false}) {
        ReplayFixture fx(/*with_store=*/false);
        fx.backend.ids = ThinkBlockIds{};
        fx.backend.ids.open_close_ids = {{248068, 248069}};
        fx.backend.ids.open_ids       = {248068};
        fx.backend.ids.close_ids      = {248069};
        fx.backend.pieces = {{"x", 248068}, {"NEW-REASON", 7}, {"y", 248069},
                             {"NEW-ANSWER", 8}};

        json body = {{"model", "stub"},
                     {"messages", json::array({
                          {{"role", "user"}, {"content", "earlier"}},
                          {{"role", "assistant"}, {"content", "OLD-ANSWER"},
                           {"reasoning_content", "OLD-REASONING"}},
                          {{"role", "user"}, {"content", "now"}}})},
                     {"chat_template_kwargs", {{"enable_thinking", thinking}}},
                     {"max_tokens", 256}};
        ChatRequest req;
        CHECK(!parse_chat_request(body, req).has_value());
        PreparedChat prep;
        CHECK(!api::prepare_from_chat(fx.ctx, std::move(req), prep).has_value());
        // The rendered prompt ends outside a block: the history's closed block
        // is not the generation's start state.
        CHECK(!prep.think_open);
        CHECK_EQ(prep.input.think_open, false);
        const api::HttpResult r = api::run_chat(fx.ctx, prep, 0);
        CHECK_EQ(r.status, 200);
        if (r.status != 200) continue;
        CHECK_EQ(fx.backend.seen_think_open, false);   // the mask runs outside a block
        const json& msg = r.body["choices"][0]["message"];
        CHECK_EQ(msg["reasoning_content"].get<std::string>(), std::string("NEW-REASON"));
        CHECK(msg["reasoning_closed"].get<bool>());
        CHECK_EQ(msg["content"].get<std::string>(), std::string("NEW-ANSWER"));
    }
}

// ------------------------------------------------- W3.5 truncation: "auto"
namespace {

// The cheap compaction tier's small default: 256 tokens of room for the
// answer. A request's own max_output_tokens is used when smaller; the
// operator's --think-ctx-reserve overrides both.
constexpr int kDefaultFitReserve = 256;

// Long enough to matter under the stub's run-based tokenizer (a run of one
// repeated character is ONE token; words are what count), so the fit pass has
// real tokens to free.
std::string reasoning_text(const char* tag) {
    std::string out;
    for (int i = 0; i < 30; ++i) out += std::string(tag) + " reason about the port line ";
    return out;
}

// A replayed tool loop with two RENDERED reasoning blocks: the last user
// message sits before both assistant turns, which is the stub template's
// Qwen3 rule (reasoning only for assistant turns after the last user).
ResponseRequest replay_request(std::string truncation) {
    ResponseRequest r;
    r.chat.model = "stub";
    r.truncation = std::move(truncation);
    ChatMessage u;
    u.role    = "user";
    u.content = "find the port";
    ChatMessage a1;
    a1.role      = "assistant";
    a1.content   = "checking the config";
    a1.reasoning = reasoning_text("OLD") + " OLD-REASON";
    ToolCall c1;
    c1.id        = "call_0";
    c1.name      = "read_file";
    c1.arguments = "{}";
    a1.tool_calls.push_back(c1);
    ChatMessage t1;
    t1.role         = "tool";
    t1.tool_call_id = "call_0";
    t1.content      = "8080";
    ChatMessage a2;
    a2.role      = "assistant";
    a2.content   = "reading it back";
    a2.reasoning = reasoning_text("NEW") + " NEW-REASON";
    ToolCall c2;
    c2.id        = "call_1";
    c2.name      = "read_file";
    c2.arguments = "{}";
    a2.tool_calls.push_back(c2);
    ChatMessage t2;
    t2.role         = "tool";
    t2.tool_call_id = "call_1";
    t2.content      = "8080";
    r.chat.messages = {u, a1, t1, a2, t2};
    return r;
}

// The stub renderer and tokenizer do not depend on n_ctx, so a probe fixture
// gives the expected counts before the case's own fixture picks its n_ctx.
int prompt_tokens_of(const ChatRequest& req) {
    Fixture probe;
    return static_cast<int>(probe.backend->tokenizer().encode(probe.backend->render_chat(req)).size());
}

// The prompt with the oldest reasoning block removed, and with both removed:
// the oracle the expected numbers come from. Dropping reasoning never touches
// a message body, a tool call or a tool output.
int tokens_without_first(const ResponseRequest& r) {
    ChatRequest c = r.chat;
    c.messages[1].reasoning.clear();
    return prompt_tokens_of(c);
}

int tokens_without_both(const ResponseRequest& r) {
    ChatRequest c = r.chat;
    c.messages[1].reasoning.clear();
    c.messages[3].reasoning.clear();
    return prompt_tokens_of(c);
}

}  // namespace

// Fits: nothing is dropped and the prompt is the renderer's own bytes, exactly
// today's prompt.
TEST(responses_truncation_auto_fits_and_drops_nothing) {
    ResponseRequest r = replay_request("auto");
    const int       full = prompt_tokens_of(r.chat);
    Fixture         fx(full + kDefaultFitReserve);

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 0);
    CHECK_EQ(prep.chat.truncation.tokens_before, full);
    CHECK_EQ(prep.chat.truncation.tokens_after, full);
    CHECK_EQ(prep.chat.truncation.reserve, kDefaultFitReserve);
    CHECK_EQ(prep.chat.input.prompt, fx.backend->render_chat(prep.chat.req));
}

// Over by a little: the OLDEST reasoning block is dropped, the newest stays in
// the prompt. The restore keeps the whole history in prep.chat.req.
TEST(responses_truncation_auto_drops_the_oldest_block_only) {
    ResponseRequest r = replay_request("auto");
    const int       full = prompt_tokens_of(r.chat);
    const int       one  = tokens_without_first(r);
    CHECK(one < full);
    Fixture fx(one + kDefaultFitReserve);

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 1);
    CHECK_EQ(prep.chat.truncation.tokens_before, full);
    CHECK_EQ(prep.chat.truncation.tokens_after, one);
    CHECK_EQ(prep.chat.truncation.tokens_freed(), full - one);
    CHECK_EQ(prep.chat.truncation.reserve, kDefaultFitReserve);
    CHECK(prep.chat.input.prompt.find("NEW-REASON") != std::string::npos);
    CHECK(prep.chat.input.prompt.find("OLD-REASON") == std::string::npos);
    // The store and the echo keep the full history: the drop is per request.
    CHECK_EQ(prep.chat.req.messages.size(), 5u);
    if (prep.chat.req.messages.size() < 5) return;
    CHECK(prep.chat.req.messages[1].reasoning.find("OLD-REASON") != std::string::npos);
    CHECK(prep.chat.req.messages[3].reasoning.find("NEW-REASON") != std::string::npos);
    CHECK_EQ(prep.chat.req.messages[1].tool_calls.size(), 1u);   // untouched
}

// Over by more: several blocks go, oldest first, the newest last.
TEST(responses_truncation_auto_drops_several_newest_last) {
    ResponseRequest r = replay_request("auto");
    const int       two = tokens_without_both(r);
    Fixture fx(two + kDefaultFitReserve);

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 2);
    CHECK_EQ(prep.chat.truncation.tokens_after, two);
    CHECK(prep.chat.input.prompt.find("NEW-REASON") == std::string::npos);
    CHECK(prep.chat.input.prompt.find("OLD-REASON") == std::string::npos);
    CHECK_EQ(prep.chat.req.messages.size(), 5u);
}

// N1: auto may truncate, it never refuses more than disabled. Nothing left to
// drop and n_ctx - reserve < tokens < n_ctx: disabled serves (the context
// guard forces the closer early), so auto serves too -- with the first
// render's count, nothing counted as dropped.
TEST(responses_truncation_auto_never_refuses_more_than_disabled) {
    ResponseRequest r;
    r.chat.model = "stub";
    r.truncation = "auto";
    ChatMessage u;
    u.role    = "user";
    u.content = "a prompt with no replayed reasoning at all";
    r.chat.messages = {u};
    const int tokens = prompt_tokens_of(r.chat);
    Fixture fx(tokens + 100);   // limit = tokens - 156: over the fit limit, under n_ctx

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 0);
    CHECK_EQ(prep.chat.truncation.tokens_before, tokens);
    CHECK_EQ(prep.chat.truncation.tokens_after, tokens);

    ResponseRequest disabled;
    disabled.chat.model = "stub";
    disabled.truncation = "disabled";
    disabled.chat.messages = {u};
    PreparedResponse prep2;
    CHECK(!api::prepare_response(fx.ctx, std::move(disabled), prep2).has_value());
    CHECK_EQ(prep.chat.input.prompt, prep2.chat.input.prompt);
}

// Nothing left to drop and the prompt reaches n_ctx: the same 400 code, the
// message names the drops and how many tokens are still over, and the counts
// reach the client (N4).
TEST(responses_truncation_auto_exhausted_past_n_ctx_is_the_same_400_with_counts) {
    ResponseRequest r = replay_request("auto");
    const int       two = tokens_without_both(r);
    Fixture fx(two - 5);

    PreparedResponse prep;
    const auto       err = api::prepare_response(fx.ctx, std::move(r), prep);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("context_length_exceeded"));
    const std::string msg = e["message"].get<std::string>();
    CHECK(msg.find("reasoning dropped: 2 blocks, still 5 over") != std::string::npos);
    CHECK_EQ(err->body.value("prompt_tokens", -1), two);
    CHECK_EQ(err->body.value("n_ctx", -1), two - 5);
    CHECK(err->body.contains("overflow"));   // a regression fails, it does not throw
    if (err->body.contains("overflow")) CHECK_EQ(err->body["overflow"].get<int>(), 5);
    CHECK(err->body.contains("fit_reserve"));
    if (err->body.contains("fit_reserve"))
        CHECK_EQ(err->body["fit_reserve"].get<int>(), kDefaultFitReserve);
    CHECK(err->body.contains("reasoning_dropped_blocks"));
    if (err->body.contains("reasoning_dropped_blocks"))
        CHECK_EQ(err->body["reasoning_dropped_blocks"].get<int>(), 2);
    CHECK(!err->body.contains("arcint"));   // a refusal is not a response
}

// R5: exhausted under n_ctx with REAL drops. Both reasoning blocks are gone
// and the prompt is still over the fit limit, but it stays under n_ctx: served
// with blocks 2 and the fit numbers, no refusal (the N1 rule with drops).
TEST(responses_truncation_auto_exhausted_under_n_ctx_serves) {
    ResponseRequest r = replay_request("auto");
    const int       two = tokens_without_both(r);
    Fixture fx(two + 100);   // limit = two - 156: over it, under n_ctx

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 2);
    CHECK_EQ(prep.chat.truncation.tokens_after, two);
    CHECK(prep.chat.input.prompt.find("OLD-REASON") == std::string::npos);
    CHECK_EQ(prep.chat.req.messages.size(), 5u);   // the store/echo stays full
}

// N2: reasoning the template never renders is not a drop. The last user
// message is the request's end here, so the earlier assistant's reasoning is
// not in the prompt; clearing it changes nothing, and the fit pass must not
// count it (nor spend a counted re-render on it). The prompt is over the fit
// limit but under n_ctx, so it is served.
TEST(responses_truncation_auto_ignores_reasoning_the_template_never_renders) {
    ResponseRequest r;
    r.chat.model = "stub";
    r.truncation = "auto";
    ChatMessage u1;
    u1.role    = "user";
    u1.content = "first question";
    ChatMessage a;
    a.role      = "assistant";
    a.content   = "earlier answer";
    a.reasoning = reasoning_text("OLD") + " OLD-REASON";
    ChatMessage u2;
    u2.role    = "user";
    u2.content = "second question";
    r.chat.messages = {u1, a, u2};
    const int tokens = prompt_tokens_of(r.chat);
    Fixture fx(tokens + 100);   // over the fit limit, under n_ctx

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 0);
    CHECK_EQ(prep.chat.truncation.tokens_before, tokens);
    CHECK_EQ(prep.chat.truncation.tokens_after, tokens);
    CHECK(prep.chat.input.prompt.find("OLD-REASON") == std::string::npos);
    CHECK_EQ(prep.chat.req.messages.size(), 3u);
    if (prep.chat.req.messages.size() > 1)
        CHECK(prep.chat.req.messages[1].reasoning.find("OLD-REASON") != std::string::npos);
}

namespace {
// A template that does not reference reasoning_content: it renders without the
// blocks and says so through the capability the fit pass reads.
class NoReasoningBackend final : public Backend {
public:
    ModelStatus st;
    const ModelStatus& status() const override { return st; }
    Tokenizer&          tokenizer() override { return tok_; }
    std::string         render_chat(const ChatRequest& req) const override {
        ChatRequest copy = req;
        for (ChatMessage& m : copy.messages) m.reasoning.clear();
        return render_chatml_stub(copy);
    }
    nlohmann::json template_caps() const override {
        return nlohmann::json{{"supports_preserve_reasoning", false}};
    }
    FinishReason generate(const GenerationInput&, int, const TokenCallback&,
                          GenerationStats&) override {
        return FinishReason::Stop;
    }

private:
    struct Tok final : public Tokenizer {
        std::vector<int> encode(std::string_view text) override {
            return std::vector<int>(text.begin(), text.end());
        }
        std::string decode(const std::vector<int>& ids) override {
            return std::string(ids.begin(), ids.end());
        }
        std::string decode_one(int id) override { return std::string(1, static_cast<char>(id)); }
        int         eos_id() const override { return 0; }
    } tok_;
};

int no_reasoning_tokens(const ChatRequest& req) {
    NoReasoningBackend backend;
    return static_cast<int>(backend.tokenizer().encode(backend.render_chat(req)).size());
}
}  // namespace

// R5: a template without reasoning_content skips the whole fit pass -- the
// call is served and nothing is reported, even where the renderer would be over
// the fit limit. The capability is what the pass reads, not a guess.
TEST(responses_truncation_auto_skips_a_template_without_reasoning_content) {
    Config           cfg;
    cfg.stub = true;
    NoReasoningBackend backend;
    backend.st.id        = "stub";
    backend.st.served_id = "stub";
    backend.st.loaded    = true;
    api::SlotPool slots(1);
    api::Context  ctx{&cfg, &backend, &slots};

    ResponseRequest r = replay_request("auto");
    const int tokens = no_reasoning_tokens(r.chat);
    backend.st.n_ctx = tokens + 100;   // over the fit limit, under n_ctx

    PreparedResponse prep;
    CHECK(!api::prepare_response(ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 0);
    CHECK_EQ(prep.chat.truncation.tokens_before, tokens);
    CHECK_EQ(prep.chat.truncation.tokens_after, tokens);
    CHECK(prep.chat.input.prompt.find("OLD-REASON") == std::string::npos);
}

// disabled and an absent field keep today's 400 exactly: no fit pass, no
// reasoning dropped, the same message and bytes.
TEST(responses_truncation_disabled_and_absent_keep_todays_400) {
    ResponseRequest r = replay_request("disabled");
    const int       full = prompt_tokens_of(r.chat);
    Fixture fx(full);

    PreparedResponse prep;
    const auto       err = api::prepare_response(fx.ctx, std::move(r), prep);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    const json disabled = err->body;

    ResponseRequest absent = replay_request("disabled");   // the parse default
    PreparedResponse prep2;
    const auto       err2 = api::prepare_response(fx.ctx, std::move(absent), prep2);
    CHECK(err2.has_value());
    if (!err2.has_value()) return;
    CHECK_EQ(err2->body.dump(), disabled.dump());
    const std::string msg = disabled["error"]["message"].get<std::string>();
    CHECK(msg.find("does not truncate") != std::string::npos);
    // R3: the disabled/absent 400 keeps today's top-level keys -- no
    // `overflow` copied from the error's own record (that key is the fit
    // pass's, auto only).
    CHECK(!disabled.contains("overflow"));
    CHECK(!disabled.contains("fit_reserve"));
    CHECK(!disabled.contains("reasoning_dropped_blocks"));
}

// The fit pass leaves the request's max_output_tokens worth of room when it is
// smaller than the default, and still fits a prompt that already has room.
TEST(responses_truncation_auto_reserve_uses_max_output_tokens_when_smaller) {
    ResponseRequest r = replay_request("auto");
    r.max_output_tokens       = 64;
    r.chat.sampler.max_tokens = 64;
    const int full = prompt_tokens_of(r.chat);
    Fixture fx(full + kDefaultFitReserve);

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 0);
    CHECK_EQ(prep.chat.truncation.reserve, 64);
}

// The non-streamed resource: truncation is echoed, and the arcint extension
// carries blocks dropped, tokens freed and prompt before/after.
TEST(responses_truncation_auto_reports_in_the_non_streamed_resource) {
    ResponseRequest r = replay_request("auto");
    const int       full = prompt_tokens_of(r.chat);
    const int       one  = tokens_without_first(r);
    Fixture fx(one + kDefaultFitReserve);

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult res = api::run_response(fx.ctx, prep, lease.index());
    CHECK_EQ(res.status, 200);
    if (res.status != 200) return;
    CHECK_EQ(res.body["truncation"].get<std::string>(), std::string("auto"));
    CHECK(res.body.contains("arcint"));
    if (!res.body.contains("arcint")) return;
    const json& t = res.body["arcint"]["truncated"];
    CHECK_EQ(t["blocks_dropped"].get<int>(), 1);
    CHECK_EQ(t["tokens_freed"].get<int>(), full - one);
    CHECK_EQ(t["prompt_tokens_before"].get<int>(), full);
    CHECK_EQ(t["prompt_tokens_after"].get<int>(), one);
    CHECK_EQ(res.body["usage"]["input_tokens"].get<int>(), one);
}

// An InputError from generate() is the request's own content (the tool grammar
// the tools cannot be built from): run_response answers it 400 with the
// responses envelope -- invalid_request, param input -- not a 500.
TEST(responses_input_error_is_a_400) {
    Config        cfg;
    PiecesBackend backend;
    backend.input_error = true;
    api::SlotPool slots(1);
    api::Context  ctx{&cfg, &backend, &slots};
    json body = base();                       // the file's own minimal response body helper
    ResponseRequest r;
    parse_ok(body, r);
    PreparedResponse prep;
    CHECK(!api::prepare_response(ctx, std::move(r), prep).has_value());
    const auto lease = slots.acquire_for(0);
    const api::HttpResult r2 = api::run_response(ctx, prep, lease.index());
    CHECK_EQ(r2.status, 400);
    const json e = r2.body;   // HttpResult::body is already a json: plumbing only
    CHECK_EQ(e["error"]["type"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(e["error"]["code"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(e["error"]["param"].get<std::string>(), std::string("input"));
}

// The stream's arcint:truncated event: same fields, v, and before the terminal
// event.
TEST(responses_sse_truncated_event_reports_the_fit_pass) {
    StreamFixture fx;
    fx.backend.pieces = {{"a", 1}};
    fx.prep.chat.truncation.blocks_dropped   = 2;
    fx.prep.chat.truncation.tokens_before    = 500;
    fx.prep.chat.truncation.tokens_after     = 380;
    fx.prep.chat.truncation.reserve          = kDefaultFitReserve;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    int truncated = -1, terminal = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        if (s.events[i].first == "arcint:truncated") truncated = static_cast<int>(i);
        if (s.events[i].first == "response.completed") terminal = static_cast<int>(i);
    }
    CHECK(truncated >= 0);
    if (truncated < 0) return;
    CHECK(truncated < terminal);
    const json& t = s.events[truncated].second;
    CHECK_EQ(t["v"].get<int>(), 1);
    CHECK_EQ(t["blocks_dropped"].get<int>(), 2);
    CHECK_EQ(t["tokens_freed"].get<int>(), 120);
    CHECK_EQ(t["prompt_tokens_before"].get<int>(), 500);
    CHECK_EQ(t["prompt_tokens_after"].get<int>(), 380);
}

// A continuation after a truncated turn still works, and the store kept the
// full history: the drop was this turn's prompt, not a rewrite of the state.
TEST(responses_truncation_auto_continuation_keeps_the_full_store) {
    ResponseRequest r = replay_request("auto");
    const int       one = tokens_without_first(r);
    // 128 tokens of extra room: the continuation adds one assistant turn and a
    // short user item, which the fit pass leaves untouched.
    Fixture fx(one + kDefaultFitReserve + 128);
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});

    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK_EQ(prep.chat.truncation.blocks_dropped, 1);
    const auto             lease = fx.slots.acquire_for(0);
    const api::HttpResult  turn1 = api::run_response(fx.ctx, prep, lease.index());
    CHECK_EQ(turn1.status, 200);
    const std::string id = prep.chat.id;

    const auto stored = fx.ctx.responses->get(id, prep.chat.lane);
    CHECK(stored != nullptr);
    if (stored == nullptr) return;
    CHECK_EQ(stored->chat.messages.size(), 5u);
    if (stored->chat.messages.size() < 5) return;
    CHECK(stored->chat.messages[1].reasoning.find("OLD-REASON") != std::string::npos);
    CHECK(stored->chat.messages[3].reasoning.find("NEW-REASON") != std::string::npos);

    // The next turn: same truncation setting, the full stored history plus the
    // new user item. Its prompt renders no past reasoning (the template's rule
    // for assistant turns before the last user), so the fit pass has nothing to
    // drop; the prefix check must still match the stored full render.
    ResponseRequest next;
    next.chat.model = "stub";
    ChatMessage u;
    u.role    = "user";
    u.content = "go on";
    next.chat.messages = {u};
    next.truncation    = "auto";
    next.previous_response_id     = id;
    next.has_previous_response_id = true;
    PreparedResponse prep2;
    const auto       err = api::prepare_response(fx.ctx, std::move(next), prep2);
    CHECK(!err.has_value());
}

// ------------------------------------------------- feyntalk W6a (token mode)
//
// The request protocol and the renderer material (docs/campaigns/feyntalk.md,
// "Token mode, revised", D1/D4): token mode's three fields, the hashes checked
// before the slot, `input_ids` accepted by the schema but refused until W6f,
// the material bundle and its canonical hash, and the stub's 404. The red run
// was against a skeleton that refused token mode and returned a placeholder
// material; the cases below failed, then the protocol made them pass.
namespace {

const std::string kHashA = "sha256:" + std::string(64, 'a');
const std::string kHashB = "sha256:" + std::string(64, 'b');

// A complete token-mode request: the two hashes and a stream.
json token_body(const std::string& renderer_hash, const std::string& prompt_hash,
                bool stream = true) {
    json b = base();
    b["stream"] = stream;
    b["arcint"] = {{"v", 1},
                   {"token_mode", true},
                   {"renderer_hash", renderer_hash},
                   {"render", {{"prompt_sha256", prompt_hash}}}};
    return b;
}

// What a unit with a material serves: the model names are volatile; the five
// hashable parts are the backend's, and the stub's fixture only needs a hash.
json synthetic_material(const std::string& hash = kHashA) {
    return json{{"schema", "feyntalk-render/1"},
                {"hash", hash},
                {"model", {{"served_id", "stub"}, {"canonical_id", "stub"},
                           {"quant", "none"}, {"arch", "stub"}}},
                {"decode", {{"pieces_b64", json::array()}, {"eos", 0},
                            {"eog_ids", json::array({0})}}},
                {"encode", {{"tokens", json::array()}, {"merges", json::array()},
                            {"token_types", json::array()}, {"model", "stub"},
                            {"pre", ""}, {"add_bos", false},
                            {"special_text", json::object()}}},
                {"chat_template", {{"text", ""}, {"source", "gguf"}}},
                {"special_tokens", {{"think", json::array()},
                                    {"tool_call", {{"open_ids", json::array()},
                                                   {"close_ids", json::array()}}}}},
                {"parser", {{"reasoning", "tags/1"}, {"tool_calls", "qwen3-coder/1"}}}};
}

}  // namespace

TEST(responses_token_mode_request_maps_its_three_fields) {
    // The arcint object no longer refuses token_mode; the parsed request carries
    // the flag and both hashes for the pre-slot check.
    ResponseRequest out;
    const json     b = token_body(kHashA, kHashB);
    auto           err = api::parse_response_request(b, out);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    CHECK(out.token_mode);
    CHECK_EQ(out.renderer_hash, kHashA);
    CHECK_EQ(out.render_prompt_sha256, kHashB);
    CHECK(out.chat.stream);
}

TEST(responses_token_mode_input_ids_is_accepted_and_served) {
    // arcint.input_ids is now accepted and served directly as prompt_ids.
    ResponseRequest out;
    json b = token_body(kHashA, kHashB);
    b["arcint"]["input_ids"] = json::array({1, 2, 3});
    auto err = api::parse_response_request(b, out);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    CHECK_EQ(out.input_ids.size(), size_t(3));
    CHECK_EQ(out.input_ids[0], 1);
    CHECK_EQ(out.input_ids[2], 3);
}

TEST(responses_token_mode_requires_a_stream) {
    ResponseRequest out;
    const json     b = token_body(kHashA, kHashB, /*stream=*/false);
    auto           err = api::parse_response_request(b, out);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("unsupported_parameter"));
    CHECK_EQ(e["param"].get<std::string>(), std::string("stream"));
}

TEST(responses_token_mode_refuses_an_image_part) {
    // Text-only: the renderer's prompt is text, and an image would leave it.
    json b = token_body(kHashA, kHashB);
    b["input"] = json::array({
        {{"type", "message"},
         {"role", "user"},
         {"content", json::array({{{"type", "input_text"}, {"text", "look"}},
                                  {{"type", "input_image"},
                                   {"image_url", "data:image/png;base64,AAAA"}}})}},
    });
    check_refusal(b, "unsupported_parameter", "arcint.token_mode", "token mode image");
}

TEST(responses_arcint_renderer_hash_without_token_mode_is_refused) {
    // No silent acceptance: a hash without the mode names no turn to check.
    json b = base();
    b["arcint"] = {{"v", 1}, {"renderer_hash", kHashA}};
    check_refusal(b, "invalid_request", "arcint.token_mode", "renderer_hash alone");
}

TEST(responses_arcint_render_hash_must_be_a_sha256_string) {
    for (const auto& bad : {std::string("sha256:xyz"), std::string(64, 'a'),
                                  "sha256:" + std::string(63, 'a')}) {
        json b = token_body(bad, kHashB);
        check_refusal(b, "invalid_request", "arcint.renderer_hash", "malformed renderer_hash");
    }
}

TEST(responses_arcint_render_has_no_unknown_keys) {
    json b = token_body(kHashA, kHashB);
    b["arcint"]["render"]["foo"] = true;
    check_refusal(b, "unsupported_parameter", "arcint.render.foo", "unknown render key");
}

TEST(responses_token_mode_409_without_material) {
    // The stub serves no material: token mode cannot be served, loudly, and no
    // slot is taken.
    Fixture fx;
    ResponseRequest r;
    parse_ok(token_body(kHashA, kHashB), r);
    PreparedResponse p;
    const auto       err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 409);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("renderer_mismatch"));
    CHECK_EQ(e["param"].get<std::string>(), std::string("arcint.token_mode"));
    CHECK_EQ(fx.slots.free(), fx.slots.total());
}

TEST(responses_token_mode_renderer_hash_mismatch_is_a_409_before_the_slot) {
    Fixture fx(4096, synthetic_material(kHashA));
    ResponseRequest r;
    parse_ok(token_body(kHashB, kHashB), r);
    PreparedResponse p;
    const auto       err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 409);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("renderer_mismatch"));
    CHECK_EQ(e["param"].get<std::string>(), std::string("arcint.renderer_hash"));
    CHECK_EQ(fx.slots.free(), fx.slots.total());
}

TEST(responses_token_mode_prompt_hash_mismatch_is_a_409_before_the_slot) {
    Fixture fx(4096, synthetic_material(kHashA));
    ResponseRequest r;
    parse_ok(token_body(kHashA, kHashB), r);   // matching material, wrong render
    PreparedResponse p;
    const auto       err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 409);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("renderer_mismatch"));
    CHECK_EQ(e["param"].get<std::string>(), std::string("arcint.render.prompt_sha256"));
    CHECK_EQ(fx.slots.free(), fx.slots.total());
}

TEST(responses_token_mode_matching_hashes_prepare) {
    // The gateway's render is the served render: a text-mode prepare on the same
    // request gives the prompt the gateway would have hashed.
    Fixture fx(4096, synthetic_material(kHashA));
    ResponseRequest off;
    parse_ok(base(), off);
    PreparedResponse po;
    CHECK(!api::prepare_response(fx.ctx, std::move(off), po).has_value());
    const std::string prompt_hash = api::sha256_hex(po.chat.input.prompt);

    ResponseRequest r;
    parse_ok(token_body(kHashA, "sha256:" + prompt_hash), r);
    PreparedResponse p;
    const auto       err = api::prepare_response(fx.ctx, std::move(r), p);
    CHECK(!err.has_value());
    if (err.has_value()) return;
    CHECK(p.req.token_mode);
    CHECK_EQ(p.chat.input.prompt, po.chat.input.prompt);
}

TEST(responses_arcint_preserve_thinking_is_read) {
    json b = base();
    b["arcint"] = {{"v", 1}, {"preserve_thinking", true}};
    ResponseRequest out;
    CHECK(!api::parse_response_request(b, out).has_value());
    CHECK(out.chat.has_preserve_thinking);
    CHECK(out.chat.preserve_thinking);
}

TEST(responses_arcint_preserve_thinking_must_be_a_boolean) {
    json b = base();
    b["arcint"] = {{"v", 1}, {"preserve_thinking", 3}};
    ResponseRequest out;
    auto err = api::parse_response_request(b, out);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(e["param"].get<std::string>(), std::string("arcint.preserve_thinking"));
}

TEST(responses_token_mode_hash_covers_preserve_thinking) {
    // A gateway that rendered with preserve_thinking must not match an engine
    // that rendered without it: the hash is over the rendered prompt, so the
    // two renders must differ and a stale hash is a 409.
    Fixture fx(4096, synthetic_material(kHashA));

    ChatMessage u0;
    u0.role = "user"; u0.content = "first";
    ChatMessage a;
    a.role = "assistant"; a.content = "answer"; a.reasoning = "REASON-OLD";
    ChatMessage u1;
    u1.role = "user"; u1.content = "steer";

    ResponseRequest plain;
    plain.chat.model    = "stub";
    plain.chat.messages = {u0, a, u1};
    const std::string without = fx.backend->render_chat(plain.chat);

    ResponseRequest flagged = plain;
    flagged.chat.preserve_thinking     = true;
    flagged.chat.has_preserve_thinking = true;
    const std::string with = fx.backend->render_chat(flagged.chat);
    CHECK(without != with);   // the flag changes the bytes the hash covers

    auto request_with_hash = [&](const std::string& hash) {
        ResponseRequest rr;
        rr.chat            = flagged.chat;
        rr.token_mode      = true;
        rr.renderer_hash   = kHashA;
        rr.render_prompt_sha256 = hash;
        return rr;
    };

    PreparedResponse p1;
    const auto e1 = api::prepare_response(fx.ctx, request_with_hash("sha256:" + api::sha256_hex(without)), p1);
    CHECK(e1.has_value());
    if (e1.has_value()) {
        CHECK_EQ(e1->status, 409);
        CHECK_EQ(e1->body["error"]["param"].get<std::string>(),
                 std::string("arcint.render.prompt_sha256"));
    }
    PreparedResponse p2;
    const auto e2 = api::prepare_response(fx.ctx, request_with_hash("sha256:" + api::sha256_hex(with)), p2);
    CHECK(!e2.has_value());
}

TEST(responses_renderer_endpoint_is_404_without_material) {
    Fixture fx;
    const api::RendererBundle r = api::renderer_bundle(fx.ctx);
    CHECK_EQ(r.status, 404);
    if (r.status != 404 || r.error.empty()) return;
    const json e = json::parse(r.error)["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("renderer_not_served"));
}

TEST(responses_renderer_endpoint_serves_the_material) {
    Fixture fx(4096, synthetic_material(kHashB));
    const api::RendererBundle r = api::renderer_bundle(fx.ctx);
    CHECK_EQ(r.status, 200);
    if (r.status != 200 || r.body == nullptr) return;
    const json body = json::parse(*r.body);
    CHECK(body.contains("schema"));
    CHECK(body.contains("hash"));
    if (!body.contains("schema") || !body.contains("hash")) return;
    CHECK_EQ(body["schema"].get<std::string>(), std::string("feyntalk-render/1"));
    CHECK_EQ(body["hash"].get<std::string>(), kHashB);
    CHECK(body.contains("decode"));
    CHECK(body.contains("chat_template"));
    CHECK(body.contains("special_tokens"));
    CHECK(body.contains("parser"));
}

TEST(props_reports_token_mode_and_the_renderer_hash) {
    Fixture off;
    const json p0 = api::props(off.ctx);
    CHECK(p0.contains("token_mode"));
    CHECK(p0.contains("renderer_hash"));
    if (!p0.contains("token_mode") || !p0.contains("renderer_hash")) return;
    CHECK_EQ(p0["token_mode"].get<std::string>(), std::string("off"));
    CHECK(p0["renderer_hash"].is_null());

    Fixture ready(4096, synthetic_material(kHashB));
    const json p1 = api::props(ready.ctx);
    CHECK(p1.contains("token_mode"));
    CHECK(p1.contains("renderer_hash"));
    if (!p1.contains("token_mode") || !p1.contains("renderer_hash")) return;
    CHECK_EQ(p1["token_mode"].get<std::string>(), std::string("ready"));
    CHECK_EQ(p1["renderer_hash"].get<std::string>(), kHashB);
}

// ------------------------------------------------------- the canonical hash

TEST(renderer_canonical_dump_sorts_keys_and_has_no_whitespace) {
    const json v = {{"b", 1}, {"a", json::array({2, 3})}, {"z", {{"y", 2}, {"x", 1}}}};
    CHECK_EQ(lgc::canonical_dump(v), std::string("{\"a\":[2,3],\"b\":1,\"z\":{\"x\":1,\"y\":2}}"));
    // Non-ASCII stays raw (UTF-8), not \u-escaped.
    const json u = {{"t", "Grüße"}};
    CHECK_EQ(lgc::canonical_dump(u), std::string("{\"t\":\"Grüße\"}"));
    // Floats are not in the hashable material and are refused, not rounded.
    bool threw = false;
    try { (void)lgc::canonical_dump(json{{"f", 0.5}}); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

TEST(renderer_canonical_hash_is_the_sha256_of_the_canonical_dump) {
    // The digest is fixed here so the engine and the gateway cannot drift apart
    // on separators or key order.
    const json v = {{"a", 2}, {"b", json::array({2, 3})}};
    CHECK_EQ(lgc::canonical_sha256(v),
             std::string("sha256:135a674abfbcdc7913758dc48a2bb88a2376d0bf85a7000ba0b0ef69cd449079"));
    CHECK_EQ(lgc::canonical_sha256(v), "sha256:" + api::sha256_hex(lgc::canonical_dump(v)));
}

TEST(renderer_material_hash_is_stable_and_excludes_the_model_names) {
    RendererMaterialParts parts;
    parts.model         = {{"served_id", "one"}, {"canonical_id", "one.gguf"},
                           {"quant", "Q4_K - Medium"}, {"arch", "qwen35"}};
    parts.decode        = {{"pieces_b64", json::array({"QQ=="})}, {"eos", 0},
                           {"eog_ids", json::array({0})}};
    parts.encode        = {{"tokens", json::array()}, {"merges", json::array()},
                           {"token_types", json::array()}, {"model", "bpe"},
                           {"pre", "qwen2"}, {"add_bos", false},
                           {"special_text", json::object()}};
    parts.chat_template = {{"text", "tmpl"}, {"source", "gguf"}};
    parts.special_tokens = {{"think", json::array()}, {"tool_call", json::object()}};
    parts.parser        = {{"reasoning", "tags/1"}, {"tool_calls", "qwen3-coder/1"}};

    const json a = assemble_renderer_material(parts);
    CHECK(a.contains("schema"));
    CHECK(a.contains("hash"));
    if (!a.contains("schema") || !a.contains("hash")) return;
    CHECK_EQ(a["schema"].get<std::string>(), std::string("feyntalk-render/1"));
    CHECK_EQ(a["hash"].get<std::string>().rfind("sha256:", 0), size_t(0));
    // The same parts built with a different key order give the same digest:
    // this is what two loads of the same artifact must see.
    RendererMaterialParts reordered;
    reordered.parser        = {{"tool_calls", "qwen3-coder/1"}, {"reasoning", "tags/1"}};
    reordered.special_tokens = {{"tool_call", json::object()}, {"think", json::array()}};
    reordered.chat_template = {{"source", "gguf"}, {"text", "tmpl"}};
    reordered.encode        = parts.encode;
    reordered.decode        = parts.decode;
    reordered.model         = {{"arch", "qwen35"}, {"quant", "Q4_K - Medium"},
                               {"canonical_id", "one.gguf"}, {"served_id", "one"}};
    const json b = assemble_renderer_material(reordered);
    CHECK_EQ(a["hash"].get<std::string>(), b["hash"].get<std::string>());

    // The model names are volatile: a rename must not change the material hash.
    parts.model = {{"served_id", "two"}, {"canonical_id", "one.gguf"},
                   {"quant", "Q4_K - Medium"}, {"arch", "qwen35"}};
    const json renamed = assemble_renderer_material(parts);
    CHECK_EQ(a["hash"].get<std::string>(), renamed["hash"].get<std::string>());

    // A changed piece is a different material, not a cached one.
    parts.decode = {{"pieces_b64", json::array({"Qg=="})}, {"eos", 0},
                    {"eog_ids", json::array({0})}};
    const json changed = assemble_renderer_material(parts);
    CHECK(a["hash"].get<std::string>() != changed["hash"].get<std::string>());
}

// ------------------------------- a Harmony turn's frame in the material
//
// A gateway renderer cannot split a Harmony turn by ids alone: the channel name
// and a call's recipient are header text, so the material has to carry the
// block frame as ids and say which call form the body is. The lookup below
// answers the markers; the strings the backend asks it for are core/markers.h's
// Harmony markers, the constants the token stream hands to the vocabulary for
// its own channel and message ids (src/api/responses_stream.cpp), so a marker
// the stream suppresses cannot go unnamed here.
namespace {

struct MarkerTable {
    std::map<std::string, std::vector<int>> ids;
    std::vector<std::string>                asked;   // every tag the lookup saw, in order

    MarkerIds lookup() {
        return [this](std::string_view tag) {
            asked.emplace_back(tag);
            const auto it = ids.find(std::string(tag));
            return it == ids.end() ? std::vector<int>() : it->second;
        };
    }
};

// A vocabulary that spells every Harmony marker as a control token, the way a
// Harmony artifact does (the channel and message ids are what the stream reads).
MarkerTable harmony_vocabulary() {
    MarkerTable t;
    t.ids[std::string(markers::kHarmonyStart)]     = {11};
    t.ids[std::string(markers::kHarmonyChannel)]   = {12};
    t.ids[std::string(markers::kHarmonyMessage)]   = {13};
    t.ids[std::string(markers::kHarmonyConstrain)] = {14};
    t.ids[std::string(markers::kHarmonyEnd)]       = {15};
    return t;
}

}  // namespace

TEST(renderer_material_harmony_carries_frame_and_its_call_form) {
    MarkerTable       vocab = harmony_vocabulary();
    const CallMaterial calls =
        build_call_material(ChatDialect(ChatDialect::Harmony), tool_call_tags(), vocab.lookup());

    CHECK_EQ(calls.tool_calls, std::string("harmony/1"));
    CHECK(calls.special_tokens.contains("frame"));
    if (!calls.special_tokens.contains("frame")) return;
    const json& frame = calls.special_tokens["frame"];

    // Every key the material contract requires, and the recipient prefix a call's
    // header is read through (" to=functions.NAME").
    for (const char* key : {"open_ids", "channel_ids", "message_ids", "constrain_ids", "end_ids"})
        CHECK(frame.contains(key));
    CHECK_EQ(frame.value("functions_text", std::string()), std::string(" to=functions."));

    // Each list is the answer the vocabulary gave for that marker - no id the
    // lookup did not return, no list shortened.
    CHECK_EQ(frame.value("open_ids", std::vector<int>()), std::vector<int>({11}));
    CHECK_EQ(frame.value("channel_ids", std::vector<int>()), std::vector<int>({12}));
    CHECK_EQ(frame.value("message_ids", std::vector<int>()), std::vector<int>({13}));
    CHECK_EQ(frame.value("constrain_ids", std::vector<int>()), std::vector<int>({14}));
    CHECK_EQ(frame.value("end_ids", std::vector<int>()), std::vector<int>({15}));

    // The lookups are the stream's, in the contract's order: the header marker,
    // the channel, the content opener, the optional reply-type marker, the
    // closer, and the call marker the closer set is completed with.
    CHECK_EQ(vocab.asked,
             std::vector<std::string>({std::string(markers::kHarmonyStart),
                                       std::string(markers::kHarmonyChannel),
                                       std::string(markers::kHarmonyMessage),
                                       std::string(markers::kHarmonyConstrain),
                                       std::string(markers::kHarmonyEnd),
                                       std::string(markers::kHarmonyCall)}));

    // The tag row stays, with the frame's block ids and no text the renderer
    // would have to read: the name comes from the recipient, not from the tags.
    CHECK(calls.special_tokens.contains("tool_call"));
    if (!calls.special_tokens.contains("tool_call")) return;
    const json& row = calls.special_tokens["tool_call"];
    CHECK_EQ(row.value("open_ids", std::vector<int>()), frame.value("open_ids", std::vector<int>()));
    CHECK_EQ(row.value("close_ids", std::vector<int>()), frame.value("end_ids", std::vector<int>()));
    for (const char* key : {"open_text", "close_text", "fn_open", "fn_close", "param_open", "param_end"})
        CHECK_EQ(row.value(key, std::string("unset")), std::string());
}

TEST(renderer_material_frame_ids_are_the_ones_the_vocabulary_answers) {
    // A vocabulary that carries two channel markers (an artifact that spells its
    // analysis and final openers as separate tokens) and no reply-type marker:
    // every id reaches the frame, and the empty set stays legal for the one
    // marker the contract lets be empty.
    MarkerTable vocab;
    vocab.ids[std::string(markers::kHarmonyStart)]   = {101};
    vocab.ids[std::string(markers::kHarmonyChannel)] = {102, 202};
    vocab.ids[std::string(markers::kHarmonyMessage)] = {103};
    vocab.ids[std::string(markers::kHarmonyEnd)]     = {104};

    const CallMaterial calls =
        build_call_material(ChatDialect(ChatDialect::Harmony), tool_call_tags(), vocab.lookup());
    CHECK(calls.special_tokens.contains("frame"));
    if (!calls.special_tokens.contains("frame")) return;
    const json& frame = calls.special_tokens["frame"];
    CHECK_EQ(frame.value("channel_ids", std::vector<int>()), std::vector<int>({102, 202}));
    CHECK(frame.value("constrain_ids", std::vector<int>()).empty());
    CHECK_EQ(frame.value("open_ids", std::vector<int>()), std::vector<int>({101}));
    CHECK_EQ(frame.value("message_ids", std::vector<int>()), std::vector<int>({103}));
    CHECK_EQ(frame.value("end_ids", std::vector<int>()), std::vector<int>({104}));

    // And the material the backend assembles from these rows is one a renderer
    // can key on: ids are ints >= 0 and at least one set is filled.
    RendererMaterialParts parts;
    parts.model          = {{"served_id", "one"}, {"canonical_id", "one.gguf"},
                            {"quant", "none"}, {"arch", "gptoss"}};
    parts.decode         = {{"pieces_b64", json::array()}, {"eos", 0}, {"eog_ids", json::array({0})}};
    parts.encode         = {{"tokens", json::array()}, {"merges", json::array()},
                            {"token_types", json::array()}, {"model", "bpe"}, {"pre", ""},
                            {"add_bos", false}, {"special_text", json::object()}};
    parts.chat_template  = {{"text", "tmpl"}, {"source", "gguf"}};
    parts.special_tokens = calls.special_tokens;
    parts.parser         = {{"reasoning", "tags/1"}, {"tool_calls", calls.tool_calls}};
    const json material = assemble_renderer_material(parts);
    CHECK(!material.is_null());
    if (material.is_null()) return;
    CHECK_EQ(material["parser"].value("tool_calls", std::string()), std::string("harmony/1"));
    CHECK(material["special_tokens"].contains("frame"));
}

TEST(renderer_material_harmony_frame_ends_on_the_call_closer) {
    // The artifact's call block ends on the call marker, not on the block
    // closer: the vocabulary carries it as a control token of its own and the
    // block closer never appears between the arguments and it. A renderer reads
    // the frame's end ids to know where a block stops, so the call marker is
    // one of them.
    MarkerTable vocab = harmony_vocabulary();
    vocab.ids[std::string(markers::kHarmonyCall)] = {16};
    const CallMaterial calls =
        build_call_material(ChatDialect(ChatDialect::Harmony), tool_call_tags(), vocab.lookup());
    CHECK(calls.special_tokens.contains("frame"));
    if (!calls.special_tokens.contains("frame")) return;
    const json& frame = calls.special_tokens["frame"];
    CHECK_EQ(frame.value("end_ids", std::vector<int>()), std::vector<int>({15, 16}));
    CHECK(calls.special_tokens.contains("tool_call"));
    if (!calls.special_tokens.contains("tool_call")) return;
    CHECK_EQ(calls.special_tokens["tool_call"].value("close_ids", std::vector<int>()),
             std::vector<int>({15, 16}));
}

namespace {

// The vocabulary the cross-repo fixture is cut from, in id order: the five
// frame markers as control tokens (the ids `harmony_vocabulary` answers) and the
// ordinary text a turn carries. A production material writes decode_one(id) for
// the whole vocabulary; device-free there is no artifact, so this spells exactly
// the pieces a turn needs and nothing else.
const std::vector<std::string>& harmony_piece_texts() {
    static const std::vector<std::string> texts = {
        "",                                          // 0: eos, a zero-byte piece
        "Hello",                                     // 1
        " ",                                          // 2: the space a header writes
        "The",                                       // 3
        " answer",                                   // 4
        " is",                                       // 5
        " 42.",                                      // 6
        "Thinking",                                  // 7
        " about",                                    // 8
        " it",                                       // 9
        ".",                                         // 10
        std::string(markers::kHarmonyStart),         // 11
        std::string(markers::kHarmonyChannel),       // 12
        std::string(markers::kHarmonyMessage),       // 13
        std::string(markers::kHarmonyConstrain),     // 14
        std::string(markers::kHarmonyEnd),           // 15
        "assistant",                                 // 16: the role header's name
        std::string(markers::kHarmonyChannelAnalysis),  // 17
        std::string(markers::kHarmonyChannelFinal),     // 18
        std::string(markers::kHarmonyChannelCommentary),// 19
        std::string(markers::kHarmonyFunctions),     // 20: the recipient prefix, no space
        "get_weather",                               // 21: a recipient as the header spells it
        "{\"city\":\"Berlin\"}",               // 22: a grammar-constrained body
        "answer",                                    // 23
        "not json at all",                           // 24: a body the parser must refuse
        "json",                                      // 25: a reply type after the constrain marker
        "{\"city\":",                          // 26: a body cut off mid-object
        "write_file",                                // 27: a second recipient
        "{\"path\":\"notes.md\"}",             // 28
        "a second call",                             // 29
        // A body that carries a `name` of its own: the header recipient still
        // names the call, so a renderer reading the body would be wrong here.
        "{\"name\":\"from_body\",\"city\":\"Berlin\"}",  // 30
    };
    return texts;
}

// The ids `harmony_piece_texts` spells the frame markers at; the lookup above
// answers the markers with them, so the frame and the pieces cannot disagree.
constexpr int kFixtureStart     = 11;
constexpr int kFixtureChannel   = 12;
constexpr int kFixtureMessage   = 13;
constexpr int kFixtureConstrain = 14;
constexpr int kFixtureEnd       = 15;

// Base64 of a piece's bytes, because the encoder the backend uses lives behind
// the llama build. Standard alphabet, padded, no line breaks.
std::string fixture_b64(std::string_view bytes) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const unsigned v = (static_cast<unsigned>(static_cast<unsigned char>(bytes[i])) << 16) |
                           (static_cast<unsigned>(static_cast<unsigned char>(bytes[i + 1])) << 8) |
                           static_cast<unsigned>(static_cast<unsigned char>(bytes[i + 2]));
        out += tbl[(v >> 18) & 63]; out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];  out += tbl[v & 63];
    }
    if (bytes.size() - i == 1) {
        const unsigned v = static_cast<unsigned>(static_cast<unsigned char>(bytes[i])) << 16;
        out += tbl[(v >> 18) & 63]; out += tbl[(v >> 12) & 63]; out += "==";
    } else if (bytes.size() - i == 2) {
        const unsigned v = (static_cast<unsigned>(static_cast<unsigned char>(bytes[i])) << 16) |
                           (static_cast<unsigned>(static_cast<unsigned char>(bytes[i + 1])) << 8);
        out += tbl[(v >> 18) & 63]; out += tbl[(v >> 12) & 63]; out += tbl[(v >> 6) & 63]; out += '=';
    }
    return out;
}

}  // namespace

// The engine's own Harmony material, as the text a renderer is served. The
// builder and the assembler are the production ones; only the vocabulary and
// the template are this file's fixture, because device-free there is no GGUF to
// read them from. The dump is opt-in through an environment variable so a
// normal run changes nothing; the checks below are the verdict either way.
TEST(renderer_material_harmony_dump_for_the_renderer) {
    MarkerTable vocab;
    vocab.ids[std::string(markers::kHarmonyStart)]     = {kFixtureStart};
    vocab.ids[std::string(markers::kHarmonyChannel)]   = {kFixtureChannel};
    vocab.ids[std::string(markers::kHarmonyMessage)]   = {kFixtureMessage};
    vocab.ids[std::string(markers::kHarmonyConstrain)] = {kFixtureConstrain};
    vocab.ids[std::string(markers::kHarmonyEnd)]       = {kFixtureEnd};

    const CallMaterial calls =
        build_call_material(ChatDialect(ChatDialect::Harmony), tool_call_tags(), vocab.lookup());
    CHECK(calls.special_tokens.contains("frame"));
    CHECK_EQ(calls.tool_calls, std::string("harmony/1"));

    // Assembled the way the backend assembles it: the think geometry from the
    // artifact's tag families, the call rows from the builder on top, and the
    // parser naming the form the rows describe.
    const std::vector<std::string>& texts = harmony_piece_texts();
    json pieces = json::array();
    json special_text = json::object();
    for (size_t id = 0; id < texts.size(); ++id) {
        pieces.push_back(fixture_b64(texts[id]));
        if (!texts[id].empty()) special_text[std::to_string(id)] = texts[id];
    }

    RendererMaterialParts parts;
    parts.model = {{"served_id", "harmony-fixture"}, {"canonical_id", "harmony-fixture.gguf"},
                   {"quant", "none"}, {"arch", "gptoss"}};
    parts.decode = {{"pieces_b64", std::move(pieces)},
                    {"eos", 0},
                    {"eog_ids", json::array({kFixtureEnd})}};
    parts.encode = {{"tokens", json::array()}, {"merges", json::array()},
                    {"token_types", json::array()}, {"model", "bpe"},
                    {"pre", "harmony-fixture"}, {"add_bos", false},
                    {"special_text", std::move(special_text)}};
    parts.chat_template = {{"text",
                            std::string(markers::kHarmonyStart) + "assistant" +
                            std::string(markers::kHarmonyChannel) +
                            std::string(markers::kHarmonyChannelFinal) +
                            std::string(markers::kHarmonyMessage)},
                           {"source", "gguf"}};
    parts.special_tokens = {{"think", json::array()}, {"think_extended", json::array()}};
    parts.special_tokens.update(calls.special_tokens);
    parts.parser = {{"reasoning", "ids/1"}, {"tag_set", "harmony"},
                    {"tool_calls", calls.tool_calls}};

    const json material = assemble_renderer_material(parts);
    CHECK(!material.is_null());
    if (material.is_null()) return;

    // What a renderer reads out of the dump: the form, the prefix, and frame ids
    // that the piece table really spells, so a stream built from them
    // detokenises instead of failing on an id out of range.
    CHECK_EQ(material.value("schema", std::string()), std::string("feyntalk-render/1"));
    CHECK(!material.value("hash", std::string()).empty());
    CHECK_EQ(material["parser"].value("tool_calls", std::string()), std::string("harmony/1"));
    const json& frame = material["special_tokens"]["frame"];
    CHECK_EQ(frame.value("functions_text", std::string()), std::string(" to=functions."));
    for (const char* key : {"open_ids", "channel_ids", "message_ids", "constrain_ids", "end_ids"}) {
        CHECK(frame.contains(key));
        for (const int id : frame[key]) {
            CHECK(id >= 0);
            CHECK(static_cast<size_t>(id) < texts.size());
            CHECK(!texts[static_cast<size_t>(id)].empty());
        }
    }
    CHECK_EQ(material["special_tokens"]["tool_call"].value("open_text", std::string()), std::string());

    const char* out = std::getenv("ARCINT_HARMONY_MATERIAL_OUT");
    if (out == nullptr || *out == '\0') return;   // no dump asked for: the checks above are the point
    std::ofstream f(out);
    CHECK(f.is_open());
    if (f.is_open()) {
        f << material.dump(2) << "\n";
        f.close();
        CHECK(!f.fail());
    }
}

TEST(renderer_material_other_dialects_keep_the_qwen_call_form) {
    // The tag rows and "qwen3-coder/1" for every dialect whose calls the tags
    // name: no frame, and none of Harmony's markers is even asked for.
    for (const ChatDialect dialect : {ChatDialect(ChatDialect::Qwen), ChatDialect(ChatDialect::Extended)}) {
        MarkerTable vocab = harmony_vocabulary();
        const CallMaterial calls = build_call_material(dialect, tool_call_tags(), vocab.lookup());
        CHECK_EQ(calls.tool_calls, std::string("qwen3-coder/1"));
        CHECK(!calls.special_tokens.contains("frame"));
        CHECK(calls.special_tokens.contains("tool_call"));
        if (!calls.special_tokens.contains("tool_call")) continue;
        const json& row = calls.special_tokens["tool_call"];
        CHECK_EQ(row.value("open_text", std::string()), std::string(tool_call_tags().open));
        CHECK_EQ(row.value("close_text", std::string()), std::string(tool_call_tags().close));
        CHECK_EQ(row.value("fn_open", std::string()), std::string(tool_call_tags().fn_open));
        CHECK_EQ(row.value("param_open", std::string()), std::string(tool_call_tags().param_open));
        // The ids are the tag's, from the same lookup: a vocabulary that answers
        // them gives them back unchanged.
        CHECK(row.value("open_ids", std::vector<int>()).empty());
        for (const std::string& asked : vocab.asked)
            CHECK(asked == std::string(tool_call_tags().open) || asked == std::string(tool_call_tags().close));
    }
}

TEST(renderer_material_harmony_without_marker_tokens_has_no_frame) {
    // "present only for a dialect whose tokens frame blocks": a template
    // identified as Harmony whose vocabulary answers none of the markers spells
    // them as text, so there is no frame to build and the rows stay the old ones.
    MarkerTable vocab;   // asks and answers nothing
    const CallMaterial calls =
        build_call_material(ChatDialect(ChatDialect::Harmony), tool_call_tags(), vocab.lookup());
    CHECK(!calls.special_tokens.contains("frame"));
    CHECK_EQ(calls.tool_calls, std::string("qwen3-coder/1"));
}

// ------------------------------------- feyntalk W6b (token and span events)
//
// docs/campaigns/feyntalk.md "Token mode, revised": D2 (one `arcint:token` per
// accepted token, before its text shadow, field decided by the token) and D3
// (span events without item ids). The red run was against W6a: token mode
// served the turn and emitted no token or span event, so every case below
// failed; the implementation adds the events, the streamer's `field_for` and
// the spans.

namespace {

// The token-mode turn on the real stub backend: the stub's tokenizer makes
// decode_one(id) the piece the shadow carries, so the shadow can be compared
// with the tokens themselves. Two prepares give the prompt hash the gateway
// would have.
std::vector<std::string> stub_token_stream(Fixture& fx) {
    ResponseRequest off;
    parse_ok(base(), off);
    PreparedResponse po;
    if (api::prepare_response(fx.ctx, std::move(off), po).has_value()) return {};
    const std::string prompt_hash = "sha256:" + api::sha256_hex(po.chat.input.prompt);
    ResponseRequest r;
    parse_ok(token_body(kHashA, prompt_hash), r);
    PreparedResponse p;
    if (api::prepare_response(fx.ctx, std::move(r), p).has_value()) return {};
    std::vector<std::string> raw;
    api::stream_response(fx.ctx, p, 0, [&](std::string_view frame) {
        raw.emplace_back(frame);
        return true;
    });
    return raw;
}

const json* find_event(const Sse& s, const std::string& type, size_t from = 0) {
    for (size_t i = from; i < s.events.size(); ++i)
        if (s.events[i].first == type) return &s.events[i].second;
    return nullptr;
}

std::vector<const json*> all_events(const Sse& s, const std::string& type) {
    std::vector<const json*> out;
    for (const auto& [name, body] : s.events)
        if (name == type) out.push_back(&body);
    return out;
}

}  // namespace

TEST(responses_token_events_one_per_token_before_the_shadow) {
    StreamFixture fx;
    fx.req.token_mode = true;   // stream_response is called directly: no prepare
    fx.prep.req       = fx.req;
    fx.backend.pieces = {{"Hello", 1}, {" world", 2}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    const auto toks = all_events(s, "arcint:token");
    CHECK_EQ(toks.size(), size_t(2));
    if (toks.size() != 2) return;
    CHECK_EQ((*toks[0])["token_index"].get<int>(), 0);
    CHECK_EQ((*toks[1])["token_index"].get<int>(), 1);
    CHECK_EQ((*toks[0])["token_id"].get<int>(), 1);
    CHECK_EQ((*toks[1])["token_id"].get<int>(), 2);
    CHECK_EQ((*toks[0])["field"].get<std::string>(), std::string("text"));
    CHECK_EQ((*toks[0])["v"].get<int>(), 1);
    CHECK_EQ((*toks[0])["response_id"].get<std::string>(), std::string("resp-test"));
    // Before its text shadow: the token event precedes the first delta.
    int first_tok = -1, first_delta = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        if (s.events[i].first == "arcint:token" && first_tok < 0) first_tok = static_cast<int>(i);
        if (s.events[i].first == "response.output_text.delta" && first_delta < 0)
            first_delta = static_cast<int>(i);
    }
    CHECK(first_tok >= 0 && first_delta >= 0 && first_tok < first_delta);
}

TEST(responses_token_event_field_is_reasoning_for_the_closer) {
    StreamFixture fx(/*think_open=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.backend.pieces = {{"So", 1}, {" far", 2}, {think_close_tag(), 3}, {"OK", 4}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    const auto toks = all_events(s, "arcint:token");
    CHECK_EQ(toks.size(), size_t(4));
    if (toks.size() != 4) return;
    const std::vector<std::string> want = {"reasoning", "reasoning", "reasoning", "text"};
    for (size_t i = 0; i < want.size(); ++i)
        CHECK_EQ((*toks[i])["field"].get<std::string>(), want[i]);
    // The closer token is the one that closes the block, at index 2.
    CHECK_EQ((*toks[2])["token_index"].get<int>(), 2);
}

TEST(responses_thinking_span_start_at_zero_and_end_on_the_closer) {
    StreamFixture fx(/*think_open=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.backend.pieces = {{"So", 1}, {" far", 2}, {think_close_tag(), 3}, {"OK", 4}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    const auto spans = all_events(s, "arcint:span");
    int start = -1, end = -1;
    for (size_t i = 0; i < spans.size(); ++i) {
        const json& b = *spans[i];
        CHECK_EQ(b["span"].get<std::string>(), std::string("thinking"));
        CHECK(!b.contains("item_id"));       // D3: no item ids on spans
        CHECK(!b.contains("output_index"));
        if (b["phase"].get<std::string>() == "start" && start < 0) start = static_cast<int>(i);
        if (b["phase"].get<std::string>() == "end" && end < 0) end = static_cast<int>(i);
    }
    CHECK(start >= 0 && end >= 0 && start < end);
    if (start < 0 || end < 0) return;
    CHECK_EQ((*spans[static_cast<size_t>(start)])["token_index"].get<int>(), 0);
    CHECK_EQ((*spans[static_cast<size_t>(end)])["token_index"].get<int>(), 2);
    CHECK_EQ((*spans[static_cast<size_t>(start)])["detail"]["preopened"].get<bool>(), true);
    CHECK_EQ((*spans[static_cast<size_t>(end)])["detail"]["closed"].get<bool>(), true);
}

TEST(responses_tool_call_span_brackets_the_text_form_call) {
    StreamFixture fx(false, false, /*tools=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    const std::string call = "<" "tool" "_call" ">\n{\"name\": \"read_file\", \"arguments\": {}}\n"
                             "</" "tool" "_call>";
    // The opener is split across pieces; the span starts at the piece that
    // completes it.
    fx.backend.pieces = {{"Sure", 1}, {"\n", 2}, {"<tool", 3}, {"_call", 4}, {">", 5},
                         {"\n{\"name\": \"read_file\", \"arguments\": {}}\n</tool", 6},
                         {"_call>", 7}};
    (void)call;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    const auto spans = all_events(s, "arcint:span");
    int start = -1, end = -1;
    for (size_t i = 0; i < spans.size(); ++i) {
        const json& b = *spans[i];
        CHECK_EQ(b["span"].get<std::string>(), std::string("tool_call"));
        CHECK(!b.contains("item_id"));
        if (b["phase"].get<std::string>() == "start" && start < 0) start = static_cast<int>(i);
        if (b["phase"].get<std::string>() == "end" && end < 0) end = static_cast<int>(i);
    }
    CHECK(start >= 0 && end >= 0 && start < end);
    if (start < 0 || end < 0) return;
    CHECK_EQ((*spans[static_cast<size_t>(start)])["token_index"].get<int>(), 4);
    CHECK_EQ((*spans[static_cast<size_t>(end)])["token_index"].get<int>(), 6);
    CHECK_EQ((*spans[static_cast<size_t>(start)])["detail"]["call_index"].get<int>(), 0);
}

// Harmony's call block in token mode. The recipient prefix arrives split across
// pieces, and the block's closer is an end-of-generation token: the backend
// stops on it and never hands the stream a piece for it (the llama backend
// breaks before an EOG token is emitted). The span therefore has to open at the
// piece the recipient prefix begins in and to close on the closer's own token
// event, so a client reads the whole call block and a completed call.
TEST(responses_harmony_token_mode_span_brackets_the_whole_call_block) {
    StreamFixture fx(false, false, /*tools=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.prep.chat.dialect = ChatDialect(ChatDialect::Harmony);
    fx.prep.chat.schemas = tool_schemas({{"get_weather", "", json::object()}});
    fx.backend.special = {
        {std::string(markers::kHarmonyStart), {11}},
        {std::string(markers::kHarmonyChannel), {12}},
        {std::string(markers::kHarmonyMessage), {13}},
        {std::string(markers::kHarmonyConstrain), {14}},
        {std::string(markers::kHarmonyEnd), {15}},
        {std::string(markers::kHarmonyCall), {16}},
    };
    const std::string functions(markers::kHarmonyFunctions);
    fx.backend.pieces = {
        {std::string(markers::kHarmonyStart), 11},      // 0
        {"assistant", 21},                              // 1
        {std::string(markers::kHarmonyChannel), 12},    // 2
        {"commentary", 22},                             // 3
        {" to", 23},                                    // 4: the recipient prefix begins
        {functions.substr(2, 5), 24},                   // 5
        {functions.substr(7), 25},                      // 6
        {"get_weather", 26},                            // 7
        {std::string(markers::kHarmonyConstrain), 14},  // 8
        {"json", 27},                                   // 9
        {std::string(markers::kHarmonyMessage), 13},    // 10
        {"{\"city\":\"Berlin\"}", 28},                  // 11
    };
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    const auto toks = all_events(s, "arcint:token");
    // the twelve generated tokens and the closer's own event
    CHECK_EQ(toks.size(), size_t(13));
    if (toks.size() != 13) return;
    for (size_t i = 0; i < toks.size(); ++i)
        CHECK_EQ((*toks[i])["token_index"].get<int>(), static_cast<int>(i));
    CHECK_EQ((*toks[12])["token_id"].get<int>(), 16);
    CHECK_EQ((*toks[12])["field"].get<std::string>(), std::string("text"));

    const auto spans = all_events(s, "arcint:span");
    int start = -1, end = -1;
    for (size_t i = 0; i < spans.size(); ++i) {
        const json& b = *spans[i];
        CHECK_EQ(b["span"].get<std::string>(), std::string("tool_call"));
        if (b["phase"].get<std::string>() == "start" && start < 0) start = static_cast<int>(i);
        if (b["phase"].get<std::string>() == "end" && end < 0) end = static_cast<int>(i);
    }
    CHECK(start >= 0 && end >= 0);
    if (start < 0 || end < 0) return;
    const json& sb = *spans[static_cast<size_t>(start)];
    const json& eb = *spans[static_cast<size_t>(end)];
    // the span opens where the recipient prefix begins, not where it completes
    CHECK_EQ(sb["token_index"].get<int>(), 4);
    CHECK_EQ(eb["token_index"].get<int>(), 12);
    CHECK_EQ(sb["detail"]["call_index"].get<int>(), 0);
    CHECK_EQ(eb["detail"]["call_index"].get<int>(), 0);
    CHECK(!eb["detail"].contains("truncated"));
    // the bracket carries the header text with its recipient prefix
    std::string header;
    for (size_t i = 4; i <= 7; ++i) header += fx.backend.pieces[i].first;
    CHECK_EQ(header, " " + functions + "get_weather");

    // the turn's own parse already reads the call as whole: the span must not
    // contradict it
    const json* completed = find_event(s, "response.completed");
    CHECK(completed != nullptr);
    if (completed == nullptr) return;
    const json& out = (*completed)["response"]["output"];
    bool call_item = false;
    for (const json& item : out)
        if (item.value("type", std::string()) == "function_call") {
            call_item = true;
            CHECK_EQ(item.value("status", std::string()), std::string("completed"));
            CHECK_EQ(item.value("name", std::string()), std::string("get_weather"));
        }
    CHECK(call_item);
}

TEST(responses_harmony_token_mode_cut_call_gets_no_closer_token) {
    // The closer is announced only for a block the turn's own parse read as a
    // whole call. A block the generation limit cut keeps what it had: the
    // tokens the backend produced, and a span that ends truncated.
    StreamFixture fx(false, false, /*tools=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.prep.chat.dialect = ChatDialect(ChatDialect::Harmony);
    fx.prep.chat.schemas = tool_schemas({{"get_weather", "", json::object()}});
    fx.backend.special = {
        {std::string(markers::kHarmonyStart), {11}},
        {std::string(markers::kHarmonyChannel), {12}},
        {std::string(markers::kHarmonyMessage), {13}},
        {std::string(markers::kHarmonyConstrain), {14}},
        {std::string(markers::kHarmonyEnd), {15}},
        {std::string(markers::kHarmonyCall), {16}},
    };
    fx.backend.reason = FinishReason::Length;
    const std::string functions(markers::kHarmonyFunctions);
    fx.backend.pieces = {
        {std::string(markers::kHarmonyStart), 11},
        {"assistant", 21},
        {std::string(markers::kHarmonyChannel), 12},
        {"commentary", 22},
        {" to", 23},
        {functions.substr(2, 5), 24},
        {functions.substr(7), 25},
        {"get_weather", 26},
        {std::string(markers::kHarmonyConstrain), 14},
        {"json", 27},
        {std::string(markers::kHarmonyMessage), 13},
        {"{\"city\":\"Berl", 28},
    };
    const Sse s = parse_sse(fx.run());
    const auto toks = all_events(s, "arcint:token");
    CHECK_EQ(toks.size(), size_t(12));
    for (const json* t : toks) CHECK((*t)["token_id"].get<int>() != 16);

    const auto spans = all_events(s, "arcint:span");
    int start = -1, end = -1;
    for (size_t i = 0; i < spans.size(); ++i) {
        if ((*spans[i])["phase"].get<std::string>() == "start" && start < 0) start = static_cast<int>(i);
        if ((*spans[i])["phase"].get<std::string>() == "end" && end < 0) end = static_cast<int>(i);
    }
    CHECK(start >= 0 && end >= 0);
    if (start < 0 || end < 0) return;
    CHECK_EQ((*spans[static_cast<size_t>(start)])["token_index"].get<int>(), 4);
    CHECK((*spans[static_cast<size_t>(end)])["detail"].value("truncated", false));
}

TEST(responses_harmony_token_mode_functions_channel_opens_the_span) {
    // The channel word alone still opens the span, as it always did: the frame
    // names the call channel. The turn's parse reads no recipient in it, so no
    // closer is announced and the span ends truncated.
    StreamFixture fx(false, false, /*tools=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.prep.chat.dialect = ChatDialect(ChatDialect::Harmony);
    fx.prep.chat.schemas = tool_schemas({{"get_weather", "", json::object()}});
    fx.backend.special = {
        {std::string(markers::kHarmonyStart), {11}},
        {std::string(markers::kHarmonyChannel), {12}},
        {std::string(markers::kHarmonyMessage), {13}},
        {std::string(markers::kHarmonyConstrain), {14}},
        {std::string(markers::kHarmonyEnd), {15}},
        {std::string(markers::kHarmonyCall), {16}},
    };
    fx.backend.pieces = {
        {std::string(markers::kHarmonyStart), 11},
        {"assistant", 21},
        {std::string(markers::kHarmonyChannel), 12},
        {"functions", 22},
        {std::string(markers::kHarmonyConstrain), 14},
        {"json", 27},
        {std::string(markers::kHarmonyMessage), 13},
        {"{\"city\":\"Berlin\"}", 28},
    };
    const Sse s = parse_sse(fx.run());
    const auto toks = all_events(s, "arcint:token");
    CHECK_EQ(toks.size(), size_t(8));
    for (const json* t : toks) CHECK((*t)["token_id"].get<int>() != 16);

    const auto spans = all_events(s, "arcint:span");
    int start = -1, end = -1;
    for (size_t i = 0; i < spans.size(); ++i) {
        if ((*spans[i])["phase"].get<std::string>() == "start" && start < 0) start = static_cast<int>(i);
        if ((*spans[i])["phase"].get<std::string>() == "end" && end < 0) end = static_cast<int>(i);
    }
    CHECK(start >= 0 && end >= 0);
    if (start < 0 || end < 0) return;
    CHECK_EQ((*spans[static_cast<size_t>(start)])["token_index"].get<int>(), 3);
    CHECK((*spans[static_cast<size_t>(end)])["detail"].value("truncated", false));
}

TEST(responses_token_mode_off_emits_no_token_or_span_events) {
    StreamFixture fx;
    fx.backend.pieces = {{"Hello", 1}, {" world", 2}};
    const Sse s = parse_sse(fx.run());
    CHECK(all_events(s, "arcint:token").empty());
    CHECK(all_events(s, "arcint:span").empty());
}

TEST(responses_token_events_contiguous_and_the_shadow_is_decode_of_tokens) {
    // The real stub: its pieces (the four-byte code point split in half by
    // emit_split) and ids are one token each, so the shadow is exactly the
    // concatenation of decode_one(id for every token event).
    Fixture fx(4096, synthetic_material(kHashA));
    const Sse s = parse_sse(stub_token_stream(fx));
    check_framing(s);
    const auto toks = all_events(s, "arcint:token");
    CHECK(!toks.empty());
    if (toks.empty()) return;
    for (size_t i = 0; i < toks.size(); ++i) {
        CHECK_EQ((*toks[i])["token_index"].get<int>(), static_cast<int>(i));
        CHECK((*toks[i])["token_id"].get<int>() >= 0);
    }
    // One event per accepted token: the usage block counts the same number.
    const json* terminal = find_event(s, "response.completed");
    CHECK(terminal != nullptr);
    if (terminal != nullptr) {
        const int out = (*terminal)["response"]["usage"]["output_tokens"].get<int>();
        CHECK_EQ(static_cast<int>(toks.size()), out);
    }
    std::string shadow;
    for (const auto& [name, body] : s.events)
        if (name == "response.output_text.delta")
            shadow += body["delta"].get<std::string>();
    std::string decoded;
    for (const json* t : toks) decoded += fx.backend->tokenizer().decode_one((*t)["token_id"].get<int>());
    CHECK_EQ(shadow, decoded);
}

// feyntalk W6b, the stream side of the sampler vector: the writer drains the
// turn's events at the emit that follows, before that token's own event, and
// carries the sampler's detail verbatim. The loop and context events are
// informational; no item ids.
TEST(responses_sampler_spans_are_drained_before_the_token_event) {
    StreamFixture fx;
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.prep.chat.input.sampler.span_events =
        std::make_shared<std::vector<SamplerSpanEvent>>();
    SamplerSpanEvent loop;
    loop.span = "loop_guard"; loop.rung = "door"; loop.match = "near";
    loop.token_index = 0;
    SamplerSpanEvent ctx;
    ctx.span = "context_guard"; ctx.forced = true; ctx.budget = 0; ctx.token_index = 1;
    fx.prep.chat.input.sampler.span_events->push_back(loop);
    fx.prep.chat.input.sampler.span_events->push_back(ctx);
    fx.backend.pieces = {{"A", 1}, {"B", 2}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    int loop_at = -1, ctx_at = -1, tok0 = -1, tok1 = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        const json& b = s.events[i].second;
        if (s.events[i].first == "arcint:span") {
            if (b["span"] == "loop_guard" && loop_at < 0) loop_at = static_cast<int>(i);
            if (b["span"] == "context_guard" && ctx_at < 0) ctx_at = static_cast<int>(i);
            CHECK(!b.contains("item_id"));
        }
        if (s.events[i].first == "arcint:token") {
            if (b["token_index"] == 0 && tok0 < 0) tok0 = static_cast<int>(i);
            if (b["token_index"] == 1 && tok1 < 0) tok1 = static_cast<int>(i);
        }
    }
    CHECK(loop_at >= 0 && ctx_at >= 0 && tok0 >= 0 && tok1 >= 0);
    if (loop_at < 0 || ctx_at < 0 || tok0 < 0 || tok1 < 0) return;
    CHECK(loop_at < tok0);
    CHECK(ctx_at < tok1);
    CHECK(loop_at < ctx_at);
    const json& l = s.events[static_cast<size_t>(loop_at)].second;
    CHECK_EQ(l["detail"]["rung"].get<std::string>(), std::string("door"));
    CHECK_EQ(l["detail"]["match"].get<std::string>(), std::string("near"));
    const json& c = s.events[static_cast<size_t>(ctx_at)].second;
    CHECK_EQ(c["detail"]["forced"].get<bool>(), true);
    CHECK_EQ(c["detail"]["budget"].get<int>(), 0);
    CHECK(fx.prep.chat.input.sampler.span_events->empty());   // drained
}

// ---------------------------------- W6a review round (2026-10-31, findings)
//
// 1 HIGH: `/props` must say "ready" only where a token-mode request really
// emits `arcint:token`/`arcint:span`. The equivalence is pinned, not assumed.
// 2 MEDIUM: a material the canonical hash cannot encode (raw-byte vocabularies
// give non-UTF-8 token text) must leave the unit servable: no throw, empty
// material, token mode off.
// 3 MEDIUM: `/props` must not build the material.
// 5 LOW: the 404 speaks the Responses envelope's `not_found`.

namespace {

RendererMaterialParts minimal_parts() {
    RendererMaterialParts parts;
    parts.model          = {{"served_id", "one"}, {"canonical_id", "one.gguf"},
                            {"quant", "Q4_K - Medium"}, {"arch", "qwen35"}};
    parts.decode         = {{"pieces_b64", json::array({"QQ=="})}, {"eos", 0},
                            {"eog_ids", json::array({0})}};
    parts.encode         = {{"tokens", json::array()}, {"merges", json::array()},
                            {"token_types", json::array()}, {"model", "bpe"},
                            {"pre", "qwen2"}, {"add_bos", false},
                            {"special_text", json::object()}};
    parts.chat_template  = {{"text", "tmpl"}, {"source", "gguf"}};
    parts.special_tokens = {{"think", json::array()}, {"tool_call", json::object()}};
    parts.parser         = {{"reasoning", "tags/1"}, {"tool_calls", "qwen3-coder/1"}};
    return parts;
}

// W6a review finding 3's seam: a backend that counts material builds. `props`
// must not touch the counter; the material endpoint builds once and serves the
// cached body.
class CountingMaterialBackend final : public Backend {
public:
    ModelStatus       st;
    nlohmann::json    material = synthetic_material(kHashA);
    mutable int       builds   = 0;
    mutable int       hash_calls = 0;   // the build-capable hash accessor
    mutable int       cache_reads = 0;  // the no-build, try_lock accessor
    mutable int       serializations = 0;
    mutable bool      serialized = false;
    mutable std::string serialized_body;

    const ModelStatus& status() const override { return st; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest&) const override { return {}; }
    bool renderer_capable() const override { return true; }
    std::string renderer_hash() const override {
        ++builds;
        ++hash_calls;
        return material["hash"].get<std::string>();
    }
    std::string renderer_hash_cached() const override {
        ++cache_reads;
        return builds > 0 ? material["hash"].get<std::string>() : std::string();
    }
    const std::string& renderer_material_json() const override {
        if (!serialized) {
            (void)renderer_hash();   // the one build
            serialized_body = material.dump();
            serialized      = true;
            ++serializations;
        }
        return serialized_body;
    }
    FinishReason generate(const GenerationInput&, int, const TokenCallback&,
                          GenerationStats&) override {
        return FinishReason::Stop;
    }

private:
    struct Tok final : public Tokenizer {
        std::vector<int> encode(std::string_view) override { return {}; }
        std::string      decode(const std::vector<int>&) override { return {}; }
        std::string      decode_one(int) override { return {}; }
        int              eos_id() const override { return 0; }
    } tok_;
};

}  // namespace

TEST(props_ready_iff_a_token_request_emits_token_events) {
    Fixture fx(4096, synthetic_material(kHashA));
    const json p = api::props(fx.ctx);
    CHECK_EQ(p["token_mode"].get<std::string>(), std::string("ready"));
    if (p["token_mode"] != "ready") return;
    const Sse s = parse_sse(stub_token_stream(fx));
    const auto toks = all_events(s, "arcint:token");
    CHECK(!toks.empty());   // "ready" without these is a lie
}

TEST(renderer_material_assembly_returns_empty_on_non_utf8_text) {
    // A raw-byte vocabulary's token text is not valid UTF-8; the canonical hash
    // cannot round-trip it. The build must refuse the material, not abort the
    // unit load or throw in the endpoint.
    RendererMaterialParts parts = minimal_parts();
    parts.encode["tokens"] = json::array({std::string("\xff\xfe")});
    json m;
    bool threw = false;
    try {
        m = assemble_renderer_material(parts);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);
    CHECK(m.is_null());
}

TEST(props_does_not_build_the_material) {
    Config cfg;
    CountingMaterialBackend backend;
    SlotPool slots{1};
    api::Context ctx;
    ctx.cfg = &cfg;
    ctx.backend = &backend;
    ctx.slots = &slots;
    const json p = api::props(ctx);
    CHECK_EQ(backend.builds, 0);
    CHECK_EQ(p["token_mode"].get<std::string>(), std::string("ready"));
}

TEST(props_never_takes_the_building_hash) {
    // W6a follow-up 3: /props must not wait out a build in flight. The cached
    // accessor is the one it may read; the build-capable hash is not.
    Config cfg;
    CountingMaterialBackend backend;
    SlotPool slots{1};
    api::Context ctx;
    ctx.cfg = &cfg;
    ctx.backend = &backend;
    ctx.slots = &slots;
    const json p = api::props(ctx);
    CHECK_EQ(backend.hash_calls, 0);
    CHECK_EQ(p["token_mode"].get<std::string>(), std::string("ready"));
    CHECK(p["renderer_hash"].is_null());   // not built yet; no wait, no build
}

TEST(renderer_endpoint_builds_once_and_serves_the_cached_body) {
    Config cfg;
    CountingMaterialBackend backend;
    SlotPool slots{1};
    api::Context ctx;
    ctx.cfg = &cfg;
    ctx.backend = &backend;
    ctx.slots = &slots;
    const api::RendererBundle first  = api::renderer_bundle(ctx);
    const api::RendererBundle second = api::renderer_bundle(ctx);
    CHECK_EQ(first.status, 200);
    CHECK_EQ(second.status, 200);
    CHECK(first.body != nullptr && second.body != nullptr);
    CHECK(first.body == second.body);   // the same cached string, not a copy
    CHECK_EQ(backend.builds, 1);
    CHECK_EQ(backend.serializations, 1);
    if (first.body != nullptr) {
        const json body = json::parse(*first.body);
        CHECK_EQ(body["hash"].get<std::string>(), kHashA);
    }
}

TEST(renderer_404_uses_the_responses_not_found_type) {
    Fixture fx;
    const api::RendererBundle r = api::renderer_bundle(fx.ctx);
    CHECK_EQ(r.status, 404);
    if (r.status != 404 || r.error.empty()) return;
    CHECK_EQ(json::parse(r.error)["error"]["type"].get<std::string>(), std::string("not_found"));
}

// W6 follow-up 2: the load-time pre-flight that keeps /props accurate before the
// first build. A non-UTF-8 vocabulary text or template means the material can
// never be built; the loader marks the capability off at load.
TEST(renderer_text_probe_refuses_non_utf8_vocabulary_or_template) {
    std::vector<std::string> texts = {"ok", std::string("\xff\xfe")};
    auto get = [&](int i) { return std::string_view(texts[static_cast<size_t>(i)]); };
    CHECK(!renderer_text_utf8_ok(2, get, "tmpl"));
    CHECK(renderer_text_utf8_ok(1, get, "tmpl"));
    CHECK(!renderer_text_utf8_ok(1, get, std::string_view("\xff")));
}

// W6a review finding 4: the material carries the served tag geometry and the
// template's real source. The assembler must preserve both (the llama backend
// fills them at load; the stub can only pin the contract).
TEST(renderer_material_carries_the_tag_geometry_and_template_source) {
    RendererMaterialParts parts = minimal_parts();
    parts.chat_template["source"] = "chatml-fallback";
    parts.special_tokens["think_extended"] =
        json::array({json{{"open_ids", json::array({11})}, {"close_ids", json::array({12})}}});
    parts.parser["tag_set"] = "extended";
    const json m = assemble_renderer_material(parts);
    CHECK(m.is_object());
    if (!m.is_object()) return;
    CHECK_EQ(m["chat_template"]["source"].get<std::string>(), std::string("chatml-fallback"));
    CHECK(m["special_tokens"].contains("think_extended"));
    CHECK_EQ(m["parser"]["tag_set"].get<std::string>(), std::string("extended"));
    // The geometry is part of the hash: changing it changes the material.
    parts.parser["tag_set"] = "qwen";
    const json other = assemble_renderer_material(parts);
    CHECK(m["hash"].get<std::string>() != other["hash"].get<std::string>());
}

// ------------------------- W6g: parallel calls in one assistant turn
//
// docs/campaigns/feyntalk.md D8. A run of [reasoning item]? [assistant message
// item]? [function_call item]+ with no user/developer/system message item and
// no function_call_output in between is ONE assistant ChatMessage: content =
// the message item's text, tool_calls = the calls in item order with their
// call_ids, reasoning = the preceding reasoning. function_call_output items
// stay one tool message each, in order. The rule applies to the input mapping
// and to the stored-continuation reconstruction, so a continuation renders
// byte-identically to the same history sent inline. The histories live in the
// shared fixture tests/feyntalk/fixtures/parallel-tool-calls.json; the
// gateway's renderer test reads a copy of it.
namespace {

// The fixture, located by the build's own source directory (the way the
// neighbouring tests read repository files), never by the working directory:
// ctest runs this binary with the build directory as cwd.
const std::string kSourceDir = ARCINT_SOURCE_DIR;

json load_w6g_fixture() {
    const std::string path = kSourceDir + "/tests/feyntalk/fixtures/parallel-tool-calls.json";
    std::ifstream     in(path);
    CHECK(in.good());
    json j = json::object();
    if (in.good()) {
        try {
            in >> j;
        } catch (...) {
            j = json::object();
        }
    }
    if (!j.is_object() || !j.contains("histories") || !j["histories"].is_object()) {
        t::fail(__FILE__, __LINE__, "fixture missing or malformed: " + path);
        return json{{"schema", "feyntalk-w6g/1"}, {"histories", json::object()}};
    }
    // The schema pin: a drifted copy (the gateway's later) fails loudly here
    // instead of being read as if it were this contract.
    if (j.value("schema", std::string()) != "feyntalk-w6g/1") {
        t::fail(__FILE__, __LINE__, "fixture schema is not feyntalk-w6g/1: " + path);
    }
    return j;
}

// One named history, or an empty placeholder so a fixture problem fails on the
// size checks instead of throwing out of the binary.
json w6g_history(const json& fixture, const std::string& name) {
    if (fixture.contains("histories") && fixture["histories"].is_object() &&
        fixture["histories"].contains(name) && fixture["histories"][name].is_object()) {
        return fixture["histories"][name];
    }
    t::fail(__FILE__, __LINE__, "w6g fixture history missing: " + name);
    return json{{"items", json::array()}, {"messages", json::array()}};
}

// Structural equality of the mapped messages and the fixture's Chat form.
void check_messages_equal(const std::vector<ChatMessage>& got,
                          const std::vector<ChatMessage>& want) {
    CHECK_EQ(got.size(), want.size());
    if (got.size() != want.size()) return;
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK_EQ(got[i].role, want[i].role);
        CHECK_EQ(got[i].content, want[i].content);
        CHECK_EQ(got[i].tool_call_id, want[i].tool_call_id);
        CHECK_EQ(got[i].reasoning, want[i].reasoning);
        CHECK_EQ(got[i].tool_calls.size(), want[i].tool_calls.size());
        for (size_t j = 0; j < got[i].tool_calls.size() && j < want[i].tool_calls.size(); ++j) {
            CHECK_EQ(got[i].tool_calls[j].id, want[i].tool_calls[j].id);
            CHECK_EQ(got[i].tool_calls[j].name, want[i].tool_calls[j].name);
            CHECK_EQ(got[i].tool_calls[j].arguments, want[i].tool_calls[j].arguments);
        }
    }
}

// One fixture history: the Responses items map to the fixture's Chat messages,
// and both render the same prompt bytes (the property the prefix cache and the
// token-mode prompt hash depend on).
void check_history_renders_like_chat(Fixture& fx, const json& h) {
    ResponseRequest r;
    parse_ok(json{{"model", "stub"}, {"input", h.value("items", json::array())}}, r);
    ChatRequest want;
    CHECK(!parse_chat_request(
               json{{"model", "stub"}, {"messages", h.value("messages", json::array())}}, want)
               .has_value());
    check_messages_equal(r.chat.messages, want.messages);

    ResponseRequest  r2 = r;
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r2), p).has_value());
    PreparedChat pc;
    CHECK(!api::prepare_from_chat(fx.ctx, std::move(want), pc).has_value());
    CHECK_EQ(p.chat.input.prompt, pc.input.prompt);
}

// A long reasoning block the fit pass has something to drop.
std::string w6g_long_reasoning() {
    std::string out;
    for (int i = 0; i < 30; ++i) out += "W6G reason about the two calls ";
    return out;
}

// Minimal assistant items the stored-output path can carry.
json w6g_call(const std::string& call_id) {
    return json{{"type", "function_call"}, {"call_id", call_id}, {"name", "read_file"},
                {"arguments", "{}"}};
}
// The assistant items of a history: reasoning, assistant message and
// function_call items only (the items assistant_turns_of handles). Filtering
// them out is what lets both paths be fed the same sequence.
json assistant_subset(const json& items) {
    json out = json::array();
    for (const json& item : items) {
        const std::string type = item.value("type", "");
        if (type == "reasoning" || type == "function_call") {
            out.push_back(item);
        } else if (type == "message" && item.value("role", "") == "assistant") {
            out.push_back(item);
        }
    }
    return out;
}

// The store reconstruction of `output_items` as a continuation sees it: a
// hand-built entry with an empty input half, continued with `new_input`. With
// an empty `new_input` the returned messages are exactly assistant_turns_of().
std::vector<ChatMessage> stored_path_messages(const json& output_items,
                                              const json& new_input = json::array()) {
    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    auto e          = std::make_shared<api::StoredResponse>();
    e->id           = "resp-w6g-stored";
    e->lane         = -1;
    e->status       = "completed";
    e->output_items = output_items;
    e->prompt       = fx.backend->render_chat(e->chat);
    e->prefix_hash  = api::sha256_hex(e->prompt);
    fx.ctx.responses->put(e);

    ResponseRequest r;
    parse_ok(json{{"model", "stub"}, {"previous_response_id", "resp-w6g-stored"},
                  {"input", new_input}},
             r);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    return p.chat.req.messages;
}

}  // namespace

// (a)/(b): two calls in one turn -- with and without a message item before
// them -- are ONE assistant message with two tool_calls, rendering byte-equal
// to the Chat form of the same turn.
TEST(responses_parallel_calls_merge_into_one_assistant_turn) {
    Fixture    fx;
    const json fixture = load_w6g_fixture();
    for (const char* name : {"two_calls_one_turn", "text_then_two_calls"}) {
        const json h = w6g_history(fixture, name);
        check_history_renders_like_chat(fx, h);
        ResponseRequest r;
        parse_ok(json{{"model", "stub"}, {"input", h.value("items", json::array())}}, r);
        CHECK_EQ(r.chat.messages.size(), 2u);   // user + the one merged turn
        if (r.chat.messages.size() != 2) continue;
        CHECK_EQ(r.chat.messages[1].role, std::string("assistant"));
        CHECK_EQ(r.chat.messages[1].tool_calls.size(), 2u);
        CHECK_EQ(r.chat.messages[1].tool_calls[0].id, std::string("call_a"));
        CHECK_EQ(r.chat.messages[1].tool_calls[1].id, std::string("call_b"));
    }
    // The text before the calls is the merged turn's content, not a turn of
    // its own.
    const json text_h = w6g_history(fixture, "text_then_two_calls");
    ResponseRequest rt;
    parse_ok(json{{"model", "stub"}, {"input", text_h.value("items", json::array())}}, rt);
    CHECK_EQ(rt.chat.messages.size(), 2u);
    if (rt.chat.messages.size() == 2)
        CHECK_EQ(rt.chat.messages[1].content, std::string("let me look at both"));
}

// (c): a function_call_output between two calls is a turn boundary: the two
// turns stay two assistant messages with one call each.
TEST(responses_separate_turns_do_not_merge) {
    Fixture    fx;
    const json fixture = load_w6g_fixture();
    const json h      = w6g_history(fixture, "two_separate_turns");
    check_history_renders_like_chat(fx, h);
    ResponseRequest r;
    parse_ok(json{{"model", "stub"}, {"input", h.value("items", json::array())}}, r);
    CHECK_EQ(r.chat.messages.size(), 5u);
    if (r.chat.messages.size() != 5) return;
    CHECK_EQ(r.chat.messages[1].tool_calls.size(), 1u);
    CHECK_EQ(r.chat.messages[1].tool_calls[0].id, std::string("call_a"));
    CHECK_EQ(r.chat.messages[3].tool_calls.size(), 1u);
    CHECK_EQ(r.chat.messages[3].tool_calls[0].id, std::string("call_b"));
}

// (d): a previous_response_id continuation of a two-call turn renders like the
// same history sent inline, because assistant_turns_of applies the same merge
// as the input mapping.
TEST(responses_continuation_of_a_two_call_turn_renders_like_inline) {
    const json fixture = load_w6g_fixture();
    const json turn    = w6g_history(fixture, "two_calls_one_turn");
    const json turn_items = turn.value("items", json::array());
    CHECK(turn_items.size() >= 3);
    if (turn_items.size() < 3) return;

    Fixture fx;
    fx.ctx.responses = std::make_shared<api::ResponseStore>(
        api::ResponseStore::Limits{32, 1ull << 20, 600});
    auto e      = std::make_shared<api::StoredResponse>();
    e->id       = "resp-w6g-1";
    e->lane     = -1;
    e->status   = "completed";
    ChatMessage u;
    u.role    = "user";
    u.content = turn_items[0].value("content", std::string());
    e->chat.messages = {u};
    // The stored output half as response_resource emits it: one function_call
    // item per call, in item order.
    e->output_items = json::array({turn_items[1], turn_items[2]});
    e->prompt       = fx.backend->render_chat(e->chat);
    e->prefix_hash  = api::sha256_hex(e->prompt);
    fx.ctx.responses->put(e);

    json cont = {{"model", "stub"}, {"previous_response_id", "resp-w6g-1"},
                 {"input", json::array({
                     {{"type", "function_call_output"}, {"call_id", "call_a"}, {"output", "alpha"}},
                     {{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "beta"}}})}};
    ResponseRequest r;
    parse_ok(cont, r);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    const std::string cont_prompt = p.chat.input.prompt;
    CHECK(cont_prompt.find("a.txt") != std::string::npos);
    CHECK(cont_prompt.find("b.txt") != std::string::npos);
    CHECK(cont_prompt.find("alpha") != std::string::npos);
    CHECK(cont_prompt.find("beta") != std::string::npos);
    // The stored turn is rebuilt as ONE merged assistant message: user, the
    // merged turn, tool, tool.
    CHECK_EQ(p.chat.req.messages.size(), 4u);
    if (p.chat.req.messages.size() == 4u) CHECK_EQ(p.chat.req.messages[1].tool_calls.size(), 2u);

    // ... and it renders byte-identically to the Chat form of the full history,
    // which is the property the prefix cache and the prompt hash rest on.
    const json inline_h = w6g_history(fixture, "continuation_inline");
    ChatRequest chat_req;
    CHECK(!parse_chat_request(
               json{{"model", "stub"},
                    {"messages", inline_h.value("messages", json::array())}},
               chat_req)
               .has_value());
    PreparedChat chat_prep;
    CHECK(!api::prepare_from_chat(fx.ctx, std::move(chat_req), chat_prep).has_value());
    CHECK_EQ(cont_prompt, chat_prep.input.prompt);

    json inline_body = {{"model", "stub"},
                        {"input", inline_h.value("items", json::array())}};
    ResponseRequest r2;
    parse_ok(inline_body, r2);
    PreparedResponse p2;
    CHECK(!api::prepare_response(fx.ctx, std::move(r2), p2).has_value());
    CHECK_EQ(cont_prompt, p2.chat.input.prompt);
}

// W3.2 (unchanged): a merged turn's reasoning is kept or dropped as a unit.
// The reasoning item before the turn attaches to the single merged message and
// renders once, with both calls; the template's after-last-user rule sees one
// turn, not one turn per call.
TEST(responses_merged_turn_keeps_its_reasoning_as_a_unit) {
    Fixture    fx;
    const json fixture = load_w6g_fixture();
    const json h       = w6g_history(fixture, "reasoning_then_calls");
    check_history_renders_like_chat(fx, h);

    ResponseRequest r;
    parse_ok(json{{"model", "stub"}, {"input", h.value("items", json::array())}}, r);
    CHECK_EQ(r.chat.messages.size(), 2u);
    if (r.chat.messages.size() != 2) return;
    CHECK_EQ(r.chat.messages[1].reasoning, std::string("W6G-WHY"));
    CHECK_EQ(r.chat.messages[1].content, std::string("here we go"));
    CHECK_EQ(r.chat.messages[1].tool_calls.size(), 2u);

    ResponseRequest  r2 = r;
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r2), p).has_value());
    const std::string& prompt = p.chat.input.prompt;
    const size_t       first  = prompt.find("W6G-WHY");
    CHECK(first != std::string::npos);
    CHECK(prompt.find("W6G-WHY", first + 1) == std::string::npos);   // once, not per call
}

// W3.5 (unchanged): truncation auto drops a merged turn's reasoning as one
// block -- the whole turn's reasoning goes, no call is touched.
TEST(responses_truncation_auto_drops_a_merged_turns_reasoning_as_one_block) {
    json body = {{"model", "stub"}, {"truncation", "auto"},
                 {"input", json::array({
                     {{"type", "message"}, {"role", "user"}, {"content", "run both"}},
                     reasoning_item(w6g_long_reasoning() + "W6G-REASON"),
                     {{"type", "message"}, {"role", "assistant"}, {"content", "calling both"}},
                     {{"type", "function_call"}, {"call_id", "call_a"}, {"name", "read_file"}, {"arguments", "{\"path\":\"a\"}"}},
                     {{"type", "function_call"}, {"call_id", "call_b"}, {"name", "read_file"}, {"arguments", "{\"path\":\"b\"}"}}})}};
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 2u);   // the merge, before the fit pass
    if (r.chat.messages.size() != 2) return;
    CHECK_EQ(r.chat.messages[1].tool_calls.size(), 2u);

    const int  full    = prompt_tokens_of(r.chat);
    ChatRequest without = r.chat;
    without.messages[1].reasoning.clear();
    const int one = prompt_tokens_of(without);
    CHECK(one < full);

    Fixture fx(one + kDefaultFitReserve);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    CHECK_EQ(p.chat.truncation.blocks_dropped, 1);   // one turn, one block
    CHECK(p.chat.input.prompt.find("W6G-REASON") == std::string::npos);
    CHECK_EQ(p.chat.req.messages[1].tool_calls.size(), 2u);   // both calls survive
}

// W6g review 1: one grammar. The input mapping and the store reconstruction
// share one merge rule, so the same assistant-item sequence is the same
// ChatMessages through both. Table-driven over the fixture histories, whose
// assistant items are extracted so both paths can be fed the same sequence.
TEST(responses_two_paths_merge_identically) {
    const json fixture = load_w6g_fixture();
    for (const char* name : {"two_calls_one_turn", "text_then_two_calls",
                             "two_separate_turns", "reasoning_then_calls",
                             "empty_reasoning_then_call", "empty_message_then_calls",
                             "continuation_inline"}) {
        const json h   = w6g_history(fixture, name);
        const json sub = assistant_subset(h.value("items", json::array()));
        ResponseRequest r;
        parse_ok(json{{"model", "stub"}, {"input", sub}}, r);
        check_messages_equal(r.chat.messages, stored_path_messages(sub));
    }
}

// W6g review 1: an item the input path refuses must also reset the run on the
// stored path. [call, <unknown>, call] is a 400 inline; the stored path skips
// the unknown item but must not merge the two calls across it.
TEST(responses_stored_unknown_item_resets_the_run) {
    const json items = json::array({w6g_call("c1"), json{{"type", "item_reference"}},
                                    w6g_call("c2")});
    ResponseRequest refused;
    CHECK(api::parse_response_request(json{{"model", "stub"}, {"input", items}}, refused)
              .has_value());

    const std::vector<ChatMessage> msgs = stored_path_messages(items);
    CHECK_EQ(msgs.size(), 2u);
    if (msgs.size() != 2) return;
    CHECK_EQ(msgs[0].tool_calls.size(), 1u);
    CHECK_EQ(msgs[0].tool_calls[0].id, std::string("c1"));
    CHECK_EQ(msgs[1].tool_calls.size(), 1u);
    CHECK_EQ(msgs[1].tool_calls[0].id, std::string("c2"));
}

// W6g review 4: [reasoning, call, call] with no message item is ONE assistant
// turn carrying the reasoning; the prompt holds the reasoning sentinel exactly
// once, however many calls the turn made.
TEST(responses_merged_reasoning_without_a_message_is_one_turn) {
    Fixture fx;
    json body = {{"model", "stub"},
                 {"input", json::array({json{{"type", "message"}, {"role", "user"},
                                              {"content", "go"}},
                                         reasoning_item("W6G-RSN"), w6g_call("call_a"),
                                         w6g_call("call_b")})}};
    ResponseRequest r;
    parse_ok(body, r);
    CHECK_EQ(r.chat.messages.size(), 2u);
    if (r.chat.messages.size() != 2) return;
    CHECK_EQ(r.chat.messages[1].reasoning, std::string("W6G-RSN"));
    CHECK_EQ(r.chat.messages[1].content, std::string(""));
    CHECK_EQ(r.chat.messages[1].tool_calls.size(), 2u);

    ResponseRequest  r2 = r;
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r2), p).has_value());
    const std::string& prompt = p.chat.input.prompt;
    const size_t       first  = prompt.find("W6G-RSN");
    CHECK(first != std::string::npos);
    CHECK(prompt.find("W6G-RSN", first + 1) == std::string::npos);
}

// W6g review 5: a continuation whose new input replays the stored output's own
// function_call items gets a SECOND assistant turn -- the client is
// double-replaying. The inline form of the same four calls is one run and is
// refused, because the call_ids repeat within it. Neither is special-cased.
TEST(responses_double_replayed_calls_make_a_second_assistant_turn) {
    const json stored = json::array({w6g_call("call_a"), w6g_call("call_b")});
    const std::vector<ChatMessage> msgs =
        stored_path_messages(stored, json::array({w6g_call("call_a"), w6g_call("call_b")}));
    CHECK_EQ(msgs.size(), 2u);
    if (msgs.size() != 2) return;
    CHECK_EQ(msgs[0].tool_calls.size(), 2u);
    CHECK_EQ(msgs[1].tool_calls.size(), 2u);

    json inline_items = json::array({json{{"type", "message"}, {"role", "user"}, {"content", "go"}}});
    for (const char* id : {"call_a", "call_b", "call_a", "call_b"})
        inline_items.push_back(w6g_call(id));
    ResponseRequest refused;
    CHECK(api::parse_response_request(json{{"model", "stub"}, {"input", inline_items}}, refused)
              .has_value());
}

// W6g review 6: a duplicate call_id inside ONE merged run is refused on the
// Responses input path -- the function_call_output pairing would be ambiguous.
// The Chat Completions route is a separate surface and stays as it is.
TEST(responses_refuses_a_duplicate_call_id_in_one_run) {
    json body = {{"model", "stub"},
                 {"input", json::array({json{{"type", "message"}, {"role", "user"}, {"content", "go"}},
                                         w6g_call("dup"), w6g_call("dup")})}};
    ResponseRequest r;
    const auto      err = api::parse_response_request(body, r);
    CHECK(err.has_value());
    if (!err.has_value()) return;
    CHECK_EQ(err->status, 400);
    const json& e = err->body["error"];
    CHECK_EQ(e["code"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(e["type"].get<std::string>(), std::string("invalid_request"));
    CHECK_EQ(e["param"].get<std::string>(), std::string("input"));
    CHECK(e["message"].get<std::string>().find("dup") != std::string::npos);
}

// W6g review 6 (the other half): the engine mints function_call ids
// (call_0, call_1, ...), so a stored output cannot carry a duplicate -- that is
// why the store reconstruction does not police them. A real two-call turn
// proves the minted ids differ and that the stored path merges them into one
// assistant turn without a refusal.
TEST(responses_stored_output_call_ids_are_engine_minted_and_unique) {
    ReplayFixture fx;
    // The single source of the call tags (core/toolcall.cpp's table), never
    // spelled here.
    const std::string open_marker(tool_call_tags().open);
    const std::string close_marker(tool_call_tags().close);
    const std::string block = open_marker + "\n{\"name\": \"read_file\", \"arguments\": {}}\n" +
                              close_marker;
    fx.backend.pieces = {{"Sure\n" + block, 1}, {"\n" + block, 2}};
    json body = {{"model", "stub"},
                 {"input", "read both"},
                 {"tools", json::array({{{"type", "function"},
                                         {"name", "read_file"},
                                         {"parameters", {{"type", "object"},
                                                          {"properties", json::object()}}}}})},
                 {"max_output_tokens", 256}};
    const std::string id = fx.prepare_run(body);
    CHECK(!id.empty());
    if (id.empty()) return;
    const auto stored = fx.ctx.responses->get(id, -1);
    CHECK(stored != nullptr);
    if (!stored) return;

    std::vector<std::string> ids;
    json                     calls = json::array();
    for (const json& item : stored->output_items)
        if (item.value("type", "") == "function_call") {
            ids.push_back(item.value("call_id", std::string()));
            calls.push_back(item);
        }
    CHECK_EQ(ids.size(), 2u);
    if (ids.size() != 2) return;
    CHECK(ids[0] != ids[1]);   // the engine minted distinct ids

    const std::vector<ChatMessage> msgs = stored_path_messages(calls);
    CHECK_EQ(msgs.size(), 1u);
    if (msgs.size() != 1) return;
    CHECK_EQ(msgs[0].tool_calls.size(), 2u);
}

// ------------------------------------------- tool call ids unique across turns
// 1.8.2: every response numbered its calls from call_0, so a second turn's call
// repeated the first turn's id; Inkling 2 Mini's template looks a tool result's
// name up by tool_call_id over the whole history and renders every match, so the
// earlier prompt text changed and the lane's prefix missed. The rule
// (core/toolcall.h): a response's calls follow the highest call_N in the
// request's history. Each route below answers a history holding call_0 and
// call_1 with two new calls, which must be call_2 and call_3 (red before the
// fix: call_0 and call_1 again). A history without call ids keeps call_0.
namespace {

std::string read_call_block() {
    return std::string(tool_call_tags().open) + "\n{\"name\": \"read_file\", \"arguments\": {}}\n" +
           std::string(tool_call_tags().close);
}

json read_file_chat_tool() {
    return json::array({{{"type", "function"},
                         {"function",
                          {{"name", "read_file"},
                           {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}}});
}

json read_file_response_tool() {
    return json::array({{{"type", "function"},
                         {"name", "read_file"},
                         {"parameters", {{"type", "object"}, {"properties", json::object()}}}}});
}

json chat_call(const char* id) {
    return {{"id", id}, {"type", "function"}, {"function", {{"name", "read_file"}, {"arguments", "{}"}}}};
}

// A chat request: a user turn, an assistant turn that called read_file twice
// (call_0, call_1) and both tool results; `history` false leaves only the user.
json chat_body(bool history, bool stream) {
    json msgs = json::array({{{"role", "user"}, {"content", "read both"}}});
    if (history) {
        msgs.push_back({{"role", "assistant"},
                        {"content", nullptr},
                        {"tool_calls", json::array({chat_call("call_0"), chat_call("call_1")})}});
        msgs.push_back({{"role", "tool"}, {"tool_call_id", "call_0"}, {"content", "a"}});
        msgs.push_back({{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "b"}});
    }
    return {{"model", "stub"}, {"messages", msgs}, {"tools", read_file_chat_tool()},
            {"stream", stream}, {"max_tokens", 256}};
}

json response_body(bool history, bool stream) {
    json input = json::array({{{"type", "message"}, {"role", "user"}, {"content", "read both"}}});
    if (history) {
        for (const char* id : {"call_0", "call_1"})
            input.push_back({{"type", "function_call"}, {"call_id", id}, {"name", "read_file"},
                             {"arguments", "{}"}});
        input.push_back({{"type", "function_call_output"}, {"call_id", "call_0"}, {"output", "a"}});
        input.push_back({{"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "b"}});
    }
    return {{"model", "stub"}, {"input", input}, {"tools", read_file_response_tool()},
            {"stream", stream}, {"max_output_tokens", 256}};
}

std::vector<std::string> chat_ids_run(ReplayFixture& fx, const json& body) {
    PreparedChat prep;
    CHECK(!api::prepare_chat(fx.ctx, body, prep).has_value());
    const api::HttpResult r = api::run_chat(fx.ctx, prep, 0);
    CHECK_EQ(r.status, 200);
    std::vector<std::string> ids;
    if (r.status != 200) return ids;
    for (const json& c : r.body["choices"][0]["message"].value("tool_calls", json::array()))
        ids.push_back(c["id"].get<std::string>());
    return ids;
}

std::vector<std::string> chat_ids_stream(ReplayFixture& fx, const json& body) {
    PreparedChat prep;
    CHECK(!api::prepare_chat(fx.ctx, body, prep).has_value());
    std::vector<std::string> ids;
    api::stream_chat(fx.ctx, prep, 0, [&](std::string_view frame) {
        constexpr std::string_view kData = "data: ";
        if (frame.substr(0, kData.size()) != kData) return true;
        std::string payload(frame.substr(kData.size()));
        while (!payload.empty() && payload.back() == '\n') payload.pop_back();
        if (payload == "[DONE]") return true;
        const json c = json::parse(payload);
        if (!c.contains("choices") || c["choices"].empty()) return true;
        const json& delta = c["choices"][0]["delta"];
        if (delta.contains("tool_calls"))
            for (const json& tc : delta["tool_calls"]) ids.push_back(tc["id"].get<std::string>());
        return true;
    });
    return ids;
}

std::vector<std::string> response_ids_run(ReplayFixture& fx, const json& body) {
    ResponseRequest r;
    parse_ok(body, r);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    const api::HttpResult res = api::run_response(fx.ctx, p, 0);
    CHECK_EQ(res.status, 200);
    std::vector<std::string> ids;
    if (res.status != 200) return ids;
    for (const json& item : res.body["output"])
        if (item.value("type", "") == "function_call") ids.push_back(item["call_id"].get<std::string>());
    return ids;
}

std::vector<std::string> response_ids_stream(ReplayFixture& fx, const json& body) {
    ResponseRequest r;
    parse_ok(body, r);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    std::vector<std::string> raw;
    api::stream_response(fx.ctx, p, 0, [&](std::string_view frame) {
        raw.emplace_back(frame);
        return true;
    });
    const Sse s = parse_sse(raw);
    std::vector<std::string> ids;
    for (const auto& [name, ev] : s.events)
        if (name == "response.output_item.added" && ev["item"].value("type", "") == "function_call")
            ids.push_back(ev["item"]["call_id"].get<std::string>());
    // the completed resource names the same ids as the added items
    std::vector<std::string> done;
    for (const auto& [name, ev] : s.events)
        if (name == "response.completed")
            for (const json& item : ev["response"]["output"])
                if (item.value("type", "") == "function_call") done.push_back(item["call_id"].get<std::string>());
    CHECK(done == ids);
    return ids;
}

using IdsOf = std::vector<std::string> (*)(ReplayFixture&, const json&);

void check_route_ids(IdsOf ids_of, json (*body_of)(bool, bool), bool stream) {
    const std::vector<std::string> next  = {"call_2", "call_3"};
    const std::vector<std::string> first = {"call_0", "call_1"};
    {
        ReplayFixture fx(/*with_store=*/false);
        fx.backend.pieces = {{read_call_block(), 1}, {"\n" + read_call_block(), 2}};
        const std::vector<std::string> got = ids_of(fx, body_of(true, stream));
        CHECK(got == next);
        // deterministic: the same request gives the same ids
        CHECK(ids_of(fx, body_of(true, stream)) == got);
    }
    {
        ReplayFixture fx(/*with_store=*/false);
        fx.backend.pieces = {{read_call_block(), 1}, {"\n" + read_call_block(), 2}};
        CHECK(ids_of(fx, body_of(false, stream)) == first);
    }
}

}  // namespace

TEST(tool_call_ids_follow_the_history_chat) {
    check_route_ids(chat_ids_run, chat_body, false);
}

TEST(tool_call_ids_follow_the_history_chat_stream) {
    check_route_ids(chat_ids_stream, chat_body, true);
}

TEST(tool_call_ids_follow_the_history_responses) {
    check_route_ids(response_ids_run, response_body, false);
}

TEST(tool_call_ids_follow_the_history_responses_stream) {
    check_route_ids(response_ids_stream, response_body, true);
}

// The stored path: a continuation by previous_response_id whose history is the
// stored turn (its call_0) plus the new tool output. The new call is call_1,
// and the store keeps the id the client saw.
TEST(tool_call_ids_follow_the_stored_history) {
    ReplayFixture fx;
    fx.backend.pieces = {{read_call_block(), 1}};
    json b1 = {{"model", "stub"}, {"input", "read it"}, {"tools", read_file_response_tool()},
               {"max_output_tokens", 256}};
    const std::string id = fx.prepare_run(b1);
    CHECK(!id.empty());
    if (id.empty()) return;
    const auto first = fx.ctx.responses->get(id, -1);
    CHECK(first != nullptr);
    if (!first) return;
    std::string first_call;
    for (const json& item : first->output_items)
        if (item.value("type", "") == "function_call") first_call = item.value("call_id", "");
    CHECK_EQ(first_call, std::string("call_0"));

    json b2 = {{"model", "stub"}, {"previous_response_id", id}, {"tools", read_file_response_tool()},
               {"input", json::array({{{"type", "function_call_output"},
                                       {"call_id", "call_0"}, {"output", "a"}}})},
               {"max_output_tokens", 256}};
    const std::string id2 = fx.prepare_run(b2);
    CHECK(!id2.empty());
    if (id2.empty()) return;
    const auto second = fx.ctx.responses->get(id2, -1);
    CHECK(second != nullptr);
    if (!second) return;
    std::vector<std::string> ids;
    for (const json& item : second->output_items)
        if (item.value("type", "") == "function_call") ids.push_back(item.value("call_id", ""));
    CHECK(ids == std::vector<std::string>{"call_1"});
}

// Review F2: a unit default reasoning_effort is a level a request would have sent.
// The Responses route states it as reasoning.effort, which lands in the same
// ChatRequest field the chat route's top-level reasoning_effort does, so it wins
// over the default; without one the default is the level and goes through the
// template mapping like a request's.
TEST(responses_reasoning_effort_beats_the_unit_default_and_the_default_fills_the_gap) {
    Fixture fx;
    fx.cfg.chat_template_kwarg_defaults = {{"reasoning_effort", "\"high\""}};
    {
        json body = base();
        body["reasoning"] = {{"effort", "low"}};
        ResponseRequest r;
        parse_ok(body, r);
        PreparedResponse prep;
        CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
        CHECK_EQ(prep.chat.req.reasoning_effort, std::string("low"));
        CHECK(!prep.chat.req.chat_template_kwargs.contains("reasoning_effort"));
    }
    {
        ResponseRequest r;
        parse_ok(base(), r);
        PreparedResponse prep;
        CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
        CHECK_EQ(prep.chat.req.reasoning_effort, std::string("high"));
        CHECK(prep.chat.req.has_enable_thinking && prep.chat.req.enable_thinking);
    }
}

// --chat-template-kwarg KEY=VALUE: the Responses route has no chat_template_kwargs
// of its own, but it prepares through the one prepare_from_chat, so the unit's
// defaults reach its ChatRequest.
TEST(responses_route_gets_the_template_kwarg_defaults) {
    Fixture fx;
    fx.cfg.chat_template_kwarg_defaults = {{"force_nonempty_content", "true"}};
    ResponseRequest r;
    parse_ok(base(), r);
    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    CHECK(prep.chat.req.chat_template_kwargs.value("force_nonempty_content", json()) == json(true));
}

// force_nonempty_content (core/chat.h): the Responses route shares the
// non-streaming extraction (finish_chat_generation) and its own stream promotes
// the same way the chat stream does: a block that never closed, the reasoning
// text goes out once as the message item's output_text.
namespace {
std::string item_text(const json& output, const char* type) {
    for (const json& item : output) {
        if (item.value("type", std::string()) != type) continue;
        if (item["content"].empty()) return {};
        return item["content"][0].value("text", std::string());
    }
    return "<no item>";
}
}  // namespace

TEST(responses_force_nonempty_content_stream_promotes_an_unclosed_block) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"deep ", 1}, {"thought", 2}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    CHECK_EQ(item_text(term["output"], "message"), std::string("deep thought"));
    CHECK_EQ(item_text(term["output"], "reasoning"), std::string("deep thought"));   // the deltas stay
}

TEST(responses_force_nonempty_content_stream_without_the_trigger_has_no_message) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"deep ", 1}, {"thought", 2}};
    const Sse s = parse_sse(fx.run());
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    CHECK_EQ(item_text(term["output"], "message"), std::string("<no item>"));
}

TEST(responses_force_nonempty_content_nonstream_swaps_a_blank_answer) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"deep thought", 1}, {think_close_tag(), 2}, {"  ", 3}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult res = api::run_response(fx.ctx, fx.prep, lease.index());
    CHECK_EQ(res.status, 200);
    CHECK_EQ(item_text(res.body["output"], "message"), std::string("deep thought"));
    CHECK_EQ(item_text(res.body["output"], "reasoning"), std::string("<no item>"));
}

// Review F4 and the missing cases of the force_nonempty_content review. The
// Responses stream promotes the reasoning of a block that never closed as text
// (no tool parse of it, as the reference's stream), closes the reasoning item
// before the message item is added, and stays out of token mode.
namespace {
std::string kForceCall() {
    return std::string(tool_call_tags().open) + "\n{\"name\": \"read_file\", \"arguments\": {}}\n" +
           std::string(tool_call_tags().close);
}

bool sse_has_text(const Sse& s, const std::string& needle) {
    for (const auto& [name, body] : s.events)
        if (name == "response.output_text.delta" && body.value("delta", std::string()).find(needle) != std::string::npos)
            return true;
    return false;
}
}  // namespace

TEST(responses_force_nonempty_content_stream_a_call_in_the_unclosed_block_stays_text) {
    StreamFixture fx(/*think_open=*/true, /*by_ids=*/false, /*tools=*/true);
    fx.backend.pieces = {{"planning ", 1}, {kForceCall(), 2}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    // the stream does not tool-parse the promoted text: no function_call item,
    // the markup is the message item's text as the model wrote it
    const json& term = s.events.back().second["response"];
    int calls = 0;
    for (const json& item : term["output"])
        if (item.value("type", "") == "function_call") ++calls;
    CHECK_EQ(calls, 0);
    CHECK_EQ(item_text(term["output"], "message"), "planning " + kForceCall());
    CHECK(sse_has_text(s, std::string(tool_call_tags().open)));
    for (const auto& [name, body] : s.events) CHECK(name.rfind("response.function_call_arguments.", 0) != 0);
    // the non-streaming resource parses the promoted content, as the reference's
    // parse() does (extract_reasoning, then _extract_tool_calls)
    StreamFixture ns(/*think_open=*/true, /*by_ids=*/false, /*tools=*/true);
    ns.backend.pieces = {{"planning ", 1}, {kForceCall(), 2}};
    ns.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const auto lease = ns.slots.acquire_for(0);
    const api::HttpResult res = api::run_response(ns.ctx, ns.prep, lease.index());
    int ns_calls = 0;
    for (const json& item : res.body["output"])
        if (item.value("type", "") == "function_call") ++ns_calls;
    CHECK_EQ(ns_calls, 1);
}

// The control: with the kwarg set, a call in the answer after a block that closed
// is still a function_call item on the stream.
TEST(responses_force_nonempty_content_stream_a_call_after_a_closed_block_is_still_a_call) {
    StreamFixture fx(/*think_open=*/true, /*by_ids=*/false, /*tools=*/true);
    fx.backend.pieces = {{"planning", 1}, {think_close_tag(), 2}, {kForceCall(), 3}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    int calls = 0;
    for (const json& item : term["output"])
        if (item.value("type", "") == "function_call") ++calls;
    CHECK_EQ(calls, 1);
    CHECK(!sse_has_text(s, std::string(tool_call_tags().open)));
}

TEST(responses_force_nonempty_content_stream_tools_declared_without_markup_promotes_as_before) {
    StreamFixture fx(/*think_open=*/true, /*by_ids=*/false, /*tools=*/true);
    fx.backend.pieces = {{"deep ", 1}, {"thought", 2}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    CHECK_EQ(item_text(term["output"], "message"), std::string("deep thought"));
}

TEST(responses_force_nonempty_content_stream_closes_the_reasoning_item_before_the_message_is_added) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"deep ", 1}, {"thought", 2}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    int reasoning_done = -1, message_added = -1, message_done = -1;
    int reasoning_index = -1, message_index = -1;
    for (size_t i = 0; i < s.events.size(); ++i) {
        const auto& [name, body] = s.events[i];
        if (name == "response.output_item.done" && body["item"].value("type", "") == "reasoning")
            reasoning_done = static_cast<int>(i), reasoning_index = body["output_index"].get<int>();
        if (name == "response.output_item.added" && body["item"].value("type", "") == "message")
            message_added = static_cast<int>(i), message_index = body["output_index"].get<int>();
        if (name == "response.output_item.done" && body["item"].value("type", "") == "message")
            message_done = static_cast<int>(i);
    }
    CHECK(reasoning_done >= 0 && message_added >= 0 && message_done >= 0);
    CHECK(reasoning_done < message_added);   // was: the message was added while the reasoning was in_progress
    CHECK(message_added < message_done);
    CHECK_EQ(reasoning_index, 0);
    CHECK_EQ(message_index, 1);
    // the reasoning item is completed, and the response is too
    const json& term = s.events.back().second["response"];
    CHECK_EQ(term["output"][0]["status"].get<std::string>(), std::string("completed"));
    CHECK_EQ(term["output"][1]["status"].get<std::string>(), std::string("completed"));
}

// blank reasoning is never promoted: the stream adds no message item for it.
TEST(responses_force_nonempty_content_stream_newline_only_reasoning_is_not_promoted) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"\n\n", 1}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    CHECK_EQ(item_text(term["output"], "message"), std::string("<no item>"));
}

// R2, a by-design pin (green on the code as it stands): a promoted turn that
// did not end with Stop (max_output_tokens reached inside the think block)
// is [reasoning incomplete, message incomplete], in that order.
TEST(responses_force_nonempty_content_stream_promoted_turn_cut_by_length_is_two_incomplete_items) {
    StreamFixture fx(/*think_open=*/true);
    fx.backend.pieces = {{"deep ", 1}, {"thought", 2}};
    fx.backend.reason = FinishReason::Length;
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    CHECK_EQ(term["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(term["output"].size(), size_t(2));
    if (term["output"].size() != 2) return;
    CHECK_EQ(term["output"][0]["type"].get<std::string>(), std::string("reasoning"));
    CHECK_EQ(term["output"][0]["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(term["output"][1]["type"].get<std::string>(), std::string("message"));
    CHECK_EQ(term["output"][1]["status"].get<std::string>(), std::string("incomplete"));
    CHECK_EQ(item_text(term["output"], "message"), std::string("deep thought"));
}

TEST(responses_force_nonempty_content_token_mode_stream_is_not_promoted) {
    StreamFixture fx(/*think_open=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.backend.pieces = {{"deep ", 1}, {"thought", 2}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(!s.events.empty());
    if (s.events.empty()) return;
    const json& term = s.events.back().second["response"];
    CHECK_EQ(item_text(term["output"], "message"), std::string("<no item>"));
    CHECK_EQ(item_text(term["output"], "reasoning"), std::string("deep thought"));
    CHECK(!sse_has_text(s, "deep"));
}

// The recorded behaviour: reasoning_tokens is counted before the swap and stays,
// so the resource can report reasoning tokens with no reasoning item.
TEST(responses_force_nonempty_content_reasoning_tokens_stay_after_the_swap) {
    StreamFixture fx(/*think_open=*/true, /*by_ids=*/true);
    fx.backend.pieces = {{"a", 10}, {"b", 11}, {think_close_tag(), 248069}, {"  ", 12}};
    fx.prep.chat.req.chat_template_kwargs = json{{"force_nonempty_content", true}};
    const auto lease = fx.slots.acquire_for(0);
    const api::HttpResult r = api::run_response(fx.ctx, fx.prep, lease.index());
    CHECK_EQ(r.status, 200);
    if (r.status != 200) return;
    CHECK_EQ(item_text(r.body["output"], "message"), std::string("ab"));
    CHECK_EQ(item_text(r.body["output"], "reasoning"), std::string("<no item>"));
    CHECK_EQ(r.body["usage"]["output_tokens_details"]["reasoning_tokens"].get<int>(), 2);
}

// The unit default (--chat-template-kwarg force_nonempty_content=true) reaches a
// Responses turn through prepare_response and promotes it end to end.
TEST(responses_force_nonempty_content_unit_default_promotes_end_to_end) {
    ReplayFixture fx;
    fx.cfg.chat_template_kwarg_defaults = {{"force_nonempty_content", "true"}};
    fx.backend.pieces = {{"deep thought", 1}};
    ResponseRequest r;
    parse_ok(base(), r);
    PreparedResponse prep;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), prep).has_value());
    prep.chat.think_open = true;   // the stub render does not open a think block
    const api::HttpResult res = api::run_response(fx.ctx, prep, 0);
    CHECK_EQ(res.status, 200);
    if (res.status != 200) return;
    CHECK_EQ(item_text(res.body["output"], "message"), std::string("deep thought"));
}

// ------------------------------------------------ --tool-call-cut (DESIGN.md §3.7)
//
// A call whose block runs to the end of the turn's text after its function name
// is the turn's last call, incomplete (Responses: a function_call item with
// status incomplete, the last item; chat: the last tool_calls entry, and
// finish_reason names the stop, never "tool_calls"). Every earlier item is
// completed. --tool-call-cut text keeps the base's answers. The turn: prose, a
// complete read_file call, and a write_file call cut inside its arguments.
// Red cases (ARCINT_TOOLCUT_RED): 1 the cut branch skipped, 5 the stream's calls
// take the turn's status, 6 every non-streamed item takes it, 7 the chat routes'
// finish rule of the base, 8 the cut call not numbered, 9 the cancelled stream
// without the end-of-turn parse, 10 the text mode applying the status rule.
namespace {

std::string cut_tc(std::string_view s) { return std::string(s); }

const char* const kCutArgs = "{\"path\": \"b.py\", \"content\": \"x = 1";

std::vector<std::pair<std::string, int>> cut_turn_pieces() {
    const ToolCallTags& t = tool_call_tags();
    return {{"Sure.\n", 1},
            {cut_tc(t.open), 2},
            {"\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n", 3},
            {cut_tc(t.close), 4},
            {"\n", 5},
            {cut_tc(t.open), 6},
            {std::string("\n{\"name\": \"write_file\", \"arguments\": ") + "{\"path\": \"b.py\", \"content\": \"x = 1", 7}};
}

// the cut call's markup as the text mode returns it
std::string cut_markup() {
    return cut_tc(tool_call_tags().open) + "\n{\"name\": \"write_file\", \"arguments\": " + kCutArgs;
}

json cut_tools_response() {
    json out = json::array();
    for (const char* name : {"read_file", "write_file"})
        out.push_back({{"type", "function"}, {"name", name}, {"parameters", {{"type", "object"}, {"properties", json::object()}}}});
    return out;
}

json cut_tools_chat() {
    json out = json::array();
    for (const char* name : {"read_file", "write_file"})
        out.push_back({{"type", "function"},
                       {"function", {{"name", name}, {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}});
    return out;
}

json cut_response_body(bool stream) {
    return {{"model", "stub"}, {"input", "write it"}, {"tools", cut_tools_response()}, {"stream", stream},
            {"max_output_tokens", 256}};
}

json cut_chat_body(bool stream) {
    return {{"model", "stub"},
            {"messages", json::array({{{"role", "user"}, {"content", "write it"}}})},
            {"tools", cut_tools_chat()},
            {"stream", stream},
            {"max_tokens", 256}};
}

// One output item as these cases compare it. Read with value(): a missing key
// is an empty string, never a throw out of the case.
struct CutItem {
    std::string type, status, call_id, name, arguments, text;
};

std::string str_at(const json& j, const char* key) {
    return j.is_object() && j.contains(key) && j[key].is_string() ? j[key].get<std::string>() : std::string();
}

std::vector<CutItem> cut_items(const json& output) {
    std::vector<CutItem> out;
    if (!output.is_array()) return out;
    for (const json& item : output) {
        CutItem c;
        c.type      = str_at(item, "type");
        c.status    = str_at(item, "status");
        c.call_id   = str_at(item, "call_id");
        c.name      = str_at(item, "name");
        c.arguments = str_at(item, "arguments");
        if (item.contains("content") && item["content"].is_array() && !item["content"].empty())
            c.text = str_at(item["content"][0], "text");
        out.push_back(std::move(c));
    }
    return out;
}

void check_cut_items(const std::vector<CutItem>& got, const std::vector<CutItem>& want) {
    CHECK_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        CHECK_EQ(got[i].type, want[i].type);
        CHECK_EQ(got[i].status, want[i].status);
        CHECK_EQ(got[i].call_id, want[i].call_id);
        CHECK_EQ(got[i].name, want[i].name);
        CHECK_EQ(got[i].arguments, want[i].arguments);
        CHECK_EQ(got[i].text, want[i].text);
    }
}

// the items of the cut turn under item, with the turn's terminal status on the last
std::vector<CutItem> cut_turn_items() {
    return {{"message", "completed", "", "", "", "Sure.\n\n"},
            {"function_call", "completed", "call_0", "read_file", "{\"path\":\"a\"}", ""},
            {"function_call", "incomplete", "call_1", "write_file", kCutArgs, ""}};
}

// the terminal event of a streamed Responses turn (completed or incomplete)
const json* cut_terminal(const Sse& s) {
    for (size_t i = s.events.size(); i-- > 0;)
        if (s.events[i].first == "response.completed" || s.events[i].first == "response.incomplete")
            return &s.events[i].second;
    return nullptr;
}

std::string cut_reason(const json& resource) {
    return resource.contains("incomplete_details") && resource["incomplete_details"].is_object()
               ? str_at(resource["incomplete_details"], "reason")
               : std::string();
}

struct CutResponse {
    int  status = 0;
    json body;   // the non-streamed body, or the streamed terminal resource
    Sse  sse;
};

CutResponse cut_run_response(ReplayFixture& fx, bool stream) {
    CutResponse out;
    ResponseRequest r;
    parse_ok(cut_response_body(stream), r);
    PreparedResponse p;
    if (api::prepare_response(fx.ctx, std::move(r), p).has_value()) return out;
    if (!stream) {
        const api::HttpResult res = api::run_response(fx.ctx, p, 0);
        out.status = res.status;
        out.body   = res.body;
        return out;
    }
    std::vector<std::string> raw;
    api::stream_response(fx.ctx, p, 0, [&](std::string_view frame) {
        raw.emplace_back(frame);
        return true;
    });
    out.sse = parse_sse(raw);
    if (const json* t = cut_terminal(out.sse)) {
        out.status = 200;
        out.body   = (*t)["response"];
    }
    return out;
}

// A chat turn as these cases read it: the answer text, the tool_calls entries
// and the finish_reason, streamed or not
struct CutChat {
    int         status = 0;
    bool        content_null = false;
    std::string content;
    json        calls = json::array();
    std::string finish;
};

CutChat cut_run_chat(ReplayFixture& fx, bool stream) {
    CutChat         out;
    PreparedChat    prep;
    if (api::prepare_chat(fx.ctx, cut_chat_body(stream), prep).has_value()) return out;
    if (!stream) {
        const api::HttpResult r = api::run_chat(fx.ctx, prep, 0);
        out.status = r.status;
        if (r.status != 200) return out;
        const json& choice  = r.body["choices"][0];
        const json& message = choice["message"];
        out.content_null    = message.contains("content") && message["content"].is_null();
        out.content         = str_at(message, "content");
        if (message.contains("tool_calls") && message["tool_calls"].is_array()) out.calls = message["tool_calls"];
        out.finish = str_at(choice, "finish_reason");
        return out;
    }
    api::stream_chat(fx.ctx, prep, 0, [&](std::string_view frame) {
        constexpr std::string_view kData = "data: ";
        if (frame.substr(0, kData.size()) != kData) return true;
        std::string payload(frame.substr(kData.size()));
        while (!payload.empty() && payload.back() == '\n') payload.pop_back();
        if (payload == "[DONE]") return true;
        const json c = json::parse(payload, nullptr, false);
        if (!c.is_object() || !c.contains("choices") || !c["choices"].is_array() || c["choices"].empty()) return true;
        const json& choice = c["choices"][0];
        if (choice.contains("delta") && choice["delta"].is_object()) {
            const json& d = choice["delta"];
            out.content += str_at(d, "content");
            if (d.contains("tool_calls") && d["tool_calls"].is_array())
                for (const json& tc : d["tool_calls"]) out.calls.push_back(tc);
        }
        if (choice.contains("finish_reason") && choice["finish_reason"].is_string())
            out.finish = choice["finish_reason"].get<std::string>();
        return true;
    });
    out.status = 200;
    return out;
}

std::string call_field(const json& call, const char* key) {
    if (!call.is_object() || !call.contains("function") || !call["function"].is_object()) return {};
    return str_at(call["function"], key);
}

}  // namespace

// T2: the streamed Responses turn: the cut call's events after the complete
// call's, the cut call incomplete and last, every earlier item completed, no
// markup in any output_text delta, response.incomplete
TEST(toolcut_responses_stream_cut_call_is_the_last_item_incomplete) {
    StreamFixture fx(false, false, /*tools=*/true);
    fx.backend.pieces = cut_turn_pieces();
    fx.backend.reason = FinishReason::Length;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    CHECK(s.done);
    for (const auto& [name, body] : s.events)
        if (name == "response.output_text.delta") CHECK(str_at(body, "delta").find('<') == std::string::npos);
    int added = -1;
    for (size_t i = 0; i < s.events.size(); ++i)
        if (s.events[i].first == "response.output_item.added" && str_at(s.events[i].second["item"], "name") == "write_file")
            added = static_cast<int>(i);
    CHECK(added >= 0);
    if (added < 0) return;
    const size_t a = static_cast<size_t>(added);
    const json&  item = s.events[a].second["item"];
    CHECK_EQ(str_at(item, "status"), std::string("in_progress"));
    CHECK_EQ(str_at(item, "arguments"), std::string(""));
    CHECK_EQ(str_at(item, "call_id"), std::string("call_1"));
    CHECK_EQ(s.events.size(), a + 5);
    if (s.events.size() != a + 5) return;
    CHECK_EQ(s.events[a + 1].first, std::string("response.function_call_arguments.delta"));
    CHECK_EQ(str_at(s.events[a + 1].second, "delta"), std::string(kCutArgs));
    CHECK_EQ(s.events[a + 2].first, std::string("response.function_call_arguments.done"));
    CHECK_EQ(str_at(s.events[a + 2].second, "arguments"), std::string(kCutArgs));
    CHECK_EQ(s.events[a + 3].first, std::string("response.output_item.done"));
    CHECK_EQ(str_at(s.events[a + 3].second["item"], "status"), std::string("incomplete"));
    CHECK_EQ(s.events[a + 4].first, std::string("response.incomplete"));
    const json& term = s.events[a + 4].second["response"];
    CHECK_EQ(str_at(term, "status"), std::string("incomplete"));
    CHECK_EQ(cut_reason(term), std::string("max_output_tokens"));
    check_cut_items(cut_items(term["output"]), cut_turn_items());
}

// T3: the non-streamed Responses turn: the same items and statuses as the stream's terminal resource
TEST(toolcut_responses_non_stream_items_equal_the_stream) {
    ReplayFixture fx(/*with_store=*/false);
    fx.backend.pieces = cut_turn_pieces();
    fx.backend.reason = FinishReason::Length;
    const CutResponse plain = cut_run_response(fx, false);
    CHECK_EQ(plain.status, 200);
    CHECK_EQ(str_at(plain.body, "status"), std::string("incomplete"));
    CHECK_EQ(cut_reason(plain.body), std::string("max_output_tokens"));
    check_cut_items(cut_items(plain.body["output"]), cut_turn_items());
    const CutResponse streamed = cut_run_response(fx, true);
    CHECK_EQ(streamed.status, 200);
    check_cut_items(cut_items(streamed.body["output"]), cut_items(plain.body["output"]));
}

// T3b: the XML form of the same cut, and the prose the model wrote after a
// function name it had completed instead of parameters. That prose is the
// turn's text (the message item's content, before the call's item) and the cut
// call's arguments hold none of it.
TEST(toolcut_responses_xml_cut_prose_is_the_message_content) {
    const ToolCallTags& t = tool_call_tags();
    ReplayFixture       fx(/*with_store=*/false);
    fx.backend.pieces = {{"Sure.\n", 1},
                         {std::string(t.open), 2},
                         {std::string("\n") + std::string(t.fn_open) + "write_file>\n", 3},
                         {"I will write it now.\n", 4}};
    fx.backend.reason = FinishReason::Length;
    const CutResponse plain = cut_run_response(fx, false);
    CHECK_EQ(plain.status, 200);
    CHECK_EQ(str_at(plain.body, "status"), std::string("incomplete"));
    CHECK_EQ(cut_reason(plain.body), std::string("max_output_tokens"));
    check_cut_items(cut_items(plain.body["output"]),
                    {{"message", "completed", "", "", "", "Sure.\nI will write it now."},
                     {"function_call", "incomplete", "call_0", "write_file", "{", ""}});
    const CutResponse streamed = cut_run_response(fx, true);
    CHECK_EQ(streamed.status, 200);
    check_cut_items(cut_items(streamed.body["output"]), cut_items(plain.body["output"]));
}

// T4: the streamed chat turn: the cut call is the last tool_calls entry, no
// content delta carries markup, finish "length"; a length turn whose only
// calls are complete says "length" too (the base masked it as "tool_calls")
TEST(toolcut_chat_stream_cut_call_is_the_last_entry_finish_length) {
    ReplayFixture fx(/*with_store=*/false);
    fx.backend.pieces = cut_turn_pieces();
    fx.backend.reason = FinishReason::Length;
    const CutChat c = cut_run_chat(fx, true);
    CHECK_EQ(c.status, 200);
    CHECK_EQ(c.content, std::string("Sure.\n\n"));
    CHECK_EQ(c.finish, std::string("length"));
    CHECK_EQ(c.calls.size(), size_t{2});
    if (c.calls.size() == 2) {
        CHECK(c.calls[1].value("index", -1) == 1);
        CHECK_EQ(str_at(c.calls[1], "id"), std::string("call_1"));
        CHECK_EQ(call_field(c.calls[1], "name"), std::string("write_file"));
        CHECK_EQ(call_field(c.calls[1], "arguments"), std::string(kCutArgs));
        CHECK_EQ(call_field(c.calls[0], "arguments"), std::string("{\"path\":\"a\"}"));
    }
    // the masking case: the cut is before a complete name, one complete call
    auto masked = cut_turn_pieces();
    masked.back().first = "\n{\"name\": \"wri";
    fx.backend.pieces = masked;
    const CutChat m = cut_run_chat(fx, true);
    CHECK_EQ(m.finish, std::string("length"));
    CHECK_EQ(m.calls.size(), size_t{1});
    CHECK_EQ(m.content, "Sure.\n\n" + cut_tc(tool_call_tags().open) + "\n{\"name\": \"wri");
}

// T5: the non-streamed chat turn: the same as T4; content null when the rest is blank
TEST(toolcut_chat_non_stream_cut_call_is_the_last_entry_finish_length) {
    ReplayFixture fx(/*with_store=*/false);
    fx.backend.pieces = cut_turn_pieces();
    fx.backend.reason = FinishReason::Length;
    const CutChat c = cut_run_chat(fx, false);
    CHECK_EQ(c.status, 200);
    CHECK_EQ(c.content, std::string("Sure.\n\n"));
    CHECK_EQ(c.finish, std::string("length"));
    CHECK_EQ(c.calls.size(), size_t{2});
    if (c.calls.size() == 2) {
        CHECK_EQ(str_at(c.calls[1], "id"), std::string("call_1"));
        CHECK_EQ(call_field(c.calls[1], "name"), std::string("write_file"));
        CHECK_EQ(call_field(c.calls[1], "arguments"), std::string(kCutArgs));
    }
    auto bare = cut_turn_pieces();
    bare.erase(bare.begin());   // no prose: the rest is the newline between the blocks
    fx.backend.pieces = bare;
    const CutChat b = cut_run_chat(fx, false);
    CHECK(b.content_null);
    CHECK_EQ(b.calls.size(), size_t{2});
    CHECK_EQ(b.finish, std::string("length"));
    auto masked = cut_turn_pieces();
    masked.back().first = "\n{\"name\": \"wri";
    fx.backend.pieces = masked;
    const CutChat m = cut_run_chat(fx, false);
    CHECK_EQ(m.finish, std::string("length"));
    CHECK_EQ(m.calls.size(), size_t{1});
}

// T6: the ids: after call_0 and call_1 in the history, the complete call is
// call_2 and the cut call call_3, on every route, the same for the same request
namespace {
std::vector<std::string> cut_ids_response_stream(ReplayFixture& fx, const json& body) {
    ResponseRequest r;
    parse_ok(body, r);
    PreparedResponse p;
    std::vector<std::string> ids;
    if (api::prepare_response(fx.ctx, std::move(r), p).has_value()) return ids;
    std::vector<std::string> raw;
    api::stream_response(fx.ctx, p, 0, [&](std::string_view frame) {
        raw.emplace_back(frame);
        return true;
    });
    const Sse s = parse_sse(raw);
    for (const auto& [name, ev] : s.events)
        if (name == "response.output_item.added" && str_at(ev["item"], "type") == "function_call")
            ids.push_back(str_at(ev["item"], "call_id"));
    std::vector<std::string> done;
    if (const json* t = cut_terminal(s))
        for (const CutItem& c : cut_items((*t)["response"]["output"]))
            if (c.type == "function_call") done.push_back(c.call_id);
    CHECK(done == ids);
    return ids;
}
}  // namespace

TEST(toolcut_ids_follow_the_history_on_every_route) {
    const std::string cut_block = cut_tc(tool_call_tags().open) + "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"b";
    const std::vector<std::string> want = {"call_2", "call_3"};
    using Route = std::vector<std::string> (*)(ReplayFixture&, const json&);
    const std::vector<std::pair<Route, json (*)(bool, bool)>> routes = {
        {chat_ids_run, chat_body}, {chat_ids_stream, chat_body}, {response_ids_run, response_body},
        {cut_ids_response_stream, response_body}};
    for (size_t i = 0; i < routes.size(); ++i) {
        ReplayFixture fx(/*with_store=*/false);
        fx.backend.pieces = {{read_call_block(), 1}, {"\n" + cut_block, 2}};
        fx.backend.reason = FinishReason::Length;
        const bool stream = i == 1 || i == 3;
        const std::vector<std::string> got = routes[i].first(fx, routes[i].second(true, stream));
        CHECK(got == want);
        CHECK(routes[i].first(fx, routes[i].second(true, stream)) == got);
    }
}

// T7: a loop-guard abort, a stop inside the block and a cancel by id: the cut
// call is the last item, incomplete, the response incomplete with the stop's
// reason; the cancelled stream gives the non-streamed items
TEST(toolcut_loop_stop_and_cancel_end_states) {
    const std::vector<std::pair<FinishReason, std::string>> ends = {{FinishReason::Loop, "loop_guard_abort"},
                                                                    {FinishReason::Stop, "tool_call_unterminated"}};
    for (const auto& [reason, why] : ends) {
        StreamFixture fx(false, false, /*tools=*/true);
        fx.backend.pieces = cut_turn_pieces();
        fx.backend.reason = reason;
        const Sse s = parse_sse(fx.run());
        check_framing(s);
        CHECK(!s.events.empty());
        if (s.events.empty()) continue;
        CHECK_EQ(s.events.back().first, std::string("response.incomplete"));
        const json& term = s.events.back().second["response"];
        CHECK_EQ(cut_reason(term), why);
        check_cut_items(cut_items(term["output"]), cut_turn_items());
        ReplayFixture rf(/*with_store=*/false);
        rf.backend.pieces = cut_turn_pieces();
        rf.backend.reason = reason;
        const CutResponse plain = cut_run_response(rf, false);
        CHECK_EQ(plain.status, 200);
        CHECK_EQ(str_at(plain.body, "status"), std::string("incomplete"));
        CHECK_EQ(cut_reason(plain.body), why);
        check_cut_items(cut_items(plain.body["output"]), cut_turn_items());
    }
    // a cancel by id after the cut call's last piece
    auto pieces = cut_turn_pieces();
    pieces.push_back({"\"", 8});
    ReplayFixture rf(/*with_store=*/false);
    rf.backend.pieces    = pieces;
    rf.backend.cancel_at = pieces.size() - 1;
    const CutResponse streamed = cut_run_response(rf, true);
    CHECK_EQ(streamed.status, 200);
    CHECK_EQ(cut_reason(streamed.body), std::string("cancelled"));
    bool named = false;
    for (const auto& [name, body] : streamed.sse.events) named = named || name == "arcint:response.cancelled";
    CHECK(named);
    const CutResponse plain = cut_run_response(rf, false);
    CHECK_EQ(plain.status, 200);
    CHECK_EQ(cut_reason(plain.body), std::string("cancelled"));
    check_cut_items(cut_items(plain.body["output"]), cut_turn_items());
    check_cut_items(cut_items(streamed.body["output"]), cut_items(plain.body["output"]));
}

// T8: --tool-call-cut text keeps the base's answers on the four routes: the cut
// markup is answer text, every item takes the turn's status, chat says
// "tool_calls" when a complete call parsed
TEST(toolcut_text_mode_keeps_todays_answers) {
    ReplayFixture fx(/*with_store=*/false);
    fx.cfg.tool_call_cut = "text";
    fx.backend.pieces    = cut_turn_pieces();
    fx.backend.reason    = FinishReason::Length;
    const std::vector<CutItem> today = {{"message", "incomplete", "", "", "", "Sure.\n\n" + cut_markup()},
                                        {"function_call", "incomplete", "call_0", "read_file", "{\"path\":\"a\"}", ""}};
    for (bool stream : {false, true}) {
        const CutResponse r = cut_run_response(fx, stream);
        CHECK_EQ(r.status, 200);
        CHECK_EQ(str_at(r.body, "status"), std::string("incomplete"));
        CHECK_EQ(cut_reason(r.body), std::string("max_output_tokens"));
        check_cut_items(cut_items(r.body["output"]), today);
        const CutChat c = cut_run_chat(fx, stream);
        CHECK_EQ(c.status, 200);
        CHECK_EQ(c.content, "Sure.\n\n" + cut_markup());
        CHECK_EQ(c.calls.size(), size_t{1});
        CHECK_EQ(c.finish, std::string("tool_calls"));
    }
}

// T10: token mode: the tool_call span ends truncated as before, one token
// event per token, the cut call item present, the text shadow without the block
TEST(toolcut_token_mode_spans_tokens_and_the_cut_item) {
    StreamFixture fx(false, false, /*tools=*/true);
    fx.req.token_mode = true;
    fx.prep.req       = fx.req;
    fx.backend.pieces = {{"Sure", 1}, {"\n", 2}, {"<tool", 3}, {"_call", 4}, {">", 5},
                         {"\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a", 6}};
    fx.backend.reason = FinishReason::Length;
    const Sse s = parse_sse(fx.run());
    check_framing(s);
    const auto toks = all_events(s, "arcint:token");
    CHECK_EQ(toks.size(), size_t{6});
    for (size_t i = 0; i < toks.size(); ++i) CHECK((*toks[i]).value("token_index", -1) == static_cast<int>(i));
    const auto spans = all_events(s, "arcint:span");
    CHECK_EQ(spans.size(), size_t{2});
    if (spans.size() == 2) {
        CHECK_EQ(str_at(*spans[0], "phase"), std::string("start"));
        CHECK((*spans[0]).value("token_index", -1) == 4);
        CHECK_EQ(str_at(*spans[1], "phase"), std::string("end"));
        CHECK((*spans[1]).value("token_index", -1) == 5);
        CHECK((*spans[1])["detail"].value("truncated", false));
    }
    std::string shadow;
    for (const auto& [name, body] : s.events)
        if (name == "response.output_text.delta") shadow += str_at(body, "delta");
    CHECK_EQ(shadow, std::string("Sure\n"));
    const json* term = cut_terminal(s);
    CHECK(term != nullptr);
    if (term == nullptr) return;
    CHECK_EQ(str_at((*term)["response"], "status"), std::string("incomplete"));
    check_cut_items(cut_items((*term)["response"]["output"]),
                    {{"message", "completed", "", "", "", "Sure\n"},
                     {"function_call", "incomplete", "call_0", "read_file", "{\"path\": \"a", ""}});
}

// T12: a continuation of a turn with a cut call, and an input function_call
// whose arguments are not JSON: both served (the arguments replayed as the
// string they are), never a 400 (a tripwire of the base's acceptance)
TEST(toolcut_continuation_takes_a_cut_call_and_non_json_arguments) {
    ReplayFixture fx;
    fx.backend.pieces = cut_turn_pieces();
    fx.backend.reason = FinishReason::Length;
    json first = cut_response_body(false);
    const std::string id = fx.prepare_run(first);
    CHECK(!id.empty());
    if (id.empty()) return;
    fx.backend.pieces = {{"done", 1}};
    fx.backend.reason = FinishReason::Stop;
    const json next = {{"model", "stub"},
                       {"previous_response_id", id},
                       {"tools", cut_tools_response()},
                       {"input", json::array({{{"type", "function_call_output"}, {"call_id", "call_0"}, {"output", "a"}}})},
                       {"max_output_tokens", 256}};
    CHECK(!fx.prepare_run(next).empty());
    const json direct = {
        {"model", "stub"},
        {"tools", cut_tools_response()},
        {"input", json::array({{{"type", "message"}, {"role", "user"}, {"content", "write it"}},
                               {{"type", "function_call"}, {"call_id", "call_7"}, {"name", "write_file"}, {"arguments", kCutArgs}},
                               {{"type", "function_call_output"}, {"call_id", "call_7"}, {"output", "x"}}})},
        {"max_output_tokens", 256}};
    ResponseRequest r;
    parse_ok(direct, r);
    PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    std::string replayed;
    for (const ChatMessage& m : p.chat.req.messages)
        for (const ToolCall& c : m.tool_calls)
            if (c.id == "call_7") replayed = c.arguments;
    CHECK_EQ(replayed, std::string(kCutArgs));
    CHECK_EQ(api::run_response(fx.ctx, p, 0).status, 200);
}


