#include "harness.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <fstream>
#include <map>
#include <regex>
#include <unistd.h>
#include <string>
#include <utility>
#include <vector>

#include "api/handlers.h"
#include "api/responses.h"
#include "api/responses_stream.h"
#include "core/markers.h"
#include "core/toolcall.h"
#include "exec/backend.h"

// The streamed routes' frames, pinned byte for byte. The expectations were
// taken from the streamed chat and Responses paths as they stood before the
// raw trace reordered their last steps (fcc9e41e), so a change that moves a
// frame's bytes or their order fails here, whatever else it passes. Only the
// fields that differ run to run (the response and request ids, timestamps) are
// normalised; the deterministic call ids (call_0, ...) are pinned. Every case
// runs with ARCINT_RAW_TRACE unset and again with it on: the frames must not
// depend on it.
using namespace lgc;
using nlohmann::json;

namespace {

constexpr int kOpenId = 248068, kCloseId = 248069, kCallOpenId = 248058, kCallCloseId = 248059, kEogId = 248046;
// The o200k framing ids of a Harmony vocabulary: every marker is one added token, the
// channel names and the argument text are ordinary sub-word tokens. Only the identity of
// the closer is a rule here (it ends a block by id), so these numbers are the fixture's.
constexpr int kHmStartId = 200000, kHmChannelId = 200001, kHmMessageId = 200002, kHmEndId = 200003,
              kHmConstrainId = 200004;

std::string s(std::string_view v) { return std::string(v); }
std::string head() {
    return s(markers::kTurnStart) + "user\nhi" + s(markers::kTurnEnd) + "\n" + s(markers::kTurnStart) + "assistant\n";
}
std::string prompt_off() { return head() + s(markers::kThinkOpen) + "\n\n" + s(markers::kThinkClose) + "\n\n"; }
std::string prompt_on() { return head() + s(markers::kThinkOpen) + "\n"; }

using Script = std::vector<std::pair<std::string, int>>;

struct Case {
    std::string  name;
    std::string  prompt;
    Script       script;
    FinishReason end      = FinishReason::Stop;   // what the backend reports after the script
    bool         tools    = false;
    bool         with_ids = true;
    bool         stop_end = false;                // chat only: the request stops at "END"
    bool         throws   = false;                // the backend throws after the script
    ChatDialect  dialect  = ChatDialect::Qwen;    // the loaded model's dialect
};

class GoldenBackend final : public Backend {
public:
    explicit GoldenBackend(const Case& c) : c_(c) {
        status_.id          = "stub";
        status_.served_id   = "stub";
        status_.n_ctx_train = kStubNCtxTrain;
        status_.loaded      = true;
        status_.stub        = true;
        status_.n_ctx       = 4096;
        status_.dialect     = c.dialect;
    }
    const ModelStatus& status() const override { return status_; }
    Tokenizer&         tokenizer() override { return tok_; }
    std::string        render_chat(const ChatRequest&) const override { return c_.prompt; }
    ThinkBlockIds      think_block_ids(ChatDialect) const override {
        ThinkBlockIds ids;
        if (c_.dialect.harmony()) {
            // Harmony's opener is three tokens, so it has no single id; the closer is one
            // added token in this vocabulary and is what ends a block.
            if (c_.with_ids) ids.open_close_ids = {{-1, kHmEndId}};
            else ids.open_close_ids = {{-1, -1}};
            if (c_.with_ids) ids.close_ids = {kHmEndId};
            ids.open_tags  = {s(markers::kHarmonyAnalysisOpen)};
            ids.close_tags = {s(markers::kHarmonyEnd)};
            ids.eog        = {kEogId};
            return ids;
        }
        if (c_.with_ids) {
            ids.open_close_ids = {{kOpenId, kCloseId}};
            ids.open_ids       = {kOpenId};
            ids.close_ids      = {kCloseId};
        } else {
            ids.open_close_ids = {{-1, -1}};
        }
        ids.open_tags  = {s(markers::kThinkOpen)};
        ids.close_tags = {s(markers::kThinkClose)};
        ids.eog        = {kEogId};
        return ids;
    }
    FinishReason generate(const GenerationInput&, int, const TokenCallback& on_piece, GenerationStats& stats) override {
        for (const auto& [piece, id] : c_.script) {
            ++stats.completion_tokens;
            if (on_piece(piece, id) != Control::Continue) return FinishReason::Stop;
        }
        if (c_.throws) throw std::runtime_error("backend exploded");
        return c_.end;
    }

private:
    struct Tok final : public Tokenizer {
        std::vector<int> encode(std::string_view) override { return {}; }
        std::string      decode(const std::vector<int>&) override { return {}; }
        std::string      decode_one(int) override { return {}; }
        int              eos_id() const override { return kEogId; }
    } tok_;
    const Case& c_;
    ModelStatus status_;
};

json chat_tools() {
    return json::array({{{"type", "function"},
                         {"function",
                          {{"name", "run_query"},
                           {"parameters",
                            {{"type", "object"},
                             {"properties", {{"sql", {{"type", "string"}}}}},
                             {"required", json::array({"sql"})}}}}}}});
}

std::string call_text(const std::string& sql) {
    const ToolCallTags& t = tool_call_tags();
    return "\n" + s(t.fn_open) + "run_query>\n" + s(t.param_open) + "sql>\n" + sql + "\n" + s(t.param_end) + "\n" +
           s(t.fn_close) + "\n";
}

std::vector<Case> cases() {
    const ToolCallTags& t = tool_call_tags();
    const std::string   c = s(markers::kThinkClose);
    std::vector<Case>   v;
    // reasoning, the closer, prose, a call with `<` in it
    v.push_back({"think_call", prompt_on(),
                 {{"weigh it", 5}, {c, kCloseId}, {"\n\n", 271}, {"Running it.\n", 7}, {s(t.open), kCallOpenId},
                  {call_text("SELECT 1 WHERE a < 2"), 300}, {s(t.close), kCallCloseId}},
                 FinishReason::Stop, true});
    // the same without tools: the call markup is content
    v.push_back({"think_call_notools", prompt_on(),
                 {{"weigh it", 5}, {c, kCloseId}, {"\n\n", 271}, {"Running it.\n", 7}, {s(t.open), kCallOpenId},
                  {call_text("SELECT 1"), 300}, {s(t.close), kCallCloseId}},
                 FinishReason::Stop, false});
    // a stop string cuts the answer, tools off and on
    v.push_back({"stop_cut", prompt_off(), {{"Paris", 8}, {" END", 9}, {" tail", 10}}, FinishReason::Stop, false,
                 true, true});
    v.push_back({"stop_cut_tools", prompt_off(), {{"Paris", 8}, {" EN", 9}, {"D tail", 10}}, FinishReason::Stop, true,
                 true, true});
    // a length cut inside a call: unterminated, returned as content
    v.push_back({"length_in_call", prompt_off(),
                 {{"Let me.\n", 7}, {s(t.open), kCallOpenId}, {"\n" + s(t.fn_open) + "run_q", 300}},
                 FinishReason::Length, true});
    // a length cut inside a call's arguments (DESIGN.md §3.7): under
    // --tool-call-cut item the call is the last one, incomplete, its arguments
    // the prefix; under text the markup is content, the base's frames
    v.push_back({"length_in_call_args", prompt_off(),
                 {{"Let me.\n", 7},
                  {s(t.open), kCallOpenId},
                  {"\n" + s(t.fn_open) + "run_query>\n" + s(t.param_open) + "sql>\nSELECT 1 WHER", 300}},
                 FinishReason::Length, true});
    // a length cut inside the reasoning, a code point split across pieces
    v.push_back({"length_in_reasoning", prompt_on(), {{"weigh ", 5}, {"it \xc3", 6}, {"\xa9t", 7}},
                 FinishReason::Length, false});
    // a text-only vocabulary: the reasoning ends on a held closer prefix
    v.push_back({"held_closer_tail", prompt_on(), {{"plan ", 5}, {c.substr(0, 4), 6}}, FinishReason::Length, true,
                 false});
    // the generation throws mid-answer: the error frames
    v.push_back({"throws_mid_answer", prompt_on(), {{"weigh it", 5}, {c, kCloseId}, {"\n\n", 271}, {"half an ans", 6}},
                 FinishReason::Stop, true, true, false, true});

    // --- Harmony: the same two routes over a gpt-oss turn -------------------
    // The generation prompt the artifact's own template ends with: the turn header and
    // the channel marker, so the model writes the channel name first.
    const std::string hm_head = s(markers::kTurnStart) + "user\nhi" + s(markers::kTurnEnd) + "\n" +
                                s(markers::kHarmonyStart) + "assistant" + s(markers::kHarmonyChannel);
    const std::string hm_chan = s(markers::kHarmonyChannel), hm_msg = s(markers::kHarmonyMessage);
    const std::string hm_end = s(markers::kHarmonyEnd), hm_start = s(markers::kHarmonyStart);
    const std::string hm_cons = s(markers::kHarmonyConstrain);
    // An analysis block, then the call on the commentary channel: the issue's bytes, one
    // piece per token, the framing on its own id and the text spelled by sub-words.
    const Script hm_call = {{"analysis", 60}, {hm_msg, kHmMessageId}, {"We need to query.", 61},
                            {hm_end, kHmEndId}, {hm_start, kHmStartId}, {"assistant", 62}, {hm_chan, kHmChannelId},
                            {"commentary", 63}, {" to=functions.", 64}, {"run_query", 65},
                            {" " + hm_cons, kHmConstrainId}, {"json", 66}, {hm_msg, kHmMessageId},
                            {"{\"sql\":\"SELECT 1\"}", 67}, {hm_end, kHmEndId}};
    v.push_back({"harmony_call_turn", hm_head, hm_call, FinishReason::Stop, true, true, false, false,
                 ChatDialect::Harmony});
    // The same turn with the length limit arriving after the arguments object is whole and
    // before the block's closer: the call was issued, so the answer is still a call.
    Script hm_cut = hm_call;
    hm_cut.pop_back();
    v.push_back({"harmony_call_length", hm_head, hm_cut, FinishReason::Length, true, true, false, false,
                 ChatDialect::Harmony});
    // A plain answer: the analysis block and the final channel, no call. The framing of a
    // content block never reaches the client and the hold-back must not hold the answer.
    v.push_back({"harmony_final_answer",
                 hm_head,
                 {{"analysis", 60}, {hm_msg, kHmMessageId}, {"The user asks.", 61}, {hm_end, kHmEndId},
                  {hm_start, kHmStartId}, {"assistant", 62}, {hm_chan, kHmChannelId}, {"final", 63},
                  {hm_msg, kHmMessageId}, {"It is ", 64}, {"raining", 65}, {".", 66}, {hm_end, kHmEndId}},
                 FinishReason::Stop, true, true, false, false, ChatDialect::Harmony});
    // The same bytes on a neutral model: the gate keeps the parse off, so the framing is
    // the answer and the turn ends `stop`. Pinned as the no-regression row for the route.
    v.push_back({"neutral_harmony_bytes", head(), hm_call, FinishReason::Stop, true, true, false, false,
                 ChatDialect::Neutral});
    // A call written on the analysis channel, between two reasoning blocks and before
    // the answer: the call is a tool call wherever its block sits, and the reasoning on
    // both sides of it stays reasoning.
    const Script hm_analysis_call = {{"analysis", 60}, {hm_msg, kHmMessageId}, {"Two steps first.", 61},
                                     {hm_end, kHmEndId}, {hm_start, kHmStartId}, {"assistant", 62},
                                     {hm_chan, kHmChannelId}, {"analysis", 63}, {" to=functions.", 64},
                                     {"run_query", 65}, {" " + hm_cons, kHmConstrainId}, {"json", 66},
                                     {hm_msg, kHmMessageId}, {"{\"sql\":\"SELECT 2\"}", 67}, {hm_end, kHmEndId},
                                     {hm_start, kHmStartId}, {"assistant", 62}, {hm_chan, kHmChannelId},
                                     {"analysis", 63}, {hm_msg, kHmMessageId}, {"Now its shape.", 64},
                                     {hm_end, kHmEndId}, {hm_start, kHmStartId}, {"assistant", 62},
                                     {hm_chan, kHmChannelId}, {"final", 63}, {hm_msg, kHmMessageId}, {"42", 64},
                                     {hm_end, kHmEndId}};
    v.push_back({"harmony_analysis_call", hm_head, hm_analysis_call, FinishReason::Stop, true, true, false, false,
                 ChatDialect::Harmony});
    // A marker that straddles two pieces. A partial token carries its id on the LAST
    // part, so the piece that completes `<|start|>` is where the block becomes known -
    // and the bytes of the part before it are already in the stream. The hold-back must
    // never let a piece of a marker go out, however the tokenizer cut it.
    Script hm_split_open = {{"analysis", 60}, {hm_msg, kHmMessageId}, {"We need to query.", 61},
                            {hm_end, kHmEndId}, {"<|star", -1}, {"t|>assistant", kHmStartId},
                            {hm_chan, kHmChannelId}, {"commentary", 63}, {" to=functions.", 64},
                            {"run_query", 65}, {" " + hm_cons, kHmConstrainId}, {"json", 66},
                            {hm_msg, kHmMessageId}, {"{\"sql\":\"SELECT 1\"}", 67}, {hm_end, kHmEndId}};
    v.push_back({"harmony_split_opener", hm_head, hm_split_open, FinishReason::Stop, true, true, false, false,
                 ChatDialect::Harmony});
    Script hm_split_chan = {{"analysis", 60}, {hm_msg, kHmMessageId}, {"Which channel?", 61}, {hm_end, kHmEndId},
                            {hm_start, kHmStartId}, {"assistant", 62}, {"<|chan", -1},
                            {"nel|>commentary", kHmChannelId}, {" to=functions.", 64}, {"run_query", 65},
                            {hm_msg, kHmMessageId}, {"{\"sql\":\"SELECT 3\"}", 67}};
    v.push_back({"harmony_split_marker", hm_head, hm_split_chan, FinishReason::Stop, true, true, false, false,
                 ChatDialect::Harmony});
    // The closer of an answer block, spelled in two parts: the answer is content and
    // streams, and neither half of its closer may follow it.
    v.push_back({"harmony_split_closer",
                 hm_head,
                 {{"analysis", 60}, {hm_msg, kHmMessageId}, {"A cut closer.", 61}, {hm_end, kHmEndId},
                  {hm_start, kHmStartId}, {"assistant", 62}, {hm_chan, kHmChannelId}, {"final", 63},
                  {hm_msg, kHmMessageId}, {"Done", 64}, {"<|en", -1}, {"d|>", kHmEndId}},
                 FinishReason::Stop, true, true, false, false, ChatDialect::Harmony});
    // A turn that answers and then calls: the answer streamed before the call was known
    // to come, and the call's own header and body never do.
    const Script hm_final_then_call = {{"analysis", 60}, {hm_msg, kHmMessageId}, {"One look.", 61},
                                       {hm_end, kHmEndId}, {hm_start, kHmStartId}, {"assistant", 62},
                                       {hm_chan, kHmChannelId}, {"final", 63}, {hm_msg, kHmMessageId},
                                       {"Let me check.", 64}, {hm_end, kHmEndId}, {hm_start, kHmStartId},
                                       {"assistant", 62}, {hm_chan, kHmChannelId}, {"commentary", 63},
                                       {" to=functions.", 64}, {"run_query", 65}, {hm_msg, kHmMessageId},
                                       {"{\"sql\":\"SELECT 4\"}", 67}, {hm_end, kHmEndId}};
    v.push_back({"harmony_final_then_call", hm_head, hm_final_then_call, FinishReason::Stop, true, true, false,
                 false, ChatDialect::Harmony});
    // The other order: a call and then, in the same turn, an answer block. The held span
    // runs to the end of what the call owns and the answer behind it arrives with the
    // turn's tail, so no client sees a second copy of the framing.
    Script hm_call_then_final = hm_call;
    for (const std::pair<std::string, int>& p :
         Script{{hm_start, kHmStartId}, {"assistant", 62}, {hm_chan, kHmChannelId}, {"final", 63},
                {hm_msg, kHmMessageId}, {"Called.", 64}, {hm_end, kHmEndId}})
        hm_call_then_final.push_back(p);
    v.push_back({"harmony_call_then_final", hm_head, hm_call_then_final, FinishReason::Stop, true, true, false,
                 false, ChatDialect::Harmony});
    return v;
}

// ids and timestamps differ run to run; nothing else may
std::string normalise(std::string f) {
    static const std::regex ids(R"re("(id|item_id|response_id|previous_response_id)":"(?!call_)[^"]*")re");
    static const std::regex times(R"re("(created|created_at|completed_at)":[0-9]+)re");
    f = std::regex_replace(f, ids, "\"$1\":\"X\"");
    f = std::regex_replace(f, times, "\"$1\":0");
    return f;
}

struct Fixture {
    Config        cfg;
    GoldenBackend backend;
    api::SlotPool slots{1};
    api::Context  ctx;
    explicit Fixture(const Case& c, const char* cut = "item") : backend(c) {
        cfg.stub    = true;
        cfg.tool_call_cut = cut;
        ctx.cfg     = &cfg;
        ctx.backend = &backend;
        ctx.slots   = &slots;
    }
};

std::string chat_frames(const Case& c, const char* cut = "item") {
    Fixture fx(c, cut);
    json    b = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"stream", true}};
    if (c.tools) b["tools"] = chat_tools();
    if (c.stop_end) b["stop"] = json::array({"END"});
    api::PreparedChat prep;
    CHECK(!api::prepare_chat(fx.ctx, b, prep).has_value());
    std::string frames;
    api::stream_chat(fx.ctx, prep, 0, [&](std::string_view f) {
        frames.append(f);
        return true;
    });
    return normalise(frames);
}

std::string response_frames(const Case& c, const char* cut = "item") {
    Fixture fx(c, cut);
    json    b = {{"model", "stub"}, {"input", "hi"}, {"stream", true}, {"max_output_tokens", 64}};
    if (c.tools)
        b["tools"] = json::array({{{"type", "function"},
                                   {"name", "run_query"},
                                   {"parameters", {{"type", "object"}, {"properties", {{"sql", {{"type", "string"}}}}}}}}});
    api::ResponseRequest r;
    CHECK(!api::parse_response_request(b, r).has_value());
    api::PreparedResponse p;
    CHECK(!api::prepare_response(fx.ctx, std::move(r), p).has_value());
    std::string frames;
    api::stream_response(fx.ctx, p, 0, [&](std::string_view f) {
        frames.append(f);
        return true;
    });
    return normalise(frames);
}

const std::map<std::string, std::string>& golden();

void check_golden(const std::string& key, const std::string& got) {
    const auto& g  = golden();
    const auto  it = g.find(key);
    const bool  ok = it != g.end() && it->second == got;
    if (ok) return;
    // the frames as they came, for a reader of the failure
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "arcint-golden";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / (key + ".txt"), std::ios::binary) << got;
    t::fail(__FILE__, __LINE__, "streamed frames moved: " + key + " (got written to " + (dir / (key + ".txt")).string() + ")");
}

}  // namespace

TEST(stream_golden_frames_are_pinned) {
    ::unsetenv("ARCINT_RAW_TRACE");
    // the raw trace's file: the same per-process path tests/test_raw_trace.cpp
    // uses, since the writer opens its file once a process
    const std::string trace =
        (std::filesystem::temp_directory_path() / ("arcint-raw-trace-" + std::to_string(::getpid()) + ".jsonl")).string();
    for (bool traced : {false, true}) {
        if (traced) ::setenv("ARCINT_RAW_TRACE", trace.c_str(), 1);
        for (const Case& c : cases()) {
            const std::string chat = chat_frames(c);
            CHECK_EQ(chat_frames(c), chat);   // deterministic after normalising
            check_golden("chat_" + c.name, chat);
            if (c.stop_end) continue;          // the Responses route takes no stop strings
            const std::string resp = response_frames(c);
            CHECK_EQ(response_frames(c), resp);
            check_golden("responses_" + c.name, resp);
        }
    }
    ::unsetenv("ARCINT_RAW_TRACE");
}

// --tool-call-cut text (DESIGN.md §3.7) restores the base's frames byte for byte:
// every case's frames equal the pinned ones, except a turn that ends inside a
// named call block, whose text frames are pinned apart (text_<route>_<case>,
// taken from the base before the switch existed). The Harmony turns of that
// shape are among them: their text frames are the pre-switch bytes, pinned
// apart as text_chat_harmony_* / text_responses_harmony_*.
TEST(stream_golden_frames_text_mode_are_todays) {
    ::unsetenv("ARCINT_RAW_TRACE");
    for (const Case& c : cases()) {
        const bool text_pin = c.name == "length_in_call_args" || c.name == "harmony_call_length" ||
                              c.name == "harmony_split_marker";
        const std::string pre = text_pin ? "text_" : "";
        const std::string chat = chat_frames(c, "text");
        CHECK_EQ(chat_frames(c, "text"), chat);
        check_golden(pre + "chat_" + c.name, chat);
        if (c.stop_end) continue;
        const std::string resp = response_frames(c, "text");
        CHECK_EQ(response_frames(c, "text"), resp);
        check_golden(pre + "responses_" + c.name, resp);
    }
}

// ------------------------------------------------------------ the frame, held
namespace {
// The routes' contract on a Harmony turn, read out of the frames rather than
// only from their pin: what a client may see is the answer and the call, never
// the block's framing.
Case case_named(const std::string& name) {
    for (const Case& c : cases())
        if (c.name == name) return c;
    t::fail(__FILE__, __LINE__, "no golden case named " + name);
    static const Case kDummy{};
    return kDummy;
}

std::vector<json> payloads(const std::string& frames) {
    std::vector<json> out;
    size_t            p = 0;
    while ((p = frames.find("data: ", p)) != std::string::npos) {
        const size_t e = frames.find("\n\n", p);
        if (e == std::string::npos) break;
        const std::string body = frames.substr(p + 6, e - p - 6);
        p                      = e + 2;
        if (body == "[DONE]") continue;
        json j = json::parse(body, nullptr, false);
        if (!j.is_discarded()) out.push_back(std::move(j));
    }
    return out;
}

// None of the frame's own text, not even the bytes of a marker that straddled
// two pieces.
std::string frame_hit(std::string_view text) {
    for (const std::string_view m : {markers::kHarmonyStart, markers::kHarmonyChannel,
                                     markers::kHarmonyMessage, markers::kHarmonyEnd,
                                     markers::kHarmonyConstrain, markers::kHarmonyFunctions})
        if (text.find(m) != std::string_view::npos) return std::string(m);
    return {};
}

}  // namespace

TEST(stream_harmony_frames_show_the_answer_and_the_call_only) {
    for (const char* name : {"harmony_call_turn", "harmony_call_length", "harmony_analysis_call",
                             "harmony_final_answer", "harmony_split_opener", "harmony_split_marker",
                             "harmony_split_closer", "harmony_final_then_call", "harmony_call_then_final"}) {
        const Case c = case_named(name);
        // What each turn is made of, named here rather than derived: a call, or
        // only an answer, and the analysis block's text ahead of it. Two of the
        // nine cases hold no call at all - and the assertion that a call arrives
        // must not be the reason a plain answer's frame is checked loosely.
        struct Want {
            bool         call;
            std::string  analysis;   // empty: the case writes no analysis block
            std::string  finish;      // the chat route's finish_reason
        };
        static const std::map<std::string, Want> kWant = {
            {"harmony_call_turn",       {true,  "We need to query.", "tool_calls"}},
            {"harmony_call_length",     {true,  "We need to query.", "length"}},
            {"harmony_analysis_call",   {true,  "Two steps first.",  "tool_calls"}},
            {"harmony_final_answer",    {false, "The user asks.",    "stop"}},
            {"harmony_split_opener",    {true,  "We need to query.", "tool_calls"}},
            // harmony_split_marker ends at the call boundary (the dialect's closer is the EOG that
            // stopped the turn), so the answer carries a complete call: the chat route names tool_calls.
            {"harmony_split_marker",    {true,  "Which channel?",    "tool_calls"}},
            {"harmony_split_closer",    {false, "A cut closer.",     "stop"}},
            {"harmony_final_then_call", {true,  "One look.",         "tool_calls"}},
            {"harmony_call_then_final", {true,  "We need to query.", "tool_calls"}},
        };
        const Want w = kWant.at(name);
        const bool expects_call = w.call;

        // --- the chat route
        std::string finish, seen_reasoning, seen_args;
        for (const json& f : payloads(chat_frames(c))) {
            if (!f.contains("choices") || !f["choices"].is_array() || f["choices"].empty()) continue;
            const json& ch = f["choices"][0];
            const json& d  = ch.value("delta", json::object());
            for (const char* key : {"content", "reasoning_content"})
                if (d.contains(key) && d[key].is_string()) {
                    const std::string v   = d[key].get<std::string>();
                    const std::string hit = frame_hit(v);
                    if (!hit.empty())
                        t::fail(__FILE__, __LINE__, std::string(name) + ": delta." + key + " carries " + hit);
                    if (key[0] == 'r') seen_reasoning += v;
                }
            if (d.contains("tool_calls"))
                for (const json& tc : d["tool_calls"]) {
                    const std::string v   = tc["function"]["arguments"].get<std::string>();
                    const std::string hit = frame_hit(v);
                    CHECK(hit.empty());
                    seen_args += v;
                }
            if (ch.contains("finish_reason") && ch["finish_reason"].is_string())
                finish = ch["finish_reason"].get<std::string>();
        }
        // A turn whose call block closed answers tool_calls; a call the turn cut
        // short is issued with its arguments but is incomplete, and the finish
        // names the cut (the length limit, or the natural stop behind an
        // unclosed block), so a client never reads it as a served tool_calls.
        // Pinned, not inferred.
        if (finish != w.finish)
            t::fail(__FILE__, __LINE__, std::string(name) + ": chat finish_reason " + finish
                    + ", want " + w.finish);
        // the analysis block ahead of the call stays reasoning on this route too
        if (seen_reasoning.find(w.analysis) == std::string::npos)
            t::fail(__FILE__, __LINE__, std::string(name) + ": chat reasoning delta lost the analysis block ("
                    + seen_reasoning + ")");
        if (expects_call && seen_args.find("SELECT") == std::string::npos)
            t::fail(__FILE__, __LINE__, std::string(name) + ": chat tool_calls delta has no arguments ("
                    + seen_args + ")");

        // --- the Responses route: the same turn as items
        std::vector<std::string> item_types;
        std::string              text, reasoning, args;
        for (const json& f : payloads(response_frames(c))) {
            const std::string type = f.value("type", "");
            if (type == "response.output_item.added") item_types.push_back(f["item"]["type"].get<std::string>());
            if (type == "response.output_text.delta" || type == "response.reasoning_summary_text.delta" ||
                type == "response.reasoning.delta" || type == "response.function_call_arguments.delta") {
                const std::string v   = f["delta"].get<std::string>();
                const std::string hit = frame_hit(v);
                if (!hit.empty())
                    t::fail(__FILE__, __LINE__, std::string(name) + ": " + type + " carries " + hit);
                if (type == "response.output_text.delta") text += v;
                else if (type == "response.reasoning_summary_text.delta" || type == "response.reasoning.delta")
                    reasoning += v;
                else args += v;
            }
            if (type == "response.output_item.done" && f["item"]["type"] == "function_call")
                CHECK_EQ(f["item"]["name"].get<std::string>(), std::string("run_query"));
            if ((type == "response.completed" || type == "response.incomplete") && expects_call) {
                bool saw_call = false;
                for (const json& it : f["response"]["output"])
                    if (it["type"] == "function_call") saw_call = true;
                if (!saw_call)
                    t::fail(__FILE__, __LINE__, std::string(name) + ": the response's output has no function_call");
            }
        }
        if (expects_call && args.find("SELECT") == std::string::npos)
            t::fail(__FILE__, __LINE__, std::string(name) + ": no function_call_arguments delta (" + args + ")");
        if (std::string_view(name) == "harmony_analysis_call") {
            // Lossless: both reasoning blocks, the call as an item of its own, the answer.
            // The items come out in the route's event order - content end, then the parsed
            // call - which is how every dialect's call has always been added, so the call
            // follows the answer rather than sitting between the two reasoning items.
            const std::vector<std::string> want = {"reasoning", "reasoning", "message", "function_call"};
            CHECK_EQ(item_types.size(), want.size());
            for (size_t i = 0; i < want.size() && i < item_types.size(); ++i) CHECK_EQ(item_types[i], want[i]);
            CHECK(reasoning.find("Two steps first.") != std::string::npos);
            CHECK(reasoning.find("Now its shape.") != std::string::npos);
            CHECK_EQ(text, std::string("42"));
            CHECK(seen_reasoning.find("Two steps first.") != std::string::npos);
            CHECK(seen_reasoning.find("Now its shape.") != std::string::npos);
        } else if (std::string_view(name) == "harmony_call_turn") {
            // The call sits ahead of nothing else: a reasoning item and the call, no
            // empty message item in between.
            const std::vector<std::string> want = {"reasoning", "function_call"};
            CHECK_EQ(item_types.size(), want.size());
            for (size_t i = 0; i < want.size() && i < item_types.size(); ++i) CHECK_EQ(item_types[i], want[i]);
            CHECK(reasoning.find("We need to query.") != std::string::npos);
            CHECK_EQ(text, std::string(""));
        } else if (std::string_view(name) == "harmony_final_answer") {
            CHECK_EQ(text, std::string("It is raining."));
        } else if (std::string_view(name) == "harmony_split_closer") {
            // The half closer the model spelled in text is held while the stream
            // runs, so no delta carries it with the answer in front of it. The
            // turn's last step releases what the hold kept back - the same rule
            // every dialect has, so an answer that truly ends in those bytes is
            // never truncated by the hold - and no complete marker is in it.
            CHECK_EQ(text, std::string("Done<|en"));
            CHECK(frame_hit(text).empty());
            CHECK_EQ(item_types.size(), size_t(2));
        }
    }
}

namespace {
#include "stream_golden_frames.inc"
}  // namespace
